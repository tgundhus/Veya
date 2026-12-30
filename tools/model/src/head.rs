//! Sequential Veya head. All reductions are per request, including when a
//! batch has padded options or a question has just one candidate.

use crate::Result;
use crate::encoder::split_qkv;
use crate::onnx::{Attr, Graph};
use serde_json::Value;

const EPSILON: f32 = 1e-5;

struct Config {
    width: i64,
    heads: i64,
    layers: i64,
    choice: bool,
    score: bool,
}

pub(super) fn setting(cfg: &Value, key: &str, default: i64, max: i64) -> Result<i64> {
    match cfg.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_i64()
            .filter(|v| (0..=max).contains(v))
            .ok_or_else(|| format!("Invalid decision head configuration: {key}").into()),
    }
}

impl Config {
    fn read(encoder_cfg: &Value, cfg: &Value) -> Result<Self> {
        let width = setting(encoder_cfg, "hidden_size", 0, 65_536)?;
        // The head defines its own attention geometry, independent of the
        // encoder's num_attention_heads (especially for small checkpoints).
        let heads = (width / 64).max(1);
        let layers = setting(cfg, "head_layers", 2, 128)?;
        let choice = setting(cfg, "choice_adapter_width", 0, 1024)? > 0;
        let score = setting(cfg, "score_adapter_width", 0, 1024)? > 0;
        if !cfg.is_object()
            || width == 0
            || width % heads != 0
            || (layers == 0 && (choice || score))
        {
            return Err("Invalid decision head dimensions".into());
        }
        Ok(Self {
            width,
            heads,
            layers,
            choice,
            score,
        })
    }
}

fn unsqueeze(g: &mut Graph, input: &str, axes: &[i64]) -> String {
    let axes = g.i64(axes);
    g.op("Unsqueeze", &[input, &axes], &[])
}

fn adapter(
    g: &mut Graph,
    hidden: &str,
    name: &str,
    index: i64,
    question_type: i64,
) -> Result<String> {
    let prefix = format!("{name}_adapters.{index}");
    let x = g.norm(hidden, &format!("{prefix}.0"), true, EPSILON)?;
    let x = g.linear(&x, &format!("{prefix}.1"), true)?;
    let x = g.op("Gelu", &[&x], &[]);
    let x = g.linear(&x, &format!("{prefix}.3"), true)?;
    let corrected = g.op("Add", &[hidden, &x], &[]);
    let kind = g.scalar_i64(question_type);
    let matches = g.op("Equal", &["qtype", &kind], &[]);
    let applies = unsqueeze(g, &matches, &[1, 2]);
    Ok(g.op("Where", &[&applies, &corrected, hidden], &[]))
}

/// The decision head uses full bidirectional attention with pre-normalization,
/// no positional embedding and a ReLU feed-forward block.
fn layer(
    g: &mut Graph,
    hidden: &str,
    pad: &str,
    index: i64,
    width: i64,
    heads: i64,
) -> Result<String> {
    let prefix = format!("head.layers.{index}");
    let normalized = g.norm(hidden, &format!("{prefix}.norm1"), true, EPSILON)?;
    let qkv = g.linear_io(
        &normalized,
        &format!("{prefix}.self_attn.in_proj_weight"),
        Some(&format!("{prefix}.self_attn.in_proj_bias")),
    )?;
    let size = width / heads;
    let [q, k, v] = split_qkv(g, &qkv, heads, size);
    let k = g.op("Transpose", &[&k], &[Attr::Ints("perm", &[0, 1, 3, 2])]);
    let scale = g.scalar_f32((size as f32).sqrt().recip());
    let q = g.op("Mul", &[&q, &scale], &[]);
    let dots = g.op("MatMul", &[&q, &k], &[]);
    let blocked = g.scalar_f32(f32::MIN);
    let masked = g.op("Where", &[pad, &blocked, &dots], &[]);
    let scores = g.op("Softmax", &[&masked], &[Attr::Int("axis", -1)]);
    // An entirely padded row must yield zero attention, not a uniform average.
    let zero = g.scalar_f32(0.);
    let scores = g.op("Where", &[pad, &zero, &scores], &[]);
    let values = g.op("MatMul", &[&scores, &v], &[]);
    let values = g.op(
        "Transpose",
        &[&values],
        &[Attr::Ints("perm", &[0, 2, 1, 3])],
    );
    let shape = g.i64(&[0, 0, width]);
    let merged = g.op("Reshape", &[&values, &shape], &[]);
    let attended = g.linear(&merged, &format!("{prefix}.self_attn.out_proj"), true)?;
    let residual = g.op("Add", &[hidden, &attended], &[]);
    let x = g.norm(&residual, &format!("{prefix}.norm2"), true, EPSILON)?;
    let x = g.linear(&x, &format!("{prefix}.linear1"), true)?;
    let x = g.op("Relu", &[&x], &[]);
    let x = g.linear(&x, &format!("{prefix}.linear2"), true)?;
    Ok(g.op("Add", &[&residual, &x], &[]))
}

fn score_markers(g: &mut Graph, hidden: &str) -> Result<String> {
    // GatherND with one batch dimension reads [B,M,D] directly from [B,S,D].
    let zero = g.scalar_i64(0);
    let positions = g.op("Max", &["marker_pos", &zero], &[]);
    let indices = unsqueeze(g, &positions, &[-1]);
    let markers = g.op(
        "GatherND",
        &[hidden, &indices],
        &[Attr::Int("batch_dims", 1)],
    );
    let x = g.norm(&markers, "scorer.0", true, EPSILON)?;
    let x = g.linear(&x, "scorer.1", true)?;
    let features = g.op("Gelu", &[&x], &[]);
    g.scorer_features(&features);
    let logits = g.linear(&features, "scorer.3", true)?;
    let axis = g.i64(&[-1]);
    let logits = g.op("Squeeze", &[&logits, &axis], &[]);
    let blocked = g.scalar_f32(-1e4);
    Ok(g.op("Where", &["marker_mask", &logits, &blocked], &[]))
}

fn action(g: &mut Graph, hidden: &str, logits: &str) -> Result<String> {
    let p = g.op("Softmax", &[logits], &[Attr::Int("axis", -1)]);
    let axis = g.i64(&[-1]);
    let valid = g.op("Cast", &["marker_mask"], &[Attr::Int("to", 1)]);
    let count = g.op("ReduceSum", &[&valid, &axis], &[]);
    let two = g.scalar_f32(2.);
    let count = g.op("Max", &[&count, &two], &[]);
    let epsilon = g.scalar_f32(1e-9);
    let safe = g.op("Max", &[&p, &epsilon], &[]);
    let log = g.op("Log", &[&safe], &[]);
    let terms = g.op("Mul", &[&p, &log], &[]);
    let sum = g.op("ReduceSum", &[&terms, &axis], &[]);
    let negated = g.op("Neg", &[&sum], &[]);
    let log_count = g.op("Log", &[&count], &[]);
    let entropy = g.op("Div", &[&negated, &log_count], &[]);
    let denominator = g.scalar_f32(255.);
    let normalized_count = g.op("Div", &[&count, &denominator], &[]);

    // Padding probabilities with zero makes TopK(2) valid for M=1 without
    // changing the softmax denominator, entropy or valid-option count.
    let pads = g.i64(&[0, 0, 0, 1]);
    let padded = g.op("Pad", &[&p, &pads], &[]);
    let k = g.i64(&[2]);
    let best = g.ops("TopK", &[&padded, &k], &[Attr::Int("axis", -1)], 2);
    let top = g.ops(
        "Split",
        &[&best[0]],
        &[Attr::Int("axis", -1), Attr::Int("num_outputs", 2)],
        2,
    );
    let margin = g.op("Sub", &[&top[0], &top[1]], &[]);
    let zero = g.scalar_i64(0);
    let pooled = g.op("Gather", &[hidden, &zero], &[Attr::Int("axis", 1)]);
    let input = g.op(
        "Concat",
        &[&pooled, &top[0], &margin, &entropy, &normalized_count],
        &[Attr::Int("axis", 1)],
    );
    let x = g.linear(&input, "act_head.0", true)?;
    let x = g.op("Gelu", &[&x], &[]);
    g.linear(&x, "act_head.2", true)
}

pub fn build(
    g: &mut Graph,
    encoder_cfg: &Value,
    cfg: &Value,
    hidden: &str,
) -> Result<(String, String)> {
    let cfg = Config::read(encoder_cfg, cfg)?;
    let embedding = g.weight("type_emb.weight")?;
    let row = g.op("Gather", &[&embedding, "qtype"], &[Attr::Int("axis", 0)]);
    let row = unsqueeze(g, &row, &[1]);
    let mut h = g.op("Add", &[hidden, &row], &[]);
    if cfg.layers > 0 {
        let zero = g.scalar_i64(0);
        let padding = g.op("Equal", &["attention_mask", &zero], &[]);
        let pad = unsqueeze(g, &padding, &[1, 2]);
        for index in 0..cfg.layers {
            if cfg.choice {
                h = adapter(g, &h, "choice", index, 0)?;
            }
            if cfg.score {
                h = adapter(g, &h, "score", index, 1)?;
            }
            h = layer(g, &h, &pad, index, cfg.width, cfg.heads)?;
        }
    }
    let logits = score_markers(g, &h)?;
    let act_logits = action(g, &h, &logits)?;
    Ok((logits, act_logits))
}

#[cfg(test)]
mod tests {
    use super::Config;
    use serde_json::json;

    #[test]
    fn decision_head_geometry_does_not_inherit_encoder_head_count() {
        for (width, heads) in [(1024, 16), (768, 12), (32, 1)] {
            let encoder = json!({"hidden_size": width, "num_attention_heads": 4});
            let head = Config::read(&encoder, &json!({})).unwrap();
            assert_eq!((head.heads, head.layers), (heads, 2));
        }
    }

    #[test]
    fn adapters_require_matching_decision_layers() {
        let encoder = json!({"hidden_size": 768});
        let zero = json!({"head_layers": 0});
        assert_eq!(Config::read(&encoder, &zero).unwrap().layers, 0);
        for invalid in [
            json!({"score_adapter_width": 12, "head_layers": 0}),
            json!({"choice_adapter_width": -1}),
            json!({"score_adapter_width": 1025}),
            json!({"head_layers": true}),
        ] {
            assert!(Config::read(&encoder, &invalid).is_err());
        }
    }
}
