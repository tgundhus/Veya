//! Sequential ModernBERT, shared by the English and multilingual checkpoints.
//! Only the head and channel dimensions are fixed at export time.
use crate::Result;
use crate::onnx::{Attr, Graph};
use serde_json::Value;

const FULL: &str = "full_attention";
const LOCAL: &str = "sliding_attention";

struct Config {
    heads: i64,
    head_dim: i64,
    norm_bias: bool,
    norm_eps: f32,
    attention_bias: bool,
    mlp_bias: bool,
    local_radius: i64,
    global_theta: f32,
    local_theta: f32,
    sliding: Vec<bool>,
}

fn theta(config: &Value, kind: &str, legacy: &str, default: f32) -> Result<f32> {
    let rope = &config["rope_parameters"];
    let params = rope.get(kind).unwrap_or(rope);
    if !params.is_null() && !params.is_object() {
        return Err("invalid ModernBERT rotary parameters".into());
    }
    if params.get("rope_type").is_some_and(|t| t != "default") {
        return Err("only default ModernBERT rotary embeddings are supported".into());
    }
    let base = match params.get("rope_theta").or_else(|| config.get(legacy)) {
        Some(value) => value.as_f64().ok_or("invalid rotary base")? as f32,
        None => default,
    };
    if !base.is_finite() || base <= 0.0 {
        return Err("invalid rotary base".into());
    }
    Ok(base)
}

impl Config {
    fn read(cfg: &Value) -> Result<Self> {
        if cfg["model_type"] != "modernbert" {
            return Err("expected a ModernBERT encoder".into());
        }
        if cfg.get("hidden_activation").is_some_and(|x| x != "gelu") {
            return Err("only GELU ModernBERT encoders are supported".into());
        }
        if !cfg["rope_scaling"].is_null() {
            return Err("scaled ModernBERT rotary embeddings are unsupported".into());
        }
        let positive = |field: &str, default: i64| -> Result<i64> {
            let n = match cfg.get(field) {
                Some(value) => value.as_i64().ok_or("expected integer encoder dimension")?,
                None => default,
            };
            if !(1..=65536).contains(&n) {
                return Err(format!("invalid ModernBERT {field}").into());
            }
            Ok(n)
        };
        let width = positive("hidden_size", 0)?;
        let heads = positive("num_attention_heads", 0)?;
        let layers = positive("num_hidden_layers", 0)?;
        if width % (heads * 2) != 0 || layers > 1024 {
            return Err("invalid ModernBERT head width or layer count".into());
        }
        let head_dim = width / heads;
        if !cfg["head_dim"].is_null() && cfg["head_dim"].as_i64() != Some(head_dim) {
            return Err("inconsistent ModernBERT head dimension".into());
        }
        let sliding = if cfg["layer_types"].is_null() {
            let period = positive("global_attn_every_n_layers", 3)?;
            (0..layers).map(|i| i % period != 0).collect()
        } else {
            cfg["layer_types"]
                .as_array()
                .filter(|items| items.len() == layers as usize)
                .ok_or("expected one attention type per ModernBERT layer")?
                .iter()
                .map(|kind| match kind.as_str() {
                    Some(FULL) => Ok(false),
                    Some(LOCAL) => Ok(true),
                    _ => Err("unsupported ModernBERT attention type"),
                })
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        let norm_eps = match cfg.get("norm_eps").or_else(|| cfg.get("layer_norm_eps")) {
            Some(v) => v.as_f64().ok_or("invalid normalization epsilon")? as f32,
            None => 1e-5,
        };
        if !norm_eps.is_finite() || norm_eps <= 0.0 {
            return Err("invalid normalization epsilon".into());
        }
        let flag = |key: &str| -> Result<bool> {
            match cfg.get(key) {
                Some(v) => v.as_bool().ok_or_else(|| format!("invalid {key}").into()),
                None => Ok(false),
            }
        };
        Ok(Self {
            heads,
            head_dim,
            norm_bias: flag("norm_bias")?,
            norm_eps,
            attention_bias: flag("attention_bias")?,
            mlp_bias: flag("mlp_bias")?,
            local_radius: positive("local_attention", 128)? / 2,
            global_theta: theta(cfg, FULL, "global_rope_theta", 160000.0)?,
            local_theta: theta(cfg, LOCAL, "local_rope_theta", 10000.0)?,
            sliding,
        })
    }
}

// A scalar Gather drops the packed Q/K/V axis. Reshape zeros preserve the
// actual batch and sequence dimensions even for a one-token request.
pub(super) fn split_qkv(g: &mut Graph, hidden: &str, heads: i64, head_dim: i64) -> [String; 3] {
    let shape = g.i64(&[0, 0, 3, heads, head_dim]);
    let qkv = g.op("Reshape", &[hidden, &shape], &[]);
    let packed = g.op(
        "Transpose",
        &[&qkv],
        &[Attr::Ints("perm", &[2, 0, 3, 1, 4])],
    );
    [0, 1, 2].map(|index| {
        let index = g.scalar_i64(index);
        g.op("Gather", &[&packed, &index], &[Attr::Int("axis", 0)])
    })
}

struct Attention {
    cos: String,
    sin: String,
    mask: String,
}

fn frequencies(head_dim: i64, base: f32) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| base.powf((i * 2) as f32 / head_dim as f32).recip())
        .collect()
}

fn positions(g: &mut Graph) -> String {
    let zero = g.scalar_i64(0);
    let one = g.scalar_i64(1);
    let shape = g.op("Shape", &["input_ids"], &[]);
    let length = g.op("Gather", &[&shape, &one], &[Attr::Int("axis", 0)]);
    g.op("Range", &[&zero, &length, &one], &[])
}

fn key_mask(g: &mut Graph) -> String {
    let keys = g.op("Cast", &["attention_mask"], &[Attr::Int("to", 9)]);
    let axes = g.i64(&[1, 2]);
    g.op("Unsqueeze", &[&keys, &axes], &[])
}

fn additive_mask(g: &mut Graph, visible: &str) -> String {
    let zero = g.scalar_f32(0.0);
    let blocked = g.scalar_f32(f32::MIN);
    g.op("Where", &[visible, &zero, &blocked], &[])
}

impl Attention {
    fn new(g: &mut Graph, cfg: &Config, positions: &str, sliding: bool) -> Self {
        // Both mask variants exclude padded keys. The local window includes
        // tokens exactly local_attention / 2 positions to either side.
        let axis = g.i64(&[1]);
        let column = g.op("Unsqueeze", &[positions, &axis], &[]);
        let keys = key_mask(g);
        let visible = if sliding {
            let distance = g.op("Sub", &[&column, positions], &[]);
            let distance = g.op("Abs", &[&distance], &[]);
            let radius = g.scalar_i64(cfg.local_radius);
            let near = g.op("LessOrEqual", &[&distance, &radius], &[]);
            g.op("And", &[&keys, &near], &[])
        } else {
            keys
        };
        let mask = additive_mask(g, &visible);

        let base = if sliding {
            cfg.local_theta
        } else {
            cfg.global_theta
        };
        let inv = g.f32(&[cfg.head_dim / 2], &frequencies(cfg.head_dim, base));
        let position = g.op("Cast", &[&column], &[Attr::Int("to", 1)]);
        let phase = g.op("Mul", &[&position, &inv], &[]);
        let phase = g.op("Concat", &[&phase, &phase], &[Attr::Int("axis", -1)]);
        Self {
            cos: g.op("Cos", &[&phase], &[]),
            sin: g.op("Sin", &[&phase], &[]),
            mask,
        }
    }

    fn rotate(&self, g: &mut Graph, x: &str) -> String {
        // ModernBERT pairs opposite halves of each head.
        let halves = split_half(g, x);
        let neg = g.op("Neg", &[&halves[1]], &[]);
        let rotated = g.op("Concat", &[&neg, &halves[0]], &[Attr::Int("axis", -1)]);
        let first = g.op("Mul", &[x, &self.cos], &[]);
        let second = g.op("Mul", &[&rotated, &self.sin], &[]);
        g.op("Add", &[&first, &second], &[])
    }

    fn apply(&self, g: &mut Graph, cfg: &Config, qkv: &str) -> String {
        let [q, k, v] = split_qkv(g, qkv, cfg.heads, cfg.head_dim);
        let q = self.rotate(g, &q);
        let k = self.rotate(g, &k);
        attend(g, cfg, &self.mask, [q, k, v])
    }
}

fn attend(g: &mut Graph, cfg: &Config, mask: &str, [q, k, v]: [String; 3]) -> String {
    let kt = g.op("Transpose", &[&k], &[Attr::Ints("perm", &[0, 1, 3, 2])]);
    let scores = g.op("MatMul", &[&q, &kt], &[]);
    let scale = g.scalar_f32((cfg.head_dim as f32).sqrt().recip());
    let scores = g.op("Mul", &[&scores, &scale], &[]);
    let scores = g.op("Add", &[&scores, mask], &[]);
    let probs = g.op("Softmax", &[&scores], &[Attr::Int("axis", -1)]);
    let context = g.op("MatMul", &[&probs, &v], &[]);
    let context = g.op(
        "Transpose",
        &[&context],
        &[Attr::Ints("perm", &[0, 2, 1, 3])],
    );
    let shape = g.i64(&[0, 0, cfg.heads * cfg.head_dim]);
    g.op("Reshape", &[&context, &shape], &[])
}

fn split_half(g: &mut Graph, x: &str) -> Vec<String> {
    g.ops(
        "Split",
        &[x],
        &[Attr::Int("axis", -1), Attr::Int("num_outputs", 2)],
        2,
    )
}

pub fn build(g: &mut Graph, cfg: &Value) -> Result<String> {
    let cfg = Config::read(cfg)?;
    let embedding = g.weight("encoder.embeddings.tok_embeddings.weight")?;
    let x = g.op(
        "Gather",
        &[&embedding, "input_ids"],
        &[Attr::Int("axis", 0)],
    );
    let norm = |g: &mut Graph, x: &str, name: &str| g.norm(x, name, cfg.norm_bias, cfg.norm_eps);
    let mut hidden = norm(g, &x, "encoder.embeddings.norm")?;
    let positions = positions(g);
    let mut patterns = [None, None];
    for (index, &sliding) in cfg.sliding.iter().enumerate() {
        let pattern = patterns[sliding as usize]
            .get_or_insert_with(|| Attention::new(g, &cfg, &positions, sliding));
        let layer = format!("encoder.layers.{index}");
        let input = if index == 0 {
            hidden.clone()
        } else {
            norm(g, &hidden, &format!("{layer}.attn_norm"))?
        };
        let qkv = g.linear(&input, &format!("{layer}.attn.Wqkv"), cfg.attention_bias)?;
        let context = pattern.apply(g, &cfg, &qkv);
        let attention = g.linear(&context, &format!("{layer}.attn.Wo"), cfg.attention_bias)?;
        hidden = g.op("Add", &[&hidden, &attention], &[]);

        let input = norm(g, &hidden, &format!("{layer}.mlp_norm"))?;
        let wi = g.linear(&input, &format!("{layer}.mlp.Wi"), cfg.mlp_bias)?;
        let halves = split_half(g, &wi);
        let activated = g.op("Gelu", &[&halves[0]], &[]);
        let gated = g.op("Mul", &[&activated, &halves[1]], &[]);
        let mlp = g.linear(&gated, &format!("{layer}.mlp.Wo"), cfg.mlp_bias)?;
        hidden = g.op("Add", &[&hidden, &mlp], &[]);
    }
    norm(g, &hidden, "encoder.final_norm")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config() -> Value {
        json!({
            "model_type":"modernbert", "hidden_size":768, "num_attention_heads":12,
            "num_hidden_layers":4, "local_attention":128
        })
    }

    #[test]
    fn multilingual_window_uses_its_own_rotary_base() {
        let mut config = config();
        let default = Config::read(&config).unwrap();
        assert_eq!(default.sliding, [false, true, true, false]);
        assert_eq!(default.local_radius, 64);
        assert_ne!(default.local_theta, default.global_theta);
        config["rope_parameters"] = json!({"sliding_attention":{"rope_theta":160000}});
        let multi = Config::read(&config).unwrap();
        assert_eq!(multi.head_dim, 64);
        assert_eq!(multi.local_theta, multi.global_theta);
        let inv = frequencies(multi.head_dim, multi.local_theta);
        assert_eq!(inv.len(), 32);
        assert_eq!(inv[0], 1.0);
        assert!((inv[16] - 0.0025).abs() < 1e-7);
    }

    #[test]
    fn invalid_architectures_are_rejected_before_loading_weights() {
        for (field, value) in [
            ("num_attention_heads", json!(0)),
            ("hidden_size", json!(756)),
            ("layer_types", json!([FULL])),
            ("rope_scaling", json!({"factor":2.0})),
            (
                "rope_parameters",
                json!({"full_attention":{"rope_type":"dynamic"}}),
            ),
        ] {
            let mut config = config();
            config[field] = value;
            assert!(Config::read(&config).is_err());
        }
    }
}
