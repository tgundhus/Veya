//! Differentiable counterpart of the sequential ONNX head. Each training
//! example is unpadded, so every token attends to the entire sequence.
use crate::encoder::{check_layer, gelu, linear, norm, softmax, split_qkv, weight};
use crate::{Result, Weights};
use candle_core::Tensor;
use serde_json::Value;

const EPSILON: f32 = 1e-5;

// Both task adapters and the final scorer have the same normalized MLP.
fn projection(weights: &Weights, x: &Tensor, prefix: &str, inner: usize) -> Result<Tensor> {
    let x = norm(weights, x, &format!("{prefix}.0"), true, EPSILON)?;
    let x = linear(weights, &x, &format!("{prefix}.1"), true)?;
    if x.dim(1)? != inner {
        return Err(format!("incorrect intermediate width for {prefix}").into());
    }
    let x = gelu(&x)?;
    linear(weights, &x, &format!("{prefix}.3"), true)
}

fn layer(weights: &Weights, x: &Tensor, index: usize, heads: usize) -> Result<Tensor> {
    let (length, width) = x.dims2()?;
    let size = width / heads;
    let p = format!("head.layers.{index}");
    let input = norm(weights, x, &format!("{p}.norm1"), true, EPSILON)?;
    let packed = weight(weights, &format!("{p}.self_attn.in_proj_weight"))?;
    let bias = weight(weights, &format!("{p}.self_attn.in_proj_bias"))?;
    if packed.dims() != [3 * width, width] || bias.dims() != [3 * width] {
        return Err(format!("invalid attention projection in {p}").into());
    }
    let qkv = input.matmul(&packed.t()?)?.broadcast_add(bias)?;
    let [q, k, v] = split_qkv(&qkv, heads)?;
    let q = (q * f64::from((size as f32).sqrt().recip()))?;
    let attention = softmax(&q.matmul(&k.t()?)?)?;
    let values = attention
        .matmul(&v)?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((length, width))?;
    let attended = linear(weights, &values, &format!("{p}.self_attn.out_proj"), true)?;
    let residual = (x + attended)?;
    let y = norm(weights, &residual, &format!("{p}.norm2"), true, EPSILON)?;
    let y = linear(weights, &y, &format!("{p}.linear1"), true)?.relu()?;
    if y.dim(1)? != 4 * width {
        return Err(format!("invalid feed-forward width in {p}").into());
    }
    Ok((residual + linear(weights, &y, &format!("{p}.linear2"), true)?)?)
}

fn setting(config: &Value, name: &str, default: usize, max: usize) -> Result<usize> {
    match config.get(name) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .filter(|&value| value <= max as u64)
            .map(|value| value as usize)
            .ok_or_else(|| format!("invalid decision head setting {name}").into()),
    }
}

struct Geometry {
    heads: usize,
    layers: usize,
    choice: usize,
    score: usize,
}

fn geometry(config: &Value, width: usize) -> Result<Geometry> {
    // The decision head has its own attention geometry, independent of the encoder.
    let heads = (width / 64).max(1);
    let layers = setting(config, "head_layers", 2, 128)?;
    let choice = setting(config, "choice_adapter_width", 0, 1024)?;
    let score = setting(config, "score_adapter_width", 0, 1024)?;
    if !config.is_object()
        || config
            .get("option_layout")
            .is_some_and(|v| v != "sequential")
        || !(1..=65_536).contains(&width)
        || !width.is_multiple_of(heads)
        || (layers == 0 && (choice != 0 || score != 0))
    {
        return Err("invalid sequential decision head configuration".into());
    }
    Ok(Geometry {
        heads,
        layers,
        choice,
        score,
    })
}

// Training may only exercise one task and never scores the action head.
// Check all configured paths so the checkpoint can still be exported.
pub(crate) fn validate(weights: &Weights, config: &Value, h: usize) -> Result<()> {
    let dims = geometry(config, h)?;
    let layer = |name: &str, shape: &[usize]| check_layer(weights, name, shape, true);
    check_layer(weights, "type_emb", &[3, h], false)?;
    for index in 0..dims.layers {
        let p = format!("head.layers.{index}");
        layer(&format!("{p}.norm1"), &[h])?;
        layer(&format!("{p}.norm2"), &[h])?;
        let packed = format!("{p}.self_attn.in_proj");
        if weight(weights, &format!("{packed}_weight"))?.dims() != [3 * h, h]
            || weight(weights, &format!("{packed}_bias"))?.dims() != [3 * h]
        {
            return Err(format!("invalid attention projection in {p}").into());
        }
        layer(&format!("{p}.self_attn.out_proj"), &[h, h])?;
        layer(&format!("{p}.linear1"), &[4 * h, h])?;
        layer(&format!("{p}.linear2"), &[h, 4 * h])?;
        for (kind, inner) in [("choice", dims.choice), ("score", dims.score)] {
            if inner > 0 {
                let adapter = format!("{kind}_adapters.{index}");
                layer(&format!("{adapter}.0"), &[h])?;
                layer(&format!("{adapter}.1"), &[inner, h])?;
                layer(&format!("{adapter}.3"), &[h, inner])?;
            }
        }
    }
    layer("scorer.0", &[h])?;
    layer("scorer.1", &[h, h])?;
    layer("scorer.3", &[1, h])?;
    layer("act_head.0", &[256, h + 4])?;
    layer("act_head.2", &[2, 256])?;
    if weights.get("temperature").is_some_and(|v| v.dims() != [3]) {
        return Err("invalid temperature tensor".into());
    }
    Ok(())
}

pub(crate) fn logits(
    weights: &Weights,
    config: &Value,
    encoded: &Tensor,
    positions: &[i64],
    qtype: i64,
) -> Result<Tensor> {
    let (length, width) = encoded.dims2()?;
    let Geometry {
        heads,
        layers,
        choice,
        score,
    } = geometry(config, width)?;
    if !(0..3).contains(&qtype)
        || positions.is_empty()
        || positions.iter().any(|&p| p < 0 || p as usize >= length)
    {
        return Err("invalid question type or marker position".into());
    }
    let embeddings = weight(weights, "type_emb.weight")?;
    if embeddings.dims() != [3, width] || weight(weights, "scorer.3.weight")?.dims() != [1, width] {
        return Err("invalid decision embedding or scorer shape".into());
    }
    let embedding = embeddings.narrow(0, qtype as usize, 1)?;
    let mut hidden = encoded.broadcast_add(&embedding)?;
    let adapter = match qtype {
        0 if choice != 0 => Some(("choice", choice)),
        1 if score != 0 => Some(("score", score)),
        _ => None,
    };
    for i in 0..layers {
        if let Some((kind, inner)) = adapter {
            let correction = projection(weights, &hidden, &format!("{kind}_adapters.{i}"), inner)?;
            hidden = (hidden + correction)?;
        }
        hidden = layer(weights, &hidden, i, heads)?;
    }
    let ids = Tensor::new(positions, hidden.device())?;
    let markers = hidden.index_select(&ids, 0)?;
    Ok(projection(weights, &markers, "scorer", width)?.squeeze(1)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Var};
    use serde_json::json;

    fn fixture() -> Result<(Weights, Var)> {
        let cpu = &Device::Cpu;
        let mut w = Weights::new();
        w.insert(
            "type_emb.weight".into(),
            Var::zeros((3, 4), DType::F32, cpu)?,
        );
        for prefix in [
            "scorer.0",
            "head.layers.0.norm1",
            "head.layers.0.norm2",
            "choice_adapters.0.0",
            "score_adapters.0.0",
        ] {
            w.insert(format!("{prefix}.weight"), Var::ones(4, DType::F32, cpu)?);
            w.insert(format!("{prefix}.bias"), Var::zeros(4, DType::F32, cpu)?);
        }
        for (prefix, rows, cols) in [
            ("scorer.1.", 4, 4),
            ("scorer.3.", 1, 4),
            ("act_head.0.", 256, 8),
            ("act_head.2.", 2, 256),
            ("head.layers.0.self_attn.in_proj_", 12, 4),
            ("head.layers.0.self_attn.out_proj.", 4, 4),
            ("head.layers.0.linear1.", 16, 4),
            ("head.layers.0.linear2.", 4, 16),
            ("choice_adapters.0.1.", 2, 4),
            ("choice_adapters.0.3.", 4, 2),
            ("score_adapters.0.1.", 2, 4),
            ("score_adapters.0.3.", 4, 2),
        ] {
            let values = (0..rows * cols)
                .map(|i| if (i / cols) % 4 == i % cols { 1f32 } else { 0. })
                .collect();
            w.insert(
                format!("{prefix}weight"),
                Var::from_vec(values, (rows, cols), cpu)?,
            );
            w.insert(format!("{prefix}bias"), Var::zeros(rows, DType::F32, cpu)?);
        }
        let encoded = Var::new(
            &[
                [1f32, -1., 1., -1.],
                [0.2, 0.5, -0.25, 0.75],
                [-1., 1., -1., 1.],
            ],
            cpu,
        )?;
        Ok((w, encoded))
    }

    #[test]
    fn preflight_checks_frozen_and_unobserved_layers() -> Result<()> {
        let (mut weights, _) = fixture()?;
        let config = json!({"head_layers":1, "choice_adapter_width":2, "score_adapter_width":2});
        validate(&weights, &config, 4)?;
        for key in [
            "act_head.0.weight",
            "act_head.2.bias",
            "score_adapters.0.1.weight",
            "choice_adapters.0.3.bias",
        ] {
            let previous = weights.remove(key).unwrap();
            assert!(validate(&weights, &config, 4).is_err(), "{key}");
            weights.insert(key.into(), previous);
        }
        weights.insert(
            "act_head.0.weight".into(),
            Var::zeros((256, 7), DType::F32, &Device::Cpu)?,
        );
        assert!(validate(&weights, &config, 4).is_err());
        Ok(())
    }

    #[test]
    fn scorer_preserves_marker_order_and_raw_gelu_logits() -> Result<()> {
        let (weights, encoded) = fixture()?;
        let config = json!({"head_layers": 0});
        let scores = logits(&weights, &config, &encoded, &[2, 0], 2)?.to_vec1::<f32>()?;
        // Identity scorer followed by selection of the first channel.
        // Exact GELU at +/- 1/sqrt(1+epsilon) differs from the tanh approximation.
        assert!((scores[0] + 0.158656).abs() < 1e-5);
        assert!((scores[1] - 0.841339).abs() < 1e-5);
        for (positions, kind) in [(&[-1][..], 0), (&[3], 1), (&[], 2), (&[0], 3)] {
            assert!(logits(&weights, &config, &encoded, positions, kind).is_err());
        }
        Ok(())
    }

    #[test]
    fn gradients_reach_the_encoder_and_only_the_selected_adapter() -> Result<()> {
        let (weights, encoded) = fixture()?;
        let config = json!({"head_layers": 1, "choice_adapter_width": 2, "score_adapter_width": 2});
        for kind in 0..3 {
            let scores = logits(&weights, &config, &encoded, &[0, 2], kind)?;
            let gradients = scores.sqr()?.sum_all()?.backward()?;
            let active = |variable: &Var| -> Result<bool> {
                let Some(gradient) = gradients.get(variable) else {
                    return Ok(false);
                };
                let energy = gradient.sqr()?.sum_all()?.to_scalar::<f32>()?;
                assert!(energy.is_finite());
                Ok(energy > 0.)
            };
            assert!(active(&encoded)?);
            assert!(active(&weights["type_emb.weight"])?);
            assert!(active(&weights["head.layers.0.self_attn.in_proj_weight"])?);
            assert!(active(&weights["scorer.3.weight"])?);
            assert_eq!(active(&weights["choice_adapters.0.3.weight"])?, kind == 0);
            assert_eq!(active(&weights["score_adapters.0.3.weight"])?, kind == 1);
        }
        Ok(())
    }
}
