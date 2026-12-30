//! Differentiable ModernBERT for one unpadded sequence. All activations stay on
//! the checkpoint device. Match the encoder and config in tools/model/src/encoder.rs.
use crate::{Result, Weights};
use candle_core::{D, DType, Tensor};
use serde_json::Value;

const FULL: &str = "full_attention";
const LOCAL: &str = "sliding_attention";

struct Config {
    heads: usize,
    head_dim: usize,
    norm_bias: bool,
    norm_eps: f32,
    attention_bias: bool,
    mlp_bias: bool,
    local_radius: usize,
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
            heads: heads as usize,
            head_dim: head_dim as usize,
            norm_bias: flag("norm_bias")?,
            norm_eps,
            attention_bias: flag("attention_bias")?,
            mlp_bias: flag("mlp_bias")?,
            local_radius: positive("local_attention", 128)? as usize / 2,
            global_theta: theta(cfg, FULL, "global_rope_theta", 160000.0)?,
            local_theta: theta(cfg, LOCAL, "local_rope_theta", 10000.0)?,
            sliding,
        })
    }
}

pub(crate) fn weight<'a>(weights: &'a Weights, name: &str) -> Result<&'a Tensor> {
    Ok(weights
        .get(name)
        .ok_or_else(|| format!("missing checkpoint parameter {name}"))?
        .as_tensor())
}

pub(crate) fn check_layer(
    weights: &Weights,
    prefix: &str,
    shape: &[usize],
    bias: bool,
) -> Result<()> {
    if weight(weights, &format!("{prefix}.weight"))?.dims() != shape
        || (bias && weight(weights, &format!("{prefix}.bias"))?.dims() != [shape[0]])
    {
        return Err(format!("invalid checkpoint dimensions for {prefix}").into());
    }
    Ok(())
}

pub(crate) fn validate(weights: &Weights, config: &Value) -> Result<usize> {
    let cfg = Config::read(config)?;
    let dimension = |key: &str, limit: u64| {
        config[key]
            .as_u64()
            .filter(|v| (1..=limit).contains(v))
            .map(|v| v as usize)
            .ok_or_else(|| format!("invalid encoder setting {key}"))
    };
    let vocab = dimension("vocab_size", 1 << 24)?;
    let intermediate = dimension("intermediate_size", 1 << 20)?;
    let h = cfg.heads * cfg.head_dim;
    check_layer(
        weights,
        "encoder.embeddings.tok_embeddings",
        &[vocab, h],
        false,
    )?;
    let norm = |name: &str| check_layer(weights, name, &[h], cfg.norm_bias);
    norm("encoder.embeddings.norm")?;
    norm("encoder.final_norm")?;
    for i in 0..cfg.sliding.len() {
        let p = format!("encoder.layers.{i}");
        if i > 0 {
            norm(&format!("{p}.attn_norm"))?;
        }
        norm(&format!("{p}.mlp_norm"))?;
        for (layer, shape, bias) in [
            ("attn.Wqkv", [3 * h, h], cfg.attention_bias),
            ("attn.Wo", [h, h], cfg.attention_bias),
            ("mlp.Wi", [2 * intermediate, h], cfg.mlp_bias),
            ("mlp.Wo", [h, intermediate], cfg.mlp_bias),
        ] {
            check_layer(weights, &format!("{p}.{layer}"), &shape, bias)?;
        }
    }
    Ok(h)
}

fn add_bias(weights: &Weights, x: Tensor, prefix: &str, bias: bool) -> Result<Tensor> {
    if !bias {
        return Ok(x);
    }
    let offset = weight(weights, &format!("{prefix}.bias"))?;
    if offset.dims() != [x.dim(D::Minus1)?] {
        return Err(format!("invalid bias shape for {prefix}").into());
    }
    Ok(x.broadcast_add(offset)?)
}

pub(crate) fn linear(weights: &Weights, x: &Tensor, prefix: &str, bias: bool) -> Result<Tensor> {
    let matrix = weight(weights, &format!("{prefix}.weight"))?;
    add_bias(weights, x.matmul(&matrix.t()?)?, prefix, bias)
}

pub(crate) fn norm(
    weights: &Weights,
    x: &Tensor,
    prefix: &str,
    bias: bool,
    eps: f32,
) -> Result<Tensor> {
    let scale = weight(weights, &format!("{prefix}.weight"))?;
    if scale.dims() != [x.dim(D::Minus1)?] {
        return Err(format!("invalid normalization shape for {prefix}").into());
    }
    let centered = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
    let variance = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let normalized = centered.broadcast_div(&(variance + f64::from(eps))?.sqrt()?)?;
    add_bias(weights, normalized.broadcast_mul(scale)?, prefix, bias)
}

pub(crate) fn gelu(x: &Tensor) -> Result<Tensor> {
    Ok(x.gelu_erf()?)
}

pub(crate) fn softmax(x: &Tensor) -> Result<Tensor> {
    // The row shift cancels in the quotient. No need to backprop through max.
    let shift = x.max_keepdim(D::Minus1)?.detach();
    let exp = x.broadcast_sub(&shift)?.exp()?;
    Ok(exp.broadcast_div(&exp.sum_keepdim(D::Minus1)?)?)
}

// [sequence, 3 * width] -> three [heads, sequence, head_dim] tensors.
pub(crate) fn split_qkv(x: &Tensor, heads: usize) -> Result<[Tensor; 3]> {
    let (length, packed) = x.dims2()?;
    if heads == 0 || packed == 0 || !packed.is_multiple_of(3) || !(packed / 3).is_multiple_of(heads)
    {
        return Err("invalid packed attention dimensions".into());
    }
    let qkv = x
        .reshape((length, 3, heads, packed / 3 / heads))?
        .permute((1, 2, 0, 3))?
        .contiguous()?;
    Ok([qkv.get(0)?, qkv.get(1)?, qkv.get(2)?])
}

fn frequencies(head_dim: usize, base: f32) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| base.powf((i * 2) as f32 / head_dim as f32).recip())
        .collect()
}

struct Attention {
    cos: Tensor,
    sin: Tensor,
    mask: Option<Tensor>,
}

impl Attention {
    fn new(cfg: &Config, positions: &Tensor, sliding: bool) -> Result<Self> {
        let base = if sliding {
            cfg.local_theta
        } else {
            cfg.global_theta
        };
        let inv = Tensor::from_vec(
            frequencies(cfg.head_dim, base),
            cfg.head_dim / 2,
            positions.device(),
        )?;
        let column = positions.unsqueeze(1)?;
        let phase = column.broadcast_mul(&inv)?;
        let phase = Tensor::cat(&[&phase, &phase], 1)?;
        // Both ends of the local window are inclusive. Full attention and
        // short sequences need no mask because the caller supplies no padding.
        let mask = if sliding && positions.dim(0)? > cfg.local_radius + 1 {
            let distance = column.broadcast_sub(positions)?.abs()?;
            let blocked = distance.gt(cfg.local_radius as f32)?.to_dtype(DType::F32)?;
            Some((blocked * f64::from(f32::MIN))?)
        } else {
            None
        };
        Ok(Self {
            cos: phase.cos()?,
            sin: phase.sin()?,
            mask,
        })
    }

    fn rotate(&self, x: &Tensor) -> Result<Tensor> {
        // Each coordinate rotates with its counterpart in the opposite half.
        let half = self.cos.dim(1)? / 2;
        let left = x.narrow(2, 0, half)?;
        let right = x.narrow(2, half, half)?.neg()?;
        let rotated = Tensor::cat(&[right, left], 2)?;
        Ok((x.broadcast_mul(&self.cos)? + rotated.broadcast_mul(&self.sin)?)?)
    }

    fn apply(&self, cfg: &Config, qkv: &Tensor) -> Result<Tensor> {
        let (length, packed) = qkv.dims2()?;
        let width = cfg.heads * cfg.head_dim;
        if packed != 3 * width {
            return Err("ModernBERT attention width differs from configuration".into());
        }
        let [q, k, v] = split_qkv(qkv, cfg.heads)?;
        let q = self.rotate(&q)?;
        let k = self.rotate(&k)?;
        let scale = (cfg.head_dim as f32).sqrt().recip();
        let mut scores = (q.matmul(&k.t()?)? * f64::from(scale))?;
        if let Some(mask) = &self.mask {
            scores = scores.broadcast_add(mask)?;
        }
        Ok(softmax(&scores)?
            .matmul(&v)?
            .transpose(0, 1)?
            .reshape((length, width))?)
    }
}

pub(crate) fn encode(weights: &Weights, config: &Value, ids: &[i64]) -> Result<Tensor> {
    let cfg = Config::read(config)?;
    let embedding = weight(weights, "encoder.embeddings.tok_embeddings.weight")?;
    let (vocab, width) = embedding.dims2()?;
    if width != cfg.heads * cfg.head_dim || embedding.dtype() != DType::F32 {
        return Err("expected a float32 embedding matrix with the configured width".into());
    }
    if ids.is_empty() || ids.iter().any(|&id| id < 0 || id as usize >= vocab) {
        return Err("expected a nonempty sequence of in-vocabulary token IDs".into());
    }

    let device = embedding.device();
    let tokens = Tensor::from_slice(ids, ids.len(), device)?;
    let normalize = |x: &Tensor, name: &str| norm(weights, x, name, cfg.norm_bias, cfg.norm_eps);
    let mut hidden = normalize(
        &embedding.index_select(&tokens, 0)?,
        "encoder.embeddings.norm",
    )?;
    let positions =
        Tensor::arange(0u32, u32::try_from(ids.len())?, device)?.to_dtype(DType::F32)?;
    let mut patterns = [None, None];
    for (index, &sliding) in cfg.sliding.iter().enumerate() {
        let slot = &mut patterns[sliding as usize];
        let pattern = match slot {
            Some(pattern) => pattern,
            None => slot.insert(Attention::new(&cfg, &positions, sliding)?),
        };
        let layer = format!("encoder.layers.{index}");
        // Only the first layer uses the already normalized embeddings directly.
        let input = if index == 0 {
            hidden.clone()
        } else {
            normalize(&hidden, &format!("{layer}.attn_norm"))?
        };
        let qkv = linear(
            weights,
            &input,
            &format!("{layer}.attn.Wqkv"),
            cfg.attention_bias,
        )?;
        let context = pattern.apply(&cfg, &qkv)?;
        let attention = linear(
            weights,
            &context,
            &format!("{layer}.attn.Wo"),
            cfg.attention_bias,
        )?;
        hidden = (&hidden + attention)?;

        let input = normalize(&hidden, &format!("{layer}.mlp_norm"))?;
        let wi = linear(weights, &input, &format!("{layer}.mlp.Wi"), cfg.mlp_bias)?;
        let (_, packed) = wi.dims2()?;
        if packed == 0 || !packed.is_multiple_of(2) {
            return Err("invalid ModernBERT gated feed-forward width".into());
        }
        let half = packed / 2;
        let gate = gelu(&wi.narrow(1, 0, half)?)?;
        let gated = (gate * wi.narrow(1, half, half)?)?;
        let mlp = linear(weights, &gated, &format!("{layer}.mlp.Wo"), cfg.mlp_bias)?;
        hidden = (&hidden + mlp)?;
    }
    normalize(&hidden, "encoder.final_norm")
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};
    use serde_json::json;

    const EMBEDDING: &str = "encoder.embeddings.tok_embeddings.weight";
    const IDS: &[i64] = &[0, 1, 2, 3];

    fn matrix(rows: usize, columns: usize) -> Result<Var> {
        let values = (0..rows * columns)
            .map(|i| ((i * i + 17 * i + 1) % 101) as f32 * 0.005 - 0.25)
            .collect();
        Ok(Var::from_vec(values, (rows, columns), &Device::Cpu)?)
    }

    fn fixture(kinds: &[&str], bias: bool) -> Result<(Value, Weights)> {
        let config = json!({
            "model_type": "modernbert", "hidden_size": 8, "num_attention_heads": 2,
            "vocab_size": 5, "intermediate_size": 6,
            "num_hidden_layers": kinds.len(), "layer_types": kinds, "local_attention": 2,
            "norm_bias": bias, "attention_bias": bias, "mlp_bias": bias
        });
        let mut weights = Weights::new();
        weights.insert(EMBEDDING.into(), matrix(5, 8)?);
        let mut norms = vec![
            "encoder.embeddings.norm".to_owned(),
            "encoder.final_norm".to_owned(),
        ];
        for i in 0..kinds.len() {
            let layer = format!("encoder.layers.{i}");
            if i != 0 {
                norms.push(format!("{layer}.attn_norm"));
            }
            norms.push(format!("{layer}.mlp_norm"));
            for (name, rows, columns) in [
                ("attn.Wqkv", 24, 8),
                ("attn.Wo", 8, 8),
                ("mlp.Wi", 12, 8),
                ("mlp.Wo", 8, 6),
            ] {
                weights.insert(format!("{layer}.{name}.weight"), matrix(rows, columns)?);
                if bias {
                    weights.insert(
                        format!("{layer}.{name}.bias"),
                        Var::zeros(rows, DType::F32, &Device::Cpu)?,
                    );
                }
            }
        }
        for prefix in norms {
            weights.insert(
                format!("{prefix}.weight"),
                Var::ones(8, DType::F32, &Device::Cpu)?,
            );
            if bias {
                weights.insert(
                    format!("{prefix}.bias"),
                    Var::zeros(8, DType::F32, &Device::Cpu)?,
                );
            }
        }
        Ok((config, weights))
    }

    #[test]
    fn preflight_matches_vocab_and_mlp_to_metadata() -> Result<()> {
        let (config, mut weights) = fixture(&[FULL, LOCAL], true)?;
        assert_eq!(validate(&weights, &config)?, 8);
        for key in ["vocab_size", "intermediate_size"] {
            let mut wrong = config.clone();
            wrong[key] = json!(7);
            assert!(validate(&weights, &wrong).is_err());
        }
        weights.remove("encoder.layers.1.mlp.Wi.bias");
        assert!(validate(&weights, &config).is_err());
        Ok(())
    }

    #[test]
    fn gradients_reach_both_attention_patterns_and_match_a_finite_difference() -> Result<()> {
        let (config, weights) = fixture(&[FULL, LOCAL], true)?;
        let loss = || -> Result<Tensor> {
            let out = encode(&weights, &config, IDS)?;
            assert_eq!(out.dims(), [4, 8]);
            Ok(out.get(0)?.get(1)?)
        };
        let grads = loss()?.backward()?;
        for (name, parameter) in &weights {
            let grad = grads
                .get(parameter)
                .unwrap_or_else(|| panic!("no gradient for {name}"));
            assert_eq!(grad.dims(), parameter.dims());
            let values = grad.flatten_all()?.to_vec1::<f32>()?;
            assert!(values.iter().all(|x| x.is_finite()), "{name}");
            assert!(values.iter().any(|&x| x != 0.0), "{name}");
        }

        // Check the strongest first-layer query component through both residual blocks.
        let qkv = &weights["encoder.layers.0.attn.Wqkv.weight"];
        let grad = grads.get(qkv).unwrap().flatten_all()?.to_vec1::<f32>()?;
        let (index, &analytic) = grad[..64]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .unwrap();
        let values = qkv.flatten_all()?.to_vec1::<f32>()?;
        let at = |offset: f32| -> Result<f32> {
            let mut shifted = values.clone();
            shifted[index] += offset;
            qkv.set(&Tensor::from_vec(shifted, (24, 8), &Device::Cpu)?)?;
            Ok(loss()?.to_scalar::<f32>()?)
        };
        let numerical = (at(0.002)? - at(-0.002)?) / 0.004;
        assert!(
            (analytic - numerical).abs() < 0.002,
            "{analytic} vs {numerical}"
        );
        Ok(())
    }

    #[test]
    fn local_attention_gradients_include_the_boundary_and_exclude_distant_keys() -> Result<()> {
        for kind in [LOCAL, FULL] {
            let (cfg, weights) = fixture(&[kind], false)?;
            let loss = encode(&weights, &cfg, IDS)?.get(0)?.get(1)?;
            let gradients = loss.backward()?;
            let rows = gradients
                .get(&weights[EMBEDDING])
                .unwrap()
                .to_vec2::<f32>()?;
            assert!(rows[1].iter().any(|&v| v != 0.0));
            assert_eq!(rows[2].iter().any(|&v| v != 0.0), kind == FULL);
            assert_eq!(rows[4], [0.0; 8]);
        }
        Ok(())
    }

    #[test]
    fn rotary_pairs_opposite_halves_with_layer_specific_frequencies() -> Result<()> {
        let (mut config, _) = fixture(&[FULL, LOCAL], false)?;
        config["rope_parameters"] = json!({
            "full_attention": {"rope_theta": 1},
            "sliding_attention": {"rope_theta": 4}
        });
        let cfg = Config::read(&config)?;
        let positions = Tensor::new(&[0f32, 1.], &Device::Cpu)?;
        let x = Tensor::new(&[[[0f32, 1., 0., 0.]; 2]], &Device::Cpu)?;
        for (sliding, angle) in [(false, 1f32), (true, 0.5)] {
            let pattern = Attention::new(&cfg, &positions, sliding)?;
            let rotated = pattern.rotate(&x)?.get(0)?.to_vec2::<f32>()?;
            assert_eq!(rotated[0], [0., 1., 0., 0.]);
            assert!((rotated[1][1] - angle.cos()).abs() < 1e-6);
            assert!((rotated[1][3] - angle.sin()).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn one_token_needs_no_padding_and_invalid_ids_fail_before_lookup() -> Result<()> {
        let (cfg, weights) = fixture(&[LOCAL], false)?;
        assert_eq!(encode(&weights, &cfg, &[1])?.dims(), [1, 8]);
        for ids in [&[][..], &[-1], &[5]] {
            assert!(encode(&weights, &cfg, ids).is_err());
        }
        Ok(())
    }
}
