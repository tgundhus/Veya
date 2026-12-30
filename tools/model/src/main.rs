#![forbid(unsafe_code)]
//! Convert a local sequential Veya checkpoint into a portable ONNX package.
mod encoder;
mod head;
mod onnx;
#[cfg(test)]
mod tests;
mod tokenizer;
mod weights;

use serde_json::Value;
use std::env;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use weights::Weights;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str =
    "veya-model export --checkpoint DIRECTORY --output NEW_DIRECTORY [--training] [--int8 [--per-channel]]

The input must be a local sequential ModernBERT checkpoint. Default weights
are FP32. Use --training to keep a separate trainable scorer and emit a
feature graph. Use --int8 for dynamic CPU quantization.
Add --per-channel for an independent weight scale per output channel.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Precision {
    Float,
    Tensor,
    Channel,
}

struct Options {
    checkpoint: PathBuf,
    output: PathBuf,
    training: bool,
    precision: Precision,
}

impl Options {
    fn parse() -> Result<Option<Self>> {
        let mut args = env::args_os().skip(1);
        match args.next().as_deref().and_then(|s| s.to_str()) {
            Some("export") => (),
            Some("-h" | "--help") => return Ok(None),
            _ => return Err(USAGE.into()),
        }
        let (mut checkpoint, mut output) = (None, None);
        let (mut training, mut int8, mut per_channel) = (false, false, false);
        while let Some(arg) = args.next() {
            let mut path = || -> Result<PathBuf> {
                let p = args.next().ok_or(USAGE)?;
                if p.is_empty() || p.to_string_lossy().starts_with("--") {
                    return Err(USAGE.into());
                }
                Ok(p.into())
            };
            match arg.to_str() {
                Some("--checkpoint") if checkpoint.is_none() => checkpoint = Some(path()?),
                Some("--output") if output.is_none() => output = Some(path()?),
                Some("--training") if !training => training = true,
                Some("--int8") if !int8 => int8 = true,
                Some("--per-channel") if !per_channel => per_channel = true,
                _ => return Err(USAGE.into()),
            }
        }
        Ok(Some(Self {
            checkpoint: checkpoint.ok_or(USAGE)?,
            output: output.ok_or(USAGE)?,
            training,
            precision: match (int8, per_channel) {
                (false, false) => Precision::Float,
                (true, false) => Precision::Tensor,
                (true, true) => Precision::Channel,
                (false, true) => return Err("--per-channel requires --int8".into()),
            },
        }))
    }
}

fn config(path: &Path) -> Result<(Value, Vec<u8>)> {
    let mut data = Vec::new();
    const LIMIT: u64 = 1024 * 1024;
    fs::File::open(path)?
        .take(LIMIT + 1)
        .read_to_end(&mut data)?;
    if data.len() > LIMIT as usize {
        return Err("checkpoint configuration exceeds 1 MiB".into());
    }
    let cfg: Value = serde_json::from_slice(&data)?;
    if !cfg.is_object() {
        return Err("expected checkpoint configuration object".into());
    }
    Ok((cfg, data))
}

fn validate(model: &Weights, encoder: &Value, cfg: &Value) -> Result<u64> {
    if cfg
        .get("option_layout")
        .is_some_and(|layout| layout != "sequential")
    {
        return Err("only sequential checkpoint layouts are supported".into());
    }
    for key in ["max_len", "head_max_len"] {
        if cfg
            .get(key)
            .is_some_and(|v| !matches!(v.as_u64(), Some(1..)))
        {
            return Err(format!("{key} must be a positive integer").into());
        }
    }
    // Preserve valid calibration data exactly, including legacy temperatures
    // below the runtime clamp. Reject invalid containers before exporting.
    let temperature = |value: &Value| {
        value
            .as_f64()
            .or_else(|| value.as_str()?.trim().parse().ok())
            .is_some_and(|t| t.is_finite() && t > 0.0)
    };
    if let Some(base) = cfg.get("temperature")
        && !base
            .as_array()
            .is_some_and(|v| v.len() == 3 && v.iter().all(temperature))
    {
        return Err("temperature needs three positive finite values".into());
    }
    if let Some(by_options) = cfg.get("temperature_by_options")
        && !by_options
            .as_object()
            .is_some_and(|v| v.values().all(temperature))
    {
        return Err("invalid temperature_by_options map".into());
    }
    let number = |key: &str, limit: usize| -> Result<usize> {
        encoder[key]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| (1..=limit).contains(n))
            .ok_or_else(|| format!("invalid encoder setting {key}").into())
    };
    let h = number("hidden_size", 65536)?;
    let layers = number("num_hidden_layers", 1024)?;
    let intermediate = number("intermediate_size", 1 << 20)?;
    let check = |key: &str, shape: &[usize]| -> Result<()> {
        if model.shape(key)? != shape {
            return Err(format!("unexpected dimensions for {key}").into());
        }
        Ok(())
    };
    let norm = |prefix: &str, bias: bool| -> Result<()> {
        check(&format!("{prefix}.weight"), &[h])?;
        if bias {
            check(&format!("{prefix}.bias"), &[h])?;
        }
        Ok(())
    };
    check(
        "encoder.embeddings.tok_embeddings.weight",
        &[number("vocab_size", 1 << 24)?, h],
    )?;
    let norm_bias = encoder["norm_bias"] == true;
    norm("encoder.embeddings.norm", norm_bias)?;
    norm("encoder.final_norm", norm_bias)?;
    for i in 0..layers {
        let p = format!("encoder.layers.{i}");
        check(&format!("{p}.attn.Wqkv.weight"), &[3 * h, h])?;
        check(&format!("{p}.attn.Wo.weight"), &[h, h])?;
        check(&format!("{p}.mlp.Wi.weight"), &[2 * intermediate, h])?;
        check(&format!("{p}.mlp.Wo.weight"), &[h, intermediate])?;
        norm(&format!("{p}.mlp_norm"), norm_bias)?;
        if i > 0 {
            norm(&format!("{p}.attn_norm"), norm_bias)?;
        }
    }
    let head_layers = head::setting(cfg, "head_layers", 2, 128)?;
    let choice = head::setting(cfg, "choice_adapter_width", 0, 1024)? as usize;
    let score = head::setting(cfg, "score_adapter_width", 0, 1024)? as usize;
    for i in 0..head_layers {
        let p = format!("head.layers.{i}");
        norm(&format!("{p}.norm1"), true)?;
        norm(&format!("{p}.norm2"), true)?;
        check(&format!("{p}.self_attn.in_proj_weight"), &[3 * h, h])?;
        check(&format!("{p}.self_attn.out_proj.weight"), &[h, h])?;
        check(&format!("{p}.linear1.weight"), &[4 * h, h])?;
        check(&format!("{p}.linear2.weight"), &[h, 4 * h])?;
        for (kind, width) in [("choice", choice), ("score", score)] {
            if width > 0 {
                let a = format!("{kind}_adapters.{i}");
                norm(&format!("{a}.0"), true)?;
                check(&format!("{a}.1.weight"), &[width, h])?;
                check(&format!("{a}.3.weight"), &[h, width])?;
            }
        }
    }
    check("type_emb.weight", &[3, h])?;
    norm("scorer.0", true)?;
    check("scorer.1.weight", &[h, h])?;
    check("scorer.3.weight", &[1, h])?;
    check("scorer.3.bias", &[1])?;
    check("act_head.0.weight", &[256, h + 4])?;
    check("act_head.2.weight", &[2, 256])?;
    if model.has("temperature") {
        check("temperature", &[3])?;
    }
    Ok(h as u64)
}

fn export(options: &Options) -> Result<()> {
    let root = &options.checkpoint;
    let dest = std::path::absolute(&options.output)?;
    if dest.try_exists()? {
        return Err("choose an unused output directory".into());
    }
    let (encoder, _) = config(&root.join("encoder/config.json"))?;
    let (cfg, config_bytes) = config(&root.join("rl_agent_config.json"))?;
    let parent = dest.parent().ok_or("invalid output directory")?;
    fs::create_dir_all(parent)?;
    let stage = tempfile::Builder::new()
        .prefix(".veya-export-")
        .tempdir_in(parent)?;
    let out = stage.path();
    let model = Weights::open(&root.join("model.safetensors"), out, options.training)?;
    let hidden = validate(&model, &encoder, &cfg)?;
    fs::create_dir(out.join("tokenizer"))?;
    let tokenizer = "tokenizer/tokenizer.json";
    tokenizer::copy(
        &root.join(tokenizer),
        &out.join(tokenizer),
        model.shape("encoder.embeddings.tok_embeddings.weight")?[0],
    )?;
    // Match Laya's special-token lookup and publish a single canonical copy.
    let special = "tokenizer/tokenizer_config.json";
    for path in [root.join(special), root.join("tokenizer_config.json")] {
        if path.try_exists()? {
            let (_, bytes) = config(&path)?;
            fs::write(out.join(special), bytes)?;
            break;
        }
    }
    // Preserve the validated calibration values exactly. Re-serialization can
    // round temperatures or reorder keys depending on workspace features.
    fs::write(out.join("rl_agent_config.json"), config_bytes)?;
    let mut graph = onnx::Graph::new(model, options.precision);
    let h = encoder::build(&mut graph, &encoder)?;
    let (logits, actions) = head::build(&mut graph, &encoder, &cfg, &h)?;
    graph.save(out, hidden, options.training, &logits, &actions)?;
    if dest.try_exists()? {
        return Err("output already exists".into());
    }
    fs::rename(out, &dest)?;
    // The temporary name no longer belongs to this process after publication.
    let _ = stage.keep();
    Ok(())
}

fn main() -> ExitCode {
    match Options::parse().and_then(|options| {
        if let Some(opts) = options {
            export(&opts)?;
            println!("Exported {}", opts.output.display());
        } else {
            println!("{USAGE}");
        }
        Ok(())
    }) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("veya-model: {err}");
            ExitCode::FAILURE
        }
    }
}
