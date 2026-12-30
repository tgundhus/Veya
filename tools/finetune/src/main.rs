#![forbid(unsafe_code)]

mod encoder;
mod head;
mod parallel;

use candle_core::{DType, Device, Tensor, Var, safetensors};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    env, fs,
    path::{Path, PathBuf},
    process::ExitCode,
};
use veya_train::Item;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
type Weights = BTreeMap<String, Var>;

const HELP: &str = "veya-finetune --checkpoint DIR --data FILE --output NEW_DIR
    [--validation FILE] [--epochs 1] [--rate 0.0001] [--devices cpu|cuda:0,1]";

fn devices(spec: &str) -> Result<Vec<Device>> {
    if spec == "cpu" {
        return Ok(vec![Device::Cpu]);
    }
    let ids = spec
        .strip_prefix("cuda:")
        .ok_or(HELP)?
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if ids.is_empty()
        || ids.len() > 64
        || ids.iter().enumerate().any(|(i, id)| ids[..i].contains(id))
    {
        return Err("choose distinct CUDA device indices".into());
    }
    ids.into_iter().map(|i| Ok(Device::new_cuda(i)?)).collect()
}

struct Options {
    checkpoint: PathBuf,
    data: PathBuf,
    validation: Option<PathBuf>,
    output: PathBuf,
    epochs: usize,
    rate: f64,
    devices: String,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = std::ffi::OsString>) -> Result<Self> {
        let mut params = BTreeMap::new();
        while let Some(raw) = args.next() {
            let key = raw.into_string().map_err(|_| HELP)?;
            let value = args.next().filter(|v| !v.is_empty()).ok_or(HELP)?;
            if !matches!(
                key.as_str(),
                "--checkpoint"
                    | "--data"
                    | "--validation"
                    | "--output"
                    | "--epochs"
                    | "--rate"
                    | "--devices"
            ) || params.insert(key, value).is_some()
            {
                return Err(HELP.into());
            }
        }
        let text = |key: &str| params.get(key).map(|v| v.to_str().ok_or(HELP)).transpose();
        let epochs = text("--epochs")?.unwrap_or("1").parse()?;
        let rate: f64 = text("--rate")?.unwrap_or("0.0001").parse()?;
        if !(1..=10000).contains(&epochs) || !rate.is_finite() || rate <= 0.0 {
            return Err(HELP.into());
        }
        Ok(Self {
            checkpoint: params.get("--checkpoint").ok_or(HELP)?.into(),
            data: params.get("--data").ok_or(HELP)?.into(),
            validation: params.get("--validation").map(PathBuf::from),
            output: std::path::absolute(params.get("--output").ok_or(HELP)?)?,
            epochs,
            rate,
            devices: text("--devices")?.unwrap_or("cpu").into(),
        })
    }
}

fn destination(checkpoint: &Path, output: &Path) -> Result<PathBuf> {
    let root = checkpoint.canonicalize()?;
    let parent = output.parent().ok_or(HELP)?.canonicalize()?;
    if !root.is_dir() || !parent.is_dir() || parent.starts_with(root) {
        return Err("choose an existing parent outside the input checkpoint".into());
    }
    let path = parent.join(output.file_name().ok_or(HELP)?);
    // A dangling link still occupies the destination.
    match path.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(path),
        Err(e) => Err(e.into()),
        Ok(_) => Err("choose a new output directory".into()),
    }
}

fn publish(stage: tempfile::TempDir, root: &Path, output: &Path) -> Result<()> {
    if destination(root, output)? != output {
        return Err("destination changed during training".into());
    }
    fs::rename(stage.path(), output)?;
    let _ = stage.keep();
    Ok(())
}

fn validate_config(config: &Value) -> Result<()> {
    if !config.is_object()
        || ["max_len", "head_max_len"].iter().any(|key| {
            config
                .get(*key)
                .is_some_and(|v| !matches!(v.as_u64(), Some(1..)))
        })
    {
        return Err("invalid decision settings or sequence limits".into());
    }
    // Match the exporter, including numeric strings in older checkpoints.
    let valid = |v: &Value| {
        v.as_f64()
            .or_else(|| v.as_str()?.trim().parse().ok())
            .is_some_and(|t| t.is_finite() && t > 0.)
    };
    if config.get("temperature").is_some_and(|v| {
        v.as_array()
            .is_none_or(|rows| rows.len() != 3 || !rows.iter().all(valid))
    }) || config
        .get("temperature_by_options")
        .is_some_and(|v| v.as_object().is_none_or(|map| !map.values().all(valid)))
    {
        return Err("invalid checkpoint temperature settings".into());
    }
    Ok(())
}

fn read_weights(path: &Path, device: &Device) -> Result<Weights> {
    let file = veya_train::regular(path, "model.safetensors").map_err(|e| e.to_string())?;
    safetensors::load(file, device)?
        .into_iter()
        .map(|(key, tensor)| {
            if !matches!(tensor.dtype(), DType::F32 | DType::F16 | DType::BF16) {
                return Err(format!("unsupported weight dtype for {key}").into());
            }
            Ok((key, Var::from_tensor(&tensor.to_dtype(DType::F32)?)?))
        })
        .collect()
}

fn cross_entropy(logits: &Tensor, target: &[f32]) -> Result<Tensor> {
    if logits.rank() != 1
        || target.len() != logits.dim(0)?
        || target.len() < 2
        || target.iter().any(|p| !p.is_finite() || *p < 0.)
        || (target.iter().sum::<f32>() - 1.).abs() > 1e-4
    {
        return Err("invalid target distribution".into());
    }
    let target = Tensor::new(target, logits.device())?;
    let shift = logits.max(0)?.detach();
    let centered = logits.broadcast_sub(&shift)?;
    Ok(centered
        .exp()?
        .sum_all()?
        .log()?
        .sub(&centered.mul(&target)?.sum_all()?)?)
}

fn loss(weights: &Weights, item: &Item, encoder: &Value, config: &Value) -> Result<Tensor> {
    let sequence = encoder::encode(weights, encoder, &item.ids)?;
    let logits = head::logits(weights, config, &sequence, &item.positions, item.qtype)?;
    cross_entropy(&logits, &item.target)
}

fn evaluate(weights: &Weights, items: &[Item], encoder: &Value, config: &Value) -> Result<f64> {
    let mut total = 0.;
    for item in items {
        total += f64::from(loss(weights, item, encoder, config)?.to_scalar::<f32>()?);
    }
    if !total.is_finite() || items.is_empty() {
        return Err("empty validation set or non-finite evaluation loss".into());
    }
    Ok(total / items.len() as f64)
}

fn run(opt: Options) -> Result<()> {
    let root = &opt.checkpoint;
    let output = destination(root, &opt.output)?;
    let parent = output.parent().ok_or(HELP)?;
    let stage = tempfile::Builder::new()
        .prefix(".veya-fit-")
        .tempdir_in(parent)?;
    let dir = stage.path();
    fs::create_dir(dir.join("tokenizer"))?;
    fs::create_dir(dir.join("encoder"))?;
    for (name, limit) in [
        ("encoder/config.json", 1 << 20),
        ("rl_agent_config.json", 1 << 20),
        ("tokenizer/tokenizer.json", 128 << 20),
    ] {
        let file = veya_train::regular(root, name).map_err(|e| e.to_string())?;
        if file.metadata()?.len() > limit {
            return Err(format!("oversized checkpoint file {name}").into());
        }
        fs::copy(file, dir.join(name))?;
    }
    if let Some(file) = veya_train::tokenizer_config(root).map_err(|e| e.to_string())? {
        fs::copy(file, dir.join(veya_train::TOKENIZER_CONFIG))?;
    }
    // Train against the exact metadata and tokenizer we will publish.
    let encoder = serde_json::from_slice(&fs::read(dir.join("encoder/config.json"))?)?;
    let config = serde_json::from_slice(&fs::read(dir.join("rl_agent_config.json"))?)?;
    validate_config(&config)?;
    let data = veya_train::load(dir, &opt.data, 0.).map_err(|e| e.to_string())?;
    let validation = if let Some(path) = &opt.validation {
        if fs::canonicalize(path)? == fs::canonicalize(&opt.data)? {
            return Err("use separate training and validation samples".into());
        }
        veya_train::compatible_csv(&opt.data, path).map_err(|e| e.to_string())?;
        Some(veya_train::load(dir, path, 0.).map_err(|e| e.to_string())?)
    } else {
        None
    };
    let devices = devices(&opt.devices)?;
    if data.len() < devices.len() {
        return Err("provide at least one example per device".into());
    }
    let mut weights = read_weights(root, &devices[0])?;
    let check = |weights: &Weights| {
        let width = encoder::validate(weights, &encoder)?;
        head::validate(weights, &config, width)
    };
    check(&weights)?;
    let heldout = |weights: &Weights| {
        validation
            .as_ref()
            .map(|items| evaluate(weights, items, &encoder, &config))
            .transpose()
    };
    let before = heldout(&weights)?;
    let mut history = Vec::new();
    for _ in 0..opt.epochs {
        history.push(parallel::step(
            &mut weights,
            &devices,
            &data,
            &encoder,
            &config,
            opt.rate,
        )?);
    }
    let after = evaluate(&weights, &data, &encoder, &config)?;
    if after >= history[0] {
        return Err("training loss did not improve; no checkpoint published".into());
    }
    let val = heldout(&weights)?;
    let report = json!({"examples":data.len(),"devices":opt.devices,"learning_rate":opt.rate,
        "pre_step_loss":history,"final_loss":after,"validation_before":before,"validation_after":val});
    let tensors: HashMap<_, _> = weights
        .into_iter()
        .map(|(name, v)| (name, v.as_tensor().detach()))
        .collect();
    safetensors::save(&tensors, dir.join("model.safetensors"))?;
    drop(tensors);
    let reloaded = read_weights(dir, &devices[0])?;
    check(&reloaded)?;
    let roundtrip = evaluate(&reloaded, &data, &encoder, &config)?;
    if (roundtrip - after).abs() > 1e-5 * after.max(1.) {
        return Err("saved model failed verification".into());
    }
    fs::write(dir.join("fit.json"), serde_json::to_vec_pretty(&report)?)?;
    publish(stage, root, &output)?;
    println!("{report}");
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1).peekable();
    if args.peek().is_some_and(|v| v == "--help") {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    match Options::parse(args).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_metadata_must_be_exportable() {
        assert!(validate_config(&json!({"temperature":[1,"1.2",0.25]})).is_ok());
        for bad in [
            json!({"max_len":0}),
            json!({"temperature":[1,2]}),
            json!({"temperature_by_options":{"choice:2":"NaN"}}),
            json!({"temperature":[1,0,1]}),
        ] {
            assert!(validate_config(&bad).is_err());
        }
    }

    #[test]
    fn output_must_stay_separate_and_unused_until_publication() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let source = temp.path().join("source");
        fs::create_dir(&source)?;
        assert!(destination(&source, &source.join("new")).is_err());
        let output = destination(&source, &temp.path().join("result"))?;
        let stage = tempfile::tempdir_in(temp.path())?;
        fs::create_dir(&output)?;
        fs::write(output.join("original"), "untouched")?;
        assert!(publish(stage, &source, &output).is_err());
        assert_eq!(fs::read_to_string(output.join("original"))?, "untouched");
        let fresh = destination(&source, &temp.path().join("fresh"))?;
        let stage = tempfile::tempdir_in(temp.path())?;
        fs::write(stage.path().join("fit.json"), "{}")?;
        publish(stage, &source, &fresh)?;
        assert_eq!(fs::read_to_string(fresh.join("fit.json"))?, "{}");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn reject_dangling_output_and_aliases_into_the_source() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let source = temp.path().join("source");
        let alias = temp.path().join("alias");
        let dangling = temp.path().join("dangling");
        fs::create_dir(&source)?;
        std::os::unix::fs::symlink(&source, &alias)?;
        std::os::unix::fs::symlink(temp.path().join("missing"), &dangling)?;
        assert!(destination(&source, &alias.join("output")).is_err());
        assert!(destination(&source, &dangling).is_err());
        Ok(())
    }

    #[test]
    fn stable_cross_entropy_backpropagates() -> Result<()> {
        let logits = Var::new(&[1000f32, 1000.], &Device::Cpu)?;
        let value = cross_entropy(logits.as_tensor(), &[0., 1.])?;
        assert!((value.to_scalar::<f32>()? - std::f32::consts::LN_2).abs() < 1e-5);
        let gradients = value.backward()?;
        assert_eq!(
            gradients
                .get(logits.as_tensor())
                .unwrap()
                .to_vec1::<f32>()?,
            [0.5, -0.5]
        );
        assert!(cross_entropy(logits.as_tensor(), &[0., 0.]).is_err());
        Ok(())
    }

    #[test]
    fn invalid_devices_and_duplicate_options_fail_before_training() {
        assert!(devices("cuda:0,0").is_err());
        assert!(devices("gpu").is_err());
        assert!(
            Options::parse(
                [
                    "--checkpoint",
                    "a",
                    "--data",
                    "b",
                    "--output",
                    "c",
                    "--rate",
                    "NaN"
                ]
                .map(Into::into)
                .into_iter()
            )
            .is_err()
        );
        assert!(
            Options::parse(
                [
                    "--checkpoint",
                    "a",
                    "--data",
                    "b",
                    "--output",
                    "c",
                    "--data",
                    "d"
                ]
                .map(Into::into)
                .into_iter()
            )
            .is_err()
        );
    }
}
