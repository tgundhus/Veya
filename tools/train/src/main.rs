#![forbid(unsafe_code)]
mod dataset;
mod fit;
mod model;

use model::Head;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    env,
    ffi::OsString,
    fs,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const HELP: &str = "veya-train --model DIR --runtime LIB --data FILE --output NEW_DIR
  --validation FILE   Evaluate a separate labeled file before and after training
  --emit-calibration  Write validation logits and targets to calibration.jsonl
  --loss NAME         soft-ce (default) or rlcd
  --epochs N          Maximum full-batch steps (default 5)
  --learning-rate X   Initial step size, clipped to unit gradient norm (default 0.01)
  --threads N         Number of CPU threads (default 4)
  --share-frozen      Hard-link the immutable model.onnx.data on the same volume

Input is a local Veya export made with --training, or a previous trainer output.
The optimizer trains the final scorer on fixed features. It never edits the input.";

struct Options {
    model: PathBuf,
    runtime: PathBuf,
    data: PathBuf,
    validation: Option<PathBuf>,
    output: PathBuf,
    loss: String,
    epochs: usize,
    rate: f64,
    threads: usize,
    share: bool,
    calibration: bool,
}

impl Options {
    fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self> {
        let mut args = args.into_iter();
        let mut fields = BTreeMap::new();
        while let Some(key) = args.next() {
            let key = key.into_string().map_err(|_| "invalid option")?;
            let value = match key.as_str() {
                "--model" | "--runtime" | "--data" | "--validation" | "--output" | "--epochs"
                | "--learning-rate" | "--threads" | "--loss" => args
                    .next()
                    .filter(|v| !v.is_empty() && !v.to_string_lossy().starts_with("--"))
                    .ok_or("missing option value")?,
                "--share-frozen" | "--emit-calibration" => OsString::new(),
                _ => return Err("unknown option, see --help".into()),
            };
            if fields.insert(key, value).is_some() {
                return Err("duplicate option".into());
            }
        }
        let path = |name: &str| -> Result<PathBuf> {
            Ok(PathBuf::from(
                fields.get(name).ok_or_else(|| format!("missing {name}"))?,
            ))
        };
        let option = |name: &str, default: &str| {
            fields
                .get(name)
                .map_or_else(|| default.to_owned(), |x| x.to_string_lossy().into_owned())
        };
        let result = Self {
            model: path("--model")?,
            runtime: path("--runtime")?,
            data: path("--data")?,
            validation: fields.get("--validation").map(PathBuf::from),
            output: std::path::absolute(path("--output")?)?,
            loss: option("--loss", "soft-ce"),
            epochs: option("--epochs", "5").parse()?,
            threads: option("--threads", "4").parse()?,
            rate: option("--learning-rate", "0.01").parse()?,
            share: fields.contains_key("--share-frozen"),
            calibration: fields.contains_key("--emit-calibration"),
        };
        if !matches!(result.loss.as_str(), "soft-ce" | "rlcd")
            || !(1..=64).contains(&result.threads)
            || !(1..=1000).contains(&result.epochs)
            || !(result.rate > 0. && result.rate <= 1.)
            || (result.calibration && result.validation.is_none())
            || !result.runtime.is_absolute()
        {
            return Err("invalid training options, see --help".into());
        }
        Ok(result)
    }
}

fn previous_epochs(model: &Path) -> Result<u64> {
    let path = model.join("fit.json");
    if !path.try_exists()? {
        return Ok(0);
    }
    if !path.symlink_metadata()?.is_file() || path.metadata()?.len() > 1024 * 1024 {
        return Err("invalid resume metadata".into());
    }
    let state: Value = serde_json::from_reader(fs::File::open(path)?)?;
    state["epochs_completed"]
        .as_u64()
        .ok_or_else(|| "missing completed epoch count".into())
}

fn calibration(dir: &Path, head: &Head, rows: &[fit::Sample]) -> Result<()> {
    let mut out = BufWriter::new(fs::File::create_new(dir.join("calibration.jsonl"))?);
    for row in rows {
        let data = json!({"qtype":row.qtype,"logits":row.logits(&head.weights,head.bias),"target":row.target});
        serde_json::to_writer(&mut out, &data)?;
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

fn run(opt: Options) -> Result<()> {
    let parent = opt
        .output
        .parent()
        .ok_or("expected new checkpoint directory")?;
    if !parent.is_dir() || opt.output.try_exists()? || opt.output.symlink_metadata().is_ok() {
        return Err("choose a fresh output directory under an existing folder".into());
    }
    if opt.output.starts_with(std::path::absolute(&opt.model)?) {
        return Err("output must be separate from input model".into());
    }
    if !opt.runtime.is_file() {
        return Err("expected a local ORT library".into());
    }
    if let Some(path) = &opt.validation {
        if path.canonicalize()? == opt.data.canonicalize()? {
            return Err("use a separate validation dataset".into());
        }
        dataset::compatible_csv(&opt.data, path)?;
    }
    let mut head = Head::open(&opt.model)?;
    let previous = previous_epochs(&opt.model)?;
    let input = dataset::load(&opt.model, &opt.data)?;
    let env = ort::init_from(&opt.runtime)?
        .with_telemetry(false)
        .build()?;
    let mut session = model::session(&env, &opt.model, opt.threads, true)?;
    let mut budget = 512 * 1024 * 1024;
    let rows = model::encode(&mut session, &head, &input, &mut budget)?;
    let validation = if let Some(path) = &opt.validation {
        let set = dataset::load(&opt.model, path)?;
        Some(model::encode(&mut session, &head, &set, &mut budget)?)
    } else {
        None
    };
    drop(session);
    let metrics = |weights: &[f32]| -> Result<Value> {
        let train = fit::evaluate(&rows, weights)?;
        let heldout = validation
            .as_ref()
            .map(|x| fit::evaluate(x, weights))
            .transpose()?;
        Ok(json!({"training":train,"validation":heldout}))
    };
    let before = metrics(&head.weights)?;
    let history = fit::train(
        &rows,
        &mut head.weights,
        opt.rate,
        opt.epochs,
        previous,
        opt.loss == "rlcd",
    )?;
    let updates = history.len() - 1;
    if updates == 0 {
        return Err("no step reduced training loss, no checkpoint written".into());
    }
    let after = metrics(&head.weights)?;
    let total = previous
        .checked_add(updates as u64)
        .ok_or("invalid epoch count")?;
    let report = json!({
        "projection":"scorer.3.weight","loss":opt.loss,"learning_rate":opt.rate,
        "updates":updates,"epochs_completed":total,"training_cross_entropy":history,
        "before":before,"after":after,
    });
    let stage = tempfile::Builder::new()
        .prefix(".veya-fit-")
        .tempdir_in(parent)?;
    if opt.calibration {
        calibration(
            stage.path(),
            &head,
            validation.as_ref().ok_or("expected validation")?,
        )?;
    }
    head.save(&opt.model, stage.path(), opt.share)?;
    let stored = Head::open(stage.path())?;
    let mut loaded = model::session(&env, stage.path(), opt.threads, false)?;
    model::check(&mut loaded, &input[0], &rows[0], &stored)?;
    drop(loaded);
    let json = serde_json::to_string_pretty(&report)?;
    fs::write(stage.path().join("fit.json"), &json)?;
    if opt.output.symlink_metadata().is_ok() {
        return Err("output already exists".into());
    }
    fs::rename(stage.path(), &opt.output)?;
    let _ = stage.keep();
    println!("{json}");
    Ok(())
}

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1).peekable();
    if args.peek().is_some_and(|s| s == "--help" || s == "-h") {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    match Options::parse(args).and_then(run) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("veya-train: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_ambiguous_arguments_and_bad_rates() {
        let parse = |extra: &str| {
            let mut args: Vec<_> = [
                "--model",
                "model",
                "--data",
                "train",
                "--output",
                "next",
                "--runtime",
            ]
            .into_iter()
            .map(OsString::from)
            .collect();
            args.push(env::current_dir().unwrap().into_os_string());
            args.extend(extra.split_ascii_whitespace().map(OsString::from));
            Options::parse(args)
        };
        assert!(parse("--share-frozen --loss rlcd").is_ok());
        for invalid in [
            "--model other",
            "--epochs 0",
            "--learning-rate NaN",
            "--threads 65",
            "--emit-calibration",
            "--loss unknown",
        ] {
            assert!(parse(invalid).is_err());
        }
    }
}
