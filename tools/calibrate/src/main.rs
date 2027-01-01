//! Fit Veya temperatures locally from raw model logits and labeled targets.
mod fit;

use fit::{Row, Temperatures};
use serde_json::{Value, json};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const HELP: &str = "veya-calibrate --config rl_agent_config.json --input calibration.jsonl --output NEW_CONFIG [--eval heldout.jsonl]
veya-calibrate --config rl_agent_config.json --eval heldout.jsonl

Input rows contain qtype (choice, score or noul), raw logits and a target probability vector.
Use disjoint fit and evaluation files. Existing files are never overwritten.";

fn rows(path: &Path) -> Result<Vec<Row>> {
    const LIMIT: u64 = 1 << 20;
    let file = File::open(path)?;
    if !file.metadata()?.is_file() || file.metadata()?.len() > (256 << 20) {
        return Err("expected a regular JSONL file up to 256 MiB".into());
    }
    let mut reader = BufReader::new(file);
    let mut output = Vec::new();
    let mut line = String::new();
    for number in 1.. {
        line.clear();
        let length = reader.by_ref().take(LIMIT + 1).read_line(&mut line)?;
        if length == 0 {
            break;
        }
        if length as u64 > LIMIT || output.len() == 1_000_000 {
            return Err("limit exceeded (1 MiB per row and one million rows)".into());
        }
        if line.trim().is_empty() {
            continue;
        }
        let row = serde_json::from_str(&line)
            .ok()
            .and_then(|v| Row::parse(&v))
            .ok_or_else(|| format!("invalid calibration record at line {number}"))?;
        output.push(row);
    }
    if output.is_empty() {
        return Err("no calibration records".into());
    }
    Ok(output)
}

fn run() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let (mut config, mut input, mut eval, mut output) = (None, None, None, None);
    while let Some(key) = args.next() {
        let slot = match key.to_str() {
            Some("--help" | "-h") => {
                println!("{HELP}");
                return Ok(());
            }
            Some("--config") => &mut config,
            Some("--input") => &mut input,
            Some("--eval") => &mut eval,
            Some("--output") => &mut output,
            _ => return Err(HELP.into()),
        };
        let path = args
            .next()
            .filter(|p| !p.to_string_lossy().starts_with("--"))
            .ok_or(HELP)?;
        if slot.replace(PathBuf::from(path)).is_some() {
            return Err("duplicate argument".into());
        }
    }
    let source = File::open(config.ok_or(HELP)?)?;
    if !source.metadata()?.is_file() || source.metadata()?.len() > (1 << 20) {
        return Err("expected a regular config file up to 1 MiB".into());
    }
    let mut config: Value = serde_json::from_reader(BufReader::new(source))?;
    let initial = Temperatures::from_config(&config).ok_or("invalid temperature config")?;
    let mut calibrated = initial.clone();
    let mut report = json!({});
    if input.is_some() != output.is_some() || (input.is_none() && eval.is_none()) {
        return Err(HELP.into());
    }
    if let Some(path) = input {
        if let Some(heldout) = &eval
            && path.canonicalize()? == heldout.canonicalize()?
        {
            return Err("use separate fit and evaluation files".into());
        }
        let data = rows(&path)?;
        report["fit"] = calibrated.refit(&data);
        if report["fit"]["fitted_types"] == json!([]) {
            return Err("need at least ten rows of one type with unequal unpadded logits".into());
        }
        calibrated.apply(&mut config);
    }
    if let Some(path) = eval {
        let heldout = rows(&path)?;
        report["before"] = initial.evaluate(&heldout);
        if output.is_some() {
            report["after"] = calibrated.evaluate(&heldout);
        }
    }
    if let Some(path) = output {
        let bytes = serde_json::to_vec_pretty(&config)?;
        let mut file = File::create_new(path)?;
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
    }
    println!("{report}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("veya-calibrate: {error}");
            ExitCode::FAILURE
        }
    }
}
