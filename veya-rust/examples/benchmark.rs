//! Measure sequential, in-process selection. Never print states, labels or file paths.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};
use veya_core::{ChoicePolicy, Decision, Outcome, PreparedChoice, Runtime};

const USAGE: &str = "benchmark --model DIR --runtime LIBRARY [--threads 4] [--warmup 1] [--runs 10] [--cases FILE.jsonl]
Warmup and measured rounds visit every case once. Default: four synthetic support requests.
Each JSON line takes state, instructions, options (label/description pairs), and optional
verify_order, group_size and expected. Use expected = \"other\" for an explicit no-match.";

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Config {
    model: PathBuf,
    runtime: PathBuf,
    cases: Option<PathBuf>,
    threads: NonZeroU32,
    warmup: usize,
    runs: usize,
}

fn config() -> Result<Config> {
    let (mut model, mut runtime, mut cases) = (None, None, None);
    let (mut threads, mut warmup, mut runs) = (4_u32, 1_usize, 10_usize);
    let mut args = std::env::args_os().skip(1);
    while let Some(flag) = args.next() {
        if flag == "--help" || flag == "-h" {
            println!("{USAGE}");
            std::process::exit(0);
        }
        let value = args.next().ok_or(USAGE)?;
        match flag.to_str() {
            Some("--model") => model = Some(PathBuf::from(value)),
            Some("--runtime") => runtime = Some(PathBuf::from(value)),
            Some("--cases") => cases = Some(PathBuf::from(value)),
            Some("--threads") => threads = value.to_str().ok_or(USAGE)?.parse()?,
            Some("--warmup") => warmup = value.to_str().ok_or(USAGE)?.parse()?,
            Some("--runs") => runs = value.to_str().ok_or(USAGE)?.parse()?,
            _ => return Err(USAGE.into()),
        }
    }
    if threads > 64 || warmup == 0 || runs == 0 {
        return Err("Use 1–64 threads and positive warmup and measured round counts".into());
    }
    Ok(Config {
        model: model.ok_or(USAGE)?,
        runtime: runtime.ok_or(USAGE)?,
        cases,
        threads: NonZeroU32::new(threads).ok_or("Use at least one thread")?,
        warmup,
        runs,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    state: Value,
    instructions: String,
    options: Vec<(String, String)>,
    verify_order: Option<bool>,
    group_size: Option<usize>,
    expected: Option<String>,
}

struct Case {
    state: Value,
    catalog: PreparedChoice,
    expected: Option<String>,
}

impl Request {
    fn prepare(self) -> Result<Case> {
        let mut policy = ChoicePolicy::default();
        if let Some(verify) = self.verify_order {
            policy.verify_order = verify;
        }
        if let Some(size) = self.group_size {
            policy.group_size = size;
        }
        if let Some(label) = &self.expected
            && label != &policy.fallback_label
            && !self.options.iter().any(|(key, _)| key == label)
        {
            return Err("Expected label is absent from the catalog".into());
        }
        let options: Vec<_> = self
            .options
            .iter()
            .map(|(label, text)| (label.as_str(), text.as_str()))
            .collect();
        Ok(Case {
            state: self.state,
            catalog: policy.prepare(&self.instructions, &options)?,
            expected: self.expected,
        })
    }
}

fn cases(config: &Config) -> Result<Vec<Case>> {
    if let Some(path) = &config.cases {
        let mut cases = Vec::new();
        for (index, line) in BufReader::new(File::open(path)?).lines().enumerate() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let request: Request = serde_json::from_str(&line)
                .map_err(|_| format!("Invalid benchmark case on line {}", index + 1))?;
            cases.push(
                request
                    .prepare()
                    .map_err(|err| format!("Cannot prepare case on line {}: {err}", index + 1))?,
            );
        }
        return Ok(cases);
    }
    [
        ("Please refund the duplicate charge on my card.", "billing"),
        ("The app crashes every time I sign in.", "technical"),
        ("Can I get a quote for twenty new licenses?", "sales"),
        ("What is the weather forecast for tomorrow?", "other"),
    ]
    .into_iter()
    .map(|(state, expected)| {
        Request {
            state: json!(state),
            instructions: "Which support team should handle this request?".into(),
            options: vec![
                ("billing".into(), "payments, invoices and refunds".into()),
                (
                    "technical".into(),
                    "errors, outages and account access".into(),
                ),
                ("sales".into(), "new purchases and pricing".into()),
            ],
            verify_order: None,
            group_size: None,
            expected: Some(expected.into()),
        }
        .prepare()
    })
    .collect()
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn distribution(values: &mut [Duration]) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    values.sort_unstable();
    let n = values.len();
    let percentile = |p: usize| millis(values[(n * p).div_ceil(100) - 1]);
    json!({
        "n": n,
        "min_ms": millis(values[0]),
        "mean_ms": values.iter().map(|&d| millis(d)).sum::<f64>() / n as f64,
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "p99_ms": percentile(99),
        "max_ms": millis(values[n - 1]),
    })
}

#[derive(Default)]
struct Samples {
    all: Vec<Duration>,
    selected: Vec<Duration>,
    abstained: Vec<Duration>,
    reasons: BTreeMap<&'static str, usize>,
    passes: BTreeMap<u8, usize>,
    labelled: usize,
    matches: usize,
}

impl Samples {
    fn record(&mut self, duration: Duration, result: &Decision, expected: Option<&str>) {
        self.all.push(duration);
        *self.passes.entry(result.passes).or_default() += 1;
        let (reason, observed) = match &result.outcome {
            Outcome::Selected { choice, .. } => ("selected", Some(choice.as_str())),
            Outcome::NoMatch => ("no_match", Some("other")),
            Outcome::LowConfidence => ("low_confidence", None),
            Outcome::LowMargin => ("low_margin", None),
            Outcome::Conflict => ("conflict", None),
            Outcome::OrderSensitive => ("order_sensitive", None),
            Outcome::InvalidOutput => ("invalid_output", None),
            Outcome::Truncated => ("truncated", None),
        };
        if matches!(result.outcome, Outcome::Selected { .. }) {
            self.selected.push(duration);
        } else {
            self.abstained.push(duration);
        }
        *self.reasons.entry(reason).or_default() += 1;
        if expected.is_some() {
            self.labelled += 1;
            self.matches += usize::from(observed == expected);
        }
    }

    fn report(mut self) -> Value {
        json!({
            "all": distribution(&mut self.all),
            "selected": distribution(&mut self.selected),
            "abstained": distribution(&mut self.abstained),
            "outcomes": self.reasons,
            "passes_per_request": self.passes,
            "labelled_requests": self.labelled,
            "matching_requests": self.matches,
        })
    }
}

fn main() -> Result<()> {
    let config = config()?;
    let start = Instant::now();
    let cases = cases(&config)?;
    let prepare_ms = millis(start.elapsed());
    if cases.is_empty() || config.runs.saturating_add(config.warmup) > 1_000_000 / cases.len() {
        return Err("Supply at least one case and at most one million total requests".into());
    }
    let start = Instant::now();
    let runtime = Runtime::new(&config.runtime, config.threads)?;
    let engine = runtime.open(&config.model)?;
    let load_ms = millis(start.elapsed());
    let mut per_case: Vec<_> = cases.iter().map(|_| Samples::default()).collect();
    let mut total = Samples::default();
    let mut first_ms = 0.0;
    for round in 0..config.warmup + config.runs {
        for (index, case) in cases.iter().enumerate() {
            let state = case.state.clone();
            let started = Instant::now();
            let result = engine.select(state, &case.catalog)?;
            let elapsed = started.elapsed();
            if round == 0 && index == 0 {
                first_ms = millis(elapsed);
            }
            if round >= config.warmup {
                let expected = case.expected.as_deref();
                total.record(elapsed, &result, expected);
                per_case[index].record(elapsed, &result, expected);
            }
        }
    }
    let report = json!({
        "scope": "Sequential in-process Engine::select including every pass. Prepared inputs, no decision cache or IPC.",
        "percentiles": "nearest rank, measured requests only",
        "debug_assertions": cfg!(debug_assertions),
        "threads": config.threads,
        "synthetic": config.cases.is_none(),
        "case_count": cases.len(),
        "warmup_rounds": config.warmup,
        "measured_rounds": config.runs,
        "read_and_prepare_ms": prepare_ms,
        "runtime_and_model_load_ms": load_ms,
        "first_warmup_request_ms": first_ms,
        "summary": total.report(),
        "by_case_in_input_order": per_case.into_iter().map(Samples::report).collect::<Vec<_>>(),
    });
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abstentions_stay_in_distribution_and_only_explicit_no_match_matches_other() {
        let mut samples = Samples::default();
        for (ms, outcome) in [(90, Outcome::LowConfidence), (2, Outcome::NoMatch)] {
            samples.record(
                Duration::from_millis(ms),
                &Decision { outcome, passes: 1 },
                Some("other"),
            );
        }
        let report = samples.report();
        assert_eq!(report["all"]["p50_ms"], 2.0);
        assert_eq!(report["all"]["p95_ms"], 90.0);
        assert_eq!(report["abstained"]["n"], 2);
        assert_eq!(report["matching_requests"], 1);
        assert!(report["selected"].is_null());
    }
}
