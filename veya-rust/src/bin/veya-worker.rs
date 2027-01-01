//! One local session per parent. No server, shared state between clients or file logs.
#![forbid(unsafe_code)]
use std::cell::OnceCell;
use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{self, BufRead, Read, Write};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use veya_core::{
    ChoicePolicy, Decision, Engine, Error, InputLimit, Outcome, Runtime, routing::use_multilingual,
};

mod cli;
#[path = "worker/graph.rs"]
mod graph;
#[path = "worker/predict.rs"]
mod predict;
#[path = "worker/schema.rs"]
mod schema;
#[cfg(test)]
#[path = "worker/session_tests.rs"]
mod session_tests;

const MAX_LINE: usize = 65_536;
const MAX_ID: u64 = (1 << 53) - 1;
const MAX_ENTRIES: usize = 64;

struct Settings {
    model: PathBuf,
    graph: bool,
    runtime: PathBuf,
    threads: NonZeroU32,
    multilingual: Option<PathBuf>,
}

impl Settings {
    fn parse(
        mut args: impl Iterator<Item = OsString>,
        one_shot: bool,
    ) -> Option<(Self, Option<PathBuf>)> {
        let (mut model, mut runtime, mut threads, mut multilingual) = (None, None, None, None);
        let mut graph = false;
        let mut input = None;
        while let Some(key) = args.next() {
            let value = args.next()?;
            match key.to_str()? {
                "--model" if model.is_none() => model = Some(PathBuf::from(value)),
                "--graph" if !one_shot && model.is_none() => {
                    model = Some(PathBuf::from(value));
                    graph = true;
                }
                "--runtime" if runtime.is_none() => runtime = Some(PathBuf::from(value)),
                "--threads" if threads.is_none() => {
                    threads = Some(value.to_str()?.parse::<NonZeroU32>().ok()?)
                }
                "--multilingual" if multilingual.is_none() => {
                    multilingual = Some(PathBuf::from(value))
                }
                "--input" if one_shot && input.is_none() && !value.is_empty() => {
                    input = Some(PathBuf::from(value))
                }
                _ => return None,
            }
        }
        let s = Self {
            model: model?,
            graph,
            runtime: runtime?,
            threads: threads.or(one_shot.then_some(NonZeroU32::MIN))?,
            multilingual,
        };
        (s.threads.get() <= 64
            && (!s.graph || s.multilingual.is_none())
            && s.model.is_absolute()
            && s.runtime.is_absolute()
            && s.multilingual
                .as_ref()
                .is_none_or(|p| p.is_absolute() && *p != s.model))
        .then_some((s, input))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: u64,
    state: String,
    instructions: String,
    options: Vec<(String, String)>,
    #[serde(default = "threshold")]
    min_confidence: f64,
    #[serde(default)]
    min_margin: f64,
    #[serde(default = "yes")]
    verify_order: bool,
    #[serde(default = "yes")]
    canonical_order: bool,
    #[serde(default = "fallback")]
    fallback_description: String,
    #[serde(default = "automatic")]
    language: String,
    #[serde(default = "unrestricted")]
    input_limit: String,
    #[serde(default)]
    cache: bool,
}

fn threshold() -> f64 {
    0.75
}
fn yes() -> bool {
    true
}
fn fallback() -> String {
    "none of these".into()
}
fn automatic() -> String {
    "auto".into()
}
fn unrestricted() -> String {
    "none".into()
}

fn valid_language(language: &str) -> bool {
    (2..=35).contains(&language.len())
        && language
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

fn error_code(error: Error) -> &'static str {
    match error {
        Error::InvalidInput => "invalid_request",
        Error::InvalidOutput => "invalid_output",
        Error::Truncated => "truncated",
        _ => "inference_failed",
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct TypedRequest {
    id: u64,
    state: String,
    #[serde(deserialize_with = "schema::unique_keys")]
    schema: Value,
    #[serde(default = "automatic")]
    language: String,
    #[serde(default, deserialize_with = "predict::present")]
    min_confidence: Option<f64>,
}

impl Request {
    // The cache lives in this process only. Frame each string by byte
    // length so adjacent fields stay distinct without re-encoding JSON.
    fn cache_key(&self) -> [u8; 32] {
        fn text(digest: &mut Sha256, value: &str) {
            digest.update(value.len().to_le_bytes());
            digest.update(value.as_bytes());
        }

        // Exhaustive so a new selection setting must be considered here.
        let Self {
            id: _,
            cache: _,
            state,
            instructions,
            options,
            min_confidence,
            min_margin,
            verify_order,
            canonical_order,
            fallback_description,
            language,
            input_limit,
        } = self;
        let mut digest = Sha256::new();
        text(&mut digest, state);
        text(&mut digest, instructions);
        digest.update(options.len().to_le_bytes());
        for (label, description) in options {
            text(&mut digest, label);
            text(&mut digest, description);
        }
        digest.update(min_confidence.to_le_bytes());
        digest.update(min_margin.to_le_bytes());
        digest.update([u8::from(*verify_order), u8::from(*canonical_order)]);
        text(&mut digest, fallback_description);
        text(&mut digest, language);
        text(&mut digest, input_limit);
        digest.finalize().into()
    }

    fn valid(&self) -> bool {
        (1..=90).contains(&self.options.len())
            && self
                .options
                .iter()
                .all(|(name, _)| name.len() <= 512 && !name.chars().any(char::is_control))
            && valid_language(&self.language)
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Frame {
    Select(Request),
    Decide(TypedRequest),
    Clear {
        id: u64,
    },
    Predict {
        id: u64,
        state: String,
        questions: Vec<predict::Field>,
        #[serde(default = "automatic")]
        language: String,
        #[serde(default, deserialize_with = "predict::present")]
        min_confidence: Option<f64>,
    },
    PredictBatch {
        id: u64,
        states: Vec<String>,
        questions: Vec<predict::Field>,
        #[serde(default = "automatic")]
        language: String,
        #[serde(default, deserialize_with = "predict::present")]
        min_confidence: Option<f64>,
        #[serde(default = "one")]
        batch_size: usize,
    },
    PredictLong {
        id: u64,
        state: String,
        questions: Vec<predict::Field>,
        #[serde(default = "automatic")]
        language: String,
        #[serde(default = "one")]
        batch_size: usize,
        #[serde(default, deserialize_with = "predict::present")]
        window: Option<usize>,
        #[serde(default, deserialize_with = "predict::present")]
        stride: Option<usize>,
    },
}

fn one() -> usize {
    1
}

// A rejected frame may still identify its caller. Reading the whole object
// into Value would silently pick the last of two conflicting IDs.
fn rejected_id(line: &[u8]) -> serde_json::Result<u64> {
    struct ReplyId;

    impl<'de> serde::de::Visitor<'de> for ReplyId {
        type Value = u64;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a frame with an unambiguous id")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<u64, A::Error> {
            let mut id = None;
            while let Some(key) = map.next_key::<String>()? {
                if key == "id" {
                    let value = map.next_value::<u64>()?;
                    if !(1..=MAX_ID).contains(&value) || id.is_some_and(|old| old != value) {
                        return Err(serde::de::Error::custom("invalid reply id"));
                    }
                    id = Some(value);
                } else {
                    map.next_value::<Value>()?;
                }
            }
            Ok(id.unwrap_or_default())
        }
    }

    let mut parser = serde_json::Deserializer::from_slice(line);
    let id = serde::Deserializer::deserialize_map(&mut parser, ReplyId)?;
    parser.end()?;
    Ok(id)
}

// Decode the tagged frame directly. Going through Value on valid requests
// would discard duplicate keys before serde can reject them.
fn decode(line: &[u8]) -> Result<(u64, Frame), u64> {
    // Struct and tagged-enum deserializers can also accept positional arrays.
    if !line.trim_ascii_start().starts_with(b"{") {
        return Err(0);
    }
    let frame =
        serde_json::from_slice::<Frame>(line).map_err(|_| rejected_id(line).unwrap_or_default())?;
    let id = match &frame {
        Frame::Select(request) => request.id,
        Frame::Decide(request) => request.id,
        Frame::Clear { id }
        | Frame::Predict { id, .. }
        | Frame::PredictBatch { id, .. }
        | Frame::PredictLong { id, .. } => *id,
    };
    if !(1..=MAX_ID).contains(&id) {
        return Err(0);
    }
    Ok((id, frame))
}

struct CachedSelection {
    key: [u8; 32],
    model: &'static str,
    decision: Decision,
}

#[derive(Default)]
struct Cache(VecDeque<CachedSelection>);

impl Cache {
    fn get(&mut self, key: &[u8; 32]) -> Option<&CachedSelection> {
        let index = self.0.iter().rposition(|item| &item.key == key)?;
        if index + 1 != self.0.len() {
            let entry = self.0.remove(index)?;
            self.0.push_back(entry);
        }
        self.0.back()
    }

    fn add(&mut self, key: [u8; 32], model: &'static str, decision: Decision) {
        if matches!(
            decision.outcome,
            Outcome::InvalidOutput | Outcome::Truncated
        ) {
            return;
        }
        if self.0.len() == MAX_ENTRIES {
            self.0.pop_front();
        }
        self.0.push_back(CachedSelection {
            key,
            model,
            decision,
        });
    }
}

// Both sessions must have opened their files before the parent releases its
// verified handles at the ready frame. Share one runtime and load each once.
fn open_models<T: Send>(
    settings: &Settings,
    open: impl Fn(&Path) -> Result<T, Error> + Sync,
) -> Result<(T, Option<T>), Error> {
    let Some(path) = settings.multilingual.as_deref() else {
        return Ok((open(&settings.model)?, None));
    };
    std::thread::scope(|scope| {
        let secondary = || open(path);
        let loader = if settings.threads.get() > 1 {
            std::thread::Builder::new()
                .name("Veya multilingual".into())
                .spawn_scoped(scope, secondary)
                .ok()
        } else {
            None
        };
        let english = open(&settings.model);
        let Some(loader) = loader else {
            return Ok((english?, Some(secondary()?)));
        };
        let multilingual = loader
            .join()
            .map_err(|_| Error::Runtime("multilingual loader stopped".into()))?;
        Ok((english?, Some(multilingual?)))
    })
}

struct Models {
    english: Engine,
    multilingual: Option<Engine>,
}

impl Models {
    fn open(s: &Settings) -> Result<Self, Error> {
        if !s.model.is_dir() || s.multilingual.as_ref().is_some_and(|path| !path.is_dir()) {
            return Err(Error::ModelDirectory);
        }
        let runtime = Runtime::new(&s.runtime, s.threads)?;
        let (english, multilingual) = open_models(s, |path| runtime.open(path))?;
        Ok(Self {
            english,
            multilingual,
        })
    }

    fn model(&self, state: &str, language: &str) -> (&'static str, &Engine) {
        match &self.multilingual {
            Some(m) if use_multilingual(state, language) => ("multilingual", m),
            _ => ("english", &self.english),
        }
    }
}

struct Session {
    settings: Settings,
    models: OnceCell<Result<Models, Error>>,
    cache: Cache,
}

impl Session {
    fn new(settings: Settings) -> Self {
        Self {
            settings,
            models: OnceCell::new(),
            cache: Cache::default(),
        }
    }

    // Pipe mode loads before the ready frame. A one-shot request reaches this
    // point only after the same decoding and preparation as a pipe request.
    fn models(&self) -> Result<&Models, &'static str> {
        self.models
            .get_or_init(|| Models::open(&self.settings))
            .as_ref()
            .map_err(|_| "model_setup_failed")
    }

    // Typed results can contain arbitrary caller labels. They are never cached.
    fn decide(&self, request: TypedRequest) -> Result<Value, &'static str> {
        use veya_core::{MinConfidence, PredictOptions};
        if !valid_language(&request.language)
            || !request
                .schema
                .get("properties")
                .and_then(Value::as_object)
                .is_some_and(|props| (1..=32).contains(&props.len()))
        {
            return Err("invalid_request");
        }
        let mut options = PredictOptions::new();
        if let Some(value) = request.min_confidence {
            if !(0.0..=1.0).contains(&value) {
                return Err("invalid_request");
            }
            options = options
                .min_confidence(MinConfidence::scalar(value).map_err(|_| "invalid_request")?);
        }
        // The engine validates schema semantics internally. For a cold CLI
        // call, use the same projector before paying for runtime startup.
        if self.models.get().is_none() {
            laya::questions_from_json_schema(&request.schema).map_err(|_| "invalid_request")?;
        }
        let (model, engine) = self.models()?.model(&request.state, &request.language);
        let fields = engine
            .decide_with_options(request.state, &request.schema, &options)
            .map_err(error_code)?;
        Ok(json!({"id":request.id, "model":model, "fields":fields}))
    }

    fn select(&mut self, request: Request) -> Result<Value, &'static str> {
        const INVALID: &str = "invalid_request";
        if !request.valid() {
            return Err(INVALID);
        }
        let limit = match request.input_limit.as_str() {
            "none" => InputLimit::None,
            "head" => InputLimit::Head,
            "model" => InputLimit::Model,
            _ => return Err(INVALID),
        };
        let key = request.cache.then(|| request.cache_key());
        let make_reply = |result: &Decision, model: &str, cached: bool| {
            let mut reply = json!(result);
            reply["id"] = json!(request.id);
            reply["model"] = json!(model);
            reply["cached"] = json!(cached);
            reply
        };
        // The full request determines routing. Hits need neither a new
        // language scan nor a second copy of the selected label.
        if let Some(hit) = key.and_then(|k| self.cache.get(&k)) {
            return Ok(make_reply(&hit.decision, hit.model, true));
        }
        let policy = ChoicePolicy {
            min_confidence: request.min_confidence,
            min_margin: request.min_margin,
            verify_order: request.verify_order,
            canonical_order: request.canonical_order,
            fallback_description: request.fallback_description,
            ..Default::default()
        };
        let options: Vec<_> = request
            .options
            .iter()
            .map(|(label, text)| (label.as_str(), text.as_str()))
            .collect();
        let prepared = policy
            .prepare(&request.instructions, &options)
            .map_err(|_| INVALID)?;
        let (model, engine) = self.models()?.model(&request.state, &request.language);
        let result = engine
            .select_limited(request.state, &prepared, limit)
            .map_err(|_| "inference_failed")?;
        let reply = make_reply(&result, model, false);
        if let Some(key) = key {
            self.cache.add(key, model, result);
        }
        Ok(reply)
    }

    fn handle(&mut self, line: &[u8]) -> Value {
        let (id, frame) = match decode(line) {
            Ok(decoded) => decoded,
            Err(id) => return json!({"id":id, "error":"invalid_request"}),
        };
        let result = match frame {
            Frame::Select(request) => self.select(request),
            Frame::Decide(request) => self.decide(request),
            Frame::Clear { .. } => {
                self.cache.0.clear();
                return json!({"id":id, "cleared":true});
            }
            prediction => predict::run(self, prediction),
        };
        result.unwrap_or_else(|code| json!({"id":id, "error":code}))
    }
}

// A batch repeats the catalog in each row. Stop at the wire budget without
// exposing a partial frame or allocating space for the entire rejected reply.
struct ReplyBuffer(Vec<u8>);

impl Write for ReplyBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_LINE - self.0.len() {
            return Err(io::ErrorKind::WriteZero.into());
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_reply(out: &mut impl Write, reply: &Value) -> io::Result<bool> {
    let mut encoded = ReplyBuffer(Vec::with_capacity(128));
    let fits = match serde_json::to_writer(&mut encoded, reply) {
        Ok(()) => true,
        Err(err) if err.io_error_kind() == Some(io::ErrorKind::WriteZero) => false,
        Err(err) => return Err(err.into()),
    };
    if fits {
        out.write_all(&encoded.0)?;
        out.write_all(b"\n")?;
    } else {
        writeln!(
            out,
            "{}",
            json!({"id":reply["id"],"error":"response_too_large"})
        )?;
    }
    out.flush()?;
    Ok(fits)
}

fn serve(mut session: Session) -> io::Result<()> {
    let mut input = io::stdin().lock();
    let mut out = io::stdout().lock();
    writeln!(out, "{}", json!({"ready":true, "version":1}))?;
    out.flush()?;
    loop {
        let mut line = Vec::new();
        let size = (&mut input)
            .take(MAX_LINE as u64 + 3)
            .read_until(b'\n', &mut line)?;
        if size == 0 {
            return Ok(());
        }
        if line.pop() != Some(b'\n') {
            return Err(io::ErrorKind::InvalidData.into());
        }
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        if line.len() > MAX_LINE {
            return Err(io::ErrorKind::InvalidData.into());
        }
        write_reply(&mut out, &session.handle(&line))?;
    }
}

fn main() -> ExitCode {
    // Upstream errors and panics may contain state or local file paths.
    std::panic::set_hook(Box::new(|_| {}));
    let mut args = std::env::args_os().skip(1).peekable();
    if let Some(first) = args.peek().and_then(|arg| arg.to_str())
        && (!first.starts_with("--") || matches!(first, "--help" | "--version"))
    {
        return cli::run(args);
    }
    let Some((settings, _)) = Settings::parse(args, false) else {
        return ExitCode::from(2);
    };
    if settings.graph {
        return match graph::serve(&settings) {
            Ok(()) => ExitCode::SUCCESS,
            Err(_) => ExitCode::FAILURE,
        };
    }
    let session = Session::new(settings);
    if session.models().is_err() {
        return ExitCode::from(3);
    }
    if serve(session).is_err() {
        return ExitCode::from(4);
    }
    ExitCode::SUCCESS
}
