//! One JSON decision using the same in-process model and validation as the pipe protocol.
use super::{MAX_ID, MAX_LINE, Session, Settings, write_reply};
use serde_json::Value;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::ExitCode;

#[cfg(test)]
mod tests;

const HELP: &str = r#"Veya · local decisions

veya-worker <operation> --model DIR --runtime LIB [options]

  select          Choose a label or report why the model abstained
  predict         Answer typed questions about one state
  predict-batch   Answer the same questions about multiple states
  predict-long    Scan overlapping windows of one document
  decide          Project a flat schema to fields, allowing abstentions

  --model DIR         Absolute path to the primary model directory
  --runtime LIB       Absolute path to the trusted ONNX Runtime library
  --multilingual DIR  Optional second model for language routing
  --threads N         CPU threads, 1–64 (default 1)
  --input FILE        Read one UTF-8 JSON object from FILE (default stdin or -)

Use protocol v1 fields. The operation supplies op and id defaults to 1.
The request including these fields and the reply each have a 65,536-byte limit.
Example input for select
  {"state":"I paid twice","instructions":"Which team?","options":[["billing","payments"],["access","login"]]}

One JSON reply goes to stdout. Exit codes: 0 decision, 2 bad input or
arguments, 3 model setup failed, 4 inference or I/O failed.

Omit the operation for the persistent JSONL protocol. That mode requires
--threads and writes a readiness frame before reading requests.
"#;

fn operation(arg: &str) -> Option<&'static str> {
    Some(match arg {
        "select" => "select",
        "predict" => "predict",
        "predict-batch" | "predict_batch" => "predict_batch",
        "predict-long" | "predict_long" => "predict_long",
        "decide" => "decide",
        _ => return None,
    })
}

fn invalid() -> io::Error {
    io::ErrorKind::InvalidData.into()
}

fn request(source: impl Read, op: &str) -> io::Result<Vec<u8>> {
    // Accept the UTF-8 BOM and CRLF from Windows editors. An extra byte detects
    // overlong files even if they end in whitespace. Never read an unbounded pipe.
    let mut bytes = Vec::new();
    source.take((MAX_LINE + 6) as u64).read_to_end(&mut bytes)?;
    let raw = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    let raw = raw
        .strip_suffix(b"\r\n")
        .or_else(|| raw.strip_suffix(b"\n"))
        .unwrap_or(raw);
    if raw.len() > MAX_LINE {
        return Err(invalid());
    }
    let value: Value = serde_json::from_slice(raw).map_err(|_| invalid())?;
    let obj = value.as_object().ok_or_else(invalid)?;
    if obj.get("op").is_some_and(|name| name != op)
        || obj
            .get("id")
            .is_some_and(|id| !id.as_u64().is_some_and(|n| (1..=MAX_ID).contains(&n)))
        || !obj.contains_key(if op == "predict_batch" {
            "states"
        } else {
            "state"
        })
    {
        return Err(invalid());
    }
    // Keep the original fields byte-for-byte. Re-serializing a Value would
    // silently collapse duplicate keys before the typed worker parser saw them.
    let mut line = Vec::with_capacity(raw.len() + 32);
    let start = raw.len() - raw.trim_ascii_start().len() + 1;
    line.extend_from_slice(&raw[..start]);
    if !obj.contains_key("id") {
        line.extend_from_slice(br#""id":1,"#);
    }
    if !obj.contains_key("op") {
        write!(line, r#""op":"{op}","#)?;
    }
    line.extend_from_slice(&raw[start..]);
    if line.len() > MAX_LINE {
        return Err(invalid());
    }
    Ok(line)
}

fn read(path: Option<&Path>, op: &str) -> io::Result<Vec<u8>> {
    match path {
        Some(path) if path != Path::new("-") => request(File::open(path)?, op),
        _ => request(io::stdin().lock(), op),
    }
}

fn fail(code: u8, description: &str) -> ExitCode {
    // Library errors, file names and input fragments never go into diagnostics.
    let _ = writeln!(io::stderr().lock(), "veya-worker: {description}");
    ExitCode::from(code)
}

fn display(message: &str) -> ExitCode {
    match io::stdout().lock().write_all(message.as_bytes()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => ExitCode::from(4),
    }
}

fn output(out: &mut impl Write, reply: &Value) -> ExitCode {
    match write_reply(out, reply) {
        Ok(true) if reply.get("error").is_none() => ExitCode::SUCCESS,
        Ok(true) if reply["error"] == "invalid_request" => ExitCode::from(2),
        _ => ExitCode::from(4),
    }
}

pub(super) fn run(mut args: impl Iterator<Item = OsString>) -> ExitCode {
    let first = args.next();
    let name = first.as_deref().and_then(|s| s.to_str()).unwrap_or("");
    match name {
        "--help" | "-h" | "help" => return display(HELP),
        "--version" | "-V" => {
            return display(concat!("veya-worker ", env!("CARGO_PKG_VERSION"), "\n"));
        }
        _ => {}
    }
    let Some(op) = operation(name) else {
        return fail(2, "unknown operation. See --help.");
    };
    let mut args = args.peekable();
    if args
        .peek()
        .is_some_and(|arg| arg == "--help" || arg == "-h")
    {
        return display(HELP);
    }
    let Some((settings, input)) = Settings::parse(args, true) else {
        return fail(
            2,
            "invalid options. Use absolute model and runtime paths. See --help.",
        );
    };
    let line = match read(input.as_deref(), op) {
        Ok(line) => line,
        Err(error) if error.kind() == io::ErrorKind::InvalidData => {
            return fail(
                2,
                "expected one bounded JSON request matching the operation. See --help.",
            );
        }
        Err(_) => return fail(4, "unable to read input."),
    };
    let reply = Session::new(settings).handle(&line);
    if reply["error"] == "model_setup_failed" {
        return fail(3, "unable to load the local model or runtime.");
    }
    output(&mut io::stdout().lock(), &reply)
}
