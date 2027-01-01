//! MCP over line-delimited JSON-RPC. Stdout is reserved for protocol frames.
#![forbid(unsafe_code)]
mod schema;
mod tools;

use serde_json::{Value, json};
use std::ffi::OsString;
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use veya_worker_io::{MAX_FRAME, Worker};

const USAGE: &str = "veya-mcp --worker EXE --model DIR --runtime LIB [--multilingual DIR] [--threads 1..64]\nUse absolute local paths. Messages use MCP over stdio.";
const PROTOCOLS: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const MAX_LINE: usize = MAX_FRAME * 2;
const MAX_RESULT: usize = MAX_FRAME * 3;

struct Local {
    exe: PathBuf,
    args: Vec<OsString>,
    multilingual: bool,
    worker: Option<Worker>,
}

impl Local {
    fn parse(args: impl IntoIterator<Item = OsString>) -> Option<Self> {
        let mut exe = None;
        let mut flags = Vec::<OsString>::new();
        let mut args = args.into_iter();
        while let Some(arg) = args.next() {
            let value = args.next()?;
            if flags.contains(&arg) {
                return None;
            }
            match arg.to_str()? {
                "--worker" if exe.is_none() => {
                    let path = PathBuf::from(value);
                    if !path.is_absolute() || !path.is_file() {
                        return None;
                    }
                    exe = Some(path);
                    continue;
                }
                "--model" | "--runtime" | "--multilingual" => {
                    let path = std::path::Path::new(&value);
                    if !path.is_absolute()
                        || if arg == "--runtime" {
                            !path.is_file()
                        } else {
                            !path.is_dir()
                        }
                    {
                        return None;
                    }
                }
                "--threads" if (1..=64).contains(&value.to_str()?.parse::<u32>().ok()?) => (),
                _ => return None,
            }
            flags.extend([arg, value]);
        }
        let has = |key: &str| flags.iter().step_by(2).any(|arg| arg == key);
        if !has("--runtime") || !has("--model") {
            return None;
        }
        let multilingual = has("--multilingual");
        if !has("--threads") {
            flags.extend([OsString::from("--threads"), OsString::from("1")])
        }
        Some(Self {
            exe: exe?,
            args: flags,
            multilingual,
            worker: None,
        })
    }

    fn call(&mut self, body: Value) -> tools::Result<Value> {
        if self.worker.is_none() {
            let worker = Worker::spawn(&self.exe, &self.args).map_err(|_| "model_unavailable")?;
            self.worker = Some(worker);
        }
        match self.worker.as_mut().unwrap().call(body) {
            Ok(reply) => Ok(reply),
            Err(_) => {
                self.worker = None;
                Err("worker_failed")
            }
        }
    }
}

#[derive(Default)]
enum Phase {
    #[default]
    New,
    Initializing,
    Ready,
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

fn tool_response(result: tools::Result<Value>) -> Value {
    let reason = match result {
        Ok(data) => {
            let text = data.to_string();
            if text.len() <= MAX_RESULT {
                let mut result = json!({
                    "content":[{"type":"text","text":null}],"structuredContent":null,"isError":false
                });
                result["content"][0]["text"] = Value::String(text);
                result["structuredContent"] = data;
                return result;
            }
            "response_too_large"
        }
        Err(reason) => reason,
    };
    json!({"content":[{"type":"text","text":reason}],"isError":true})
}

fn respond(phase: &mut Phase, request: Value, local: &mut Local) -> Option<Value> {
    let id = &request["id"];
    let method = request["method"].as_str();
    let has_id = request.get("id").is_some();
    if request["jsonrpc"] != "2.0"
        || method.is_none()
        || (has_id && !(id.is_string() || id.is_i64() || id.is_u64()))
    {
        return Some(error(&Value::Null, -32600, "Invalid request"));
    }
    if !has_id {
        if method == Some("notifications/initialized") && matches!(phase, Phase::Initializing) {
            *phase = Phase::Ready;
        }
        return None;
    }
    let params = &request["params"];
    let invalid = || Some(error(id, -32602, "Invalid params"));
    if request.get("params").is_some() && !params.is_object() {
        return invalid();
    }
    let result = match method? {
        "ping" => json!({}),
        "initialize" if matches!(phase, Phase::New) => {
            let Some(version) = params["protocolVersion"].as_str() else {
                return invalid();
            };
            *phase = Phase::Initializing;
            json!({"protocolVersion":if PROTOCOLS.contains(&version){version}else{PROTOCOLS[0]},
            "capabilities":{"tools":{"listChanged":false}},
            "serverInfo":{"name":"veya","version":env!("CARGO_PKG_VERSION")}})
        }
        _ if !matches!(phase, Phase::Ready) => return Some(error(id, -32002, "Not initialized")),
        "tools/list" => {
            if params.get("cursor").is_some() {
                return invalid();
            }
            json!({"tools":schema::list()})
        }
        "tools/call" => {
            let Some(name) = params["name"].as_str() else {
                return invalid();
            };
            if !schema::known(name) {
                return Some(error(id, -32602, "Unknown tool"));
            }
            let arguments = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            if !arguments.is_object() {
                return invalid();
            }
            if local
                .worker
                .as_mut()
                .is_some_and(|child| !child.is_running())
            {
                local.worker = None;
            }
            tool_response(tools::run(
                name,
                arguments,
                local.multilingual,
                local.worker.is_some(),
                &mut |request| local.call(request),
            ))
        }
        _ => return Some(error(id, -32601, "Method not found")),
    };
    let mut response = json!({"jsonrpc":"2.0","id":id,"result":null});
    response["result"] = result;
    Some(response)
}

fn serve(mut input: impl BufRead, mut output: impl Write, mut local: Local) -> io::Result<()> {
    let mut phase = Phase::New;
    let mut buf = Vec::new();
    loop {
        buf.clear();
        let n = input
            .by_ref()
            .take((MAX_LINE + 1) as u64)
            .read_until(b'\n', &mut buf)?;
        if n == 0 {
            return Ok(());
        }
        if buf.pop() != Some(b'\n') {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid frame"));
        }
        let reply = match veya_worker_io::wire::parse(&buf) {
            Ok(req) => respond(&mut phase, req, &mut local),
            Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
        };
        if let Some(reply) = reply {
            serde_json::to_writer(&mut output, &reply)?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
    }
}

fn main() -> std::process::ExitCode {
    use std::process::ExitCode;
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let Some(local) = Local::parse(args) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if serve(io::stdin().lock(), io::stdout().lock(), local).is_err() {
        eprintln!("MCP stream closed after framing or I/O failure.");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests;
