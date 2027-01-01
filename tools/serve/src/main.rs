//! Loopback-only Veya JSON server.
#![forbid(unsafe_code)]

mod contract;
mod http;
#[cfg(test)]
mod live;

use serde_json::{Value, json};
use std::env;
use std::ffi::OsString;
use std::io;
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use std::thread;
use std::time::{Duration, Instant};
use veya_worker_io::Worker;

const USAGE: &str = "veya-serve --worker PATH --model DIR --runtime PATH [--multilingual DIR] [--threads 1..64] [--port PORT]\nAll paths must be absolute. Binds to 127.0.0.1. Set VEYA_API_KEY to require a bearer token.";
const MAX_CLIENTS: usize = 8;
const INFERENCE_LIMIT: Duration = Duration::from_secs(30);

struct Server {
    worker: Mutex<Worker>,
    executable: PathBuf,
    arguments: Vec<OsString>,
    shutdown: Arc<AtomicBool>,
    bearer: Option<String>,
    port: u16,
    multilingual: bool,
    strict: bool,
}

type Status = (u16, &'static str);
const BUSY: Status = (503, "worker unavailable");
const INVALID: Status = (422, "invalid request");
const FAILED: Status = (500, "inference failed");

impl Server {
    fn start(
        mut args: impl Iterator<Item = OsString>,
    ) -> Result<(Self, TcpListener), &'static str> {
        let mut exe = None;
        let mut threads = None;
        let mut port = None;
        let mut multilingual = false;
        let mut worker_args = vec![];
        while let Some(flag) = args.next() {
            let value = args.next().ok_or(USAGE)?;
            match flag.to_str() {
                Some("--worker") if exe.is_none() => exe = Some(PathBuf::from(value)),
                Some("--port") if port.is_none() => port = Some(value),
                Some("--threads") if threads.is_none() => threads = Some(value),
                Some("--model" | "--runtime" | "--multilingual") => {
                    multilingual |= flag == "--multilingual";
                    worker_args.extend([flag, value]);
                }
                _ => return Err(USAGE),
            }
        }
        let port: u16 = port
            .or_else(|| env::var_os("VEYA_PORT"))
            .unwrap_or_else(|| "8000".into())
            .to_str()
            .and_then(|n| n.parse().ok())
            .ok_or("invalid port")?;
        let threads = threads
            .or_else(|| env::var_os("VEYA_THREADS"))
            .unwrap_or_else(|| "1".into());
        worker_args.extend(["--threads".into(), threads]);
        let strict = match env::var("VEYA_JEV_STRICT").as_deref() {
            Ok("1" | "true") => true,
            Ok("0" | "false") | Err(env::VarError::NotPresent) => false,
            _ => return Err("invalid VEYA_JEV_STRICT"),
        };
        let bearer = match env::var("VEYA_API_KEY") {
            Err(env::VarError::NotPresent) => None,
            Ok(key)
                if (1..=512).contains(&key.len()) && key.bytes().all(|b| b.is_ascii_graphic()) =>
            {
                Some(format!("Bearer {key}"))
            }
            _ => return Err("invalid VEYA_API_KEY"),
        };
        let executable = exe.ok_or(USAGE)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker = Worker::spawn_interruptible(
            &executable,
            &worker_args,
            INFERENCE_LIMIT,
            shutdown.clone(),
        )
        .map_err(
            |_| "worker startup failed, check absolute paths, limits and model configuration",
        )?;
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
            .map_err(|_| "cannot bind loopback port")?;
        let port = listener
            .local_addr()
            .map_err(|_| "invalid listener")?
            .port();
        Ok((
            Self {
                worker: Mutex::new(worker),
                executable,
                arguments: worker_args,
                shutdown,
                bearer,
                port,
                multilingual,
                strict,
            },
            listener,
        ))
    }

    fn respond(&self, stream: &mut TcpStream) -> Result<(Value, Option<Duration>), Status> {
        let incoming = http::read(stream, self.port, self.bearer.as_deref(), &self.shutdown)?;
        let Some((route, body)) = incoming else {
            let online = match self.worker.try_lock() {
                Ok(mut worker) => worker.is_running(),
                Err(TryLockError::WouldBlock) => true,
                Err(TryLockError::Poisoned(_)) => false,
            };
            return if online {
                Ok((json!({"status":"ok"}), None))
            } else {
                Err(BUSY)
            };
        };
        let mut request = contract::prepare(&route, body, self.multilingual)?;
        let start = Instant::now();
        let reply = self
            .forward(contract::for_worker(&route, &mut request))
            .map_err(|err| match err.kind() {
                io::ErrorKind::InvalidInput => (413, "frame too large"),
                io::ErrorKind::TimedOut => (504, "inference timeout"),
                _ => BUSY,
            })?;
        let elapsed = start.elapsed();
        match reply["error"].as_str() {
            Some("invalid_request") => Err(INVALID),
            Some("truncated") => Err((422, "truncated")),
            Some("response_too_large") => Err((422, "response too large")),
            Some(_) => Err(FAILED),
            None => Ok((
                contract::output(&route, &request, reply, self.strict)?,
                Some(elapsed),
            )),
        }
    }

    fn forward(&self, request: Value) -> io::Result<Value> {
        let mut worker = self
            .worker
            .try_lock()
            .map_err(|_| io::Error::from(io::ErrorKind::WouldBlock))?;
        let started = Instant::now();
        // Replace a failed session only for a *new* caller. A timeout or
        // unexpected exit may have occurred after the preceding call ran.
        if !worker.is_running() {
            *worker = Worker::spawn_interruptible(
                &self.executable,
                &self.arguments,
                INFERENCE_LIMIT.saturating_sub(started.elapsed()),
                self.shutdown.clone(),
            )
            .map_err(|error| match error.kind() {
                io::ErrorKind::TimedOut => error,
                _ => io::Error::other("worker restart failed"),
            })?;
        }
        worker.call_timeout(request, INFERENCE_LIMIT.saturating_sub(started.elapsed()))
    }

    fn run(self, listener: TcpListener) -> io::Result<()> {
        let stop = self.shutdown.clone();
        let stopping = stop.clone();
        let addr = listener.local_addr()?;
        ctrlc::set_handler(move || {
            stopping.store(true, Ordering::Release);
            // Wake a blocking accept without polling during idle periods.
            let _ = TcpStream::connect_timeout(&addr, Duration::from_millis(250));
        })
        .map_err(io::Error::other)?;
        println!("Veya listening on http://{addr}");
        let server = Arc::new(self);
        let mut clients = Vec::<thread::JoinHandle<()>>::new();
        for connection in listener.incoming() {
            if stop.load(Ordering::Acquire) {
                break;
            }
            let mut stream = match connection {
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::Interrupted
                            | io::ErrorKind::ConnectionAborted
                            | io::ErrorKind::ConnectionReset
                    ) =>
                {
                    continue;
                }
                other => other?,
            };
            clients.retain(|job| !job.is_finished());
            if clients.len() == MAX_CLIENTS {
                let _ = http::send(&mut stream, Err(BUSY));
                continue;
            }
            let service = server.clone();
            clients.push(thread::Builder::new().spawn(move || {
                let result = service.respond(&mut stream);
                let _ = http::send(&mut stream, result);
            })?);
        }
        drop(listener);
        for job in clients {
            let _ = job.join();
        }
        Ok(())
    }
}

fn main() -> std::process::ExitCode {
    let mut args = env::args_os().skip(1).peekable();
    if args.peek().is_some_and(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return std::process::ExitCode::SUCCESS;
    }
    let result = Server::start(args).and_then(|(server, listener)| {
        server
            .run(listener)
            .map_err(|_| "server stopped unexpectedly")
    });
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::ExitCode::FAILURE
        }
    }
}
