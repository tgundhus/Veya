//! Bounded local worker transport.
#![forbid(unsafe_code)]

pub mod mapping;
pub mod wire;

use serde_json::Value;
use std::ffi::OsString;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::{Duration, Instant};

pub const MAX_FRAME: usize = 65_536;
const MAX_ID: u64 = (1 << 53) - 1;
const TIMEOUT: Duration = Duration::from_secs(60);

fn invalid_frame() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid worker reply")
}

fn read_frame(reader: &mut impl BufRead) -> io::Result<Value> {
    let mut bytes = Vec::new();
    reader
        .take(MAX_FRAME as u64 + 1)
        .read_until(b'\n', &mut bytes)?;
    if bytes.pop() != Some(b'\n') {
        return Err(invalid_frame());
    }
    wire::parse(&bytes).map_err(|_| invalid_frame())
}

// Some characters take six bytes on the wire. Bound the serialized frame as
// it grows, including when a client supplies structured or escaped text.
struct Frame(Vec<u8>);

impl Write for Frame {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_FRAME - self.0.len() {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encode(request: &Value) -> io::Result<Vec<u8>> {
    let mut frame = Frame(Vec::new());
    serde_json::to_writer(&mut frame, request)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "request exceeds frame limit"))?;
    frame.0.push(b'\n');
    Ok(frame.0)
}

#[derive(Clone, Copy)]
struct Budget {
    start: Instant,
    timeout: Duration,
}

impl Budget {
    fn new(timeout: Duration) -> Self {
        Self {
            start: Instant::now(),
            timeout,
        }
    }

    fn remaining(self, shutdown: Option<&AtomicBool>) -> io::Result<Duration> {
        if shutdown.is_some_and(|s| s.load(Ordering::Acquire)) {
            return Err(io::ErrorKind::Interrupted.into());
        }
        let left = self.timeout.saturating_sub(self.start.elapsed());
        if left.is_zero() {
            return Err(io::ErrorKind::TimedOut.into());
        }
        Ok(left)
    }
}

fn wait_for_reply(
    inbox: &Receiver<Value>,
    budget: Budget,
    shutdown: Option<&AtomicBool>,
) -> io::Result<Value> {
    loop {
        let left = budget.remaining(shutdown)?;
        let wait = if shutdown.is_some() {
            left.min(Duration::from_millis(100))
        } else {
            left
        };
        match inbox.recv_timeout(wait) {
            Ok(reply) => {
                budget.remaining(shutdown)?;
                return Ok(reply);
            }
            Err(RecvTimeoutError::Disconnected) => return Err(invalid_frame()),
            Err(RecvTimeoutError::Timeout) => (),
        }
    }
}

// The I/O thread owns both child pipes. A timeout on either a full input
// pipe or an incomplete output frame lets the controlling thread kill the
// child. Dropping the input sender ends an idle session.
fn pump(
    mut input: ChildStdin,
    output: ChildStdout,
    requests: Receiver<Vec<u8>>,
    responses: SyncSender<Value>,
) -> io::Result<()> {
    let mut output = BufReader::new(output);
    while responses.send(read_frame(&mut output)?).is_ok() {
        let Ok(bytes) = requests.recv() else {
            break;
        };
        input.write_all(&bytes)?;
        input.flush()?;
    }
    Ok(())
}

/// One session. A transport error invalidates the session. A rejected request
/// with a matching ID returns the worker's error frame and preserves it.
pub struct Worker {
    child: Child,
    requests: Option<SyncSender<Vec<u8>>>,
    responses: Receiver<Value>,
    next_id: u64,
    shutdown: Option<Arc<AtomicBool>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Worker {
    pub fn spawn(exe: &Path, args: &[OsString]) -> io::Result<Self> {
        Self::launch(exe, args, TIMEOUT, None)
    }

    /// Allow a service to interrupt readiness and active inference waits on
    /// shutdown, including when the child's native runtime has stopped responding.
    pub fn spawn_interruptible(
        exe: &Path,
        args: &[OsString],
        timeout: Duration,
        shutdown: Arc<AtomicBool>,
    ) -> io::Result<Self> {
        Self::launch(exe, args, timeout, Some(shutdown))
    }

    fn launch(
        exe: &Path,
        args: &[OsString],
        timeout: Duration,
        shutdown: Option<Arc<AtomicBool>>,
    ) -> io::Result<Self> {
        let budget = Budget::new(timeout);
        budget.remaining(shutdown.as_deref())?;
        if !exe.is_absolute() || !exe.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected absolute worker path",
            ));
        }
        #[cfg(windows)]
        if !exe
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case(std::ffi::OsStr::new("exe")))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected native executable",
            ));
        }
        let (tx, rx) = mpsc::sync_channel(1);
        let (reply, inbox) = mpsc::sync_channel(1);
        budget.remaining(shutdown.as_deref())?;
        let child = Command::new(exe)
            .args(args)
            .env_remove("VEYA_API_KEY")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut worker = Self {
            child,
            requests: Some(tx),
            responses: inbox,
            next_id: 1,
            shutdown,
        };
        let input = worker.child.stdin.take().ok_or_else(invalid_frame)?;
        let output = worker.child.stdout.take().ok_or_else(invalid_frame)?;
        std::thread::Builder::new()
            .name("veya-worker-io".into())
            .spawn(move || pump(input, output, rx, reply))?;
        let ready = worker.receive(budget)?;
        if ready["version"] != 1 || ready["ready"] != true {
            return Err(invalid_frame());
        }
        Ok(worker)
    }

    fn stop(&mut self) {
        if self.requests.take().is_some() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    fn receive(&mut self, budget: Budget) -> io::Result<Value> {
        wait_for_reply(&self.responses, budget, self.shutdown.as_deref())
            .inspect_err(|_| self.stop())
    }

    pub fn is_running(&mut self) -> bool {
        self.requests.is_some() && matches!(self.child.try_wait(), Ok(None))
    }

    pub fn call(&mut self, request: Value) -> io::Result<Value> {
        self.call_timeout(request, TIMEOUT)
    }

    pub fn call_timeout(&mut self, mut request: Value, timeout: Duration) -> io::Result<Value> {
        let budget = Budget::new(timeout);
        budget
            .remaining(self.shutdown.as_deref())
            .inspect_err(|_| self.stop())?;
        let id = self.next_id;
        let object = request.as_object_mut().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "expected worker request")
        })?;
        object.insert("id".into(), Value::from(id));
        let bytes = encode(&request)?;
        // Encoding and queueing share the caller's budget with inference.
        budget
            .remaining(self.shutdown.as_deref())
            .inspect_err(|_| self.stop())?;
        if !self
            .requests
            .as_ref()
            .is_some_and(|tx| tx.try_send(bytes).is_ok())
        {
            self.stop();
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "worker unavailable",
            ));
        }
        let mut response = self.receive(budget)?;
        if response["id"].as_u64() != Some(id) {
            self.stop();
            return Err(invalid_frame());
        }
        response
            .as_object_mut()
            .ok_or_else(invalid_frame)?
            .remove("id");
        self.next_id = if id == MAX_ID { 1 } else { id + 1 };
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_frame_at_a_time() {
        let mut data = &b"{\"a\":1}\n{\"a\":2}\n"[..];
        assert_eq!(read_frame(&mut data).unwrap()["a"], 1);
        assert_eq!(read_frame(&mut data).unwrap()["a"], 2);
        assert!(read_frame(&mut data).is_err());
        assert!(read_frame(&mut &b"{}"[..]).is_err());
    }

    #[test]
    fn ambiguous_worker_replies_are_not_correlated() {
        for frame in [
            r#"{"id":1,"\u0069d":2}"#,
            r#"{"id":1,"fields":{"urgent":false,"urgent":true}}"#,
        ] {
            let line = format!("{frame}\n");
            let err = read_frame(&mut line.as_bytes()).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn strict_maximum_and_newline() {
        let mut bytes = vec![b' '; MAX_FRAME - 2];
        bytes.extend(b"{}\n");
        assert!(read_frame(&mut bytes.as_slice()).is_ok());
        bytes.insert(0, b' ');
        assert!(read_frame(&mut bytes.as_slice()).is_err());
    }

    #[test]
    fn no_path_search() {
        assert!(Worker::spawn(Path::new("veya-worker"), &[]).is_err());
    }

    #[test]
    fn encoded_limit_includes_json_escapes_but_not_newline() {
        let max = Value::from("v".repeat(MAX_FRAME - 2));
        assert_eq!(encode(&max).unwrap().len(), MAX_FRAME + 1);
        let escaped = Value::from("\0".repeat(MAX_FRAME / 6 + 1));
        assert_eq!(
            encode(&escaped).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn pending_reply_can_be_interrupted_without_waiting_for_timeout() {
        let (_tx, rx) = mpsc::sync_channel(1);
        let stop = AtomicBool::new(true);
        let err = wait_for_reply(&rx, Budget::new(TIMEOUT), Some(&stop)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        let err = wait_for_reply(&rx, Budget::new(Duration::ZERO), None).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
    }

    #[test]
    fn startup_and_encoding_do_not_reset_the_reply_deadline() {
        let result = Worker::spawn_interruptible(
            Path::new("not-a-process"),
            &[],
            Duration::ZERO,
            Arc::new(AtomicBool::new(false)),
        );
        assert!(matches!(result, Err(e) if e.kind() == io::ErrorKind::TimedOut));

        let (tx, rx) = mpsc::sync_channel(1);
        tx.send(Value::from(42)).unwrap();
        let spent = Budget {
            start: Instant::now() - Duration::from_secs(2),
            timeout: Duration::from_secs(1),
        };
        let err = wait_for_reply(&rx, spent, None).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert_eq!(rx.try_recv().unwrap(), 42);
    }
}
