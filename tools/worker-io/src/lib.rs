//! Bounded local worker transport.
#![forbid(unsafe_code)]

pub mod mapping;

use serde_json::Value;
use std::ffi::OsString;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender};
use std::time::Duration;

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
    serde_json::from_slice(&bytes).map_err(|_| invalid_frame())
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
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.stop();
    }
}

impl Worker {
    pub fn spawn(exe: &Path, args: &[OsString]) -> io::Result<Self> {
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
        };
        let input = worker.child.stdin.take().ok_or_else(invalid_frame)?;
        let output = worker.child.stdout.take().ok_or_else(invalid_frame)?;
        std::thread::Builder::new()
            .name("veya-worker-io".into())
            .spawn(move || pump(input, output, rx, reply))?;
        let ready = worker.receive(TIMEOUT)?;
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

    fn receive(&mut self, timeout: Duration) -> io::Result<Value> {
        self.responses.recv_timeout(timeout).map_err(|e| {
            self.stop();
            match e {
                RecvTimeoutError::Timeout => {
                    io::Error::new(io::ErrorKind::TimedOut, "worker timed out")
                }
                RecvTimeoutError::Disconnected => invalid_frame(),
            }
        })
    }

    pub fn is_running(&mut self) -> bool {
        self.requests.is_some() && matches!(self.child.try_wait(), Ok(None))
    }

    pub fn call(&mut self, request: Value) -> io::Result<Value> {
        self.call_timeout(request, TIMEOUT)
    }

    pub fn call_timeout(&mut self, mut request: Value, timeout: Duration) -> io::Result<Value> {
        let id = self.next_id;
        let object = request.as_object_mut().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "expected worker request")
        })?;
        object.insert("id".into(), Value::from(id));
        let mut bytes = serde_json::to_vec(&request)?;
        if bytes.len() > MAX_FRAME {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "request exceeds frame limit",
            ));
        }
        bytes.push(b'\n');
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
        let mut response = self.receive(timeout)?;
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
}
