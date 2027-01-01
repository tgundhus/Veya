use super::Status;
use serde_json::{Value, json};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;
use veya_worker_io::{MAX_FRAME, wire};

const BAD: Status = (400, "invalid request");
const FORBIDDEN: Status = (403, "local clients only");
const TIMEOUT: Status = (408, "request timeout");
const LARGE: Status = (413, "request too large");
const HEADERS: usize = 8192;

fn header<'a>(request: &httparse::Request<'_, 'a>, name: &str) -> Result<Option<&'a str>, Status> {
    let mut matches = request
        .headers
        .iter()
        .filter(|h| h.name.eq_ignore_ascii_case(name));
    let value = matches
        .next()
        .map(|h| std::str::from_utf8(h.value))
        .transpose()
        .map_err(|_| BAD)?;
    if matches.next().is_some() {
        return Err(BAD);
    }
    Ok(value)
}

// Exactly one request per socket. Reject browser origins and non-loopback
// Host names even when the TCP peer itself is local.
fn inspect(
    request: &httparse::Request<'_, '_>,
    port: u16,
    bearer: Option<&str>,
) -> Result<usize, Status> {
    let host = header(request, "Host")?.ok_or(BAD)?;
    if !["localhost", "127.0.0.1"].iter().any(|h| {
        host.eq_ignore_ascii_case(&format!("{h}:{port}"))
            || (port == 80 && host.eq_ignore_ascii_case(h))
    }) || header(request, "Origin")?.is_some()
        || header(request, "Sec-Fetch-Site")?.is_some()
        || header(request, "Forwarded")?.is_some()
        || header(request, "X-Forwarded-For")?.is_some()
    {
        return Err(FORBIDDEN);
    }
    if request.version != Some(1)
        || header(request, "Transfer-Encoding")?.is_some()
        || header(request, "Content-Encoding")?.is_some()
        || header(request, "Expect")?.is_some()
    {
        return Err(BAD);
    }
    let length = header(request, "Content-Length")?;
    match (request.method, request.path) {
        (Some("GET"), Some("/health")) if matches!(length, None | Some("0")) => return Ok(0),
        (Some("POST"), _) => (),
        _ => return Err((404, "unknown route")),
    }
    if let Some(key) = bearer {
        let sent = header(request, "Authorization")?.unwrap_or("");
        if !bool::from(sent.as_bytes().ct_eq(key.as_bytes())) {
            return Err((401, "authorization required"));
        }
    }
    if !header(request, "Content-Type")?
        .and_then(|s| s.split(';').next())
        .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"))
    {
        return Err((415, "expected JSON"));
    }
    let raw = length.ok_or((411, "length required"))?;
    if raw.is_empty() || !raw.bytes().all(|n| n.is_ascii_digit()) {
        return Err(BAD);
    }
    match raw.parse::<usize>() {
        Ok(0) => Err(BAD),
        Ok(n @ 1..=MAX_FRAME) => Ok(n),
        _ => Err(LARGE),
    }
}

fn receive(
    stream: &mut TcpStream,
    data: &mut [u8],
    deadline: Instant,
    shutdown: &AtomicBool,
) -> Result<usize, Status> {
    while !shutdown.load(Ordering::Acquire) {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or(TIMEOUT)?;
        stream
            .set_read_timeout(Some(remaining.min(Duration::from_millis(200))))
            .map_err(|_| TIMEOUT)?;
        match stream.read(data) {
            Ok(0) => return Err(BAD),
            Ok(n) => return Ok(n),
            Err(err)
                if matches!(
                    err.kind(),
                    io::ErrorKind::TimedOut
                        | io::ErrorKind::WouldBlock
                        | io::ErrorKind::Interrupted
                ) => {}
            Err(_) => return Err(BAD),
        }
    }
    Err(super::BUSY)
}

pub fn read(
    stream: &mut TcpStream,
    port: u16,
    bearer: Option<&str>,
    shutdown: &AtomicBool,
) -> Result<Option<(String, Value)>, Status> {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut input = [0; HEADERS];
    let mut used = 0;
    let (offset, length, path) = loop {
        if used == input.len() {
            return Err((431, "headers too large"));
        }
        used += receive(stream, &mut input[used..], deadline, shutdown)?;
        let mut headers = [httparse::EMPTY_HEADER; 32];
        let mut parsed = httparse::Request::new(&mut headers);
        if let httparse::Status::Complete(n) = parsed.parse(&input[..used]).map_err(|_| BAD)? {
            break (
                n,
                inspect(&parsed, port, bearer)?,
                parsed.path.ok_or(BAD)?.to_owned(),
            );
        }
    };
    let mut received = used - offset;
    if received > length {
        return Err(BAD);
    }
    if length == 0 {
        return Ok(None);
    }
    let mut body = vec![0; length];
    body[..received].copy_from_slice(&input[offset..used]);
    while received < length {
        received += receive(stream, &mut body[received..], deadline, shutdown)?;
    }
    Ok(Some((path, wire::parse(&body).map_err(|_| BAD)?)))
}

pub fn send(
    stream: &mut TcpStream,
    result: Result<(Value, Option<Duration>), Status>,
) -> io::Result<()> {
    let (status, value, timing) = match result {
        Ok((value, elapsed)) => (200, value, elapsed),
        Err((status, detail)) => (status, json!({"detail":detail}), None),
    };
    let body = serde_json::to_vec(&value)?;
    let extra = match status {
        401 => "WWW-Authenticate: Bearer\r\n",
        503 => "Retry-After: 1\r\n",
        _ => "",
    };
    let mut response = format!(
        "HTTP/1.1 {status} {}\r\nConnection: close\r\nCache-Control: no-store\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}",
        if status == 200 { "OK" } else { "Error" },
        body.len()
    );
    if let Some(duration) = timing {
        let ms = duration.as_secs_f64() * 1_000.;
        response.push_str(&format!(
            "Server-Timing: inference;dur={ms:.2}\r\nX-Inference-Time-Ms: {ms:.2}\r\n"
        ));
    }
    response.push_str("\r\n");
    let deadline = Instant::now() + Duration::from_secs(3);
    for mut bytes in [response.as_bytes(), body.as_slice()] {
        while !bytes.is_empty() {
            let remaining = deadline
                .checked_duration_since(Instant::now())
                .ok_or(io::ErrorKind::TimedOut)?;
            stream.set_write_timeout(Some(remaining))?;
            let sent = stream.write(bytes)?;
            if sent == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
            bytes = &bytes[sent..];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shutdown_does_not_wait_for_an_idle_client() {
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let _idle = TcpStream::connect(addr).unwrap();
        let mut stream = listener.accept().unwrap().0;
        assert_eq!(
            read(&mut stream, addr.port(), None, &AtomicBool::new(true)),
            Err(super::super::BUSY)
        );
        let expired = Instant::now() - Duration::from_millis(1);
        assert_eq!(
            receive(&mut stream, &mut [0; 8], expired, &AtomicBool::new(false)),
            Err(TIMEOUT)
        );
    }

    fn inspect_post(headers: &str, key: Option<&str>) -> Result<usize, Status> {
        let input = format!(
            "POST /predict HTTP/1.1\r\nContent-Type: application/json\r\n{headers}\r\n\r\n"
        );
        let mut storage = [httparse::EMPTY_HEADER; 16];
        let mut request = httparse::Request::new(&mut storage);
        request.parse(input.as_bytes()).unwrap().unwrap();
        inspect(&request, 8091, key)
    }

    #[test]
    fn only_explicit_local_nonbrowser_clients() {
        let valid = "Host: localhost:8091\r\nContent-Length: 7";
        assert_eq!(inspect_post(valid, None), Ok(7));
        for additional in [
            "Origin: null",
            "Sec-Fetch-Site: same-origin",
            "Host: localhost:8091",
            "Transfer-Encoding: chunked",
            "Content-Length: 7",
        ] {
            assert!(inspect_post(&format!("{valid}\r\n{additional}"), None).is_err());
        }
        assert_eq!(
            inspect_post("Host: site.invalid:8091", None),
            Err(FORBIDDEN)
        );
        assert_eq!(
            inspect_post("Host: 127.0.0.1:8091\r\nContent-Length: 65537", None),
            Err(LARGE)
        );
    }

    #[test]
    fn bearer_required_before_body_read() {
        let key = Some("Bearer synthetic");
        let base = "Host: 127.0.0.1:8091\r\nContent-Length: 2";
        assert_eq!(inspect_post(base, key).unwrap_err().0, 401);
        assert_eq!(
            inspect_post(&format!("{base}\r\nAuthorization: Bearer synthetic"), key),
            Ok(2)
        );
    }
}
