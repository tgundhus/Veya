use super::*;
use serde_json::json;

fn args<const N: usize>(tokens: [&str; N]) -> impl Iterator<Item = OsString> {
    tokens.into_iter().map(OsString::from)
}

#[test]
fn commands_and_json_names_agree() {
    for (name, expected) in [
        ("select", "select"),
        ("decide", "decide"),
        ("predict", "predict"),
        ("predict-batch", "predict_batch"),
        ("predict-long", "predict_long"),
    ] {
        let op = operation(name).unwrap();
        assert_eq!(op, expected);
        assert_eq!(operation(expected), Some(expected));
        let body = if op == "predict_batch" {
            json!({"states":["a", "b"]})
        } else {
            json!({"state":"Sjekk kontoen min"})
        };
        let line = request(body.to_string().as_bytes(), op).unwrap();
        let parsed: Value = serde_json::from_slice(&line).unwrap();
        assert_eq!(parsed["op"], expected);
        assert_eq!(parsed["id"], 1);
    }
    for name in ["graph", "clear", "arbitrary", "--model"] {
        assert!(operation(name).is_none());
    }
}

#[test]
fn command_line_keeps_pipe_mode_separate() {
    let base = std::env::current_dir().unwrap();
    let path = base.to_str().unwrap();
    let bare = ["--model", path, "--runtime", path];
    let (settings, source) = Settings::parse(args(bare), true).unwrap();
    assert_eq!(settings.threads.get(), 1);
    assert_eq!(source, None);
    assert!(Settings::parse(args(bare), false).is_none());
    let pipe = ["--model", path, "--runtime", path, "--threads", "2"];
    assert!(Settings::parse(args(pipe), false).is_some());
    assert!(Settings::parse(args(pipe).chain(args(["--input", "-"])), false).is_none());
    let cli = args(pipe).chain(args(["--input", "my request.json"]));
    let (settings, input) = Settings::parse(cli, true).unwrap();
    assert_eq!(input.as_deref(), Some(Path::new("my request.json")));
    assert_eq!(settings.threads.get(), 2);
    for extra in [
        ["--threads", "0"],
        ["--threads", "65"],
        ["--runtime", path],
        ["--input", ""],
        ["--graph", path],
        ["--program", path],
    ] {
        assert!(Settings::parse(args(bare).chain(args(extra)), true).is_none());
    }
    assert!(
        Settings::parse(
            args(bare).chain(args(["--input", "-", "--input", "-"])),
            true
        )
        .is_none()
    );
    let graph = ["--graph", path, "--runtime", path, "--threads", "1"];
    assert!(Settings::parse(args(graph), true).is_none());
    assert!(Settings::parse(args(graph), false).unwrap().0.graph);
}

#[test]
fn accepts_windows_files_and_preserves_private_data() {
    let body = "\u{feff}  {\r\n  \"state\": \"hello \\\"ø\\\"\\nβ\", \"op\": \"decide\", \"id\": 42\r\n}\r\n";
    let encoded = request(body.as_bytes(), "decide").unwrap();
    let parsed: Value = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(
        parsed,
        json!({"state":"hello \"ø\"\nβ","op":"decide","id":42})
    );
    let duplicate = br#"{"state":"x","state":"y","instructions":"","options":[["a","b"]]}"#;
    let prepared = request(duplicate.as_slice(), "select").unwrap();
    assert!(super::super::decode(&prepared).is_err());
}

#[test]
fn rejects_invalid_envelopes_before_loading_a_model() {
    for body in [
        "",
        "[]",
        "{}",
        r#"{"state":"x"} {"state":"y"}"#,
        r#"{"state":"x","op":"clear"}"#,
        r#"{"state":"x","id":9007199254740992}"#,
        r#"{"state":"x","id":0}"#,
        r#"{"state":"x","id":null}"#,
        r#"{"state":"x","id":1.5}"#,
        r#"{"states":["x"]}"#,
    ] {
        assert_eq!(
            request(body.as_bytes(), "predict").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
    assert!(request([0xff].as_slice(), "predict").is_err());
}

#[test]
fn bound_includes_operation_id_and_utf8_bytes() {
    let overhead = request(br#"{"state":""}"#.as_slice(), "predict")
        .unwrap()
        .len();
    let text = "ø".repeat((MAX_LINE - overhead) / 2);
    let pad = "x".repeat(MAX_LINE - overhead - text.len());
    let frame = format!("{{\"state\":\"{text}{pad}\"}}\r\n");
    assert_eq!(
        request(frame.as_bytes(), "predict").unwrap().len(),
        MAX_LINE
    );
    assert!(request(frame.replace('ø', "øx").as_bytes(), "predict").is_err());
    assert!(request(io::repeat(b' '), "predict").is_err());
}

#[test]
fn leading_whitespace_counts_after_inserting_defaults() {
    for body in [
        r#"{"state":"x"}"#,
        r#"{"state":"x","id":2}"#,
        r#"{"state":"x","op":"predict"}"#,
    ] {
        let overhead = request(body.as_bytes(), "predict").unwrap().len();
        let padding = " ".repeat(MAX_LINE - overhead);
        let exact = format!("\u{feff}{padding}{body}\r\n");
        let encoded = request(exact.as_bytes(), "predict").unwrap();
        assert_eq!(encoded.len(), MAX_LINE);
        assert!(encoded.starts_with(padding.as_bytes()));
        let excess = format!("\u{feff}{padding}\t{body}\r\n");
        assert!(request(excess.as_bytes(), "predict").is_err());
    }
}

#[test]
fn command_prints_one_result_and_no_handshake() {
    for (reply, code) in [
        (json!({"id":9,"reason":"low_confidence","passes":1}), 0u8),
        (json!({"id":9,"error":"invalid_request"}), 2),
        (json!({"id":9,"error":"truncated"}), 4),
    ] {
        let mut bytes = Vec::new();
        assert_eq!(output(&mut bytes, &reply), ExitCode::from(code));
        assert_eq!(bytes, format!("{reply}\n").as_bytes());
    }
    let mut bytes = Vec::new();
    let large = json!({"id":1,"fields":{"x":"a".repeat(MAX_LINE)}});
    assert_eq!(output(&mut bytes, &large), ExitCode::from(4));
    assert_eq!(
        serde_json::from_slice::<Value>(&bytes).unwrap(),
        json!({"id":1,"error":"response_too_large"})
    );
}
