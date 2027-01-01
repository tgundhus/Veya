use super::*;
use std::io::{Read, Write};

fn request(server: &Server, listener: &TcpListener, path: &str, body: Value) -> (u16, Value) {
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut peer = listener.accept().unwrap().0;
    let body = body.to_string();
    write!(client,"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nAuthorization: Bearer synthetic\r\nContent-Length: {}\r\n\r\n{body}",server.port,body.len()).unwrap();
    let reply = server.respond(&mut peer);
    http::send(&mut peer, reply).unwrap();
    drop(peer);
    let mut result = String::new();
    client.read_to_string(&mut result).unwrap();
    let (headers, payload) = result.split_once("\r\n\r\n").unwrap();
    let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, serde_json::from_str(payload).unwrap())
}

#[test]
#[ignore = "requires VEYA_TEST_RUST_WORKER, VEYA_TEST_MODEL and ORT_DYLIB_PATH"]
fn loopback_routes_share_one_local_worker() {
    let args = [
        "--worker".into(),
        env::var_os("VEYA_TEST_RUST_WORKER").unwrap(),
        "--model".into(),
        env::var_os("VEYA_TEST_MODEL").unwrap(),
        "--runtime".into(),
        env::var_os("ORT_DYLIB_PATH").unwrap(),
        "--port".into(),
        "0".into(),
        "--threads".into(),
        "3".into(),
    ];
    let (mut server, listener) = Server::start(args.into_iter()).unwrap();
    server.bearer = Some("Bearer synthetic".to_string());
    server.strict = false;
    let post = |path: &str, body| request(&server, &listener, path, body);
    assert_eq!(post("/predict", json!({"state":"bad"})).0, 422);
    let case: Value =
        serde_json::from_str(include_str!("../../../veya-rust/tests/fixtures/noul.json")).unwrap();
    let (code, norwegian) = post("/predict", case["named"].clone());
    assert_eq!(code, 200);
    assert!(norwegian["answers"]["urgent"]["probability"].is_number());
    let wire = json!({"state":case["named"]["state"],"questions":case["wire"]});
    assert_eq!(post("/predict", wire), (200, norwegian));
    let state = "I forgot my password.";
    let questions = json!({"urgent":{"type":"noul","instructions":"Is this urgent?"}});
    let payload = json!({"state":state,"questions":questions});
    let (status, single) = post("/predict", payload.clone());
    assert_eq!(status, 200);
    assert!(single["answers"]["urgent"]["probability"].is_number());
    assert!(single.get("id").is_none());
    let (_, legacy) = post("/v1/systemone", payload.clone());
    assert_eq!(
        single["answers"]["urgent"]["probability"],
        legacy["answers"]["urgent"]["noul"]
    );
    assert_eq!(legacy["routing"]["model"], "english");
    let (_, batch) = post(
        "/v1/systemone/batch",
        json!({"states":[state,state],"questions":questions}),
    );
    assert_eq!(batch["results"][1], legacy);
    let (status, mixed) = post(
        "/v1/systemone/batch",
        json!({"states":[state,"My invoice is wrong."],"questions":{
            "topic":{"type":"choice","instructions":"Topic?","criteria":{"access":"password","billing":"charges"}},
            "rating":{"type":"score","instructions":"Priority?","criteria":["low","normal","high"]}
        }}),
    );
    assert_eq!(status, 200);
    let rows = mixed["results"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for row in rows {
        let answers = &row["answers"];
        assert!(matches!(
            answers["topic"]["choice"].as_str(),
            Some("access" | "billing")
        ));
        assert_eq!(answers["rating"]["legend"]["2"], "high");
        assert!(answers["rating"]["x_jev_confidence"].is_number());
    }
    assert_eq!(post("/predict_long", payload).0, 200);
    let (_, decision) = post(
        "/decide",
        json!({"state":state,"schema":{"type":"object","properties":{"urgent":{"type":"boolean","description":"Is this urgent?"}}}}),
    );
    assert!(decision["fields"]["urgent"].is_boolean());
    let select = json!({"state":state,"instructions":"Which team?","options":[["access","password"],["billing","charges"]],"cache":true});
    assert_eq!(post("/select", select.clone()).1["cached"], false);
    assert_eq!(post("/select", select.clone()).1["cached"], true);
    {
        let mut worker = server.worker.lock().unwrap();
        let error = worker
            .call_timeout(json!({"op":"clear"}), Duration::ZERO)
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(!worker.is_running());
    }
    // A new request starts a fresh child, no cache from the lost session.
    assert_eq!(post("/select", select.clone()).1["cached"], false);
    assert_eq!(post("/select", select.clone()).1["cached"], true);
    assert_eq!(post("/clear", json!({})).1["cleared"], true);
    assert_eq!(post("/select", select).1["cached"], false);
}
