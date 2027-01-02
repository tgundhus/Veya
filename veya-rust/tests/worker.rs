//! Exercise the packaged protocol over private pipes with the actual English INT8 model.
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use serde_json::{Value, json};

#[test]
fn one_shot_reports_bad_requests_before_trying_to_load_a_model() {
    let missing = std::env::current_exe().unwrap().join("missing");
    let invoke = |op: &str, request: &str| {
        let mut child = Command::new(env!("CARGO_BIN_EXE_veya-worker"))
            .args([op, "--model"])
            .arg(&missing)
            .arg("--runtime")
            .arg(&missing)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(request.as_bytes())
            .unwrap();
        child.wait_with_output().unwrap()
    };
    for (op, request, id) in [
        (
            "select",
            r#"{"state":"x","state":"y","instructions":"?","options":[["a","A"]]}"#,
            1,
        ),
        (
            "select",
            r#"{"state":"x","instructions":"?","options":[["other","A"]]}"#,
            1,
        ),
        (
            "select",
            r#"{"id":23,"state":"Ås","instructions":"?","options":[["Ås",""],["A\u030as",""]]}"#,
            23,
        ),
        ("predict", r#"{"id":17,"state":"x","questions":[]}"#, 17),
        (
            "predict",
            r#"{"state":"x","unknown":42,"questions":[{"type":"noul","id":"a","instructions":"?"}]}"#,
            1,
        ),
        (
            "predict-batch",
            r#"{"states":[],"questions":[{"type":"noul","id":"a","instructions":"?"}]}"#,
            1,
        ),
        (
            "predict-long",
            r#"{"state":"x","window":1,"questions":[{"type":"noul","id":"a","instructions":"?"}]}"#,
            1,
        ),
        (
            "decide",
            r#"{"state":"x","schema":{"type":"object","properties":{"field":{"type":"string"}}}}"#,
            1,
        ),
    ] {
        let output = invoke(op, request);
        assert_eq!(output.status.code(), Some(2), "{request}");
        assert!(output.stderr.is_empty());
        let reply: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(reply, json!({"id":id,"error":"invalid_request"}));
    }
    let valid = invoke(
        "select",
        r#"{"state":"x","instructions":"?","options":[["a","A"]]}"#,
    );
    assert_eq!(valid.status.code(), Some(3));
    assert!(valid.stdout.is_empty());
}

fn check_predictions(exchange: &mut impl FnMut(&Value) -> Value) {
    let case: Value = serde_json::from_str(include_str!("fixtures/noul.json")).unwrap();
    let mut request =
        json!({"id":61,"op":"predict","state":case["named"]["state"],"questions":case["wire"]});
    let response = exchange(&request);
    assert!(
        response["answers"]["urgent"]["probability"].is_number(),
        "{response}"
    );
    request["id"] = 62.into();
    request["questions"][0]["labels"] = json!({"true":"Ja"});
    assert_eq!(exchange(&request)["error"], "invalid_request");

    let state = "I forgot my password and need urgent help.";
    let questions = json!([
        {"type":"choice","id":"team","instructions":"Which team should help?",
         "options":[["payment","billing and charges"],["access","login and password problems"]]},
        {"type":"score","id":"priority","instructions":"Priority","levels":["low","normal","high"]},
        {"type":"noul","id":"urgent","instructions":"Does the user request urgent help?"}
    ]);
    let mut single = exchange(&json!({
        "id":9,"op":"predict","state":state,"questions":questions,"min_confidence":1
    }));
    assert_eq!(single["id"], 9);
    assert_eq!(single["model"], "english");
    assert!(single["input_tokens"].as_u64().unwrap() > 0);
    let answers = &single["answers"];
    assert_eq!(answers["team"]["choice"], "access");
    assert_eq!(
        answers["team"]["probabilities"].as_object().unwrap().len(),
        2
    );
    assert_eq!(
        answers["priority"]["probabilities"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert!((0.0..=2.0).contains(&answers["priority"]["score"].as_f64().unwrap()));
    assert!(answers["urgent"]["probability"].is_number());
    for answer in answers.as_object().unwrap().values() {
        for key in ["answer_confidence", "confidence", "act_probability"] {
            assert!((0.0..=1.0).contains(&answer[key].as_f64().unwrap()));
        }
        assert_eq!(
            answer["low_confidence"],
            answer["answer_confidence"].as_f64().unwrap() < 1.0
        );
        assert!(answer.get("window").is_none());
    }
    single.as_object_mut().unwrap().remove("id");
    let batch = exchange(&json!({
        "id":10,"op":"predict_batch","states":["I was charged twice.",state,"I was charged twice.",state],
        "questions":questions,"min_confidence":1
    }));
    assert_eq!(batch["id"], 10);
    assert_eq!(batch["rows"][0]["answers"]["team"]["choice"], "payment");
    assert_eq!(batch["rows"][1], single);
    assert_eq!(batch["rows"][2], batch["rows"][0]);
    assert_eq!(batch["rows"][3], single);
    let labels = ["betale nå", "konto: \"åpne\""];
    let repeated = exchange(&json!({
        "id": 63, "op": "predict_batch", "states": [state, state],
        "questions": [{"type":"choice", "id":"mål", "instructions":"Which?",
            "options":[[labels[0],"billing"],[labels[1],"login"]]}]
    }));
    assert_eq!(repeated["id"], 63);
    assert_eq!(repeated["rows"].as_array().unwrap().len(), 2);
    for row in repeated["rows"].as_array().unwrap() {
        let answer = &row["answers"]["mål"];
        assert!(labels.contains(&answer["choice"].as_str().unwrap()));
        for label in labels {
            assert!(answer["probabilities"][label].is_number());
        }
    }
    let short = exchange(&json!({"id":11,"op":"predict_long","state":state,"questions":questions}));
    for (key, answer) in short["answers"].as_object().unwrap() {
        assert_eq!(answer.get("window"), Some(&Value::Null));
        assert_eq!(answer["low_confidence"], false);
        assert_eq!(
            answer["answer_confidence"],
            single["answers"][key]["answer_confidence"]
        );
    }
    let long = exchange(&json!({
        "id":12,"op":"predict_long","state":"billing ".repeat(80),"questions":questions,
        "window":32,"stride":16,"batch_size":2
    }));
    assert_eq!(long["id"], 12);
    let mut count = None;
    for answer in long["answers"].as_object().unwrap().values() {
        let window = &answer["window"];
        let index = window["index"].as_u64().unwrap();
        let windows = window["count"].as_u64().unwrap();
        assert!(windows > 1 && index < windows);
        assert_eq!(*count.get_or_insert(windows), windows);
        assert_eq!(window["token_start"], index * 16);
        assert!((1..=32).contains(&(window["token_end"].as_u64().unwrap() - index * 16)));
    }
    for (request, code) in [
        (
            json!({"id":13,"op":"predict","questions":questions,"state":"billing ".repeat(550)}),
            "truncated",
        ),
        (
            json!({"id":13,"op":"predict_batch","questions":questions,"states":[state,state,"billing ".repeat(550)]}),
            "truncated",
        ),
        (
            json!({"id":13,"op":"predict_long","questions":questions,"state":"billing ".repeat(3000),"window":32}),
            "invalid_request",
        ),
        (
            json!({"id":13,"op":"predict","questions":questions,"state":state,"cache":true}),
            "invalid_request",
        ),
        (
            json!({"id":13,"op":"predict","state":state,
                "questions":[["score","priority","Priority?",["low","high"]]]}),
            "invalid_request",
        ),
    ] {
        assert_eq!(exchange(&request), json!({"id":13,"error":code}));
    }
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn typed_requests_share_a_session_with_selection() {
    let mut command = Command::new(env!("CARGO_BIN_EXE_veya-worker"));
    let multilingual = std::env::var_os("VEYA_TEST_MULTILINGUAL");
    if let Some(path) = &multilingual {
        command.arg("--multilingual").arg(path);
    }
    let mut worker = command
        .arg("--model")
        .arg(std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"))
        .arg("--runtime")
        .arg(std::env::var_os("ORT_DYLIB_PATH").expect("set ORT_DYLIB_PATH"))
        .args(["--threads", "4"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = worker.stdin.take().unwrap();
    let output = BufReader::new(worker.stdout.take().unwrap());
    let (tx, rx) = mpsc::sync_channel(1);
    let reader = std::thread::spawn(move || {
        for line in output.lines() {
            if tx.send(line.unwrap()).is_err() {
                break;
            }
        }
    });
    {
        let mut receive = || -> Value {
            let line = rx
                .recv_timeout(Duration::from_secs(30))
                .unwrap_or_else(|error| {
                    let _ = worker.kill();
                    let _ = worker.wait();
                    panic!("missing worker frame: {error}");
                });
            serde_json::from_str(&line).unwrap()
        };
        assert_eq!(receive(), json!({"version":1,"ready":true}));
        let mut send = |line: &str| {
            writeln!(input, "{line}").unwrap();
            input.flush().unwrap();
            receive()
        };

        let mut select = json!({
            "id":1, "op":"select", "state":"I paid twice for the same order.",
            "instructions":"Which support team should take this request?",
            "options":[
                ["payment","billing, payments and charges"],
                ["delivery","shipping, tracking and delivery"],
                ["access","account login and password problems"]
            ],
            "cache":true
        });
        let first = send(&select.to_string());
        assert_eq!(first["id"], 1);
        assert_eq!(first["choice"], "payment");
        assert_eq!(first["cached"], false);

        // Invalid clear frames must leave the selection available for the
        // cache-hit check below. Raw strings retain duplicate field names.
        for (line, id) in [
            (r#"{"id":18,"op":"select","op":"clear"}"#, 18),
            (r#"{"op":"clear","id":19,"id":19}"#, 19),
            (r#"{"id":13,"op":"clear","id":41}"#, 0),
            (r#"{"id":20,"op":"clear","extra":null}"#, 20),
            (r#"{"id":21,"op":"clear"}{"id":22,"op":"clear"}"#, 0),
            (r#"{"id":23,"op":"clear""#, 0),
            (
                r#"{"id":24,"op":"decide","state":"x","schema":{"properties":{"team":{"enum":["a"],"enum":["b"]}}}}"#,
                24,
            ),
        ] {
            assert_eq!(send(line), json!({"id":id,"error":"invalid_request"}));
        }
        let mut exchange = |request: &Value| send(&request.to_string());

        let mut typed = json!({
            "id":2,"op":"decide",
            "state":"I was charged twice for the same order. Please refund the second charge.",
            "schema":{"type":"object","properties":{
                "team":{"enum":["payment","delivery","access"],"description":"Which team should help?"},
                "urgent":{"type":"boolean","description":"Does the user request urgent help?"},
                "priority":{"type":"integer","minimum":1,"maximum":3}
            }}
        });
        let reply = exchange(&typed);
        assert_eq!(reply["id"], 2);
        assert_eq!(reply["model"], "english");
        assert_eq!(reply["fields"].as_object().unwrap().len(), 3);
        assert_eq!(reply["fields"]["team"], "payment");
        assert!(reply["fields"]["urgent"].is_boolean());
        assert!((1..=3).contains(&reply["fields"]["priority"].as_i64().unwrap()));
        assert!(reply.get("cached").is_none());

        typed["id"] = json!(3);
        typed["min_confidence"] = json!(1.0);
        let gated = exchange(&typed);
        assert_eq!(gated["id"], 3);
        assert_eq!(gated["fields"].get("priority"), Some(&Value::Null));

        for id in [json!(0), json!(-1), json!(1_u64 << 53), json!("4")] {
            typed["id"] = id;
            assert_eq!(exchange(&typed), json!({"id":0,"error":"invalid_request"}));
        }
        for (key, value) in [
            ("schema", json!({"properties":{}})),
            ("schema", json!({"properties":{"team":{"type":"string"}}})),
            (
                "schema",
                json!({"properties":{"team":{"enum":["same","same"]}}}),
            ),
            ("cache", json!(true)),
            ("min_confidence", Value::Null),
            ("min_confidence", json!(1.1)),
            ("language", json!("!")),
        ] {
            let mut bad = typed.clone();
            bad["id"] = json!(4);
            bad[key] = value;
            assert_eq!(exchange(&bad), json!({"id":4,"error":"invalid_request"}));
        }
        typed["id"] = json!(5);
        typed["state"] = json!("billing ".repeat(550));
        assert_eq!(exchange(&typed), json!({"id":5,"error":"truncated"}));

        check_predictions(&mut exchange);
        select["id"] = json!(6);
        let cached = exchange(&select);
        assert_eq!(cached["id"], 6);
        assert_eq!(cached["cached"], true);
        let mut expected = first;
        expected["id"] = json!(6);
        expected["cached"] = json!(true);
        assert_eq!(cached, expected);
        let mut other = select.clone();
        other["id"] = json!(14);
        other["state"] = json!("Jeg trenger hjelp med dette.");
        let mut routed = exchange(&other);
        assert_eq!(routed["cached"], false);
        assert_eq!(
            routed["model"],
            if multilingual.is_some() {
                "multilingual"
            } else {
                "english"
            }
        );
        routed["cached"] = json!(true);
        routed["id"] = json!(15);
        other["id"] = json!(15);
        assert_eq!(exchange(&other), routed);
        other["cache"] = json!(false);
        other["id"] = json!(16);
        assert_eq!(exchange(&other)["cached"], false);
        if multilingual.is_some() {
            let routed = exchange(&json!({
                "id":17, "op":"predict_batch",
                "states":["Les siste e-post", "Set a 10 min timer", "Send til Johan",
                    "Open my chat with Bjørn", "Bytt til neste fane",
                    "Set a 10 min timer", "Les siste e-post"],
                "questions":[{"id":"urgent","type":"noul","instructions":"Is it urgent?"}]
            }));
            assert_eq!(routed["rows"][0]["model"], "multilingual");
            assert_eq!(routed["rows"][1]["model"], "english");
            assert_eq!(routed["rows"][2]["model"], "multilingual");
            assert_eq!(routed["rows"][3]["model"], "english");
            assert_eq!(routed["rows"][4]["model"], "multilingual");
            assert_eq!(routed["rows"][5], routed["rows"][1]);
            assert_eq!(routed["rows"][6], routed["rows"][0]);
        }
        assert_eq!(
            exchange(&json!({"id":7,"op":"clear"})),
            json!({"id":7,"cleared":true})
        );
        select["id"] = json!(8);
        let fresh = exchange(&select);
        assert_eq!(fresh["id"], 8);
        assert_eq!(fresh["cached"], false);
        assert_eq!(fresh["choice"], "payment");
    }

    drop(input);
    assert!(worker.wait().unwrap().success());
    reader.join().unwrap();
    assert!(rx.try_recv().is_err());
}
