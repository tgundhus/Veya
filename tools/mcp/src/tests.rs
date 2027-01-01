use super::*;

fn never(_: Value) -> tools::Result<Value> {
    panic!("unexpected worker call")
}

fn dummy() -> Local {
    Local {
        exe: PathBuf::new(),
        args: Vec::new(),
        multilingual: false,
        worker: None,
    }
}

#[test]
fn stdio_handshake_ignores_notifications() {
    let frames = [
        json!({"jsonrpc":"2.0","id":"early","method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}),
        json!({"jsonrpc":"2.0","method":"notifications/initialized"}),
        json!({"jsonrpc":"2.0","id":2,"method":"tools/list"}),
        json!({"jsonrpc":"2.0","id":"probe","method":"tools/call","params":{"name":"veya_status"}}),
        json!({"jsonrpc":"2.0","method":"tools/call","params":{"name":"veya_select"}}),
        json!({"jsonrpc":"2.0","id":"unknown","method":"tools/call","params":{"name":"a"}}),
    ];
    let input = frames
        .into_iter()
        .map(|f| format!("{f}\n"))
        .collect::<String>();
    let mut output = Vec::new();
    serve(input.as_bytes(), &mut output, dummy()).unwrap();
    let replies: Vec<Value> = String::from_utf8(output)
        .unwrap()
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(replies.len(), 5);
    assert_eq!(replies[0]["error"]["code"], -32002);
    assert_eq!(replies[1]["result"]["protocolVersion"], "2025-06-18");
    let catalog = replies[2]["result"]["tools"].as_array().unwrap();
    assert_eq!(catalog.len(), 12);
    assert!(
        catalog
            .iter()
            .all(|tool| tool["inputSchema"]["type"] == "object")
    );
    assert_eq!(replies[3]["id"], "probe");
    assert_eq!(replies[3]["result"]["structuredContent"]["loaded"], false);
    assert_eq!(replies[4]["error"]["code"], -32602);
}

#[test]
fn malformed_request_never_echoes_private_text() {
    let mut out = Vec::new();
    serve(&b"private input\n"[..], &mut out, dummy()).unwrap();
    assert!(!String::from_utf8(out).unwrap().contains("private"));
    assert!(serve(&vec![b' '; MAX_LINE + 1][..], io::sink(), dummy()).is_err());
}

#[test]
fn repeated_fields_cannot_advance_handshake_or_change_an_operation() {
    let input = concat!(
        r#"{"jsonrpc":"2.0","id":0,"id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"veya_clear","name":"veya_status"}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"veya_route","arguments":{"state":{"note":"private","\u006eote":"other"}}}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":5,"method":"ping"}"#,
        "\n"
    );
    let mut out = Vec::new();
    serve(input.as_bytes(), &mut out, dummy()).unwrap();
    let output = String::from_utf8(out).unwrap();
    assert!(!output.contains("private"));
    let frames: Vec<Value> = output
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    assert_eq!(frames.len(), 5);
    for index in [0, 2, 3] {
        assert_eq!(frames[index], error(&Value::Null, -32700, "Parse error"));
    }
    assert_eq!(frames[1]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(frames[4]["id"], 5);
    assert_eq!(frames[4]["result"], json!({}));
}

#[test]
fn tool_output_moves_structured_data_and_limits_encoded_text() {
    let data = json!({"text":"hei \"Åse\"\n","decision":[false,null]});
    let original = data["text"].as_str().unwrap().as_ptr();
    let result = tool_response(Ok(data));
    let structured = &result["structuredContent"];
    assert_eq!(structured["text"].as_str().unwrap().as_ptr(), original);
    assert_eq!(result["content"][0]["text"], structured.to_string());
    assert_eq!(result["isError"], false);
    let exact = Value::String("a".repeat(MAX_RESULT - 2));
    assert_eq!(tool_response(Ok(exact))["isError"], false);
    let large = Value::String("\n".repeat(MAX_RESULT / 2));
    let error = tool_response(Ok(large));
    assert_eq!(error["content"][0]["text"], "response_too_large");
    assert_eq!(error["isError"], true);
    assert!(error.get("structuredContent").is_none());
}

#[test]
fn route_batch_preserves_order_without_loading_weights() {
    let args = json!({"requests":[{"state":"I need support."},{"state":{"request":"Får jeg hjelp?"},"lang":"nb-NO"}]});
    let data = tools::run("veya_route_batch", args, true, false, &mut never).unwrap();
    assert_eq!(data["decisions"][0]["model"], "english");
    assert_eq!(data["decisions"][1]["model"], "multilingual");
    assert_eq!(data["model_counts"], json!({"english":1,"multilingual":1}));
}

#[test]
fn batch_schema_distinguishes_prediction_from_routing() {
    let catalog = schema::list();
    let input = |name: &str| &catalog.iter().find(|t| t["name"] == name).unwrap()["inputSchema"];
    let schema = input("veya_predict_batch");
    let item = &schema["properties"]["requests"]["items"];
    assert_eq!(item["required"], json!(["state", "questions"]));
    assert!(item["properties"].get("lang").is_some());
    assert!(item["properties"].get("batch_size").is_none());
    assert_eq!(item["additionalProperties"], false);
    assert_eq!(
        schema["oneOf"],
        json!([
            {"required":["requests"],"not":{"anyOf":[{"required":["states"]},{"required":["questions"]}]}},
            {"required":["states","questions"],"not":{"required":["requests"]}}
        ])
    );
    assert_eq!(
        input("veya_route_batch")["properties"]["requests"]["items"]["required"],
        json!(["state"])
    );
}

fn questions(count: usize) -> Vec<Value> {
    (0..count)
        .map(|i| json!({"id":i.to_string(),"type":"noul","instructions":"Urgent?"}))
        .collect()
}

#[test]
fn invalid_batches_never_reach_the_worker() {
    let run = |args| tools::run("veya_predict_batch", args, true, false, &mut never);
    let item = json!({"state":"first","questions":questions(1)});
    for size in [json!(0), json!(17), json!(1.5), json!("1"), Value::Null] {
        for args in [
            json!({"batch_size":size,"requests":[item]}),
            json!({"batch_size":size,"states":["x"],"questions":questions(1)}),
        ] {
            assert_eq!(run(args), Err("invalid_batch_size"));
        }
    }
    let full = json!({"state":"x","questions":questions(32)});
    for args in [
        json!({"requests":[]}),
        json!({"states":[],"questions":questions(1)}),
        json!({"requests":vec![&item;17]}),
        json!({"states":vec!["x";17],"questions":questions(1)}),
        json!({"requests":[full,full,item]}),
        json!({"states":vec!["x";13],"questions":questions(5)}),
        json!({"states":["x"],"questions":questions(33)}),
    ] {
        assert_eq!(run(args), Err("invalid_batch_size"));
    }
    for args in [
        json!({"requests":[item],"states":["x"]}),
        json!({"requests":[item],"questions":questions(1)}),
    ] {
        assert_eq!(run(args), Err("conflicting_controls"));
    }
    for bad in [
        json!({"state":"x"}),
        json!({"state":"x","questions":questions(1),"batch_size":1}),
        json!({"state":"x","questions":questions(1),"min_confidence":2}),
        json!({"state":"x","questions":questions(1),"states":["x"]}),
    ] {
        assert!(run(json!({"requests":[item,bad]})).is_err());
    }
}

#[test]
fn full_batches_keep_worker_shapes_and_per_request_controls() {
    let shared = json!({"states":vec!["x";16],"questions":questions(4),"batch_size":16});
    let rows = vec![json!({"model":"english"}); 16];
    let result = tools::run("veya_predict_batch", shared, true, false, &mut |req| {
        assert_eq!(req["op"], "predict_batch");
        assert_eq!(req["batch_size"], 16);
        Ok(json!({"rows":rows}))
    })
    .unwrap();
    assert_eq!(result["rows"].as_array().unwrap().len(), 16);
    let args = json!({"batch_size":1,"min_confidence":0.7,"requests":[
        {"state":"first","questions":questions(32),"lang":"nb-NO"},
        {"state":"second","questions":questions(32),"model":"english"}
    ]});
    let mut calls = Vec::new();
    let result = tools::run("veya_predict_batch", args, true, false, &mut |req| {
        assert_eq!(req["op"], "predict");
        assert!(req.get("batch_size").is_none());
        assert_eq!(req["min_confidence"], 0.7);
        calls.push(req["language"].clone());
        let model = if req["language"] == "en" {
            "english"
        } else {
            "multilingual"
        };
        Ok(json!({"model":model,"answers":{"state":req["state"]}}))
    })
    .unwrap();
    assert_eq!(calls, [json!("nb-no"), json!("en")]);
    assert_eq!(result["requests"][0]["answers"]["state"], "first");
    assert_eq!(result["requests"][1]["answers"]["state"], "second");
    assert_eq!(
        result["model_counts"],
        json!({"multilingual":1,"english":1})
    );
}

#[test]
fn questions_and_presets_keep_caller_ownership() {
    for name in ["guard", "email", "triage", "moderation", "model_router"] {
        let args = json!({"state":"test","preset":name});
        tools::run("veya_preset", args, true, false, &mut |req| {
            assert_eq!(req["op"], "predict");
            assert!(req["state"].as_str().unwrap().contains("test"));
            assert!(!req["questions"].as_array().unwrap().is_empty());
            Ok(json!({"model":"english","answers":{}}))
        })
        .unwrap();
    }
    for bad in [
        json!({"op":"clear"}),
        json!({"id":1}),
        json!({"model":"multilingual"}),
        json!({"questions":{"id":{"type":"unknown"}}}),
    ] {
        assert!(tools::run("veya_predict", bad, false, false, &mut never).is_err());
    }
}

#[test]
fn large_catalogs_score_only_finalists() {
    for (name, flag) in [("veya_shortlist", "k"), ("veya_tournament", "group_size")] {
        let mut calls = 0;
        let args = json!({"state":"charges","questions":{"team":{"type":"choice","instructions":"team","criteria":{"billing":"charges","support":"logins","sales":"quotes","people":"hiring"}}},(flag):2});
        let data = tools::run(name, args, false, false, &mut |req| {
            calls += 1;
            let mut results = json!({});
            for q in req["questions"].as_array().unwrap() {
                assert!(q["options"].as_array().unwrap().len() <= 2);
                results[q["id"].as_str().unwrap()] = json!({"choice":q["options"][0][0]});
            }
            Ok(json!({"answers":results}))
        })
        .unwrap();
        assert_eq!(data["answers"]["team"]["choice"], "billing");
        assert_eq!(calls, if name == "veya_shortlist" { 1 } else { 2 });
    }
}

#[test]
fn tournament_stops_at_the_failed_round_and_preserves_public_errors() {
    let choices: Vec<_> = (0..8).map(|i| json!([i.to_string(), ""])).collect();
    let mut args = json!({"state":"private","group_size":2,"questions":[
        {"type":"choice","id":"team","instructions":"Pick","options":choices}
    ]});
    for (failure, expected) in [
        (
            Ok(json!({"error":"truncated","detail":"private"})),
            "truncated",
        ),
        (Err("worker_failed"), "worker_failed"),
        (Ok(json!({"error":"private"})), "inference_failed"),
        (Ok(json!({"answers":{}})), "tournament_failed"),
        (
            Ok(json!({"answers":{"0":{"choice":"outside"},"1":{"choice":"4"}}})),
            "tournament_failed",
        ),
    ] {
        let mut calls = 0;
        let result = tools::run("veya_tournament", args.clone(), false, true, &mut |req| {
            calls += 1;
            if calls == 2 {
                assert_eq!(req["questions"].as_array().unwrap().len(), 2);
                return failure.clone();
            }
            assert_eq!(calls, 1);
            let mut answers = json!({});
            for q in req["questions"].as_array().unwrap() {
                answers[q["id"].as_str().unwrap()] = json!({"choice":q["options"][0][0]});
            }
            Ok(json!({"answers":answers}))
        });
        assert_eq!(result, Err(expected));
        assert_eq!(calls, 2);
    }
    args["state"] = json!("x".repeat(MAX_FRAME));
    assert_eq!(
        tools::run("veya_tournament", args.clone(), false, true, &mut never),
        Err("request_too_large")
    );
    args["state"] = json!("x");
    args["questions"][0]["options"][0][0] = json!("1");
    assert_eq!(
        tools::run("veya_tournament", args, false, true, &mut never),
        Err("invalid_options")
    );
}

#[test]
fn false_and_null_stay_distinct() {
    let result = tools::run(
        "veya_decide",
        json!({"state":"hello","schema":{}}),
        false,
        true,
        &mut |_| Ok(json!({"fields":{"urgent":false,"category":null}})),
    )
    .unwrap();
    assert_eq!(result["values"], json!({"urgent":false,"category":null}));
    let result = tools::run(
        "veya_select",
        json!({"state":"hello"}),
        false,
        true,
        &mut |_| Ok(json!({"error":"truncated"})),
    );
    assert_eq!(result, Err("truncated"));
}

#[test]
#[ignore = "requires VEYA_TEST_RUST_WORKER, VEYA_TEST_MODEL and ORT_DYLIB_PATH"]
fn local_worker_mcp_call() {
    let mut local = Local::parse([
        "--worker".into(),
        std::env::var_os("VEYA_TEST_RUST_WORKER").unwrap(),
        "--model".into(),
        std::env::var_os("VEYA_TEST_MODEL").unwrap(),
        "--runtime".into(),
        std::env::var_os("ORT_DYLIB_PATH").unwrap(),
    ])
    .unwrap();
    let mut phase = Phase::Ready;
    let request = json!({"jsonrpc":"2.0","method":"tools/call","id":12,"params":{"name":"veya_predict","arguments":{
        "state":{"message":"I was charged twice for my order. Please refund one charge."},
        "questions":{"team":{"type":"choice","instructions":"Which team?","criteria":{"billing":"charges and refunds","access":"passwords"}}}
    }}});
    let reply = respond(&mut phase, request, &mut local).unwrap();
    let data = &reply["result"]["structuredContent"];
    assert_eq!(data["model"], "english", "{reply}");
    assert!(data["answers"]["team"]["choice"].is_string());
    assert_eq!(reply["id"], 12);

    let case: Value =
        serde_json::from_str(include_str!("../../../veya-rust/tests/fixtures/noul.json")).unwrap();
    let mut predict = |questions: &Value| {
        let call = json!({"jsonrpc":"2.0","method":"tools/call","id":13,"params":{
            "name":"veya_predict","arguments":{"state":case["named"]["state"],"questions":questions}
        }});
        let reply = respond(&mut phase, call, &mut local).unwrap();
        let data = &reply["result"]["structuredContent"];
        assert!(
            data["answers"]["urgent"]["probability"].is_number(),
            "{reply}"
        );
        data.clone()
    };
    assert_eq!(predict(&case["named"]["questions"]), predict(&case["wire"]));
}
