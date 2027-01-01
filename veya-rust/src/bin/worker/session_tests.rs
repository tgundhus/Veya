use super::*;
use std::sync::Mutex;
use std::thread;

#[test]
fn reply_limit_counts_encoded_bytes_and_never_leaks_a_partial_frame() {
    let mut reply = json!({"id":MAX_ID,"note":"ø\n\""});
    let padding = MAX_LINE - serde_json::to_vec(&reply).unwrap().len();
    reply["note"] = format!("ø\n\"{}", "x".repeat(padding)).into();
    let mut out = Vec::new();
    assert!(write_reply(&mut out, &reply).unwrap());
    assert_eq!(out.len(), MAX_LINE + 1);
    assert_eq!(out, format!("{reply}\n").as_bytes());
    reply["note"] = format!("{}x", reply["note"].as_str().unwrap()).into();
    out.clear();
    assert!(!write_reply(&mut out, &reply).unwrap());
    assert!(write_reply(&mut out, &json!({"id":1})).unwrap());
    let error = json!({"id":MAX_ID, "error":"response_too_large"});
    assert_eq!(out, format!("{error}\n{{\"id\":1}}\n").as_bytes());

    let mut buffer = ReplyBuffer(Vec::new());
    buffer.write_all(&[0; 17]).unwrap();
    let oversized = vec![0; MAX_LINE * 4];
    let err = buffer.write_all(&oversized).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::WriteZero);
    assert_eq!(buffer.0.len(), 17);
}

#[test]
fn decode_keeps_catalog_order_defaults_and_id_independent_cache_keys() {
    let payload = br#" {"id":7,"state":"Find a document","options":[["z","last"],["a","first"]],"instructions":"Which?","cache":true,"op":"select"} "#;
    let Ok((7, Frame::Select(first))) = decode(payload) else {
        panic!("selection with trailing op should decode");
    };
    assert_eq!(first.options[0].0, "z");
    assert_eq!(first.options[1].0, "a");
    assert!(first.verify_order && first.canonical_order && first.cache);
    assert_eq!(first.min_confidence, 0.75);
    assert_eq!(first.input_limit, "none");
    let mut value: Value = serde_json::from_slice(payload).unwrap();
    value["id"] = json!(MAX_ID);
    value["language"] = json!("auto");
    let Ok((MAX_ID, Frame::Select(second))) = decode(&serde_json::to_vec(&value).unwrap()) else {
        panic!("selection with leading op should decode");
    };
    assert_eq!(first.cache_key(), second.cache_key());
    assert_eq!(decode(br#"{"op":"clear","id":3}"#).unwrap().0, 3);
}

#[test]
fn malformed_frames_recover_only_a_valid_correlation_id() {
    for (frame, id) in [
        (r#"{"op":"clear","op":"clear","id":1}"#, 1),
        (r#"{"op":"clear","id":1,"id":1}"#, 1),
        (r#"{"op":"clear","id":2,"extra":null}"#, 2),
        (r#"{"op":"clear","id":2} trailing"#, 0),
        (r#"{"op":"clear","id":2"#, 0),
        (r#"["clear",{"id":1}]"#, 0),
        (r#"{"id":3,"op":"predict","op":"clear"}"#, 3),
        (r#"{"id":3,"op":"Clear"}"#, 3),
        (r#"{"id":3,"op":null}"#, 3),
        (r#"{"id":3,"op":2}"#, 3),
        (r#"{"id":0,"op":"clear"}"#, 0),
        (r#"{"id":9007199254740992,"op":"clear"}"#, 0),
        (r#"{"id":1.0,"op":"clear"}"#, 0),
        (r#"{"id":"1","op":"clear"}"#, 0),
        (r#"{"op":"clear"}"#, 0),
        (
            r#"{"id":5,"op":"select","state":"x","options":[],"instructions":"","cache":null}"#,
            5,
        ),
        (
            r#"{"id":5,"op":"select","state":"x","options":[],"instructions":"","state":"y"}"#,
            5,
        ),
        (
            r#"{"id":5,"op":"select","state":"x","options":[],"instructions":"","extra":1}"#,
            5,
        ),
        (
            r#"{"id":6,"op":"decide","state":"x","schema":{},"schema":{}}"#,
            6,
        ),
    ] {
        assert_eq!(decode(frame.as_bytes()).err(), Some(id), "{frame}");
    }
}

#[test]
fn conflicting_correlation_ids_never_name_an_unrelated_request() {
    for frame in [
        r#"{"id":13,"op":"clear","id":41}"#,
        r#"{"op":"clear","id":13,"\u0069d":41}"#,
        r#"{"id":null,"op":"clear","id":41}"#,
        r#"{"id":"41","op":"unknown","id":41}"#,
        r#"{"id":0,"id":41,"op":"clear"}"#,
    ] {
        assert_eq!(decode(frame.as_bytes()).err(), Some(0), "{frame}");
    }
    let nested = br#"{"id":13,"op":"clear","extra":{"id":41}}"#;
    assert_eq!(decode(nested).err(), Some(13));
}

#[test]
fn nested_decision_fields_cannot_replace_an_earlier_definition() {
    for schema in [
        r#"{"properties":{"team":{"enum":["a"]},"team":{"enum":["b"]}}}"#,
        r#"{"properties":{"team":{"enum":["a"],"\u0065num":["b"]}}}"#,
        r#"{"properties":{"team":{"anyOf":[{"type":"boolean","type":"integer"}]}}}"#,
    ] {
        let frame = format!(r#"{{"id":7,"op":"decide","state":"x","schema":{schema}}}"#);
        assert_eq!(decode(frame.as_bytes()).err(), Some(7), "{frame}");
    }
    let schema = json!({"properties":{
        "priority":{"type":"integer","minimum":-1,"maximum":2},
        "urgent":{"enum":[true,false]},
        "score":{"enum":[1.25,2.75]},
        "team":{"enum":["a","b"],"description":"Which team?"}
    }});
    let request = json!({"id":8,"op":"decide","state":"x","schema":schema});
    let Ok((8, Frame::Decide(frame))) = decode(&serde_json::to_vec(&request).unwrap()) else {
        panic!("valid schema failed to decode");
    };
    assert_eq!(frame.schema, schema);
}

#[test]
#[ignore = "release-mode worker decoder microbenchmark, no model or pipe"]
fn selection_decode_timings() {
    use std::hint::black_box;
    use std::time::Instant;

    for count in [8, 90] {
        let options: Vec<_> = (0..count)
            .map(|i| {
                (
                    format!("option_{i}"),
                    format!("Focus Search products {i} field"),
                )
            })
            .collect();
        let frames: Vec<_> = (1..=100)
            .map(|id| {
                serde_json::to_vec(&json!({
                    "op":"select", "id":id, "state":"Focus the Search field",
                    "instructions":"Which visible control matches the requested action?",
                    "options":options, "cache":true, "min_margin":0.0, "min_confidence":0.85,
                    "language":"auto", "input_limit":"none", "verify_order":true,
                    "canonical_order":true, "fallback_description":"none of these"
                }))
                .unwrap()
            })
            .collect();
        let mut samples = [0; 51];
        for sample in &mut samples {
            let start = Instant::now();
            for line in &frames {
                black_box(decode(black_box(line)).unwrap());
            }
            *sample = start.elapsed().as_nanos() / frames.len() as u128;
        }
        samples.sort_unstable();
        eprintln!(
            "selection decode options={count} median={}ns p95={}ns",
            samples[25], samples[48]
        );
    }
}

#[test]
fn decide_accepts_an_omitted_threshold_but_rejects_null() {
    let mut frame = json!({
        "id": 1, "op": "decide", "state": "I need help",
        "schema": {"properties": {"urgent": {"type": "boolean"}}}
    });
    let parse = |value: &Value| match decode(&serde_json::to_vec(value).unwrap()) {
        Ok((_, Frame::Decide(request))) => Ok(request),
        _ => Err(()),
    };
    assert_eq!(parse(&frame).unwrap().min_confidence, None);
    for threshold in [0.0, 1.0] {
        frame["min_confidence"] = json!(threshold);
        assert_eq!(parse(&frame).unwrap().min_confidence, Some(threshold));
    }
    frame["min_confidence"] = Value::Null;
    assert!(parse(&frame).is_err());
}

fn settings(threads: u32, both: bool) -> Settings {
    Settings {
        model: "english".into(),
        graph: false,
        runtime: "runtime".into(),
        threads: NonZeroU32::new(threads).unwrap(),
        multilingual: both.then(|| "multilingual".into()),
    }
}

#[test]
fn startup_opens_each_requested_model_once_before_reporting_ready() {
    for (threads, both) in [(1, true), (2, true), (2, false)] {
        let settings = settings(threads, both);
        let calls = Mutex::new(Vec::new());
        let current = thread::current().id();
        let loaded = open_models(&settings, |path| {
            if threads == 1 {
                assert_eq!(thread::current().id(), current);
            }
            calls.lock().unwrap().push(path.to_owned());
            Ok(path.to_owned())
        })
        .unwrap();
        let mut calls = calls.into_inner().unwrap();
        calls.sort();
        let expected = std::iter::once(&settings.model).chain(&settings.multilingual);
        assert!(calls.iter().eq(expected));
        assert_eq!(loaded, (settings.model, settings.multilingual));
    }
}

#[test]
fn startup_failure_never_silently_changes_routing() {
    for threads in [1, 2] {
        let settings = settings(threads, true);
        for failure in ["english", "multilingual"] {
            let result = open_models(&settings, |path| {
                if path == Path::new(failure) {
                    return Err(Error::ModelDirectory);
                }
                Ok(())
            });
            assert!(matches!(result, Err(Error::ModelDirectory)));
        }
    }
}

#[test]
fn cached_selections_preserve_field_boundaries_and_every_decision_setting() {
    let base = json!({
        "id":1, "state":"Åpne", "instructions":" Teams", "cache":true,
        "options":[["a","bc"],["d","e"]]
    });
    let key = |value: Value| {
        serde_json::from_value::<Request>(value)
            .unwrap()
            .cache_key()
    };
    let original = key(base.clone());
    let mut same = base.clone();
    same["id"] = json!(2);
    same["language"] = json!("auto");
    assert_eq!(original, key(same));
    for (field, value) in [
        ("state", json!("åpne")),
        ("instructions", json!(" Other")),
        ("options", json!([["ab", "c"], ["d", "e"]])),
        ("options", json!([["a", "bc"], ["d", "f"]])),
        ("options", json!([["d", "e"], ["a", "bc"]])),
        ("options", json!([["a", "bc"]])),
        ("min_confidence", json!(0.8)),
        ("min_margin", json!(0.01)),
        ("canonical_order", json!(false)),
        ("verify_order", json!(false)),
        ("fallback_description", json!("different")),
        ("language", json!("en")),
        ("input_limit", json!("head")),
    ] {
        let mut changed = base.clone();
        changed[field] = value;
        assert_ne!(original, key(changed), "{field}");
    }
    let mut shifted = base;
    shifted["state"] = json!("Åpne ");
    shifted["instructions"] = json!("Teams");
    assert_ne!(original, key(shifted));
}

#[test]
fn cache_retains_the_route_and_abstention_but_never_a_failed_inference() {
    let mut cache = Cache::default();
    for outcome in [Outcome::InvalidOutput, Outcome::Truncated] {
        cache.add([0; 32], "english", Decision { outcome, passes: 1 });
        assert!(cache.get(&[0; 32]).is_none());
    }
    let result = Decision {
        outcome: Outcome::OrderSensitive,
        passes: 2,
    };
    cache.add([0; 32], "multilingual", result.clone());
    for id in 1..MAX_ENTRIES {
        cache.add([id as u8; 32], "english", result.clone());
    }
    let hit = cache.get(&[0; 32]).unwrap();
    assert_eq!(hit.model, "multilingual");
    assert_eq!(hit.decision, result);
    for _ in 0..MAX_ENTRIES {
        assert_eq!(cache.get(&[0; 32]).unwrap().decision, result);
    }
    cache.add([255; 32], "english", result);
    assert!(cache.get(&[1; 32]).is_none());
    assert!(cache.get(&[0; 32]).is_some());
    assert_eq!(cache.0.len(), MAX_ENTRIES);
}
