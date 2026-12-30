use super::*;
use std::sync::Mutex;
use std::thread;

#[test]
fn decide_accepts_an_omitted_threshold_but_rejects_null() {
    let mut frame = json!({
        "id": 1, "op": "decide", "state": "I need help",
        "schema": {"properties": {"urgent": {"type": "boolean"}}}
    });
    let parse = |value: &Value| serde_json::from_value::<TypedRequest>(value.clone());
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
    cache.add([255; 32], "english", result);
    assert!(cache.get(&[1; 32]).is_none());
    assert!(cache.get(&[0; 32]).is_some());
    assert_eq!(cache.0.len(), MAX_ENTRIES);
}
