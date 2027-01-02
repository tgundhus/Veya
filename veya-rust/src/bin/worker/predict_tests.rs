use super::*;
use crate::{MAX_ID, decode};

fn prepare(line: &[u8]) -> Result<Plan, &'static str> {
    let (_, frame) = decode(line).map_err(|_| INVALID)?;
    super::prepare(frame)
}

fn field(id: &str) -> Value {
    json!({"type":"noul","id":id,"instructions":"Urgent?"})
}

fn fields(count: usize) -> Vec<Value> {
    (0..count).map(|index| field(&index.to_string())).collect()
}

fn parse(request: &Value) -> Result<Plan, &'static str> {
    prepare(&serde_json::to_vec(request).unwrap())
}

fn reject(request: &Value, invalid: &[(&str, Value)]) {
    for (key, value) in invalid {
        let mut modified = request.clone();
        modified[*key] = value.clone();
        assert!(matches!(parse(&modified), Err(INVALID)), "{modified}");
    }
}

#[test]
fn preserves_declaration_order_and_descriptions() {
    let request = json!({"id":MAX_ID,"op":"predict","state":"x","language":"nb-NO","questions":[
        {"id":"team","type":"choice","instructions":"Team?","options":[["z","last"],["a","first"]]},
        {"id":"priority","type":"score","instructions":"Priority?","levels":["low","high"]},
        {"id":"flag","type":"noul","instructions":"Urgent?","if_true":"yes","if_false":"no"}
    ]});
    let plan = parse(&request).unwrap();
    assert_eq!(plan.id, MAX_ID);
    assert_eq!(plan.language, "nb-NO");
    assert_eq!(
        plan.questions.ids().collect::<Vec<_>>(),
        ["team", "priority", "flag"]
    );
    let team = plan.questions["team"].as_choice().unwrap();
    assert_eq!(team.labels().collect::<Vec<_>>(), ["z", "a"]);
    assert_eq!(team.options()[0].1, "last");
    let priority = plan.questions["priority"].as_score().unwrap();
    assert_eq!(priority.levels(), [json!("low"), json!("high")]);
    let flag = plan.questions["flag"].as_noul().unwrap();
    assert_eq!(flag.if_true(), "yes");
    assert_eq!(flag.if_false(), "no");
}

#[test]
fn named_outcomes_do_not_replace_their_descriptions() {
    let case: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/noul.json")).unwrap();
    let mut request =
        json!({"id":1,"op":"predict","state":case["named"]["state"],"questions":case["wire"]});
    let plan = parse(&request).unwrap();
    assert_eq!(
        json!(laya::SequenceBuilder::render_options(
            &plan.questions["urgent"]
        )),
        case["rendered"]
    );
    for labels in [
        Value::Null,
        json!(["Nei", "Ja"]),
        json!({"true":"Ja"}),
        json!({"true":"Ja","false":false}),
        json!({"true":" Ja ","false":"Ja"}),
        json!({"true":"Ja","false":"Nei","other":"Vet ikke"}),
        json!({"true":"\nJa","false":"Nei"}),
        json!({"true":"Ja","false":" "}),
        json!({"true":"ø".repeat(257),"false":"Nei"}),
    ] {
        request["questions"][0]["labels"] = labels;
        assert!(matches!(parse(&request), Err(INVALID)), "{request}");
    }
    assert!(prepare(br#"{"id":1,"op":"predict","state":"x","questions":[{"id":"q","type":"noul","instructions":"yes?","labels":{"true":"yes","true":"no","false":"maybe"}}]}"#).is_err());
}

#[test]
fn every_prediction_mode_requires_named_question_fields() {
    for mut request in [
        json!({"id":27,"op":"predict","state":"x"}),
        json!({"id":27,"op":"predict_batch","states":["x"]}),
        json!({"id":27,"op":"predict_long","state":"x"}),
    ] {
        request["questions"] = json!([field("valid")]);
        assert!(parse(&request).is_ok());
        for positional in [
            json!(["choice", "id", "Team?", [["a", "sales"], ["b", "ops"]]]),
            json!(["score", "id", "Priority?", ["low", "high"]]),
            json!(["noul", "id", "Urgent?", "No", "Yes"]),
        ] {
            request["questions"] = json!([field("valid"), positional]);
            let wire = serde_json::to_vec(&request).unwrap();
            assert!(matches!(decode(&wire), Err(27)), "{request}");
        }
    }
}

#[test]
fn rejects_ambiguous_requests_and_unsupported_options() {
    let request = json!({"id":1,"op":"predict","state":"x","questions":[field("q")]});
    assert!(parse(&request).is_ok());
    reject(
        &request,
        &[
            ("id", json!(0)),
            ("id", json!(MAX_ID + 1)),
            ("state", json!({})),
            ("language", json!("nø")),
            ("cache", json!(false)),
            ("batch_size", json!(1)),
            ("min_confidence", Value::Null),
            ("min_confidence", json!(1.1)),
            ("min_confidence", json!(false)),
            ("questions", json!([])),
            ("questions", json!(fields(33))),
            ("questions", json!([field("q"), field("q")])),
            ("questions", json!([field(" ")])),
            ("questions", json!([field("a\n")])),
            ("questions", json!([field(&"å".repeat(257))])),
        ],
    );
    assert!(prepare(br#"{"op":"predict","id":1,"id":2,"state":"x","questions":[{"type":"noul","id":"q","instructions":"x"}]}"#).is_err());
    let mut question = field("q");
    for key in ["if_true", "if_false", "extra", "levels", "options"] {
        question[key] = Value::Null;
        reject(&request, &[("questions", json!([question]))]);
        question.as_object_mut().unwrap().remove(key);
    }
}

#[test]
fn accepts_inclusive_question_label_and_level_limits() {
    let options: Vec<_> = (0..32).map(|i| (i.to_string(), "")).collect();
    let mut choice = json!({"type":"choice","id":"topic","instructions":"x","options":options});
    let mut score = json!({"type":"score","id":"score","instructions":"x","levels":vec!["x";10]});
    let mut request = json!({"id":1,"op":"predict","state":"x","questions":[
        choice, score, field(&"å".repeat(256))
    ]});
    assert!(parse(&request).is_ok());
    for invalid in [
        json!([]),
        json!([["a", ""], ["a", ""]]),
        json!([["\t", ""]]),
        json!([["a", null]]),
        json!([["a"]]),
        json!(vec![("a", ""); 33]),
    ] {
        choice["options"] = invalid;
        reject(&request, &[("questions", json!([choice]))]);
    }
    for invalid in [json!([]), json!([true]), json!(vec!["x"; 11])] {
        score["levels"] = invalid;
        reject(&request, &[("questions", json!([score]))]);
    }
    request["questions"] = json!(fields(32));
    assert!(parse(&request).is_ok());
}

#[test]
fn batch_caps_work_and_defaults_to_per_state_quantization() {
    let request = json!({"id":1,"op":"predict_batch","states":vec!["x";16],"questions":fields(4)});
    let Job::Batch(_, options) = parse(&request).unwrap().job else {
        panic!("expected batch")
    };
    assert_eq!(options.batch_size, Some(1));
    reject(
        &request,
        &[
            ("states", json!([])),
            ("states", json!(vec!["x"; 17])),
            ("states", json!(["x", null])),
            ("questions", json!(fields(5))),
            ("state", json!("x")),
            ("batch_size", json!(0)),
            ("batch_size", json!(17)),
            ("window", json!(128)),
            ("min_confidence", json!(-0.1)),
        ],
    );
}

#[test]
fn only_independent_batches_reuse_exact_matches() {
    let group = |size| {
        let options = BatchOptions::new().batch_size(size);
        let mut group = BatchGroup::default();
        for (index, state) in [(1, "Å"), (3, "A\u{30a}"), (4, "Å "), (5, "Å"), (7, "Å")] {
            group.push(index, state.into(), &options);
        }
        group
    };
    let independent = group(1);
    assert_eq!(independent.inputs, ["Å", "A\u{30a}", "Å "]);
    assert_eq!(independent.indices, [1, 3, 4]);
    assert_eq!(independent.copies, [(5, 1), (7, 1)]);

    let grouped = group(2);
    assert_eq!(grouped.inputs, ["Å", "A\u{30a}", "Å ", "Å", "Å"]);
    assert_eq!(grouped.indices, [1, 3, 4, 5, 7]);
    assert!(grouped.copies.is_empty());
}

#[test]
fn scans_require_covering_windows_and_a_bounded_batch() {
    let request = json!({"id":1,"op":"predict_long","state":"x","questions":[field("q")]});
    assert!(parse(&request).is_ok());
    reject(
        &request,
        &[
            ("window", json!(31)),
            ("window", json!(4097)),
            ("stride", json!(16)),
            ("min_confidence", json!(0.5)),
            ("batch_size", json!(0)),
            ("batch_size", json!(17)),
        ],
    );
    let mut explicit = request;
    explicit["window"] = json!(32);
    explicit["stride"] = json!(16);
    assert!(parse(&explicit).is_ok());
    reject(&explicit, &[("stride", json!(15)), ("stride", json!(33))]);
}
