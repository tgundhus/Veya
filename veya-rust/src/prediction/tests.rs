use super::*;
use laya::{ActionInfo, NoulAnswer, ScoreAnswer, Usage};
use serde_json::json;

#[test]
fn one_state_keeps_every_prediction_option() {
    let options = PredictOptions::new()
        .lang("nb-NO")
        .max_len(224)
        .head_max_len(96)
        .min_confidence(MinConfidence::map([("choice:2", 0.85), ("default", 0.6)]).unwrap())
        .hooks(
            laya::CallHooks::new()
                .on_predict_start(|_| Ok(()))
                .on_predict_end(|_| Ok(()))
                .hooks_raise(true)
                .hooks_timeout(3.0),
        );
    let batch = single_batch_options(&options);
    assert_eq!(batch.lang, options.lang);
    assert_eq!(batch.max_len, options.max_len);
    assert_eq!(batch.head_max_len, options.head_max_len);
    assert_eq!(batch.min_confidence, options.min_confidence);
    assert_eq!(batch.hooks, options.hooks);
    assert_eq!(
        single_batch_options(&PredictOptions::new()),
        BatchOptions::new()
    );
}

#[test]
fn validates_rounded_distributions_and_ordered_scores() {
    let question = Question::score("Priority", ["low", "normal", "high"]).unwrap();
    let answer = |score, probabilities| {
        Answer::Score(ScoreAnswer::new(
            score,
            vec![json!("low"), json!("normal"), json!("high")],
            probabilities,
            0.1,
            0.4,
            ActionInfo::default(),
        ))
    };
    assert!(valid_answer(&question, &answer(1.0, vec![0.3333; 3])));
    let mut swapped = answer(1.0, vec![0.3333; 3]);
    if let Answer::Score(score) = &mut swapped {
        score.legend.swap(0, 2);
    }
    for bad in [
        swapped,
        answer(1.0, vec![0.2, 0.8]),
        answer(2.0, vec![0.1, 0.8, 0.1]),
        answer(1.0, vec![0.1, 0.81, 0.1]),
        answer(f64::NAN, vec![0.1, 0.8, 0.1]),
        answer(1.0, vec![0.1, f64::NEG_INFINITY, 0.1]),
    ] {
        assert!(!valid_answer(&question, &bad));
    }
}

#[test]
fn structured_score_levels_use_the_engine_rendering() {
    let question = Question::score("Risk", [json!({"level": 1}), json!({"level": 2})]).unwrap();
    let answer = Answer::Score(ScoreAnswer::new(
        0.9,
        vec![json!(r#"{"level": 1}"#), json!(r#"{"level": 2}"#)],
        vec![0.1, 0.9],
        0.6,
        0.9,
        ActionInfo::default(),
    ));
    assert!(valid_answer(&question, &answer));
}

#[test]
fn rejects_inconsistent_or_missing_answers() {
    let question = Question::noul("Urgent?", None::<Value>, None::<Value>);
    let binary = |p| Answer::Noul(NoulAnswer::new(p, 0.6, 0.6, ActionInfo::default()));
    assert!(valid_answer(&question, &binary(0.6)));
    for probability in [f64::NAN, -0.1, 1.01] {
        assert!(!valid_answer(&question, &binary(probability)));
    }
    let other = Question::choice_labels("Color?", ["blue", "green"]).unwrap();
    assert!(!valid_answer(&other, &binary(0.6)));
    let questions = QuestionSet::new().with("urgent", question).unwrap();
    let empty = Prediction::new("test", vec![], Default::default(), Usage::default());
    assert!(matches!(
        validate(&empty, &questions),
        Err(Error::InvalidOutput)
    ));
    assert!(validate(&empty, &QuestionSet::new()).is_ok());
    let missing_usage = Prediction::new(
        "test",
        vec!["urgent".into()],
        [("urgent".into(), binary(0.6))].into(),
        Usage::default(),
    );
    assert!(matches!(
        validate(&missing_usage, &questions),
        Err(Error::InvalidOutput)
    ));
}

#[test]
fn schema_projection_keeps_threshold_abstentions_and_refuses_partial_rows() {
    let schema = json!({"type":"object", "properties":{"urgent":{"type":"boolean"}}});
    let low = Answer::Noul(NoulAnswer::new(0.55, 0.55, 0.55, ActionInfo::default()))
        .with_gate_verdict(true, Some("abstained"), Some(0.8));
    let result = Prediction::new(
        "test",
        vec!["urgent".into()],
        [("urgent".into(), low)].into(),
        Usage::default(),
    );
    assert_eq!(
        project(&result, &schema, None).unwrap().get("urgent"),
        Some(&Value::Null)
    );
    let wrong = json!({"properties":{"color":{"enum":["blue", "red"]}}});
    assert!(matches!(
        project(&result, &wrong, None),
        Err(Error::InvalidOutput)
    ));
    assert!(matches!(
        project(&result, &json!({}), None),
        Err(Error::InvalidInput)
    ));
}

#[test]
fn schema_projection_checks_the_final_answer_against_the_requested_gate() {
    let schema = json!({"type":"object", "properties":{"urgent":{"type":"boolean"}}});
    let answer = Answer::Noul(NoulAnswer::new(0.6, 0.6, 0.6, ActionInfo::default()));
    let field = |a, gate: Option<MinConfidence>| {
        let row = Prediction::new(
            "test",
            vec!["urgent".into()],
            [("urgent".into(), a)].into(),
            Usage::default(),
        );
        project(&row, &schema, gate.as_ref())
            .unwrap()
            .remove("urgent")
            .unwrap()
    };
    assert_eq!(field(answer.clone(), None), Value::Bool(true));
    let by_bucket = MinConfidence::map([("noul:2", 0.6), ("default", 0.9)]).unwrap();
    assert_eq!(field(answer.clone(), Some(by_bucket)), Value::Bool(true));
    let by_default = MinConfidence::map([("default", 0.9)]).unwrap();
    assert!(field(answer.clone(), Some(by_default)).is_null());
    assert!(field(answer.clone(), Some(MinConfidence::scalar(0.7).unwrap())).is_null());
    let missing = answer.with_gate_verdict(false, Some("unevaluated"), Some(0.5));
    assert!(field(missing, None).is_null());
}
