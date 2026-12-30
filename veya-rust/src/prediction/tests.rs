use super::*;
use laya::{ActionInfo, NoulAnswer, ScoreAnswer, Usage};
use serde_json::json;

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
    for bad in [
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
        project(&result, &schema).unwrap().get("urgent"),
        Some(&Value::Null)
    );
    let wrong = json!({"properties":{"color":{"enum":["blue", "red"]}}});
    assert!(matches!(
        project(&result, &wrong),
        Err(Error::InvalidOutput)
    ));
    assert!(matches!(
        project(&result, &json!({})),
        Err(Error::InvalidInput)
    ));
}
