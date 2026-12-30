//! Set VEYA_TEST_MODEL and ORT_DYLIB_PATH to test an English export entirely offline.

use serde_json::{Value, json};
use veya_core::{
    BatchOptions, Engine, Error, LongOptions, MinConfidence, PredictOptions, Question, QuestionSet,
};

#[test]
fn typed_prediction_contract() -> Result<(), Error> {
    let questions = QuestionSet::new()
        .with(
            "team",
            Question::choice_labels("Which team?", ["payment", "delivery", "access"])?,
        )?
        .with(
            "priority",
            Question::score("Priority", ["low", "normal", "high"])?,
        )?
        .with(
            "urgent",
            Question::noul("Is immediate help needed?", Value::Null, Value::Null),
        )?;
    assert_eq!(
        questions.ids().collect::<Vec<_>>(),
        ["team", "priority", "urgent"]
    );
    assert!(matches!(
        MinConfidence::scalar(1.1).map_err(Error::from),
        Err(Error::InvalidInput)
    ));
    assert!(matches!(
        Question::choice_labels("Which?", ["same", "same"]).map_err(Error::from),
        Err(Error::InvalidInput)
    ));
    Ok(())
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn real_english_export() -> Result<(), Error> {
    let engine = Engine::open(
        std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"),
        std::env::var_os("ORT_DYLIB_PATH").expect("set ORT_DYLIB_PATH"),
        4.try_into().unwrap(),
    )?;
    let schema = json!({
        "type":"object",
        "properties":{
            "team":{"enum":["payment", "delivery", "access"], "description":"Which team should help?"},
            "urgent":{"type":"boolean", "description":"Does the user request urgent help?"},
            "priority":{"type":"integer", "minimum":1, "maximum":3}
        }
    });
    let questions = QuestionSet::new()
        .with(
            "team",
            Question::choice(
                "Which team should help?",
                [
                    ("payment", "billing and charges"),
                    ("delivery", "shipping and parcels"),
                    ("access", "login and password problems"),
                ],
            )?,
        )?
        .with(
            "priority",
            Question::score("Priority", ["low", "normal", "high"])?,
        )?
        .with(
            "urgent",
            Question::noul(
                "Does the user request urgent help?",
                Value::Null,
                Value::Null,
            ),
        )?;
    let states = [
        json!("I was charged twice for the same order. Please refund the second charge."),
        json!("I forgot my password."),
        json!("Where is my parcel? Has the shipment arrived at the delivery address?"),
    ];
    let results = engine.predict_batch(
        &states,
        &questions,
        &BatchOptions::new().batch_size(2).sort_by_length(true),
    )?;
    assert_eq!(results.len(), states.len());
    for (result, team) in results.iter().zip(["payment", "access", "delivery"]) {
        assert_eq!(result["team"].as_choice().unwrap().choice, team);
        assert!(result["priority"].as_score().is_some());
        assert!(result["urgent"].as_noul().is_some());
        assert!(result.usage().input_tokens > 0);
    }
    let scalar = engine.predict(states[0].clone(), &questions)?;
    assert_eq!(scalar.ids(), ["team", "priority", "urgent"]);
    // A single-question decision should keep its confidence when other
    // states are queued with batch size one.
    let isolated = QuestionSet::new().with(
        "team",
        Question::choice_labels("Which team?", ["payment", "delivery", "access"])?,
    )?;
    let queued = engine.predict_batch(&states, &isolated, &BatchOptions::new().batch_size(1))?;
    for (state, row) in states.iter().zip(queued) {
        let alone = engine.predict(state.clone(), &isolated)?;
        assert_eq!(
            row["team"].answer_confidence(),
            alone["team"].answer_confidence()
        );
        assert_eq!(
            row["team"].as_choice().unwrap().choice,
            alone["team"].as_choice().unwrap().choice
        );
    }
    let options = PredictOptions::new().min_confidence(MinConfidence::scalar(1.0)?);
    let gated = engine.predict_with_options(states[0].clone(), &questions, &options)?;
    assert!(gated["priority"].low_confidence());
    let one = engine.decide(states[0].clone(), &schema)?;
    assert_eq!(one.len(), 3);
    assert!(one["urgent"].is_boolean());
    assert!((1..=3).contains(&one["priority"].as_i64().unwrap()));
    let many = engine.decide_batch(&states, &schema, &BatchOptions::new().batch_size(1))?;
    assert_eq!(many[0], one);
    assert!(
        engine.decide_with_options(states[0].clone(), &schema, &options)?["priority"].is_null()
    );

    // A hook replaying a prior ungated response must not re-enable a field
    // rejected by this call's threshold.
    let replay = engine.predict(
        states[0].clone(),
        &laya::questions_from_json_schema(&schema)?,
    )?;
    assert!(!replay["priority"].low_confidence());
    assert!(replay["priority"].answer_confidence() < 1.0);
    let hooks = veya_core::hooks::CallHooks::new().on_predict_end(move |ctx| {
        ctx.results = Some(vec![replay.clone()]);
        Ok(())
    });
    let gated_options = options.hooks(hooks.clone());
    let batch_options = BatchOptions::new()
        .min_confidence(MinConfidence::scalar(1.0)?)
        .hooks(hooks);
    assert!(
        engine.decide_with_options(states[0].clone(), &schema, &gated_options)?["priority"]
            .is_null()
    );
    assert!(engine.decide_batch(&states[..1], &schema, &batch_options)?[0]["priority"].is_null());

    assert!(
        engine
            .predict_batch(&[], &questions, &BatchOptions::new())?
            .is_empty()
    );
    assert!(matches!(
        engine.predict(Value::Null, &questions),
        Err(Error::InvalidInput)
    ));
    assert!(matches!(
        engine.decide("text", &json!({})),
        Err(Error::InvalidInput)
    ));
    let long = "billing ".repeat(550);
    let single = QuestionSet::new().with(
        "topic",
        Question::choice_labels("Topic?", ["payment", "delivery"])?,
    )?;
    assert!(matches!(
        engine.predict(long.as_str(), &single),
        Err(Error::Truncated)
    ));
    assert!(matches!(
        engine.predict_batch(
            &[json!("hello"), json!(long)],
            &single,
            &BatchOptions::new()
        ),
        Err(Error::Truncated)
    ));
    let scan = engine.predict_long(long, &single, &LongOptions::new().batch_size(1))?;
    assert!(scan.scan_usage().unwrap().windows > 1);
    assert!(scan["topic"].window().is_some());
    Ok(())
}
