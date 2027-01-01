//! Set VEYA_TEST_MODEL and ORT_DYLIB_PATH to test an English export entirely offline.

use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use veya_core::{
    Answer, BatchOptions, Engine, Error, LongOptions, MinConfidence, PredictOptions, Question,
    QuestionSet, hooks::CallHooks,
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

fn independent_questions(
    engine: &Engine,
    state: &Value,
    questions: &QuestionSet,
    schema: &Value,
) -> Result<(), Error> {
    let options = PredictOptions::new().min_confidence(MinConfidence::map([
        ("noul:2", 0.0),
        ("score:3-5", 1.0),
        ("default", 0.75),
    ])?);
    let calls = Arc::new(Mutex::new(Vec::new()));
    let seen = calls.clone();
    let replacement = state.clone();
    let hooks = CallHooks::new().on_predict_start(move |ctx| {
        seen.lock().unwrap().push(ctx.questions.len());
        ctx.states[0] = replacement.clone();
        Ok(())
    });
    let rows =
        engine.predict_independent("placeholder", questions, &options.clone().hooks(hooks))?;
    assert_eq!(rows.len(), questions.len());
    assert_eq!(*calls.lock().unwrap(), vec![1; questions.len()]);
    for ((id, question), row) in questions.iter().zip(rows) {
        let single = QuestionSet::new().with(id, question.clone())?;
        let alone = engine.predict_with_options(state.clone(), &single, &options)?;
        assert_eq!(row.ids(), [id]);
        assert_eq!(row.usage(), alone.usage());
        assert_eq!(row.state_usage(), alone.state_usage());
        let (actual, expected) = (&row[id], &alone[id]);
        assert_eq!(actual.action(), expected.action());
        assert_eq!(actual.confidence(), expected.confidence());
        assert_eq!(actual.answer_confidence(), expected.answer_confidence());
        assert_eq!(actual.low_confidence(), expected.low_confidence());
        assert_eq!(
            actual.abstention_threshold(),
            expected.abstention_threshold()
        );
        match (actual, expected) {
            (Answer::Choice(a), Answer::Choice(b)) => {
                assert_eq!(a.choice, b.choice);
                assert_eq!(a.probabilities, b.probabilities);
            }
            (Answer::Score(a), Answer::Score(b)) => {
                assert_eq!(a.score, b.score);
                assert_eq!(a.probabilities, b.probabilities);
            }
            (Answer::Noul(a), Answer::Noul(b)) => assert_eq!(a.probability, b.probability),
            _ => panic!("answer type changed for {id}"),
        }
    }
    let fields = engine.decide_independent(state.clone(), schema, &options)?;
    let properties = schema["properties"].as_object().unwrap();
    assert!(fields.keys().eq(properties.keys()));
    for (id, property) in properties {
        let one = json!({"properties":{(id): property}});
        let alone = engine.decide_with_options(state.clone(), &one, &options)?;
        assert_eq!(fields[id], alone[id]);
    }
    assert!(
        engine
            .predict_independent(state.clone(), &QuestionSet::new(), &options)?
            .is_empty()
    );
    assert!(matches!(
        engine.predict_independent("billing ".repeat(550), questions, &options),
        Err(Error::Truncated)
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
    independent_questions(&engine, &states[0], &questions, &schema)?;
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

    // Start-hook cache hits must receive this call's gate without losing
    // the original prediction's usage diagnostics.
    let schema_questions = laya::questions_from_json_schema(&schema)?;
    let replay = engine.predict(states[0].clone(), &schema_questions)?;
    assert!(!replay["priority"].low_confidence());
    assert!(replay["priority"].answer_confidence() < 1.0);
    let cached = replay.clone();
    let start = CallHooks::new().on_predict_start(move |ctx| ctx.skip(vec![cached.clone()]));
    let regated = engine.predict_with_options(
        states[0].clone(),
        &schema_questions,
        &options.clone().hooks(start),
    )?;
    assert!(regated["priority"].low_confidence());
    assert_eq!(regated["priority"].abstention_threshold(), Some(1.0));
    assert_eq!(regated.usage(), replay.usage());
    assert_eq!(regated.state_usage(), replay.state_usage());

    // An end-hook replacement happens after the gate. Typed APIs must reject
    // stale metadata, while schema APIs still return null for rejected fields.
    let hooks = CallHooks::new().on_predict_end(move |ctx| {
        ctx.results = Some(vec![replay.clone()]);
        Ok(())
    });
    let gated_options = options.hooks(hooks.clone());
    let batch_options = BatchOptions::new()
        .min_confidence(MinConfidence::scalar(1.0)?)
        .hooks(hooks);
    assert!(matches!(
        engine.predict_with_options(states[0].clone(), &schema_questions, &gated_options),
        Err(Error::InvalidOutput)
    ));
    assert!(matches!(
        engine.predict_batch(&states[..1], &schema_questions, &batch_options),
        Err(Error::InvalidOutput)
    ));
    assert!(
        engine.decide_with_options(states[0].clone(), &schema, &gated_options)?["priority"]
            .is_null()
    );
    assert!(engine.decide_batch(&states[..1], &schema, &batch_options)?[0]["priority"].is_null());
    check_replayed_threshold(&engine, &states[0])?;
    check_single_row_hooks(&engine)?;
    check_isolated_inputs_and_projection(&engine)?;
    check_unhooked_prediction(&engine)?;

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

    // A normal prediction must never cite source offsets from an earlier scan.
    let previous = scan.clone();
    let replay = CallHooks::new().on_predict_start(move |ctx| ctx.skip(vec![previous.clone()]));
    let options = PredictOptions::new().hooks(replay.clone());
    let batch = BatchOptions::new().hooks(replay);
    assert!(matches!(
        engine.predict_with_options("short", &single, &options),
        Err(Error::InvalidOutput)
    ));
    assert!(matches!(
        engine.predict_independent("short", &single, &options),
        Err(Error::InvalidOutput)
    ));
    assert!(matches!(
        engine.predict_batch(&[json!("short")], &single, &batch),
        Err(Error::InvalidOutput)
    ));
    let schema = json!({"properties":{"topic":{"enum":["payment","delivery"]}}});
    assert!(matches!(
        engine.decide_independent("short", &schema, &options),
        Err(Error::InvalidOutput)
    ));

    // A cached document cannot attribute its result to a window from a
    // previous scan. This call read no windows at all.
    let replay = CallHooks::new().on_predict_start(move |ctx| ctx.skip(vec![scan.clone()]));
    let cached = engine.predict_long("billing", &single, &LongOptions::new().hooks(replay));

    // Drop just one row's diagnostics. The final aggregate still has usage
    // from other windows and cannot prove that every row was checked.
    let incomplete = CallHooks::new().on_predict_end(|ctx| {
        let rows = ctx.results.as_mut().unwrap();
        assert!(rows.len() > 1);
        rows[0] = veya_core::Prediction::new(
            "replacement",
            vec!["topic".into()],
            [("topic".to_owned(), rows[0]["topic"].clone())].into(),
            laya::Usage::default(),
        );
        Ok(())
    });
    let partial = engine.predict_long(
        "billing ".repeat(70),
        &single,
        &LongOptions::new().window(32).stride(16).hooks(incomplete),
    );
    assert!(matches!(cached, Err(Error::InvalidOutput)), "stale window");
    assert!(
        matches!(partial, Err(Error::InvalidOutput)),
        "missing row usage"
    );

    let ungated = engine.predict("billing", &single)?;
    let gated = engine.predict_with_options(
        "billing",
        &single,
        &PredictOptions::new().min_confidence(MinConfidence::scalar(1.0)?),
    )?;
    for stale in [false, true] {
        let first = ungated.clone();
        let last = gated.clone();
        let hook = CallHooks::new().on_predict_end(move |ctx| {
            let rows = ctx.results.as_mut().unwrap();
            assert!(rows.len() > 1);
            rows.fill(first.clone());
            if stale {
                *rows.last_mut().unwrap() = last.clone();
            }
            Ok(())
        });
        let result = engine.predict_long(
            "billing ".repeat(70),
            &single,
            &LongOptions::new().window(32).stride(16).hooks(hook),
        );
        if stale {
            assert!(matches!(result, Err(Error::InvalidOutput)));
        } else {
            assert!(result?.scan_usage().unwrap().windows > 1);
        }
    }
    Ok(())
}

fn check_replayed_threshold(engine: &Engine, state: &Value) -> Result<(), Error> {
    let schema = json!({"properties":{"urgent":{"type":"boolean"}}});
    let questions = laya::questions_from_json_schema(&schema)?;
    let previous = PredictOptions::new().min_confidence(MinConfidence::scalar(0.0)?);
    let replay = engine.predict_with_options(state.clone(), &questions, &previous)?;
    assert!(!replay["urgent"].low_confidence());
    let hooks = CallHooks::new().on_predict_end(move |ctx| {
        ctx.results = Some(vec![replay.clone()]);
        Ok(())
    });
    // The threshold changed even though the binary answer passes both gates.
    let options = PredictOptions::new()
        .min_confidence(MinConfidence::map([("noul:2", 0.25)])?)
        .hooks(hooks.clone());
    assert!(matches!(
        engine.predict_independent(state.clone(), &questions, &options),
        Err(Error::InvalidOutput)
    ));
    assert!(engine.decide_independent(state.clone(), &schema, &options)?["urgent"].is_boolean());
    assert!(matches!(
        engine.predict_long(state.clone(), &questions, &LongOptions::new().hooks(hooks)),
        Err(Error::InvalidOutput)
    ));
    Ok(())
}

fn check_single_row_hooks(engine: &Engine) -> Result<(), Error> {
    let schema = json!({"properties":{"urgent":{"type":"boolean"}}});
    let questions = laya::questions_from_json_schema(&schema)?;
    let state = "Please help urgently.";
    let current = engine.predict(state, &questions)?;
    let unrelated = engine.predict("This can wait.", &questions)?;
    let cached = current.clone();
    let hooks = CallHooks::new().on_predict_start(move |ctx| ctx.skip(vec![cached.clone()]));
    let scan = engine.predict_long(state, &questions, &LongOptions::new().hooks(hooks))?;
    assert_eq!(scan.scan_usage().unwrap().windows, 0);
    for extra in [false, true] {
        let cached = current.clone();
        let other = unrelated.clone();
        let hooks = CallHooks::new()
            .on_predict_start(move |ctx| ctx.skip(vec![cached.clone()]))
            .on_predict_end(move |ctx| {
                let rows = ctx.results.as_mut().unwrap();
                if extra {
                    rows.insert(0, other.clone());
                } else {
                    rows.clear();
                }
                Ok(())
            });
        assert!(matches!(
            engine.predict_long(state, &questions, &LongOptions::new().hooks(hooks.clone())),
            Err(Error::InvalidOutput)
        ));
        let options = PredictOptions::new().hooks(hooks);
        assert!(matches!(
            engine.predict_with_options(state, &questions, &options),
            Err(Error::InvalidOutput)
        ));
        assert!(matches!(
            engine.predict_independent(state, &questions, &options),
            Err(Error::InvalidOutput)
        ));
        assert!(matches!(
            engine.decide_with_options(state, &schema, &options),
            Err(Error::InvalidOutput)
        ));
        assert!(matches!(
            engine.decide_independent(state, &schema, &options),
            Err(Error::InvalidOutput)
        ));
    }
    Ok(())
}

fn check_unhooked_prediction(engine: &Engine) -> Result<(), Error> {
    let questions = QuestionSet::new().with(
        "team",
        Question::choice_labels("Topic?", ["billing", "delivery"])?,
    )?;
    let state = json!({"request":"Where is my package?"});
    let options = PredictOptions::new()
        .lang("en")
        .min_confidence(MinConfidence::scalar(1.0)?);
    let direct = engine.predict_with_options(state.clone(), &questions, &options)?;
    let observed = engine.predict_with_options(
        state.clone(),
        &questions,
        &options.hooks(CallHooks::new().on_predict_end(|_| Ok(()))),
    )?;
    assert_eq!(direct.usage(), observed.usage());
    assert_eq!(direct.state_usage(), observed.state_usage());
    assert_eq!(
        direct["team"].as_choice().unwrap().probabilities,
        observed["team"].as_choice().unwrap().probabilities
    );
    assert_eq!(
        direct["team"].low_confidence(),
        observed["team"].low_confidence()
    );
    assert_eq!(direct["team"].abstention_threshold(), Some(1.0));
    assert!(engine.predict(state, &QuestionSet::new())?.is_empty());
    Ok(())
}

fn check_isolated_inputs_and_projection(engine: &Engine) -> Result<(), Error> {
    let schema = json!({
        "properties":{
            "urgent":{"type":"boolean"},
            "team":{"enum":["support", "billing", "delivery"]},
            "rank":{"type":"integer","minimum":5,"maximum":8}
        }
    });
    let questions = laya::questions_from_json_schema(&schema)?;
    let state = json!({"request":["My delivery is late."]});
    let gate = MinConfidence::map([("noul:2", 0.0), ("choice:3-5", 1.0), ("default", 0.0)])?;
    let options = PredictOptions::new().min_confidence(gate);
    let original = state.clone();
    let observed = Arc::new(Mutex::new(Vec::new()));
    let record = observed.clone();
    let hook = CallHooks::new().on_predict_start(move |ctx| {
        record.lock().unwrap().push(ctx.states[0].take());
        ctx.states[0] = json!("Please check my bill.");
        Ok(())
    });
    let answers = engine.predict_independent(
        state.clone(),
        &questions,
        &options.clone().hooks(hook.clone()),
    )?;
    assert_eq!(*observed.lock().unwrap(), vec![original.clone(); 3]);
    let fields = engine.decide_independent(state, &schema, &options.clone().hooks(hook))?;
    assert_eq!(*observed.lock().unwrap(), vec![original; 6]);
    assert!(fields.keys().map(String::as_str).eq(questions.ids()));
    for ((id, property), answer) in schema["properties"]
        .as_object()
        .unwrap()
        .iter()
        .zip(answers)
    {
        assert_eq!(answer.ids(), [id.as_str()]);
        let single = json!({"properties":{(id): property}});
        let alone = engine.decide_with_options("Please check my bill.", &single, &options)?;
        assert_eq!(fields[id], alone[id]);
    }
    Ok(())
}
