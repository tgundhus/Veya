use serde_json::Value;
use std::time::Duration;
use veya_core::hooks::{Hook, Output, Request};
use veya_core::{
    ChoicePolicy, Engine, Error, MinConfidence, Outcome, PredictOptions, Question, QuestionSet,
};

#[derive(Default)]
struct Observer {
    started: usize,
    selected: usize,
    answers: Vec<(f64, bool)>,
    errors: usize,
}

impl Hook for Observer {
    fn on_start(&mut self, request: Request<'_>, states: &mut [Value]) -> Result<(), Error> {
        self.started += 1;
        if let Request::Select(..) = request {
            states[0] = "I paid twice for the same order.".into();
        }
        Ok(())
    }

    fn on_end(&mut self, output: Output<'_>, _: Duration) {
        match output {
            Output::Selection(decision) => {
                assert!(
                    matches!(&decision.outcome, Outcome::Selected { choice, .. } if choice == "payment")
                );
                self.selected += 1;
            }
            Output::Prediction(row) => {
                let answer = &row["priority"];
                self.answers
                    .push((answer.answer_confidence(), answer.low_confidence()));
            }
            Output::Batch(_) => unreachable!(),
        }
    }

    fn on_error(&mut self, _: Request<'_>, error: &Error, _: Duration) {
        assert!(matches!(error, Error::Truncated));
        self.errors += 1;
    }
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn observes_one_logical_call_including_selection_verification() -> Result<(), Error> {
    let engine = Engine::open(
        std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"),
        std::env::var_os("ORT_DYLIB_PATH").expect("set ORT_DYLIB_PATH"),
        4.try_into().unwrap(),
    )?;
    let catalog = ChoicePolicy::default().prepare(
        "Which support team should take this request?",
        &[
            ("payment", "billing, payments and charges"),
            ("delivery", "shipping, tracking and delivery"),
            ("access", "account login and password problems"),
        ],
    )?;
    let questions = QuestionSet::new().with(
        "priority",
        Question::score("Priority", ["low", "normal", "high"])?,
    )?;
    let mut observer = Observer::default();
    let mut calls = engine.with_hooks([&mut observer]);
    assert_eq!(calls.select("placeholder", &catalog)?.passes, 2);
    let options = PredictOptions::new().min_confidence(MinConfidence::scalar(1.0)?);
    let row = calls.predict_with_options("I forgot my password.", &questions, &options)?;
    assert!(matches!(
        calls.predict("billing ".repeat(900), &questions),
        Err(Error::Truncated)
    ));
    let score = row["priority"].answer_confidence();
    assert_eq!(observer.answers, [(score, score < 1.0)]);
    assert_eq!(
        (observer.started, observer.selected, observer.errors),
        (3, 1, 1)
    );
    Ok(())
}
