//! Borrow local hooks for a group of calls with [`Engine::with_hooks`].
//! Each hook sees one logical call, including when selection checks several
//! groups or a long prediction scans many windows. Nothing is installed globally.
//!
//! ```no_run
//! use veya_core::{Engine, Error, QuestionSet, hooks::{Hook, Output}};
//! use std::time::Duration;
//!
//! #[derive(Default)]
//! struct Counters { flagged: usize }
//! impl Hook for Counters {
//!     fn on_end(&mut self, output: Output<'_>, _elapsed: Duration) {
//!         if let Output::Prediction(row) = output {
//!             self.flagged += row.iter().filter(|(_, a)| a.low_confidence()).count();
//!         }
//!     }
//! }
//! # fn run(engine: &Engine, questions: &QuestionSet) -> Result<(), Error> {
//! let mut counters = Counters::default();
//! let mut session = engine.with_hooks([&mut counters]);
//! let options = veya_core::PredictOptions::new()
//!     .min_confidence(veya_core::MinConfidence::scalar(0.8)?);
//! session.predict_with_options("Please help", questions, &options)?;
//! println!("Flagged answers {}", counters.flagged);
//! # Ok(()) }
//! ```

use crate::{
    BatchOptions, Decision, Engine, Error, InputLimit, LongOptions, PredictOptions, Prediction,
    PreparedChoice, QuestionSet,
};
use serde_json::Value;
use std::time::{Duration, Instant};

/// Lower-level per-call hooks for [`PredictOptions::hooks`], including cached
/// result substitution. The outer hooks below see the final validated result.
pub use laya::{CallHooks, HookError, PredictContext};

#[derive(Clone, Copy)]
pub enum Request<'a> {
    Select(&'a PreparedChoice, InputLimit),
    Predict(&'a QuestionSet),
    Batch(&'a QuestionSet),
    Long(&'a QuestionSet),
}

/// Borrowed results. Selection includes abstentions. Inspect [`crate::Outcome`]
/// for the winning confidence and margin, or each answer's confidence and gate.
#[derive(Clone, Copy)]
pub enum Output<'a> {
    Selection(&'a Decision),
    Prediction(&'a Prediction),
    Batch(&'a [Prediction]),
}

/// Synchronous middleware owned by the caller. Hooks run in registration order.
/// A start hook may redact the input or reject the call. Every hook whose start
/// ran receives one end or error notification. Elapsed time includes start hooks.
pub trait Hook {
    fn on_start(&mut self, _request: Request<'_>, _states: &mut [Value]) -> Result<(), Error> {
        Ok(())
    }

    fn on_end(&mut self, _output: Output<'_>, _elapsed: Duration) {}

    fn on_error(&mut self, _request: Request<'_>, _error: &Error, _elapsed: Duration) {}
}

/// A scoped view of one engine. No additional session, global registry or thread.
pub struct Hooked<'a, const N: usize> {
    engine: &'a Engine,
    hooks: [&'a mut dyn Hook; N],
}

impl Engine {
    pub fn with_hooks<'a, const N: usize>(&'a self, hooks: [&'a mut dyn Hook; N]) -> Hooked<'a, N> {
        Hooked {
            engine: self,
            hooks,
        }
    }
}

fn run<S: AsMut<[Value]>, T>(
    hooks: &mut [&mut dyn Hook],
    request: Request<'_>,
    mut states: S,
    infer: impl FnOnce(S) -> Result<T, Error>,
    output: impl Fn(&T) -> Output<'_>,
) -> Result<T, Error> {
    let start = Instant::now();
    let mut entered = 0;
    let result = hooks
        .iter_mut()
        .try_for_each(|hook| {
            entered += 1;
            hook.on_start(request, states.as_mut())
        })
        .and_then(|()| infer(states));
    let elapsed = start.elapsed();
    for hook in &mut hooks[..entered] {
        match &result {
            Ok(value) => hook.on_end(output(value), elapsed),
            Err(error) => hook.on_error(request, error, elapsed),
        }
    }
    result
}

impl<const N: usize> Hooked<'_, N> {
    pub fn select(
        &mut self,
        state: impl Into<Value>,
        catalog: &PreparedChoice,
    ) -> Result<Decision, Error> {
        self.select_limited(state, catalog, InputLimit::None)
    }

    pub fn select_limited(
        &mut self,
        state: impl Into<Value>,
        catalog: &PreparedChoice,
        limit: InputLimit,
    ) -> Result<Decision, Error> {
        run(
            &mut self.hooks,
            Request::Select(catalog, limit),
            [state.into()],
            |[state]| self.engine.select_limited(state, catalog, limit),
            |decision| Output::Selection(decision),
        )
    }

    pub fn predict(
        &mut self,
        state: impl Into<Value>,
        questions: &QuestionSet,
    ) -> Result<Prediction, Error> {
        self.predict_with_options(state, questions, &PredictOptions::default())
    }

    pub fn predict_with_options(
        &mut self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<Prediction, Error> {
        run(
            &mut self.hooks,
            Request::Predict(questions),
            [state.into()],
            |[state]| self.engine.predict_with_options(state, questions, options),
            |row| Output::Prediction(row),
        )
    }

    /// Redactions apply to an owned copy of the caller's rows.
    pub fn predict_batch(
        &mut self,
        states: &[Value],
        questions: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<Prediction>, Error> {
        run(
            &mut self.hooks,
            Request::Batch(questions),
            states.to_vec(),
            |states| self.engine.predict_batch(&states, questions, options),
            |rows| Output::Batch(rows),
        )
    }

    pub fn predict_long(
        &mut self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        options: &LongOptions,
    ) -> Result<Prediction, Error> {
        run(
            &mut self.hooks,
            Request::Long(questions),
            [state.into()],
            |[state]| self.engine.predict_long(state, questions, options),
            |row| Output::Prediction(row),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChoicePolicy, Outcome};

    #[derive(Default)]
    struct Probe {
        seen: Vec<Value>,
        reject: bool,
        errors: usize,
        confidence: Option<f64>,
    }

    impl Hook for Probe {
        fn on_start(&mut self, _: Request<'_>, states: &mut [Value]) -> Result<(), Error> {
            self.seen.push(states[0].take());
            states[0] = "redacted".into();
            if self.reject {
                Err(Error::InvalidInput)
            } else {
                Ok(())
            }
        }

        fn on_end(&mut self, output: Output<'_>, _: Duration) {
            if let Output::Selection(Decision {
                outcome: Outcome::Selected { confidence, .. },
                ..
            }) = output
            {
                self.confidence = Some(*confidence);
            }
        }

        fn on_error(&mut self, _: Request<'_>, _: &Error, _: Duration) {
            self.errors += 1;
        }
    }

    #[test]
    fn hooks_run_in_order_and_observe_the_final_selection() {
        let catalog = ChoicePolicy::default()
            .prepare("Team?", &[("payment", "")])
            .unwrap();
        let mut first = Probe::default();
        let mut second = Probe::default();
        let decision = run(
            &mut [&mut first, &mut second],
            Request::Select(&catalog, InputLimit::None),
            [Value::from("before")],
            |[state]| {
                assert_eq!(state, "redacted");
                Ok(Decision {
                    outcome: Outcome::Selected {
                        choice: "payment".into(),
                        confidence: 0.8,
                        margin: 0.6,
                    },
                    passes: 2,
                })
            },
            |decision| Output::Selection(decision),
        )
        .unwrap();
        assert_eq!(decision.passes, 2);
        assert_eq!(first.seen, ["before"]);
        assert_eq!(second.seen, ["redacted"]);
        assert_eq!(first.confidence, Some(0.8));
        assert_eq!(second.confidence, Some(0.8));
        assert_eq!(first.errors + second.errors, 0);
    }

    #[test]
    fn rejection_stops_inference_and_errors_keep_their_original_kind() {
        let questions = QuestionSet::new();
        let mut first = Probe::default();
        let mut stop = Probe {
            reject: true,
            ..Default::default()
        };
        let mut skipped = Probe::default();
        let result = run(
            &mut [&mut first, &mut stop, &mut skipped],
            Request::Predict(&questions),
            [Value::Null],
            |_| panic!("rejected input must not reach inference"),
            |row: &Prediction| Output::Prediction(row),
        );
        assert!(matches!(result, Err(Error::InvalidInput)));
        assert_eq!((first.errors, stop.errors, skipped.errors), (1, 1, 0));
        assert!(skipped.seen.is_empty());
        let result = run(
            &mut [&mut first],
            Request::Predict(&questions),
            [Value::Null],
            |_| Err(Error::Truncated),
            |row: &Prediction| Output::Prediction(row),
        );
        assert!(matches!(result, Err(Error::Truncated)));
        assert_eq!(first.errors, 2);
    }
}
