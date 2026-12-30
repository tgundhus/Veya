use std::collections::HashSet;

use laya::{Answer, LayaConfig, LayaError, LayaResult, Question, QuestionSet};
use serde::Serialize;

use crate::prediction::{checked_choice, probability, truncated};
use crate::{Error, InputLimit};

#[cfg(test)]
mod tests;

pub(crate) const ID: &str = "choice";

/// A complete pass checks every group. One pass may require multiple inferences.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Decision {
    #[serde(flatten)]
    pub outcome: Outcome,
    pub passes: u8,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum Outcome {
    Selected {
        choice: String,
        confidence: f64,
        margin: f64,
    },
    NoMatch,
    LowConfidence,
    LowMargin,
    Conflict,
    OrderSensitive,
    InvalidOutput,
    Truncated,
}

/// Thresholds and ordering for a prepared catalog, applied independently to every request.
#[derive(Clone, Debug)]
pub struct ChoicePolicy {
    pub group_size: usize,
    pub min_confidence: f64,
    pub min_margin: f64,
    pub verify_order: bool,
    pub canonical_order: bool,
    pub fallback_label: String,
    pub fallback_description: String,
}

impl Default for ChoicePolicy {
    fn default() -> Self {
        Self {
            group_size: 9,
            min_confidence: 0.75,
            min_margin: 0.0,
            verify_order: true,
            canonical_order: true,
            fallback_label: "other".into(),
            fallback_description: "none of these".into(),
        }
    }
}

/// An immutable catalog. Build once, then reuse across unrelated requests.
pub struct PreparedChoice {
    policy: ChoicePolicy,
    first: Vec<QuestionSet>,
    reversed: Vec<QuestionSet>,
}

impl ChoicePolicy {
    pub fn prepare(
        &self,
        instructions: &str,
        options: &[(&str, &str)],
    ) -> Result<PreparedChoice, Error> {
        if self.group_size == 0 || options.is_empty() || self.fallback_label.trim().is_empty() {
            return Err(Error::InvalidChoice(
                "expected a positive group size, candidates and a fallback label",
            ));
        }
        if !probability(self.min_confidence) || !probability(self.min_margin) {
            return Err(Error::InvalidChoice("thresholds must be in [0, 1]"));
        }
        let mut seen = HashSet::from([self.fallback_label.as_str()]);
        if options
            .iter()
            .any(|&(label, _)| label.trim().is_empty() || !seen.insert(label))
        {
            return Err(Error::InvalidChoice(
                "labels must be nonblank, unique and distinct from the fallback",
            ));
        }
        let mut options = options.to_vec();
        if self.canonical_order {
            options.sort_unstable_by_key(|pair| pair.0);
        }
        let build = |group: &[(&str, &str)]| {
            let question = Question::choice(instructions, group.iter().copied())?;
            QuestionSet::new().with(ID, question)
        };
        let mut first = Vec::new();
        let mut reversed = Vec::new();
        for group in options.chunks(self.group_size) {
            let mut order = group.to_vec();
            order.push((&self.fallback_label, &self.fallback_description));
            first.push(build(&order)?);
            if self.verify_order {
                // For a singleton the only other presentation swaps it with the fallback.
                let count = if group.len() == 1 { 2 } else { group.len() };
                order[..count].reverse();
                reversed.push(build(&order)?);
            }
        }
        Ok(PreparedChoice {
            policy: self.clone(),
            first,
            reversed,
        })
    }
}

impl PreparedChoice {
    pub(crate) fn decode(
        &self,
        questions: &QuestionSet,
        result: Result<LayaResult, LayaError>,
        config: &LayaConfig,
        limit: InputLimit,
    ) -> Result<Outcome, Error> {
        let result = match result {
            Err(LayaError::NoMarkers { .. }) => return Ok(Outcome::Truncated),
            other => other?,
        };
        if limit.reached(result.usage().input_tokens, config) {
            return Ok(Outcome::Truncated);
        }
        let Some(usage) = result.state_usage() else {
            return Ok(Outcome::InvalidOutput);
        };
        if truncated(usage) {
            return Ok(Outcome::Truncated);
        }
        let Some(answer) = result.get(ID).filter(|_| result.len() == 1) else {
            return Ok(Outcome::InvalidOutput);
        };
        Ok(self.validate(questions, answer))
    }

    pub(crate) fn validate(&self, questions: &QuestionSet, answer: &Answer) -> Outcome {
        let Some((choice, best, second)) = checked_choice(&questions[ID], answer) else {
            return Outcome::InvalidOutput;
        };
        let margin = ((best - second) * 10000.0).round_ties_even() / 10000.0;
        if margin == 0.0 {
            return Outcome::LowMargin;
        }
        if choice.choice == self.policy.fallback_label {
            return Outcome::NoMatch;
        }
        if margin < self.policy.min_margin {
            return Outcome::LowMargin;
        }
        let confidence = best.min(answer.answer_confidence());
        if confidence < self.policy.min_confidence
            || answer.low_confidence()
            || answer
                .abstention()
                .is_some_and(|state| state != laya::confidence::GATE_PASSED)
        {
            return Outcome::LowConfidence;
        }
        Outcome::Selected {
            choice: choice.choice.clone(),
            confidence,
            margin,
        }
    }

    pub(crate) fn evaluate(
        &self,
        mut predict: impl FnMut(&QuestionSet) -> Result<Outcome, Error>,
    ) -> Result<Decision, Error> {
        use Outcome::*;
        let mut pass = |groups: &[QuestionSet]| {
            let mut winner = None;
            let mut reason = NoMatch;
            for group in groups {
                match predict(group)? {
                    error @ (InvalidOutput | Truncated) => return Ok::<_, Error>(error),
                    selected @ Selected { .. } => {
                        winner = Some(if winner.is_some() { Conflict } else { selected });
                    }
                    LowMargin => reason = LowMargin,
                    LowConfidence if reason == NoMatch => reason = LowConfidence,
                    LowConfidence | NoMatch => {}
                    Conflict | OrderSensitive => {
                        unreachable!("only a pass can report multiple winners")
                    }
                }
            }
            Ok(winner.unwrap_or(reason))
        };
        let first = pass(&self.first)?;
        if self.reversed.is_empty() || !matches!(first, Selected { .. }) {
            return Ok(Decision {
                outcome: first,
                passes: 1,
            });
        }
        let outcome = match (first, pass(&self.reversed)?) {
            (_, error @ (InvalidOutput | Truncated)) => error,
            (
                Selected {
                    choice,
                    confidence,
                    margin,
                },
                Selected {
                    choice: other,
                    confidence: c,
                    margin: m,
                },
            ) if choice == other => Selected {
                choice,
                confidence: confidence.min(c),
                margin: margin.min(m),
            },
            _ => OrderSensitive,
        };
        Ok(Decision { outcome, passes: 2 })
    }
}
