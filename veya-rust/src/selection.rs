use std::collections::HashSet;

use laya::{Answer, LayaConfig, LayaError, LayaResult, Question, QuestionSet};
use serde::Serialize;
use unicode_normalization::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use crate::prediction::{abstains, checked_choice, probability, truncated};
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

fn needs_normalization(text: &str) -> bool {
    !text.is_ascii() && is_nfc_quick(text.chars()) != IsNormalized::Yes
}

// Distinct NFC labels cannot render alike unless a label includes the
// separator. Do not render or copy the common case of simple identifiers.
pub(crate) fn needs_render_check(label: &str) -> bool {
    label.contains(": ") || needs_normalization(label)
}

pub(crate) fn check_option_texts(texts: impl IntoIterator<Item = String>) -> Result<(), Error> {
    let texts = texts.into_iter();
    let mut seen = HashSet::with_capacity(texts.size_hint().0);
    for text in texts {
        let key = if needs_normalization(&text) {
            text.nfc().collect()
        } else {
            text
        };
        if !seen.insert(key) {
            return Err(Error::InvalidChoice("option texts must be distinct"));
        }
    }
    Ok(())
}

pub(crate) fn check_catalog(
    options: &[(&str, &str)],
    fallback: Option<(&str, &str)>,
) -> Result<(), Error> {
    if options.is_empty() {
        return Err(Error::InvalidChoice("provide a nonempty catalog"));
    }
    let candidates = options.iter().copied().chain(fallback);
    let mut labels = HashSet::with_capacity(options.len() + usize::from(fallback.is_some()));
    let mut ambiguous = Vec::new();
    for (label, description) in candidates.clone() {
        if label.trim().is_empty() || !labels.insert(label) {
            return Err(Error::InvalidChoice(
                "labels must be nonblank, unique and distinct from the fallback",
            ));
        }
        if needs_render_check(label) {
            ambiguous.push((label, description));
        }
    }
    if ambiguous.is_empty() {
        return Ok(());
    }
    let render = |(label, description): (&str, &str)| {
        if description.is_empty() {
            label.to_owned()
        } else {
            format!("{label}: {description}")
        }
    };
    // In "label: description", a simple label survives NFC unchanged up to
    // the first separator. Each ambiguous label can therefore match at most
    // one simple label. Skip narrowing when that could include every option.
    if ambiguous.len() >= labels.len().div_ceil(2) {
        drop(ambiguous);
        drop(labels);
        return check_option_texts(candidates.map(render));
    }
    let mut peers = HashSet::new();
    for &(label, _) in &ambiguous {
        let prefix = label.split_once(": ").map_or(label, |(first, _)| first);
        let prefix = prefix.nfc().collect::<String>();
        if let Some(&peer) = labels.get(prefix.as_str())
            && !needs_render_check(peer)
        {
            peers.insert(peer);
        }
    }
    if !peers.is_empty() {
        ambiguous.extend(candidates.filter(|(label, _)| peers.contains(*label)));
    }
    check_option_texts(ambiguous.into_iter().map(render))
}

impl ChoicePolicy {
    pub fn prepare(
        &self,
        instructions: &str,
        options: &[(&str, &str)],
    ) -> Result<PreparedChoice, Error> {
        if self.group_size == 0 {
            return Err(Error::InvalidChoice("group size must be positive"));
        }
        if !probability(self.min_confidence) || !probability(self.min_margin) {
            return Err(Error::InvalidChoice("thresholds must be in [0, 1]"));
        }
        check_catalog(
            options,
            Some((&self.fallback_label, &self.fallback_description)),
        )?;
        let mut sorted;
        let options = if self.canonical_order && !options.is_sorted_by_key(|pair| pair.0) {
            sorted = options.to_vec();
            sorted.sort_unstable_by_key(|pair| pair.0);
            &sorted[..]
        } else {
            options
        };
        fn build<'a>(
            instructions: &str,
            order: impl Iterator<Item = (&'a str, &'a str)>,
        ) -> Result<QuestionSet, LayaError> {
            QuestionSet::new().with(ID, Question::choice(instructions, order)?)
        }
        let fallback = (
            self.fallback_label.as_str(),
            self.fallback_description.as_str(),
        );
        let groups = options.len().div_ceil(self.group_size);
        let mut first = Vec::with_capacity(groups);
        let mut reversed = Vec::with_capacity(if self.verify_order { groups } else { 0 });
        for group in options.chunks(self.group_size) {
            first.push(build(
                instructions,
                group.iter().copied().chain([fallback]),
            )?);
            if self.verify_order {
                // For a singleton the only other presentation swaps it with the fallback.
                reversed.push(if let [only] = group {
                    build(instructions, [fallback, *only].into_iter())?
                } else {
                    build(instructions, group.iter().rev().copied().chain([fallback]))?
                });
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
        let Some(answer) = result.get(ID).filter(|_| result.ids() == [ID]) else {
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
        if confidence < self.policy.min_confidence || abstains(answer) {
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
