//! Validate each row before returning results or projecting a JSON schema.
//! A batch is all-or-nothing so callers cannot associate a result with the wrong state.

use laya::{ChoiceAnswer, PythonJson, StateUsage, answers_to_json, questions_from_json_schema};
use serde_json::{Map, Value};

use crate::{
    Answer, BatchOptions, Engine, Error, LongOptions, MinConfidence, PredictOptions, Prediction,
    Question, QuestionSet,
};

#[cfg(test)]
mod tests;

// Model outputs are independently rounded to four decimal places.
const ROUNDING: f64 = 0.00005;

pub(crate) fn probability(value: f64) -> bool {
    (0.0..=1.0).contains(&value)
}

pub(crate) fn truncated(usage: &StateUsage) -> bool {
    usage.truncated
        || usage.state_tokens_dropped != 0
        || !usage.truncated_questions.is_empty()
        || !usage.options.is_empty()
}

fn distribution(scores: impl ExactSizeIterator<Item = f64>) -> Option<(f64, f64)> {
    let size = scores.len();
    let (mut best, mut second, mut total) = (0.0_f64, 0.0_f64, 0.0_f64);
    for score in scores {
        if !probability(score) {
            return None;
        }
        total += score;
        if score > best {
            second = best;
            best = score;
        } else {
            second = second.max(score);
        }
    }
    ((total - 1.0).abs() <= size as f64 * ROUNDING + 1e-8).then_some((best, second))
}

fn valid_confidence(answer: &Answer) -> bool {
    probability(answer.confidence())
        && probability(answer.answer_confidence())
        && probability(answer.action().act_probability)
        && answer.abstention_threshold().is_none_or(probability)
}

pub(crate) fn abstains(answer: &Answer) -> bool {
    answer.low_confidence()
        || answer
            .abstention()
            .is_some_and(|gate| gate != laya::confidence::GATE_PASSED)
        || answer
            .abstention_threshold()
            .is_some_and(|minimum| answer.answer_confidence() < minimum)
}

fn level_matches(level: &Value, legend: &Value) -> bool {
    // Laya renders structured scale levels to text before returning the legend.
    if level.is_string() {
        level == legend
    } else {
        legend
            .as_str()
            .is_some_and(|text| text == PythonJson::criterion(level))
    }
}

pub(crate) fn checked_choice<'a>(
    question: &Question,
    answer: &'a Answer,
) -> Option<(&'a ChoiceAnswer, f64, f64)> {
    let choice = answer.as_choice()?;
    let scores = &choice.probabilities;
    if !valid_confidence(answer)
        || !question
            .as_choice()?
            .labels()
            .eq(scores.keys().map(String::as_str))
    {
        return None;
    }
    let (best, second) = distribution(scores.values().copied())?;
    (scores.get(&choice.choice) == Some(&best)).then_some((choice, best, second))
}

fn valid_answer(question: &Question, answer: &Answer) -> bool {
    match (question, answer) {
        (Question::Choice(_), _) => checked_choice(question, answer).is_some(),
        (Question::Noul(_), Answer::Noul(n)) => {
            valid_confidence(answer) && probability(n.probability)
        }
        (Question::Score(q), Answer::Score(s)) => {
            let n = q.levels().len();
            if !valid_confidence(answer)
                || s.probabilities.len() != n
                || s.legend.len() != n
                || !q
                    .levels()
                    .iter()
                    .zip(&s.legend)
                    .all(|(level, legend)| level_matches(level, legend))
                || !(0.0..=(n - 1) as f64).contains(&s.score)
                || distribution(s.probabilities.iter().copied()).is_none()
            {
                return false;
            }
            let expected: f64 = s
                .probabilities
                .iter()
                .enumerate()
                .map(|(i, p)| i as f64 * p)
                .sum();
            // Each weight contributes its index times the rounding error. The mean is rounded too.
            (expected - s.score).abs() <= ROUNDING * (1.0 + n as f64 * (n - 1) as f64 / 2.0) + 1e-8
        }
        _ => false,
    }
}

fn validate(result: &Prediction, questions: &QuestionSet) -> Result<(), Error> {
    if !questions.ids().eq(result.ids().iter().map(String::as_str)) {
        return Err(Error::InvalidOutput);
    }
    // An empty question set produces a zero-usage result without state diagnostics.
    if questions.is_empty() {
        return Ok(());
    }
    if truncated(result.state_usage().ok_or(Error::InvalidOutput)?)
        || result
            .scan_usage()
            .is_some_and(|u| u.truncated_windows != 0)
    {
        return Err(Error::Truncated);
    }
    for (id, question) in questions.iter() {
        if !result.get(id).is_some_and(|a| valid_answer(question, a)) {
            return Err(Error::InvalidOutput);
        }
    }
    Ok(())
}

fn project(
    result: &Prediction,
    schema: &Value,
    gate: Option<&MinConfidence>,
) -> Result<Map<String, Value>, Error> {
    let mut values = answers_to_json(result, schema)?;
    if values.len() != result.len() {
        return Err(Error::InvalidOutput);
    }
    // End hooks run after the predictor sets its flags and can replace an
    // answer. Apply the caller's threshold to the actual value being projected.
    for (id, value) in &mut values {
        let answer = result.get(id).ok_or(Error::InvalidOutput)?;
        let minimum = match gate {
            Some(MinConfidence::Scalar(minimum)) => Some(minimum),
            Some(MinConfidence::Map(map)) => answer
                .option_bucket()
                .and_then(|key| map.get(&key))
                .or_else(|| map.get(laya::confidence::DEFAULT_BUCKET_KEY)),
            None => None,
        };
        if abstains(answer) || minimum.is_some_and(|&min| answer.answer_confidence() < min) {
            *value = Value::Null;
        }
    }
    Ok(values)
}

impl Engine {
    /// Return one typed answer per question in declaration order.
    /// Rejects truncated state or collapsed options instead of scoring a partial request.
    pub fn predict(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
    ) -> Result<Prediction, Error> {
        self.predict_with_options(state, questions, &PredictOptions::default())
    }

    /// Like [`Self::predict`] with optional language calibration, confidence gates and hooks.
    /// A gated answer retains its scores. Check [`Answer::low_confidence`] before using it.
    pub fn predict_with_options(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<Prediction, Error> {
        let result = self.0.predict_with_options(state, questions, options)?;
        validate(&result, questions)?;
        Ok(result)
    }

    /// Score states in input order, even when grouped by length for efficiency.
    /// Set `BatchOptions::batch_size(1)` for single-state INT8 quantization ranges.
    pub fn predict_batch(
        &self,
        states: &[Value],
        questions: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<Prediction>, Error> {
        let results = self.0.predict_batch(states, questions, options)?;
        if results.len() != states.len() {
            return Err(Error::InvalidOutput);
        }
        for result in &results {
            validate(result, questions)?;
        }
        Ok(results)
    }

    /// Scan a long state with overlapping windows. Each answer's confidence applies to
    /// its own winning window, whose token offsets are available via [`Answer::window`].
    pub fn predict_long(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        options: &LongOptions,
    ) -> Result<Prediction, Error> {
        let result = self.0.predict_long(state, questions, options)?;
        validate(&result, questions)?;
        Ok(result)
    }

    /// Project a flat object schema of enums, bounded integers and booleans.
    pub fn decide(
        &self,
        state: impl Into<Value>,
        schema: &Value,
    ) -> Result<Map<String, Value>, Error> {
        self.decide_with_options(state, schema, &PredictOptions::default())
    }

    /// Return a JSON null for each field that fails the configured confidence gate.
    pub fn decide_with_options(
        &self,
        state: impl Into<Value>,
        schema: &Value,
        options: &PredictOptions,
    ) -> Result<Map<String, Value>, Error> {
        let questions = questions_from_json_schema(schema)?;
        project(
            &self.predict_with_options(state, &questions, options)?,
            schema,
            options.min_confidence.as_ref(),
        )
    }

    /// Apply the same schema and confidence gate to a batch, preserving state order.
    pub fn decide_batch(
        &self,
        states: &[Value],
        schema: &Value,
        options: &BatchOptions,
    ) -> Result<Vec<Map<String, Value>>, Error> {
        let questions = questions_from_json_schema(schema)?;
        self.predict_batch(states, &questions, options)?
            .iter()
            .map(|result| project(result, schema, options.min_confidence.as_ref()))
            .collect()
    }
}
