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
        let answer = result.get(id).ok_or(Error::InvalidOutput)?;
        if !valid_answer(question, answer) {
            return Err(Error::InvalidOutput);
        }
        // A cached or single-pass document cannot cite a previous scan.
        if let Some(window) = answer.window()
            && !result.scan_usage().is_some_and(|scan| {
                scan.windows > 1 && window.count == scan.windows && window.index < scan.windows
            })
        {
            return Err(Error::InvalidOutput);
        }
    }
    Ok(())
}

fn single_batch_options(options: &PredictOptions) -> BatchOptions {
    let mut batch = BatchOptions::new().hooks(options.hooks.clone());
    batch.lang.clone_from(&options.lang);
    batch.min_confidence.clone_from(&options.min_confidence);
    batch.max_len = options.max_len;
    batch.head_max_len = options.head_max_len;
    batch
}

fn threshold(answer: &Answer, gate: &MinConfidence) -> f64 {
    match gate {
        MinConfidence::Scalar(minimum) => *minimum,
        MinConfidence::Map(map) => answer
            .option_bucket()
            .and_then(|key| map.get(&key))
            .or_else(|| map.get(laya::confidence::DEFAULT_BUCKET_KEY))
            .copied()
            .unwrap_or(0.0),
    }
}

// End hooks can replace a gated result with one from another call. Typed
// answers carry the verdict themselves. Reject stale flags rather than
// rebuilding the immutable row and losing its usage and scan diagnostics.
fn validate_gates(result: &Prediction, gate: Option<&MinConfidence>) -> Result<(), Error> {
    for (_, answer) in result.iter() {
        let minimum = gate.map(|gate| threshold(answer, gate));
        let low = minimum.is_some_and(|min| answer.answer_confidence() < min);
        let verdict = minimum.map(|_| {
            if low {
                laya::confidence::GATE_ABSTAINED
            } else {
                laya::confidence::GATE_PASSED
            }
        });
        if answer.abstention_threshold() != minimum
            || answer.low_confidence() != low
            || answer.abstention() != verdict
        {
            return Err(Error::InvalidOutput);
        }
    }
    Ok(())
}

fn checked_scan_count(rows: &[Prediction], questions: &QuestionSet) -> Result<usize, Error> {
    if rows.is_empty() {
        return Err(Error::InvalidOutput);
    }
    // The aggregate keeps the winning answers and combines any available
    // usage. Missing diagnostics or stale gates on another row disappear.
    if rows.len() > 1 {
        for row in rows {
            validate(row, questions)?;
            validate_gates(row, None)?;
        }
    }
    Ok(rows.len())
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
        if abstains(answer)
            || gate.is_some_and(|g| answer.answer_confidence() < threshold(answer, g))
        {
            *value = Value::Null;
        }
    }
    Ok(values)
}

impl Engine {
    // Schema calls project their own final verdict. Both paths must enforce
    // the same shape, order and truncation checks before handling gates.
    fn validated_row(
        &self,
        state: Value,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<Prediction, Error> {
        // Without substitution hooks the engine consumes the owned state
        // directly. Its borrowed batch API would first copy the whole value.
        if options.hooks.is_empty() {
            let row = self.0.predict_with_options(state, questions, options)?;
            validate(&row, questions)?;
            return Ok(row);
        }
        // Laya's single-state API keeps only the first post-hook row.
        // Check the complete response before associating it with this state.
        self.validated_batch(&[state], questions, &single_batch_options(options))?
            .pop()
            .ok_or(Error::InvalidOutput)
    }

    fn validated_batch(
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
            // Even a well-formed document aggregate cannot identify a source
            // window for a call that never scanned this state.
            if result.scan_usage().is_some() {
                return Err(Error::InvalidOutput);
            }
            validate(result, questions)?;
        }
        Ok(results)
    }

    fn independent_rows(
        &self,
        state: Value,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> impl Iterator<Item = Result<Prediction, Error>> {
        // Laya gives each hook its own copy of the borrowed batch. Reuse
        // the pristine input and call options across isolated questions.
        let states = [state];
        let batch = single_batch_options(options);
        questions.iter().map(move |(id, question)| {
            let single = QuestionSet::new().with(id, question.clone())?;
            self.validated_batch(&states, &single, &batch)?
                .pop()
                .ok_or(Error::InvalidOutput)
        })
    }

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
    /// Hooks must return exactly one row with this call's gate metadata.
    /// Missing or extra rows and stale gates produce [`Error::InvalidOutput`].
    pub fn predict_with_options(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<Prediction, Error> {
        let result = self.validated_row(state.into(), questions, options)?;
        validate_gates(&result, options.min_confidence.as_ref())?;
        Ok(result)
    }

    /// Score each question alone against the same state, in declaration order.
    ///
    /// Dynamic INT8 graphs share an activation range across rows in a forward pass.
    /// This method uses a separate pass for each question, so unrelated questions
    /// and their padding cannot change that range. Each returned prediction has
    /// one answer and its own usage diagnostics.
    ///
    /// Each question gets the same hooks and confidence gates as a separate
    /// [`Self::predict_with_options`] call. A failure stops the sequence and returns no
    /// partial predictions. An empty set makes no calls.
    pub fn predict_independent(
        &self,
        state: impl Into<Value>,
        questions: &QuestionSet,
        options: &PredictOptions,
    ) -> Result<Vec<Prediction>, Error> {
        self.independent_rows(state.into(), questions, options)
            .map(|row| {
                let row = row?;
                validate_gates(&row, options.min_confidence.as_ref())?;
                Ok(row)
            })
            .collect()
    }

    /// Score states in input order, even when grouped by length for efficiency.
    /// Set `BatchOptions::batch_size(1)` for single-state INT8 quantization ranges.
    pub fn predict_batch(
        &self,
        states: &[Value],
        questions: &QuestionSet,
        options: &BatchOptions,
    ) -> Result<Vec<Prediction>, Error> {
        let results = self.validated_batch(states, questions, options)?;
        for result in &results {
            validate_gates(result, options.min_confidence.as_ref())?;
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
        let result = if options.hooks.is_empty() {
            self.0.predict_long(state, questions, options)?
        } else {
            // For a single window Laya keeps only the first row after end
            // hooks. Observe the count before that projection so an unrelated
            // cached row cannot silently displace the document's prediction.
            let rows = std::sync::Arc::new(std::sync::OnceLock::new());
            let observed = rows.clone();
            let mut checked = options.clone();
            checked.hooks = checked.hooks.on_predict_end(move |ctx| {
                if ctx.error.is_none() {
                    let results = ctx.results.as_deref().unwrap_or_default();
                    let _ = observed.set(checked_scan_count(results, &ctx.questions));
                }
                Ok(())
            });
            let output = self.0.predict_long(state, questions, &checked);
            let count = match rows.get() {
                Some(Ok(count)) => *count,
                Some(Err(Error::Truncated)) => return Err(Error::Truncated),
                Some(Err(_)) => return Err(Error::InvalidOutput),
                None => 0,
            };
            let result = output?;
            // A cached document has one answer and zero scanned windows.
            let scan = result.scan_usage().ok_or(Error::InvalidOutput)?;
            if count != scan.windows.max(1) {
                return Err(Error::InvalidOutput);
            }
            result
        };
        validate(&result, questions)?;
        validate_gates(&result, None)?;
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
            &self.validated_row(state.into(), &questions, options)?,
            schema,
            options.min_confidence.as_ref(),
        )
    }

    /// Project a schema with one independent model pass per field.
    /// Uses the same isolation as [`Self::predict_independent`] and the same
    /// null-on-abstention policy as [`Self::decide_with_options`].
    pub fn decide_independent(
        &self,
        state: impl Into<Value>,
        schema: &Value,
        options: &PredictOptions,
    ) -> Result<Map<String, Value>, Error> {
        let questions = questions_from_json_schema(schema)?;
        // answers_to_json parses the entire schema on each call. Combine
        // only the validated answers for projection, never for inference.
        let mut answers = std::collections::HashMap::with_capacity(questions.len());
        for row in self.independent_rows(state.into(), &questions, options) {
            let row = row?;
            let (id, answer) = row.iter().next().ok_or(Error::InvalidOutput)?;
            answers.insert(id.to_owned(), answer.clone());
        }
        let ids = questions.ids().map(str::to_owned).collect();
        let combined = Prediction::new("", ids, answers, laya::Usage::default());
        project(&combined, schema, options.min_confidence.as_ref())
    }

    /// Apply the same schema and confidence gate to a batch, preserving state order.
    pub fn decide_batch(
        &self,
        states: &[Value],
        schema: &Value,
        options: &BatchOptions,
    ) -> Result<Vec<Map<String, Value>>, Error> {
        let questions = questions_from_json_schema(schema)?;
        self.validated_batch(states, &questions, options)?
            .iter()
            .map(|result| project(result, schema, options.min_confidence.as_ref()))
            .collect()
    }
}
