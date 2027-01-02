//! Bounded typed inference. Keep option and question order on the wire, and
//! associate batch output with the original index even when two models run.

use super::{Frame, Session, error_code, valid_language};
use laya::{CallHooks, HookError};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};
use veya_core::{
    Answer, BatchOptions, Error, LongOptions, MinConfidence, PredictOptions, Prediction, Question,
    QuestionSet,
};

#[cfg(test)]
#[path = "predict_tests.rs"]
mod tests;

const INVALID: &str = "invalid_request";
const MAX_QUESTIONS: usize = 32;
const MAX_STATES: usize = 16;
const MAX_BATCH_ANSWERS: usize = 64;
const MAX_SCAN_ANSWERS: usize = 128;

// Omission uses the default. Reject explicit null instead of silently
// disabling a gate or a caller-supplied scan limit.
pub(super) fn present<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    input: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(input).map(Some)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NoulLabels {
    #[serde(rename = "false")]
    negative: String,
    #[serde(rename = "true")]
    positive: String,
}

// Derived structs and tagged enum variants also accept positional arrays.
// Require names without going through Value, which would lose duplicate keys.
fn object<'de, T: Deserialize<'de>, D: Deserializer<'de>>(input: D) -> Result<T, D::Error> {
    struct Named<T>(std::marker::PhantomData<T>);
    impl<'de, T: Deserialize<'de>> serde::de::Visitor<'de> for Named<T> {
        type Value = T;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object with named fields")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(serde::de::value::MapAccessDeserializer::new(map))
        }
    }
    input.deserialize_map(Named(std::marker::PhantomData))
}

fn named_labels<'de, D: Deserializer<'de>>(input: D) -> Result<Option<NoulLabels>, D::Error> {
    object(input).map(Some)
}

#[derive(Deserialize)]
#[serde(transparent)]
pub(super) struct Field(#[serde(deserialize_with = "object")] QuestionSpec);

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum QuestionSpec {
    Choice {
        id: String,
        instructions: String,
        options: Vec<(String, String)>,
    },
    Score {
        id: String,
        instructions: String,
        levels: Vec<String>,
    },
    Noul {
        id: String,
        instructions: String,
        #[serde(default, deserialize_with = "present")]
        if_false: Option<String>,
        #[serde(default, deserialize_with = "present")]
        if_true: Option<String>,
        #[serde(default, deserialize_with = "named_labels")]
        labels: Option<NoulLabels>,
    },
}

fn label(text: &str) -> bool {
    text.len() <= 512 && !text.trim().is_empty() && !text.chars().any(char::is_control)
}

fn questions(fields: Vec<Field>) -> Result<QuestionSet, &'static str> {
    if !(1..=MAX_QUESTIONS).contains(&fields.len()) {
        return Err(INVALID);
    }
    let mut questions = QuestionSet::new();
    for Field(field) in fields {
        let (id, question) = match field {
            QuestionSpec::Choice {
                id,
                instructions,
                options,
            } => {
                if !(1..=32).contains(&options.len()) || options.iter().any(|(key, _)| !label(key))
                {
                    return Err(INVALID);
                }
                (
                    id,
                    Question::choice(instructions, options).map_err(|_| INVALID)?,
                )
            }
            QuestionSpec::Score {
                id,
                instructions,
                levels,
            } => {
                if !(1..=10).contains(&levels.len()) {
                    return Err(INVALID);
                }
                (
                    id,
                    Question::score(instructions, levels).map_err(|_| INVALID)?,
                )
            }
            QuestionSpec::Noul {
                id,
                instructions,
                if_false,
                if_true,
                labels,
            } => {
                let mut question = Question::noul(instructions, if_false, if_true);
                if let Some(NoulLabels { negative, positive }) = labels {
                    if !label(&negative) || !label(&positive) || negative.trim() == positive.trim()
                    {
                        return Err(INVALID);
                    }
                    question = question.with_noul_labels(negative.trim(), positive.trim());
                }
                (id, question)
            }
        };
        if !label(&id) {
            return Err(INVALID);
        }
        questions.insert(id, question).map_err(|_| INVALID)?;
    }
    Ok(questions)
}

enum Job {
    Single(String, PredictOptions),
    Batch(Vec<String>, BatchOptions),
    Long(String, LongOptions),
}

struct Plan {
    id: u64,
    language: String,
    questions: QuestionSet,
    job: Job,
}

fn prepare(frame: Frame) -> Result<Plan, &'static str> {
    let (id, language, fields, job) = match frame {
        Frame::Predict {
            id,
            language,
            state,
            questions,
            min_confidence,
        } => {
            let mut options = PredictOptions::new();
            if let Some(value) = min_confidence {
                options =
                    options.min_confidence(MinConfidence::scalar(value).map_err(|_| INVALID)?);
            }
            (id, language, questions, Job::Single(state, options))
        }
        Frame::PredictBatch {
            id,
            language,
            states,
            questions,
            min_confidence,
            batch_size,
        } => {
            if !(1..=MAX_STATES).contains(&states.len())
                || !(1..=MAX_STATES).contains(&batch_size)
                || states.len() * questions.len() > MAX_BATCH_ANSWERS
            {
                return Err(INVALID);
            }
            let mut options = BatchOptions::new().batch_size(batch_size);
            if let Some(value) = min_confidence {
                options =
                    options.min_confidence(MinConfidence::scalar(value).map_err(|_| INVALID)?);
            }
            (id, language, questions, Job::Batch(states, options))
        }
        Frame::PredictLong {
            id,
            language,
            state,
            questions,
            batch_size,
            window,
            stride,
        } => {
            if !(1..=MAX_STATES).contains(&batch_size)
                || window.is_some_and(|size| !(32..=4096).contains(&size))
                || stride.is_some_and(|step| !(16..=window.unwrap_or(0)).contains(&step))
            {
                return Err(INVALID);
            }
            // The engine can shrink the requested window to fit the actual question
            // head. Bound the resulting work after tokenization, before inference.
            let hooks = CallHooks::new()
                .hooks_raise(true)
                .on_predict_start(|context| {
                    if context.states.len() * context.questions.len() > MAX_SCAN_ANSWERS {
                        return Err(HookError::new("scan budget exceeded"));
                    }
                    Ok(())
                });
            let mut options = LongOptions::new().batch_size(batch_size).hooks(hooks);
            if let Some(size) = window {
                options = options.window(size);
            }
            if let Some(step) = stride {
                options = options.stride(step);
            }
            (id, language, questions, Job::Long(state, options))
        }
        Frame::Select(_) | Frame::Decide(_) | Frame::Clear { .. } => return Err(INVALID),
    };
    if !valid_language(&language) {
        return Err(INVALID);
    }
    Ok(Plan {
        id,
        language,
        questions: questions(fields)?,
        job,
    })
}

fn row(model: &str, result: &Prediction, scan: bool) -> Value {
    let mut answers = Map::new();
    for (id, answer) in result.iter() {
        let mut fields = match answer {
            Answer::Choice(choice) => {
                let probabilities: Map<_, _> = choice
                    .probabilities
                    .iter()
                    .map(|(key, score)| (key.clone(), Value::from(*score)))
                    .collect();
                let mut fields = json!({"type":"choice", "choice":choice.choice});
                fields["probabilities"] = Value::Object(probabilities);
                fields
            }
            Answer::Score(score) => json!({
                "type":"score", "score":score.score, "probabilities":score.probabilities
            }),
            Answer::Noul(noul) => json!({"type":"noul", "probability":noul.probability}),
        };
        fields["confidence"] = answer.confidence().into();
        fields["answer_confidence"] = answer.answer_confidence().into();
        fields["act_probability"] = answer.action().act_probability.into();
        fields["low_confidence"] = answer.low_confidence().into();
        if scan {
            fields["window"] = answer.window().map_or(Value::Null, |window| {
                json!({
                    "index":window.index, "token_start":window.token_start,
                    "token_end":window.token_end, "count":window.count
                })
            });
        }
        answers.insert(id.to_owned(), fields);
    }
    // Move finished JSON subtrees into their envelopes. Passing them back
    // through json! would serialize every label and probability again.
    let mut row = json!({"model":model, "input_tokens":result.usage().input_tokens});
    row["answers"] = Value::Object(answers);
    row
}

#[derive(Default)]
struct BatchGroup {
    indices: Vec<usize>,
    inputs: Vec<Value>,
    copies: Vec<(usize, usize)>,
}

impl BatchGroup {
    fn push(&mut self, index: usize, state: String, options: &BatchOptions) {
        // Each group shares a model, question set and gate, with no hooks.
        // Removing a state from a larger INT8 batch could change other scores.
        let input = Value::String(state);
        if options.batch_size == Some(1)
            && let Some(slot) = self.inputs.iter().position(|other| *other == input)
        {
            self.copies.push((index, self.indices[slot]));
        } else {
            self.indices.push(index);
            self.inputs.push(input);
        }
    }
}

pub(super) fn run(session: &Session, frame: Frame) -> Result<Value, &'static str> {
    let Plan {
        id,
        language,
        questions,
        job,
    } = prepare(frame)?;
    let models = session.models()?;
    let mut response = match job {
        Job::Single(state, options) => {
            let (model, engine) = models.model(&state, &language);
            let result = engine
                .predict_with_options(state, &questions, &options)
                .map_err(error_code)?;
            row(model, &result, false)
        }
        Job::Batch(states, options) => {
            let mut rows = vec![Value::Null; states.len()];
            let (mut english, mut multilingual) = (BatchGroup::default(), BatchGroup::default());
            for (index, state) in states.into_iter().enumerate() {
                let group = match models.model(&state, &language).0 {
                    "english" => &mut english,
                    _ => &mut multilingual,
                };
                group.push(index, state, &options);
            }
            for (model, engine, group) in [
                ("english", Some(&models.english), english),
                ("multilingual", models.multilingual.as_ref(), multilingual),
            ] {
                if group.inputs.is_empty() {
                    continue;
                }
                let results = engine
                    .ok_or("inference_failed")?
                    .predict_batch(&group.inputs, &questions, &options)
                    .map_err(error_code)?;
                for (index, result) in group.indices.into_iter().zip(results) {
                    rows[index] = row(model, &result, false);
                }
                for (index, source) in group.copies {
                    rows[index] = rows[source].clone();
                }
            }
            Value::Object(Map::from_iter([("rows".into(), Value::Array(rows))]))
        }
        Job::Long(state, options) => {
            let (model, engine) = models.model(&state, &language);
            let result = engine
                .predict_long(state, &questions, &options)
                .map_err(|error| {
                    // The worker installs only the scan budget hook.
                    if let Error::Inference(source) = &error
                        && matches!(source.downcast_ref(), Some(laya::LayaError::HookFailed(_)))
                    {
                        return INVALID;
                    }
                    error_code(error)
                })?;
            row(model, &result, true)
        }
    };
    response["id"] = id.into();
    Ok(response)
}
