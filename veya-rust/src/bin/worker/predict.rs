//! Bounded typed inference. Keep option and question order on the wire, and
//! associate batch output with the original index even when two models run.

use super::{MAX_ID, Session, automatic, error_code, valid_language};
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

// A derived struct also accepts a positional JSON array. Require explicit
// outcome names so swapping the order cannot invert a Boolean decision.
fn named_labels<'de, D: Deserializer<'de>>(input: D) -> Result<Option<NoulLabels>, D::Error> {
    struct Named;
    impl<'de> serde::de::Visitor<'de> for Named {
        type Value = NoulLabels;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an object with false and true labels")
        }

        fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<NoulLabels, A::Error> {
            NoulLabels::deserialize(serde::de::value::MapAccessDeserializer::new(map))
        }
    }
    input.deserialize_map(Named).map(Some)
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Field {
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
    for field in fields {
        let (id, question) = match field {
            Field::Choice {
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
            Field::Score {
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
            Field::Noul {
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

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Predict {
        id: u64,
        state: String,
        questions: Vec<Field>,
        #[serde(default = "automatic")]
        language: String,
        #[serde(default, deserialize_with = "present")]
        min_confidence: Option<f64>,
    },
    PredictBatch {
        id: u64,
        states: Vec<String>,
        questions: Vec<Field>,
        #[serde(default = "automatic")]
        language: String,
        #[serde(default, deserialize_with = "present")]
        min_confidence: Option<f64>,
        #[serde(default = "one")]
        batch_size: usize,
    },
    PredictLong {
        id: u64,
        state: String,
        questions: Vec<Field>,
        #[serde(default = "automatic")]
        language: String,
        #[serde(default = "one")]
        batch_size: usize,
        #[serde(default, deserialize_with = "present")]
        window: Option<usize>,
        #[serde(default, deserialize_with = "present")]
        stride: Option<usize>,
    },
}

fn one() -> usize {
    1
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

fn prepare(line: &[u8]) -> Result<Plan, &'static str> {
    let (id, language, fields, job) = match serde_json::from_slice(line).map_err(|_| INVALID)? {
        Request::Predict {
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
        Request::PredictBatch {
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
        Request::PredictLong {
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
    };
    if !(1..=MAX_ID).contains(&id) || !valid_language(&language) {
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
                json!({"type":"choice", "choice":choice.choice, "probabilities":probabilities})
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
    json!({"model":model, "input_tokens":result.usage().input_tokens, "answers":answers})
}

pub(super) fn run(session: &Session, line: &[u8]) -> Result<Value, &'static str> {
    let Plan {
        id,
        language,
        questions,
        job,
    } = prepare(line)?;
    let mut response = match job {
        Job::Single(state, options) => {
            let (model, engine) = session.model(&state, &language);
            let result = engine
                .predict_with_options(state, &questions, &options)
                .map_err(error_code)?;
            row(model, &result, false)
        }
        Job::Batch(states, options) => {
            let mut rows = vec![Value::Null; states.len()];
            let (mut english, mut multilingual) = (Vec::new(), Vec::new());
            for (index, state) in states.into_iter().enumerate() {
                let group = match session.model(&state, &language).0 {
                    "english" => &mut english,
                    _ => &mut multilingual,
                };
                group.push((index, Value::String(state)));
            }
            for (model, engine, group) in [
                ("english", Some(&session.english), english),
                ("multilingual", session.multilingual.as_ref(), multilingual),
            ] {
                if group.is_empty() {
                    continue;
                }
                let (indices, inputs): (Vec<_>, Vec<_>) = group.into_iter().unzip();
                let results = engine
                    .ok_or("inference_failed")?
                    .predict_batch(&inputs, &questions, &options)
                    .map_err(error_code)?;
                for (index, result) in indices.into_iter().zip(results) {
                    rows[index] = row(model, &result, false);
                }
            }
            json!({"rows":rows})
        }
        Job::Long(state, options) => {
            let (model, engine) = session.model(&state, &language);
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
