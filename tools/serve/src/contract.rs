use super::{FAILED, INVALID, Status};
use serde_json::{Map, Value, json};
use veya_worker_io::mapping;

pub fn prepare(route: &str, mut body: Value, multilingual: bool) -> Result<Value, Status> {
    let op = match route {
        "/v1/systemone" | "/predict" => "predict",
        "/v1/systemone/batch" | "/predict_batch" | "/predict/batch" => "predict_batch",
        "/predict_long" | "/predict/long" => "predict_long",
        "/decide" => "decide",
        "/select" => "select",
        "/clear" => "clear",
        _ => return Err((404, "unknown route")),
    };
    let fields = body.as_object_mut().ok_or(INVALID)?;
    if fields.contains_key("id") || fields.get("op").is_some_and(|v| v != op) {
        return Err(INVALID);
    }
    fields.insert("op".into(), op.into());
    if route.starts_with("/v1/") {
        if !fields.contains_key("questions")
            || !fields.contains_key(if op == "predict" { "state" } else { "states" })
        {
            return Err((400, "missing state or questions"));
        }
        if let Some(model) = fields.get("model").and_then(Value::as_str)
            && matches!(model, "jev-1" | "convaiinnovations/laya")
        {
            fields.remove("model");
        }
    }
    mapping::normalize(&mut body, multilingual).map_err(|_| INVALID)?;
    Ok(body)
}

// Retain only the question catalog and batch length for Jev projection.
// In particular, a batch never needs a second copy of every state string.
pub enum Projection {
    Native,
    Single(Vec<Value>),
    Batch(Vec<Value>, usize),
}

impl Projection {
    pub fn new(route: &str, request: &Value) -> Result<Self, Status> {
        let questions = || request["questions"].as_array().cloned().ok_or(INVALID);
        match route {
            "/v1/systemone" => Ok(Self::Single(questions()?)),
            "/v1/systemone/batch" => Ok(Self::Batch(
                questions()?,
                request["states"].as_array().ok_or(INVALID)?.len(),
            )),
            _ => Ok(Self::Native),
        }
    }

    pub fn output(&self, mut reply: Value, strict: bool) -> Result<Value, Status> {
        match self {
            Self::Native => Ok(reply),
            Self::Single(questions) => project(questions, reply, strict),
            Self::Batch(questions, expected) => {
                let rows = reply
                    .get_mut("rows")
                    .and_then(Value::as_array_mut)
                    .ok_or(FAILED)?;
                if rows.len() != *expected {
                    return Err(FAILED);
                }
                let mut total = 0u64;
                for row in rows {
                    total = total
                        .checked_add(row["input_tokens"].as_u64().ok_or(FAILED)?)
                        .ok_or(FAILED)?;
                    *row = project(questions, row.take(), strict)?;
                }
                let mut result =
                    json!({"results":null, "total_usage":{"input_tokens":total,"output_tokens":0}});
                result["results"] = reply["rows"].take();
                Ok(result)
            }
        }
    }
}

fn probability(value: &Value) -> Result<f64, Status> {
    value
        .as_f64()
        .filter(|number| (0.0..=1.0).contains(number))
        .ok_or(FAILED)
}

fn project(questions: &[Value], mut row: Value, strict: bool) -> Result<Value, Status> {
    let tokens = row["input_tokens"].as_u64().ok_or(FAILED)?;
    let model = row["model"].as_str().ok_or(FAILED)?;
    if !matches!(model, "english" | "multilingual") {
        return Err(FAILED);
    }
    let mut out = json!({
        "model":"veya-rl-agent", "answers":null,
        "usage":{"input_tokens":tokens,"output_tokens":0}
    });
    if !strict {
        out["routing"] = json!({"model":model});
    }
    let received = row
        .get_mut("answers")
        .and_then(Value::as_object_mut)
        .ok_or(FAILED)?;
    if received.len() != questions.len() {
        return Err(FAILED);
    }
    let mut answers = Map::with_capacity(questions.len());
    for spec in questions {
        let id = spec["id"].as_str().ok_or(FAILED)?;
        let mut answer = received.get_mut(id).ok_or(FAILED)?.take();
        let kind = spec["type"].as_str().ok_or(FAILED)?;
        if answer["type"] != kind || !answer["low_confidence"].is_boolean() {
            return Err(FAILED);
        }
        for field in ["confidence", "answer_confidence", "act_probability"] {
            probability(&answer[field])?;
        }
        let mut result = match kind {
            "choice" => {
                let options = spec["options"].as_array().ok_or(FAILED)?;
                let scores = answer["probabilities"].as_object().ok_or(FAILED)?;
                let selected = answer["choice"].as_str().ok_or(FAILED)?;
                let best = probability(scores.get(selected).ok_or(FAILED)?)?;
                if scores.len() != options.len() {
                    return Err(FAILED);
                }
                for option in options {
                    let label = option[0].as_str().ok_or(FAILED)?;
                    if probability(scores.get(label).ok_or(FAILED)?)? > best {
                        return Err(FAILED);
                    }
                }
                let mut result =
                    json!({"type":kind,"choice":selected,"confidence":answer["confidence"]});
                result["probabilities"] = answer["probabilities"].take();
                result
            }
            "score" => {
                let levels = spec["levels"].as_array().ok_or(FAILED)?;
                let scores = answer["probabilities"].as_array().ok_or(FAILED)?;
                let score = answer["score"].as_f64().ok_or(FAILED)?;
                if levels.is_empty()
                    || scores.len() != levels.len()
                    || !(0.0..=(levels.len() - 1) as f64).contains(&score)
                {
                    return Err(FAILED);
                }
                let mut result =
                    json!({"type":kind,"score":answer["score"],"confidence":answer["confidence"]});
                result["probabilities"] = indexed(scores);
                result["legend"] = indexed(levels);
                result
            }
            "noul" => {
                probability(&answer["probability"])?;
                json!({"type":kind, "noul":answer["probability"]})
            }
            _ => return Err(FAILED),
        };
        let metric = if kind != "noul" {
            Some(concentration(
                &result["probabilities"],
                result["score"].as_f64(),
            )?)
        } else {
            None
        };
        if !strict {
            result["confidence"] = answer["confidence"].take();
            result["answer_confidence"] = answer["answer_confidence"].take();
            result["low_confidence"] = answer["low_confidence"].take();
            result["action"] = json!({"act_probability":answer["act_probability"]});
            if let Some(metric) = metric {
                result["x_jev_confidence"] = metric.into();
            }
        }
        answers.insert(id.into(), result);
    }
    out["answers"] = Value::Object(answers);
    Ok(out)
}

fn indexed(array: &[Value]) -> Value {
    Value::Object(
        array
            .iter()
            .enumerate()
            .map(|(i, value)| (i.to_string(), value.clone()))
            .collect(),
    )
}

// Jev's optional concentration metric is distinct from the worker's gate.
// Use normalized probabilities because the worker rounds each independently.
fn concentration(probabilities: &Value, score: Option<f64>) -> Result<f64, Status> {
    let values = probabilities.as_object().ok_or(FAILED)?;
    let count = values.len() as f64;
    let (mut mass, mut expected, mut peak, mut mode) = (0.0, 0.0, 0.0, 0);
    for (index, value) in values.values().enumerate() {
        let weight = probability(value)?;
        mass += weight;
        expected += weight * index as f64;
        if weight > peak {
            (peak, mode) = (weight, index);
        }
    }
    // Match the worker's rounding allowance for the mass and the weighted
    // sum of independently rounded level probabilities.
    const ROUNDING: f64 = 0.00005;
    if values.is_empty()
        || (mass - 1.0).abs() > ROUNDING * count + 1e-8
        || score.is_some_and(|level| {
            (expected - level).abs() > ROUNDING * (1.0 + count * (count - 1.0) / 2.0) + 1e-8
        })
    {
        return Err(FAILED);
    }
    if values.len() == 1 {
        return Ok(1.0);
    }
    let value = if score.is_some() {
        let center = (count - 1.) * 0.5;
        let uniform = (0..values.len())
            .map(|i| (i as f64 - center).abs())
            .sum::<f64>()
            / count;
        let mut distance = 0.0;
        for (index, value) in values.values().enumerate() {
            distance += probability(value)? * index.abs_diff(mode) as f64;
        }
        1.0 - distance / mass / uniform
    } else {
        (count * peak / mass - 1.) / (count - 1.)
    };
    Ok((value.clamp(0., 1.) * 10_000.).round_ties_even() / 10_000.)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_routes_transfer_the_payload_while_jev_keeps_projection_data() {
        for route in [
            "/predict",
            "/predict/batch",
            "/predict_long",
            "/select",
            "/decide",
            "/clear",
        ] {
            let request = json!({"state":"synthetic input"});
            let projection = Projection::new(route, &request).unwrap();
            assert!(matches!(projection, Projection::Native));
            let reply = json!({"model":"english","answers":{}});
            assert_eq!(projection.output(reply.clone(), false).unwrap(), reply);
        }
        let request = json!({"questions":[{"id":"urgent"}],"states":["one","two"]});
        let projection = Projection::new("/v1/systemone/batch", &request).unwrap();
        assert!(
            matches!(projection, Projection::Batch(questions, 2) if questions == request["questions"].as_array().unwrap().as_slice())
        );
        let request = json!({"questions":[{"id":"urgent"}],"state":"one"});
        let projection = Projection::new("/v1/systemone", &request).unwrap();
        assert!(
            matches!(projection, Projection::Single(questions) if questions == request["questions"].as_array().unwrap().as_slice())
        );
    }

    #[test]
    fn reserved_fields_cannot_replace_operation() {
        for payload in [json!({"id":1}), json!({"op":"clear"}), json!(null)] {
            assert!(prepare("/predict", payload, false).is_err());
        }
        assert!(prepare("/v1/systemone", json!({}), false).is_err());
        assert_eq!(
            prepare("/clear", json!({}), false).unwrap(),
            json!({"op":"clear"})
        );
    }

    #[test]
    fn projects_strict_batch_preserving_question_names_and_order() {
        let request = prepare(
            "/v1/systemone/batch",
            json!({
            "states":["one","two"],"questions":{
                "flag":{"type":"noul","instructions":"flag?"},
                "rating":{"type":"score","instructions":"how?","criteria":["low","high"]}
            }}),
            false,
        )
        .unwrap();
        let row = json!({"model":"english","input_tokens":12,"answers":{
            "flag":{"type":"noul","probability":0.3,"low_confidence":true,
                "confidence":0.7,"answer_confidence":0.7,"act_probability":1.0},
            "rating":{"type":"score","score":0.9,"confidence":0.5,"probabilities":[0.1,0.9],
                "low_confidence":false,"answer_confidence":0.9,"act_probability":1.0}
        }});
        let reply = json!({"rows":[row,row]});
        let projection = Projection::new("/v1/systemone/batch", &request).unwrap();
        let strict = projection.output(reply.clone(), true).unwrap();
        assert_eq!(
            strict["total_usage"],
            json!({"input_tokens":24,"output_tokens":0})
        );
        assert_eq!(
            strict["results"][0]["answers"]["flag"],
            json!({"type":"noul","noul":0.3})
        );
        assert_eq!(
            strict["results"][1]["answers"]["rating"]["legend"]["1"],
            "high"
        );
        assert!(strict["results"][0].get("routing").is_none());
        let rich = projection.output(reply, false).unwrap();
        assert_eq!(rich["results"][1]["routing"]["model"], "english");
        assert_eq!(
            rich["results"][0]["answers"]["rating"]["x_jev_confidence"],
            0.8
        );
    }

    #[test]
    fn projection_rejects_malformed_rows_instead_of_returning_null_or_partial_answers() {
        let request = json!({"states":["one","two"], "questions":[{"id":"flag","type":"noul"}]});
        let valid = json!({"model":"english","input_tokens":12,"answers":{
            "flag":{"type":"noul","probability":0.3,"low_confidence":true,
                "confidence":0.7,"answer_confidence":0.7,"act_probability":1.0}
        }});
        let single = Projection::new("/v1/systemone", &request).unwrap();
        let batch = Projection::new("/v1/systemone/batch", &request).unwrap();
        for strict in [false, true] {
            for path in [
                "/answers/flag/probability",
                "/answers/flag/confidence",
                "/answers/flag/low_confidence",
                "/answers/flag/act_probability",
                "/answers/flag/answer_confidence",
                "/model",
                "/input_tokens",
            ] {
                let mut broken = valid.clone();
                broken.pointer_mut(path).unwrap().take();
                assert_eq!(single.output(broken.clone(), strict), Err(FAILED), "{path}");
                assert_eq!(
                    batch.output(json!({"rows":[valid, broken]}), strict),
                    Err(FAILED)
                );
            }
            let mut extra = valid.clone();
            extra["answers"]["unrequested"] = json!({});
            assert_eq!(single.output(extra, strict), Err(FAILED));
            let mut malformed = valid.clone();
            malformed["answers"] = json!([]);
            assert_eq!(single.output(malformed, strict), Err(FAILED));
            assert_eq!(batch.output(json!([]), strict), Err(FAILED));
            assert_eq!(batch.output(json!({"rows":[valid]}), strict), Err(FAILED));
        }
    }

    #[test]
    fn projected_choices_and_scores_must_belong_to_the_requested_catalog() {
        let request = json!({"questions":[
            {"id":"route","type":"choice","options":[["mail","inbox"],["chat","message"]]},
            {"id":"rating","type":"score","levels":["low","high"]}
        ]});
        let valid = json!({"model":"multilingual","input_tokens":21,"answers":{
            "route":{"type":"choice","choice":"mail","confidence":0.8,"answer_confidence":0.9,
                "low_confidence":false,"act_probability":1.0,"probabilities":{"chat":0.1,"mail":0.9}},
            "rating":{"type":"score","score":0.7,"confidence":0.4,"answer_confidence":0.7,
                "low_confidence":false,"act_probability":1.0,"probabilities":[0.3,0.7]}
        }});
        let single = Projection::new("/v1/systemone", &request).unwrap();
        for strict in [false, true] {
            assert_eq!(
                single.output(valid.clone(), strict).unwrap()["answers"]["route"]["choice"],
                "mail"
            );
            for (path, value) in [
                ("/answers/route/choice", json!("chat")),
                ("/answers/route/choice", json!("calendar")),
                (
                    "/answers/route/probabilities",
                    json!({"mail":0.9,"calendar":0.1}),
                ),
                (
                    "/answers/route/probabilities",
                    json!({"mail":0.95,"chat":0.9}),
                ),
                ("/answers/rating/probabilities", json!([1.0])),
                ("/answers/rating/probabilities", json!([-0.2, 1.2])),
                ("/answers/rating/score", json!(2.0)),
                ("/answers/rating/score", json!(0.3)),
            ] {
                let mut broken = valid.clone();
                *broken.pointer_mut(path).unwrap() = value;
                assert_eq!(single.output(broken, strict), Err(FAILED), "{path}");
            }
        }
    }

    #[test]
    fn projection_moves_probability_maps_and_reuses_batch_rows() {
        let request = json!({"states":["synthetic"],"questions":[
            {"id":"route","type":"choice","options":[["mail","inbox"]]}
        ]});
        let reply = json!({"rows":[{"model":"english","input_tokens":5,"answers":{
            "route":{"type":"choice","choice":"mail","confidence":1.0,"answer_confidence":1.0,
                "low_confidence":false,"act_probability":1.0,"probabilities":{"mail":1.0}}
        }}]});
        let rows = reply["rows"].as_array().unwrap().as_ptr();
        let label = reply["rows"][0]["answers"]["route"]["probabilities"]
            .as_object()
            .unwrap()
            .keys()
            .next()
            .unwrap()
            .as_ptr();
        let batch = Projection::new("/v1/systemone/batch", &request).unwrap();
        let projected = batch.output(reply, false).unwrap();
        assert_eq!(projected["results"].as_array().unwrap().as_ptr(), rows);
        assert_eq!(
            projected["results"][0]["answers"]["route"]["probabilities"]
                .as_object()
                .unwrap()
                .keys()
                .next()
                .unwrap()
                .as_ptr(),
            label
        );
    }

    #[test]
    fn choice_concentration_uses_normalized_probabilities() {
        assert_eq!(
            concentration(&json!({"a":0.75,"b":0.25}), None).unwrap(),
            0.5
        );
        assert_eq!(concentration(&json!({"a":1}), None).unwrap(), 1.0);
        assert!(concentration(&json!({"0":0.3333,"1":0.3333,"2":0.3333}), Some(1.0)).is_ok());
    }
}
