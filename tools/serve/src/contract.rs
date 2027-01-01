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

// Only the Jev projection uses the original questions and batch cardinality
// after inference. Native replies pass through without retaining the input.
pub fn for_worker(route: &str, request: &mut Value) -> Value {
    if route.starts_with("/v1/") {
        request.clone()
    } else {
        request.take()
    }
}

pub fn output(
    route: &str,
    request: &Value,
    mut reply: Value,
    strict: bool,
) -> Result<Value, Status> {
    match route {
        "/v1/systemone" => project(request, reply, strict),
        "/v1/systemone/batch" => {
            let rows = reply["rows"].take();
            let Value::Array(rows) = rows else {
                return Err(FAILED);
            };
            if rows.len() != request["states"].as_array().ok_or(FAILED)?.len() {
                return Err(FAILED);
            }
            let mut total = 0u64;
            let mut results = Vec::with_capacity(rows.len());
            for row in rows {
                total = total
                    .checked_add(row["input_tokens"].as_u64().ok_or(FAILED)?)
                    .ok_or(FAILED)?;
                results.push(project(request, row, strict)?);
            }
            Ok(json!({"results":results, "total_usage":{"input_tokens":total,"output_tokens":0}}))
        }
        _ => Ok(reply),
    }
}

fn project(request: &Value, mut row: Value, strict: bool) -> Result<Value, Status> {
    let mut answers = Map::new();
    for spec in request["questions"].as_array().ok_or(FAILED)? {
        let id = spec["id"].as_str().ok_or(FAILED)?;
        let mut answer = row["answers"][id].take();
        let kind = spec["type"].as_str().ok_or(FAILED)?;
        let mut out = match kind {
            "choice" => json!({
                "type":kind, "choice":answer["choice"], "confidence":answer["confidence"],
                "probabilities":answer["probabilities"]
            }),
            "score" => json!({
                "type":kind, "score":answer["score"], "confidence":answer["confidence"],
                "probabilities":indexed(&answer["probabilities"])?, "legend":indexed(&spec["levels"])?
            }),
            "noul" => json!({"type":kind, "noul":answer["probability"]}),
            _ => return Err(FAILED),
        };
        if answer["type"] != kind {
            return Err(FAILED);
        }
        if !strict {
            out["confidence"] = answer["confidence"].take();
            out["answer_confidence"] = answer["answer_confidence"].take();
            out["low_confidence"] = answer["low_confidence"].take();
            out["action"] = json!({"act_probability":answer["act_probability"]});
            if kind != "noul" {
                out["x_jev_confidence"] =
                    concentration(&out["probabilities"], kind == "score")?.into();
            }
        }
        answers.insert(id.into(), out);
    }
    let mut out = json!({
        "model":"veya-rl-agent", "answers":answers,
        "usage":{"input_tokens":row["input_tokens"],"output_tokens":0}
    });
    if !strict {
        out["routing"] = json!({"model":row["model"]});
    }
    Ok(out)
}

fn indexed(array: &Value) -> Result<Map<String, Value>, Status> {
    Ok(array
        .as_array()
        .ok_or(FAILED)?
        .iter()
        .enumerate()
        .map(|(i, value)| (i.to_string(), value.clone()))
        .collect())
}

// Jev's optional concentration metric is distinct from the worker's gate.
// Use normalized probabilities because the worker rounds each independently.
fn concentration(probabilities: &Value, score: bool) -> Result<f64, Status> {
    let p = probabilities
        .as_object()
        .ok_or(FAILED)?
        .values()
        .map(Value::as_f64)
        .collect::<Option<Vec<_>>>()
        .ok_or(FAILED)?;
    let mass: f64 = p.iter().sum();
    if p.is_empty() || mass <= 0.0 {
        return Err(FAILED);
    }
    if p.len() == 1 {
        return Ok(1.0);
    }
    let count = p.len() as f64;
    let mode = (1..p.len()).fold(0, |best, i| if p[i] > p[best] { i } else { best });
    let value = if score {
        let center = (count - 1.) * 0.5;
        let uniform = (0..p.len()).map(|i| (i as f64 - center).abs()).sum::<f64>() / count;
        let observed = p
            .iter()
            .enumerate()
            .map(|(i, v)| v * i.abs_diff(mode) as f64)
            .sum::<f64>()
            / mass;
        1.0 - observed / uniform
    } else {
        (count * p[mode] / mass - 1.) / (count - 1.)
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
            let mut request = json!({"state":"synthetic input"});
            let text = request["state"].as_str().unwrap().as_ptr();
            let forwarded = for_worker(route, &mut request);
            assert!(request.is_null());
            assert_eq!(forwarded["state"].as_str().unwrap().as_ptr(), text);
            let reply = json!({"model":"english","answers":{}});
            assert_eq!(
                output(route, &request, reply.clone(), false).unwrap(),
                reply
            );
        }
        for route in ["/v1/systemone", "/v1/systemone/batch"] {
            let mut request = json!({"questions":[{"id":"urgent"}],"states":["one","two"]});
            let forwarded = for_worker(route, &mut request);
            assert_eq!(forwarded, request);
            assert_eq!(request["states"].as_array().unwrap().len(), 2);
        }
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
            "flag":{"type":"noul","probability":0.3,"low_confidence":true},
            "rating":{"type":"score","score":0.9,"confidence":0.5,"probabilities":[0.1,0.9]}
        }});
        let reply = json!({"rows":[row,row]});
        let strict = output("/v1/systemone/batch", &request, reply.clone(), true).unwrap();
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
        let rich = output("/v1/systemone/batch", &request, reply, false).unwrap();
        assert_eq!(rich["results"][1]["routing"]["model"], "english");
        assert_eq!(
            rich["results"][0]["answers"]["rating"]["x_jev_confidence"],
            0.8
        );
    }

    #[test]
    fn choice_concentration_uses_normalized_probabilities() {
        assert_eq!(
            concentration(&json!({"a":0.75,"b":0.25}), false).unwrap(),
            0.5
        );
        assert_eq!(concentration(&json!({"a":1}), false).unwrap(), 1.0);
    }
}
