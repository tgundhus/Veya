//! Input adaptation shared by the local HTTP and stdio front ends.
use serde_json::{Map, Value, json};

type Object = Map<String, Value>;
type Result<T> = std::result::Result<T, &'static str>;

fn state(text: &mut Value) -> Result<()> {
    match text {
        Value::String(_) => Ok(()),
        Value::Object(map) if !map.is_empty() => {
            *text = Value::String(text.to_string());
            Ok(())
        }
        _ => Err("invalid_state"),
    }
}

fn question(id: String, spec: Value) -> Result<Value> {
    let Value::Object(mut spec) = spec else {
        return Err("invalid_question");
    };
    if spec.contains_key("id") {
        return Err("duplicate_question_id");
    }
    spec.insert("id".into(), Value::String(id));
    let criteria = spec.remove("criteria").unwrap_or(Value::Null);
    if spec.contains_key("labels") && spec.get("type").and_then(Value::as_str) != Some("noul") {
        return Err("invalid_labels");
    }
    match spec.get("type").and_then(Value::as_str) {
        Some("choice") if !criteria.is_null() => {
            let Value::Object(values) = criteria else {
                return Err("invalid_criteria");
            };
            let mut pairs = Vec::with_capacity(values.len());
            for (name, value) in values {
                let description = match value {
                    Value::String(s) => s,
                    Value::Null => String::new(),
                    _ => return Err("invalid_description"),
                };
                pairs.push(json!([name, description]));
            }
            if spec.insert("options".into(), Value::Array(pairs)).is_some() {
                return Err("duplicate_options");
            }
        }
        Some("score") if !criteria.is_null() => {
            if spec.insert("levels".into(), criteria).is_some() {
                return Err("duplicate_levels");
            }
        }
        Some("noul") => {
            // Labels name outcomes. Only criteria supply their descriptions.
            if let Some(labels) = spec.get("labels") {
                let pair = labels.as_object().ok_or("invalid_labels")?;
                let name = |key: &str| {
                    pair.get(key)
                        .and_then(Value::as_str)
                        .filter(|s| s.len() <= 512 && !s.chars().any(char::is_control))
                        .map(str::trim)
                        .unwrap_or("")
                };
                let (no, yes) = (name("false"), name("true"));
                if pair.len() != 2 || no.is_empty() || yes.is_empty() || no == yes {
                    return Err("invalid_labels");
                }
            }
            if !criteria.is_null() {
                let Value::Object(values) = criteria else {
                    return Err("invalid_criteria");
                };
                for (key, text) in values {
                    let key = match key.to_ascii_lowercase().as_str() {
                        "false" => "if_false",
                        "true" => "if_true",
                        _ => return Err("invalid_criteria"),
                    };
                    if !text.is_string() || spec.insert(key.into(), text).is_some() {
                        return Err("invalid_criteria");
                    }
                }
            }
        }
        Some("choice" | "score") => (),
        _ => return Err("invalid_question_type"),
    }
    if spec.contains_key("option_order") {
        return Err("unsupported_option_order");
    }
    Ok(Value::Object(spec))
}

fn hint(body: &mut Object, key: &str) -> Result<Option<String>> {
    match body.remove(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let s = s.trim().to_ascii_lowercase();
            if !(2..=35).contains(&s.len())
                || !s
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
            {
                return Err("invalid_language");
            }
            Ok((s != "auto").then_some(s))
        }
        _ => Err("invalid_language"),
    }
}

/// Normalize a worker operation in place. Reject conflicting controls rather than
/// silently routing a request through a different model. Discard on error.
pub fn normalize(request: &mut Value, multilingual: bool) -> Result<()> {
    let body = request.as_object_mut().ok_or("invalid_request")?;
    if let Some(item) = body.get_mut("state") {
        state(item)?;
    }
    if let Some(items) = body.get_mut("states") {
        for item in items.as_array_mut().ok_or("invalid_states")? {
            state(item)?;
        }
    }
    if let Some(items) = body.get_mut("questions") {
        if let Value::Object(specs) = items {
            *items = Value::Array(
                std::mem::take(specs)
                    .into_iter()
                    .map(|(id, spec)| question(id, spec))
                    .collect::<Result<_>>()?,
            );
        } else if !items.is_array() {
            return Err("invalid_questions");
        }
    }

    let model = hint(body, "model")?;
    let task = hint(body, "task")?;
    let language = hint(body, "language")?;
    let lang = hint(body, "lang")?;
    let guess = hint(body, "lang_guess")?;
    if (model.is_some() && task.is_some())
        || (language.is_some() && lang.is_some() && language != lang)
    {
        return Err("conflicting_controls");
    }
    let tag = language.or(lang);
    let pin = model.or(task);
    if pin.is_some() && tag.is_some() {
        return Err("conflicting_controls");
    }
    let language = match pin.as_deref() {
        Some("english" | "en") => Some("en".to_string()),
        Some("multilingual" | "multi") if multilingual => Some("mul".to_string()),
        Some(_) => return Err("model_unavailable"),
        None => tag.or(guess),
    };
    if let Some(language) = language {
        body.insert("language".into(), Value::String(language));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_question_and_option_order() {
        let mut body = json!({"state":{"message":"Hei!"},"questions":{
            "topic":{"instructions":"Pick one","type":"choice","criteria":{"z":"last","a":null}},
            "first":{"instructions":"A?","type":"noul","labels":{"true":"yes","false":"no"}},
            "rank":{"instructions":"Rank","type":"score","criteria":["low","high"]}
        },"model":"auto","lang":"nb-NO"});
        normalize(&mut body, true).unwrap();
        assert_eq!(body["state"], r#"{"message":"Hei!"}"#);
        assert_eq!(
            body["questions"][0]["options"],
            json!([["z", "last"], ["a", ""]])
        );
        assert_eq!(body["questions"][1]["labels"]["false"], "no");
        assert!(body["questions"][1].get("if_false").is_none());
        assert_eq!(body["questions"][2]["levels"], json!(["low", "high"]));
        assert_eq!(body["language"], "nb-no");
    }

    #[test]
    fn criteria_and_labels_remain_distinct() {
        let case: Value =
            serde_json::from_str(include_str!("../../../veya-rust/tests/fixtures/noul.json"))
                .unwrap();
        let mut body = case["named"].clone();
        normalize(&mut body, true).unwrap();
        assert_eq!(body["questions"], case["wire"]);
        let mut duplicate = case["named"].clone();
        duplicate["questions"]["urgent"]["if_true"] = json!("Haster");
        assert!(normalize(&mut duplicate, true).is_err());
        for labels in [
            Value::Null,
            json!({"true":"Ja"}),
            json!({"false":"Nei","true":"Nei "}),
            json!({"false":"Nei","true":42}),
            json!({"false":"Nei","true":"\nJa"}),
        ] {
            let mut bad = case["named"].clone();
            bad["questions"]["urgent"]["labels"] = labels;
            assert!(normalize(&mut bad, true).is_err());
        }
    }

    #[test]
    fn bad_inputs_do_not_turn_into_predictions() {
        for mut value in [
            json!({"model":"multilingual"}),
            json!({"lang":"en","language":"no"}),
            json!({"state":{}}),
            json!({"states":[null]}),
            json!({"model":"english","task":"multi"}),
            json!({"questions":{"x":{"type":"noul","criteria":{"foo":"bar"}}}}),
            json!({"questions":{"x":{"type":"noul","option_order":[1,0]}}}),
        ] {
            assert!(normalize(&mut value, false).is_err());
        }
    }
}
