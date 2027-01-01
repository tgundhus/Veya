use serde_json::{Map, Value, json};
use veya_core::{
    Error, Presets, Question,
    routing::use_multilingual,
    shortlist::{shortlist_choice, tournament},
};
use veya_worker_io::mapping::normalize;

pub type Result<T> = std::result::Result<T, &'static str>;
type Call<'a> = dyn FnMut(Value) -> Result<Value> + 'a;

fn invoke(call: &mut Call<'_>, body: Value) -> Result<Value> {
    if body.to_string().len() > veya_worker_io::MAX_FRAME - 24 {
        return Err("request_too_large");
    }
    let reply = call(body)?;
    match reply.get("error") {
        None => Ok(reply),
        Some(v) => Err(match v.as_str() {
            Some("invalid_request") => "invalid_request",
            Some("invalid_output") => "invalid_output",
            Some("truncated") => "truncated",
            Some("response_too_large") => "response_too_large",
            _ => "inference_failed",
        }),
    }
}

fn preset(name: &str, state: &mut Value) -> Result<Value> {
    let (key, questions) = match name {
        "guard" => ("prompt", Presets::guard()),
        "moderation" => ("post", Presets::moderation()),
        "email" => ("body", Presets::email(None::<[(&str, &str); 0]>)),
        "model_router" | "router" => ("request", Presets::router()),
        "triage" => ("message", Presets::triage()),
        _ => return Err("invalid_preset"),
    };
    if state.is_string() {
        *state = json!({(key):state})
    }
    if state.get(key).is_none() {
        return Err("missing_preset_state_field");
    }
    let fields = questions
        .iter()
        .map(|(id, q)| {
            let mut field = json!({"id":id,"instructions":q.instructions()});
            match q {
                Question::Choice(choice) => {
                    field["type"] = json!("choice");
                    field["options"] = Value::Array(
                        choice
                            .options()
                            .iter()
                            .map(|(label, desc)| json!([label, desc.as_str().unwrap_or("")]))
                            .collect(),
                    );
                }
                Question::Score(score) => {
                    field["type"] = json!("score");
                    field["levels"] = json!(score.levels());
                }
                Question::Noul(noul) => {
                    field["type"] = json!("noul");
                    if let Some(labels) = q.labels() {
                        field["labels"] = labels.clone();
                    }
                    if !noul.if_false().is_null() {
                        field["if_false"] = noul.if_false().clone()
                    }
                    if !noul.if_true().is_null() {
                        field["if_true"] = noul.if_true().clone()
                    }
                }
            }
            field
        })
        .collect();
    Ok(Value::Array(fields))
}

fn integer(body: &mut Value, key: &str, default: usize, min: usize, max: usize) -> Result<usize> {
    match body.as_object_mut().unwrap().remove(key) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|i| (min..=max).contains(i))
            .ok_or("invalid_limit"),
    }
}

fn route(body: &Value, multilingual: bool) -> Result<Value> {
    if body
        .as_object()
        .ok_or("invalid_request")?
        .keys()
        .any(|key| !matches!(key.as_str(), "state" | "questions" | "language" | "explain"))
    {
        return Err("invalid_request");
    }
    let text = body["state"].as_str().ok_or("invalid_state")?;
    let language = body["language"].as_str().unwrap_or("auto");
    let model = if multilingual && use_multilingual(text, language) {
        "multilingual"
    } else {
        "english"
    };
    let reason = if !multilingual {
        "single_checkpoint"
    } else if language == "auto" {
        "detected"
    } else {
        "explicit"
    };
    let mut result = json!({"model":model,"reason":reason});
    if body.get("explain").is_some() {
        if !body["explain"].is_boolean() {
            return Err("invalid_explain");
        }
        if body["explain"] == true {
            result["diagnostic"] =
                json!({"multilingual_available":multilingual,"automatic":language=="auto"})
        }
    }
    Ok(result)
}

// Each elimination round sends groups as questions, so model data stays in one worker.
fn narrow(body: &mut Value, shortlist: bool, call: &mut Call<'_>) -> Result<Value> {
    let limit = if shortlist {
        integer(body, "k", 20, 1, 32)?
    } else {
        integer(body, "group_size", 16, 2, 32)?
    };
    let state = body["state"].as_str().ok_or("invalid_state")?.to_owned();
    let language = body["language"].as_str().unwrap_or("auto").to_owned();
    let mut metadata = json!({});
    let fields = body["questions"]
        .as_array_mut()
        .ok_or("invalid_questions")?;
    if !(1..=32).contains(&fields.len()) {
        return Err("invalid_questions");
    }
    let mut budget = 1024usize;
    for field in fields {
        if field["type"] != "choice" {
            continue;
        }
        let id = field["id"].as_str().ok_or("invalid_question")?;
        let prompt = field["instructions"].as_str().ok_or("invalid_question")?;
        let choices = field["options"].as_array().ok_or("invalid_options")?;
        budget = budget
            .checked_sub(choices.len())
            .ok_or("too_many_options")?;
        let options: Vec<_> = choices
            .iter()
            .map(|entry| {
                let Some([label, desc]) = entry.as_array().map(Vec::as_slice) else {
                    return Err("invalid_options");
                };
                Ok((
                    label.as_str().ok_or("invalid_label")?,
                    desc.as_str().ok_or("invalid_description")?,
                ))
            })
            .collect::<Result<_>>()?;
        let labels = if shortlist {
            let info =
                shortlist_choice(&state, prompt, &options, limit).map_err(|_| "invalid_options")?;
            metadata[id] = json!(info);
            info.labels
        } else {
            // The round callback must return a core error. Keep invoke's public
            // error code separate from malformed winners or an invalid catalog.
            let mut failure = "tournament_failed";
            let info = tournament(&options, limit, |groups| {
                let mut selected = Vec::new();
                for chunk in groups.chunks(32) {
                    let qs: Vec<_> = chunk
                        .iter()
                        .enumerate()
                        .map(|(i, group)| {
                            json!({
                                "id":i.to_string(), "type":"choice",
                                "instructions":prompt, "options":group
                            })
                        })
                        .collect();
                    let request = json!({
                        "op":"predict", "state":state,
                        "language":language, "questions":qs
                    });
                    let out = invoke(call, request).map_err(|code| {
                        failure = code;
                        Error::InvalidOutput
                    })?;
                    for i in 0..chunk.len() {
                        let label = out["answers"][i.to_string()]["choice"]
                            .as_str()
                            .ok_or(Error::InvalidOutput)?;
                        selected.push(label.to_owned());
                    }
                }
                Ok(selected)
            })
            .map_err(|err| match err {
                Error::InvalidChoice(_) => "invalid_options",
                _ => failure,
            })?;
            metadata[id] = json!(info);
            info.labels
        };
        let reduced = labels
            .into_iter()
            .map(|label| {
                let (_, desc) = options
                    .iter()
                    .find(|(key, _)| *key == label)
                    .ok_or("invalid_selection")?;
                Ok(json!([label, desc]))
            })
            .collect::<Result<_>>()?;
        field["options"] = Value::Array(reduced);
    }
    Ok(metadata)
}

fn describe(row: &mut Value) {
    if let Some(model) = row["model"].as_str() {
        row["routing"] = json!({"model":model});
        row["device"] = json!("cpu");
    }
}

fn collect(rows: Vec<Value>, routes: bool) -> Value {
    let mut counts = Map::new();
    for row in &rows {
        if let Some(model) = row["model"].as_str() {
            let n = counts.entry(model.to_owned()).or_insert(json!(0));
            *n = json!(n.as_u64().unwrap_or_default() + 1);
        }
    }
    let key = if routes { "decisions" } else { "requests" };
    json!({(key):rows,"model_counts":counts})
}

// Validate normalized worker controls and count all pairs before the first call.
fn batch_pairs(body: &Value, shared: bool, previous: usize) -> Result<usize> {
    let states = if shared {
        body["states"].as_array().ok_or("invalid_states")?.len()
    } else {
        1
    };
    for (key, value) in body.as_object().unwrap() {
        match key.as_str() {
            "questions" | "language" => (),
            "min_confidence" if value.as_f64().is_some_and(|n| (0.0..=1.0).contains(&n)) => (),
            "states" | "batch_size" if shared => (),
            "state" if !shared => (),
            _ => return Err("invalid_request"),
        }
    }
    let count = body["questions"]
        .as_array()
        .ok_or("invalid_questions")?
        .len();
    let pairs = previous + states * count;
    if !(1..=16).contains(&states) || !(1..=32).contains(&count) || pairs > 64 {
        return Err("invalid_batch_size");
    }
    Ok(pairs)
}

fn many(body: &mut Value, routes: bool, multilingual: bool, call: &mut Call<'_>) -> Result<Value> {
    let Some(Value::Array(items)) = body.as_object_mut().unwrap().remove("requests") else {
        return Err("invalid_requests");
    };
    if !(1..=16).contains(&items.len()) {
        return Err("invalid_batch_size");
    }
    let options = body.as_object_mut().unwrap();
    let mut prepared = Vec::new();
    let mut pairs = 0;
    for mut item in items {
        let object = item.as_object_mut().ok_or("invalid_request")?;
        if object.contains_key("id") || object.contains_key("op") || !object.contains_key("state") {
            return Err("invalid_request");
        }
        for (key, value) in options.iter() {
            if object.insert(key.clone(), value.clone()).is_some() {
                return Err("conflicting_controls");
            }
        }
        normalize(&mut item, multilingual)?;
        if !routes {
            pairs = batch_pairs(&item, false, pairs)?;
        }
        prepared.push(item);
    }
    let mut rows = Vec::with_capacity(prepared.len());
    for mut item in prepared {
        if routes {
            rows.push(route(&item, multilingual)?);
        } else {
            item["op"] = json!("predict");
            let mut row = invoke(call, item)?;
            describe(&mut row);
            rows.push(row);
        }
    }
    Ok(collect(rows, routes))
}

pub fn run(
    name: &str,
    mut args: Value,
    multilingual: bool,
    running: bool,
    call: &mut Call<'_>,
) -> Result<Value> {
    let obj = args.as_object_mut().ok_or("invalid_arguments")?;
    if obj.contains_key("id") || obj.contains_key("op") {
        return Err("reserved_field");
    }
    match name {
        "veya_status" if obj.is_empty() => {
            return Ok(
                json!({"loaded":running,"multilingual":multilingual,"device":"cpu","transport":"local"}),
            );
        }
        "veya_clear" if obj.is_empty() => {
            return if running {
                invoke(call, json!({"op":"clear"}))
            } else {
                Ok(json!({"cleared":true}))
            };
        }
        "veya_route_batch" => return many(&mut args, true, multilingual, call),
        "veya_predict_batch" => {
            if let Some(limit) = obj.get("batch_size")
                && !matches!(limit.as_u64(), Some(1..=16))
            {
                return Err("invalid_batch_size");
            }
            if obj.contains_key("requests") {
                if obj.contains_key("states") || obj.contains_key("questions") {
                    return Err("conflicting_controls");
                }
                obj.remove("batch_size");
                return many(&mut args, false, multilingual, call);
            }
        }
        "veya_preset" => {
            if obj.contains_key("questions") {
                return Err("conflicting_controls");
            }
            let id = obj.remove("preset").ok_or("invalid_preset")?;
            let questions = preset(
                id.as_str().ok_or("invalid_preset")?,
                obj.get_mut("state").ok_or("invalid_state")?,
            )?;
            obj.insert("questions".into(), questions);
        }
        _ => (),
    }
    normalize(&mut args, multilingual)?;
    if name == "veya_route" {
        return route(&args, multilingual);
    }
    let kind = match name {
        "veya_shortlist" => Some("shortlist"),
        "veya_tournament" => Some("tournament"),
        _ => None,
    };
    let info = if let Some(key) = kind {
        Some((key, narrow(&mut args, key == "shortlist", call)?))
    } else {
        None
    };
    let op = match name {
        "veya_select" => "select",
        "veya_decide" => "decide",
        "veya_predict" | "veya_shortlist" | "veya_tournament" | "veya_preset" => "predict",
        "veya_predict_batch" => {
            batch_pairs(&args, true, 0)?;
            "predict_batch"
        }
        "veya_predict_long" => "predict_long",
        _ => return Err("invalid_arguments"),
    };
    args["op"] = json!(op);
    let mut data = invoke(call, args)?;
    if let Some((key, value)) = info {
        data[key] = value;
    }
    if let Some(rows) = data.get_mut("rows").and_then(Value::as_array_mut) {
        for row in rows {
            describe(row)
        }
    }
    describe(&mut data);
    if name == "veya_decide" {
        data["values"] = data["fields"].clone()
    }
    Ok(data)
}
