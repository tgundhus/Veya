//! Build the public MCP tool descriptions from one catalog.
use serde_json::{Value, json};

const TOOLS: &[(&str, &str)] = &[
    (
        "veya_status",
        "Report configured local checkpoints and worker state. Does not load weights.",
    ),
    (
        "veya_route",
        "Choose the checkpoint for a state without running inference.",
    ),
    (
        "veya_route_batch",
        "Route up to 16 requests in order without inference.",
    ),
    (
        "veya_select",
        "Choose one supplied label or abstain. Options are [label,description] pairs. Check reason before using the choice.",
    ),
    (
        "veya_decide",
        "Project a flat schema of string enums, booleans or small integer ranges. Null fields indicate abstentions.",
    ),
    (
        "veya_predict",
        "Score typed questions. Use an ordered worker array or a map keyed by question ID with type, instructions and criteria.",
    ),
    (
        "veya_predict_long",
        "Score a long state in overlapping windows. Returns the strongest window for each answer.",
    ),
    (
        "veya_predict_batch",
        "Score 1–16 requests or 1–16 states with shared questions. Limit the total to 64 state and question pairs.",
    ),
    (
        "veya_preset",
        "Apply triage (message), email (body), guard (prompt), moderation (post) or model_router (request) to a state.",
    ),
    (
        "veya_shortlist",
        "Rank large choice catalogs lexically and score the top k options per question.",
    ),
    (
        "veya_tournament",
        "Narrow large choice catalogs in balanced rounds and score the finalists.",
    ),
    (
        "veya_clear",
        "Clear the current worker's in-memory selection cache.",
    ),
];

pub fn known(name: &str) -> bool {
    TOOLS.iter().any(|(tool, _)| *tool == name)
}

fn descriptor(name: &str, description: &str) -> Value {
    let state = json!({"oneOf":[{"type":"string"},{"type":"object","minProperties":1}]});
    let questions = json!({"oneOf":[
        {"type":"array","minItems":1,"maxItems":32,"items":{"type":"object","required":["id","type","instructions"],"properties":{
            "id":{"type":"string"},"type":{"enum":["choice","score","noul"]},"instructions":{"type":"string"},
            "options":{"type":"array","description":"Pairs of label and description for choice."},
            "levels":{"type":"array","items":{"type":"string"},"description":"Score levels from low to high."},
            "if_true":{"type":"string"},"if_false":{"type":"string"},
            "labels":{"type":"object","required":["false","true"],"additionalProperties":false,
                "description":"Boolean outcome names, distinct from if_false and if_true descriptions.",
                "properties":{"false":{"type":"string","minLength":1},"true":{"type":"string","minLength":1}}}
        }}},
        {"type":"object","minProperties":1,"maxProperties":32,"description":"Named questions. Use criteria as a label map for choice or ordered array for score. For noul, use labels for outcome names and criteria for descriptions, each keyed by false and true."}
    ]});
    let mut props = json!({});
    let mut required = Vec::new();
    let mut one_of = None;
    if !matches!(name, "veya_status" | "veya_clear" | "veya_route_batch") {
        props["language"] =
            json!({"type":"string","description":"auto, en or a language tag such as nb-NO"});
        props["lang"] = json!({"type":"string"});
        props["lang_guess"] = json!({"type":"string"});
        props["model"] = json!({"enum":["auto","english","multilingual"]});
        props["task"] =
            json!({"type":"string","description":"Checkpoint name as an alternative to model"});
        if name != "veya_predict_batch" {
            props["state"] = state.clone();
            required.push("state");
        }
        if !matches!(name, "veya_predict_long" | "veya_route") {
            props["min_confidence"] = json!({"type":"number","minimum":0,"maximum":1});
        }
    }
    if matches!(name, "veya_route" | "veya_route_batch") {
        props["explain"] = json!({"type":"boolean"});
    }
    if name == "veya_route_batch" {
        props["requests"] = json!({"type":"array","minItems":1,"maxItems":16,"items":{"type":"object","required":["state"],"properties":{"state":state,"questions":questions}}});
    }
    if name == "veya_predict_batch" {
        let mut item = props.clone();
        item["state"] = state.clone();
        item["questions"] = questions.clone();
        props["requests"] = json!({"type":"array","minItems":1,"maxItems":16,"items":{
            "type":"object","required":["state","questions"],"properties":item,"additionalProperties":false
        }});
    }
    if matches!(name, "veya_predict_long" | "veya_predict_batch") {
        props["batch_size"] = json!({"type":"integer","minimum":1,"maximum":16});
    }
    match name {
        "veya_select" => {
            props["instructions"] = json!({"type":"string"});
            props["options"] = json!({"type":"array","minItems":1,"maxItems":90,"items":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"string"}}});
            for flag in ["verify_order", "canonical_order", "cache"] {
                props[flag] = json!({"type":"boolean"});
            }
            props["min_margin"] = json!({"type":"number","minimum":0,"maximum":1});
            props["fallback_description"] = json!({"type":"string"});
            props["input_limit"] = json!({"enum":["none","head","model"]});
            required.extend(["instructions", "options"]);
        }
        "veya_decide" => {
            props["schema"] = json!({"type":"object","required":["type","properties"]});
            required.push("schema");
        }
        "veya_preset" => {
            props["preset"] =
                json!({"enum":["triage","email","moderation","guard","model_router","router"]});
            required.push("preset");
        }
        "veya_route_batch" => required.push("requests"),
        "veya_route" => props["questions"] = questions,
        "veya_predict_batch" => {
            props["states"] = json!({"type":"array","minItems":1,"maxItems":16,"items":state});
            props["questions"] = questions;
            one_of = Some(json!([
                {"required":["requests"],"not":{"anyOf":[{"required":["states"]},{"required":["questions"]}]}},
                {"required":["states","questions"],"not":{"required":["requests"]}}
            ]));
        }
        "veya_status" | "veya_clear" => (),
        _ => {
            props["questions"] = questions;
            required.push("questions");
            if name == "veya_predict_long" {
                props["window"] = json!({"type":"integer","minimum":32,"maximum":4096});
                props["stride"] = json!({"type":"integer","minimum":16,"maximum":4096});
            }
            if name == "veya_tournament" {
                props["group_size"] = json!({"type":"integer","minimum":2,"maximum":32});
            }
            if name == "veya_shortlist" {
                props["k"] = json!({"type":"integer","minimum":1,"maximum":32});
            }
        }
    }
    let mut schema = json!({"type":"object","properties":props,"required":required,"additionalProperties":false});
    if let Some(options) = one_of {
        schema["oneOf"] = options
    }
    json!({"name":name,"description":description,"inputSchema":schema,
    "annotations":{"readOnlyHint":name!="veya_clear"&&name!="veya_select","destructiveHint":false,"openWorldHint":false}})
}

pub fn list() -> Vec<Value> {
    TOOLS
        .iter()
        .map(|(name, desc)| descriptor(name, desc))
        .collect()
}
