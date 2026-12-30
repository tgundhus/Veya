//! One JSON choice per input line. Reuse the session, and never write the state to logs.
use std::io::{self, BufRead};

use serde::Deserialize;
use serde_json::Value;
use veya_core::{ChoicePolicy, Engine};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    state: Value,
    instructions: String,
    options: Vec<(String, String)>,
    verify_order: Option<bool>,
    group_size: Option<usize>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("supply a local model directory")?;
    let runtime =
        std::env::var_os("ORT_DYLIB_PATH").ok_or("set ORT_DYLIB_PATH to the runtime library")?;
    let engine = Engine::open(path, runtime, 8.try_into()?)?;
    for line in io::stdin().lock().lines() {
        let request: Request = serde_json::from_str(&line?)?;
        let options: Vec<_> = request
            .options
            .iter()
            .map(|(l, d)| (l.as_str(), d.as_str()))
            .collect();
        let mut policy = ChoicePolicy::default();
        if let Some(verify) = request.verify_order {
            policy.verify_order = verify;
        }
        if let Some(size) = request.group_size {
            policy.group_size = size;
        }
        let prepared = policy.prepare(&request.instructions, &options)?;
        let result = engine.select(request.state, &prepared)?;
        println!("{}", serde_json::to_string(&result)?);
    }
    Ok(())
}
