//! Compare an FP32 export with pre-migration reference logits. The synthetic
//! batch crosses the local attention radius and covers all three question types.
use serde::Deserialize;
use std::{
    env, fs,
    io::Write,
    process::{Command, Stdio},
};

#[derive(Deserialize)]
struct Reference {
    logits: [f32; 9],
    actions: [f32; 6],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let [worker, graph, library, reference] = env::args_os()
        .skip(1)
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| "usage: verify_export WORKER GRAPH RUNTIME REFERENCE.json")?;
    let target: Reference = serde_json::from_slice(&fs::read(reference)?)?;
    let mut input = Vec::new();
    input.extend([3_u32, 97, 3].into_iter().flat_map(u32::to_le_bytes));
    input.extend((0_i64..291).flat_map(|i| ((i * 197 + 23) % 10007).to_le_bytes()));
    for valid in [97, 65, 14] {
        input.extend((0..97).flat_map(|i| i64::from(i < valid).to_le_bytes()));
    }
    input.extend(
        [1_i64, 65, 96, 0, 12, 64, 1, 13, 0]
            .into_iter()
            .flat_map(i64::to_le_bytes),
    );
    input.extend([1_u8, 1, 1, 1, 1, 1, 1, 1, 0]);
    input.extend([0_i64, 1, 2].into_iter().flat_map(i64::to_le_bytes));
    let mut child = Command::new(worker)
        .arg("--graph")
        .arg(graph)
        .arg("--runtime")
        .arg(library)
        .args(["--threads", "3"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let written = child.stdin.take().unwrap().write_all(&input);
    let result = child.wait_with_output()?;
    written?;
    if !result.status.success()
        || !result.stdout.starts_with(b"VEYAORT1")
        || result.stdout.len() != 68
    {
        return Err("invalid graph worker response".into());
    }
    let mut largest = [0.0_f32; 2];
    for (i, (&bytes, expected)) in result.stdout[8..]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(target.logits.into_iter().chain(target.actions))
        .enumerate()
    {
        let delta = (f32::from_le_bytes(bytes) - expected).abs();
        if !delta.is_finite() {
            return Err("non-finite result".into());
        }
        let kind = usize::from(i >= 9);
        largest[kind] = largest[kind].max(delta);
    }
    println!(
        "max absolute errors: scores {:.7}, actions {:.7}",
        largest[0], largest[1]
    );
    if largest[0] > 0.001 || largest[1] > 0.01 {
        return Err("reference mismatch".into());
    }
    Ok(())
}
