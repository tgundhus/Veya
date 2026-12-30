//! Exercise the raw tensor protocol against the worker's native runtime.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

const WORKER: &str = env!("CARGO_BIN_EXE_veya-worker");

#[test]
fn graph_mode_requires_explicit_paths_and_excludes_other_models() {
    let executable = std::env::current_exe().unwrap();
    for invalid in ["--model", "--multilingual", "--graph", "--cache"] {
        let output = Command::new(WORKER)
            .arg("--graph")
            .arg(&executable)
            .arg("--runtime")
            .arg(&executable)
            .args(["--threads", "1"])
            .arg(invalid)
            .arg(std::env::temp_dir())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
    }
    let invalid = Command::new(WORKER)
        .args(["--graph", "relative.onnx", "--threads", "4", "--runtime"])
        .arg(&executable)
        .output()
        .unwrap();
    assert_eq!(invalid.status.code(), Some(2));
}

fn exchange(request: &[u8]) -> Output {
    let directory =
        PathBuf::from(std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"));
    let mut worker = Command::new(WORKER)
        .arg("--runtime")
        .arg(std::env::var_os("ORT_DYLIB_PATH").expect("set ORT_DYLIB_PATH"))
        .arg("--graph")
        .arg(directory.join("model.onnx"))
        .args(["--threads", "4"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    worker.stdin.take().unwrap().write_all(request).unwrap();
    worker.wait_with_output().unwrap()
}

fn frame(rows: usize, columns: usize) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend(
        [rows as u32, 6, columns as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes),
    );
    for _ in 0..rows {
        data.extend(
            [2_i64, 120, 130, 140, 150, 3]
                .into_iter()
                .flat_map(i64::to_le_bytes),
        );
    }
    data.extend(
        [1_i64; 6]
            .repeat(rows)
            .into_iter()
            .flat_map(i64::to_le_bytes),
    );
    for _ in 0..rows {
        data.extend((1..=columns as i64).flat_map(i64::to_le_bytes));
    }
    data.extend(vec![1; rows * columns]);
    data.extend((0..rows as i64).flat_map(i64::to_le_bytes));
    data
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn serves_multiple_graph_batches_then_exits_cleanly() {
    let output = exchange(&[frame(1, 2), frame(3, 3)].concat());
    assert!(output.status.success());
    assert_eq!(&output.stdout[..8], b"VEYAORT1");
    let scores = &output.stdout[8..];
    assert_eq!(scores.len(), 4 * (4 + 3 * 5));
    for &word in scores.as_chunks::<4>().0 {
        assert!(f32::from_le_bytes(word).is_finite());
    }
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn invalid_frame_closes_the_session_without_a_partial_reply() {
    let mut data = frame(1, 2);
    data.extend_from_slice(&[1, 0]);
    let output = exchange(&data);
    assert!(!output.status.success());
    assert_eq!(&output.stdout[..8], b"VEYAORT1");
    assert_eq!(output.stdout.len(), 8 + 4 * 4);
}
