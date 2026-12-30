//! Exercise the raw tensor protocol against the worker's native runtime.
use std::io::Write;
use std::path::{Path, PathBuf};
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

fn english() -> PathBuf {
    PathBuf::from(std::env::var_os("VEYA_TEST_MODEL").expect("set VEYA_TEST_MODEL"))
}

fn exchange(directory: &Path, request: &[u8]) -> Output {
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

fn frame<const N: usize>(masks: &[[u8; N]]) -> Vec<u8> {
    let rows = masks.len();
    let mut data = Vec::new();
    data.extend(
        [rows as u32, 6, N as u32]
            .into_iter()
            .flat_map(u32::to_le_bytes),
    );
    for mask in masks {
        let tokens: [i64; 6] = if mask[N - 1] == 0 {
            [2, 120, 130, 3, 0, 0]
        } else {
            [2, 120, 130, 140, 150, 3]
        };
        data.extend(tokens.into_iter().flat_map(i64::to_le_bytes));
    }
    for mask in masks {
        let end = i64::from(mask[N - 1]);
        data.extend(
            [1, 1, 1, 1, end, end]
                .into_iter()
                .flat_map(i64::to_le_bytes),
        );
    }
    for _ in 0..rows {
        data.extend((1..=N as i64).flat_map(i64::to_le_bytes));
    }
    data.extend_from_slice(masks.as_flattened());
    data.extend((0..rows as i64).flat_map(i64::to_le_bytes));
    data
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn serves_multiple_graph_batches_then_exits_cleanly() {
    let masks = [[1, 1, 1], [1, 1, 1], [1, 1, 0]];
    let batch = frame(&masks);
    let request = [batch.clone(), frame(&[[1, 1]]), batch].concat();
    let multilingual = std::env::var_os("VEYA_TEST_MULTILINGUAL").map(PathBuf::from);
    for directory in std::iter::once(english()).chain(multilingual) {
        let output = exchange(&directory, &request);
        assert!(output.status.success());
        assert_eq!(&output.stdout[..8], b"VEYAORT1");
        let scores = &output.stdout[8..];
        let batch_bytes = 4 * masks.len() * (masks[0].len() + 2);
        assert_eq!(scores.len(), 2 * batch_bytes + 4 * 4);
        let (first, rest) = scores.split_at(batch_bytes);
        let (single, repeat) = rest.split_at(4 * 4);
        assert_eq!(first, repeat);
        for (i, &word) in first.as_chunks::<4>().0.iter().enumerate() {
            let value = f32::from_le_bytes(word);
            let masked = masks.as_flattened().get(i) == Some(&0);
            assert!(value.is_finite() || (masked && value == f32::NEG_INFINITY));
        }
        for &word in single.as_chunks::<4>().0 {
            assert!(f32::from_le_bytes(word).is_finite());
        }
    }
}

#[test]
#[ignore = "requires local English ONNX export and ONNX Runtime"]
fn invalid_frame_closes_the_session_without_a_partial_reply() {
    let mut data = frame(&[[1, 1]]);
    data.extend_from_slice(&[1, 0]);
    let output = exchange(&english(), &data);
    assert!(!output.status.success());
    assert_eq!(&output.stdout[..8], b"VEYAORT1");
    assert_eq!(output.stdout.len(), 8 + 4 * 4);
}
