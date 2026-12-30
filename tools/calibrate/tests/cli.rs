use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::SystemTime;

#[test]
fn fits_and_reloads_without_replacing_source_or_destination() {
    let nonce = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../.tmp/finish45")
        .join(format!("calibration-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let target = dir.join("rl_agent_config.json");
    let mut command = Command::new(env!("CARGO_BIN_EXE_veya-calibrate"));
    command
        .args([
            "--config",
            "examples/config.json",
            "--input",
            "examples/fit.jsonl",
            "--eval",
            "examples/heldout.jsonl",
            "--output",
        ])
        .arg(&target);
    let first = command.output().unwrap();
    assert!(first.status.success(), "{:?}", first.stderr);
    let report: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert!(report["before"]["ece"].as_f64().unwrap() > 0.18);
    assert!(report["after"]["ece"].as_f64().unwrap() < 1e-9);
    assert_eq!(report["after"]["accuracy"], 0.8);
    let bytes = fs::read(&target).unwrap();
    assert!(!command.output().unwrap().status.success());
    assert_eq!(fs::read(&target).unwrap(), bytes);
    let reload = Command::new(env!("CARGO_BIN_EXE_veya-calibrate"))
        .arg("--config")
        .arg(&target)
        .args(["--eval", "examples/heldout.jsonl"])
        .output()
        .unwrap();
    assert!(reload.status.success());
    let result: Value = serde_json::from_slice(&reload.stdout).unwrap();
    assert_eq!(result["before"], report["after"]);
    fs::remove_file(target).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn rejects_a_shared_evaluation_file_before_creating_output() {
    let result = Command::new(env!("CARGO_BIN_EXE_veya-calibrate"))
        .args([
            "--config",
            "examples/config.json",
            "--input",
            "examples/fit.jsonl",
            "--eval",
            "examples/./fit.jsonl",
            "--output",
            "examples/config.json",
        ])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(
        String::from_utf8(result.stderr)
            .unwrap()
            .contains("separate fit")
    );
}
