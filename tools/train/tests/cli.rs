use std::process::Command;

#[test]
fn command_explains_required_artifacts() {
    let help = Command::new(env!("CARGO_BIN_EXE_veya-train"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    for flag in [
        "--model",
        "--runtime",
        "--data",
        "--output",
        "--training",
        "--share-frozen",
        "--patience",
        "--resume",
        "--seed",
        "--label-smoothing",
    ] {
        assert!(text.contains(flag));
    }
}

#[test]
fn invalid_resume_fails_before_loading_runtime_or_writing_files() {
    let tmp = tempfile::tempdir().unwrap();
    let source = tmp.path().join("model");
    let out = tmp.path().join("result");
    std::fs::create_dir(&source).unwrap();
    std::fs::write(source.join("fit.json"), r#"{"epochs_completed":2}"#).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_veya-train"))
        .args(["--resume", "--model"])
        .arg(&source)
        .args(["--data", "train.jsonl", "--runtime"])
        .arg(std::env::current_exe().unwrap())
        .arg("--output")
        .arg(&out)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("resume metadata"));
    assert!(!out.exists());
}

#[test]
fn refuses_existing_output_before_opening_the_model() {
    let tmp = tempfile::tempdir().unwrap();
    let marker = tmp.path().join("fit.json");
    std::fs::write(&marker, b"existing state").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_veya-train"))
        .args([
            "--model",
            "no-such-model",
            "--data",
            "no-such-data",
            "--runtime",
        ])
        .arg(tmp.path().join("no-runtime"))
        .arg("--output")
        .arg(tmp.path())
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("fresh output"));
    assert_eq!(std::fs::read(marker).unwrap(), b"existing state");
}
