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
    ] {
        assert!(text.contains(flag));
    }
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
