//! Optional Windows tools share the worker's libraries and notices.
use super::{Files, Result, native, read};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::Command;

const NAMES: [&str; 5] = [
    "veya-calibrate",
    "veya-mcp",
    "veya-model",
    "veya-serve",
    "veya-train",
];

pub(super) fn binaries(dir: &Path, files: &mut Files) -> Result<()> {
    if !dir.symlink_metadata()?.is_dir() {
        return Err("Expected a release directory for --tools".into());
    }
    for name in NAMES {
        let data = read(&dir.join(format!("{name}.exe")))?;
        if !native(&data, false) {
            return Err(format!("Expected a native x64 executable for {name}").into());
        }
        files.insert(format!("runtime/{name}.exe"), data);
    }
    Ok(())
}

// Only dependencies whose exact notice is missing from the runtime need
// another copy. Fail closed for unreviewed license choices.
fn license_files(dir: &Path, license: &str) -> Result<Vec<&'static str>> {
    let primary = match license {
        "Apache-2.0" | "BSD-3-Clause" | "MIT" => "LICENSE",
        "MIT OR Apache-2.0"
        | "Apache-2.0 OR MIT"
        | "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT"
        | "BSD-2-Clause OR Apache-2.0 OR MIT" => "LICENSE-MIT",
        other => {
            return Err(format!("Review additional license {other} in {}", dir.display()).into());
        }
    };
    let mut files = vec![primary];
    for file in ["NOTICE", "NOTICE.md", "NOTICES.md"] {
        if dir.join(file).try_exists()? {
            files.push(file);
        }
    }
    Ok(files)
}

fn field<'a>(package: &'a Value, name: &str) -> Result<&'a str> {
    package[name]
        .as_str()
        .ok_or_else(|| format!("Missing Cargo metadata field {name}").into())
}

fn additional(packages: &[Value], base: &str) -> Result<Vec<u8>> {
    let mut pending = BTreeSet::from(NAMES);
    let mut supplemental = BTreeMap::new();
    let base = base.replace("\r\n", "\n");
    for package in packages {
        let name = field(package, "name")?;
        let version = field(package, "version")?;
        let license = field(package, "license")?;
        let title = format!("{name} {version} - {license}");
        match package["source"].as_str() {
            None if license == "Apache-2.0" && NAMES.contains(&name) => {
                if !package["targets"].as_array().is_some_and(|targets| {
                    targets
                        .iter()
                        .any(|t| t["name"] == name && t["kind"][0] == "bin")
                }) {
                    return Err(format!("Missing binary target for {name}").into());
                }
                pending.remove(name);
            }
            None if license == "Apache-2.0" && matches!(name, "veya-core" | "veya-worker-io") => {}
            Some(source) if name == "laya-onnx" && license == "Apache-2.0" => {
                let revision = source
                    .strip_prefix("git+https://github.com/NandhaKishorM/laya.git?rev=")
                    .or_else(|| {
                        source.strip_prefix("git+https://github.com/NandhaKishorM/laya?rev=")
                    })
                    .and_then(|suffix| suffix.split_once('#'))
                    .filter(|(rev, hash)| {
                        rev == hash
                            && hash.len() == 40
                            && hash.bytes().all(|b| b.is_ascii_hexdigit())
                    })
                    .ok_or("Unrecognized Laya revision")?
                    .1;
                if !base.contains(&format!(
                    "{title}\nhttps://github.com/NandhaKishorM/laya/tree/{revision}/laya-rust\n"
                )) {
                    return Err("Missing Laya notice for the tool revision".into());
                }
            }
            Some("registry+https://github.com/rust-lang/crates.io-index") => {
                let header = format!("{title}\nhttps://crates.io/crates/{name}/{version}\n");
                if !base.contains(&header) {
                    let dir = Path::new(field(package, "manifest_path")?)
                        .parent()
                        .ok_or("Missing package directory")?;
                    supplemental.insert(header, (dir, license));
                }
            }
            _ => return Err(format!("Review package source for {name}").into()),
        }
    }
    if !pending.is_empty() {
        return Err(format!("Missing tools from the local workspace: {pending:?}").into());
    }
    let mut out = Vec::new();
    writeln!(
        out,
        "Veya tools and worker transport are covered by LICENSE (Apache-2.0)."
    )?;
    writeln!(
        out,
        "Shared dependencies are in Rust-crates.txt. Additional notices follow.\n"
    )?;
    for (header, (dir, license)) in supplemental {
        out.extend_from_slice(header.as_bytes());
        for name in license_files(dir, license)? {
            out.extend(read(&dir.join(name))?);
            out.push(b'\n');
        }
        out.push(b'\n');
    }
    Ok(out)
}

pub(super) fn notices(base: &str) -> Result<Vec<u8>> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or("Missing tools directory")?
        .join("Cargo.toml");
    let result = Command::new("cargo")
        .args([
            "metadata",
            "--offline",
            "--locked",
            "--format-version",
            "1",
            "--filter-platform",
            "x86_64-pc-windows-msvc",
            "--manifest-path",
        ])
        .arg(manifest)
        .output()?;
    if !result.status.success() {
        return Err(format!(
            "Could not read tool dependencies: {}",
            String::from_utf8_lossy(&result.stderr)
        )
        .into());
    }
    let graph: Value = serde_json::from_slice(&result.stdout)?;
    additional(
        graph["packages"].as_array().ok_or("Missing package list")?,
        base,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_packages() -> Vec<Value> {
        NAMES
            .into_iter()
            .map(|name| {
                json!({
                    "name": name, "license":"Apache-2.0", "version":"1.0.0",
                    "targets":[{"name":name,"kind":["bin"]}]
                })
            })
            .collect()
    }

    #[test]
    fn incomplete_and_unreviewed_tools_are_refused() {
        let mut packages = sample_packages();
        assert!(additional(&packages, "").is_ok());
        assert!(additional(&packages[1..], "").is_err());
        packages[0]["targets"][0]["kind"][0] = json!("lib");
        assert!(additional(&packages, "").is_err());
        assert!(license_files(Path::new("."), "unknown").is_err());
    }

    #[test]
    fn a_shared_notice_requires_the_exact_version_and_source() {
        let mut packages = sample_packages();
        packages.push(json!({
            "name":"fixture","version":"1.0.0","license":"MIT",
            "source":"registry+https://github.com/rust-lang/crates.io-index"
        }));
        let notice = "fixture 1.0.0 - MIT\r\nhttps://crates.io/crates/fixture/1.0.0\r\n";
        assert!(additional(&packages, notice).is_ok());
        assert!(additional(&packages, &notice.replace("1.0.0", "1.0.1")).is_err());
        packages.last_mut().unwrap()["source"] = json!("registry+unknown");
        assert!(additional(&packages, notice).is_err());
    }
}
