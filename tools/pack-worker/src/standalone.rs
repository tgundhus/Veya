//! Build the worker notices from the local NuGet package, toolchain and Cargo cache.
use crate::{Files, LIBS, Result, digest, read, tools};
use regex::{Captures, Regex};
use std::path::Path;
use std::process::Command;

pub(super) const ONNX_NOTICES: &[(&str, &str, &str)] = &[
    (
        "LICENSE",
        "ONNX-LICENSE.txt",
        "c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674",
    ),
    (
        "ThirdPartyNotices.txt",
        "ONNX-ThirdPartyNotices.txt",
        "c53a76501ef60db6f865f20599f220761201ac4057683acefdab37d861b86622",
    ),
];

fn plain_text(html: &str) -> Result<Vec<u8>> {
    let body = Regex::new(r"<[^>]+>")?.replace_all(html, "");
    let entities = Regex::new(r"&(#x[0-9A-Fa-f]+|#[0-9]+|lt|gt|amp|quot|apos);")?;
    let text = entities.replace_all(&body, |c: &Captures<'_>| match &c[1] {
        "lt" => "<".to_string(),
        "gt" => ">".into(),
        "amp" => "&".into(),
        "quot" => "\"".into(),
        "apos" => "'".into(),
        other => {
            let (s, radix) = other
                .strip_prefix("#x")
                .map_or((&other[1..], 10), |v| (v, 16));
            u32::from_str_radix(s, radix)
                .ok()
                .and_then(char::from_u32)
                .map_or_else(|| c[0].to_string(), |ch| ch.to_string())
        }
    });
    Ok(text.into_owned().into_bytes())
}

pub(super) fn notices(onnx: &Path, files: &mut Files) -> Result<()> {
    for &(source, name, pin) in ONNX_NOTICES {
        let bytes = read(&onnx.join(source))?;
        if digest(&bytes) != pin {
            return Err(format!("Unexpected ONNX Runtime notice {source}").into());
        }
        files.insert(format!("Notices/{name}"), bytes);
    }
    let mut packages =
        String::from("Microsoft.ML.OnnxRuntime 1.30.0 (CPU)\nMicrosoft Visual C++ Runtime\n");
    for &(name, _) in LIBS {
        if name != "onnxruntime.dll" && files.contains_key(&format!("runtime/{name}")) {
            packages.push_str(&format!("{name} 14.44.35211.0\n"));
        }
    }
    files.insert("Notices/Packages.txt".into(), packages.into_bytes());
    files.insert("Notices/Rust-crates.txt".into(), tools::notices(None)?);
    let root = Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()?;
    if !root.status.success() {
        return Err("Could not locate the Rust toolchain".into());
    }
    let docs = Path::new(std::str::from_utf8(&root.stdout)?.trim()).join("share/doc/rust");
    let html = read(&docs.join("COPYRIGHT-library.html"))?;
    files.insert(
        "Notices/Rust-library.txt".into(),
        plain_text(std::str::from_utf8(&html)?)?,
    );
    for id in [
        "Apache-2.0",
        "Unicode-3.0",
        "GCC-exception-3.1",
        "GPL-3.0-or-later",
    ] {
        let name = id.trim_end_matches("-or-later");
        files.insert(
            format!("Notices/{name}.txt"),
            read(&docs.join(format!("licenses/{id}.txt")))?,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn std_notices_preserve_markup_in_license_text() -> Result<()> {
        assert_eq!(
            plain_text("<p>&#xA9; A &amp; B &#60;a&#62;</p>")?,
            "© A & B <a>".as_bytes()
        );
        Ok(())
    }
}
