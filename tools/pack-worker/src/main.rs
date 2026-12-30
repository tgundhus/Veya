//! Assemble the offline Windows worker from an allowlist without executing inputs.
#![forbid(unsafe_code)]

mod tools;

use regex::bytes::Regex;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use zip::{CompressionMethod, DateTime, ZipWriter, write::SimpleFileOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Files = BTreeMap<String, Vec<u8>>;
const STEM: &str = "veya-rust-windows-x64-beta45";
const LIMIT: u64 = 32 * 1024 * 1024;
const LIBS: &[(&str, &str)] = &[
    (
        "onnxruntime.dll",
        "7e39e2bdbba836d98071ef28620735ba36a47c554cf794585269aecc50fab0da",
    ),
    (
        "msvcp140.dll",
        "0f885b509a685d2bbfa652fed26b5fb31d88fbdab0a978c641d1c7b8aa460aa9",
    ),
    (
        "msvcp140_1.dll",
        "bfad5aef4c63a669e3c140655cdfdf395b6c979b400a447bd5dcb65ed8826c3d",
    ),
    (
        "vcruntime140.dll",
        "d5e4d9a3e835fa679450145d6a7d94e36573a509317111904d9b3712c30d9066",
    ),
    (
        "vcruntime140_1.dll",
        "1f2d41c4aa5db0bc33ebf7b66d72943a817d7ce6cbe880502a9403823633093f",
    ),
    (
        "vcomp140.dll",
        "55aba23cdcd6484fbb06f4155b8ca75adfce7a881f10afd0c49457165e677164",
    ),
];
const NOTICES: &[&str] = &[
    "ONNX-LICENSE.txt",
    "ONNX-ThirdPartyNotices.txt",
    "Rust-crates.txt",
    "Rust-library.txt",
    "Apache-2.0.txt",
    "Unicode-3.0.txt",
    "GCC-exception-3.1.txt",
    "GPL-3.0.txt",
];

fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn read(path: &Path) -> Result<Vec<u8>> {
    let metadata = path
        .symlink_metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !metadata.is_file() || !(1..=LIMIT).contains(&metadata.len()) {
        return Err(format!("Invalid package input {}", path.display()).into());
    }
    let mut data = Vec::new();
    File::open(path)?.take(LIMIT + 1).read_to_end(&mut data)?;
    if data.len() as u64 != metadata.len() {
        return Err(format!("Input changed during packaging: {}", path.display()).into());
    }
    Ok(data)
}

fn native(data: &[u8], dll: bool) -> bool {
    if data.len() < 64 || !data.starts_with(b"MZ") {
        return false;
    }
    let offset = u32::from_le_bytes(data[60..64].try_into().unwrap()) as usize;
    let Some(pe) = data.get(offset..).filter(|pe| pe.len() >= 264) else {
        return false;
    };
    // PE32+ directory 14 holds the CLR header RVA and size. Both must be absent.
    pe.starts_with(b"PE\0\0\x64\x86")
        && pe[20..22] == 240u16.to_le_bytes()
        && (pe[23] & 0x20 != 0) == dll
        && pe[24..26] == 0x20bu16.to_le_bytes()
        && pe[248..256] == [0; 8]
}

fn check_paths(files: &Files) -> Result<()> {
    // Removing NULs also catches paths in UTF-16 compiler strings.
    let mut patterns = vec!["[a-z]:/+users/+".to_owned()];
    if let Some(home) = env::home_dir().and_then(|p| p.to_str().map(str::to_owned)) {
        let home = home.replace('\\', "/");
        if home.len() > 3 {
            patterns.push(regex::escape(&home));
        }
    }
    let profile = Regex::new(&format!("(?i-u){}", patterns.join("|")))?;
    for (name, bytes) in files {
        let normalized: Vec<_> = bytes
            .iter()
            .copied()
            .filter(|b| *b != 0)
            .map(|b| if b == b'\\' { b'/' } else { b })
            .collect();
        if profile.is_match(&normalized) {
            return Err(
                format!("Local profile path in {name}. Rebuild with remapped paths.").into(),
            );
        }
    }
    Ok(())
}

fn collect(runtime: &Path, binaries: Option<&Path>) -> Result<Files> {
    let notices = runtime.join("Notices");
    for dir in [runtime, &notices] {
        if !dir.symlink_metadata()?.is_dir() {
            return Err(format!("Expected a directory at {}", dir.display()).into());
        }
    }
    let mut files = Files::new();
    let worker = read(&runtime.join("veya-worker.exe"))?;
    if !native(&worker, false) {
        return Err("Expected a native x64 worker".into());
    }
    files.insert("runtime/veya-worker.exe".into(), worker);
    if let Some(dir) = binaries {
        tools::binaries(dir, &mut files)?;
    }
    for &(name, pin) in LIBS {
        if name == "vcomp140.dll"
            && !files.values().any(|data| {
                data.windows(name.len())
                    .any(|s| s.eq_ignore_ascii_case(name.as_bytes()))
            })
        {
            continue;
        }
        let data = read(&runtime.join(name))?;
        if !native(&data, true) || digest(&data) != pin {
            return Err(format!("Unexpected library {name}. Review the runtime pins.").into());
        }
        files.insert(format!("runtime/{name}"), data);
    }
    for name in NOTICES {
        files.insert(format!("Notices/{name}"), read(&notices.join(name))?);
    }
    let manifest = String::from_utf8(read(&notices.join("Packages.txt"))?)?;
    let mut selected = String::new();
    for line in manifest.trim_start_matches('\u{feff}').lines() {
        if line.starts_with("Microsoft.ML.OnnxRuntime ")
            || line.starts_with("Microsoft Visual C++")
            || line
                .split_whitespace()
                .next()
                .is_some_and(|name| files.contains_key(&format!("runtime/{name}")))
        {
            selected.push_str(line);
            selected.push('\n');
        }
    }
    if !selected.contains("Microsoft.ML.OnnxRuntime 1.30.0")
        || !selected.contains("Microsoft Visual C++")
    {
        return Err("Missing native package notices".into());
    }
    files.insert("Notices/Packages.txt".into(), selected.into_bytes());
    files.insert(
        "LICENSE".into(),
        include_bytes!("../../../LICENSE").to_vec(),
    );
    let mut guide = include_str!("../README.md.in").to_owned();
    if binaries.is_some() {
        let notices = tools::notices(std::str::from_utf8(&files["Notices/Rust-crates.txt"])?)?;
        files.insert("Notices/Tools.txt".into(), notices);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .ok_or("Missing tools directory")?;
        for sample in [
            "train/train.jsonl",
            "train/heldout.jsonl",
            "calibrate/config.json",
            "calibrate/fit.jsonl",
            "calibrate/heldout.jsonl",
        ] {
            let (tool, name) = sample.split_once('/').unwrap();
            files.insert(
                format!("examples/{sample}"),
                read(&root.join(tool).join("examples").join(name))?,
            );
        }
        guide.push('\n');
        guide.push_str(include_str!("../TOOLS.md.in"));
    }
    files.insert("README.md".into(), guide.into_bytes());
    let protocol = include_str!("../../../veya-rust/PROTOCOL.md")
        .replace("(../docs/selection.md)", "(README.md#selection-policy)");
    files.insert("PROTOCOL.md".into(), protocol.into_bytes());
    check_paths(&files)?;
    Ok(files)
}

fn archive(mut files: Files) -> Result<Vec<u8>> {
    let mut checksums = String::new();
    for (name, data) in &files {
        checksums.push_str(&format!("{}  {name}\n", digest(data)));
    }
    files.insert("SHA256SUMS".into(), checksums.into_bytes());
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in files {
        let options = SimpleFileOptions::default()
            .last_modified_time(DateTime::default())
            .compression_method(CompressionMethod::Deflated)
            .compression_level(Some(6))
            .unix_permissions(if name.ends_with(".exe") { 0o755 } else { 0o644 });
        zip.start_file(format!("{STEM}/{name}"), options)?;
        zip.write_all(&data)?;
    }
    Ok(zip.finish()?.into_inner())
}

fn main() -> Result<()> {
    let usage = "Usage: pack-veya-worker --runtime <Glide/runtime> --output <directory> [--tools <target/release>]";
    let mut args = env::args_os().skip(1);
    let (mut runtime, mut output, mut binaries) = (None, None, None);
    while let Some(arg) = args.next() {
        let value = PathBuf::from(args.next().ok_or(usage)?);
        match arg.to_str() {
            Some("--runtime") if runtime.is_none() => runtime = Some(value),
            Some("--output") if output.is_none() => output = Some(value),
            Some("--tools") if binaries.is_none() => binaries = Some(value),
            _ => return Err(usage.into()),
        }
    }
    let out = output.ok_or(usage)?;
    let data = archive(collect(&runtime.ok_or(usage)?, binaries.as_deref())?)?;
    let name = format!("{STEM}.zip");
    let checksum = format!("{}  {name}\n", digest(&data));
    fs::create_dir_all(&out)?;
    let path = out.join(&name);
    let sidecar = out.join(format!("{name}.sha256"));
    // Never replace an existing distribution. Roll back only files created here.
    let mut file = File::create_new(&path)?;
    let mut write = || -> std::io::Result<()> {
        file.write_all(&data)?;
        file.sync_all()?;
        let mut sum = File::create_new(&sidecar)?;
        if let Err(e) = sum
            .write_all(checksum.as_bytes())
            .and_then(|_| sum.sync_all())
        {
            drop(sum);
            let _ = fs::remove_file(&sidecar);
            return Err(e);
        }
        Ok(())
    };
    if let Err(e) = write() {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(e.into());
    }
    print!("{checksum}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pe_must_match_target_and_have_no_clr() {
        let mut bytes = vec![0; 64 + 264];
        bytes[..2].copy_from_slice(b"MZ");
        bytes[60] = 64;
        bytes[64..70].copy_from_slice(b"PE\0\0\x64\x86");
        bytes[64 + 20] = 240;
        bytes[64 + 24..64 + 26].copy_from_slice(&0x20bu16.to_le_bytes());
        assert!(native(&bytes, false));
        assert!(!native(&bytes, true));
        bytes[64 + 23] = 0x20;
        assert!(native(&bytes, true));
        bytes[64 + 248] = 1;
        assert!(!native(&bytes, true));
        bytes[60..64].fill(255);
        assert!(!native(&bytes, true));
        assert!(!native(&bytes[..63], false));
    }

    #[test]
    fn profile_strings_in_both_encodings_are_rejected() {
        let path = r"D:\UsErS\someone\.cargo";
        let wide = path.encode_utf16().flat_map(u16::to_le_bytes).collect();
        for bytes in [wide, path.as_bytes().to_vec()] {
            assert!(check_paths(&Files::from([("test".into(), bytes)])).is_err());
        }
        assert!(check_paths(&Files::from([("test".into(), b"/veya/src".to_vec())])).is_ok());
    }

    #[test]
    fn deterministic_zip_covers_each_payload() -> Result<()> {
        let files = Files::from([("LICENSE".into(), b"abc".to_vec())]);
        let bytes = archive(files.clone())?;
        assert_eq!(bytes, archive(files)?);
        let mut zip = zip::ZipArchive::new(Cursor::new(bytes))?;
        assert_eq!(zip.len(), 2);
        let mut sums = String::new();
        zip.by_name(&format!("{STEM}/SHA256SUMS"))?
            .read_to_string(&mut sums)?;
        assert_eq!(sums, format!("{}  LICENSE\n", digest(b"abc")));
        Ok(())
    }
}
