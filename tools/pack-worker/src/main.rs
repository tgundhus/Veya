//! Assemble the offline Windows worker from an allowlist without executing inputs.
#![forbid(unsafe_code)]

mod models;
mod standalone;
mod tools;

use models::{Model, Weights};
use regex::bytes::Regex;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::env;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, Write};
use std::path::{Path, PathBuf};
use zip::{CompressionMethod, DateTime, ZipWriter, write::SimpleFileOptions};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Files = BTreeMap<String, Vec<u8>>;
const STEM: &str = "veya-rust-windows-x64-rc4";
const USAGE: &str = "pack-veya-worker --output DIR [--tools DIR]
  (--runtime DIR | --worker EXE --onnx NUGET_DIR --vc-runtime DIR)
  [--model DIR --model-notice FILE [--multilingual DIR --multilingual-notice FILE]]";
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
    read_limited(path, LIMIT)
}

fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let metadata = path
        .symlink_metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !metadata.is_file() || !(1..=limit).contains(&metadata.len()) {
        return Err(format!("Invalid package input {}", path.display()).into());
    }
    let mut data = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut data)?;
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

fn directory(dir: &Path) -> Result<()> {
    if !dir.symlink_metadata()?.is_dir() {
        return Err(format!("Expected a directory at {}", dir.display()).into());
    }
    Ok(())
}

enum Source {
    Runtime(PathBuf),
    Local {
        worker: PathBuf,
        onnx: PathBuf,
        vc: PathBuf,
    },
}

struct Options {
    source: Source,
    output: PathBuf,
    binaries: Option<PathBuf>,
    english: Option<Model>,
    multilingual: Option<Model>,
}

fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Options> {
    let mut paths = BTreeMap::new();
    while let Some(arg) = args.next() {
        let flag = arg.into_string().map_err(|_| USAGE)?;
        let value = args
            .next()
            .filter(|s| !s.is_empty() && !s.to_string_lossy().starts_with("--"))
            .ok_or(USAGE)?;
        if paths.insert(flag, PathBuf::from(value)).is_some() {
            return Err(USAGE.into());
        }
    }
    let source = match paths.remove("--runtime") {
        Some(dir) => Source::Runtime(dir),
        None => Source::Local {
            worker: paths.remove("--worker").ok_or(USAGE)?,
            onnx: paths.remove("--onnx").ok_or(USAGE)?,
            vc: paths.remove("--vc-runtime").ok_or(USAGE)?,
        },
    };
    let mut model = |flag: &str| -> Result<Option<Model>> {
        match (paths.remove(flag), paths.remove(&format!("{flag}-notice"))) {
            (None, None) => Ok(None),
            (Some(dir), Some(notice)) => Ok(Some(Model { dir, notice })),
            _ => Err(format!("Pair {flag} DIR with {flag}-notice FILE").into()),
        }
    };
    let english = model("--model")?;
    let multilingual = model("--multilingual")?;
    if multilingual.is_some() && english.is_none() {
        return Err("Include --model before adding a multilingual export".into());
    }
    let output = paths.remove("--output").ok_or(USAGE)?;
    let binaries = paths.remove("--tools");
    if !paths.is_empty() {
        return Err(USAGE.into());
    }
    Ok(Options {
        source,
        output,
        binaries,
        english,
        multilingual,
    })
}

fn collect(options: &Options) -> Result<(Files, Weights)> {
    let (worker, library, vc) = match &options.source {
        Source::Runtime(dir) => {
            directory(dir)?;
            (
                dir.join("veya-worker.exe"),
                dir.join("onnxruntime.dll"),
                dir,
            )
        }
        Source::Local { worker, onnx, vc } => {
            directory(onnx)?;
            directory(vc)?;
            (
                worker.clone(),
                onnx.join("runtimes/win-x64/native/onnxruntime.dll"),
                vc,
            )
        }
    };
    let mut files = Files::new();
    let worker = read(&worker)?;
    if !native(&worker, false) {
        return Err("Expected a native x64 worker".into());
    }
    files.insert("runtime/veya-worker.exe".into(), worker);
    if let Some(dir) = &options.binaries {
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
        let data = if name == "onnxruntime.dll" {
            read(&library)?
        } else {
            read(&vc.join(name))?
        };
        if !native(&data, true) || digest(&data) != pin {
            return Err(format!("Unexpected library {name}. Review the runtime pins.").into());
        }
        files.insert(format!("runtime/{name}"), data);
    }
    match &options.source {
        Source::Runtime(dir) => runtime_notices(&dir.join("Notices"), &mut files)?,
        Source::Local { onnx, .. } => standalone::notices(onnx, &mut files)?,
    }
    let mut weights = Weights::new();
    let mut guide = include_str!("../README.md.in").to_owned();
    if let Some(model) = &options.english {
        model.add("english", &mut files, &mut weights)?;
        guide.push_str("\n## Included checkpoints\n\nUse the absolute path to models/english for --model. See the [English notice](models/english/NOTICE.txt).\n");
    }
    if let Some(model) = &options.multilingual {
        model.add("multilingual", &mut files, &mut weights)?;
        guide.push_str("For automatic language routing, pass the absolute path to models/multilingual with --multilingual. See the [multilingual notice](models/multilingual/NOTICE.txt).\n");
    }
    add_docs(&mut files, guide, options.binaries.is_some())?;
    check_paths(&files)?;
    Ok((files, weights))
}

fn runtime_notices(notices: &Path, files: &mut Files) -> Result<()> {
    directory(notices)?;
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
    Ok(())
}

fn add_docs(files: &mut Files, mut guide: String, with_tools: bool) -> Result<()> {
    files.insert(
        "LICENSE".into(),
        include_bytes!("../../../LICENSE").to_vec(),
    );
    if with_tools {
        let notices = tools::notices(Some(std::str::from_utf8(
            &files["Notices/Rust-crates.txt"],
        )?))?;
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
    Ok(())
}

fn archive<W: Write + Seek>(files: Files, weights: Weights, output: W) -> Result<W> {
    let mut zip = ZipWriter::new(output);
    let options = SimpleFileOptions::default()
        .last_modified_time(DateTime::default())
        .compression_method(CompressionMethod::Deflated)
        .compression_level(Some(6))
        .unix_permissions(0o644);
    let mut hashes = BTreeMap::new();
    for (name, data) in files {
        let mode = if name.ends_with(".exe") { 0o755 } else { 0o644 };
        zip.start_file(format!("{STEM}/{name}"), options.unix_permissions(mode))?;
        zip.write_all(&data)?;
        hashes.insert(name, digest(&data));
    }
    let mut buffer = vec![0; 256 * 1024];
    for (name, (mut input, size)) in weights {
        let stored = SimpleFileOptions::default()
            .last_modified_time(DateTime::default())
            .compression_method(CompressionMethod::Stored)
            .large_file(size >= u64::from(u32::MAX))
            .unix_permissions(0o644);
        zip.start_file(format!("{STEM}/{name}"), stored)?;
        let mut hash = Sha256::new();
        let mut left = size;
        while left != 0 {
            let count = left.min(buffer.len() as u64) as usize;
            input.read_exact(&mut buffer[..count])?;
            hash.update(&buffer[..count]);
            zip.write_all(&buffer[..count])?;
            left -= count as u64;
        }
        if input.read(&mut buffer[..1])? != 0 {
            return Err(format!("{name} changed during packaging").into());
        }
        hashes.insert(name, format!("{:x}", hash.finalize()));
    }
    zip.start_file(format!("{STEM}/SHA256SUMS"), options)?;
    for (name, hash) in hashes {
        writeln!(zip, "{hash}  {name}")?;
    }
    Ok(zip.finish()?)
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1);
    if args.len() == 1
        && matches!(
            env::args_os().nth(1).as_deref().and_then(|s| s.to_str()),
            Some("-h" | "--help")
        )
    {
        println!("{USAGE}");
        return Ok(());
    }
    let options = parse(args)?;
    let out = &options.output;
    let name = format!("{STEM}.zip");
    fs::create_dir_all(out)?;
    let path = out.join(&name);
    let sidecar = out.join(format!("{name}.sha256"));
    if path.try_exists()? || sidecar.try_exists()? {
        return Err("Choose a fresh output directory to preserve the existing release".into());
    }
    let (files, weights) = collect(&options)?;
    // Never replace an existing distribution. Roll back only files created here.
    let mut file = File::create_new(&path)?;
    let write = || -> Result<String> {
        archive(files, weights, BufWriter::new(&mut file))?.flush()?;
        file.sync_all()?;
        file.rewind()?;
        let mut hash = Sha256::new();
        io::copy(&mut file, &mut hash)?;
        let checksum = format!("{:x}  {name}\n", hash.finalize());
        let mut sum = File::create_new(&sidecar)?;
        if let Err(e) = sum
            .write_all(checksum.as_bytes())
            .and_then(|_| sum.sync_all())
        {
            drop(sum);
            let _ = fs::remove_file(&sidecar);
            return Err(e.into());
        }
        Ok(checksum)
    };
    let result = write();
    drop(file);
    let checksum = result.inspect_err(|_| {
        let _ = fs::remove_file(path);
    })?;
    print!("{checksum}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn either_prepared_runtime_or_complete_independent_sources() {
        let args = |s: &str| parse(s.split_whitespace().map(OsString::from));
        let local = "--worker worker --onnx nuget --vc-runtime vc --output dist";
        assert!(matches!(args(local).unwrap().source, Source::Local { .. }));
        assert!(matches!(
            args("--runtime deps --output dist").unwrap().source,
            Source::Runtime(_)
        ));
        assert!(args(&format!("{local} --model en --model-notice notice --multilingual multi --multilingual-notice notice")).is_ok());
        for extra in [
            "--runtime deps",
            "--model en",
            "--model-notice notice",
            "--multilingual m --multilingual-notice n",
            "--worker duplicate",
            "--tools --output",
        ] {
            assert!(args(&format!("{local} {extra}")).is_err());
        }
        assert!(args("--worker worker --onnx nuget --output dist").is_err());
    }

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
        let pack = |files| archive(files, Weights::new(), Cursor::new(Vec::new()));
        let bytes = pack(files.clone())?.into_inner();
        assert_eq!(bytes, pack(files)?.into_inner());
        let mut zip = zip::ZipArchive::new(Cursor::new(bytes))?;
        assert_eq!(zip.len(), 2);
        let mut sums = String::new();
        zip.by_name(&format!("{STEM}/SHA256SUMS"))?
            .read_to_string(&mut sums)?;
        assert_eq!(sums, format!("{}  LICENSE\n", digest(b"abc")));
        Ok(())
    }

    #[test]
    fn streamed_payloads_are_accounted_for_and_length_checked() -> Result<()> {
        let bytes = include_bytes!("../../../LICENSE");
        let pack = |size: u64| -> Result<Vec<u8>> {
            let input = File::open(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../LICENSE"))?;
            let weights = Weights::from([("models/english/model.onnx.data".into(), (input, size))]);
            Ok(archive(Files::new(), weights, Cursor::new(Vec::new()))?.into_inner())
        };
        let size = bytes.len() as u64;
        assert!(pack(size - 1).is_err());
        assert!(pack(size + 1).is_err());
        let mut zip = zip::ZipArchive::new(Cursor::new(pack(size)?))?;
        let mut sums = String::new();
        zip.by_name(&format!("{STEM}/SHA256SUMS"))?
            .read_to_string(&mut sums)?;
        assert_eq!(
            sums,
            format!("{}  models/english/model.onnx.data\n", digest(bytes))
        );
        Ok(())
    }
}
