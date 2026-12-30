//! Read the external initializer references used by Veya exports without
//! loading ONNX Runtime, running a graph or following arbitrary file names.
use crate::{Files, Result, directory, read, read_limited};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::PathBuf;

pub(super) struct Model {
    pub dir: PathBuf,
    pub notice: PathBuf,
}

pub(super) type Weights = BTreeMap<String, (File, u64)>;

fn varint(input: &mut &[u8]) -> Result<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let (&byte, tail) = input.split_first().ok_or("Truncated ONNX field")?;
        *input = tail;
        if shift == 63 && byte > 1 {
            break;
        }
        value |= u64::from(byte & 127) << shift;
        if byte & 128 == 0 {
            return Ok(value);
        }
    }
    Err("Invalid ONNX field".into())
}

// Collect one repeated, length-delimited protobuf field. Skip other fields
// without copying their data. Only descend through the fixed schema below.
fn messages(mut input: &[u8], number: u64) -> Result<Vec<&[u8]>> {
    let mut values = Vec::new();
    while !input.is_empty() {
        let key = varint(&mut input)?;
        let size = match key & 7 {
            0 => {
                varint(&mut input)?;
                continue;
            }
            1 => 8,
            2 => usize::try_from(varint(&mut input)?)?,
            5 => 4,
            _ => return Err("Unsupported ONNX field".into()),
        };
        let (data, rest) = input
            .split_at_checked(size)
            .ok_or("Truncated ONNX message")?;
        if key == ((number << 3) | 2) {
            if values.len() >= 100_000 {
                return Err("Too many ONNX fields".into());
            }
            values.push(data);
        }
        input = rest;
    }
    Ok(values)
}

fn single(input: &[u8], number: u64) -> Result<&[u8]> {
    match messages(input, number)?.as_slice() {
        [value] => Ok(value),
        _ => Err("Missing or repeated ONNX field".into()),
    }
}

fn extents(model: &[u8]) -> Result<BTreeMap<&str, u64>> {
    let mut sizes = BTreeMap::<&str, u64>::new();
    // ModelProto.graph, GraphProto.initializer, TensorProto.external_data.
    for tensor in messages(single(model, 7)?, 5)? {
        let mut fields = BTreeMap::new();
        for pair in messages(tensor, 13)? {
            let key = std::str::from_utf8(single(pair, 1)?)?;
            let value = std::str::from_utf8(single(pair, 2)?)?;
            if fields.insert(key, value).is_some() {
                return Err("Duplicate external tensor attribute".into());
            }
        }
        if fields.is_empty() {
            continue;
        }
        let name = *fields.get("location").ok_or("Missing tensor location")?;
        if !matches!(name, "model.onnx.data" | "scorer.bin") {
            return Err("Unsupported external weight location".into());
        }
        let offset = fields
            .get("offset")
            .ok_or("Missing tensor offset")?
            .parse::<u64>()?;
        let length = fields
            .get("length")
            .ok_or("Missing tensor length")?
            .parse::<u64>()?;
        let end = offset
            .checked_add(length)
            .filter(|&v| length != 0 && v <= (4 << 30))
            .ok_or("Invalid tensor bounds")?;
        let size = sizes.entry(name).or_default();
        *size = (*size).max(end);
    }
    if !sizes.contains_key("model.onnx.data") {
        return Err("Expected a Veya export with external model.onnx.data".into());
    }
    Ok(sizes)
}

impl Model {
    pub(super) fn add(&self, label: &str, files: &mut Files, weights: &mut Weights) -> Result<()> {
        directory(&self.dir)?;
        directory(&self.dir.join("tokenizer"))?;
        let graph = read(&self.dir.join("model.onnx"))?;
        let config = read_limited(&self.dir.join("rl_agent_config.json"), 1 << 20)?;
        let cfg: Value = serde_json::from_slice(&config)?;
        if !cfg.is_object() || cfg.get("option_layout").is_some_and(|v| v != "sequential") {
            return Err("Expected a sequential Veya agent configuration".into());
        }
        let tokenizer = read_limited(&self.dir.join("tokenizer/tokenizer.json"), 128 << 20)?;
        if !serde_json::from_slice::<Value>(&tokenizer)?["model"].is_object() {
            return Err("Missing tokenizer model".into());
        }
        let notice = read_limited(&self.notice, 1 << 20)?;
        if std::str::from_utf8(&notice)?.trim().is_empty() {
            return Err("Expected a model attribution notice".into());
        }
        let root = format!("models/{label}");
        let special = "tokenizer/tokenizer_config.json";
        for path in [
            self.dir.join(special),
            self.dir.join("tokenizer_config.json"),
        ] {
            if path.try_exists()? {
                let config = read_limited(&path, 1 << 20)?;
                if !serde_json::from_slice::<Value>(&config)?.is_object() {
                    return Err("Expected a tokenizer configuration object".into());
                }
                files.insert(format!("{root}/{special}"), config);
                break;
            }
        }
        for (name, size) in extents(&graph)? {
            let path = self.dir.join(name);
            let mut options = File::options();
            options.read(true);
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                options.share_mode(1);
            }
            if !path.symlink_metadata()?.is_file() {
                return Err(format!("Expected a regular file at {}", path.display()).into());
            }
            let input = options.open(&path)?;
            if input.metadata()?.len() != size {
                return Err(format!("Incorrect weight file length for {label}/{name}").into());
            }
            weights.insert(format!("{root}/{name}"), (input, size));
        }
        files.insert(format!("{root}/model.onnx"), graph);
        files.insert(format!("{root}/rl_agent_config.json"), config);
        files.insert(format!("{root}/tokenizer/tokenizer.json"), tokenizer);
        files.insert(format!("{root}/NOTICE.txt"), notice);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(key: u8, data: &[u8]) -> Vec<u8> {
        [vec![key << 3 | 2, data.len() as u8], data.to_vec()].concat()
    }

    fn sample(name: &str, length: &str) -> Vec<u8> {
        let mut tensor = Vec::new();
        for (k, v) in [("location", name), ("offset", "17"), ("length", length)] {
            let pair = [field(1, k.as_bytes()), field(2, v.as_bytes())].concat();
            tensor.extend(field(13, &pair));
        }
        field(7, &field(5, &tensor))
    }

    #[test]
    fn only_the_effective_special_token_config_is_packaged() -> Result<()> {
        use std::{fs, process};
        let base =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tmp/pack-worker-tests");
        fs::create_dir_all(&base)?;
        let dir = base.join(process::id().to_string());
        fs::create_dir(&dir)?;
        fs::create_dir(dir.join("tokenizer"))?;
        let model = Model {
            dir: dir.clone(),
            notice: dir.join("NOTICE.txt"),
        };
        fs::write(&model.notice, "fixture")?;
        fs::write(dir.join("model.onnx"), sample("model.onnx.data", "5"))?;
        fs::write(dir.join("model.onnx.data"), [0; 22])?;
        fs::write(dir.join("rl_agent_config.json"), "{}")?;
        fs::write(dir.join("tokenizer/tokenizer.json"), r#"{"model":{}}"#)?;
        let key = "models/english/tokenizer/tokenizer_config.json";
        let package = || -> Result<Files> {
            let mut files = Files::new();
            model.add("english", &mut files, &mut Weights::new())?;
            Ok(files)
        };
        assert!(!package()?.contains_key(key));
        let fallback = br#"{"mask_token":"<mask>"}"#;
        fs::write(dir.join("tokenizer_config.json"), fallback)?;
        assert_eq!(package()?[key], fallback);
        let path = dir.join("tokenizer/tokenizer_config.json");
        fs::write(&path, "[]")?;
        assert!(package().is_err());
        let nested = br#"{ "mask_token": "[MASK]" }"#;
        fs::write(path, nested)?;
        let files = package()?;
        assert_eq!(files[key], nested);
        assert!(!files.contains_key("models/english/tokenizer_config.json"));
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn only_known_bounded_external_data_is_packaged() {
        let graph = sample("model.onnx.data", "5");
        assert_eq!(extents(&graph).unwrap()["model.onnx.data"], 22);
        assert!(extents(&sample("../model.onnx.data", "5")).is_err());
        assert!(extents(&sample("model.onnx.data", "0")).is_err());
        assert!(extents(&sample("model.onnx.data", "18446744073709551615")).is_err());
        assert!(extents(&graph[..graph.len() - 1]).is_err());
        assert!(extents(&[255; 12]).is_err());
    }
}
