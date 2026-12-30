//! The exporter's scorer.bin is the only mutable tensor file. Cross-check
//! its index against ONNX logits before training and after writing the model.
use crate::{Result, dataset::Item, fit::Sample};
use ort::{environment::Environment, session::Session, value::TensorRef};
use serde::Deserialize;
use std::{
    fs,
    ops::Range,
    path::{Path, PathBuf},
};

#[derive(Deserialize)]
struct Slice {
    file: String,
    offset: usize,
    length: usize,
}

impl Slice {
    fn range(self, expected: usize, len: usize) -> Result<Range<usize>> {
        let end = self
            .offset
            .checked_add(self.length)
            .ok_or("invalid scorer offset")?;
        if self.file != "scorer.bin"
            || self.length != expected * 4
            || !self.offset.is_multiple_of(4)
            || end > len
        {
            return Err("invalid scorer index".into());
        }
        Ok(self.offset..end)
    }
}

#[derive(Deserialize)]
struct Tensors {
    #[serde(rename = "scorer.3.weight")]
    projection: Slice,
    #[serde(rename = "scorer.3.bias")]
    bias: Slice,
}
#[derive(Deserialize)]
struct Index {
    hidden_size: usize,
    weights: Tensors,
}

pub(crate) struct Head {
    pub weights: Vec<f32>,
    pub bias: f32,
    raw: Vec<u8>,
    range: Range<usize>,
}

fn regular(dir: &Path, name: &str) -> Result<PathBuf> {
    let path = dir.join(name);
    let metadata = path.symlink_metadata()?;
    if !metadata.is_file() || metadata.len() == 0 {
        return Err(format!("expected regular file {name}").into());
    }
    Ok(path)
}

fn bounded(dir: &Path, name: &str) -> Result<Vec<u8>> {
    let path = regular(dir, name)?;
    if path.metadata()?.len() > 1024 * 1024 {
        return Err("unexpectedly large training metadata or projection".into());
    }
    Ok(fs::read(path)?)
}

const TOKENIZER_CONFIG: &str = "tokenizer/tokenizer_config.json";

// Use the same special-token definitions during encoding and after publication.
pub(crate) fn tokenizer_config(dir: &Path) -> Result<Option<PathBuf>> {
    for name in [TOKENIZER_CONFIG, "tokenizer_config.json"] {
        if dir.join(name).try_exists()? {
            let path = regular(dir, name)?;
            if path.metadata()?.len() > 1 << 20 {
                return Err("tokenizer configuration exceeds 1 MiB".into());
            }
            return Ok(Some(path));
        }
    }
    Ok(None)
}

impl Head {
    pub fn open(dir: &Path) -> Result<Self> {
        Self::parse(&bounded(dir, "training.json")?, bounded(dir, "scorer.bin")?)
    }

    fn parse(metadata: &[u8], raw: Vec<u8>) -> Result<Self> {
        let index: Index = serde_json::from_slice(metadata)?;
        if !(1..=16384).contains(&index.hidden_size) {
            return Err("invalid hidden size".into());
        }
        let range = index
            .weights
            .projection
            .range(index.hidden_size, raw.len())?;
        let bias = index.weights.bias.range(1, raw.len())?;
        if range.start < bias.end && bias.start < range.end {
            return Err("overlapping scorer parameters".into());
        }
        let weights: Vec<_> = raw[range.clone()]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let bias = f32::from_le_bytes(raw[bias].try_into()?);
        if !bias.is_finite() || weights.iter().any(|x| !x.is_finite()) {
            return Err("non-finite scorer weights".into());
        }
        Ok(Self {
            weights,
            bias,
            raw,
            range,
        })
    }

    pub fn save(mut self, source: &Path, dest: &Path, share: bool) -> Result<()> {
        fs::create_dir(dest.join("tokenizer"))?;
        if let Some(config) = tokenizer_config(source)? {
            fs::copy(config, dest.join(TOKENIZER_CONFIG))?;
        }
        for name in [
            "model.onnx",
            "model.train.onnx",
            "rl_agent_config.json",
            "tokenizer/tokenizer.json",
            "training.json",
            "model.onnx.data",
        ] {
            let from = regular(source, name)?;
            let to = dest.join(name);
            if name == "model.onnx.data" && share {
                fs::hard_link(from, to)?;
            } else {
                fs::copy(from, to)?;
            }
        }
        for (value, bytes) in self
            .weights
            .iter()
            .zip(self.raw[self.range].as_chunks_mut::<4>().0)
        {
            bytes.copy_from_slice(&value.to_le_bytes());
        }
        fs::write(dest.join("scorer.bin"), self.raw)?;
        Ok(())
    }
}

pub(crate) fn session(
    environment: &Environment,
    dir: &Path,
    threads: usize,
    training: bool,
) -> Result<Session> {
    let graph = if training {
        "model.train.onnx"
    } else {
        "model.onnx"
    };
    Ok(Session::builder(environment)?
        .with_intra_threads(threads)?
        .with_inter_threads(1)?
        .with_parallel_execution(false)?
        .with_config_entry("session.force_spinning_stop", "1")?
        .commit_from_file(regular(dir, graph)?)?)
}

fn forward(
    session: &mut Session,
    row: &Item,
    hidden: Option<usize>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let width = row.ids.len();
    let count = row.positions.len();
    if !(2..=128).contains(&count)
        || row.target.len() != count
        || !(1..=4096).contains(&width)
        || row.positions.iter().any(|&m| m < 0 || m as usize >= width)
        || row.target.iter().any(|t| !(0.0..=1.0).contains(t))
        || (row.target.iter().sum::<f32>() - 1.).abs() > 1e-4
    {
        return Err("invalid marker positions or targets".into());
    }
    let attention = vec![1_i64; width];
    let markers = vec![true; count];
    let qtype = [row.qtype];
    let outputs = session.run(ort::inputs! {
        "input_ids"=> TensorRef::from_array_view(([1,width],row.ids.as_slice()))?,
        "attention_mask"=> TensorRef::from_array_view(([1,width],attention.as_slice()))?,
        "marker_pos"=> TensorRef::from_array_view(([1,count],row.positions.as_slice()))?,
        "marker_mask"=> TensorRef::from_array_view(([1,count],markers.as_slice()))?,
        "qtype"=> TensorRef::from_array_view(([1],qtype.as_slice()))?,
    })?;
    let extract = |name: &str, expected: &[i64]| -> Result<Vec<f32>> {
        let (shape, values) = outputs
            .get(name)
            .ok_or("missing expected graph output")?
            .try_extract_tensor::<f32>()?;
        if &shape[..] != expected || values.iter().any(|x| !x.is_finite()) {
            return Err("invalid graph output".into());
        }
        Ok(values.to_vec())
    };
    let logits = extract("logits", &[1, count as i64])?;
    let features = match hidden {
        None => vec![],
        Some(d) => extract("scorer_features", &[1, count as i64, d as i64])?,
    };
    Ok((logits, features))
}

fn compare(logits: &[f32], row: &Sample, head: &Head) -> Result<()> {
    let expected = row.logits(&head.weights, head.bias);
    if expected.len() != logits.len()
        || logits
            .iter()
            .zip(expected)
            .any(|(&a, b)| (a as f64 - b).abs() > 1e-3 + 1e-4 * b.abs())
    {
        return Err("exported scores do not match the advertised feature projection".into());
    }
    Ok(())
}

pub(crate) fn check(session: &mut Session, item: &Item, row: &Sample, head: &Head) -> Result<()> {
    let (logits, _) = forward(session, item, None)?;
    compare(&logits, row, head)
}

pub(crate) fn encode(
    session: &mut Session,
    head: &Head,
    items: &[Item],
    budget: &mut usize,
) -> Result<Vec<Sample>> {
    if items.is_empty() {
        return Err("empty training or validation set".into());
    }
    let mut results = Vec::new();
    for item in items {
        let size = head.weights.len() * item.positions.len() * 4;
        *budget = budget
            .checked_sub(size)
            .ok_or("feature cache exceeded 512 MiB")?;
        let (logits, features) = forward(session, item, Some(head.weights.len()))?;
        let row = Sample {
            features,
            target: item.target.clone(),
            qtype: item.qtype,
        };
        compare(&logits, &row, head)?;
        results.push(row);
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_special_tokens_match_inference_lookup() -> Result<()> {
        let source = tempfile::tempdir()?;
        let dir = source.path();
        fs::create_dir(dir.join("tokenizer"))?;
        for name in [
            "model.onnx",
            "model.train.onnx",
            "model.onnx.data",
            "tokenizer/tokenizer.json",
            "training.json",
            "rl_agent_config.json",
        ] {
            fs::write(dir.join(name), b"{}")?;
        }
        for name in [None, Some("tokenizer_config.json"), Some(TOKENIZER_CONFIG)] {
            if let Some(name) = name {
                fs::write(dir.join(name), format!(r#"{{"source":"{name}"}}"#))?;
            }
            let inference = laya::ModelArtifacts::from_directory(dir, None)?;
            let source_config = tokenizer_config(dir)?;
            assert_eq!(source_config, inference.tokenizer_config_path);
            let dest = tempfile::tempdir()?;
            Head {
                weights: vec![1.],
                bias: 0.,
                raw: vec![0; 8],
                range: 0..4,
            }
            .save(dir, dest.path(), false)?;
            let saved = laya::ModelArtifacts::from_directory(dest.path(), None)?;
            assert_eq!(
                saved.tokenizer_config_path.map(fs::read).transpose()?,
                source_config.map(fs::read).transpose()?
            );
            assert!(!dest.path().join("tokenizer_config.json").exists());
        }
        Ok(())
    }

    #[test]
    fn refuses_overlapping_or_redirected_parameters() {
        let mut idx = serde_json::json!({"hidden_size":1,"weights":{
            "scorer.3.weight":{"offset":0,"length":4,"file":"scorer.bin"},
            "scorer.3.bias":{"offset":0,"length":4,"file":"scorer.bin"}}});
        let valid = |idx: &serde_json::Value| {
            Head::parse(&serde_json::to_vec(idx).unwrap(), vec![0; 8]).is_ok()
        };
        assert!(!valid(&idx));
        idx["weights"]["scorer.3.bias"]["offset"] = 4.into();
        assert!(valid(&idx));
        idx["weights"]["scorer.3.weight"]["file"] = "../scorer.bin".into();
        assert!(!valid(&idx));
    }
}
