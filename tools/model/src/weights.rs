//! Read only the SafeTensors index up front. Write ONNX external data a tensor
//! at a time so large embeddings do not require a second full checkpoint in RAM.

use crate::Result;
use half::{bf16, f16};
use safetensors::tensor::{Dtype, Metadata};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const DATA: &str = "model.onnx.data";
const SCORER: &str = "scorer.bin";
const MAX_HEADER: u64 = 16 << 20;
const BLOCK: usize = 65536;

pub struct Weights {
    source: File,
    base: u64,
    index: Metadata,
    used: HashSet<String>,
    data: Sink,
    scorer: Option<Sink>,
    train_index: Value,
}

struct Sink {
    name: &'static str,
    writer: BufWriter<File>,
    position: u64,
}

pub struct External {
    pub dims: Vec<i64>,
    pub filename: &'static str,
    pub offset: u64,
    pub length: u64,
    pub scale: Option<f32>,
}

impl Sink {
    fn open(dir: &Path, name: &'static str) -> Result<Self> {
        Ok(Self {
            name,
            writer: BufWriter::new(File::create_new(dir.join(name))?),
            position: 0,
        })
    }
    fn finish(mut self) -> Result<()> {
        self.writer.flush()?;
        if self.writer.get_ref().metadata()?.len() != self.position {
            return Err("external data size mismatch".into());
        }
        Ok(())
    }
}

fn decode(dtype: Dtype, raw: &[u8], out: &mut Vec<f32>) -> Result<()> {
    out.clear();
    match dtype {
        Dtype::F16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&v| f16::from_le_bytes(v).to_f32()),
        ),
        Dtype::BF16 => out.extend(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|&v| bf16::from_le_bytes(v).to_f32()),
        ),
        Dtype::F32 => out.extend(
            raw.as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        ),
        _ => return Err("expected F32, BF16 or F16 weights".into()),
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err("nonfinite model weight".into());
    }
    Ok(())
}

fn transfer(
    source: &mut File,
    sink: &mut Sink,
    dtype: Dtype,
    size: usize,
    quantize: bool,
) -> Result<Option<f32>> {
    let mut raw = vec![0u8; BLOCK];
    let mut values = Vec::with_capacity(BLOCK / 2);
    let mut bytes = Vec::with_capacity(BLOCK * 2);
    let mut scale = None;
    if quantize {
        // A single symmetric weight scale per matrix matches DynamicQuantizeLinear.
        // Scan twice instead of materializing each matrix in memory.
        let start = source.stream_position()?;
        let mut peak = 0f32;
        let mut remaining = size;
        while remaining > 0 {
            let len = remaining.min(BLOCK);
            source.read_exact(&mut raw[..len])?;
            decode(dtype, &raw[..len], &mut values)?;
            for v in &values {
                peak = peak.max(v.abs());
            }
            remaining -= len;
        }
        scale = Some(if peak == 0.0 {
            1.0
        } else {
            (peak / 127.0).max(f32::MIN_POSITIVE)
        });
        source.seek(SeekFrom::Start(start))?;
    }
    let mut remaining = size;
    while remaining > 0 {
        let len = remaining.min(BLOCK);
        source.read_exact(&mut raw[..len])?;
        decode(dtype, &raw[..len], &mut values)?;
        bytes.clear();
        if let Some(scale) = scale {
            bytes.extend(
                values
                    .iter()
                    .map(|v| (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8 as u8),
            );
        } else {
            bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        }
        sink.writer.write_all(&bytes)?;
        sink.position += bytes.len() as u64;
        remaining -= len;
    }
    Ok(scale)
}

impl Weights {
    pub fn open(path: &Path, dir: &Path, training: bool) -> Result<Self> {
        let mut source = File::open(path)?;
        let mut size = [0u8; 8];
        source.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        if !(2..=MAX_HEADER).contains(&size) {
            return Err("invalid SafeTensors header length".into());
        }
        let mut json = vec![0; size as usize];
        source.read_exact(&mut json)?;
        let index: Metadata = serde_json::from_slice(&json)?;
        let base = size + 8;
        if source.metadata()?.len().checked_sub(base) != Some(index.data_len() as u64) {
            return Err("incomplete or trailing SafeTensors payload".into());
        }
        Ok(Self {
            source,
            base,
            index,
            used: HashSet::new(),
            data: Sink::open(dir, DATA)?,
            scorer: if training {
                Some(Sink::open(dir, SCORER)?)
            } else {
                None
            },
            train_index: json!({}),
        })
    }
    pub fn has(&self, name: &str) -> bool {
        self.index.info(name).is_some()
    }
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self
            .index
            .info(name)
            .ok_or_else(|| format!("missing tensor {name}"))?
            .shape)
    }
    pub fn emit(&mut self, name: &str, quantize: bool) -> Result<External> {
        let info = self
            .index
            .info(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if !self.used.insert(name.to_owned()) {
            return Err(format!("duplicate weight {name}").into());
        }
        let (from, to) = info.data_offsets;
        if info.shape.contains(&0) || info.shape.len() > 2 || from == to {
            return Err(format!("unexpected shape for {name}").into());
        }
        self.source.seek(SeekFrom::Start(self.base + from as u64))?;
        let trainable =
            self.scorer.is_some() && matches!(name, "scorer.3.weight" | "scorer.3.bias");
        let sink = if trainable {
            self.scorer.as_mut().ok_or("missing scorer")?
        } else {
            &mut self.data
        };
        let offset = sink.position;
        let scale = transfer(
            &mut self.source,
            sink,
            info.dtype,
            to - from,
            quantize && !trainable,
        )?;
        let length = sink.position - offset;
        if trainable {
            self.train_index[name] = json!({"file":SCORER,"offset":offset,"length":length});
        }
        Ok(External {
            dims: info.shape.iter().map(|v| *v as i64).collect(),
            filename: sink.name,
            offset,
            length,
            scale,
        })
    }
    pub fn finish(self, dir: &Path, hidden: u64) -> Result<()> {
        // Temperature belongs to the postprocessor in rl_agent_config.json.
        for name in self.index.offset_keys() {
            if name != "temperature" && !self.used.contains(&name) {
                return Err(format!("unexpected checkpoint weight {name}").into());
            }
        }
        if self.shape("scorer.3.weight")? != [1, hidden as usize]
            || self.shape("scorer.3.bias")? != [1]
        {
            return Err("unexpected scorer dimensions".into());
        }
        self.data.finish()?;
        if let Some(sink) = self.scorer {
            sink.finish()?;
            let meta = json!({"hidden_size":hidden,"weights":self.train_index});
            serde_json::to_writer_pretty(File::create_new(dir.join("training.json"))?, &meta)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_bad_payload_and_nonfinite_weights() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("checkpoint");
        let header = br#"{"x":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header);
        std::fs::write(&p, &data).unwrap();
        assert!(Weights::open(&p, d.path(), false).is_err());
        data.extend([0, 0, 0, 124]);
        std::fs::write(&p, &data).unwrap();
        let mut w = Weights::open(&p, d.path(), false).unwrap();
        assert!(w.emit("x", false).is_err());
        assert!(w.emit("missing", false).is_err());
    }
}
