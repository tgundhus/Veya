//! Private binary transport for clients that prepare the five sequential ONNX
//! tensors themselves. This mode has no tokenizer, router or prediction cache.

use std::io::{self, BufRead, Read, Write};
use std::ops::RangeInclusive;

use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::{DynValue, Outlet, TensorElementType, TensorRef};

use super::Settings;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn dimension(input: &mut impl Read, bounds: RangeInclusive<usize>) -> Result<usize> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    let size = u32::from_le_bytes(bytes) as usize;
    if !bounds.contains(&size) {
        return Err("invalid tensor dimension".into());
    }
    Ok(size)
}

fn integers(input: &mut impl Read, count: usize) -> io::Result<Vec<i64>> {
    // Decode in blocks so even a maximum-size tensor needs no second full copy.
    let mut values = Vec::with_capacity(count);
    let mut block = [0_u8; 8192];
    while values.len() < count {
        let cells = (count - values.len()).min(block.len() / 8);
        let bytes = &mut block[..cells * 8];
        input.read_exact(bytes)?;
        values.extend(
            bytes
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(i64::from_le_bytes),
        );
    }
    Ok(values)
}

struct Batch {
    rows: usize,
    width: usize,
    columns: usize,
    input_ids: Vec<i64>,
    attention_mask: Vec<i64>,
    marker_pos: Vec<i64>,
    marker_mask: Vec<bool>,
    qtype: Vec<i64>,
}

impl Batch {
    fn read(input: &mut impl BufRead) -> Result<Option<Self>> {
        // EOF between frames is the only clean shutdown. read_exact below
        // rejects even a partial first dimension as a broken exchange.
        if input.fill_buf()?.is_empty() {
            return Ok(None);
        }
        let rows = dimension(input, 1..=256)?;
        let width = dimension(input, 1..=4096)?;
        let columns = dimension(input, 2..=128)?;
        let input_ids = integers(input, rows * width)?;
        let attention_mask = integers(input, rows * width)?;
        let marker_pos = integers(input, rows * columns)?;
        let mut mask = vec![0_u8; rows * columns];
        input.read_exact(&mut mask)?;
        let qtype = integers(input, rows)?;
        if input_ids.iter().any(|&token| token < 0)
            || attention_mask.iter().any(|value| !(0..=1).contains(value))
            || mask.iter().any(|&value| value > 1)
            || qtype.iter().any(|value| !(0..=2).contains(value))
        {
            return Err("invalid input tensor".into());
        }
        for row in 0..rows {
            let range = row * columns..(row + 1) * columns;
            if !mask[range.clone()].contains(&1) {
                return Err("missing active marker".into());
            }
            for index in range {
                // The graph gathers every index before it applies marker_mask.
                let position = usize::try_from(marker_pos[index])?;
                if position >= width
                    || (mask[index] == 1 && attention_mask[row * width + position] == 0)
                {
                    return Err("invalid marker position".into());
                }
            }
        }
        Ok(Some(Self {
            rows,
            width,
            columns,
            input_ids,
            attention_mask,
            marker_pos,
            marker_mask: mask.into_iter().map(|flag| flag == 1).collect(),
            qtype,
        }))
    }

    fn run(&self, session: &mut Session) -> Result<Vec<u8>> {
        let tokens = [self.rows, self.width];
        let markers = [self.rows, self.columns];
        let outputs = session.run(ort::inputs! {
            "input_ids" => TensorRef::from_array_view((tokens, self.input_ids.as_slice()))?,
            "attention_mask" => TensorRef::from_array_view((tokens, self.attention_mask.as_slice()))?,
            "marker_pos" => TensorRef::from_array_view((markers, self.marker_pos.as_slice()))?,
            "marker_mask" => TensorRef::from_array_view((markers, self.marker_mask.as_slice()))?,
            "qtype" => TensorRef::from_array_view(([self.rows], self.qtype.as_slice()))?,
        })?;
        let logits = matrix(outputs.get("logits"), self.rows, self.columns)?;
        let actions = matrix(outputs.get("act_logits"), self.rows, 2)?;
        encode(logits, actions, &self.marker_mask)
    }
}

fn matrix(value: Option<&DynValue>, rows: usize, cols: usize) -> Result<&[f32]> {
    let (shape, data) = value.ok_or("missing output")?.try_extract_tensor::<f32>()?;
    if shape[..] != [rows as i64, cols as i64] || data.len() != rows * cols {
        return Err("invalid output shape".into());
    }
    Ok(data)
}

fn encode(logits: &[f32], actions: &[f32], mask: &[bool]) -> Result<Vec<u8>> {
    // Some custom heads mark padding with negative infinity. It is never a
    // valid score for an active option or for either action.
    if logits.len() != mask.len()
        || logits
            .iter()
            .zip(mask)
            .any(|(&score, &active)| !score.is_finite() && (active || score != f32::NEG_INFINITY))
        || actions.iter().any(|value| !value.is_finite())
    {
        return Err("invalid output values".into());
    }
    let mut bytes = Vec::with_capacity(4 * (logits.len() + actions.len()));
    for value in logits.iter().chain(actions) {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

fn matches_layout(ports: &[Outlet], expected: &[(&str, TensorElementType, usize)]) -> bool {
    ports.len() == expected.len()
        && expected.iter().all(|&(name, element, rank)| {
            ports.iter().any(|port| {
                port.name() == name
                    && port.dtype().tensor_type() == Some(element)
                    && port
                        .dtype()
                        .tensor_shape()
                        .is_some_and(|shape| shape.len() == rank)
            })
        })
}

pub(super) fn serve(settings: &Settings) -> Result<()> {
    use TensorElementType::{Bool, Float32, Int64};
    if !settings.runtime.is_file() || !settings.model.is_file() {
        return Err("missing local graph or runtime".into());
    }
    let environment = ort::init_from(&settings.runtime)?
        .with_telemetry(false)
        .build()?;
    let mut session = Session::builder(&environment)?
        .with_intra_threads(settings.threads.get() as usize)?
        .with_inter_threads(1)?
        .with_parallel_execution(false)?
        .with_optimization_level(GraphOptimizationLevel::All)?
        .with_config_entry("session.force_spinning_stop", "1")?
        .commit_from_file(&settings.model)?;
    let inputs = [
        ("input_ids", Int64, 2),
        ("attention_mask", Int64, 2),
        ("marker_pos", Int64, 2),
        ("marker_mask", Bool, 2),
        ("qtype", Int64, 1),
    ];
    let outputs = [("logits", Float32, 2), ("act_logits", Float32, 2)];
    if !matches_layout(session.inputs(), &inputs) || !matches_layout(session.outputs(), &outputs) {
        return Err("unsupported graph interface".into());
    }
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    output.write_all(b"VEYAORT1")?;
    output.flush()?;
    while let Some(batch) = Batch::read(&mut input)? {
        let bytes = batch.run(&mut session)?;
        output.write_all(&bytes)?;
        output.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(
        ids: [i64; 3],
        attention: [i64; 3],
        positions: [i64; 2],
        mask: [u8; 2],
        qtype: i64,
    ) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend([1_u32, 3, 2].into_iter().flat_map(u32::to_le_bytes));
        bytes.extend(
            ids.into_iter()
                .chain(attention)
                .chain(positions)
                .flat_map(i64::to_le_bytes),
        );
        bytes.extend(mask);
        bytes.extend(qtype.to_le_bytes());
        bytes
    }

    #[test]
    fn only_an_empty_frame_is_clean_eof() {
        let bytes = frame([42, 128, 0], [1, 1, 0], [1, 0], [1, 0], 2);
        for length in 1..bytes.len() {
            assert!(Batch::read(&mut &bytes[..length]).is_err());
        }
        let both = bytes.repeat(2);
        let mut reader = both.as_slice();
        for _ in 0..2 {
            let batch = Batch::read(&mut reader).unwrap().unwrap();
            assert_eq!(batch.input_ids, [42, 128, 0]);
            assert_eq!(batch.attention_mask, [1, 1, 0]);
            assert_eq!(batch.marker_pos, [1, 0]);
            assert_eq!(batch.marker_mask, [true, false]);
            assert_eq!(batch.qtype, [2]);
        }
        assert!(Batch::read(&mut reader).unwrap().is_none());
    }

    #[test]
    fn rejects_out_of_bounds_dimensions_and_invalid_tensors() {
        let ids = [1, 2, 3];
        let attention = [1, 1, 0];
        let positions = [1, 0];
        let mask = [1, 0];
        for (axis, invalid) in [(0, 0_u32), (0, 257), (1, 0), (1, 4097), (2, 1), (2, 129)] {
            let mut bytes = frame(ids, attention, positions, mask, 0);
            bytes[axis * 4..axis * 4 + 4].copy_from_slice(&invalid.to_le_bytes());
            assert!(Batch::read(&mut bytes.as_slice()).is_err());
        }
        for bytes in [
            frame([-1, 2, 3], attention, positions, mask, 0),
            frame(ids, [2, 1, 0], positions, mask, 0),
            frame(ids, attention, [-1, 0], mask, 0),
            frame(ids, attention, [2, 0], mask, 0),
            frame(ids, attention, [1, 3], mask, 0),
            frame(ids, attention, positions, [0, 0], 0),
            frame(ids, attention, positions, [1, 2], 0),
            frame(ids, attention, positions, mask, -1),
            frame(ids, attention, positions, mask, 3),
        ] {
            assert!(Batch::read(&mut bytes.as_slice()).is_err());
        }
    }

    #[test]
    fn sends_both_tensors_in_order_only_after_validating_every_score() {
        let mask = [true, false];
        let actions = [0.25, -1.0];
        let valid = [0.75, f32::NEG_INFINITY];
        assert_eq!(
            encode(&valid, &actions, &mask).unwrap(),
            [0.75_f32, f32::NEG_INFINITY, 0.25, -1.0]
                .map(f32::to_le_bytes)
                .concat()
        );
        assert!(encode(&valid, &actions, &[true, true]).is_err());
        assert!(encode(&valid, &[f32::NAN, 1.0], &mask).is_err());
        assert!(encode(&[0.0, f32::INFINITY], &actions, &mask).is_err());
        assert!(encode(&[0.0, f32::NAN], &actions, &mask).is_err());
    }
}
