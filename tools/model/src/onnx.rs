//! ONNX IR 9, default opset 20. Only writes the protobuf messages used by
//! this exporter. External data locations are fixed relative file names.

use crate::weights::{External, Weights};
use crate::{Precision, Result};
use std::path::Path;

const FLOAT: i64 = 1;
const INT8: i64 = 3;
const INT64: i64 = 7;
const BOOL: i64 = 9;

#[derive(Default)]
struct Proto(Vec<u8>);

impl Proto {
    fn varint(&mut self, mut n: u64) {
        while n >= 128 {
            self.0.push((n as u8) | 0x80);
            n >>= 7;
        }
        self.0.push(n as u8);
    }
    fn int(&mut self, tag: u64, v: i64) {
        self.varint(tag << 3);
        self.varint(v as u64);
    }
    fn float(&mut self, tag: u64, v: f32) {
        self.varint((tag << 3) | 5);
        self.0.extend(v.to_le_bytes());
    }
    fn bytes(&mut self, tag: u64, data: &[u8]) {
        self.varint((tag << 3) | 2);
        self.varint(data.len() as u64);
        self.0.extend_from_slice(data);
    }
    fn text(&mut self, tag: u64, v: &str) {
        self.bytes(tag, v.as_bytes());
    }
    fn message(&mut self, tag: u64, v: Proto) {
        self.bytes(tag, &v.0);
    }
}

pub enum Attr<'a> {
    Int(&'a str, i64),
    Ints(&'a str, &'a [i64]),
    Float(&'a str, f32),
}
impl Attr<'_> {
    fn encode(&self) -> Proto {
        let mut attr = Proto::default();
        match self {
            Self::Int(k, v) => {
                attr.text(1, k);
                attr.int(20, 2);
                attr.int(3, *v);
            }
            Self::Float(k, v) => {
                attr.text(1, k);
                attr.int(20, 1);
                attr.float(2, *v);
            }
            Self::Ints(k, vs) => {
                attr.text(1, k);
                attr.int(20, 7);
                for &v in *vs {
                    attr.int(8, v);
                }
            }
        }
        attr
    }
}

fn tensor(name: &str, dims: &[i64], kind: i64) -> Proto {
    let mut t = Proto::default();
    for &dim in dims {
        t.int(1, dim);
    }
    t.int(2, kind);
    t.text(8, name);
    t
}

fn external(name: &str, weight: &External) -> Proto {
    let mut t = tensor(
        name,
        &weight.dims,
        if weight.scale.is_some() { INT8 } else { FLOAT },
    );
    for (key, value) in [
        ("location", weight.filename.to_owned()),
        ("offset", weight.offset.to_string()),
        ("length", weight.length.to_string()),
    ] {
        let mut pair = Proto::default();
        pair.text(1, key);
        pair.text(2, &value);
        t.message(13, pair);
    }
    t.int(14, 1);
    t
}

fn value_info(name: &str, kind: i64, dims: &[&str]) -> Proto {
    let mut shape = Proto::default();
    for &dimension in dims {
        let mut dim = Proto::default();
        match dimension.parse::<i64>() {
            Ok(size) => dim.int(1, size),
            Err(_) => dim.text(2, dimension),
        }
        shape.message(1, dim);
    }
    let mut ty = Proto::default();
    ty.int(1, kind);
    ty.message(2, shape);
    let mut value_type = Proto::default();
    value_type.message(1, ty);
    let mut info = Proto::default();
    info.text(1, name);
    info.message(2, value_type);
    info
}

fn node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Attr<'_>]) -> Proto {
    let mut n = Proto::default();
    for input in inputs {
        n.text(1, input);
    }
    for output in outputs {
        n.text(2, output);
    }
    n.text(4, op);
    for attr in attrs {
        n.message(5, attr.encode());
    }
    n
}

pub struct Graph {
    graph: Proto,
    sequence: usize,
    weights: Weights,
    precision: Precision,
    features: Option<String>,
}

impl Graph {
    pub fn new(weights: Weights, precision: Precision) -> Self {
        let mut graph = Proto::default();
        graph.text(2, "veya");
        for (name, kind, shape) in [
            ("input_ids", INT64, &["batch_size", "seq_len"][..]),
            ("attention_mask", INT64, &["batch_size", "seq_len"]),
            ("marker_pos", INT64, &["batch_size", "num_markers"]),
            ("marker_mask", BOOL, &["batch_size", "num_markers"]),
            ("qtype", INT64, &["batch_size"]),
        ] {
            graph.message(11, value_info(name, kind, shape));
        }
        Self {
            graph,
            sequence: 0,
            weights,
            precision,
            features: None,
        }
    }

    fn name(&mut self) -> String {
        self.sequence += 1;
        format!("v{}", self.sequence)
    }
    pub fn op(&mut self, op: &str, inputs: &[&str], attrs: &[Attr<'_>]) -> String {
        let name = self.name();
        self.graph.message(1, node(op, inputs, &[&name], attrs));
        name
    }
    pub fn ops(
        &mut self,
        op: &str,
        inputs: &[&str],
        attrs: &[Attr<'_>],
        count: usize,
    ) -> Vec<String> {
        let names: Vec<String> = (0..count).map(|_| self.name()).collect();
        let refs: Vec<_> = names.iter().map(String::as_str).collect();
        self.graph.message(1, node(op, inputs, &refs, attrs));
        names
    }

    fn constant(&mut self, kind: i64, dims: &[i64], data: &[u8]) -> String {
        let name = self.name();
        let mut t = tensor(&name, dims, kind);
        t.bytes(9, data);
        self.graph.message(5, t);
        name
    }
    pub fn i64(&mut self, values: &[i64]) -> String {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.constant(INT64, &[values.len() as i64], &data)
    }
    pub fn scalar_i64(&mut self, v: i64) -> String {
        self.constant(INT64, &[], &v.to_le_bytes())
    }
    pub fn scalar_f32(&mut self, v: f32) -> String {
        self.constant(FLOAT, &[], &v.to_le_bytes())
    }
    pub fn f32(&mut self, dims: &[i64], values: &[f32]) -> String {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.constant(FLOAT, dims, &data)
    }

    pub fn weight(&mut self, name: &str) -> Result<String> {
        let w = self.weights.emit(name, Precision::Float)?;
        self.graph.message(5, external(name, &w));
        Ok(name.to_owned())
    }

    pub fn norm(&mut self, x: &str, prefix: &str, bias: bool, eps: f32) -> Result<String> {
        let w = self.weight(&format!("{prefix}.weight"))?;
        let attrs = [Attr::Float("epsilon", eps)];
        Ok(if bias {
            let b = self.weight(&format!("{prefix}.bias"))?;
            self.op("LayerNormalization", &[x, &w, &b], &attrs)
        } else {
            self.op("LayerNormalization", &[x, &w], &attrs)
        })
    }

    pub fn linear(&mut self, x: &str, prefix: &str, bias: bool) -> Result<String> {
        let b = bias.then(|| format!("{prefix}.bias"));
        self.linear_io(x, &format!("{prefix}.weight"), b.as_deref())
    }

    pub fn linear_io(&mut self, x: &str, weight: &str, bias: Option<&str>) -> Result<String> {
        // Match the deployed precision for packed Q/K/V in the decision head.
        let precision = if weight.ends_with(".self_attn.in_proj_weight") {
            Precision::Float
        } else {
            self.precision
        };
        let w = self.weights.emit(weight, precision)?;
        if w.dims.len() != 2 {
            return Err(format!("expected matrix {weight}").into());
        }
        self.graph.message(5, external(weight, &w));
        let transposed = self.op("Transpose", &[weight], &[Attr::Ints("perm", &[1, 0])]);
        let y = if let Some(scale) = w.scale {
            let input = self.ops("DynamicQuantizeLinear", &[x], &[], 3);
            let zero = self.constant(INT8, &[], &[0]);
            let mm = self.op(
                "MatMulInteger",
                &[&input[0], &transposed, &input[2], &zero],
                &[],
            );
            let mm = self.op("Cast", &[&mm], &[Attr::Int("to", FLOAT)]);
            let weight_scale = if scale.len() == 1 {
                self.scalar_f32(scale[0])
            } else {
                self.f32(&[scale.len() as i64], &scale)
            };
            let scales = self.op("Mul", &[&input[1], &weight_scale], &[]);
            self.op("Mul", &[&mm, &scales], &[])
        } else {
            self.op("MatMul", &[x, &transposed], &[])
        };
        if let Some(b) = bias {
            if self.weights.shape(b)? != [w.dims[0] as usize] {
                return Err(format!("invalid bias {b}").into());
            }
            let b = self.weight(b)?;
            Ok(self.op("Add", &[&y, &b], &[]))
        } else {
            Ok(y)
        }
    }

    pub fn scorer_features(&mut self, features: &str) {
        self.features = Some(features.to_owned());
    }

    fn output(&mut self, source: &str, name: &str, dims: &[&str]) {
        self.graph
            .message(1, node("Identity", &[source], &[name], &[]));
        self.graph.message(12, value_info(name, FLOAT, dims));
    }

    fn write(&self, path: &Path) -> Result<()> {
        let mut model = Proto::default();
        model.int(1, 9);
        model.text(2, "Veya");
        model.text(3, env!("CARGO_PKG_VERSION"));
        let mut opset = Proto::default();
        opset.int(2, 20);
        model.message(8, opset);
        model.bytes(7, &self.graph.0);
        std::fs::write(path, model.0)?;
        Ok(())
    }

    pub fn save(
        mut self,
        dir: &Path,
        hidden: u64,
        training: bool,
        logits: &str,
        actions: &str,
    ) -> Result<()> {
        self.output(logits, "logits", &["batch_size", "num_markers"]);
        self.output(actions, "act_logits", &["batch_size", "2"]);
        self.write(&dir.join("model.onnx"))?;
        if training {
            let features = self.features.take().ok_or("no training features")?;
            self.output(
                &features,
                "scorer_features",
                &["batch_size", "num_markers", &hidden.to_string()],
            );
            self.write(&dir.join("model.train.onnx"))?;
        }
        self.weights.finish(dir, hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_axis_is_a_signed_int64_not_zigzag() {
        let mut v = Proto::default();
        v.int(3, -1);
        assert_eq!(v.0, [24, 255, 255, 255, 255, 255, 255, 255, 255, 255, 1]);
    }
}
