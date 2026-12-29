# Agent

`veya.Agent` loads one checkpoint and answers typed questions about a state. `veya.load` is
a shortcut for `Agent(...)`, and `veya.RLAgent` is an alias of `Agent`. `ONNXAgent` runs an
exported ONNX model on CPU; import it from `veya.onnx_agent`.

::: veya.agent.Agent

::: veya.agent.load

::: veya.onnx_agent.ONNXAgent

## Quantized export

`scripts/export_onnx.py --quantize` writes an INT8 weight-only quantized copy beside the fp32
export (`veya.onnx` also produces `veya.int8.onnx`). Dynamic quantization converts the `MatMul`
weights to int8 with the activation scale computed per input at run time, so no calibration
dataset is needed, and `ONNXAgent` loads the result by pointing `onnx_path` at it. On CPU it is
roughly 2x faster than the eager model and ~1.8x faster than the fp32 ONNX graph, and 1.4-2.8x
smaller depending on the checkpoint.

INT8 trades real accuracy, so it is a size/latency option, not a free one — do not use it where
the calibrated probability or confidence matters. Scales are **per-tensor** by default; `--per-channel`
opts into per-channel weights but on the dynamic path that collapses the decision model (agreement
with the eager model dropped to ~32% on the English checkpoint and ~40% on the multilingual one,
vs ~67% / ~83% per-tensor; see issue #790). Even per-tensor drifts noticeably on the larger
checkpoint; accuracy-safe int8 would need QAT or SmoothQuant-style outlier handling. The int8
graph is CPU-only: ONNX Runtime has no INT8 MatMul kernel on the CUDAExecutionProvider, and a GPU
provider silently falls back per node.

`ONNXAgent` runs an INT8 graph one question row per session run. The run-time activation scale is
taken over the whole input tensor, and that tensor holds every row of the run and its padding, so
in a shared run a question's answer would depend on which other questions and states were asked
with it. Over the 29 questions of the English parity cases, asked alone and again beside other
questions, a shared run moved `answer_confidence` by up to 0.30 (`choice`), 0.23 (`score`) and 0.39
(`noul`) and changed 7 decisions; the fp32 graph moved none of them in the fourth decimal. Run
alone, an answer depends only on its question and state, whether it comes from `predict`,
`predict_batch` or `predict_long`. `ONNXAgent` detects such a graph when it loads it, by the
`DynamicQuantize*` operators in the file, and keeps the single shared run for fp32. The cost is
batching: four questions about one email took 184 ms instead of 152 ms on a desktop CPU, a single
question and a batch of eight states took the same time either way.

```bash
python scripts/export_onnx.py --model convaiinnovations/laya --output veya.onnx --quantize
```
