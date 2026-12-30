# Export a Veya checkpoint locally

Use a trusted sequential ModernBERT or mmBERT checkpoint directory. It must contain
`model.safetensors`, `encoder/config.json`, `rl_agent_config.json` and
`tokenizer/tokenizer.json`. Use Rust 1.92 or later. Run the following from the
repository root with the locked dependencies cached.

```sh
cargo run --manifest-path tools/model/Cargo.toml --release --locked --offline -- export --checkpoint models/local --output models/export
```

Choose an unused output directory. The exporter streams tensors from the local
checkpoint and writes `model.onnx`, `model.onnx.data`, the decision configuration
and the tokenizer. Keep those files together. The [local worker](../../LOCAL_SETUP.md)
opens the exported directory. The graph uses ONNX opset 20, five inputs and two
outputs. Batch size, sequence length and number of markers remain dynamic.

| Flag | Effect |
|---|---|
| Default | Expand F16, BF16 or F32 checkpoint weights to FP32. Allow roughly 1.7 GB of free disk space for ModernBERT-large. |
| `--int8` | Apply one symmetric INT8 weight scale per eligible linear matrix and dynamically quantize its input. Embeddings and normalization remain FP32. Check decision agreement on representative data before deployment. |
| `--int8 --per-channel` | Scale each output channel separately. Use this for the pinned English Glide model's weight layout. Recheck accuracy for other checkpoints and runtime versions. |
| `--training` | Export `model.train.onnx` with a third output, `scorer_features`. Both graphs share `model.onnx.data` and a separate FP32 `scorer.bin`. The latter must accompany both graphs. `training.json` records the byte ranges of the final scorer tensors. |

The decision head's packed query, key and value projections stay in FP32 to
match the deployed INT8 models. The flags can be combined. With `--training`
and `--int8`, the final linear scorer remains FP32. The training graph emits
one hidden vector per marker, including masked markers. Exclude masked
markers from the loss.

The exporter accepts sequential ModernBERT weights and rejects parallel option
layouts. It checks tensor dimensions, calibration settings and token IDs against
the embedding table. Tokenizer validation streams over the vocabulary and added
tokens. The original tokenizer and decision configuration are copied byte for
byte. When available, the exporter copies `tokenizer/tokenizer_config.json`
to preserve special-token roles. It checks the checkpoint root for
`tokenizer_config.json` if the nested file is absent. The limits are 1 MiB
per configuration, 16 MiB for the SafeTensors header and 128 MiB for the
tokenizer.

The exporter never downloads models or runs code from a checkpoint.
Runtime-dependent tests use the absolute `ORT_DYLIB_PATH` of a
local ONNX Runtime CPU library supporting API 27.

```sh
cargo test --manifest-path tools/model/Cargo.toml --release --locked --offline -- --include-ignored --test-threads=1
```
