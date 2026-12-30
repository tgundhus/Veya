# Veya local tools

Choose the tool for the files or integration you have.

| Goal | Command | Input |
|---|---|---|
| [Export a checkpoint](model/README.md) | `veya-model export` | Local sequential Veya weights, tokenizer and encoder with `model_type` set to `modernbert` |
| [Adapt a decision scorer](train/README.md) | `veya-train` | A training-enabled export and supervised JSONL or CSV rows |
| [Calibrate confidence](calibrate/README.md) | `veya-calibrate` | Configuration and labeled logits, with separate evaluation rows |
| [Serve a local HTTP API](serve/README.md) | `veya-serve` | Worker executable, exported model and native library |
| [Connect an MCP host](mcp/README.md) | `veya-mcp` | The same worker inputs, using standard input and output |

## Build

From the repository root, build the worker and the five tools. Add
`--offline` when the locked dependencies are already cached.

```sh
cargo build --release --locked --bin veya-worker
cargo build --release --locked --manifest-path tools/Cargo.toml --workspace --bins
```

The default release directories are `target/release/` for the worker and
`tools/target/release/` for the tools. A shared `CARGO_TARGET_DIR` overrides
both. For a Windows distribution, use the separate
[packager](pack-worker/README.md) with `--tools`.

## Use an existing model

If you already have an ONNX export, follow [local setup](../LOCAL_SETUP.md).
Both the HTTP and MCP adapters use the [shared transport](worker-io/README.md)
to communicate with a local worker. Give each adapter absolute paths to
the worker, model directory and ONNX Runtime library. Use a separate worker
for each session that needs an independent selection cache.

## Adapt a checkpoint

Start with `veya-model export --training` to produce the inference graph,
feature graph and separate scorer weights. The CPU trainer updates only the
final scoring projection. The encoder, transformer head, confidence head and
tokenizer stay frozen. Workloads that trained the entire encoder or used
distributed GPU training in the retired implementation have no equivalent
in this workspace.

Choose non-overlapping training and evaluation examples. Keep the original
checkpoint and write each export or tuning run to a new directory. Compare
held-out decisions and abstentions before replacing a model. To calibrate
temperatures, collect raw logits with `--validation` and `--emit-calibration`.
Use a separate evaluation set for the fitted temperatures. The bundled
training examples are too small to fit temperatures reliably.
