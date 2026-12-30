# Veya local tools

Choose the tool for the files or integration you have.

| Goal | Command | Input |
|---|---|---|
| [Export a checkpoint](model/README.md) | `veya-model export` | Local sequential Veya weights, tokenizer and encoder with `model_type` set to `modernbert` |
| [Fine-tune the encoder and decision head](finetune/README.md) | `veya-finetune` | A sequential ModernBERT source checkpoint and supervised JSONL or CSV rows |
| [Adapt a decision scorer](train/README.md) | `veya-train` | A training-enabled export and supervised JSONL or CSV rows |
| [Calibrate confidence](calibrate/README.md) | `veya-calibrate` | Configuration and labeled logits, with separate evaluation rows |
| [Serve a local HTTP API](serve/README.md) | `veya-serve` | Worker executable, exported model and native library |
| [Connect an MCP host](mcp/README.md) | `veya-mcp` | The same worker inputs, using standard input and output |

## Build

From the repository root, build the worker and the tools. The full-model
trainer has its own workspace and lockfile. Add
`--offline` when the locked dependencies are already cached.

```sh
cargo build --release --locked --bin veya-worker
cargo build --release --locked --manifest-path tools/Cargo.toml --workspace --bins
cargo build --release --locked --manifest-path tools/finetune/Cargo.toml
```

The default release directories are `target/release/` for the worker and
`tools/target/release/` for the shared tools workspace. The full-model trainer
builds in `tools/finetune/target/release/`. A shared `CARGO_TARGET_DIR`
overrides these defaults. For a Windows distribution, use the separate
[packager](pack-worker/README.md) with `--tools`.

## Use an existing model

If you already have an ONNX export, follow [local setup](../LOCAL_SETUP.md).
Both the HTTP and MCP adapters use the [shared transport](worker-io/README.md)
to communicate with a local worker. Give each adapter absolute paths to
the worker, model directory and ONNX Runtime library. Use a separate worker
for each session that needs an independent selection cache.

## Adapt a checkpoint

For an update to the final scoring projection, run `veya-model export --training`
and pass the resulting directory to [`veya-train`](train/README.md). This CPU
trainer keeps the encoder, transformer head, confidence head and tokenizer frozen.

To train the encoder and decision head together, run
[`veya-finetune`](finetune/README.md) on a source checkpoint, then export
the new checkpoint with `veya-model export`. Training runs on one host.
The CPU smoke run covered one example. CUDA execution remains untested.

Choose non-overlapping training and evaluation examples. Keep the original
checkpoint and write each export or tuning run to a new directory. Compare
held-out decisions and abstentions before replacing a model. To calibrate
temperatures, collect raw logits with `veya-train --validation` and `--emit-calibration`.
Use a separate evaluation set for the fitted temperatures. The bundled
training examples are too small to fit temperatures reliably.
