# Fine-tune a Veya checkpoint

`veya-finetune` updates the ModernBERT encoder and decision head together on
one computer. It trains directly from SafeTensors with Candle. For a smaller
update to an existing training-enabled ONNX export, use
[`veya-train`](../train/README.md).

**Verification so far** covers a CPU smoke run with one training example.
That run does not establish accuracy, throughput or memory requirements for
a larger dataset. Single-GPU and multi-GPU execution remain untested.

## Run on CPU

Use Rust 1.92 or later. Run these commands from the repository root.
The trainer has its own Cargo workspace and lockfile. Add `--offline` to
Cargo commands once the locked dependencies are cached.

Supply a local sequential Veya checkpoint with these files.

```text
models/local/
  model.safetensors
  encoder/config.json
  rl_agent_config.json
  tokenizer/tokenizer.json
  tokenizer/tokenizer_config.json    (optional)
```

The encoder must declare `model_type` as `modernbert` and use GELU and
unscaled rotary embeddings. The trainer reads F16, BF16 or F32 weights and
trains in FP32. It also looks for `tokenizer_config.json` in the checkpoint
root if the tokenizer directory lacks it.

Choose a new output directory under an existing parent. This example uses
the bundled [training](../train/examples/train.jsonl) and
[validation](../train/examples/heldout.jsonl) files.

```sh
cargo run --release --locked --manifest-path tools/finetune/Cargo.toml -- --checkpoint models/local --data tools/train/examples/train.jsonl --validation tools/train/examples/heldout.jsonl --output models/adapted
```

For your own data, use the [shared training formats](../train/README.md#data).
Each supervised question in a JSONL row contributes an example. For CSV,
use UTF-8 with `text,label` columns. Training and validation CSVs must
introduce the same labels in the same order. Keep the two sets disjoint.

| Option | Default | Effect |
|---|---|---|
| `--epochs` | `1` | Run 1 to 10,000 passes, with one update per pass. |
| `--rate` | `0.0001` | Set a positive, finite learning rate. |
| `--validation` | Omitted | Measure loss on a separate file before and after training. Validation never selects the checkpoint. |
| `--devices` | `cpu` | Use the CPU or specify CUDA devices in a CUDA-enabled build. |

Each pass processes one unpadded example at a time per device. The trainer
averages cross-entropy gradients over all examples, clips the global gradient
norm to one and takes one SGD step. Only parameters contributing to the loss
receive updates. The tokenizer and decision configuration stay unchanged.

## Read the result

The trainer writes a new checkpoint only if final training loss is lower
than the initial loss and the saved weights reproduce the final loss after
reload. It prints a JSON report and saves it as `fit.json`. Compare
`pre_step_loss` with `final_loss` and inspect `validation_before` and
`validation_after`. The validation fields are null when no file was supplied.
Check held-out decisions and abstentions before deploying the model.

To run the saved checkpoint in the worker, [export it to ONNX](../model/README.md).

```sh
cargo run --release --locked --manifest-path tools/model/Cargo.toml -- export --checkpoint models/adapted --output models/adapted-onnx
```

Give the [local worker](../../LOCAL_SETUP.md) the `models/adapted-onnx`
directory. Keep `models/adapted` for further training.

## Optional CUDA build

With a CUDA toolchain and supported GPUs on one host, add `--features cuda`
before Cargo's `--` separator. Use `--devices cuda:0` for one GPU or a
comma-separated list of distinct indices for multiple GPUs.

```sh
cargo run --release --locked --manifest-path tools/finetune/Cargo.toml --features cuda -- --checkpoint models/local --data tools/train/examples/train.jsonl --devices cuda:0,1 --output models/adapted-gpu
```

Use at most 64 devices and supply at least one example per device. Each GPU
needs space for the full FP32 model, gradients and intermediate tensors.
The trainer splits examples across replicas and sums gradients on the
first GPU. Uneven splits give every example equal weight. The first GPU
applies the update and evaluates the result. Training across multiple
computers is unsupported.
