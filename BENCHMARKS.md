# Measure Rust selection performance

Run the release example with the same English export and runtime used for
the [integration tests](LOCAL_SETUP.md). This PowerShell command assumes
Cargo dependencies are cached.

```powershell
cargo run --release --locked --offline --example benchmark -- --model $env:VEYA_TEST_MODEL --runtime $env:ORT_DYLIB_PATH --threads 4 --warmup 1 --runs 10
```

The example warms each of four synthetic cases once, then measures ten
decisions per case. These 40 samples are a local smoke check. Timings include
all passes of a selection and exclude startup, catalog preparation and warmup.
The JSON report includes nearest-rank percentiles and abstentions. For
interactive latency, measure the host application separately, including
context gathering, any worker startup and the final action.

Read the `selected` and `abstained` latency distributions separately.
An abstention can end after one pass, while the default selection policy
checks the winning label against another candidate order. Report outcome
counts with any timing comparison.

## Compare revisions

Pass `--cases` with a UTF-8 file containing one JSON object per line.
Use synthetic or de-identified inputs. Here are two cases with expected labels.

```jsonl
{"state":"I paid twice.","instructions":"Which team?","options":[["billing","charges and refunds"],["access","passwords and login"]],"expected":"billing"}
{"state":"When will my order arrive?","instructions":"Which team?","options":[["billing","charges and refunds"],["access","passwords and login"]],"expected":"other"}
```

`expected` is optional. The label `other` expects an explicit `NoMatch`.
A low-confidence abstention has a different meaning. You can also specify
`verify_order` and `group_size` on each row. The
[paired English and Norwegian cases](research/benchmarks/selection/README.md)
include the mapping from the original corpus to this input format.

1. Record both commit IDs, the checkpoint and tokenizer digests, runtime
   version, CPU, OS, thread count and case file digest.
2. Keep case order, policy and inputs constant. Use enough repetitions for
   the percentile you want to report. Repeat the run to estimate normal variation.
3. Compare the time per decision alongside correct labels, incorrect choices,
   abstentions by reason and errors. Separate languages and catalog sizes
   when they represent different workloads.
4. Report startup time, peak memory and any worker cache measurements separately.
   A repeated cache hit bypasses model inference.

## Verify an FP32 export

The [reference checker](veya-rust/examples/verify_export.rs) sends one
synthetic batch to the worker's raw graph interface. The batch covers
three question types, mixed sequence lengths and a masked marker. The
[English](veya-rust/tests/fixtures/english-fp32.json) and
[multilingual](veya-rust/tests/fixtures/multilingual-fp32.json) files each
contain nine reference scores and six action logits from the original model.
Match the SHA-256 digest of `model.safetensors` to the `english` or
`multilingual` entry in the [checkpoint manifest](verify/checkpoints.json)
before exporting.

Run in PowerShell from the repository root. Use the matching original
checkpoints [exported to FP32](tools/model/README.md), the path to the
inference graph in each export and the ONNX Runtime library from
[local setup](LOCAL_SETUP.md). Adjust the graph directories as needed.

```powershell
cargo build --release --locked --bin veya-worker
$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { '.\target' }
$worker = (Resolve-Path (Join-Path $target 'release\veya-worker.exe')).Path
$english = (Resolve-Path .\models\english\model.onnx).Path
$multi = (Resolve-Path .\models\multilingual\model.onnx).Path
cargo run --release --locked --example verify_export -- $worker $english $env:ORT_DYLIB_PATH .\veya-rust\tests\fixtures\english-fp32.json
cargo run --release --locked --example verify_export -- $worker $multi $env:ORT_DYLIB_PATH .\veya-rust\tests\fixtures\multilingual-fp32.json
```

The checker prints the largest absolute error for each output and fails
if a score differs by more than 0.001, an action logit differs by more
than 0.01, or a difference is non-finite. This compares numerical behavior
on one batch. Measure routing quality separately on labeled cases, especially
after quantization or fine-tuning.
