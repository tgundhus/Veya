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

## Test an export

Set `ORT_DYLIB_PATH` as described in [local setup](LOCAL_SETUP.md). Point
`VEYA_TEST_MODEL` at the English export directory. Set
`VEYA_TEST_MULTILINGUAL` to exercise the multilingual graph too.

```powershell
$env:VEYA_TEST_MODEL = (Resolve-Path .\models\english).Path
$env:VEYA_TEST_MULTILINGUAL = (Resolve-Path .\models\multilingual).Path
cargo test --release --locked --test graph -- --include-ignored --test-threads=1
```

The [worker tests](veya-rust/tests/graph.rs) check framing, padding, masked
options and repeated inference in one session. They can catch a broken
export but cannot establish model accuracy. Compare labeled decisions
on the same workload before and after changes to weights or quantization.
