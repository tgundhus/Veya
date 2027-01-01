# Local calibration

`veya-calibrate` fits temperature scaling on the CPU. It reads labeled raw logits
and writes a new model configuration. It needs neither the model weights nor a
running worker.

Run the synthetic example from the repository root. Pick an unused output path.

```sh
cargo run --locked --offline --manifest-path tools/calibrate/Cargo.toml -- --config tools/calibrate/examples/config.json --input tools/calibrate/examples/fit.jsonl --eval tools/calibrate/examples/heldout.jsonl --output calibrated.json
```

The sample has ten training rows and five evaluation rows. Eight in ten predictions
are correct, but the uncalibrated model assigns approximately 98% probability to
its choice. The fitted temperature should be near 2.885, which brings that
probability to 80%. The selected label stays the same.

## Fitting your own checkpoint

Use the [trainer](../train/README.md) with `--validation` and `--emit-calibration`
to obtain `calibration.jsonl`. Keep these calibration examples separate from
training. Reserve an independent set for evaluation. The tool rejects a shared
path, but it cannot detect duplicated records between files.

Each JSON line holds a question type, logits before softmax and the probability
assigned to each target. Hard labels are one-hot. The optional `k` trims any
right padding. The example below has two valid choices.

```json
{"qtype":"choice","logits":[1.8,-0.6,0],"target":[1,0,0],"k":2}
```

- `qtype` accepts `choice`, `score` and `noul` or numeric identifiers 0, 1 and 2.
  Legacy arrays of the form `[qtype, logits, target, k]` also work.
  A `noul` row must have exactly two options after trimming padding.
- `--config` reads the checkpoint's `rl_agent_config.json`. Temperatures must be
  positive finite numbers. Numeric strings from older exports are accepted.
- `--input` supplies the rows to fit. `--output` must be a new file in an
  existing directory. The writer preserves unrelated configuration fields.
- `--eval` reports accuracy, mean negative log likelihood and expected calibration
  error over 15 bins for the original and fitted temperatures. Run with only
  `--config` and `--eval` to measure an existing configuration without writes.

The fitter minimizes cross entropy by bisection on inverse temperature in the
runtime's temperature interval of 0.5 to 5. A type needs at least 10 informative
records. A row is informative when at least two unpadded logits differ.
Singleton and equal-logit rows still count toward evaluation and the fit
report's `n` and `n_by_bucket`. The report also gives `n_informative` and
`n_informative_by_bucket` for the rows that count toward the fitting thresholds.

After fitting a type, its old option-count overrides are cleared. Only buckets
with at least 2,000 informative records receive new overrides. Other types retain their
existing numeric values, including those outside the runtime interval. Evaluation
applies the interval without changing those settings. Fitting fails if no type qualifies.

Compare the results on independent data before adopting a configuration.
To keep the original checkpoint recoverable, use the new file as
`rl_agent_config.json` in a separate copy of its model directory. Keep the
tokenizer, graph, external weight files and any training artifacts together.
Reload the worker to read the new configuration.

## Checks

```sh
cargo test --manifest-path tools/calibrate/Cargo.toml --locked --offline --all-targets
```
