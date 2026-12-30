# Fine-tune a Veya scorer locally

The Rust trainer learns a single shared projection over each option's hidden
features on the CPU. The encoder, transformer head, confidence head and
tokenizer stay frozen. This is useful for adapting a local decision model
to labeled examples when training the whole encoder would exceed the
available memory.

## Train and verify

Start with a trusted [local checkpoint export](../model/README.md) created
with `--training`. That flag emits both the inference and training graphs
and separates the scorer weights from the frozen tensors. Set
`ORT_DYLIB_PATH` to the absolute path of the native ONNX Runtime library
supporting API 27. Use a new output directory whose parent already exists.

Run from the repository root with Cargo dependencies cached.

```powershell
cargo run --release --locked --offline --manifest-path tools/train/Cargo.toml -- --model .\models\trainable --runtime $env:ORT_DYLIB_PATH --data tools/train/examples/train.jsonl --validation tools/train/examples/heldout.jsonl --epochs 3 --threads 4 --output .\models\tuned
```

The trainer checks the projection against the training graph before fitting,
then reloads the saved inference graph and compares its scores with the
updated projection before publishing the output. If no step reduces training
cross-entropy, the command fails without publishing a checkpoint.

Read `fit.json` in the new directory. It records training and held-out
cross-entropy, top-one matches, row counts, the learning rate, accepted
updates and cumulative epoch count. Lower training loss is expected.
Check held-out performance independently before using a model in production.
The six training rows and three held-out rows in this example exercise the
file formats and cannot establish deployment quality.

Pass the output directory as `--model` to the
[Veya worker](../../veya-rust/PROTOCOL.md). Keep `scorer.bin` beside
`model.onnx` and `model.onnx.data`. The inference graph needs both sidecars.
To resume, pass the same directory to the trainer and choose a fresh
`--output`. Keep `training.json`, `model.train.onnx` and `fit.json` for this
purpose. The optimizer takes stateless full-batch steps. The cumulative epoch
count determines the noise seed for the next RLCD update.

## Data

Use one JSON object per line. See the [training file](examples/train.jsonl)
and [validation file](examples/heldout.jsonl). Each row supplies a state,
a catalog of questions and the expected answer for each supervised question.

| Question | Criteria | Target |
|---|---|---|
| `choice` | Label to description map | Label |
| `noul` | Binary prompt | Boolean |
| `score` | Ordered levels | Zero-based index, optionally between levels |

A distribution in `gold.<id>.probabilities` can provide soft labels.
For a single classification task, a UTF-8 CSV with `text,label` columns
also works. CSV training and validation files must introduce the same
labels in the same order. Use JSONL to supply explicit criteria.

## Controls and limits

- `--loss soft-ce` uses the soft-target cross-entropy gradient. The default
  learning rate is 0.01. Each step clips the gradient to unit norm and
  backtracks if needed. `--epochs` defaults to five.
- `--loss rlcd` adds a policy gradient from four centered Gaussian draws per
  example, a log and spherical scoring rule and an ordinal ranked-probability
  reward. The trainer normalizes advantages per example. The exact noise
  schedule differs from full-model training.
- The in-memory frozen feature cache is limited to 512 MiB across both
  datasets. Use small, representative datasets. Raw inputs and labels
  stay local. The trainer does not write a feature cache to disk.
- `--share-frozen` hard-links only `model.onnx.data` to save space. Both
  directories must be on the same volume. Treat the shared file as
  immutable because editing it would affect both checkpoints. By default
  the output has independent copies of all files.
- `--emit-calibration` requires `--validation`. It writes post-training raw
  logits and labels to `calibration.jsonl` for the
  [temperature fitter](../calibrate/README.md). Keep this file private.
  Use a separate final test set if fitting calibration on the validation
  split. The tiny example is too small to fit temperatures.
