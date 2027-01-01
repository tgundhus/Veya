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
The trainer preserves optional special-token settings in
`tokenizer/tokenizer_config.json`. Like the worker, it checks the tokenizer
directory first and then the model root.

## Select a checkpoint and resume training

By default, validation measures the input and output models without affecting
optimization. Add `--patience 2` to score the held-out set at every accepted
step. After two consecutive steps without a strictly lower validation loss,
training stops. The trainer restores the best validation weights even when
the epoch limit ends training first. If the original model was best, no new
checkpoint is published. Keep a separate test set to evaluate the winner.

The report starts `validation_cross_entropy` with the baseline and includes
every accepted step in this mode. `steps_evaluated` counts evaluated updates.
`updates` identifies the selected step. `epochs_completed` counts only updates
retained in the saved model. Validation data used for calibration is scored
again with those same saved weights.

To continue the first example for up to two additional steps, keep
`training.json`, `model.train.onnx` and `fit.json` alongside the model.

```powershell
cargo run --release --locked --offline --manifest-path tools/train/Cargo.toml -- --resume --model .\models\tuned --runtime $env:ORT_DYLIB_PATH --data tools/train/examples/train.jsonl --validation tools/train/examples/heldout.jsonl --epochs 2 --output .\models\continued
```

`--resume` restores the loss, learning rate, thread count, smoothing, seed
and patience. Omit those options on the resume command. An aggregate SHA-256
fingerprint in `fit.json` checks the selected projection, epoch, settings,
ordered training features, targets and validation split. Keep the same runtime
and tool versions because even small differences in extracted features can
invalidate this check. The fingerprint detects accidental mixing of runs.
It cannot vouch for an untrusted model.

To start a new optimization run from older trainer output or to change the
data or hyperparameters, omit `--resume`. The trainer uses the provided
settings and starts counting from the checkpoint's saved epoch.

## Data

Use one JSON object per line. See the [training file](examples/train.jsonl)
and [validation file](examples/heldout.jsonl). Each row supplies a state,
a catalog of questions and the expected answer for each supervised question.
If a question includes an `id`, it must match its key in `questions`.
Only Boolean (`noul`) questions accept `if_false` and `if_true`.

The head trainer and full encoder trainer reject a row when the state would
lose tokens after the question is encoded. This applies to both training and
validation. Shorten the reported JSONL line or CSV record and keep the
information that determines its label. Exact fits are accepted.

| Question | Criteria | Target |
|---|---|---|
| `choice` | Label to description map | Label |
| `noul` | Binary prompt | Boolean |
| `score` | Ordered levels | Zero-based index, optionally between levels |

A distribution in `gold.<id>.probabilities` can provide soft labels.
Omitted outcomes get zero weight. Weights must be finite and nonnegative
with a positive sum. They are normalized before training. For a Boolean
question, `{"true":1}` and `{"false":0,"true":1}` give the same target.
Each probability key must identify exactly one outcome. For example, the
choice labels `true` and `"true"` share the JSON key `"true"`. Use distinct
labels or supply typed observations in `teacher_answers` for that case.

For a Boolean question, use `labels` for the two names shown to the model
and `criteria` for descriptions. You can send the same named question to
the HTTP and MCP adapters. Both render the false outcome first. Training
targets still use `false` and `true`, regardless of the display language.

```json
{"state":"Vi må svare før klokken tre.","questions":{"urgent":{"type":"noul","instructions":"Haster det?","labels":{"false":"Nei","true":"Ja"},"criteria":{"false":"Kan vente","true":"Svar nå"}}},"gold":{"urgent":{"probabilities":{"true":1}}}}
```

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
- `--seed` sets the initial unsigned 64-bit RLCD seed. It defaults to zero.
  Each step adds the cumulative epoch index to the seed, wrapping at 64 bits.
  Strict resume restarts from the selected step.
- `--label-smoothing` accepts a fraction from zero (the default) up to but
  excluding one. It mixes that fraction of uniform probability into expected
  training labels, including CSV. Gold probabilities, teacher observations
  and validation labels keep their original values.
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
