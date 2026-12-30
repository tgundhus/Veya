# English and Norwegian selection cases

[cases.psv](cases.psv) contains 36 synthetic requests in English and
Norwegian Bokmål. Each language has 27 labeled cases and nine outside
the catalog. Keep the same instructions and options when comparing the
two languages.

## Prepare benchmark rows

The [Rust benchmark](../../../BENCHMARKS.md) reads UTF-8 JSONL. Split each
line of the source file on `|` into task, expected label, English text
and Norwegian text. Write one JSON object per line to each language file.

- Set `state` to the corresponding text.
- For `expected`, preserve the label or replace `-` with `other`.
- Choose `instructions` and `options` by task from the table. Keep each
  option as an ordered pair of label and description.

| Task | Instructions | Options |
|---|---|---|
| support | Which support team should take this request? | `[["payment","billing, payments and charges"],["delivery","shipping, tracking and delivery"],["access","account login and password problems"]]` |
| document | What type of document is this? | `[["invoice","requests a future payment"],["invitation","invites someone to an event"],["receipt","confirms a completed payment"]]` |
| feedback | What kind of feedback is this? | `[["praise","expressing satisfaction"],["complaint","reporting a negative experience"],["suggestion","requesting a product improvement"]]` |

The first row of the Norwegian file looks like this.

```jsonl
{"state":"Jeg betalte to ganger for den samme bestillingen.","instructions":"Which support team should take this request?","options":[["payment","billing, payments and charges"],["delivery","shipping, tracking and delivery"],["access","account login and password problems"]],"expected":"payment"}
```

## Compare checkpoints

Save the two files as `.tmp/selection/en.jsonl` and `.tmp/selection/nb.jsonl`
under the repository root. Use the [local setup](../../../LOCAL_SETUP.md)
environment variables. In PowerShell, run the following from the root.

```powershell
cargo run --release --locked --example benchmark -- --model $env:VEYA_TEST_MODEL --runtime $env:ORT_DYLIB_PATH --cases .tmp/selection/en.jsonl --threads 4 --runs 1
cargo run --release --locked --example benchmark -- --model $env:VEYA_TEST_MODEL --runtime $env:ORT_DYLIB_PATH --cases .tmp/selection/nb.jsonl --threads 4 --runs 1
```

Repeat with the other exported model. Each command measures one model.
For automatic language routing, supply both model directories to the
[worker](../../../veya-rust/PROTOCOL.md) and send the requests using
`op` set to `select` and a unique positive `id`. Omit `expected` from
the wire request.

Use `summary.outcomes` to review abstention reasons and
`by_case_in_input_order` to locate disagreements. The current benchmark
counts an expected `other` as a match only for `no_match`. The historical
`correct_rejections` column counted every abstention on these rows, so
the totals use different criteria.
