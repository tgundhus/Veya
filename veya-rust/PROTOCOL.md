# Local decision worker protocol v1

Launch a private child process with an argument list, without a shell.

```text
veya-worker --model <absolute English model directory> --runtime <absolute ONNX library> --threads <1..64> [--multilingual <absolute multilingual model directory>]
```

There is no socket or user log. Frames are single UTF-8 JSON lines, at most 65536
bytes excluding the newline. A client sends one request and reads one reply before
submitting another. The process exits on EOF. The first line after successful startup
is `{"ready":true,"version":1}`. Failure to start closes the pipe.

Every operation requires a positive integer `id` up to 9007199254740991 and
an `op`. Send one operation per frame. Inference accepts a string `state`
or, for `predict_batch`, an array of `states`. The optional `language` hint
defaults to `auto`.
Use `en`, `nb`, `no`, `nn` or another language code. Tags must contain 2–35
ASCII letters, digits, hyphens or underscores. An explicit language tag
takes precedence over text detection. Auto detection uses up to 4,000
characters and considers Norwegian command phrases alongside the language
detector. Without a second model all requests use the English checkpoint.

## Select

```json
{"id":1,"op":"select","state":"I paid twice.","instructions":"Which team?","options":[["billing","charges"],["support","login problems"]],"min_confidence":0.75,"min_margin":0.0,"verify_order":true,"canonical_order":true,"fallback_description":"none of these","language":"auto","input_limit":"none","cache":false}
```

This operation also requires `instructions` (string) and `options`
(1 to 90 distinct string label and description pairs).
The remaining fields default to the example values. The reserved fallback label is
`other`. Labels must be nonblank, control-free and at most 512 UTF-8 bytes.
Rendered options, including the fallback, must remain distinct after Unicode
NFC normalization. Successful replies preserve the original label exactly.
Input limit `head` or `model` also rejects input token counts at or above the
corresponding checkpoint limit.
Cache is opt-in per request. Clients must clear memory on privacy or session changes.
The in-memory cache stores up to 64 decisions (including selected labels) keyed by
a digest of the full request excluding its id. A hit preserves the original pass count.
Requests with `cache: false` neither read nor write this cache.

```json
{"id":1,"model":"english","cached":false,"choice":"billing","reason":"selected","confidence":0.92,"margin":0.85,"passes":2}
{"id":2,"model":"multilingual","cached":false,"reason":"no_match","passes":1}
```

Only selected replies include choice, confidence and margin. Reasons are those in
[the selection policy](../docs/selection.md).

## Decide

Send a `schema` for a flat object with 1–32 properties. Use a fixed `enum`
of 1–32 distinct labels, a `boolean`, or an `integer` with inclusive bounds
spanning at most 10 levels. The optional `description` is the instruction
for that field. Unconstrained strings and nested objects are unsupported.

```json
{"id":3,"op":"decide","state":"I forgot my password and need help urgently.","min_confidence":0.75,"schema":{"type":"object","properties":{"team":{"enum":["payment","delivery","access"],"description":"Which team should help?"},"urgent":{"type":"boolean","description":"Does the user request urgent help?"},"priority":{"type":"integer","minimum":1,"maximum":3}}}}
```

Every object in the schema must have unique keys. Repeating a field or
constraint returns `invalid_request` before inference.

The reply contains a value for each field. An optional `min_confidence` in
[0, 1] gates each field independently. Below-threshold fields become JSON
null. Omitting the threshold leaves the gate off. An explicit
`"min_confidence": null` returns `invalid_request`. For example, the English
INT8 model returned the following partial decision.

```json
{"id":3,"model":"english","fields":{"team":null,"urgent":true,"priority":null}}
```

Treat null as an abstention. An invalid or truncated result fails the entire
request. The operation never reads or writes the selection cache. Passing
`cache` or other selection-only settings is an error.

## Predict

Use `predict` when the caller needs the scores behind each answer. Send an
ordered array of 1–32 question objects with unique string IDs and string
instructions. Each object must name its fields, including `type`, `id` and
`instructions`. A positional array in place of a question returns
`invalid_request` in all three prediction operations. Choice option pairs
remain ordered arrays of label and description.
Question IDs and choice labels must be nonblank, control-free and at most
512 UTF-8 bytes each. Omit unused options. The three prediction operations
reject unknown fields and never read or write cached selections.

```json
{"id":6,"op":"predict","state":"Please help urgently, I forgot my password","min_confidence":0.8,"questions":[{"id":"team","type":"choice","instructions":"Which team?","options":[["payment","billing"],["access","login"]]},{"id":"priority","type":"score","instructions":"Priority","levels":["low","normal","high"]},{"id":"urgent","type":"noul","instructions":"Does the user request urgent help?"}]}
```

| Type | Question fields | Answer fields |
|---|---|---|
| `choice` | `options` holds 1–32 pairs of unique string label and string description | `choice` is a highest-probability label. `probabilities` maps each label to its probability. |
| `score` | `levels` holds 1–10 strings in ascending order | `score` is the expected zero-based level. `probabilities` is an array in level order. |
| `noul` | Optional `if_false` and `if_true` strings describe each outcome. Optional `labels` names both outcomes. | `probability` estimates the chance that the statement holds. |

For example, `"labels":{"false":"Nei","true":"Ja"}` changes the two outcome
names while retaining the descriptions. Set `"if_false":"Kan vente"` and
`"if_true":"Svar nå"` to supply Norwegian descriptions too. Both names must
be distinct after trimming, nonblank, control-free and at most 512 UTF-8
bytes each. Omit `labels` to keep the defaults. Boolean options always
appear in false, true order.

The English INT8 checkpoint returned this example. Match answers by ID and
probabilities by label, regardless of JSON object key order.

```json
{"id":6,"model":"english","input_tokens":98,"answers":{"team":{"type":"choice","choice":"access","probabilities":{"payment":0.118,"access":0.882},"confidence":0.4764,"answer_confidence":0.882,"act_probability":1.0,"low_confidence":false},"priority":{"type":"score","score":1.1231,"probabilities":[0.1099,0.6571,0.233],"confidence":0.219,"answer_confidence":0.6571,"act_probability":1.0,"low_confidence":true},"urgent":{"type":"noul","probability":0.8956,"confidence":0.8956,"answer_confidence":0.8956,"act_probability":1.0,"low_confidence":false}}}
```

`input_tokens` counts non-padding tokens across questions and any scan windows.
`answer_confidence` is the highest option probability. `confidence` measures
distribution concentration for choices and scores, and equals `answer_confidence`
for noul. The action head reports `act_probability`. Callers remain responsible
for action policy. The model rounds probabilities independently to four decimal
places, so their sum may differ slightly from 1.

For `predict` and `predict_batch`, an optional `min_confidence` in [0, 1] sets
`low_confidence` when `answer_confidence` falls below the threshold. The scores
remain available. With no gate the flag is false.

### Predict batch

```json
{"id":7,"op":"predict_batch","states":["I forgot my password.","Where is my parcel?"],"questions":[{"id":"urgent","type":"noul","instructions":"Does the user request urgent help?"}],"batch_size":1}
```

Supply 1–16 strings in `states`, with at most 64 state and question pairs in
total. Each state routes independently. The reply contains `id` and `rows`.
Each row has `model`, `input_tokens` and `answers` as above, in the original
state order. One invalid or truncated result fails the entire call.

With `batch_size` set to 1, the worker scores byte-identical state strings
once per request and returns a row for each occurrence. This assumes a
deterministic tokenizer and model.

Both batch and long prediction support `batch_size` from 1 to 16. The default
of 1 separates states or windows. With dynamic INT8, questions for the same
state or window still share activation ranges. Changing the question set or
increasing the batch size can change scores and confidence gates. For an
independent decision, submit one question or schema field per request and
keep the default batch size.

### Predict long

```json
{"id":8,"op":"predict_long","state":"I need help.","questions":[{"id":"urgent","type":"noul","instructions":"Does the user request urgent help?"}],"window":128,"stride":64}
```

The optional window size is 32–4096 state tokens. An explicit `stride` requires
`window` and ranges from 16 to that window size. The engine reduces windows to
fit the question budget. Defaults use the checkpoint budget and a half-window
stride. The worker permits up to 128 actual window and question pairs, checked
before inference. A larger scan returns `invalid_request`.

The reply has the same shape as `predict`. Each answer also includes `window`,
either null for a single pass or an object with zero-based `index`, inclusive
`token_start`, exclusive `token_end` and total window `count`. Each question
selects the window with the greatest answer confidence, or greatest probability
of true for noul. Scores describe that window. Long prediction has no confidence
gate and rejects `min_confidence`.

## Clear

Clear cached selections without unloading either model. The second frame
below is the worker's reply.

```json
{"id":4,"op":"clear"}
{"id":4,"cleared":true}
```

## Errors

```json
{"id":5,"error":"invalid_request"}
```

Invalid requests return `invalid_request`. An invalid or missing id, conflicting
top-level ids, or a frame that cannot be parsed returns id 0. Repeating the
same valid id rejects the frame but preserves that id in the error reply.
Other codes include `truncated`,
`invalid_output`, `inference_failed` and `response_too_large`. Error frames
omit input text. Oversized or unterminated input frames close the pipe.
Discard the child on missing, malformed or out-of-sequence replies. A cancelled
call must either drain its response or close the child before the next call.

## Raw graph compatibility

For an existing client that already tokenizes its own local sequential ONNX
export, start a separate child with the following arguments.

```text
veya-worker --graph <absolute model.onnx path> --runtime <absolute ONNX library> --threads <1..64>
```

Use trusted local artifacts. This mode opens one CPU session with full graph
optimization and accepts neither `--model` nor `--multilingual`. The graph must
declare the five named inputs and two outputs below. The worker writes the
eight ASCII bytes `VEYAORT1` after loading and checking the graph interface.
All further traffic is binary. Keep stdin and stdout separate from stderr.

Each request starts with three little-endian unsigned 32-bit integers giving
`rows` (1–256), `width` (1–4096) and `columns` (2–128). Append these contiguous
row-major arrays in order, using little-endian integers and no alignment gaps.

| Input | Type | Shape | Constraints |
|---|---|---|---|
| `input_ids` | int64 | rows × width | Nonnegative token IDs from the graph's vocabulary |
| `attention_mask` | int64 | rows × width | 0 or 1 |
| `marker_pos` | int64 | rows × columns | Zero-based token positions below width, including masked slots |
| `marker_mask` | bool, one byte | rows × columns | 0 or 1. Each row needs an active marker. Active markers must refer to attended tokens. |
| `qtype` | int64 | rows | 0 for choice, 1 for score, 2 for noul |

Read exactly `4 * rows * (columns + 2)` bytes before sending another request.
The first array is `logits` (rows × columns), followed by `act_logits`
(rows × 2). Both arrays contain row-major little-endian float32 values.
There is no response header, length prefix or padding. Only masked option
logits may contain negative infinity. All other results must be finite.
The caller owns tokenization, padding, calibration and interpretation.

Close stdin between requests for a successful shutdown. A partial frame,
invalid input, incompatible graph or inference failure ends the process with
a nonzero status. Discard an incomplete response and terminate the child on
cancellation. These limits bound the wire tensors. The supplied model and its
intermediate activations determine additional CPU and memory use.
