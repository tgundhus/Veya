# Run Veya locally

Run these commands from the repository root. Use Rust 1.92 or later, Git and
a native linker for your target. On Windows x64, use the MSVC Rust toolchain
with Visual Studio C++ build tools and the Windows SDK.

## Build

```sh
cargo build --locked --release --bin veya-worker
```

Cargo needs the pinned Git and registry dependencies on first use. Add
`--offline` once those dependencies are cached. The default binary location is
`target/release/`. A configured Cargo target directory takes precedence.
For export, fine-tuning, calibration, HTTP or MCP, see the
[tools workspace](tools/README.md). The worker can run on its own.

## Prepare local files

Use a trusted sequential-layout English export and an ONNX Runtime CPU library
supporting API 27 for your architecture. The example below uses an x64 Windows
library named `onnxruntime.dll`. Keep its native dependencies alongside it.
The model directory should contain the following files.

```text
english/
  model.onnx
  model.onnx.data       (if referenced by the graph)
  scorer.bin            (for a training-enabled export or tuned model)
  rl_agent_config.json
  tokenizer/
    tokenizer.json
```

Preserve the names and relative paths of any external tensor files. Supply
the model directory itself to the worker. An optional second export with the
same layout enables multilingual routing.

### Start from a source checkpoint

Skip this step if you already have an ONNX export. To convert a local
sequential checkpoint, put its weights, tokenizer and configuration in
`models/source` as described in the [export guide](tools/model/README.md).
Choose a new destination directory.

```sh
cargo run --release --locked --manifest-path tools/Cargo.toml --bin veya-model -- export --checkpoint models/source --output models/english
```

This writes an FP32 graph. For the original English and multilingual
checkpoints, use the [reference comparison](BENCHMARKS.md#verify-an-fp32-export)
before evaluating a quantized or tuned version.

## Make a decision

In PowerShell, adjust the two local paths. The command sends one request,
closes standard input and lets the worker exit after it replies.

```powershell
$env:VEYA_TEST_MODEL = (Resolve-Path -LiteralPath '.\models\english').Path
$env:ORT_DYLIB_PATH = (Resolve-Path -LiteralPath '.\runtime\onnxruntime.dll').Path
$request = '{"id":1,"op":"select","state":"I paid twice.","instructions":"Which team?","options":[["billing","charges"],["support","login problems"]]}'
$request | cargo run --locked --release --quiet --bin veya-worker -- --model $env:VEYA_TEST_MODEL --runtime $env:ORT_DYLIB_PATH --threads 4
```

The worker first prints a readiness frame with `ready` set to `true` and
`version` set to `1`. The decision should carry `id` 1. Read `choice` only
when `reason` is `selected`. Abstention is a valid outcome. An `error` field
indicates that the request failed.

For repeated requests, start the executable directly and keep the pipes open.
Pass `--multilingual` with a second absolute model directory to enable automatic
language selection. Read the [worker protocol](veya-rust/PROTOCOL.md) for the
supported operations and limits.

## One request from the command line

With a subcommand, `veya-worker` runs one request and exits. Using the
same variables and request from above, run this command from the repository root.

```powershell
$request | cargo run --locked --release --quiet --bin veya-worker -- select --model $env:VEYA_TEST_MODEL --runtime $env:ORT_DYLIB_PATH --threads 4
```

Choose `select`, `decide`, `predict`, `predict-batch` or `predict-long`. The
input is one UTF-8 JSON object. You can omit `op` and `id` here. Use
`--input` to read a file. The CLI emits one result and exits successfully
even if the decision abstains.

## Worker troubleshooting

| Symptom | What to check |
|---|---|
| Exit code 2 | Supply each required flag once. Use absolute paths and a thread count between 1 and 64. |
| Exit code 3 in JSON mode | Verify the model layout, runtime API, native dependencies and architecture. |
| Exit code 4 in JSON mode | Check the pipes and send complete newline-terminated frames of at most 65,536 bytes before the newline. |
| `invalid_request` | Compare the fields, types and limits with the protocol for that operation. |

The model tests use the same two environment variables. See
[Contributing](CONTRIBUTING.md) for commands.
