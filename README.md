# Veya

Veya is a local decision engine written in Rust. Give it a request and a set of
permitted options. It returns a choice with scores or a reason it could not
choose. For example, an app can ask whether “I was charged twice” belongs with
billing or account support.

Veya runs a [Laya](https://github.com/NandhaKishorM/laya) checkpoint through
ONNX Runtime. The host application supplies the context, checks the result and
decides whether to act. Veya does not read the screen, launch apps or send data
to a provider.

## Get started

Use Rust 1.92 or later. From the repository root, build the local worker.

```sh
cargo build --release --locked --bin veya-worker
```

The build needs Cargo dependencies. Inference needs a local sequential ONNX
export and an ONNX Runtime library with API 27. The engine downloads neither.
Follow [Local setup](LOCAL_SETUP.md) to make your first decision.
If you have a source checkpoint, [export it locally](tools/model/README.md).

## Choose an interface

| Integration | When to use it |
|---|---|
| [Command line](LOCAL_SETUP.md#one-request-from-the-command-line) | Read a single JSON request and print its result. |
| [Rust library](veya-rust/README.md) | Embed an engine in your application and reuse prepared catalogs. |
| [Private worker](veya-rust/PROTOCOL.md) | Run inference in a child process. Send one JSON request at a time over private pipes. |
| [HTTP service](tools/serve/README.md) | Call a resident worker from a local application over IPv4 loopback. |
| [MCP server](tools/mcp/README.md) | Give an MCP host access to local decision tools over standard input and output. |

For routing, [selection](docs/selection.md) checks candidates against a fallback
and can abstain when the answer changes with option order. For structured data,
ask for a flat object with enum, boolean and bounded integer fields. For more
detail, request typed scores for a single input, a batch or overlapping windows
of a longer document.

## Adapt a local model

For a vocabulary or routing change, first try updating the caller's
candidate descriptions and measuring the results. To adapt the model,
[tune the final scoring layer](tools/train/README.md) or
[train the encoder and decision head together](tools/finetune/README.md).
The [Rust tools](tools/README.md) also export checkpoints and fit
temperatures from labeled predictions.

## Project guides

[Contributing](CONTRIBUTING.md) · [Measuring performance](BENCHMARKS.md) ·
[Security](SECURITY.md) · [Apache 2.0 license](LICENSE)
