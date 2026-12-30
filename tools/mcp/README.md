# Veya MCP

Connect an MCP client to Veya over standard input and output. Use this tool when an agent needs the local model to score questions or choose among permitted options. It does not drive the desktop or grant permission to act.

## Build

From the repository root, use the Rust toolchain and [prepare a local export](../../LOCAL_SETUP.md). The MCP executable and the worker have independent lockfiles.

```sh
cargo build --locked --release --bin veya-worker
cargo build --locked --release --manifest-path tools/mcp/Cargo.toml
```

## Configure the MCP host

Set the command and arguments in your MCP client's local server settings. Replace the example paths with absolute paths to trusted local files. If a Cargo target directory is configured, use that directory for the binaries.

```json
{
  "mcpServers": {
    "veya": {
      "command": "C:/workspace/Veya/tools/target/release/veya-mcp.exe",
      "args": [
        "--worker", "C:/workspace/Veya/target/release/veya-worker.exe",
        "--model", "C:/models/english",
        "--multilingual", "C:/models/multilingual",
        "--runtime", "C:/runtime/onnxruntime.dll",
        "--threads", "4"
      ]
    }
  }
}
```

Omit `--multilingual` for one English checkpoint. The default thread count is one.
The first inference starts one worker. It stays resident until the session closes.
Initialization, status and routing can run before loading weights.

## Make a request

For named Boolean questions, use `labels` for the two outcome names and
`criteria` for their descriptions. Both use the keys `false` and `true`.
See the [shared question format](../worker-io/README.md).

After MCP initialization, use `tools/list` for input schemas. This `tools/call` request scores a synthetic support message.

```json
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"veya_predict","arguments":{"state":{"message":"Please refund the duplicate charge."},"questions":{"team":{"type":"choice","instructions":"Which team should handle the request?","criteria":{"billing":"payments and refunds","access":"login issues"}}}}}}
```

| Tools | Behavior |
|---|---|
| `veya_status`, `veya_route`, `veya_route_batch` | Check readiness or select a local checkpoint. |
| `veya_select`, `veya_clear` | Select one permitted label or abstain. The selection cache is opt-in. Clear it when changing contexts. |
| `veya_decide` | Return a flat object in `fields` and `values`. Treat a null field as an abstention. |
| `veya_predict`, `veya_predict_batch`, `veya_predict_long` | Read scores for one state, several states or overlapping windows. A batch of `states` shares one question set. A list of `requests` uses individual calls in order and returns model counts. |
| `veya_shortlist`, `veya_tournament` | Rank lexically or run elimination rounds over a total of up to 1,024 choices. Scores apply only to finalists. |
| `veya_preset` | Use triage, email, guard, moderation or model_router. A string state is wrapped in the expected named field. |

The server accepts a single JSON-RPC message per UTF-8 line with a limit of 128 KiB excluding the newline. Requests run sequentially. It returns both text and structured content on success. Check `isError`, confidence and the selection reason before acting. A dropped session loses the in-memory cache. Input text is excluded from error responses.

The [worker protocol](../../veya-rust/PROTOCOL.md) defines individual operation limits, including the 64 KiB frame limit. Named question maps and ordered worker arrays are accepted. Object states are serialized to compact JSON. Use `language` or `lang` for explicit routing. A model or task pin accepts English or multilingual. Unsupported controls, including custom option permutations, are rejected. This process does not provide remote inference or code execution.

## Verify

```sh
cargo test --manifest-path tools/mcp/Cargo.toml --locked --all-targets
```

For the real pipe and model check, set `VEYA_TEST_RUST_WORKER`, `VEYA_TEST_MODEL` and `ORT_DYLIB_PATH` to the same trusted paths as in your client, then append `-- --include-ignored --test-threads=1`.
