# Veya local HTTP service

`veya-serve` starts one trusted [Veya worker](../../veya-rust/PROTOCOL.md), loads local models and listens on IPv4 loopback. Use the worker directly if your application can exchange JSON through private pipes.

## Run

Build both binaries from the repository root. When using a custom Cargo target directory, substitute its paths below.

```powershell
cargo build --locked --release --bin veya-worker
cargo build --locked --release --manifest-path tools/serve/Cargo.toml
$worker = (Resolve-Path .\target\release\veya-worker.exe).Path
.\tools\target\release\veya-serve.exe --worker $worker --model $env:VEYA_TEST_MODEL --runtime $env:ORT_DYLIB_PATH --threads 4 --port 8000
```

See [local setup](../../LOCAL_SETUP.md) for model and runtime paths. Add `--multilingual` and the absolute path to a second checkpoint to route non-English inputs. Use `--port 0` for an OS-assigned port. Without flags the server reads `VEYA_PORT` and `VEYA_THREADS`, defaulting to port 8000 and one CPU thread. Press Ctrl+C to stop accepting requests, interrupt pending reads and inference, and reap the worker.

Any local process can use the default service. For a shared machine, set a private, nonempty `VEYA_API_KEY` in the server's environment before startup and send it as a bearer token over loopback. The worker does not inherit that setting. Do not expose this service through a reverse proxy. The service rejects browser origins, cross-site fetch metadata, non-local Host headers and forwarded requests. It does not log request text, write decisions to disk or contact remote inference endpoints.

## Make a request

For a named `noul` question, `labels` supplies the two outcome names and
`criteria` describes them. Both use the keys `false` and `true`.
See the [shared question format](../worker-io/README.md).

In a second shell, send one JSON object per POST using HTTP/1.1, Content-Length and application/json.

```powershell
$headers = @{}
if ($env:VEYA_API_KEY) { $headers.Authorization = "Bearer $env:VEYA_API_KEY" }
$body = '{"state":"I forgot my password","questions":{"team":{"type":"choice","instructions":"Which team?","criteria":{"billing":"payments","access":"login issues"}}}}'
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Headers $headers -Body $body
```

`GET /health` returns only `{"status":"ok"}` when the worker is online and 503 if it is unavailable. No key is required for this probe.

| POST path | Result |
|---|---|
| `/select` | One label and scores, or a reason for abstaining |
| `/decide` | Fields from a bounded schema, using null for abstentions |
| `/predict` | Typed answers with scores and input usage |
| `/predict_batch` | Rows in input order, with language routing per state |
| `/predict_long` | Windowed prediction with evidence locations |
| `/clear` | Send `{}` to clear cached selections in this server |
| `/v1/systemone` | Jev-style answers, usage and routing |
| `/v1/systemone/batch` | Jev-style results and total usage |

Use the [worker fields and limits](../../veya-rust/PROTOCOL.md) and omit `id` and `op`. The server owns frame IDs. State may also be a nonempty JSON object. Named question maps support choice criteria keyed by label, score criteria as an ascending list and noul labels keyed by false and true. To use the minimal Jev wire format, set `VEYA_JEV_STRICT=1` before startup. The two Jev endpoints return the head name as `model` and include the actual selected checkpoint under `routing.model` unless strict mode is enabled.

Selection caching is opt-in and shared across clients of this process. Leave `cache` off for private text. Use `/clear` between sessions. The service has no remote checkpoint loading, persistent cache or automatic request coalescing. Extra controls unsupported by the worker are rejected. Send explicit batches of up to 16 rows within the 64-pair budget.

Requests have a ten-second receive deadline, an 8 KiB header limit and a 64 KiB body and worker-frame limit. A busy worker replies with 503 and a retry hint. An inference timeout at 30 seconds discards the worker and returns 504. The next inference request starts a fresh worker, with an empty cache, within that request's time budget. The server never replays a failed request. Responses include inference timing for successful inference requests.

## Local validation

Default tests cover HTTP parsing, auth, host and origin rules, request conversion and Jev contracts. To also run the loopback test, set `VEYA_TEST_RUST_WORKER`, `VEYA_TEST_MODEL` and `ORT_DYLIB_PATH` to absolute local paths.

```sh
cargo test --manifest-path tools/serve/Cargo.toml --release --locked --all-targets -- --include-ignored --test-threads=1
```
