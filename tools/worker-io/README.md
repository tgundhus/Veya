# Local worker transport

The HTTP and MCP tools share this crate. `Worker::spawn` starts a trusted executable by absolute path using separate arguments. Keep a worker for one local session and reuse it across sequential calls. The client owns the wire ID and checks the startup version, response sequence, line length and final newline. A valid request error stays in the JSON reply. On a transport error discard the session. The client never retries a request automatically.

`Worker::call` waits up to 60 seconds. `Worker::call_timeout` lets a host choose a shorter deadline. A timed-out request, lost child or malformed frame closes the child and invalidates the session. Dropping a live worker also reaps the child.

`mapping::normalize` adapts named questions, structured states and model or language hints before requests are sent. The [worker protocol](../../veya-rust/PROTOCOL.md) remains the contract for model operations.

For a named `noul` question, `labels` supplies both Boolean outcome names. Each
optional `criteria` entry maps to `if_false` or `if_true`. You can specify both
labels and criteria. Supplying two descriptions for one outcome is an error.
Clients that previously used `labels` for descriptions should use `criteria`.
See the [Norwegian example](../train/README.md#data) for the shared format.
