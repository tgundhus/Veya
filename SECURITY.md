# Security policy

Security fixes for the Rust engine and worker land on `main`.

## Report an issue

Report suspected vulnerabilities privately to the maintainer,
[Tobias Gundhus](https://github.com/tgundhus). Keep sensitive details out
of public issues, pull requests and discussions.

Include the affected commit, operating system, architecture, runtime version
and a minimal reproduction using synthetic input. Explain the observed impact.
Omit credentials, private request text, personal paths and proprietary weights.

## Running the worker

- Use trusted copies of the worker, native libraries, tokenizer, model graph
  and external tensor data. Verify their provenance and digests before loading.
  Resolve absolute paths from application configuration. Keep untrusted input
  out of executable and library paths.
- Launch the worker directly with separate arguments and private pipes.
  Run it with the privileges it needs for local inference. Process separation
  alone leaves the worker with the permissions of its account.
- Follow the [protocol](veya-rust/PROTOCOL.md) limits. Set host deadlines
  and bound concurrent workers. The size of a frame cannot predict the memory
  a particular model will allocate.
- Wait for readiness in JSON mode. Match each reply to the outstanding
  request. Discard a worker that returns incomplete or out-of-sequence
  responses. After cancellation, drain the outstanding reply or stop the child.
- Supply only the context needed for a decision. The optional selection
  cache holds up to 64 results in memory, including selected labels. Leave
  it disabled for private inputs. Clear it on session or privacy changes and
  close the process when a user session ends.
- Treat decisions as predictions. Before acting, check that the target
  still exists, the request permits the action and the user has authority.
  Handle errors, abstentions and uncertain fields explicitly.
