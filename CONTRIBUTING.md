# Contributing to Veya

Veya makes decisions locally. Keep model loading and inference independent of
hosted services. The calling application owns screen context, provider routing,
permissions and action execution. Keep application names and workflows out of
the engine.

## Work on the Rust crate

Use Rust 1.92 or later with Cargo, rustfmt and Clippy. Follow
[Local setup](LOCAL_SETUP.md) for native dependencies. Run the following
commands from the repository root. Repeat them from `tools/` for the
[local tools](tools/README.md) and from `tools/pack-worker/` for the
Windows packager. Each workspace has its own lockfile. Skip the doc test
command for the binary-only packager.

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked --all-targets
cargo test --locked --doc
cargo build --locked --release
```

For changes to Rust documentation, also run `cargo doc --locked --no-deps`.
The standard run skips tests requiring local model files or ONNX Runtime.
For the integration run, return to the repository root after building the
worker. Set `VEYA_TEST_MODEL` to the absolute English INT8 export directory
and `ORT_DYLIB_PATH` to the absolute native library path. In PowerShell,
provide the built worker to the local HTTP and MCP tests.

```powershell
$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { '.\target' }
$env:VEYA_TEST_RUST_WORKER = (Resolve-Path (Join-Path $target 'release\veya-worker.exe')).Path
cargo test --release --locked --all-targets -- --include-ignored --test-threads=1
cargo test --release --locked --manifest-path tools/Cargo.toml --workspace --all-targets -- --include-ignored --test-threads=1
```

For checkpoint conversion changes, [test both exported graphs](BENCHMARKS.md#test-an-export)
and compare routing quality on labeled cases for each language.

For changes to the worker, include a runnable contract check under
[veya-rust/tests](veya-rust/tests). Update the
[protocol](veya-rust/PROTOCOL.md) for wire changes and the
[library guide](veya-rust/README.md) for API changes. Include a failure case,
such as rejected input or an abstention, alongside the successful case.

## Submit a change

- Rebase on the latest `main`. Keep each commit focused and use a conventional
  prefix such as `fix(router):`, `perf(common):` or `test(batch):`.
- Follow the surrounding style. Keep unrelated formatting out of the diff.
- Write the pull request in English. Describe the observed problem, the change,
  the checks you ran and any skipped coverage.
- For changes to latency, memory, confidence or accuracy, include
  [before and after measurements](BENCHMARKS.md) on the same workload.
- Keep private text, credentials, model weights and compiled artifacts out of
  the repository. Report security concerns [privately](SECURITY.md).

The [Code of Conduct](CODE_OF_CONDUCT.md) applies. Contributions are licensed
under [Apache 2.0](LICENSE).
