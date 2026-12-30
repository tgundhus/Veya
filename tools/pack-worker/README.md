# Package the Rust worker

From the repository root, set the two paths in this command to the verified
Glide runtime folder and a distribution folder.

```text
cargo run --manifest-path tools/pack-worker/Cargo.toml --locked --release -- --runtime path/to/Glide/runtime --output dist
```

The packager reads a release build of `veya-worker.exe`, pinned Windows x64
libraries and notices from the supplied runtime. Build the worker with compiler
paths remapped before packaging. Inputs are never executed. The ZIP contains
the [protocol](../../veya-rust/PROTOCOL.md), offline usage notes, the
[license](../../LICENSE), runtime files, notices and payload checksums.
Model weights are distributed separately. The ZIP and its SHA-256 sidecar
must both have unused names in the output folder.

## Include the local tools

To ship model export, fine-tuning, calibration, loopback HTTP and MCP support,
build the tools from this checkout and pass their release directory. Keep
the same path remapping flags used to build the worker.

```text
cargo build --manifest-path tools/Cargo.toml --workspace --bins --release --locked --offline
cargo run --manifest-path tools/pack-worker/Cargo.toml --release --locked --offline -- --runtime path/to/Glide/runtime --output dist --tools tools/target/release
```

If `CARGO_TARGET_DIR` is set, substitute its `release` directory for
`tools/target/release`. The packager expects all five native executables.
It reads the locked Windows dependency graph using offline Cargo metadata,
checks the shared notices supplied with the runtime, and adds the other
license texts to `Notices/Tools.txt`. The ZIP includes synthetic data
and commands to exercise the tools.

Choose the worker-only or the tools build before publishing. Both use
`veya-rust-windows-x64-beta45.zip`.

For an offline build with a populated Cargo cache, add `--offline` before
`--release`. Run the local checks with
`cargo test --manifest-path tools/pack-worker/Cargo.toml --locked`.
