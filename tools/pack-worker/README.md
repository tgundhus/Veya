# Package Veya for Windows x64

The worker kit builds independently from the Veya checkout, a local ONNX
Runtime package, the Visual C++ runtime DLLs and a populated Cargo cache.
Choose a fresh output folder. Each variant writes
`veya-rust-windows-x64-rc4.zip` and its `.sha256` sidecar.

## Build from local inputs

Use PowerShell from the repository root with the x64 MSVC Rust toolchain.
Set `$vc` to a local directory containing the x64 14.44.35211.0 versions of
`msvcp140.dll`, `msvcp140_1.dll`, `vcruntime140.dll` and `vcruntime140_1.dll`.
Include `vcomp140.dll` there if a packaged binary references it. Set `$onnx`
to the unpacked Microsoft.ML.OnnxRuntime 1.30.0 NuGet package containing
`runtimes/win-x64/native/onnxruntime.dll`, `LICENSE` and `ThirdPartyNotices.txt`.

```powershell
$vc = 'D:\dependencies\msvc-x64'
$onnx = "$HOME\.nuget\packages\microsoft.ml.onnxruntime\1.30.0"
$target = Join-Path $PWD '.tmp\veya-kit\target'
$env:CARGO_ENCODED_RUSTFLAGS = @(
    "--remap-path-prefix=$PWD=/veya"
    "--remap-path-prefix=$HOME=/home"
) -join [char]31
cargo build --bin veya-worker --release --locked --offline --target-dir $target
$inputs = @('--worker', "$target\release\veya-worker.exe", '--onnx', $onnx, '--vc-runtime', $vc)
cargo run --manifest-path tools/pack-worker/Cargo.toml --locked --release --offline -- @inputs --output dist\worker
```

The packager checks native x64 format, pinned DLL and ONNX notice hashes,
and embedded profile paths. It generates notices from locked offline Cargo
metadata and the current Rust toolchain. Use the same toolchain to build
the binaries and package them. Keep its `share/doc/rust` copyright and
license files installed. The packager never launches the input binaries.

## Include models or tools

The worker-only command above leaves model selection to the recipient.
To include inference models, supply a trusted sequential ONNX export and a
UTF-8 attribution notice for each model you have permission to distribute.
Each notice should identify the source, version, modifications and license.
The multilingual model is optional. Remove the second pair of arguments
to package English alone.

```powershell
$models = @(
    '--model', 'D:\models\english', '--model-notice', 'D:\models\english-notice.txt'
    '--multilingual', 'D:\models\multilingual', '--multilingual-notice', 'D:\models\multilingual-notice.txt'
)
cargo run --manifest-path tools/pack-worker/Cargo.toml --locked --release --offline -- @inputs @models --output dist\bilingual
```

Use the [Veya exporter](../model/README.md) layout. The kit includes
`model.onnx`, `tokenizer/tokenizer.json`, `rl_agent_config.json` and the
supplied `NOTICE.txt` under `models/english` or `models/multilingual`.
Tokenizers can be up to 128 MiB. The kit preserves optional
`tokenizer/tokenizer_config.json` settings, using the root-level
`tokenizer_config.json` only when the nested file is absent.
The packager reads the external tensor offsets and lengths for
`model.onnx.data` and, when referenced, `scorer.bin`. It requires an exact
file length for each and streams the bytes into the ZIP. Training graphs,
raw checkpoints, logs and unrelated files stay out of the kit.

For model export, scorer fine-tuning, calibration, loopback HTTP and MCP,
build all five tools and add `--tools` to either command. The kit also includes
their notices, synthetic examples and usage instructions.
The [full-encoder trainer](../finetune/README.md) is a separate source build.
Its CPU and CUDA dependencies are outside this inference kit.

```powershell
cargo build --manifest-path tools/Cargo.toml --workspace --bins --release --locked --offline --target-dir $target
cargo run --manifest-path tools/pack-worker/Cargo.toml --locked --release --offline -- @inputs --tools "$target\release" --output dist\tools
```

## Reuse a prepared runtime

If you already have a verified worker runtime with its `Notices` folder,
replace `@inputs` with `--runtime DIR`. The same optional tools and models
work with either layout.

```powershell
cargo run --manifest-path tools/pack-worker/Cargo.toml --locked --release --offline -- --runtime D:\staging\runtime --output dist\prepared
```

The kit contains the [protocol](../../veya-rust/PROTOCOL.md), offline
instructions, [license](../../LICENSE), notices and `SHA256SUMS`. Run
`cargo test --manifest-path tools/pack-worker/Cargo.toml --locked --offline`
for packaging checks. Before distributing model weights, extract the ZIP
and run a real [decision](../../LOCAL_SETUP.md#make-a-decision) with its
worker, DLL and model directory.
