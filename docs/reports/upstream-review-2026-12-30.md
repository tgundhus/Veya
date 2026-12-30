---
title: Laya upstream review, 30 December 2026
description: Selected router and ONNX improvements from Laya 0.7.1 and a local Rust selection experiment.
---

# Laya upstream review, 30 December 2026

The [range from 0.5.4 to 0.7.1](https://github.com/NandhaKishorM/laya/compare/60a6ce910b4a2edb2b77e00d8fddeb24349610c8...ea0e4d3c9a319372534542f9f66cae4b3a1a23c9)
contains 483 commits, including 294 non-merge commits. The fetched main branch and
the 0.7.1 tag both point to `ea0e4d3c9a319372534542f9f66cae4b3a1a23c9`. This review
selects changes for the classic local runtime on top of the [November review](upstream-review-2026-11-25.md).

## Changes adopted

- [Concurrent loads](https://github.com/NandhaKishorM/laya/commit/ed8bef7c).
  A request already waiting for a checkpoint can finish with that registration.
  The retired load cannot overwrite a replacement under the same name. In Veya's
  ONNX backend, replacing or removing a source also invalidates its graph path.
  Supply the matching export before loading the replacement.
- [Predictor signatures](https://github.com/NandhaKishorM/laya/commit/d8d2d9ca)
  and [hook completion](https://github.com/NandhaKishorM/laya/commit/0bc24f65).
  An internal TypeError no longer triggers another prediction. When usage or
  confidence processing fails, prediction hooks receive the error and finish.
- [Temperature validation](https://github.com/NandhaKishorM/laya/commit/5d873e6a)
  and [layout validation](https://github.com/NandhaKishorM/laya/commit/b32c262f).
  The Python ONNX loader checks configuration before allocating the session. It
  also applies the [UTF-8 BOM fix](https://github.com/NandhaKishorM/laya/commit/41f938a2)
  to config and calibration files.
- The experimental [Rust crate](https://github.com/tgundhus/Veya/tree/main/veya-rust)
  reuses the [upstream Rust ONNX backend](https://github.com/NandhaKishorM/laya/tree/ea0e4d3c9a319372534542f9f66cae4b3a1a23c9/laya-rust)
  with its download features disabled. Veya owns the [selection policy](../selection.md).
  Every candidate group, including the reversed verification pass, runs in a separate
  inference so a dynamic INT8 graph cannot mix the activation ranges of distinct questions.

## Evidence and limits

The [comparison script](https://github.com/tgundhus/Veya/blob/main/research/benchmarks/selection/compare_rust.py)
compares 72 synthetic requests in English and Norwegian Bokmål under both order
policies, then three cases with multiple groups or truncated state. All 147 choices,
reasons, pass counts and accepted scores matched Python on the English INT8 export.
The Windows run used CPU ONNX Runtime 1.30.0 and the English checkpoint from
[revision 7b928d8](https://huggingface.co/convaiinnovations/laya/tree/7b928d828b7b0e022f929d9bd2e44165aa270148).

The local .NET comparison also rotated candidate order and checked 288 decisions
for the same label, reason and pass count. All agreed. With order verification,
18 of 54 in-scope requests received a correct label and 36 received no label.
The model rejected all 18 out-of-scope requests. Implementation agreement does
not establish sufficient coverage for autonomous action.

Two warm Windows runs used eight inference threads, six warm-up calls and 144
timed requests per policy per runtime. The .NET calls ran in process. Rust
timings included a local JSON line round trip to a persistent release build.

| Policy | .NET median, ms | Rust median, ms |
|---|---|---|
| Single pass | 39.17 / 38.94 | 37.60 / 36.01 |
| Verify accepted decisions | 41.96 / 42.12 | 40.52 / 40.21 |

Each pair shows the two runs in order. The execution paths differ and the runs
were sequential. These observations do not isolate the cost of the language.

The initial Rust experiment covered a trusted local export and one checkpoint at a time.
The existing SDKs retain their own runtime paths. No new model weights, fitted
domain heads, Studio integration or CUDA optimizations were adopted. Before
switching a client, repeat the comparison on its own catalogs and supported models,
verify graph outputs before decoding and measure sustained latency and idle CPU.

## Follow-up integration

The [local selection API](../selection.md) also supports a resident Rust worker
with English and multilingual exports. Python, .NET and Node can use this worker.
Glide supplies its own candidate catalogs, policy, session cache and Windows actions.
The timings above describe the original comparison and exclude desktop automation.
