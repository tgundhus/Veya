# Changelog

All notable changes to the `Veya.Onnx` NuGet package are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/). Releases are tagged `veya-dotnet-v<version>`.

## [0.1.0] - unreleased

First release: a port of the Veya Python SDK, tested against veya (Python) 0.3.24.

### Added

- `VeyaEngine`: `choice`, `score` and `noul` predictions over the exported ONNX checkpoints
  (english, multilingual, typed-decisions); all questions for a state run in one batched forward pass.
- Loads both ONNX layouts: the fused `model.onnx` and the split `encoder.onnx` + `head.onnx`.
- Answers report `confidence` and `answer_confidence` (added in Python 0.3.21).
- Python-compatible sequence building, JSON serialization and calibration, checked against goldens
  recorded from the Python SDK.
- Checkpoint router, language detection, email state and option shortlisting.
- Opt-in model download from Hugging Face.
- Samples: quickstart, routing and benchmark.

### Fixed

- An INT8 (dynamically quantized) export no longer answers a question differently depending on
  which other questions share the `Predict` call. Such a graph ranges its activations over the whole
  batch, padding included, so the engine now runs it one question per inference call. On the English
  INT8 checkpoint, over the 29 questions of the golden parity cases, sharing a call moved
  `answer_confidence` by up to 0.39 and changed 7 decisions; now none move. fp32 exports were not
  affected and still run as one batch.
- Undetermined Latin text uses the router's configured default, including its route reason.
- Language detection counts unlisted scripts, distinguishes mixed-language fields and lines
  (`MixedSegment`), and applies current script, stopword and loanword rules.
- Email cleaning preserves unpunctuated requests before disclaimers, distinguishes prose from
  signatures and reply headers, and handles Portuguese, Spanish and French client markers.
- Oversized questions report the surviving option markers and the actual sequence budget.
- Score legends return the same rendered criterion text shown to the model, including JSON for
  structured levels.
- Golden fixtures regenerated from current Python for all three checkpoints and routing.

### Known gaps

- Python-only opt-in features are not yet ported: abstention (`min_confidence`), `predict_long`,
  `lang_temperatures`, hooks, batching APIs, question option ordering and digest controls.
- `VeyaEmail.State` does not expose Python's `max_chars` keyword; use `CleanBody` with a custom
  budget and pass the cleaned body with `clean: false`.
- New Python usage diagnostics (`state_tokens`, `truncated`, `state_tokens_dropped` and
  `truncated_questions`) are not exposed by the .NET `Usage` record.
