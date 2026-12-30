# Embed Veya in Rust

`veya-core` runs local decisions on sequential ONNX exports. The crate pins
[Laya’s Rust engine](https://github.com/NandhaKishorM/laya/tree/ea0e4d3c9a319372534542f9f66cae4b3a1a23c9/laya-rust)
with model and runtime downloads disabled. Follow [Local setup](../LOCAL_SETUP.md)
to prepare the model directory and native library.

Add a path dependency to your application's `Cargo.toml`. Adjust the path
relative to that file.

```toml
[dependencies]
veya-core = { path = "../Veya/veya-rust" }
serde_json = "1"
```

## Select from a catalog

Prepare a catalog once per set of options. Keep the engine and catalog alive
across related requests. Only `Outcome::Selected` carries an eligible label.

```rust
use std::path::Path;
use veya_core::{ChoicePolicy, Engine, Outcome};

fn route(model: &Path, library: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::open(model, library, 4.try_into()?)?;
    let catalog = ChoicePolicy::default().prepare(
        "Which team should handle this request?",
        &[("billing", "payments and refunds"), ("support", "login and access")],
    )?;
    let decision = engine.select("My card was charged twice.", &catalog)?;
    match decision.outcome {
        Outcome::Selected { choice, .. } => println!("{choice}"),
        other => println!("Undecided ({other:?})"),
    }
    Ok(())
}
```

By default the [selection policy](../docs/selection.md) sorts labels and
evaluates groups of nine candidates plus a fallback. Each group runs separately
so its INT8 activation range is independent of other groups. If one label
wins, a second pass reorders the candidates to check the result. The two
passes must agree. The default minimum confidence is 0.75.

Use `Engine::select_limited` with `InputLimit::Head` or `InputLimit::Model`
to reject requests that reach the corresponding token budget. Every mode
rejects actual truncation. The [select example](examples/select.rs) reads
one JSON request per line and prints each serialized decision.

## Read scores or structured fields

| Method | Result |
|---|---|
| `predict` | Typed answers to one or more questions about a state |
| `predict_independent` | One typed prediction per question, each scored in isolation |
| `predict_batch` | One prediction per state, preserving input order |
| `predict_long` | An answer per question with its strongest scan window when multiple windows are scored |
| `decide` and `decide_batch` | Flat objects containing enum labels, booleans or bounded integers |
| `decide_independent` | One flat object with each field scored in isolation |

A `choice` answer contains a label and its distribution. A `score` answer
reports an expected zero-based level. A `noul` answer estimates the probability
that a statement holds. Use the matching accessor on each answer.

```rust
use serde_json::json;
use veya_core::{BatchOptions, Engine, Error, Question, QuestionSet};

fn triage(engine: &Engine) -> Result<(), Error> {
    let questions = QuestionSet::new()
        .with("team", Question::choice("Which team should help?", [
            ("payment", "billing and charges"),
            ("access", "login and password problems"),
        ])?)?
        .with("priority", Question::score("Priority", ["low", "normal", "high"])?)?;
    let states = [json!("I forgot my password."), json!("Please refund this charge.")];
    let options = BatchOptions::new().batch_size(1);
    for row in engine.predict_batch(&states, &questions, &options)? {
        if let Some(team) = row["team"].as_choice() {
            println!("{} {:?}", team.choice, team.probabilities);
        }
    }
    Ok(())
}
```

For longer documents, use `LongOptions` with `predict_long` and inspect each
answer's `window()` for token offsets.

## Isolate questions on dynamic INT8 models

`batch_size(1)` separates states. Questions for one state still share
activation ranges. Adding a question can change another answer's score and
whether it passes a confidence gate. When that matters, use
`predict_independent` for typed answers or `decide_independent` for a schema.
Both take `PredictOptions` and run one forward pass per question. Expect
higher latency for larger sets. Evaluate thresholds using the same method
you will use in production.

```rust
use veya_core::{Engine, Error, PredictOptions, QuestionSet};

fn score(engine: &Engine, questions: &QuestionSet) -> Result<(), Error> {
    let options = PredictOptions::new();
    for row in engine.predict_independent("I paid twice.", questions, &options)? {
        for (id, answer) in row.iter() {
            println!("{id} {}", answer.answer_confidence());
        }
    }
    Ok(())
}
```

Each question starts with a fresh copy of the same state. Per-call hooks
run once per question, in declaration order. A hook that substitutes a cached
answer must return a matching single-question prediction. Each row retains
its own token accounting. A failed question stops the call and discards prior
rows. An empty question set returns an empty vector without invoking hooks.

## Gate individual fields

`decide_with_options` projects the most likely value for each field. A field
below its confidence threshold becomes JSON null. Omit the gate by calling
`decide`. For typed scores, `predict_with_options` retains each answer and
sets its `low_confidence()` flag when it falls below the gate.

For cached results, use `ctx.skip(...)` in a start hook so the engine can
apply the current confidence gate. End hooks run after gating. If an end
hook replaces a typed answer with a stale threshold, verdict or flag, the
whole call returns `Error::InvalidOutput`. Schema methods check the final
score against the requested threshold and return null for rejected fields.

```rust
use serde_json::json;
use veya_core::{Engine, Error, MinConfidence, PredictOptions};

fn review(engine: &Engine) -> Result<(), Error> {
    let schema = json!({"type":"object","properties":{
        "team":{"enum":["billing","access"],"description":"Which team should help?"},
        "urgent":{"type":"boolean","description":"Does the user request urgent help?"},
        "priority":{"type":"integer","minimum":1,"maximum":3}
    }});
    let options = PredictOptions::new().min_confidence(MinConfidence::scalar(0.75)?);
    let fields = engine.decide_with_options("I forgot my password.", &schema, &options)?;
    if fields["team"].is_null() {
        println!("Ask for clarification");
    }
    Ok(())
}
```

## Own the runtime

Use one absolute ONNX Runtime library path per process. When the application
owns the ONNX environment and loads multiple checkpoints, construct
`Runtime::new` before opening engines. Call `Runtime::open` for each directory
to share the CPU thread pool. `routing::use_multilingual` accepts the input
text and a language hint. An explicit English tag chooses the primary model,
another explicit language chooses the multilingual model, and `auto` invokes
local detection.

For a separate process, use the [private worker](PROTOCOL.md). It can keep
both models loaded and process one request at a time. Only selection supports
optional result caching. Clear the cache before changing session or privacy
settings. The host remains responsible for checking any proposed action.
