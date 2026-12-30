# Choose one option or abstain

Give Veya a state, a question and an ordered catalog. The caller owns the catalog and decides which actions are permitted. A selection describes a match. It grants no permission to execute an action.

## Policy

Build a [ChoicePolicy](../veya-rust/src/selection.rs) and call `prepare` once for each catalog. Reuse it with `Engine::select` or `select_limited`. The [Rust example](../veya-rust/examples/select.rs) reads one JSON request per line. The [private worker](../veya-rust/PROTOCOL.md) also supports selection with its own request limits.

The defaults sort labels, split the catalog into groups of nine and append the fallback label `other` to each group. The winner must have confidence of at least 0.75 and a positive lead over the next candidate. Set `min_margin` for a larger required lead. Only one group may qualify. A second presentation reverses each group, keeping the fallback last. For a single candidate it swaps the candidate with the fallback. Both presentations must agree.

Use `verify_order = false` for a single presentation. Measure the change in wrong selections, abstentions and latency before making this tradeoff.

## Results

A `Decision` contains the `Outcome` and the number of catalog passes. Only a selected outcome has a label, confidence and margin. Scores are the lowest values observed across passes for the winning candidate within its group. They do not estimate a global probability across groups.

| Reason | Meaning |
|---|---|
| `selected` | One candidate met the policy. |
| `no_match` | Each group preferred the fallback. |
| `low_confidence` | No candidate qualified and a confidence check failed. |
| `low_margin` | No candidate qualified and a group tied or missed the margin. This reason takes precedence over low confidence. |
| `conflict` | More than one group had a qualifying candidate. |
| `order_sensitive` | The second pass did not confirm the first choice. |
| `truncated` | The predictor reported dropped state tokens or collapsed options. |
| `invalid_output` | The predictor returned incomplete or inconsistent scores or labels. |
