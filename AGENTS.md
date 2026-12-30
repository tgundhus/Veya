# AGENTS.md

Context for AI coding assistants (Claude Code, Codex, Cursor, Copilot, Gemini CLI) working in this repository.

**Veya** is a fast, local, on-device decision engine built on Laya. These rules mirror [CONTRIBUTING.md](CONTRIBUTING.md); the assistant-facing summary lives here because coding agents read this file automatically.

## Do NOT

- Introduce a dependency on a hosted service or external API. Features must run in the user's own process or on their own hardware; a feature that only works against a hosted backend belongs in a separate integration, not here.
- Change the public API without updating the relevant contract tests under `veya-rust/tests/` in the same pull request. Hook behavior lives in `hooks.rs` and the private protocol is documented in `veya-rust/PROTOCOL.md`.
- Skip the CI gates before declaring a change done:

  ```bash
  cargo fmt --all -- --check
  cargo clippy --locked --all-targets -- -D warnings
  cargo test --locked --all-targets
  cargo test --locked --doc
  cargo build --locked --release
  ```

- Reformat files wholesale, reorder imports, or "modernize" surrounding code. Match the style of the file being edited; a diff full of formatting noise gets a change rejected.
- Commit secrets, tokens, or large binary files.
- Open pull requests in a language other than English. The project is triaged in English.
- Invent conventions. Use conventional commit prefixes matching the history (`feat(agent):`, `fix(router):`, `perf(common):`, `docs(hooks):`, `test(batch):`), and keep one logical change per commit.

## Where to look

| Editing | Read | Check |
|---|---|---|
| `veya-rust/src/` | [Library](veya-rust/README.md) | Run the workspace gates above. |
| Worker and CLI | [Protocol](veya-rust/PROTOCOL.md) | Check framing, invalid inputs, abstentions, language routing and session resets. |
| Model integration | [Local setup](LOCAL_SETUP.md) | Set `VEYA_TEST_MODEL` and `ORT_DYLIB_PATH`, then run `cargo test --release --locked --all-targets -- --include-ignored --test-threads=1`. |
| Windows distribution | [Packager](tools/pack-worker/README.md) | Run the format, Clippy, test and build gates in `tools/pack-worker`, which has its own lockfile. |
| Documentation | [Contributing](CONTRIBUTING.md) | Run `cargo doc --locked --no-deps` and `cargo test --locked --doc`. |

## Pull requests

- Rebase onto the latest `main` so the diff is only your change.
- Keep it focused; split unrelated work into another PR.
- If a change moves numbers, report the before and after. The maintainer verifies decisions against real checkpoints, and measured deltas (probability changes, latency, memory) are what gets a change merged.
- Leave one runnable check behind for non-trivial logic; an assert-based script is enough.
