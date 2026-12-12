---
paths:
  - "crates/api/tests/**"
  - "crates/**/tests/**"
  - "crates/**/*test*.rs"
  - ".config/nextest.toml"
---

# Testing

Test commands are listed under Commands in `CLAUDE.md`.

## Tests must be able to fail

A test earns its place only if it fails when the behavior it covers breaks. Exercise the risky path itself (the retry, the race, the error branch, the copy that must be persisted), not a neighboring happy path. A race test must actually interleave the competing operations. Never weaken, skip, or delete an assertion to make a failing test pass; fix the code, or explain in the PR why the old assertion was wrong.

## Test tiers

- Unit tests sit beside the code. End-to-end tests run in the mock cloud-platform tier (`crates/api/tests/mock_cp/`).
- New admission or completions behavior goes in `mock_cp`. See `crates/api/tests/mock_cp/README.md`.
- CI selects test crates from the changed paths (`scripts/affected_crates.py`), so a green PR may not have run every crate. The full suite runs on `main` and on shared paths.

## Reliable tests

- Make tests reliable through isolation and deterministic synchronization. Wait for asynchronous outcomes with deadline-bounded polling of the exact observable result.
