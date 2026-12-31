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
- Parallel by default: nextest runs each test in its own process, so run tests with nextest only. A test that needs exclusive use of a shared resource goes in a `[test-groups]` entry of `.config/nextest.toml` with `max-threads = 1` and a comment naming the resource (none today).
- No fixed sleep to wait and no retry for a flake: wait on the event, poll with a deadline, or shorten the limit under test. A sleep the test itself needs carries `// sleep: <why>`.
- Aim for under 1 s for a unit test and under 5 s for an e2e test; a timeout setting that only takes whole seconds is the known exception. A paused Tokio clock is only for tests with no socket, `spawn_blocking` or `std::time::Instant`.

## Lean tests

- Use the lowest tier that proves the behavior.
- Extend a table or scenario before adding a test: one path, one test, and no repeat of a lower tier's cases in a higher one.
- A flow whose steps depend on each other is one test with ordered steps.
- `#[ignore = "needs ..."]` says what the test needs; no `#[should_panic]` (assert on the error). `scripts/check_test_rules.py` checks these, `#[serial]` and sleeps in the CI Lint job. It finds test code by name, so call a separate test module file `tests.rs`, `*_tests.rs` or `*test_support*.rs`, and keep an inline test module last in its file.
