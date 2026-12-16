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

- Unit tests sit beside the code. End-to-end tests run in the mock cloud-platform tier (`crates/api/tests/mock_cp/`, no database). Database regressions are the `crates/database/tests/` binaries.
- New admission or completions behavior goes in `mock_cp`. See `crates/api/tests/mock_cp/README.md`.
- CI selects test crates from the changed paths (`scripts/affected_crates.py`), so a green PR may not have run every crate. The full suite runs on `main` and on shared paths.

## Database tests share one database

The binaries in `crates/database/tests/` run against one real PostgreSQL database whose state persists between runs.

- Treat database state as mutable between tests and independent of test order.
- A test that creates or mutates rows creates its own UUID-scoped resources and asserts only on test-owned IDs, names, or filters.
- Never assert on global totals or ordering across rows.
- Make tests reliable through isolation and deterministic synchronization. Wait for asynchronous outcomes with deadline-bounded polling of the exact observable result.
