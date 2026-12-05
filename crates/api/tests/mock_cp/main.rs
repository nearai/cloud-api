//! DB-free end-to-end tier: the production router against a mock cloud-platform.
//!
//! Everything cloud-api asks cloud-platform for (key admission, the model catalog, chat
//! signatures) is answered by [`cp::MockCp`]; usage leaves through an in-memory queue; the
//! database handle is an uninitialized pool, so a code path that still needs PostgreSQL
//! fails the test. Run with `cargo nextest run --test e2e_mock_cp` (one process per test:
//! the usage queue and the cloud-platform "configured" flag are process-wide).

#[path = "../common/mod.rs"]
mod common;
mod cp;
mod stack;
mod zdr_canary;
