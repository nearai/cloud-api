//! DB-free end-to-end tier: the production router against a mock cloud-platform.
//!
//! Everything cloud-api asks cloud-platform for (key admission, the model catalog, chat
//! signatures) is answered by [`cp::MockCp`]; usage leaves through an in-memory queue; there
//! is no database. Run with `cargo nextest run --test e2e_mock_cp` (one process per test:
//! the usage queue and the cloud-platform "configured" flag are process-wide).

#![expect(clippy::panic, reason = "test helpers fail the test by panicking")]

mod admission;
mod admit;
mod admit_flow;
mod attestation_auth;
mod billing_records;
mod cancelled;
mod check_api_key;
// The shared helpers carry re-exports this tier does not use.
#[allow(unused_imports)]
#[path = "../common/mod.rs"]
mod common;
mod completions;
mod contract;
mod cp;
mod internal_usage;
mod pdf_count;
mod privacy_settlement;
mod records;
mod refused_without_ticket;
mod removed_routes;
mod request_id;
mod request_priority;
mod retired_routes;
mod route_limits;
mod runtime_config;
mod signature_sync;
mod signatures;
mod stack;
mod streaming;
mod usage_events;
mod usage_routes;
mod zdr_canary;
