#![cfg_attr(
    test,
    allow(clippy::too_many_lines, reason = "test cases read top to bottom")
)]

pub mod admin_settings;
pub mod attestation;
pub mod auth;
pub mod auto_redact;
pub mod caller_credential;
pub mod common;
pub mod completions;
pub mod detached;
mod key_fingerprint;
pub use key_fingerprint::key_fingerprint;
pub mod id_prefixes;
pub mod inference_provider_pool;
pub mod metrics;
pub mod models;
pub mod request_id;
pub mod request_policy;
pub mod responses;
pub mod timestamps;
pub mod usage;
pub mod usage_sink;
pub mod workspace;

pub use auth::UserId;
pub use completions::CompletionServiceImpl;
pub use responses::service::ResponseServiceImpl as ResponseService;

#[cfg(test)]
mod test_utils;
