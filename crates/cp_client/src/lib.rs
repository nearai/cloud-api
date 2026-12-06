//! Adapters that serve existing `services` ports from cloud-platform.
//!
//! They are used only when the client is configured (`CLOUD_PLATFORM_URL` and
//! `CLOUD_PLATFORM_API_KEY_FILE` both set). Unconfigured, cloud-api never builds
//! them; the local repositories serve everything.
//!
//! The DTOs here hold only the fields cloud-api reads and ignore unknown
//! fields, so cloud-platform can add fields without breaking cloud-api.

pub mod admit;
pub mod admit_client;
pub mod authorize;
pub mod cache;
pub mod catalog;
pub mod check_api_key;
pub mod client;
pub mod config;
pub mod runtime_config;
pub mod signature;
pub mod usage_reports;

pub use admit_client::{AdmitCall, AdmitClient, AdmitError, AdmitOutcome};
pub use authorize::{Authorization, Authorizer, Grant};
pub use catalog::CatalogModels;
pub use check_api_key::{ApiKeyVerdicts, Verdict};
pub use client::{
    current_caller_credential, with_caller_credential, with_request_id, BreakerState, CallType,
    CpClient, CpError, CpResponse, Credential,
};
pub use config::CpClientConfig;
pub use runtime_config::{ClientTunables, RuntimeConfig, RuntimeConfigOptions};
pub use signature::ChatSignatureReads;
pub use usage_reports::UsageReports;
