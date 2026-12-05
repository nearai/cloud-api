pub mod ports;

pub mod infra;
pub use infra::{InfraService, InfraSummary, ModelGpuAllocation};
pub use ports::{PlatformServiceInfo, *};

/// Value admin reads return in place of a stored `providerConfig.api_key`.
pub const REDACTED_API_KEY: &str = "***";
