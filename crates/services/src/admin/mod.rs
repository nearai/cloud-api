pub mod analytics;
pub mod ports;

pub use analytics::{
    AnalyticsRepository, AnalyticsService, ApiKeyMetrics, MetricsSummary, ModelMetrics,
    OrganizationMetrics, TimeSeriesMetrics, TimeSeriesPoint, WorkspaceMetrics,
};
pub mod infra;
pub use infra::{InfraService, InfraSummary, ModelGpuAllocation};
pub use ports::{PlatformServiceInfo, *};

/// Value admin reads return in place of a stored `providerConfig.api_key`.
pub const REDACTED_API_KEY: &str = "***";
