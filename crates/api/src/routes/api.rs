use crate::ohttp_gateway::{OhttpAttestation, OhttpGateway};
use services::{
    attestation::ports::AttestationServiceTrait, completions::CompletionServiceTrait,
    models::ModelsServiceTrait,
};
use std::sync::Arc;

/// Application state shared across all route handlers
#[derive(Clone)]
pub struct AppState {
    pub completion_service: Arc<dyn CompletionServiceTrait>,
    pub models_service: Arc<dyn ModelsServiceTrait>,
    pub attestation_service: Arc<dyn AttestationServiceTrait>,
    pub inference_provider_pool: Arc<services::inference_provider_pool::InferenceProviderPool>,
    pub metrics_service: Arc<dyn services::metrics::MetricsServiceTrait>,
    pub config: Arc<config::ApiConfig>,
    /// OHTTP gateway for RFC 9458 decapsulation/encapsulation. `None` when OHTTP_ENABLED is unset.
    pub ohttp_gateway: Option<Arc<OhttpGateway>>,
    /// Pre-built attestation payload for the OHTTP key config; included in GET /v1/attestation/report.
    pub ohttp_attestation: Option<OhttpAttestation>,
    /// HTTP client used exclusively for OHTTP loopback requests to self.
    pub http_client: reqwest::Client,
    /// How long a route that records usage before its response waits for the record.
    pub usage_recording_limit: std::time::Duration,
}

/// The default of [`AppState::usage_recording_limit`].
pub const USAGE_RECORDING_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);
