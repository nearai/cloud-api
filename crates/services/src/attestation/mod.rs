pub mod attested_pins;
#[cfg(test)]
mod chat_signature_lifecycle_tests;
mod chat_signatures;
pub mod chutes;
pub mod chutes_pins;
pub mod chutes_pins_view;
pub(crate) mod dstack_snp;
mod environment;
mod gateway_pq;
pub use gateway_pq::GatewayProfile;
mod gateway_quote;
mod gateway_signatures;
pub mod ita;
mod keys;
mod lifecycle;
#[cfg(test)]
mod live_pins_tests;
pub mod measurement;
pub mod models;
#[cfg(test)]
mod owner_disconnect_tests;
pub mod pins_view;
pub mod ports;
#[cfg(test)]
mod provider_signature_tests;
mod report;
pub mod report_data;
#[cfg(test)]
mod report_tests;
mod service_trait;
mod signature_recovery;
#[cfg(test)]
mod signature_recovery_tests;
pub mod snp;
pub mod tinfoil;
#[cfg(test)]
mod tinfoil_live_tests;
pub mod tinfoil_pins_view;
pub mod tinfoil_trust;
mod tls_cert_tracker;
pub mod verification;

use std::sync::Arc;

use config::ItaAttestationConfig;
use ed25519_dalek::{SigningKey, VerifyingKey};
use k256::ecdsa::{SigningKey as EcdsaSigningKey, VerifyingKey as EcdsaVerifyingKey};

pub(crate) use chat_signatures::STREAM_SIGNATURE_STORE_TIMEOUT;
pub use environment::{compute_spki_hash, load_vpc_info};
pub use gateway_quote::{DstackGatewayQuoteCollector, GatewayQuoteCollector, GatewayQuoteInput};
pub use ita::{ModelAttestationCollector, ModelAttestationInput};
pub use measurement::MeasurementPolicy;
pub use models::{
    AttestationError, ChatSignature, SignatureKind, SignatureLookupResult, SignatureOwner,
    SignatureRequest,
};
pub(in crate::attestation) use report::{decode_nonce_hex, generate_nonce_hex};
pub use report_data::{ReportDataVerifier, StrictBoundReportDataVerifier};
pub use tls_cert_tracker::{TlsCertSnapshot, TlsCertTracker};
pub use verification::{
    AttestationVerificationError, AttestationVerifier, BackendAttestationVerifier,
    ReplicaReportKey, VerifiedAttestation,
};

use crate::{
    attestation::{ita::ItaClient, models::VpcInfo, ports::AttestationRepository},
    inference_provider_pool::InferenceProviderPool,
    metrics::MetricsServiceTrait,
    models::{ModelResolveCache, ModelsRepository},
};

pub struct AttestationService {
    pub repository: Arc<dyn AttestationRepository + Send + Sync>,
    pub inference_provider_pool: Arc<InferenceProviderPool>,
    pub models_repository: Arc<dyn ModelsRepository>,
    /// The cache owned by `ModelsServiceImpl`, so a model is resolved here
    /// with the access decisions (and the admin invalidation) the rest of
    /// the request path uses.
    pub model_resolve_cache: ModelResolveCache,
    pub metrics_service: Arc<dyn MetricsServiceTrait>,
    pub vpc_info: Option<VpcInfo>,
    pub tls_cert_fingerprint: TlsCertTracker,
    gateway_pq: Option<gateway_pq::GatewayKeys>,
    ed25519_signing_key: Arc<SigningKey>,
    ed25519_verifying_key: Arc<VerifyingKey>,
    ecdsa_signing_key: Arc<EcdsaSigningKey>,
    ecdsa_verifying_key: Arc<EcdsaVerifyingKey>,
    ita_config: ItaAttestationConfig,
    ita_client: Option<ItaClient>,
    gateway_quote_collector: Arc<dyn GatewayQuoteCollector>,
    model_attestation_collector: Arc<dyn ModelAttestationCollector>,
    /// Short-TTL cache for attestation reports of **nonce-less** requests only.
    /// Keyed on (model, algo, tls_fp, provider_filter, signing_address) — never
    /// on a nonce. moka's `try_get_with` also single-flights concurrent misses,
    /// so a burst of identical no-nonce probes triggers ONE backend build.
    /// `None` when disabled (TTL=0). Nonce-bearing requests bypass it entirely
    /// because the nonce is cryptographically bound into the TDX report_data and
    /// the GPU evidence — serving a cached report for a different nonce would
    /// defeat the freshness/replay guarantee.
    report_cache:
        Option<moka::future::Cache<report::ReportCacheKey, Arc<models::AttestationReport>>>,
    /// Bounds the background signature recoveries running at once.
    signature_recovery: Arc<tokio::sync::Semaphore>,
}
