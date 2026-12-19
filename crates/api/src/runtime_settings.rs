//! The runtime settings of the process and how they are loaded.
//!
//! cloud-platform serves them in its runtime configuration (`cp_client::runtime_config`).
//! The settings consumers (the attested third-party kill switch, the Tinfoil trust
//! switches) are registered here, and the configuration is loaded BEFORE they read, so
//! a served switch governs the very first verification. While nothing has loaded yet the
//! handles keep the value their owners created them with, which fails closed.

use std::sync::Arc;

use cp_client::RuntimeConfig;
use services::admin_settings::{AdminSettingsService, Attested3pKey};
use services::attestation::attested_pins::{AttestedPinsHandle, AttestedPinsKey};
use services::attestation::tinfoil_trust::{TinfoilTrustHandle, TinfoilTrustKey};
use services::inference_provider_pool::InferenceProviderPool;
use services::metrics::MetricsServiceTrait;

use crate::cloud_platform::CloudPlatform;

/// The registered settings and the runtime configuration behind them.
#[derive(Clone)]
pub struct RuntimeSettings {
    pub settings: Arc<AdminSettingsService>,
    pub config: RuntimeConfig,
}

/// The Tinfoil trust handle before any served value is applied: version 0 with
/// `router_sigstore` off, so Tinfoil fails closed until the first load.
pub(crate) fn new_tinfoil_trust_handle() -> TinfoilTrustHandle {
    Arc::new(arc_swap::ArcSwap::from_pointee(
        services::admin_settings::Versioned {
            version: 0,
            value: services::attestation::tinfoil_trust::TinfoilTrust::fail_closed_initial(),
        },
    ))
}

/// The attested pins handle before any served value is applied: version 0 with no pins,
/// so Chutes and Tinfoil both refuse until the first load.
pub(crate) fn new_attested_pins_handle() -> AttestedPinsHandle {
    services::attestation::attested_pins::empty_pins_handle()
}

/// Registers every setting key on its owner's handle (`attested_3p` on the pool, seeded
/// with every attested third party off; `tinfoil_trust` on `tinfoil_trust`;
/// `attested_3p_pins` on `pins`), then loads the runtime configuration: one bounded
/// attempt series now, and a poll for the life of the process. A cloud-platform that is down
/// leaves the process not ready and the handles at their fail-closed initial values; it never
/// panics.
pub(crate) async fn start(
    pool: &InferenceProviderPool,
    tinfoil_trust: TinfoilTrustHandle,
    pins: AttestedPinsHandle,
    cloud_platform: &CloudPlatform,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> RuntimeSettings {
    pool.attested_3p_disabled()
        .store(Arc::new(Attested3pKey::fail_closed_initial()));
    let settings = Arc::new(
        AdminSettingsService::builder()
            .register::<Attested3pKey>(pool.attested_3p_disabled())
            .register::<TinfoilTrustKey>(tinfoil_trust)
            .register::<AttestedPinsKey>(pins)
            .build(),
    );
    let config = RuntimeConfig::start(
        cloud_platform.client.clone(),
        settings.clone(),
        Some(metrics),
        cloud_platform.runtime_config,
    )
    .await;
    RuntimeSettings { settings, config }
}
