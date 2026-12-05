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
use services::attestation::tinfoil_trust::{TinfoilTrustHandle, TinfoilTrustKey};
use services::inference_provider_pool::InferenceProviderPool;
use services::metrics::MetricsServiceTrait;

use crate::cloud_platform::CloudPlatform;

/// The registered settings and, when cloud-platform is configured, the loaded runtime
/// configuration behind them.
#[derive(Clone)]
pub struct RuntimeSettings {
    pub settings: Arc<AdminSettingsService>,
    pub config: Option<RuntimeConfig>,
}

/// The Tinfoil trust handle before any served value is applied: version 0 with
/// `router_sigstore` and admin model pins off, so both fail closed until the first load.
pub(crate) fn new_tinfoil_trust_handle() -> TinfoilTrustHandle {
    Arc::new(arc_swap::ArcSwap::from_pointee(
        services::admin_settings::Versioned {
            version: 0,
            value: services::attestation::tinfoil_trust::TinfoilTrust::fail_closed_initial(),
        },
    ))
}

/// Registers every setting key on its owner's handle (`attested_3p` on the pool,
/// `tinfoil_trust` on `tinfoil_trust`), then loads the runtime configuration: one bounded
/// attempt series now, and a poll for the life of the process. A cloud-platform that is down
/// leaves the process not ready and the handles at their fail-closed initial values; it never
/// panics.
///
/// With no cloud-platform configured (test harnesses only; the binary refuses to serve
/// without one) every key takes its default, as if cloud-platform served an empty `settings`
/// section.
pub(crate) async fn start(
    pool: &InferenceProviderPool,
    tinfoil_trust: TinfoilTrustHandle,
    cloud_platform: Option<&CloudPlatform>,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> RuntimeSettings {
    let settings = Arc::new(
        AdminSettingsService::builder()
            .register::<Attested3pKey>(pool.attested_3p_disabled())
            .register::<TinfoilTrustKey>(tinfoil_trust)
            .build(),
    );
    let config = match cloud_platform {
        Some(cloud_platform) => Some(
            RuntimeConfig::start(
                cloud_platform.client.clone(),
                settings.clone(),
                Some(metrics),
                cloud_platform.runtime_config,
            )
            .await,
        ),
        None => {
            settings.apply_defaults();
            None
        }
    };
    RuntimeSettings { settings, config }
}
