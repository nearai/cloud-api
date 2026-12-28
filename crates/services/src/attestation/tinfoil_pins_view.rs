//! The public view of Tinfoil trust: the router Sigstore switch and how models
//! are accepted. Served by `GET /v1/attestation/pins` (the `tinfoil` section).

use std::sync::Arc;

use serde::Serialize;

use crate::admin_settings::AdminSettingsService;

use super::pins_view::ProviderPinsSource;
use super::tinfoil_trust::{TinfoilTrust, TinfoilTrustKey};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RuntimeView {
    /// Whether a router is admitted through its Sigstore release attestation.
    /// Off, Tinfoil is refused.
    pub router_sigstore: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ModelsView {
    /// A model is accepted when the verified router's directory entry names
    /// exactly the registry project its catalog row configures.
    pub check: &'static str,
    /// cloud-api does not check a Tinfoil model's measurement.
    pub measurement_checked: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct TinfoilPinsView {
    pub runtime: RuntimeView,
    pub models: ModelsView,
}

/// Build the public view from the effective trust.
pub fn tinfoil_pins_view(trust: &TinfoilTrust) -> TinfoilPinsView {
    TinfoilPinsView {
        runtime: RuntimeView {
            router_sigstore: trust.router_sigstore,
        },
        models: ModelsView {
            check: "registry_project",
            measurement_checked: false,
        },
    }
}

/// Tinfoil's section of the public pins view, versioned by the runtime
/// `tinfoil_trust` setting.
pub struct TinfoilPinsSource {
    settings: Arc<AdminSettingsService>,
}

impl TinfoilPinsSource {
    pub fn new(settings: Arc<AdminSettingsService>) -> Self {
        Self { settings }
    }
}

impl ProviderPinsSource for TinfoilPinsSource {
    fn provider(&self) -> &'static str {
        "tinfoil"
    }

    fn version(&self) -> u64 {
        self.settings.version::<TinfoilTrustKey>()
    }

    fn public_view(&self) -> serde_json::Value {
        // Version 0 means no stored value has loaded yet: the serving
        // verifier is on its fail-closed initial trust, so report that rather
        // than the registry's defaults. Read after `version()`, so the view is
        // never older than its version.
        let trust = if self.version() == 0 {
            TinfoilTrust::fail_closed_initial()
        } else {
            self.settings.current::<TinfoilTrustKey>()
        };
        serde_json::to_value(tinfoil_pins_view(&trust)).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_view_is_fail_closed_until_the_first_load_and_claims_no_model_measurement() {
        use arc_swap::ArcSwap;

        let handle = Arc::new(ArcSwap::from_pointee(crate::admin_settings::Versioned {
            version: 0,
            value: TinfoilTrust::fail_closed_initial(),
        }));
        let settings = Arc::new(
            AdminSettingsService::builder()
                .register::<TinfoilTrustKey>(handle)
                .build(),
        );
        let source = TinfoilPinsSource::new(settings.clone());
        // Before any load the serving verifier has the Sigstore path off, and so
        // must the public view.
        assert_eq!(source.version(), 0);
        assert_eq!(source.public_view()["runtime"]["router_sigstore"], false);
        // After the first load the default (on) is live.
        settings.apply_defaults();
        assert_eq!(source.version(), 1);
        let after = source.public_view();
        assert_eq!(after["runtime"]["router_sigstore"], true);
        assert_eq!(after["models"]["check"], "registry_project");
        assert_eq!(after["models"]["measurement_checked"], false);
        assert!(after.get("compiled").is_none());
    }
}
