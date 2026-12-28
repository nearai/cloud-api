//! The `tinfoil_trust` runtime setting, owned by Tinfoil attestation. It is
//! an [`admin_settings`](crate::admin_settings) key served in the
//! runtime-config `settings` section, and Tinfoil reads it through a
//! [`Versioned`] handle. It carries the `router_sigstore` switch; other fields
//! are ignored.

use std::sync::Arc;

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::admin_settings::{SettingKey, Versioned};

/// The effective Tinfoil trust switches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TinfoilTrust {
    /// Trust a Tinfoil router from its Sigstore bundle at verify time.
    /// Default true.
    pub router_sigstore: bool,
}

impl Default for TinfoilTrust {
    fn default() -> Self {
        Self {
            router_sigstore: true,
        }
    }
}

impl TinfoilTrust {
    /// The value served before any stored row has loaded (settings version
    /// 0): the Sigstore path is off, so it fails closed until the first load.
    pub fn fail_closed_initial() -> Self {
        Self {
            router_sigstore: false,
        }
    }
}

/// The shared handle the Tinfoil attestation path reads the trust switches through.
pub type TinfoilTrustHandle = Arc<ArcSwap<Versioned<TinfoilTrust>>>;

pub struct TinfoilTrustKey;

impl SettingKey for TinfoilTrustKey {
    const NAME: &'static str = "tinfoil_trust";
    type Value = TinfoilTrust;
    type Published = Versioned<TinfoilTrust>;

    fn default_value() -> TinfoilTrust {
        TinfoilTrust::default()
    }

    fn validate(value: &Value) -> Result<(), String> {
        if !value.is_object() {
            return Err("not an object".to_string());
        }
        if value
            .get("router_sigstore")
            .is_some_and(|v| !v.is_boolean())
        {
            return Err("router_sigstore is not a boolean".to_string());
        }
        Ok(())
    }

    /// Unknown fields (from a newer producer) are ignored. An absent switch uses
    /// its default; a wrong-typed switch fails closed (false), since it is a
    /// kill switch.
    fn parse(value: &Value) -> Result<TinfoilTrust, String> {
        let mut trust = TinfoilTrust::default();
        if !value.is_object() {
            // A value that is not an object is corrupt: fail closed rather than
            // falling back to the default.
            tracing::warn!(
                setting = Self::NAME,
                "Served setting is not an object; failing closed"
            );
            trust.router_sigstore = false;
            return Ok(trust);
        }
        if let Some(v) = value.get("router_sigstore") {
            match v.as_bool() {
                Some(b) => trust.router_sigstore = b,
                None => {
                    // A corrupt kill-switch value must not re-enable the path.
                    trust.router_sigstore = false;
                    tracing::warn!(
                        setting = Self::NAME,
                        field = "router_sigstore",
                        "Served setting field has the wrong type; failing closed"
                    );
                }
            }
        }
        Ok(trust)
    }

    fn publish(value: &TinfoilTrust, version: u64) -> Versioned<TinfoilTrust> {
        Versioned {
            version,
            value: value.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin_settings::AdminSettingsService;
    use serde_json::json;

    fn handle() -> TinfoilTrustHandle {
        Arc::new(ArcSwap::from_pointee(Versioned {
            version: 0,
            value: TinfoilTrust::fail_closed_initial(),
        }))
    }

    #[test]
    fn default_is_router_sigstore_on() {
        assert!(TinfoilTrust::default().router_sigstore);
        assert!(TinfoilTrustKey::default_value().router_sigstore);
        assert!(TinfoilTrustKey::parse(&json!({})).unwrap().router_sigstore);
    }

    #[test]
    fn non_object_value_fails_closed() {
        for v in [json!([]), json!("x"), json!(1), json!(null)] {
            assert!(!TinfoilTrustKey::parse(&v).unwrap().router_sigstore, "{v}");
        }
    }

    #[test]
    fn ignores_unknown_and_retired_fields_and_keeps_router_sigstore() {
        let t = TinfoilTrustKey::parse(&json!({"router_sigstore": false, "future": 1})).unwrap();
        assert!(!t.router_sigstore);
        // Absent falls back to the default (true), never errors.
        assert!(
            TinfoilTrustKey::parse(&json!({"future": 1}))
                .unwrap()
                .router_sigstore
        );
        // Fields this version no longer reads, of any type, neither refuse the
        // document nor change the switch.
        let retired = json!({"admin_model_pins": 1, "model_pins": "none"});
        assert_eq!(TinfoilTrustKey::validate(&retired), Ok(()));
        assert!(TinfoilTrustKey::parse(&retired).unwrap().router_sigstore);
        // Wrong-typed fails closed: a kill-switch value we cannot read must
        // not re-enable Sigstore admission.
        assert!(
            !TinfoilTrustKey::parse(&json!({"router_sigstore": "no"}))
                .unwrap()
                .router_sigstore
        );
    }

    #[test]
    fn a_served_switch_reaches_the_handle_and_dropping_it_restores_the_default() {
        let handle = handle();
        let svc = AdminSettingsService::builder()
            .register::<TinfoilTrustKey>(handle.clone())
            .build();
        assert_eq!(handle.load().version, 0);
        svc.apply(
            json!({"tinfoil_trust": {"router_sigstore": false}})
                .as_object()
                .unwrap(),
        );
        assert!(!handle.load().value.router_sigstore);
        assert_eq!(handle.load().version, 1);
        assert!(!svc.current::<TinfoilTrustKey>().router_sigstore);

        svc.apply(&serde_json::Map::new());
        assert!(handle.load().value.router_sigstore);
        assert_eq!(handle.load().version, 2);
    }
}
