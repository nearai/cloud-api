//! The `tinfoil_trust` runtime setting, owned by Tinfoil attestation. It is
//! an [`admin_settings`](crate::admin_settings) key served by cloud-platform in
//! the runtime-config `settings` section, and Tinfoil reads it through a
//! [`Versioned`] handle.

use std::sync::Arc;

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::admin_settings::{SettingKey, Versioned};

/// Most model pins one `tinfoil_trust` value may carry.
pub const MAX_MODEL_PINS: usize = 32;

/// The only repository owner whose releases may vouch for a model.
pub(crate) const MODEL_REPO_PREFIX: &str = "tinfoilsh/";

/// One admin-added model pin: Tinfoil's Sigstore release bundle for `repo` at
/// `tag`, admitted for the router slug `slug`. The bundle is verified offline
/// by the verifier of record when it is loaded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdminModelPin {
    pub slug: String,
    pub repo: String,
    pub tag: String,
    pub sigstore_bundle: Value,
}

/// The effective Tinfoil trust switches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TinfoilTrust {
    /// Trust a Tinfoil router from its Sigstore bundle at verify time.
    /// Default true.
    pub router_sigstore: bool,
    /// Admit models from `model_pins`. Default true.
    pub admin_model_pins: bool,
    /// Admin-added, Sigstore-verified model pins (at most 32).
    pub model_pins: Vec<AdminModelPin>,
}

impl Default for TinfoilTrust {
    fn default() -> Self {
        Self {
            router_sigstore: true,
            admin_model_pins: true,
            model_pins: Vec::new(),
        }
    }
}

impl TinfoilTrust {
    /// The value served before any stored row has loaded (settings version
    /// 0): both trust paths off, so they fail closed until the first load.
    pub fn fail_closed_initial() -> Self {
        Self {
            router_sigstore: false,
            admin_model_pins: false,
            model_pins: Vec::new(),
        }
    }
}

/// The shared handle the Tinfoil attestation path reads the trust switches through.
pub type TinfoilTrustHandle = Arc<ArcSwap<Versioned<TinfoilTrust>>>;

pub struct TinfoilTrustKey;

/// Largest `tinfoil_trust` value cloud-platform may serve, in bytes.
pub const TRUST_MAX_BYTES: usize = 1 << 20;

/// The one admission check of an admin pin, shared by the verifier of record
/// and the public view: `repo` is a tinfoilsh repository, the bundle
/// verifies offline for it, the signed tag equals the pin's tag, and the
/// signed release carries measurement registers. Messages carry the slug and
/// the verifier's reason only, never bundle content.
pub(crate) fn verify_admin_pin_bundle(
    pin: &AdminModelPin,
) -> Result<tinfoil_provenance::Provenance, String> {
    if !pin.repo.starts_with(MODEL_REPO_PREFIX) {
        return Err(format!(
            "model pin {}: repo must be a tinfoilsh repository",
            pin.slug
        ));
    }
    let prov = tinfoil_provenance::verify_release(&pin.sigstore_bundle, &pin.repo)
        .map_err(|e| format!("model pin {}: {e}", pin.slug))?;
    if prov.tag != pin.tag {
        return Err(format!(
            "model pin {}: tag does not match the signed release",
            pin.slug
        ));
    }
    if prov.registers().is_none() {
        return Err(format!(
            "model pin {}: signed release has no measurement registers",
            pin.slug
        ));
    }
    Ok(prov)
}

fn str_field<'a>(v: &'a Value, name: &str) -> &'a str {
    v.get(name).and_then(Value::as_str).unwrap_or("")
}

/// Structural read of a stored pin: its four fields, unknown fields ignored.
fn lenient_pin(raw: &Value) -> Option<AdminModelPin> {
    Some(AdminModelPin {
        slug: raw.get("slug")?.as_str()?.to_string(),
        repo: raw.get("repo")?.as_str()?.to_string(),
        tag: raw.get("tag")?.as_str()?.to_string(),
        sigstore_bundle: raw
            .get("sigstore_bundle")
            .filter(|b| b.is_object())?
            .clone(),
    })
}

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
        for field in ["router_sigstore", "admin_model_pins"] {
            if value.get(field).is_some_and(|v| !v.is_boolean()) {
                return Err(format!("{field} is not a boolean"));
            }
        }
        if value.get("model_pins").is_some_and(|v| !v.is_array()) {
            return Err("model_pins is not a list".to_string());
        }
        Ok(())
    }

    /// Structural only, no crypto (the verifier of record checks each pin's
    /// bundle). Unknown fields (from a newer cloud-platform) are ignored. An
    /// absent switch uses its default; a wrong-typed switch fails closed
    /// (false), since both are kill switches. A pin that does not deserialize
    /// is dropped (more than 32 keep the first 32). Only field names, slug,
    /// repo, tag and counts are logged.
    fn parse(value: &Value) -> Result<TinfoilTrust, String> {
        let mut trust = TinfoilTrust::default();
        if !value.is_object() {
            // A value that is not an object is corrupt: fail closed on both
            // kill switches rather than falling back to their defaults.
            tracing::warn!(
                setting = Self::NAME,
                "Served setting is not an object; failing closed"
            );
            trust.router_sigstore = false;
            trust.admin_model_pins = false;
            return Ok(trust);
        }
        for (field, slot) in [
            ("router_sigstore", &mut trust.router_sigstore),
            ("admin_model_pins", &mut trust.admin_model_pins),
        ] {
            if let Some(v) = value.get(field) {
                match v.as_bool() {
                    Some(b) => *slot = b,
                    None => {
                        // Fail closed: a corrupt kill-switch value must not
                        // re-enable a trust path.
                        *slot = false;
                        tracing::warn!(
                            setting = Self::NAME,
                            field,
                            "Served setting field has the wrong type; failing closed"
                        );
                    }
                }
            }
        }
        match value.get("model_pins") {
            Some(Value::Array(pins)) => {
                if pins.len() > MAX_MODEL_PINS {
                    tracing::warn!(
                        setting = Self::NAME,
                        count = pins.len(),
                        "Served tinfoil_trust has too many model pins; keeping the first {MAX_MODEL_PINS}"
                    );
                }
                for raw in pins.iter().take(MAX_MODEL_PINS) {
                    match lenient_pin(raw) {
                        Some(pin) => trust.model_pins.push(pin),
                        None => tracing::warn!(
                            slug = str_field(raw, "slug"),
                            repo = str_field(raw, "repo"),
                            tag = str_field(raw, "tag"),
                            "Served tinfoil_trust model pin is malformed; ignoring it"
                        ),
                    }
                }
            }
            Some(_) => tracing::warn!(
                setting = Self::NAME,
                field = "model_pins",
                "Served setting field has the wrong type; using its default"
            ),
            None => {}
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

/// A pin built from the recorded real model release bundle.
#[cfg(test)]
const RECORDED_MODEL_REPO: &str = "tinfoilsh/confidential-deepseek-v4-1-flash";

#[cfg(test)]
pub(crate) fn recorded_model_pin(slug: &str) -> AdminModelPin {
    let bundle: Value = serde_json::from_str(include_str!(
        "../../../tinfoil_provenance/testdata/model_sigstore_bundle.json"
    ))
    .unwrap();
    let prov = tinfoil_provenance::verify_release(&bundle, RECORDED_MODEL_REPO).unwrap();
    AdminModelPin {
        slug: slug.to_string(),
        repo: RECORDED_MODEL_REPO.to_string(),
        tag: prov.tag,
        sigstore_bundle: bundle,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin_settings::AdminSettingsService;
    use arc_swap::ArcSwap;
    use serde_json::json;
    use std::sync::Arc;

    fn pin_json(pin: &AdminModelPin) -> Value {
        serde_json::to_value(pin).unwrap()
    }

    fn handle() -> Arc<ArcSwap<Versioned<TinfoilTrust>>> {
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
            let t = TinfoilTrustKey::parse(&v).unwrap();
            assert!(!t.router_sigstore, "{v}");
            assert!(!t.admin_model_pins, "{v}");
            assert!(t.model_pins.is_empty());
        }
    }

    #[test]
    fn ignores_unknown_fields_and_keeps_router_sigstore() {
        let t = TinfoilTrustKey::parse(&json!({"router_sigstore": false, "future": 1})).unwrap();
        assert!(!t.router_sigstore);
        // Absent falls back to the default (true), never errors.
        assert!(
            TinfoilTrustKey::parse(&json!({"future": 1}))
                .unwrap()
                .router_sigstore
        );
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

    #[test]
    fn invalid_pin_is_dropped_not_fatal() {
        let good = recorded_model_pin("good");
        let served = json!({
            "router_sigstore": false,
            "admin_model_pins": false,
            "future": 1,
            "model_pins": [
                {"slug": "bad", "repo": "tinfoilsh/x", "tag": "v1"},
                {"slug": 5},
                "junk",
                {"slug": "future", "repo": "tinfoilsh/y", "tag": "v2",
                 "sigstore_bundle": {"a": 1}, "newer_field": true},
                pin_json(&good),
            ]
        });
        let t = TinfoilTrustKey::parse(&served).unwrap();
        assert!(!t.router_sigstore);
        assert!(!t.admin_model_pins);
        let slugs: Vec<&str> = t.model_pins.iter().map(|p| p.slug.as_str()).collect();
        assert_eq!(slugs, ["future", "good"]);
    }

    #[test]
    fn more_than_32_pins_keeps_the_first_32() {
        let pin = pin_json(&recorded_model_pin("s"));
        let t = TinfoilTrustKey::parse(&json!({"model_pins": vec![pin; 40]})).unwrap();
        assert_eq!(t.model_pins.len(), 32);
    }

    #[test]
    fn the_admission_check_of_a_pin_still_rejects_what_the_verifier_must_reject() {
        let mut bad = recorded_model_pin("my-slug");
        bad.sigstore_bundle = json!({"secret_marker_xyz": 1});
        let err = verify_admin_pin_bundle(&bad).unwrap_err();
        assert!(err.starts_with("model pin my-slug: sigstore: "), "{err}");
        assert!(!err.contains("secret_marker_xyz"), "{err}");

        let mut tag = recorded_model_pin("my-slug");
        tag.tag = "v9.9.9".into();
        assert_eq!(
            verify_admin_pin_bundle(&tag).unwrap_err(),
            "model pin my-slug: tag does not match the signed release"
        );

        let mut repo = recorded_model_pin("my-slug");
        repo.repo = "evil/confidential-deepseek-v4-1-flash".into();
        assert_eq!(
            verify_admin_pin_bundle(&repo).unwrap_err(),
            "model pin my-slug: repo must be a tinfoilsh repository"
        );
        assert!(verify_admin_pin_bundle(&recorded_model_pin("ok")).is_ok());
    }
}
