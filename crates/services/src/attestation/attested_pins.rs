//! The `attested_3p_pins` runtime setting: the Chutes pins cloud-api trusts. It
//! is an [`admin_settings`](crate::admin_settings) key served in the
//! runtime-config `settings` section, shaped `{"chutes":{"families":[...]}}`.
//! Other members (a retired `tinfoil` one included) are ignored: Tinfoil models
//! are accepted by registry project, not by pinned measurement.
//!
//! Chutes reads the current pins through [`AttestedPinsHandle`] on every check,
//! so a change (a revocation included) applies at the next runtime-config poll
//! without a restart. Until the first load the handle holds empty pins and
//! Chutes refuses.

use std::sync::Arc;

use arc_swap::ArcSwap;
use inference_providers::attested::chutes::measurements::{
    is_register_hex, ChutesMeasurementPolicy, REGISTER_LEN,
};
use serde::Deserialize;
use serde_json::Value;

use super::chutes_pins::PinsFile;
use crate::admin_settings::{SettingKey, Versioned};

/// The served pins.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct Attested3pPins {
    pub chutes: PinsFile,
}

/// What the key publishes: the pins, and the Chutes policy built from them once.
#[derive(Debug, Clone, Default)]
pub struct PinsSnapshot {
    pub pins: Attested3pPins,
    pub chutes_policy: ChutesMeasurementPolicy,
}

impl PinsSnapshot {
    fn new(pins: Attested3pPins) -> Self {
        let chutes_policy = pins.chutes.to_policy();
        Self {
            pins,
            chutes_policy,
        }
    }
}

/// The shared handle Chutes reads the current pins through. Version 0 is
/// "not loaded yet": empty pins.
pub type AttestedPinsHandle = Arc<ArcSwap<Versioned<PinsSnapshot>>>;

/// A handle with no pins at version 0: Chutes refuses until the first load.
pub fn empty_pins_handle() -> AttestedPinsHandle {
    Arc::new(ArcSwap::from_pointee(Versioned {
        version: 0,
        value: PinsSnapshot::default(),
    }))
}

pub struct AttestedPinsKey;

/// A register is 96 hex digits (48 bytes).
fn is_register(s: &str) -> bool {
    s.len() == REGISTER_LEN * 2 && is_register_hex(s)
}

fn all_zero(s: &str) -> bool {
    s.bytes().all(|b| b == b'0')
}

/// Why `pins` must not be used. The text names a field, never a value.
fn check_pins(pins: &Attested3pPins) -> Result<(), String> {
    for family in &pins.chutes.families {
        let shared = [
            ("mrtd", &family.mrtd),
            ("rtmr1", &family.rtmr1),
            ("rtmr2", &family.rtmr2),
            ("rtmr3", &family.rtmr3),
        ];
        for (field, value) in shared {
            if !is_register(value) {
                return Err(format!("chutes {field} is not 96 hex digits"));
            }
        }
        if all_zero(&family.rtmr3) {
            return Err("chutes rtmr3 is all zero".to_string());
        }
        if family.version.trim().is_empty() {
            return Err("chutes version is empty".to_string());
        }
        for row in &family.hardware_rows {
            if !is_register(&row.rtmr0) {
                return Err("chutes rtmr0 is not 96 hex digits".to_string());
            }
        }
    }
    // Chutes decides how to verify a quote from the pin's version, so a version that is
    // not `X.Y.Z` (and every other enforceability rule) must refuse the document here,
    // at load, rather than every instance later. An empty list stays valid.
    let policy = pins.chutes.to_policy();
    if !policy.is_empty() && policy.assert_enforceable().is_err() {
        return Err("chutes pins are not enforceable (a version is not X.Y.Z)".to_string());
    }
    Ok(())
}

fn read(value: &Value) -> Result<Attested3pPins, String> {
    let mut pins: Attested3pPins = serde_json::from_value(value.clone())
        // The serde error can quote served text: name only the failure.
        .map_err(|_| "not the served pins shape".to_string())?;
    pins.chutes.normalise();
    Ok(pins)
}

impl SettingKey for AttestedPinsKey {
    const NAME: &'static str = "attested_3p_pins";
    type Value = Attested3pPins;
    type Published = Versioned<PinsSnapshot>;

    /// A key the document lacks never reaches here (the document is refused), but a
    /// default must still refuse everything.
    fn default_value() -> Attested3pPins {
        Attested3pPins::default()
    }

    /// The whole value must read and every register must be well formed, so one bad
    /// row refuses the document and the last good pins stay. Empty lists are valid
    /// (everything revoked); unknown fields are ignored.
    fn validate(value: &Value) -> Result<(), String> {
        check_pins(&read(value)?)
    }

    fn parse(value: &Value) -> Result<Attested3pPins, String> {
        let pins = read(value)?;
        check_pins(&pins)?;
        Ok(pins)
    }

    fn publish(value: &Attested3pPins, version: u64) -> Versioned<PinsSnapshot> {
        Versioned {
            version,
            value: PinsSnapshot::new(value.clone()),
        }
    }
}

#[cfg(test)]
pub(crate) mod fixture {
    //! The served value built from the pins the project verified, used by every pin test.
    use super::*;

    pub(crate) const SERVED_JSON: &str = include_str!("testdata/attested_pins/served.json");

    pub(crate) fn served() -> Value {
        serde_json::from_str(SERVED_JSON).unwrap()
    }

    pub(crate) fn served_pins() -> Attested3pPins {
        AttestedPinsKey::parse(&served()).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;
    use crate::admin_settings::AdminSettingsService;
    use serde_json::json;

    fn service() -> (AdminSettingsService, AttestedPinsHandle) {
        let handle = empty_pins_handle();
        let svc = AdminSettingsService::builder()
            .register::<AttestedPinsKey>(handle.clone())
            .build();
        (svc, handle)
    }

    fn section(value: Value) -> serde_json::Map<String, Value> {
        json!({ "attested_3p_pins": value })
            .as_object()
            .cloned()
            .unwrap()
    }

    #[test]
    fn the_served_value_loads_and_builds_the_chutes_policy_once() {
        let (svc, handle) = service();
        assert_eq!(handle.load().version, 0);
        assert!(handle.load().value.chutes_policy.is_empty());
        let doc = section(served());
        assert_eq!(svc.check(&doc), Ok(()));
        svc.apply(&doc);
        let loaded = handle.load();
        assert_eq!(loaded.version, 1);
        assert!(!loaded.value.chutes_policy.is_empty());
        // Re-applying the same value keeps the version.
        svc.apply(&doc);
        assert_eq!(handle.load().version, 1);
    }

    #[test]
    fn empty_lists_are_valid_and_a_missing_key_or_bad_shape_is_refused() {
        let (svc, _) = service();
        let empty = json!({"chutes":{"families":[]}});
        assert_eq!(svc.check(&section(empty)), Ok(()));
        // A retired `tinfoil` member, of any shape, is ignored.
        for tinfoil in [json!({"router": [], "models": {}}), json!("x"), json!(null)] {
            let mut v = served();
            v["tinfoil"] = tinfoil;
            assert_eq!(svc.check(&section(v)), Ok(()));
        }
        let with_unknown = {
            let mut v = served();
            v["future"] = json!(1);
            v["chutes"]["future"] = json!(true);
            v["chutes"]["families"][0]["future"] = json!("x");
            v
        };
        assert_eq!(svc.check(&section(with_unknown)), Ok(()));
        assert_eq!(
            svc.check(&json!({"other": {}}).as_object().cloned().unwrap()),
            Err("attested_3p_pins")
        );
        for bad in [
            json!(null),
            json!([]),
            json!("x"),
            json!({}),
            json!({"tinfoil": {"router": [], "models": {}}}),
            json!({"chutes": {"families": {}}}),
        ] {
            assert_eq!(
                svc.check(&section(bad.clone())),
                Err("attested_3p_pins"),
                "{bad}"
            );
        }
    }

    #[test]
    fn malformed_registers_and_a_zero_chutes_rtmr3_are_refused() {
        let (svc, _) = service();
        let zero = "0".repeat(96);
        type Edit = Box<dyn Fn(&mut Value)>;
        let edits: Vec<Edit> = vec![
            Box::new(|v| v["chutes"]["families"][0]["rtmr3"] = json!(&"0".repeat(96))),
            Box::new(|v| v["chutes"]["families"][0]["mrtd"] = json!("abcd")),
            Box::new(|v| v["chutes"]["families"][0]["hardware_rows"][0]["rtmr0"] = json!("zz")),
        ];
        for edit in edits {
            let mut v = served();
            edit(&mut v);
            assert_eq!(svc.check(&section(v)), Err("attested_3p_pins"));
        }
        // A zero RTMR0 or MRTD is a register like any other; only RTMR3 must measure software.
        let mut v = served();
        v["chutes"]["families"][0]["hardware_rows"][0]["rtmr0"] = json!(zero);
        assert_eq!(svc.check(&section(v)), Ok(()));
    }

    // --- The pins govern live verifiers: no restart, no cached verdict ---

    use crate::attestation::chutes::ChutesBackendVerifier;
    use crate::attestation::tinfoil::TinfoilPolicyVerifier;
    use crate::attestation::tinfoil_trust::{TinfoilTrust, TinfoilTrustHandle, TinfoilTrustKey};
    use inference_providers::attested::chutes::verifier_port::ChutesInstanceVerifier;
    use inference_providers::attested::tinfoil::verifier_port::TinfoilVerifier;

    fn revoked(doc: &Value) -> Value {
        json!({"chutes": {"families": []},
               "kept": doc["chutes"]["families"].as_array().map(Vec::len)})
    }

    struct Live {
        svc: AdminSettingsService,
        pins: AttestedPinsHandle,
        trust: TinfoilTrustHandle,
    }

    fn live() -> Live {
        let pins = empty_pins_handle();
        let trust: TinfoilTrustHandle = Arc::new(ArcSwap::from_pointee(Versioned {
            version: 0,
            value: TinfoilTrust::fail_closed_initial(),
        }));
        let svc = AdminSettingsService::builder()
            .register::<AttestedPinsKey>(pins.clone())
            .register::<TinfoilTrustKey>(trust.clone())
            .build();
        Live { svc, pins, trust }
    }

    impl Live {
        /// One runtime-config refresh: a document is applied only when `check` accepts it.
        fn refresh(&self, pins: Value) -> bool {
            let doc =
                json!({"attested_3p_pins": pins, "tinfoil_trust": {"router_sigstore": false}});
            let doc = doc.as_object().unwrap();
            let ok = self.svc.check(doc).is_ok();
            if ok {
                self.svc.apply(doc);
            }
            ok
        }
    }

    #[test]
    fn the_tinfoil_trust_generation_follows_only_the_tinfoil_trust_setting() {
        let live = live();
        let verifier = TinfoilPolicyVerifier::new(live.trust.clone());
        assert_eq!(verifier.trust_generation(), 0);
        let both = |trust: Value, pins: Value| {
            let doc = json!({"attested_3p_pins": pins, "tinfoil_trust": trust});
            live.svc.apply(doc.as_object().unwrap());
        };
        both(json!({}), revoked(&served()));
        let loaded = verifier.trust_generation();
        assert_eq!(loaded, 1, "the trust setting's first load counts once");
        both(json!({"router_sigstore": false}), revoked(&served()));
        let trust_changed = verifier.trust_generation();
        assert!(trust_changed > loaded);
        both(json!({"router_sigstore": false}), served());
        assert_eq!(
            verifier.trust_generation(),
            trust_changed,
            "a pins change does not re-verify the Tinfoil router"
        );
    }

    #[test]
    fn a_revoked_chutes_pin_is_refused_by_the_live_policy_and_moves_the_generation() {
        let live = live();
        let verifier = ChutesBackendVerifier::new(live.pins.clone(), None);
        let first = &served_pins().chutes.families[0];
        let regs = |f: &crate::attestation::chutes_pins::PinFamily| {
            (
                f.mrtd.clone(),
                f.hardware_rows[0].rtmr0.clone(),
                f.rtmr1.clone(),
                f.rtmr2.clone(),
                f.rtmr3.clone(),
            )
        };
        let matches = |(a, b, c, d, e): &(String, String, String, String, String)| {
            let reg = |h: &String| -> [u8; 48] { hex::decode(h).unwrap().try_into().unwrap() };
            live.pins
                .load()
                .value
                .chutes_policy
                .verify(&reg(a), &reg(b), &reg(c), &reg(d), &reg(e))
                .is_ok()
        };
        let observed = regs(first);
        assert_eq!(verifier.pins_generation(), 0);
        assert!(!matches(&observed), "before the first load nothing matches");

        assert!(live.refresh(served()));
        let loaded = verifier.pins_generation();
        assert!(matches(&observed));

        // Revoke only that row's software: the same observed registers no longer match,
        // and the generation a cached verdict is tied to has moved.
        let mut served_without = served();
        served_without["chutes"]["families"]
            .as_array_mut()
            .unwrap()
            .retain(|f| f["rtmr3"] != json!(first.rtmr3));
        assert!(live.refresh(served_without));
        assert!(!matches(&observed));
        assert!(verifier.pins_generation() > loaded);
    }

    #[tokio::test]
    async fn chutes_refuses_every_instance_until_pins_have_loaded() {
        let live = live();
        let verifier = ChutesBackendVerifier::new(live.pins.clone(), None);
        let evidence: inference_providers::attested::chutes::evidence::InstanceEvidence =
            serde_json::from_value(json!({
                "quote": "BAACAIE=", "gpu_evidence": [], "instance_id": "i", "certificate": "Y2VydA=="
            }))
            .unwrap();
        let err = verifier
            .attest_instance(&evidence, &"a".repeat(64), "pk", "chute", None)
            .await
            .unwrap_err();
        assert!(err.contains("measurement"), "{err}");
    }

    #[test]
    fn a_served_version_that_is_not_x_y_z_keeps_the_previous_pins_serving() {
        let live = live();
        assert!(live.refresh(served()));
        let good_version = live.pins.load().version;
        let rows = live.pins.load().value.chutes_policy.len();
        for bad in ["latest", "1.6", "1.6.0.1", "v1.6.0", "1.x.0", ""] {
            let mut v = served();
            v["chutes"]["families"][0]["version"] = json!(bad);
            assert!(!live.refresh(v), "{bad:?}");
            assert_eq!(live.pins.load().version, good_version);
            assert_eq!(live.pins.load().value.chutes_policy.len(), rows);
        }
        // A suffix after X.Y.Z is allowed, and an empty list stays valid.
        let mut v = served();
        v["chutes"]["families"][0]["version"] = json!("1.6.0-rc1");
        assert!(live.refresh(v));
        assert!(live.refresh(json!({"chutes": {"families": []}})));
    }

    #[test]
    fn a_zero_rtmr3_a_bad_value_or_a_missing_key_keeps_the_last_good_pins() {
        let live = live();
        assert!(live.refresh(served()));
        let good_version = live.pins.load().version;
        let rows = live.pins.load().value.chutes_policy.len();
        assert!(rows > 0);

        let mut zero = served();
        zero["chutes"]["families"][0]["rtmr3"] = json!("0".repeat(96));
        for bad in [zero, json!({"chutes": 1}), json!(null)] {
            assert!(!live.refresh(bad));
            assert_eq!(live.pins.load().version, good_version);
            assert_eq!(live.pins.load().value.chutes_policy.len(), rows);
        }
        // A document with no such key is refused whole.
        let missing = json!({"tinfoil_trust": {}});
        assert!(live.svc.check(missing.as_object().unwrap()).is_err());
        assert_eq!(live.pins.load().version, good_version);
    }
}
