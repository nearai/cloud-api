//! Runtime settings served by cloud-platform. Each setting is a JSON value
//! under a key in the `settings` section of the runtime-config answer
//! (`cp_client::runtime_config`); its owner implements [`SettingKey`] (typed
//! value, defaults, lenient parsing, the handle it publishes to) and registers
//! it on [`AdminSettingsService::builder`].
//!
//! A served value is sparse: it holds only the fields cloud-platform set, and
//! a field that is absent uses the code default, as does a key the answer does
//! not carry. Each instance keeps the typed effective value of every key.
//! Consumers read the typed value through their handle, never the JSON.
//!
//! This is for operator-set configuration: kill switches and public signed
//! trust inputs (which their owner verifies before use). Until the first
//! answer has been applied, every handle keeps the value its owner created it
//! with (which fails closed for kill switches).

mod keys;
pub mod registry;

use serde_json::{Map, Value};

pub use keys::{Attested3pKey, Attested3pSettings};
pub use registry::{AdminSettingsBuilder, SettingKey, Versioned};

use registry::ErasedKey;

pub const KEY_ATTESTED_3P: &str = Attested3pKey::NAME;

pub struct AdminSettingsService {
    /// Registered keys, in registration order.
    keys: Vec<Box<dyn ErasedKey>>,
}

impl AdminSettingsService {
    pub fn builder() -> AdminSettingsBuilder {
        AdminSettingsBuilder::default()
    }

    fn from_keys(keys: Vec<Box<dyn ErasedKey>>) -> Self {
        Self { keys }
    }

    /// The effective value of `K` on this instance (its default when `K` is
    /// not registered).
    pub fn current<K: SettingKey>(&self) -> K::Value {
        match self.keys.iter().find(|k| k.name() == K::NAME) {
            Some(key) => key
                .current_any()
                .downcast::<K::Value>()
                .ok()
                .map(|v| *v)
                .unwrap_or_else(K::default_value),
            None => {
                // A wiring mistake: the owner reads defaults forever. Say so.
                tracing::warn!(
                    setting = K::NAME,
                    "Setting key is not registered; returning its default"
                );
                K::default_value()
            }
        }
    }

    /// The version of `K`'s effective value on this instance: 0 before the
    /// first apply, 1 right after it (even when the value equals the
    /// default), then incremented per effective change (0 when `K` is not
    /// registered).
    pub fn version<K: SettingKey>(&self) -> u64 {
        self.keys
            .iter()
            .find(|k| k.name() == K::NAME)
            .map_or(0, |k| k.version())
    }

    /// Whether a served `settings` section can be applied: every registered key has an
    /// entry and the entry has the shape the key reads. `Err` carries the name of the first
    /// key that fails, never a value. An entry for an unregistered key is ignored. The caller
    /// refuses the whole document on `Err`, so an empty or partial section, or a wrong-typed
    /// kill switch, never reads as "default".
    pub fn check(&self, settings: &Map<String, Value>) -> Result<(), &'static str> {
        for key in &self.keys {
            if !key.check(settings.get(key.name())) {
                return Err(key.name());
            }
        }
        Ok(())
    }

    /// Makes a served `settings` section live: every registered key takes its
    /// entry, or its default when the section has none; an entry for an
    /// unregistered key is ignored.
    pub fn apply(&self, settings: &Map<String, Value>) {
        for key in &self.keys {
            key.apply(settings.get(key.name()));
        }
    }

    /// [`Self::apply`] with an empty section: every key takes its default.
    /// For a process with no cloud-platform to read from (test harnesses).
    pub fn apply_defaults(&self) {
        self.apply(&Map::new());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arc_swap::ArcSwap;
    use inference_providers::{DisabledSources, ProviderSource};
    use serde_json::json;
    use std::sync::Arc;

    fn map(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap()
    }

    fn service() -> (AdminSettingsService, Arc<ArcSwap<DisabledSources>>) {
        let handle = Arc::new(ArcSwap::from_pointee(DisabledSources::default()));
        let svc = AdminSettingsService::builder()
            .register::<Attested3pKey>(handle.clone())
            .build();
        (svc, handle)
    }

    #[test]
    fn attested_3p_reads_known_sources_and_ignores_unknown_ones() {
        let ok = Attested3pKey::parse(&json!({"disabled_sources": ["tinfoil"]})).unwrap();
        assert!(ok.disabled_sources.contains(ProviderSource::Tinfoil));
        assert_eq!(
            Attested3pKey::default_value().disabled_sources,
            DisabledSources::default()
        );
        // A name this binary does not know must not reset the known ones.
        let svc_value = Attested3pKey::parse(
            &json!({"disabled_sources": ["tinfoil", "future_x", "vllm"], "future_field": 1}),
        )
        .unwrap();
        assert!(svc_value.disabled_sources.contains(ProviderSource::Tinfoil));
        assert!(!svc_value.disabled_sources.contains(ProviderSource::Chutes));
    }

    #[test]
    fn the_first_apply_publishes_version_one_even_for_the_default() {
        let (svc, handle) = service();
        assert_eq!(svc.version::<Attested3pKey>(), 0);
        svc.apply(&Map::new());
        assert_eq!(svc.version::<Attested3pKey>(), 1);
        assert_eq!(**handle.load(), DisabledSources::default());
    }

    #[test]
    fn a_served_value_reaches_the_handle_and_a_repeat_does_not_bump_the_version() {
        let (svc, handle) = service();
        let served = map(json!({"attested_3p": {"disabled_sources": ["chutes"]}}));
        svc.apply(&served);
        assert!(handle.load().contains(ProviderSource::Chutes));
        assert_eq!(svc.version::<Attested3pKey>(), 1);
        svc.apply(&served);
        assert_eq!(svc.version::<Attested3pKey>(), 1);
        assert!(svc
            .current::<Attested3pKey>()
            .disabled_sources
            .contains(ProviderSource::Chutes));
    }

    #[test]
    fn dropping_the_entry_returns_to_the_default_and_bumps_the_version_once() {
        let (svc, handle) = service();
        svc.apply(&map(
            json!({"attested_3p": {"disabled_sources": ["tinfoil"]}}),
        ));
        assert!(handle.load().contains(ProviderSource::Tinfoil));
        // An entry for a key nobody registered is ignored.
        svc.apply(&map(json!({"removed_setting": {"x": 1}})));
        assert!(!handle.load().contains(ProviderSource::Tinfoil));
        assert_eq!(svc.version::<Attested3pKey>(), 2);
    }

    fn both_keys() -> AdminSettingsService {
        use crate::attestation::tinfoil_trust::{TinfoilTrust, TinfoilTrustKey};
        AdminSettingsService::builder()
            .register::<Attested3pKey>(Arc::new(ArcSwap::from_pointee(DisabledSources::default())))
            .register::<TinfoilTrustKey>(Arc::new(ArcSwap::from_pointee(Versioned {
                version: 0,
                value: TinfoilTrust::fail_closed_initial(),
            })))
            .build()
    }

    #[test]
    fn check_needs_every_registered_key_in_the_shape_it_reads() {
        let svc = both_keys();
        let ok = map(json!({"attested_3p": {}, "tinfoil_trust": {}, "other": 1}));
        assert_eq!(svc.check(&ok), Ok(()));
        let full = map(json!({
            "attested_3p": {"disabled_sources": ["tinfoil", "unknown"]},
            "tinfoil_trust": {"router_sigstore": false, "admin_model_pins": true, "model_pins": []},
        }));
        assert_eq!(svc.check(&full), Ok(()));

        // An empty or partial section would read as "defaults": refused.
        assert_eq!(svc.check(&Map::new()), Err("attested_3p"));
        assert_eq!(
            svc.check(&map(json!({"tinfoil_trust": {}}))),
            Err("attested_3p")
        );
        assert_eq!(
            svc.check(&map(json!({"attested_3p": {}}))),
            Err("tinfoil_trust")
        );
        for bad in [
            json!(null),
            json!("tinfoil"),
            json!(["tinfoil"]),
            json!(1),
            json!({"disabled_sources": null}),
            json!({"disabled_sources": "tinfoil"}),
            json!({"disabled_sources": [null]}),
            json!({"disabled_sources": {"tinfoil": true}}),
        ] {
            let section = map(json!({"attested_3p": bad, "tinfoil_trust": {}}));
            assert_eq!(svc.check(&section), Err("attested_3p"), "{bad}");
        }
        for bad in [
            json!(null),
            json!("x"),
            json!([]),
            json!({"router_sigstore": "yes"}),
            json!({"router_sigstore": null}),
            json!({"admin_model_pins": 1}),
            json!({"model_pins": {}}),
            json!({"model_pins": "none"}),
        ] {
            let section = map(json!({"attested_3p": {}, "tinfoil_trust": bad}));
            assert_eq!(svc.check(&section), Err("tinfoil_trust"), "{bad}");
        }
    }

    #[test]
    fn an_unregistered_key_reads_its_default() {
        let svc = AdminSettingsService::builder().build();
        assert_eq!(svc.version::<Attested3pKey>(), 0);
        assert_eq!(
            svc.current::<Attested3pKey>(),
            Attested3pKey::default_value()
        );
    }
}
