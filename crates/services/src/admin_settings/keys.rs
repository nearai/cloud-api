//! The built-in setting key: `attested_3p`. A [`SettingKey`] strategy; the
//! registry knows nothing about its type.

use inference_providers::{DisabledSources, ProviderSource};
use serde_json::Value;

use super::registry::SettingKey;

/// The attested third-party kill switch: sources listed here are skipped by
/// chat routing and attestation reports. Only attested third parties can be
/// switched off.
///
/// A change served by cloud-platform takes effect on every instance at its
/// next runtime-config poll (there is no cross-instance push). Per-org
/// `fallback_disabled` is NOT a substitute: it only excludes registered
/// fallback providers for that organization, not standalone primaries or
/// attestation reports.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Attested3pSettings {
    pub disabled_sources: DisabledSources,
}

impl Attested3pSettings {
    /// Read a served value leniently: source names this binary does not know
    /// (written by a newer cloud-platform) are ignored, never resetting the
    /// known ones to empty, which would silently turn the kill switch off.
    /// Unknown names are logged (names only).
    fn from_served(value: &Value) -> Self {
        let mut disabled_sources = DisabledSources::default();
        let names = value.get("disabled_sources").and_then(Value::as_array);
        for name in names.into_iter().flatten().filter_map(Value::as_str) {
            match ProviderSource::parse(name) {
                Some(s @ (ProviderSource::Chutes | ProviderSource::Tinfoil)) => {
                    disabled_sources.insert(s)
                }
                _ => tracing::warn!(
                    source = %name,
                    "Served attested_3p setting names an unknown source; ignoring it"
                ),
            }
        }
        Self { disabled_sources }
    }
}

/// The `attested_3p` setting: the attested third-party kill switch.
pub struct Attested3pKey;

impl Attested3pKey {
    /// The kill switch before any served value is applied: every attested third party is
    /// off, so the switch fails closed until the first load publishes the served value.
    pub fn fail_closed_initial() -> DisabledSources {
        let mut disabled = DisabledSources::default();
        disabled.insert(ProviderSource::Chutes);
        disabled.insert(ProviderSource::Tinfoil);
        disabled
    }
}

impl SettingKey for Attested3pKey {
    const NAME: &'static str = "attested_3p";
    type Value = Attested3pSettings;
    type Published = DisabledSources;

    fn default_value() -> Attested3pSettings {
        Attested3pSettings::default()
    }

    fn validate(value: &Value) -> Result<(), String> {
        if !value.is_object() {
            return Err("not an object".to_string());
        }
        match value.get("disabled_sources") {
            None => Ok(()),
            Some(Value::Array(names)) if names.iter().all(Value::is_string) => Ok(()),
            Some(_) => Err("disabled_sources is not a list of names".to_string()),
        }
    }

    fn parse(value: &Value) -> Result<Attested3pSettings, String> {
        Ok(Attested3pSettings::from_served(value))
    }

    fn publish(value: &Attested3pSettings, _version: u64) -> DisabledSources {
        value.disabled_sources
    }
}
