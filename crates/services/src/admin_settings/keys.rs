//! The built-in `attested_3p` setting key: a [`SettingKey`] strategy; the
//! registry knows nothing about this type.

use inference_providers::{DisabledSources, ProviderSource};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::registry::SettingKey;

const ATTESTED_3P_FIELDS: &[&str] = &["disabled_sources"];

/// The attested third-party kill switch: sources listed here are skipped by
/// chat routing and attestation reports. Only attested third parties can be
/// switched off.
///
/// Propagation: a change made through the admin API takes effect within
/// `RELOAD_INTERVAL` (10 min) on every instance (there is no cross-instance push). For a faster stop on other instances, redeploy. Per-org
/// `fallback_disabled` is NOT a substitute: it only excludes registered
/// fallback providers for that organization, not standalone primaries or
/// attestation reports.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Attested3pSettings {
    pub disabled_sources: DisabledSources,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Attested3pWire {
    disabled_sources: Vec<String>,
}

impl Serialize for Attested3pSettings {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        Attested3pWire {
            disabled_sources: self
                .disabled_sources
                .iter()
                .map(|s| s.as_str().to_string())
                .collect(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Attested3pSettings {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let wire = Attested3pWire::deserialize(deserializer)?;
        let mut disabled_sources = DisabledSources::default();
        for name in &wire.disabled_sources {
            match ProviderSource::parse(name) {
                Some(s @ (ProviderSource::Chutes | ProviderSource::Tinfoil)) => {
                    disabled_sources.insert(s)
                }
                _ => {
                    return Err(serde::de::Error::custom(
                        "disabled_sources accepts: chutes, tinfoil",
                    ))
                }
            }
        }
        Ok(Self { disabled_sources })
    }
}

impl Attested3pSettings {
    /// Read a STORED row leniently: source names this binary does not know
    /// (written by a newer binary) are ignored, never resetting the known ones
    /// to empty, which would silently turn the kill switch off. Unknown names
    /// are logged (names only). PATCH input goes through the strict
    /// `Deserialize` instead.
    pub(super) fn from_stored(value: &Value) -> Self {
        let mut disabled_sources = DisabledSources::default();
        let names = value.get("disabled_sources").and_then(Value::as_array);
        for name in names.into_iter().flatten().filter_map(Value::as_str) {
            match ProviderSource::parse(name) {
                Some(s @ (ProviderSource::Chutes | ProviderSource::Tinfoil)) => {
                    disabled_sources.insert(s)
                }
                _ => tracing::warn!(
                    source = %name,
                    "Stored attested_3p setting names an unknown source; ignoring it"
                ),
            }
        }
        Self { disabled_sources }
    }
}

/// The `attested_3p` setting: the attested third-party kill switch.
pub struct Attested3pKey;

impl SettingKey for Attested3pKey {
    const NAME: &'static str = "attested_3p";
    const FIELDS: &'static [&'static str] = ATTESTED_3P_FIELDS;
    type Value = Attested3pSettings;
    type Published = DisabledSources;

    fn default_value() -> Attested3pSettings {
        Attested3pSettings::default()
    }

    fn parse(value: &Value, strict: bool) -> Result<Attested3pSettings, String> {
        if strict {
            serde_json::from_value(value.clone()).map_err(|e| e.to_string())
        } else {
            Ok(Attested3pSettings::from_stored(value))
        }
    }

    fn publish(value: &Attested3pSettings, _version: u64) -> DisabledSources {
        value.disabled_sources
    }
}
