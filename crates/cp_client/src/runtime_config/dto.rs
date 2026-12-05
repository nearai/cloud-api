//! The wire shape of `GET /v1/internal/runtime-config` and what cloud-api makes of it.
//!
//! The types hold only the fields cloud-api reads and ignore unknown ones, so
//! cloud-platform can add fields without breaking a running build. A committed
//! fixture (`crates/cp_client/fixtures/runtime-config.json`) is decoded by the unit
//! test below, so the example and the decoder cannot drift apart.
//!
//! Nothing here implements `Serialize`, and the credential type implements no
//! `Debug`, so a secret cannot reach a log line, a metric label or an error by
//! formatting a value that holds one.

use std::collections::HashSet;
use std::time::Duration;

use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};
use zeroize::Zeroizing;

use crate::config::CpClientConfig;

/// Bootstrap defaults of the `client` tunables. A value is used only until the answer
/// that carries the tunable has been applied, or when the answer leaves it out. The
/// admission numbers are the request-path budget; the rest are the values the
/// corresponding environment settings already default to, so they are taken from there.
mod bootstrap {
    use std::time::Duration;

    pub const CONFIG_POLL: Duration = Duration::from_secs(30);
    pub const ADMIT_ATTEMPT_TIMEOUT: Duration = Duration::from_millis(100);
    pub const ADMIT_ATTEMPTS: u32 = 3;
    pub const ADMIT_TOTAL_BUDGET: Duration = Duration::from_millis(300);
}

/// The answer, as sent.
#[derive(Deserialize)]
pub struct RuntimeConfigDoc {
    /// Revision of the document, for logs and metrics. Not interpreted.
    pub version: u64,
    /// Setting values by key (`attested_3p`, `tinfoil_trust`), each the same JSON the
    /// owner of the key parses. Required, and every registered key must have an entry in
    /// the shape its owner reads (an empty entry is the key's defaults, stated): an answer
    /// that lacks the section, a key or the shape is refused, so a cloud-platform fault
    /// cannot silently reset the kill switches to their defaults.
    pub settings: Map<String, Value>,
    #[serde(default)]
    pub client: ClientSection,
    #[serde(default)]
    pub providers: Vec<ProviderEntry>,
}

/// The optional client tunables, as sent. Unknown keys are ignored.
#[derive(Debug, Default, Deserialize)]
pub struct ClientSection {
    pub config_poll_secs: Option<u64>,
    pub admit_attempt_timeout_ms: Option<u64>,
    pub admit_attempts: Option<u32>,
    pub admit_total_budget_ms: Option<u64>,
    pub signature_write_deadline_ms: Option<u64>,
    pub signature_breaker_threshold: Option<u32>,
    pub signature_breaker_cooldown_ms: Option<u64>,
    pub catalog_cache_ttl_secs: Option<u64>,
    pub model_list_cache_ttl_secs: Option<u64>,
}

/// The tunables in force: each value the answer carried, else its bootstrap default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClientTunables {
    /// How often the runtime config is polled once loaded.
    pub config_poll: Duration,
    /// One admission attempt's deadline.
    pub admit_attempt_timeout: Duration,
    /// How many admission attempts one request may make.
    pub admit_attempts: u32,
    /// The deadline of all admission attempts of one request together.
    pub admit_total_budget: Duration,
    /// The deadline of the synchronous chat-signature write.
    pub signature_write_deadline: Duration,
    /// Consecutive signature-write failures that open its breaker.
    pub signature_breaker_threshold: u32,
    /// How long the signature-write breaker stays open before a probe.
    pub signature_breaker_cooldown: Duration,
    /// How long a catalog answer is fresh.
    pub catalog_cache_ttl: Duration,
    /// How long the assembled model list is cached.
    pub model_list_cache_ttl: Duration,
}

impl Default for ClientTunables {
    fn default() -> Self {
        let transport = CpClientConfig::default();
        Self {
            config_poll: bootstrap::CONFIG_POLL,
            admit_attempt_timeout: bootstrap::ADMIT_ATTEMPT_TIMEOUT,
            admit_attempts: bootstrap::ADMIT_ATTEMPTS,
            admit_total_budget: bootstrap::ADMIT_TOTAL_BUDGET,
            signature_write_deadline: transport.signature_write_timeout,
            signature_breaker_threshold: transport.breaker_failures,
            signature_breaker_cooldown: transport.breaker_open,
            catalog_cache_ttl: transport.catalog_ttl,
            model_list_cache_ttl: Duration::from_secs(services::models::MODELS_LIST_CACHE_TTL_SECS),
        }
    }
}

/// The accepted range of each served tunable, inclusive. A value outside it refuses the
/// WHOLE document (the last good copy stays in force), so a bad or hostile answer can
/// neither freeze the poll (and with it every served kill switch) nor turn a deadline
/// into zero or an hour.
pub mod bounds {
    use std::ops::RangeInclusive;

    pub const CONFIG_POLL_SECS: RangeInclusive<u64> = 1..=300;
    pub const ADMIT_ATTEMPT_TIMEOUT_MS: RangeInclusive<u64> = 10..=5_000;
    pub const ADMIT_ATTEMPTS: RangeInclusive<u32> = 1..=10;
    pub const ADMIT_TOTAL_BUDGET_MS: RangeInclusive<u64> = 50..=30_000;
    pub const SIGNATURE_WRITE_DEADLINE_MS: RangeInclusive<u64> = 10..=30_000;
    pub const SIGNATURE_BREAKER_THRESHOLD: RangeInclusive<u32> = 1..=1_000;
    pub const SIGNATURE_BREAKER_COOLDOWN_MS: RangeInclusive<u64> = 100..=600_000;
    pub const CATALOG_CACHE_TTL_SECS: RangeInclusive<u64> = 1..=3_600;
    pub const MODEL_LIST_CACHE_TTL_SECS: RangeInclusive<u64> = 1..=3_600;
}

impl ClientSection {
    /// The tunables in force. A value outside its range in [`bounds`] (zero included, and
    /// anything that would overflow a duration) is refused, naming the field; so is a total
    /// admission budget shorter than one attempt.
    pub(super) fn resolve(&self) -> Result<ClientTunables, &'static str> {
        let defaults = ClientTunables::default();
        fn pick<T: PartialOrd>(
            value: Option<T>,
            name: &'static str,
            default: T,
            range: &std::ops::RangeInclusive<T>,
        ) -> Result<T, &'static str> {
            match value {
                None => Ok(default),
                Some(v) if range.contains(&v) => Ok(v),
                Some(_) => Err(name),
            }
        }
        let config_poll = Duration::from_secs(pick(
            self.config_poll_secs,
            "client.config_poll_secs",
            defaults.config_poll.as_secs(),
            &bounds::CONFIG_POLL_SECS,
        )?);
        let admit_attempt_timeout = Duration::from_millis(pick(
            self.admit_attempt_timeout_ms,
            "client.admit_attempt_timeout_ms",
            defaults.admit_attempt_timeout.as_millis() as u64,
            &bounds::ADMIT_ATTEMPT_TIMEOUT_MS,
        )?);
        let admit_total_budget = Duration::from_millis(pick(
            self.admit_total_budget_ms,
            "client.admit_total_budget_ms",
            defaults.admit_total_budget.as_millis() as u64,
            &bounds::ADMIT_TOTAL_BUDGET_MS,
        )?);
        if admit_total_budget < admit_attempt_timeout {
            return Err("client.admit_total_budget_ms");
        }
        Ok(ClientTunables {
            config_poll,
            admit_attempt_timeout,
            admit_attempts: pick(
                self.admit_attempts,
                "client.admit_attempts",
                defaults.admit_attempts,
                &bounds::ADMIT_ATTEMPTS,
            )?,
            admit_total_budget,
            signature_write_deadline: Duration::from_millis(pick(
                self.signature_write_deadline_ms,
                "client.signature_write_deadline_ms",
                defaults.signature_write_deadline.as_millis() as u64,
                &bounds::SIGNATURE_WRITE_DEADLINE_MS,
            )?),
            signature_breaker_threshold: pick(
                self.signature_breaker_threshold,
                "client.signature_breaker_threshold",
                defaults.signature_breaker_threshold,
                &bounds::SIGNATURE_BREAKER_THRESHOLD,
            )?,
            signature_breaker_cooldown: Duration::from_millis(pick(
                self.signature_breaker_cooldown_ms,
                "client.signature_breaker_cooldown_ms",
                defaults.signature_breaker_cooldown.as_millis() as u64,
                &bounds::SIGNATURE_BREAKER_COOLDOWN_MS,
            )?),
            catalog_cache_ttl: Duration::from_secs(pick(
                self.catalog_cache_ttl_secs,
                "client.catalog_cache_ttl_secs",
                defaults.catalog_cache_ttl.as_secs(),
                &bounds::CATALOG_CACHE_TTL_SECS,
            )?),
            model_list_cache_ttl: Duration::from_secs(pick(
                self.model_list_cache_ttl_secs,
                "client.model_list_cache_ttl_secs",
                defaults.model_list_cache_ttl.as_secs(),
                &bounds::MODEL_LIST_CACHE_TTL_SECS,
            )?),
        })
    }
}

/// A provider API key. No `Debug`, no `Serialize`, wiped when dropped; read it with
/// [`Self::expose`] at the one place that builds the provider's request.
pub struct ProviderCredentials {
    api_key: Zeroizing<String>,
}

impl ProviderCredentials {
    pub fn expose(&self) -> &str {
        &self.api_key
    }
}

impl<'de> Deserialize<'de> for ProviderCredentials {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            api_key: String,
        }
        let wire = Wire::deserialize(deserializer)?;
        Ok(Self {
            api_key: Zeroizing::new(wire.api_key),
        })
    }
}

/// One provider, with what `InferenceProviderPool` consumes today for the model rows it
/// serves. `provider_id` is the id a `route` candidate will name.
#[derive(Deserialize)]
pub struct ProviderEntry {
    pub provider_id: String,
    /// `models.provider_type` for our own backends (`vllm`), else the external backend:
    /// `openai_compatible`, `anthropic`, `gemini`, `typesafe`.
    pub provider_type: String,
    /// `models.inference_url` for our own backends, `provider_config.base_url` otherwise.
    #[serde(default)]
    pub endpoint: Option<String>,
    /// `provider_config.api_key`.
    #[serde(default)]
    pub credentials: Option<ProviderCredentials>,
    /// The rest of `provider_config` that holds no secret and is not per model
    /// (`organization_id`, `version`, `extra_request_body`, `enforced_request_body`).
    #[serde(default)]
    pub config: Map<String, Value>,
    /// `models.context_length` of an own-backend row.
    #[serde(default)]
    pub context_length: Option<u32>,
}

impl std::fmt::Debug for ProviderEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderEntry")
            .field("provider_id", &self.provider_id)
            .field("provider_type", &self.provider_type)
            .field("has_credentials", &self.credentials.is_some())
            .finish_non_exhaustive()
    }
}

/// The checked document: what the lifecycle publishes.
pub struct Snapshot {
    pub version: u64,
    pub client: ClientTunables,
    pub providers: Vec<ProviderEntry>,
    pub(super) etag: String,
}

impl Snapshot {
    /// The provider with `provider_id`, if the answer carries one.
    pub fn provider(&self, provider_id: &str) -> Option<&ProviderEntry> {
        self.providers.iter().find(|p| p.provider_id == provider_id)
    }
}

impl std::fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Snapshot")
            .field("version", &self.version)
            .field("client", &self.client)
            .field("providers", &self.providers.len())
            .finish_non_exhaustive()
    }
}

impl RuntimeConfigDoc {
    /// Checks the document and resolves its tunables. The error names the field, never
    /// a value.
    pub(super) fn check(&self) -> Result<ClientTunables, &'static str> {
        let tunables = self.client.resolve()?;
        let mut seen = HashSet::new();
        for provider in &self.providers {
            if provider.provider_id.trim().is_empty() {
                return Err("providers[].provider_id");
            }
            if provider.provider_type.trim().is_empty() {
                return Err("providers[].provider_type");
            }
            if !seen.insert(provider.provider_id.as_str()) {
                return Err("providers[].provider_id is not unique");
            }
        }
        Ok(tunables)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../../fixtures/runtime-config.json");

    #[test]
    fn the_committed_fixture_decodes_into_every_section() {
        let doc: RuntimeConfigDoc = serde_json::from_str(FIXTURE).unwrap();
        assert_eq!(doc.version, 17);
        assert_eq!(doc.settings["attested_3p"]["disabled_sources"][0], "chutes");
        assert!(doc.settings.contains_key("tinfoil_trust"));
        let tunables = doc.check().unwrap();
        // The fixture states each tunable at its bootstrap default.
        assert_eq!(tunables, ClientTunables::default());
        assert_eq!(doc.providers.len(), 3);
        let own = &doc.providers[0];
        assert_eq!(own.provider_type, "vllm");
        assert_eq!(own.context_length, Some(131_072));
        assert!(own.credentials.is_none());
        let external = &doc.providers[1];
        assert_eq!(
            external.credentials.as_ref().unwrap().expose(),
            "fixture-api-key-not-a-secret"
        );
        assert_eq!(external.config["organization_id"], "org-fixture");
    }

    #[test]
    fn a_missing_client_section_uses_the_bootstrap_defaults() {
        let doc: RuntimeConfigDoc =
            serde_json::from_str(r#"{"version": 1, "settings": {}}"#).unwrap();
        assert_eq!(doc.check().unwrap(), ClientTunables::default());
        assert!(doc.providers.is_empty());
    }

    #[test]
    fn an_answer_without_a_settings_section_is_not_a_document() {
        assert!(serde_json::from_str::<RuntimeConfigDoc>(r#"{"version": 1}"#).is_err());
    }

    #[test]
    fn a_tunable_outside_its_range_refuses_the_document_by_name() {
        // (field, name, lowest accepted, highest accepted)
        let fields: [(&str, &str, u64, u64); 9] = [
            ("config_poll_secs", "client.config_poll_secs", 1, 300),
            (
                "admit_attempt_timeout_ms",
                "client.admit_attempt_timeout_ms",
                10,
                5_000,
            ),
            ("admit_attempts", "client.admit_attempts", 1, 10),
            (
                "admit_total_budget_ms",
                "client.admit_total_budget_ms",
                50,
                30_000,
            ),
            (
                "signature_write_deadline_ms",
                "client.signature_write_deadline_ms",
                10,
                30_000,
            ),
            (
                "signature_breaker_threshold",
                "client.signature_breaker_threshold",
                1,
                1_000,
            ),
            (
                "signature_breaker_cooldown_ms",
                "client.signature_breaker_cooldown_ms",
                100,
                600_000,
            ),
            (
                "catalog_cache_ttl_secs",
                "client.catalog_cache_ttl_secs",
                1,
                3_600,
            ),
            (
                "model_list_cache_ttl_secs",
                "client.model_list_cache_ttl_secs",
                1,
                3_600,
            ),
        ];
        let with = |field: &str, value: u64| -> RuntimeConfigDoc {
            // The two admission deadlines are checked against each other: pin the partner
            // of the one under test where it would otherwise decide the outcome.
            let partner = match field {
                "admit_attempt_timeout_ms" => r#", "admit_total_budget_ms": 30000"#,
                "admit_total_budget_ms" => r#", "admit_attempt_timeout_ms": 10"#,
                _ => "",
            };
            serde_json::from_str(&format!(
                r#"{{"version": 1, "settings": {{}}, "client": {{"{field}": {value}{partner}}}}}"#
            ))
            .unwrap()
        };
        for (field, name, low, high) in fields {
            // The u32 fields cannot hold u64::MAX: that is a decode error, still a refusal.
            let u32_field = matches!(field, "admit_attempts" | "signature_breaker_threshold");
            let huge = if u32_field {
                u64::from(u32::MAX)
            } else {
                u64::MAX
            };
            for bad in [0, low - 1, high + 1, huge] {
                assert_eq!(with(field, bad).check().unwrap_err(), name, "{field}={bad}");
            }
            for good in [low, high] {
                with(field, good)
                    .check()
                    .unwrap_or_else(|e| panic!("{field}={good} refused: {e}"));
            }
        }
    }

    #[test]
    fn the_admission_budget_must_cover_one_attempt() {
        let doc: RuntimeConfigDoc = serde_json::from_str(
            r#"{"version": 1, "settings": {}, "client":
                {"admit_attempt_timeout_ms": 500, "admit_total_budget_ms": 100}}"#,
        )
        .unwrap();
        assert_eq!(doc.check().unwrap_err(), "client.admit_total_budget_ms");
    }

    #[test]
    fn every_bootstrap_default_is_inside_its_range() {
        let none = ClientSection::default().resolve().unwrap();
        assert_eq!(none, ClientTunables::default());
        let t = ClientTunables::default();
        assert!(bounds::CONFIG_POLL_SECS.contains(&t.config_poll.as_secs()));
        assert!(bounds::ADMIT_ATTEMPTS.contains(&t.admit_attempts));
        assert!(bounds::CATALOG_CACHE_TTL_SECS.contains(&t.catalog_cache_ttl.as_secs()));
        assert!(bounds::MODEL_LIST_CACHE_TTL_SECS.contains(&t.model_list_cache_ttl.as_secs()));
        assert!(bounds::SIGNATURE_WRITE_DEADLINE_MS
            .contains(&(t.signature_write_deadline.as_millis() as u64)));
        assert!(bounds::SIGNATURE_BREAKER_COOLDOWN_MS
            .contains(&(t.signature_breaker_cooldown.as_millis() as u64)));
        assert!(bounds::SIGNATURE_BREAKER_THRESHOLD.contains(&t.signature_breaker_threshold));
    }

    #[test]
    fn provider_ids_must_be_present_and_unique() {
        let doc: RuntimeConfigDoc = serde_json::from_str(
            r#"{"version": 1, "settings": {}, "providers": [
                {"provider_id": "a", "provider_type": "vllm"},
                {"provider_id": "a", "provider_type": "vllm"}]}"#,
        )
        .unwrap();
        assert!(doc.check().is_err());
        let doc: RuntimeConfigDoc = serde_json::from_str(
            r#"{"version": 1, "settings": {}, "providers": [{"provider_id": " ", "provider_type": "vllm"}]}"#,
        )
        .unwrap();
        assert!(doc.check().is_err());
    }

    #[test]
    fn formatting_a_provider_or_a_snapshot_never_shows_the_key() {
        let doc: RuntimeConfigDoc = serde_json::from_str(FIXTURE).unwrap();
        let tunables = doc.check().unwrap();
        let snapshot = Snapshot {
            version: doc.version,
            client: tunables,
            providers: doc.providers,
            etag: "\"x\"".into(),
        };
        let shown = format!("{snapshot:?} {:?}", snapshot.providers);
        assert!(!shown.contains("fixture-api-key"), "{shown}");
    }
}
