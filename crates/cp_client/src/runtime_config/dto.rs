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

use std::time::Duration;

use serde::Deserialize;
use serde_json::{Map, Value};

/// Bootstrap defaults of the `client` tunables. A value is used only until the answer
/// that carries the tunable has been applied, or when the answer leaves it out.
mod bootstrap {
    use std::time::Duration;

    pub const CONFIG_POLL: Duration = Duration::from_secs(30);
    pub const ADMIT_ATTEMPT_TIMEOUT: Duration = Duration::from_millis(100);
    pub const ADMIT_ATTEMPTS: u32 = 3;
    pub const ADMIT_TOTAL_BUDGET: Duration = Duration::from_millis(300);
    pub const ADMIT_REPEAT_TIMEOUT: Duration = Duration::from_millis(3_000);
}

/// The answer, as sent.
#[derive(Deserialize)]
pub struct RuntimeConfigDoc {
    /// Revision of the document, for logs and metrics. Not interpreted.
    pub version: u64,
    /// Setting values by key (`attested_3p`, `tinfoil_trust`, `attested_3p_pins`), each the same JSON the
    /// owner of the key parses. Required, and every registered key must have an entry in
    /// the shape its owner reads (an empty entry is the key's defaults, stated): an answer
    /// that lacks the section, a key or the shape is refused, so a cloud-platform fault
    /// cannot silently reset the kill switches to their defaults.
    pub settings: Map<String, Value>,
    #[serde(default)]
    pub client: ClientSection,
}

/// The optional client tunables, as sent. Unknown keys are ignored.
#[derive(Debug, Default, Deserialize)]
pub struct ClientSection {
    pub config_poll_secs: Option<u64>,
    pub admit_attempt_timeout_ms: Option<u64>,
    pub admit_attempts: Option<u32>,
    pub admit_total_budget_ms: Option<u64>,
    /// The deadline of the one repeat call made for a request whose admit answer was lost.
    pub admit_repeat_timeout_ms: Option<u64>,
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
    /// The deadline of the repeat call made for a request whose admit answer was lost. The
    /// repeat runs after the caller has been answered, so it is not part of the request's
    /// admission budget.
    pub admit_repeat_timeout: Duration,
}

impl Default for ClientTunables {
    fn default() -> Self {
        Self {
            config_poll: bootstrap::CONFIG_POLL,
            admit_attempt_timeout: bootstrap::ADMIT_ATTEMPT_TIMEOUT,
            admit_attempts: bootstrap::ADMIT_ATTEMPTS,
            admit_total_budget: bootstrap::ADMIT_TOTAL_BUDGET,
            admit_repeat_timeout: bootstrap::ADMIT_REPEAT_TIMEOUT,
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
    pub const ADMIT_REPEAT_TIMEOUT_MS: RangeInclusive<u64> = 100..=15_000;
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
        let admit_repeat_timeout = Duration::from_millis(pick(
            self.admit_repeat_timeout_ms,
            "client.admit_repeat_timeout_ms",
            defaults.admit_repeat_timeout.as_millis() as u64,
            &bounds::ADMIT_REPEAT_TIMEOUT_MS,
        )?);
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
            admit_repeat_timeout,
        })
    }
}

/// The checked document: what the lifecycle publishes.
pub struct Snapshot {
    pub version: u64,
    pub client: ClientTunables,
    pub(super) etag: String,
}

impl std::fmt::Debug for Snapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Snapshot")
            .field("version", &self.version)
            .field("client", &self.client)
            .finish_non_exhaustive()
    }
}

impl RuntimeConfigDoc {
    /// Checks the document and resolves its tunables. The error names the field, never
    /// a value.
    pub(super) fn check(&self) -> Result<ClientTunables, &'static str> {
        let tunables = self.client.resolve()?;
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
        assert!(doc.settings["attested_3p_pins"]["chutes"]["families"].is_array());
        let tunables = doc.check().unwrap();
        // The fixture states each tunable at its bootstrap default.
        assert_eq!(tunables, ClientTunables::default());
    }

    #[test]
    fn a_missing_client_section_uses_the_bootstrap_defaults() {
        let doc: RuntimeConfigDoc =
            serde_json::from_str(r#"{"version": 1, "settings": {}}"#).unwrap();
        assert_eq!(doc.check().unwrap(), ClientTunables::default());
    }

    #[test]
    fn an_answer_without_a_settings_section_is_not_a_document() {
        assert!(serde_json::from_str::<RuntimeConfigDoc>(r#"{"version": 1}"#).is_err());
    }

    #[test]
    fn a_tunable_outside_its_range_refuses_the_document_by_name() {
        // (field, name, lowest accepted, highest accepted)
        let fields: [(&str, &str, u64, u64); 5] = [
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
                "admit_repeat_timeout_ms",
                "client.admit_repeat_timeout_ms",
                100,
                15_000,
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
            let u32_field = field == "admit_attempts";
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

    /// A document from a platform that still sends a retired tunable is read all the same.
    #[test]
    fn a_retired_tunable_in_an_answer_is_ignored() {
        let doc: RuntimeConfigDoc = serde_json::from_str(
            r#"{"version": 1, "settings": {"placement": {"enabled": true}}, "client":
                {"signature_write_deadline_ms": 0, "catalog_cache_ttl_secs": 999999}}"#,
        )
        .unwrap();
        assert_eq!(doc.check().unwrap(), ClientTunables::default());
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
    }
}
