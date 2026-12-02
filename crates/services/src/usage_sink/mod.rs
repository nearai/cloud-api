//! Where a usage record goes: the database (default) or a queue.
//!
//! `USAGE_SINK=db` (default) leaves every write as it is: nothing here is installed and
//! [`mint_for`] never returns an id. With `USAGE_SINK=sqs`, the
//! organizations named by `USAGE_SINK_SQS_ORGS` (a list of UUIDs, or `*`) have each usage
//! record published as a version 2 message instead of being written, as long as their
//! admission policy is not `enforce`. Exactly one writer handles a record: either the
//! existing database write or one publish, never both.
//!
//! The sink is decided per record when its id is minted ([`mint_for`]); the id is carried
//! with the record to [`record`], so a policy change in between never splits a record
//! across two writers or two ids.
//!
//! Publishing is inline and retried by count (`USAGE_SQS_MAX_ATTEMPTS`) with the same
//! message every time. A record is published exactly where a row would be written, so each
//! route fails or carries on after an exhausted publish just as it does after a failed
//! database write.

mod envelope;
mod outcomes;
mod recorder;
mod sink;

use std::collections::HashSet;
use std::sync::{Arc, RwLock};

use uuid::Uuid;

use crate::admin_settings::AdminSettingsService;
use crate::metrics::MetricsServiceTrait;
use crate::usage::budget::policy::AdmissionMode;

pub use envelope::{build_envelope, BuildError};
pub use outcomes::{PublishWatch, WatchError};
pub use recorder::{execute, plan, record, record_with_attempts, Plan};
pub use sink::{MemorySink, SinkError, SqsSink, UsageSink};

/// The admission mode that applies to an organization, `None` when it cannot be read.
pub trait AdmissionModes: Send + Sync {
    fn mode(&self, org: Uuid) -> Option<AdmissionMode>;
}

impl AdmissionModes for AdminSettingsService {
    fn mode(&self, org: Uuid) -> Option<AdmissionMode> {
        self.admission_policy(org).map(|policy| policy.mode)
    }
}

pub const METRIC_PUBLISHED: &str = "cloud_api.usage_sink.published";
pub const METRIC_PUBLISH_EXHAUSTED: &str = "cloud_api.usage_sink.publish_exhausted";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkMode {
    Db,
    Sqs,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrgSelection {
    None,
    All,
    Some(HashSet<Uuid>),
}

impl OrgSelection {
    fn contains(&self, org: Uuid) -> bool {
        match self {
            Self::None => false,
            Self::All => true,
            Self::Some(orgs) => orgs.contains(&org),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageSinkConfig {
    pub mode: SinkMode,
    pub orgs: OrgSelection,
    pub max_attempts: u32,
    pub queue_url: Option<String>,
    /// Base URL of the IMDS-compatible endpoint the queue client takes its credentials from.
    pub credentials_url: Option<String>,
    pub region: Option<String>,
}

impl Default for UsageSinkConfig {
    fn default() -> Self {
        Self {
            mode: SinkMode::Db,
            orgs: OrgSelection::None,
            max_attempts: 5,
            queue_url: None,
            credentials_url: None,
            region: None,
        }
    }
}

impl UsageSinkConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// Errors name the setting, never its value.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let get = |name: &str| get(name).filter(|value| !value.trim().is_empty());
        let mut config = Self::default();
        if let Some(value) = get("USAGE_SINK") {
            config.mode = match value.trim() {
                "db" => SinkMode::Db,
                "sqs" => SinkMode::Sqs,
                _ => return Err("USAGE_SINK must be db or sqs".to_string()),
            };
        }
        if let Some(value) = get("USAGE_SINK_SQS_ORGS") {
            config.orgs = if value.trim() == "*" {
                OrgSelection::All
            } else {
                let mut orgs = HashSet::new();
                for part in value.split(',') {
                    let id = Uuid::parse_str(part.trim()).map_err(|_| {
                        "USAGE_SINK_SQS_ORGS must be * or a comma-separated list of UUIDs"
                            .to_string()
                    })?;
                    orgs.insert(id);
                }
                OrgSelection::Some(orgs)
            };
        }
        if let Some(value) = get("USAGE_SQS_MAX_ATTEMPTS") {
            config.max_attempts = value
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|n| (1..=20).contains(n))
                .ok_or("USAGE_SQS_MAX_ATTEMPTS must be a whole number from 1 to 20")?;
        }
        config.queue_url = get("USAGE_SQS_QUEUE_URL").map(|url| url.trim().to_string());
        config.credentials_url = get("USAGE_SQS_CREDENTIALS_URL").map(|url| url.trim().to_string());
        config.region = get("USAGE_SQS_REGION").map(|region| region.trim().to_string());
        if let Some(url) = &config.credentials_url {
            check_credentials_url(url)?;
        }
        if config.mode == SinkMode::Sqs {
            let missing: Vec<&str> = [
                ("USAGE_SQS_QUEUE_URL", config.queue_url.is_none()),
                (
                    "USAGE_SQS_CREDENTIALS_URL",
                    config.credentials_url.is_none(),
                ),
                ("USAGE_SQS_REGION", config.region.is_none()),
            ]
            .into_iter()
            .filter_map(|(name, missing)| missing.then_some(name))
            .collect();
            if !missing.is_empty() {
                return Err(format!("USAGE_SINK=sqs needs {}", missing.join(", ")));
            }
        }
        Ok(config)
    }
}

/// The credentials endpoint must be protected in transit: `https`, or `http` to a
/// loopback address.
fn check_credentials_url(value: &str) -> Result<(), String> {
    const MESSAGE: &str =
        "USAGE_SQS_CREDENTIALS_URL must be an https URL or an http URL to a loopback address";
    let url = url::Url::parse(value).map_err(|_| MESSAGE.to_string())?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(MESSAGE.to_string());
    }
    let loopback = match url.host() {
        Some(url::Host::Domain(name)) => name.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    };
    match url.scheme() {
        "https" if url.host().is_some() => Ok(()),
        "http" if loopback => Ok(()),
        _ => Err(MESSAGE.to_string()),
    }
}

/// The sink decision and the publisher, shared by every writer of usage.
pub struct UsageSinkRouter {
    config: UsageSinkConfig,
    sink: Arc<dyn UsageSink>,
    modes: Option<Arc<dyn AdmissionModes>>,
    models: Arc<dyn crate::usage::ModelRepository>,
    metrics: Arc<dyn MetricsServiceTrait>,
    outcomes: outcomes::PublishOutcomes,
    model_names: std::sync::Mutex<std::collections::HashMap<Uuid, String>>,
}

impl UsageSinkRouter {
    pub fn new(
        config: UsageSinkConfig,
        sink: Arc<dyn UsageSink>,
        modes: Option<Arc<dyn AdmissionModes>>,
        models: Arc<dyn crate::usage::ModelRepository>,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Self {
        Self {
            config,
            sink,
            modes,
            models,
            metrics,
            outcomes: outcomes::PublishOutcomes::default(),
            model_names: Default::default(),
        }
    }

    /// Whether `org`'s usage is published instead of written. An organization whose
    /// admission policy is `enforce`, or whose policy cannot be read, always uses the
    /// database: only that write holds and settles a monetary reservation.
    pub fn uses_sqs(&self, org: Uuid) -> bool {
        if self.config.mode != SinkMode::Sqs || !self.config.orgs.contains(org) {
            return false;
        }
        match &self.modes {
            Some(modes) => modes
                .mode(org)
                .is_some_and(|mode| mode != AdmissionMode::Enforce),
            // No settings service: the usage service applies its default policy.
            None => {
                crate::usage::budget::policy::AdmissionPolicy::default().mode
                    != AdmissionMode::Enforce
            }
        }
    }

    /// The canonical name of a model, read once and kept: it is informational in the
    /// message (the consumer resolves the model by id), so a record does not put a
    /// database read on the request path after the first.
    async fn model_name(&self, id: Uuid) -> Result<String, crate::usage::UsageError> {
        const MAX_CACHED: usize = 1024;
        if let Some(name) = self
            .model_names
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&id)
        {
            return Ok(name.clone());
        }
        let name = self
            .models
            .get_model_by_id(id)
            .await
            .map_err(|e| crate::usage::UsageError::InternalError(e.to_string()))?
            .ok_or_else(|| crate::usage::UsageError::ModelNotFound(id.to_string()))?
            .model_name;
        let mut names = self.model_names.lock().unwrap_or_else(|p| p.into_inner());
        if names.len() >= MAX_CACHED {
            names.clear();
        }
        names.insert(id, name.clone());
        Ok(name)
    }

    /// Starts watching the publish result of `inference_id`.
    pub fn watch(&self, inference_id: Uuid) -> PublishWatch {
        self.outcomes.watch(inference_id)
    }

    /// Sends `body`, retrying by count with the same message. `Err` once every attempt
    /// failed.
    async fn publish(&self, body: &str, attempts: u32) -> Result<(), SinkError> {
        for _ in 0..attempts.min(self.config.max_attempts).max(1) {
            if self.sink.send(body).await.is_ok() {
                return Ok(());
            }
        }
        Err(SinkError)
    }
}

/// Installs the queue sink for `config`. With the default `db` sink nothing is installed
/// and every usage write stays as it was.
pub fn install_from_config(
    config: UsageSinkConfig,
    sink: Arc<dyn UsageSink>,
    models: Arc<dyn crate::usage::ModelRepository>,
    modes: Option<Arc<dyn AdmissionModes>>,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> Option<Arc<UsageSinkRouter>> {
    if config.mode == SinkMode::Db {
        return None;
    }
    let router = Arc::new(UsageSinkRouter::new(config, sink, modes, models, metrics));
    install(router.clone());
    Some(router)
}

static INSTALLED: RwLock<Option<Arc<UsageSinkRouter>>> = RwLock::new(None);

/// Makes `router` the process's usage sink. Called once at startup, only when the sink
/// is not `db`.
pub fn install(router: Arc<UsageSinkRouter>) {
    *INSTALLED.write().unwrap_or_else(|p| p.into_inner()) = Some(router);
}

/// Removes the installed router.
pub fn uninstall() {
    *INSTALLED.write().unwrap_or_else(|p| p.into_inner()) = None;
}

pub fn installed() -> Option<Arc<UsageSinkRouter>> {
    INSTALLED.read().unwrap_or_else(|p| p.into_inner()).clone()
}

/// A fresh inference id for a usage record of `org`, or `None` when the record is
/// written to the database (its id is then derived as before).
pub fn mint_for(org: Uuid) -> Option<Uuid> {
    installed()
        .filter(|router| router.uses_sqs(org))
        .map(|_| Uuid::new_v4())
}

/// The id a response exposes for a usage record: the id minted for the queue sink when
/// there is one, otherwise the id derived from the provider's as before.
pub fn exposed_id(minted: Option<Uuid>, derived: Option<Uuid>) -> Option<Uuid> {
    minted.or(derived)
}

/// Serializes tests that install the process-wide router.
#[cfg(test)]
pub(crate) static INSTALL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
