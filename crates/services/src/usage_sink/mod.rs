//! Where usage goes: every usage record is published to a queue as a version 2 message.
//!
//! Each record gets an inference id when its work starts ([`mint`]), and the id is carried
//! with the record to [`record`]; the `Inference-Id` header and the Responses
//! `inference_ids` return that id. Publishing is inline and retried by count
//! (`USAGE_SQS_MAX_ATTEMPTS`) with the same message every time. A record is published
//! exactly where a row would be written, so each route fails or carries on after an
//! exhausted publish just as it does after a failed database write.
//!
//! A process with no sink installed (unit and integration tests) writes through the usage
//! service instead; the server binary refuses to start without one.

mod envelope;
mod internal_report;
mod outcomes;
mod recorder;
mod sink;

use std::sync::{Arc, RwLock};

use uuid::Uuid;

use crate::metrics::MetricsServiceTrait;

pub use envelope::{build_envelope, BuildError};
pub use internal_report::{publish_report, report_pricing_service, reports_are_published};
pub use outcomes::{PublishWatch, WatchError};
pub use recorder::{execute, plan, record, record_with_attempts, Plan};
pub use sink::{MemorySink, SinkError, SqsSink, UsageSink};

pub const METRIC_PUBLISHED: &str = "cloud_api.usage_sink.published";
pub const METRIC_PUBLISH_EXHAUSTED: &str = "cloud_api.usage_sink.publish_exhausted";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsageSinkConfig {
    pub max_attempts: u32,
    pub queue_url: String,
    /// Base URL of the IMDS-compatible endpoint the queue client takes its credentials from.
    pub credentials_url: String,
    pub region: String,
}

impl UsageSinkConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// Errors name the setting, never its value.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let get = |name: &str| get(name).filter(|value| !value.trim().is_empty());
        let max_attempts = match get("USAGE_SQS_MAX_ATTEMPTS") {
            Some(value) => value
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|n| (1..=20).contains(n))
                .ok_or("USAGE_SQS_MAX_ATTEMPTS must be a whole number from 1 to 20")?,
            None => 5,
        };
        let queue_url = get("USAGE_SQS_QUEUE_URL").map(|v| v.trim().to_string());
        let credentials_url = get("USAGE_SQS_CREDENTIALS_URL").map(|v| v.trim().to_string());
        let region = get("USAGE_SQS_REGION").map(|v| v.trim().to_string());
        if let Some(url) = &credentials_url {
            check_credentials_url(url)?;
        }
        let missing: Vec<&str> = [
            ("USAGE_SQS_QUEUE_URL", queue_url.is_none()),
            ("USAGE_SQS_CREDENTIALS_URL", credentials_url.is_none()),
            ("USAGE_SQS_REGION", region.is_none()),
        ]
        .into_iter()
        .filter_map(|(name, missing)| missing.then_some(name))
        .collect();
        if !missing.is_empty() {
            return Err(format!("usage queue needs {}", missing.join(", ")));
        }
        match (queue_url, credentials_url, region) {
            (Some(queue_url), Some(credentials_url), Some(region)) => Ok(Self {
                max_attempts,
                queue_url,
                credentials_url,
                region,
            }),
            _ => Err("usage queue settings are missing".to_string()),
        }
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

/// The queue publisher, shared by every writer of usage.
pub struct UsageSinkRouter {
    config: UsageSinkConfig,
    sink: Arc<dyn UsageSink>,
    models: Arc<dyn crate::usage::ModelRepository>,
    metrics: Arc<dyn MetricsServiceTrait>,
    outcomes: outcomes::PublishOutcomes,
    model_names: std::sync::Mutex<std::collections::HashMap<Uuid, String>>,
}

impl UsageSinkRouter {
    pub fn new(
        config: UsageSinkConfig,
        sink: Arc<dyn UsageSink>,
        models: Arc<dyn crate::usage::ModelRepository>,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Self {
        Self {
            config,
            sink,
            models,
            metrics,
            outcomes: outcomes::PublishOutcomes::default(),
            model_names: Default::default(),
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

/// Installs `sink` as the process's usage destination.
pub fn install_from_config(
    config: UsageSinkConfig,
    sink: Arc<dyn UsageSink>,
    models: Arc<dyn crate::usage::ModelRepository>,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> Arc<UsageSinkRouter> {
    let router = Arc::new(UsageSinkRouter::new(config, sink, models, metrics));
    install(router.clone());
    router
}

static INSTALLED: RwLock<Option<Arc<UsageSinkRouter>>> = RwLock::new(None);

/// Makes `router` the process's usage sink. Called once at startup.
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

/// A fresh inference id for a usage record, or `None` in a process with no sink installed
/// (the record is then written through the usage service under an id derived as before).
pub fn mint() -> Option<Uuid> {
    installed().map(|_| Uuid::new_v4())
}

/// The id a response exposes for a usage record: the minted id when there is one,
/// otherwise the id derived from the provider's.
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
