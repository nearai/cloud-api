//! The runtime configuration cloud-platform serves to cloud-api
//! (`GET /v1/internal/runtime-config`): settings, client tunables and the provider
//! registry. cloud-api holds no policy of its own; everything it needs at runtime beyond
//! its own credentials comes from here, so a fix ships in cloud-platform, not in a
//! cloud-api deploy.
//!
//! Lifecycle:
//! - [`RuntimeConfig::start`] loads once with a bounded retry and then polls for the life
//!   of the process. Until the first answer has been applied the process is NOT ready
//!   ([`RuntimeConfig::is_ready`], which the health route reports) and every settings
//!   handle keeps the value its owner created it with (fail closed for kill switches).
//! - Each poll sends `If-None-Match`; a 304 keeps the state. Any error keeps the last good
//!   copy and is counted; only an answer that decodes, checks and carries a strong `ETag`
//!   replaces it.
//! - A document is refused whole (the last good copy stays) when a `settings` entry for a
//!   registered key is missing or wrong-typed, when a tunable is outside its range
//!   ([`bounds`]), or when its `version` is lower than the held one. Every refusal is
//!   counted by kind, and the age of the last good copy is recorded at every poll
//!   ([`METRIC_RUNTIME_CONFIG_AGE`]), so an outage that keeps stale trust can be alarmed.
//! - The `settings` section is applied to the registered setting handles before the new
//!   snapshot is published, so a reader that sees a version also sees its settings.
//!
//! The call uses the service credential, its own breaker (faults only: a 304 or a 4xx
//! answer does not count) and a fixed body limit. Neither the answer nor any value in it is
//! ever logged: logs and metrics carry only the document version, counts and error kinds.

mod dto;

use std::sync::{Arc, Weak};
use std::time::Duration;

use reqwest::StatusCode;
use services::admin_settings::AdminSettingsService;
use services::metrics::MetricsServiceTrait;
use tokio::sync::watch;

pub use dto::{
    bounds, ClientSection, ClientTunables, ProviderCredentials, ProviderEntry, RuntimeConfigDoc,
    Snapshot,
};

use crate::client::{CallType, CpClient, CpError, Credential};

/// The path of the route.
pub const RUNTIME_CONFIG_PATH: &str = "/v1/internal/runtime-config";

pub const METRIC_RUNTIME_CONFIG_REFRESH: &str = "cloud_api.runtime_config.refresh";
pub const METRIC_RUNTIME_CONFIG_VERSION: &str = "cloud_api.runtime_config.version";
/// Seconds since the last successful load or revalidation, recorded at every poll once a
/// copy is held. It grows while cloud-platform is down or keeps serving an unusable
/// document; alarm on it. No labels.
pub const METRIC_RUNTIME_CONFIG_AGE: &str = "cloud_api.runtime_config.last_good_age_seconds";
/// A 200 answer whose `Cache-Control` lacked `no-store`.
pub const METRIC_RUNTIME_CONFIG_CACHEABLE: &str = "cloud_api.runtime_config.cacheable_answer";

/// Bootstrap timing, used until an answer sets the poll interval and to reach
/// cloud-platform the first time.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeConfigOptions {
    /// The deadline of one request. The answer can carry the provider list and up to 1 MiB
    /// of Tinfoil trust pins, and it is off the request path.
    pub request_deadline: Duration,
    /// How many times `start` tries before it returns, ready or not.
    pub initial_attempts: u32,
    /// The pause between those tries.
    pub initial_pause: Duration,
    /// How often to retry in the background while nothing has loaded yet.
    pub not_ready_retry: Duration,
}

impl Default for RuntimeConfigOptions {
    fn default() -> Self {
        Self {
            request_deadline: Duration::from_secs(5),
            initial_attempts: 3,
            initial_pause: Duration::from_millis(500),
            not_ready_retry: Duration::from_secs(5),
        }
    }
}

/// Why a refresh kept the last good copy. Never carries a value from the answer.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeConfigError {
    #[error("runtime config call failed")]
    Call(#[from] CpError),
    #[error("runtime config answered an unexpected status")]
    Status(StatusCode),
    #[error("runtime config answer has no strong ETag")]
    NoStrongEtag,
    #[error("runtime config answer could not be decoded")]
    Decode,
    #[error("runtime config answer is invalid")]
    Invalid(&'static str),
    #[error("runtime config answer is older than the held one")]
    VersionRollback,
}

impl RuntimeConfigError {
    /// A fixed label for logs and metrics.
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Call(error) => error.kind(),
            Self::Status(_) => "unexpected_status",
            Self::NoStrongEtag => "no_strong_etag",
            Self::Decode => "decode",
            Self::Invalid(_) => "invalid",
            Self::VersionRollback => "version_rollback",
        }
    }
}

/// What a successful refresh did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refresh {
    /// A new document was applied.
    Changed,
    /// 304, or the same document again: nothing changed.
    Unchanged,
}

struct Inner {
    client: Arc<CpClient>,
    settings: Arc<AdminSettingsService>,
    metrics: Option<Arc<dyn MetricsServiceTrait>>,
    options: RuntimeConfigOptions,
    snapshot: watch::Sender<Option<Arc<Snapshot>>>,
    /// One refresh at a time, so an older answer is never applied after a newer one.
    refresh: tokio::sync::Mutex<()>,
    /// When the held copy was last loaded or revalidated.
    last_good: std::sync::Mutex<Option<std::time::Instant>>,
}

/// The handle to the loaded runtime config. Cheap to clone. The poll stops when the last
/// clone is dropped.
#[derive(Clone)]
pub struct RuntimeConfig {
    inner: Arc<Inner>,
}

impl RuntimeConfig {
    /// Builds the handle without loading anything: not ready until a refresh succeeds.
    pub fn new(
        client: Arc<CpClient>,
        settings: Arc<AdminSettingsService>,
        metrics: Option<Arc<dyn MetricsServiceTrait>>,
        options: RuntimeConfigOptions,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                client,
                settings,
                metrics,
                options,
                snapshot: watch::channel(None).0,
                refresh: tokio::sync::Mutex::new(()),
                last_good: std::sync::Mutex::new(None),
            }),
        }
    }

    /// Loads once with a bounded retry, then polls in the background. Returns after the
    /// first answer was applied or the attempts ran out; in the second case the process is
    /// not ready, and the background poll keeps trying until it is.
    pub async fn start(
        client: Arc<CpClient>,
        settings: Arc<AdminSettingsService>,
        metrics: Option<Arc<dyn MetricsServiceTrait>>,
        options: RuntimeConfigOptions,
    ) -> Self {
        let config = Self::new(client, settings, metrics, options);
        let attempts = options.initial_attempts.max(1);
        for attempt in 1..=attempts {
            if config.refresh_recorded().await.is_ok() {
                break;
            }
            if attempt < attempts {
                tokio::time::sleep(options.initial_pause).await;
            }
        }
        if !config.is_ready() {
            tracing::warn!("Runtime config not loaded at startup; not ready until it loads");
        }
        tokio::spawn(poll(Arc::downgrade(&config.inner)));
        config
    }

    /// Whether the first answer has been applied.
    pub fn is_ready(&self) -> bool {
        self.inner.snapshot.borrow().is_some()
    }

    /// The loaded document, `None` before the first load.
    pub fn snapshot(&self) -> Option<Arc<Snapshot>> {
        self.inner.snapshot.borrow().clone()
    }

    /// The tunables in force: the loaded ones, else the bootstrap defaults.
    pub fn client_tunables(&self) -> ClientTunables {
        self.snapshot()
            .map_or_else(ClientTunables::default, |snapshot| snapshot.client)
    }

    /// A receiver that sees every published snapshot, for a consumer that rebuilds
    /// something when the document changes.
    pub fn subscribe(&self) -> watch::Receiver<Option<Arc<Snapshot>>> {
        self.inner.snapshot.subscribe()
    }

    /// One conditional request: applies a changed answer, keeps the state on 304 or on any
    /// error.
    pub async fn refresh(&self) -> Result<Refresh, RuntimeConfigError> {
        let _one_at_a_time = self.inner.refresh.lock().await;
        let held = self.snapshot();
        let segments: Vec<&str> = RUNTIME_CONFIG_PATH
            .trim_start_matches('/')
            .split('/')
            .collect();
        let response = self
            .inner
            .client
            .get_conditional(
                CallType::RuntimeConfig,
                &segments,
                Credential::Service,
                held.as_ref().map(|snapshot| snapshot.etag.as_str()),
                self.inner.options.request_deadline,
            )
            .await?;
        match response.status {
            StatusCode::NOT_MODIFIED if held.is_some() => {
                self.mark_good();
                Ok(Refresh::Unchanged)
            }
            StatusCode::NOT_MODIFIED => Err(RuntimeConfigError::Invalid(
                "304 answered a request that held no copy",
            )),
            StatusCode::OK => {
                if !response.no_store {
                    self.count(METRIC_RUNTIME_CONFIG_CACHEABLE, &[]);
                }
                let etag = response
                    .etag
                    .clone()
                    .filter(|etag| is_strong(etag))
                    .ok_or(RuntimeConfigError::NoStrongEtag)?;
                if held.as_ref().is_some_and(|held| held.etag == etag) {
                    self.mark_good();
                    return Ok(Refresh::Unchanged);
                }
                let doc: RuntimeConfigDoc =
                    response.json().map_err(|_| RuntimeConfigError::Decode)?;
                let client = doc.check().map_err(RuntimeConfigError::Invalid)?;
                // Every registered key needs its entry, in the shape it reads: an empty or
                // partial section must not read as "defaults", which would switch off a
                // served kill switch.
                self.inner
                    .settings
                    .check(&doc.settings)
                    .map_err(RuntimeConfigError::Invalid)?;
                if held.as_ref().is_some_and(|held| doc.version < held.version) {
                    return Err(RuntimeConfigError::VersionRollback);
                }
                // Settings first: a reader that sees the snapshot also sees its settings.
                self.inner.settings.apply(&doc.settings);
                let snapshot = Snapshot {
                    version: doc.version,
                    client,
                    providers: doc.providers,
                    etag,
                };
                tracing::info!(
                    version = snapshot.version,
                    providers = snapshot.providers.len(),
                    "Runtime config applied"
                );
                if let Some(metrics) = &self.inner.metrics {
                    metrics.record_histogram(
                        METRIC_RUNTIME_CONFIG_VERSION,
                        snapshot.version as f64,
                        &[],
                    );
                }
                self.inner.snapshot.send_replace(Some(Arc::new(snapshot)));
                self.mark_good();
                Ok(Refresh::Changed)
            }
            status => Err(RuntimeConfigError::Status(status)),
        }
    }

    fn mark_good(&self) {
        *self
            .inner
            .last_good
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
    }

    /// [`Self::refresh`], counted and logged by outcome, and the age of the last good copy.
    async fn refresh_recorded(&self) -> Result<Refresh, RuntimeConfigError> {
        let result = self.refresh().await;
        let good_since = *self
            .inner
            .last_good
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let (Some(since), Some(metrics)) = (good_since, &self.inner.metrics) {
            metrics.record_histogram(
                METRIC_RUNTIME_CONFIG_AGE,
                since.elapsed().as_secs_f64(),
                &[],
            );
        }
        match &result {
            Ok(Refresh::Changed) => self.count(METRIC_RUNTIME_CONFIG_REFRESH, &["outcome:changed"]),
            Ok(Refresh::Unchanged) => {
                self.count(METRIC_RUNTIME_CONFIG_REFRESH, &["outcome:unchanged"])
            }
            Err(error) => {
                let kind = format!("kind:{}", error.kind());
                self.count(METRIC_RUNTIME_CONFIG_REFRESH, &["outcome:error", &kind]);
                let reason = match error {
                    RuntimeConfigError::Invalid(reason) => reason,
                    _ => "",
                };
                tracing::warn!(
                    kind = error.kind(),
                    reason,
                    ready = self.is_ready(),
                    "Runtime config refresh failed; keeping the last good copy"
                );
            }
        }
        result
    }

    fn count(&self, name: &str, tags: &[&str]) {
        if let Some(metrics) = &self.inner.metrics {
            metrics.record_count(name, 1, tags);
        }
    }
}

impl std::fmt::Debug for RuntimeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeConfig")
            .field("ready", &self.is_ready())
            .finish_non_exhaustive()
    }
}

/// A strong entity tag: a quoted string, not `W/"..."`.
fn is_strong(etag: &str) -> bool {
    etag.len() >= 2 && etag.starts_with('"') && etag.ends_with('"')
}

/// `base` spread by up to 20% either way, so a fleet that restarts together does not retry
/// in step.
fn jittered(base: Duration) -> Duration {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |since| since.subsec_nanos());
    base.mul_f64(0.8 + 0.4 * f64::from(nanos % 1000) / 1000.0)
}

/// The background poll. It holds only a weak reference, so dropping every handle ends it.
async fn poll(inner: Weak<Inner>) {
    loop {
        let wait = {
            let Some(inner) = inner.upgrade() else {
                return;
            };
            let config = RuntimeConfig { inner };
            if config.is_ready() {
                config.client_tunables().config_poll
            } else {
                jittered(config.inner.options.not_ready_retry)
            }
        };
        tokio::time::sleep(wait).await;
        let Some(inner) = inner.upgrade() else {
            return;
        };
        let _ = RuntimeConfig { inner }.refresh_recorded().await;
    }
}

#[cfg(test)]
mod tests;
