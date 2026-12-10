//! Where usage goes: every admitted request's usage is published as version 3 records (the
//! events crate's `UsageRecord` and `TelemetryRecord`) to SNS topics.
//!
//! The record identity is `(org_id, request_id, attempt)`: `request_id` is the id minted at
//! ingress (the `Inference-Id` the response carries), and `attempt` the admitted attempt plus
//! the route candidate's index. [`request::RequestUsage`] keeps a request's attempts and
//! builds its records; [`record`] builds each record from the admit answer and what the
//! attempt measured.
//!
//! Publishing is inline for a route that records and waits, and retried by count
//! (`USAGE_EVENTS_MAX_ATTEMPTS`) within [`PRODUCER_RETRY`] with the same bytes every time; each
//! attempt joins a batch of waiting records for the same topic that leaves in one
//! `PublishBatch` call (see `batch`). A usage record whose topic keeps failing goes to the
//! spill queue unchanged, which the platform drains to its topic; only when that fails too is
//! the publish exhausted, and each route fails or carries on as it did after a failed write.
//! The platform dedupes copies on `(org_id, request_id, attempt)`, so a resend is safe.
//!
//! A process with no sink installed (unit and integration tests) writes through the usage
//! service instead; the server binary refuses to start without one.

mod batch;
pub mod record;
mod recorder;
pub mod reports;
pub mod request;
mod signatures;
mod sink;

use std::sync::{Arc, RwLock};
use std::time::Duration;

use uuid::Uuid;

use crate::metrics::consts::{get_environment, TAG_ENVIRONMENT};
use crate::metrics::MetricsServiceTrait;

pub use record::{
    not_billed_final_is_buildable, AdmissionFacts, AttemptUsage, BuildError, Built, Producer,
};
pub use recorder::{
    defer_usage, execute, plan, record, record_classify_companion, Plan, UsageDeferral,
};
pub use reports::{publish_report, ReportError};
pub use request::{
    admitted_route, attempt_timeout_ms, current_request_usage, for_other_model, mark_dispatched,
    note_served_chat, note_served_chat_of, sent_to, ticket, with_request_usage, AdmittedRoute,
    AttemptOutcome, AttemptSink, CancelKind, NoAttemptSink, RecordError, RequestUsage, UsageTicket,
};
pub use signatures::{
    expect_signature, settle_signature, store_signatures_directly, SignatureQueueRepository,
    SignatureTicket,
};
pub use sink::{
    Destination, MemorySink, SinkError, SnsSink, SpillSink, SqsSpill, TopicArns, UsageSink,
};

pub const METRIC_PUBLISHED: &str = "cloud_api.usage_sink.published";
/// Attempts sent directly because the batch queue had no collectors.
const METRIC_DIRECT_FALLBACK: &str = "cloud_api_usage_sqs_direct_fallback";
pub const METRIC_PUBLISH_EXHAUSTED: &str = "cloud_api.usage_sink.publish_exhausted";
/// A record that could not be built and was not sent, by `kind` (a [`BuildError`] kind) and
/// `record` (`usage_final`, `usage`, `telemetry`). Alert on any count.
pub const METRIC_RECORD_INVALID: &str = "cloud_api.usage_sink.record_invalid";
/// A meter with a quantity that the attempt's admitted price list does not price, by
/// `meter` and `model`. The record is sent with the line, which its producer gross leaves
/// out (the unpriced-meter rule in `record`). Should page.
pub const METRIC_UNPRICED_METER: &str = "cloud_api.usage_sink.unpriced_meter";
/// A usage the request could not take, by `kind` ([`RecordError`] kinds).
pub const METRIC_RECORD_REFUSED: &str = "cloud_api.usage_sink.record_refused";
/// An attempt the dispatch loop reported billed with no usage recorded, or the reverse, by
/// `reported` (`billed`, `unbilled`).
pub const METRIC_ATTEMPT_MISMATCH: &str = "cloud_api.usage_sink.attempt_mismatch";
/// A request billed at route candidate 0 because the candidate that served it is unknown, by
/// `reason` (`no_served_type`, `no_match`, `ambiguous`). The request is billed as usual.
pub const METRIC_SERVED_CANDIDATE_FALLBACK: &str = "cloud_api.usage_sink.served_candidate_fallback";

/// A request whose client went away, billed when its final was built, by `kind`
/// (`pre_first_byte`, `non_streaming`, `mid_stream`) and `basis` (`provider`: the usage its
/// route measured, from the provider or the stream; `estimate`: the admission's input-token
/// estimate, because nothing was measured). A sustained `estimate` count is cancel traffic
/// that reaches no provider usage.
pub const METRIC_CANCELLED_BILLED: &str = "cloud_api.usage_sink.cancelled_billed";

/// Tracked background tasks still running (`detached::live()`: record publishes and other
/// usage finalizers), recorded as each publish starts and ends. No labels. It grows during a
/// topic outage (each publish may run its whole budget); alert on it.
pub const METRIC_PUBLISHES_IN_FLIGHT: &str = "cloud_api.usage_sink.publishes_in_flight";

/// How long a record is retried on its topic before it goes to the spill queue: the spec's
/// `producer_retry` (T1: `H >= producer_retry + spill_retention + dlq_redrive_window`).
pub const PRODUCER_RETRY: Duration = Duration::from_secs(30);

/// How long the shutdown drain waits by default: one record's whole publish budget under an
/// outage (`PRODUCER_RETRY` on the topic, then `max_attempts` spill sends of at most
/// `SEND_TIMEOUT` each: 55 s with the default 5), plus a margin. The container's stop grace
/// must be longer.
pub fn default_drain(max_attempts: u32) -> Duration {
    PRODUCER_RETRY + sink::SEND_TIMEOUT * max_attempts + Duration::from_secs(5)
}

#[derive(Debug, Clone)]
pub struct UsageSinkConfig {
    pub max_attempts: u32,
    pub topics: TopicArns,
    pub spill_queue_url: String,
    /// Base URL of the IMDS-compatible endpoint the AWS clients take their credentials from.
    pub credentials_url: String,
    pub region: String,
    /// Test and development builds only: one URL both clients send to instead of AWS (a local
    /// stand-in). Always `None` in a release build.
    pub test_endpoint_url: Option<String>,
    pub producer: Producer,
    /// The most the shutdown drain waits for records still being published.
    pub drain: Duration,
}

const REQUIRED: [&str; 11] = [
    "USAGE_EVENTS_USAGE_TOPIC_ARN",
    "USAGE_EVENTS_USAGE_PRIORITY_TOPIC_ARN",
    "USAGE_EVENTS_TELEMETRY_TOPIC_ARN",
    "USAGE_EVENTS_SPILL_QUEUE_URL",
    "USAGE_EVENTS_CREDENTIALS_URL",
    "USAGE_EVENTS_REGION",
    "USAGE_EVENTS_ENV",
    "USAGE_EVENTS_HOST_ID",
    "USAGE_EVENTS_INSTANCE_ID",
    "USAGE_EVENTS_BUILD",
    "USAGE_EVENTS_DP",
];

impl UsageSinkConfig {
    pub fn from_env() -> Result<Self, String> {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// Errors name the setting, never its value.
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        Self::from_lookup_in(get, cfg!(debug_assertions))
    }

    /// [`Self::from_lookup`], with whether this build accepts the test endpoint stated.
    fn from_lookup_in(
        get: impl Fn(&str) -> Option<String>,
        test_endpoint_allowed: bool,
    ) -> Result<Self, String> {
        let get = |name: &str| {
            get(name)
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        let max_attempts = match get("USAGE_EVENTS_MAX_ATTEMPTS") {
            Some(value) => value
                .parse::<u32>()
                .ok()
                .filter(|n| (1..=20).contains(n))
                .ok_or("USAGE_EVENTS_MAX_ATTEMPTS must be a whole number from 1 to 20")?,
            None => 5,
        };
        let drain = match get("USAGE_EVENTS_DRAIN_SECONDS") {
            Some(value) => value
                .parse::<u64>()
                .ok()
                .filter(|n| (1..=600).contains(n))
                .map(Duration::from_secs)
                .ok_or("USAGE_EVENTS_DRAIN_SECONDS must be a whole number from 1 to 600")?,
            None => default_drain(max_attempts),
        };
        let missing: Vec<&str> = REQUIRED
            .into_iter()
            .filter(|name| get(name).is_none())
            .collect();
        if !missing.is_empty() {
            return Err(format!("usage events need {}", missing.join(", ")));
        }
        let value = |name: &str| get(name).unwrap_or_default();
        let credentials_url = value("USAGE_EVENTS_CREDENTIALS_URL");
        check_credentials_url(&credentials_url)?;
        let producer = Producer::new(
            &value("USAGE_EVENTS_ENV"),
            &value("USAGE_EVENTS_HOST_ID"),
            &value("USAGE_EVENTS_INSTANCE_ID"),
            &value("USAGE_EVENTS_BUILD"),
        )?
        .with_report_dp(&value("USAGE_EVENTS_DP"))?;
        let test_endpoint_url = match get(TEST_ENDPOINT_SETTING) {
            Some(value) if test_endpoint_allowed => {
                check_test_endpoint_url(&value)?;
                Some(value)
            }
            Some(_) => {
                tracing::warn!(
                    setting = TEST_ENDPOINT_SETTING,
                    "Test-only setting ignored in a release build"
                );
                None
            }
            None => None,
        };
        Ok(Self {
            max_attempts,
            topics: TopicArns {
                usage: value("USAGE_EVENTS_USAGE_TOPIC_ARN"),
                usage_priority: value("USAGE_EVENTS_USAGE_PRIORITY_TOPIC_ARN"),
                telemetry: value("USAGE_EVENTS_TELEMETRY_TOPIC_ARN"),
            },
            spill_queue_url: value("USAGE_EVENTS_SPILL_QUEUE_URL"),
            credentials_url,
            region: value("USAGE_EVENTS_REGION"),
            test_endpoint_url,
            producer,
            drain,
        })
    }
}

const TEST_ENDPOINT_SETTING: &str = "USAGE_EVENTS_TEST_ENDPOINT_URL";

fn check_test_endpoint_url(value: &str) -> Result<(), String> {
    match url::Url::parse(value) {
        Ok(url) if matches!(url.scheme(), "http" | "https") && url.host().is_some() => Ok(()),
        _ => Err(format!(
            "{TEST_ENDPOINT_SETTING} is not an http or https URL"
        )),
    }
}

impl UsageSinkConfig {
    /// The topic and spill clients these settings describe.
    pub fn connect_clients(&self) -> Result<(SnsSink, SqsSpill), String> {
        let sink = SnsSink::connect(self.topics.clone(), &self.credentials_url, &self.region)?;
        let spill = SqsSpill::connect(&self.spill_queue_url, &self.credentials_url, &self.region)?;
        Ok(match &self.test_endpoint_url {
            Some(endpoint) => (sink.with_endpoint(endpoint), spill.with_endpoint(endpoint)),
            None => (sink, spill),
        })
    }
}

/// The credentials endpoint must be protected in transit: `https`, or `http` to a
/// loopback address.
fn check_credentials_url(value: &str) -> Result<(), String> {
    const MESSAGE: &str =
        "USAGE_EVENTS_CREDENTIALS_URL must be an https URL or an http URL to a loopback address";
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

/// The publisher, shared by every writer of usage.
pub struct UsageSinkRouter {
    max_attempts: u32,
    drain: Duration,
    producer: Producer,
    sink: Arc<dyn UsageSink>,
    spill: Arc<dyn SpillSink>,
    batcher: batch::Batcher,
    metrics: Arc<dyn MetricsServiceTrait>,
    outcomes: outcomes::PublishOutcomes,
    signatures: signatures::SignatureOutbox,
}

mod outcomes;
pub use outcomes::{PublishWatch, WatchError};

impl UsageSinkRouter {
    pub fn new(
        config: UsageSinkConfig,
        sink: Arc<dyn UsageSink>,
        spill: Arc<dyn SpillSink>,
        metrics: Arc<dyn MetricsServiceTrait>,
    ) -> Self {
        Self {
            max_attempts: config.max_attempts,
            drain: config.drain,
            producer: config.producer,
            batcher: batch::Batcher::start(sink.clone(), metrics.clone()),
            sink,
            spill,
            metrics,
            outcomes: outcomes::PublishOutcomes::default(),
            signatures: signatures::SignatureOutbox::default(),
        }
    }

    /// The most the shutdown drain waits for records still being published.
    pub fn drain_timeout(&self) -> Duration {
        self.drain
    }

    /// The incarnation every record of this process carries.
    pub fn incarnation(&self) -> &str {
        self.producer.incarnation()
    }

    /// Starts watching the publish result of the final usage record of `request_id`.
    pub fn watch(&self, request_id: Uuid) -> PublishWatch {
        self.outcomes.watch(request_id)
    }

    /// Sends `built` to its topic, retrying by count with the same bytes within
    /// [`PRODUCER_RETRY`]; a usage record that is still not published goes to the spill
    /// queue. `Ok` once the topic or the spill queue accepted it.
    async fn publish(&self, built: &Built) -> Result<(), SinkError> {
        let attempts = self.max_attempts.max(1);
        let on_topic = async {
            for _ in 0..attempts {
                if self.attempt(built.destination, &built.body).await {
                    return true;
                }
            }
            false
        };
        let published = tokio::time::timeout(PRODUCER_RETRY, on_topic)
            .await
            .unwrap_or(false);
        let destination = format!("destination:{}", built.destination.label());
        if published {
            self.metrics.record_count(
                METRIC_PUBLISHED,
                1,
                &["result:published", destination.as_str()],
            );
            return Ok(());
        }
        if built.usage {
            for _ in 0..attempts {
                let spilled =
                    tokio::time::timeout(sink::SEND_TIMEOUT, self.spill.spill(&built.body))
                        .await
                        .is_ok_and(|result| result.is_ok());
                if spilled {
                    self.metrics.record_count(
                        METRIC_PUBLISHED,
                        1,
                        &["result:spilled", destination.as_str()],
                    );
                    return Ok(());
                }
            }
        }
        self.metrics.record_count(
            METRIC_PUBLISH_EXHAUSTED,
            1,
            &["result:exhausted", destination.as_str()],
        );
        tracing::error!(
            request_id = %built.request_id,
            organization_id = %built.org_id,
            attempt = built.attempt,
            destination = built.destination.label(),
            error_kind = "usage_publish_exhausted",
            "Record was not published"
        );
        Err(SinkError)
    }

    /// One attempt: the record waits for a batch and its own result, within the time of
    /// one wait in line plus one topic call. With no dispatcher running it is sent alone.
    async fn attempt(&self, destination: Destination, body: &Arc<str>) -> bool {
        let sent = async {
            match self.batcher.submit(destination, body.clone()).await {
                Ok(sent) => sent,
                Err(batch::Closed) => {
                    self.metrics.record_count(
                        METRIC_DIRECT_FALLBACK,
                        1,
                        &[format!("{}:{}", TAG_ENVIRONMENT, get_environment()).as_str()],
                    );
                    self.sink
                        .send_batch(destination, std::slice::from_ref(body))
                        .await
                        .pop()
                        .is_some_and(|result| result.is_ok())
                }
            }
        };
        tokio::time::timeout(2 * sink::SEND_TIMEOUT, sent)
            .await
            .unwrap_or(false)
    }

    /// Publishes `records` together, each with its whole budget. `Err` when a usage record was
    /// neither published nor spilled; a telemetry record never fails the caller.
    async fn publish_all(&self, records: &[Built]) -> Result<(), SinkError> {
        self.record_in_flight();
        let results = futures::future::join_all(records.iter().map(|built| async move {
            let result = self.publish(built).await;
            if built.is_final {
                // A final that bills nothing (the `not_billed` one sent when the measured
                // final could not be built, or when a request ends with no usage) does not
                // confirm that the request was billed.
                self.outcomes
                    .report(built.request_id, result.is_ok() && built.bills);
            }
            (built.usage, result)
        }))
        .await;
        self.record_in_flight();
        if results
            .iter()
            .any(|(usage, result)| *usage && result.is_err())
        {
            return Err(SinkError);
        }
        Ok(())
    }

    /// Publishes `records` in the background, tracked by the shutdown drain.
    fn spawn_publish(self: &Arc<Self>, records: Vec<Built>) {
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            self.metrics.record_count(
                METRIC_PUBLISH_EXHAUSTED,
                records.len() as i64,
                &["result:no_runtime"],
            );
            tracing::error!(
                error_kind = "usage_publish_no_runtime",
                "Records could not be published"
            );
            return;
        };
        let router = self.clone();
        handle.spawn(crate::detached::track(async move {
            let _ = router.publish_all(&records).await;
        }));
    }

    /// Counts each meter `built` sent with no admitted price, by `meter` and `model` (the
    /// catalog name). It should page: the ledger parks a record it cannot price either.
    fn record_in_flight(&self) {
        self.metrics.record_histogram(
            METRIC_PUBLISHES_IN_FLIGHT,
            crate::detached::live() as f64,
            &[],
        );
    }

    fn count_unpriced(&self, built: &record::BuiltUsage) {
        let model = format!("model:{}", built.record.payload.model_id);
        for meter in &built.unpriced {
            self.metrics.record_count(
                METRIC_UNPRICED_METER,
                1,
                &[&format!("meter:{}", meter.as_str()), &model],
            );
        }
    }

    /// Counts a record that could not be built, by `kind` and `record` (`usage_final`,
    /// `usage`, `telemetry`). `record:usage_final` must page: that request's own final was
    /// replaced by a `not_billed` one, so its last attempt is not billed.
    fn count_build_failure(
        &self,
        facts: &AdmissionFacts,
        attempt: u16,
        record: &str,
        error: &BuildError,
    ) {
        self.metrics.record_count(
            METRIC_RECORD_INVALID,
            1,
            &[
                &format!("kind:{}", error.kind()),
                &format!("record:{record}"),
            ],
        );
        // The manifest path is a field name, never a value.
        let path = match error {
            BuildError::Manifest(path) => path.as_str(),
            _ => "",
        };
        tracing::error!(
            request_id = %facts.request_id,
            organization_id = %facts.allowed.org_id.0,
            attempt,
            error_kind = error.kind(),
            path,
            "A record could not be built and was not sent"
        );
    }

    fn count_attempt_mismatch(&self, reported_billed: bool) {
        let reported = if reported_billed {
            "reported:billed"
        } else {
            "reported:unbilled"
        };
        self.metrics
            .record_count(METRIC_ATTEMPT_MISMATCH, 1, &[reported]);
    }

    fn count_refused(&self, error: &RecordError) {
        self.metrics.record_count(
            METRIC_RECORD_REFUSED,
            1,
            &[&format!("kind:{}", error.kind())],
        );
    }
}

/// The usage of a request the platform admitted, when a usage destination is installed.
pub fn request_usage(facts: AdmissionFacts) -> Option<Arc<RequestUsage>> {
    installed().map(|router| RequestUsage::new(router, facts))
}

/// Counts a usage record that was not published because a route's own cap ended it first
/// (`plan_failed`, `write_timeout`), under the exhausted-publish metric. Nothing is
/// counted in a process with no usage destination.
pub fn count_unpublished(reason: &str) {
    if let Some(router) = installed() {
        router
            .metrics
            .record_count(METRIC_PUBLISH_EXHAUSTED, 1, &[&format!("result:{reason}")]);
    }
}

/// Counts a route that stopped waiting for its records (its own time limit) while their
/// publish goes on in the background, as `published{result:route_stopped_waiting}`.
pub fn count_still_publishing() {
    if let Some(router) = installed() {
        router
            .metrics
            .record_count(METRIC_PUBLISHED, 1, &["result:route_stopped_waiting"]);
    }
}

/// Installs `sink` and `spill` as the process's usage destination.
pub fn install_from_config(
    config: UsageSinkConfig,
    sink: Arc<dyn UsageSink>,
    spill: Arc<dyn SpillSink>,
    metrics: Arc<dyn MetricsServiceTrait>,
) -> Arc<UsageSinkRouter> {
    let router = Arc::new(UsageSinkRouter::new(config, sink, spill, metrics));
    install(router.clone());
    router
}

static INSTALLED: RwLock<Option<Arc<UsageSinkRouter>>> = RwLock::new(None);

/// Makes `router` the process's usage destination. Called once at startup.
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

/// Serializes tests that install the process-wide router.
#[cfg(test)]
pub(crate) static INSTALL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod batch_tests;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
