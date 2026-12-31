//! Where a record is sent: an SNS topic, or the spill queue when its topic keeps failing.

use std::sync::Arc;

use async_trait::async_trait;
use aws_sdk_sns::types::PublishBatchRequestEntry;
use aws_sdk_sqs::types::SendMessageBatchRequestEntry;

/// Longest one send may take, so a stalled topic cannot hold a request open.
pub(super) const SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("usage sink unavailable")]
pub struct SinkError;

/// The topic a record is published to. A usage record's topic is the one the events crate's
/// `topic_for` names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Destination {
    Usage,
    UsagePriority,
}

impl Destination {
    /// The destination of the usage topic `topic_for` named.
    pub fn of_topic(topic: cloud_platform_events::v3::Topic) -> Self {
        match topic {
            cloud_platform_events::v3::Topic::UsagePriority => Self::UsagePriority,
            // `Topic` is non-exhaustive: a topic this build does not know goes to the main
            // usage topic, which every consumer reads.
            _ => Self::Usage,
        }
    }

    /// A metric label value.
    pub fn label(self) -> &'static str {
        match self {
            Self::Usage => "usage",
            Self::UsagePriority => "usage_priority",
        }
    }
}

#[async_trait]
pub trait UsageSink: Send + Sync {
    /// Publishes several records to `destination`, each succeeding or failing on its own. The
    /// result has one entry per body, in the same order.
    async fn send_batch(
        &self,
        destination: Destination,
        bodies: &[Arc<str>],
    ) -> Vec<Result<(), SinkError>>;
}

/// Where a usage record goes when its topic keeps failing: one queue, which the platform
/// drains to the topic `topic_for` names. The record bytes are sent unchanged.
#[async_trait]
pub trait SpillSink: Send + Sync {
    async fn spill(&self, body: &str) -> Result<(), SinkError>;
}

/// The topic ARN of each destination.
#[derive(Clone, PartialEq, Eq)]
pub struct TopicArns {
    pub usage: String,
    pub usage_priority: String,
}

impl std::fmt::Debug for TopicArns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TopicArns").finish_non_exhaustive()
    }
}

impl TopicArns {
    fn of(&self, destination: Destination) -> &str {
        match destination {
            Destination::Usage => &self.usage,
            Destination::UsagePriority => &self.usage_priority,
        }
    }
}

/// The settings every AWS client here shares: credentials only from the IMDS-compatible
/// endpoint at `credentials_url`, one SDK attempt per call (the caller retries) and a bound
/// on each call. The process's other AWS settings (environment keys, profiles, the default
/// chain) are never consulted.
struct Shared {
    credentials: aws_config::imds::credentials::ImdsCredentialsProvider,
    retry: aws_config::retry::RetryConfig,
    timeout: aws_config::timeout::TimeoutConfig,
}

impl Shared {
    fn new(credentials_url: &str) -> Result<Self, String> {
        let imds = aws_config::imds::Client::builder()
            .endpoint(credentials_url)
            .map_err(|_| "USAGE_EVENTS_CREDENTIALS_URL is not a valid endpoint".to_string())?
            .build();
        Ok(Self {
            credentials: aws_config::imds::credentials::ImdsCredentialsProvider::builder()
                .imds_client(imds)
                .build(),
            retry: aws_config::retry::RetryConfig::standard().with_max_attempts(1),
            timeout: aws_config::timeout::TimeoutConfig::builder()
                .operation_timeout(SEND_TIMEOUT)
                .build(),
        })
    }
}

/// Publishes to SNS topics. No ARN is logged.
pub struct SnsSink {
    client: aws_sdk_sns::Client,
    topics: TopicArns,
}

impl SnsSink {
    pub fn connect(topics: TopicArns, credentials_url: &str, region: &str) -> Result<Self, String> {
        Ok(Self::with_config(
            Self::client_config(credentials_url, region)?,
            topics,
        ))
    }

    /// The client settings of [`Self::connect`].
    pub fn client_config(
        credentials_url: &str,
        region: &str,
    ) -> Result<aws_sdk_sns::Config, String> {
        let shared = Shared::new(credentials_url)?;
        Ok(aws_sdk_sns::Config::builder()
            .behavior_version(aws_config::BehaviorVersion::latest())
            .region(aws_sdk_sns::config::Region::new(region.to_string()))
            .credentials_provider(shared.credentials)
            .retry_config(shared.retry)
            .timeout_config(shared.timeout)
            .build())
    }

    pub(super) fn with_config(config: aws_sdk_sns::Config, topics: TopicArns) -> Self {
        Self {
            client: aws_sdk_sns::Client::from_conf(config),
            topics,
        }
    }

    /// The same client sending to `endpoint` (a local stand-in for the topics).
    pub(super) fn with_endpoint(self, endpoint: &str) -> Self {
        let config = self
            .client
            .config()
            .to_builder()
            .endpoint_url(endpoint)
            .build();
        Self::with_config(config, self.topics)
    }
}

#[async_trait]
impl UsageSink for SnsSink {
    /// One `PublishBatch` call. Entry ids are positions in `bodies`; an entry the topic reports
    /// neither as published nor as failed counts as failed, and so does every entry when the
    /// call as a whole fails.
    async fn send_batch(
        &self,
        destination: Destination,
        bodies: &[Arc<str>],
    ) -> Vec<Result<(), SinkError>> {
        let failed_all = || vec![Err(SinkError); bodies.len()];
        let mut entries = Vec::with_capacity(bodies.len());
        for (index, body) in bodies.iter().enumerate() {
            match PublishBatchRequestEntry::builder()
                .id(index.to_string())
                .message(&**body)
                .build()
            {
                Ok(entry) => entries.push(entry),
                Err(_) => return failed_all(),
            }
        }
        let output = match self
            .client
            .publish_batch()
            .topic_arn(self.topics.of(destination))
            .set_publish_batch_request_entries(Some(entries))
            .send()
            .await
        {
            Ok(output) => output,
            Err(_) => return failed_all(),
        };
        positions(
            bodies.len(),
            output.successful().iter().filter_map(|e| e.id()),
            output.failed().iter().map(|e| e.id()),
        )
    }
}

/// The per-entry result of a batch call: an id listed as successful is sent, unless it is
/// also listed as failed; an id listed nowhere, or not a position, is failed.
pub(super) fn positions<'a>(
    len: usize,
    successful: impl Iterator<Item = &'a str>,
    failed: impl Iterator<Item = &'a str>,
) -> Vec<Result<(), SinkError>> {
    let mut results = vec![Err(SinkError); len];
    for id in successful {
        if let Some(slot) = id.parse::<usize>().ok().and_then(|i| results.get_mut(i)) {
            *slot = Ok(());
        }
    }
    for id in failed {
        if let Some(slot) = id.parse::<usize>().ok().and_then(|i| results.get_mut(i)) {
            *slot = Err(SinkError);
        }
    }
    results
}

/// Sends to the SQS spill queue. The queue URL is never logged.
pub struct SqsSpill {
    client: aws_sdk_sqs::Client,
    queue_url: String,
}

impl SqsSpill {
    pub fn connect(queue_url: &str, credentials_url: &str, region: &str) -> Result<Self, String> {
        let shared = Shared::new(credentials_url)?;
        let config = aws_sdk_sqs::Config::builder()
            .behavior_version(aws_config::BehaviorVersion::latest())
            .region(aws_sdk_sqs::config::Region::new(region.to_string()))
            .credentials_provider(shared.credentials)
            .retry_config(shared.retry)
            .timeout_config(shared.timeout)
            .build();
        Ok(Self::with_config(config, queue_url))
    }

    fn with_config(config: aws_sdk_sqs::Config, queue_url: &str) -> Self {
        Self {
            client: aws_sdk_sqs::Client::from_conf(config),
            queue_url: queue_url.to_string(),
        }
    }

    /// The same client sending to `endpoint` (a local stand-in for the queue).
    pub(super) fn with_endpoint(self, endpoint: &str) -> Self {
        let config = self
            .client
            .config()
            .to_builder()
            .endpoint_url(endpoint)
            .build();
        Self::with_config(config, &self.queue_url)
    }
}

#[async_trait]
impl SpillSink for SqsSpill {
    async fn spill(&self, body: &str) -> Result<(), SinkError> {
        // One entry through the batch call, so an entry the queue refuses is not taken for
        // a sent one.
        let entry = SendMessageBatchRequestEntry::builder()
            .id("0")
            .message_body(body)
            .build()
            .map_err(|_| SinkError)?;
        let output = self
            .client
            .send_message_batch()
            .queue_url(&self.queue_url)
            .entries(entry)
            .send()
            .await
            .map_err(|_| SinkError)?;
        positions(
            1,
            output.successful().iter().map(|e| e.id()),
            output.failed().iter().map(|e| e.id()),
        )
        .pop()
        .unwrap_or(Err(SinkError))
    }
}

/// In-memory topics and spill queue for tests: fails the first `fail_next` sends, the next
/// send whose body contains the text in `fail_matching`, and every send while `down` is set.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Default)]
pub struct MemorySink {
    pub sent: std::sync::Mutex<Vec<(Destination, String)>>,
    pub fail_next: std::sync::atomic::AtomicU64,
    /// The next send whose body contains this text fails, whatever its position among sends
    /// that race each other; the text is then cleared.
    pub fail_matching: std::sync::Mutex<Option<String>>,
    /// Sends attempted, failed ones included.
    pub attempts: std::sync::atomic::AtomicU64,
    /// Every record offered, failed attempts included.
    pub offered: std::sync::Mutex<Vec<(Destination, String)>>,
    /// When set, a send waits for this many milliseconds before it is recorded.
    pub delay_ms: std::sync::atomic::AtomicU64,
    /// Every topic send fails while this is set.
    pub down: std::sync::atomic::AtomicBool,
    /// The next this many sends of a usage record fail.
    pub fail_next_usage: std::sync::atomic::AtomicU64,
    /// Records the spill queue accepted.
    pub spilled: std::sync::Mutex<Vec<String>>,
    /// The spill queue refuses every record while this is set.
    pub spill_down: std::sync::atomic::AtomicBool,
    /// The spill queue refuses the next this many records.
    pub spill_fail_next: std::sync::atomic::AtomicU64,
    /// When set, a spill waits for this many milliseconds before it answers.
    pub spill_delay_ms: std::sync::atomic::AtomicU64,
}

#[cfg(any(test, feature = "test-utils"))]
impl MemorySink {
    /// The bodies published to any topic.
    pub fn sent(&self) -> Vec<String> {
        self.sent
            .lock()
            .expect("no code panics while holding this lock")
            .iter()
            .map(|(_, body)| body.clone())
            .collect()
    }

    /// The bodies published to `destination`.
    pub fn sent_to(&self, destination: Destination) -> Vec<String> {
        self.sent
            .lock()
            .expect("no code panics while holding this lock")
            .iter()
            .filter(|(to, _)| *to == destination)
            .map(|(_, body)| body.clone())
            .collect()
    }

    /// The bodies the spill queue accepted.
    pub fn spilled(&self) -> Vec<String> {
        self.spilled
            .lock()
            .expect("no code panics while holding this lock")
            .clone()
    }

    async fn send_one(&self, destination: Destination, body: &str) -> Result<(), SinkError> {
        use std::sync::atomic::Ordering;
        self.attempts.fetch_add(1, Ordering::SeqCst);
        self.offered
            .lock()
            .expect("no code panics while holding this lock")
            .push((destination, body.to_string()));
        let delay = self.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
        }
        if self.down.load(Ordering::SeqCst) {
            return Err(SinkError);
        }
        {
            let mut pending = self
                .fail_matching
                .lock()
                .expect("no code panics while holding this lock");
            if pending.as_deref().is_some_and(|text| body.contains(text)) {
                *pending = None;
                return Err(SinkError);
            }
        }
        if matches!(destination, Destination::Usage | Destination::UsagePriority)
            && self
                .fail_next_usage
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
        {
            return Err(SinkError);
        }
        let left = self.fail_next.load(Ordering::SeqCst);
        if left > 0 {
            self.fail_next.store(left - 1, Ordering::SeqCst);
            return Err(SinkError);
        }
        self.sent
            .lock()
            .expect("no code panics while holding this lock")
            .push((destination, body.to_string()));
        Ok(())
    }
}

#[cfg(any(test, feature = "test-utils"))]
#[async_trait]
impl UsageSink for MemorySink {
    async fn send_batch(
        &self,
        destination: Destination,
        bodies: &[Arc<str>],
    ) -> Vec<Result<(), SinkError>> {
        let mut results = Vec::with_capacity(bodies.len());
        for body in bodies {
            results.push(self.send_one(destination, body).await);
        }
        results
    }
}

#[cfg(any(test, feature = "test-utils"))]
#[async_trait]
impl SpillSink for MemorySink {
    async fn spill(&self, body: &str) -> Result<(), SinkError> {
        use std::sync::atomic::Ordering;
        let delay = self.spill_delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
        }
        if self.spill_down.load(Ordering::SeqCst)
            || self
                .spill_fail_next
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok()
        {
            return Err(SinkError);
        }
        self.spilled
            .lock()
            .expect("no code panics while holding this lock")
            .push(body.to_string());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_answer_counts_only_entries_listed_as_sent_and_not_also_as_failed() {
        let results = positions(4, ["0", "2", "3", "9", "x"].into_iter(), ["3"].into_iter());
        assert_eq!(
            results,
            vec![Ok(()), Err(SinkError), Ok(()), Err(SinkError)]
        );
    }
}
