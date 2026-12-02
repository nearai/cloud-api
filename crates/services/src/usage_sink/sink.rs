//! Where a usage message is sent.

use async_trait::async_trait;

/// Longest one send may take, so a stalled queue cannot hold a request open.
const SEND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("usage sink unavailable")]
pub struct SinkError;

#[async_trait]
pub trait UsageSink: Send + Sync {
    async fn send(&self, body: &str) -> Result<(), SinkError>;
}

/// Sends to an SQS queue. The queue URL is never logged.
pub struct SqsSink {
    client: aws_sdk_sqs::Client,
    queue_url: String,
}

impl SqsSink {
    /// One SDK attempt per send (the caller retries by count) and a bound on each send.
    pub async fn connect(queue_url: &str) -> Self {
        let config = aws_config::defaults(aws_config::BehaviorVersion::latest())
            .retry_config(aws_config::retry::RetryConfig::standard().with_max_attempts(1))
            .timeout_config(
                aws_config::timeout::TimeoutConfig::builder()
                    .operation_timeout(SEND_TIMEOUT)
                    .build(),
            )
            .load()
            .await;
        Self {
            client: aws_sdk_sqs::Client::new(&config),
            queue_url: queue_url.to_string(),
        }
    }
}

#[async_trait]
impl UsageSink for SqsSink {
    async fn send(&self, body: &str) -> Result<(), SinkError> {
        self.client
            .send_message()
            .queue_url(&self.queue_url)
            .message_body(body)
            .send()
            .await
            .map(|_| ())
            .map_err(|_| SinkError)
    }
}

/// In-memory sink for tests: fails the first `fail_next` sends.
#[derive(Default)]
pub struct MemorySink {
    pub sent: std::sync::Mutex<Vec<String>>,
    pub fail_next: std::sync::atomic::AtomicU64,
    /// Sends attempted, failed ones included.
    pub attempts: std::sync::atomic::AtomicU64,
    /// Every message offered, failed attempts included.
    pub offered: std::sync::Mutex<Vec<String>>,
    /// When set, a send waits for this many milliseconds before it is recorded.
    pub delay_ms: std::sync::atomic::AtomicU64,
}

impl MemorySink {
    pub fn sent(&self) -> Vec<String> {
        self.sent.lock().unwrap().clone()
    }
}

#[async_trait]
impl UsageSink for MemorySink {
    async fn send(&self, body: &str) -> Result<(), SinkError> {
        use std::sync::atomic::Ordering;
        self.attempts.fetch_add(1, Ordering::SeqCst);
        self.offered.lock().unwrap().push(body.to_string());
        let delay = self.delay_ms.load(Ordering::SeqCst);
        if delay > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(delay)).await;
        }
        let left = self.fail_next.load(Ordering::SeqCst);
        if left > 0 {
            self.fail_next.store(left - 1, Ordering::SeqCst);
            return Err(SinkError);
        }
        self.sent.lock().unwrap().push(body.to_string());
        Ok(())
    }
}
