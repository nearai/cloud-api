//! Groups usage messages into queue batches.
//!
//! The router hands every attempt to a small bounded queue. A few dispatcher tasks take
//! whatever is waiting (never longer than one await), send it in one batch call, and report
//! each message's own result back to the attempt that is waiting for it. There is no timer
//! and no linger: a lone message is a batch of one, and batches only grow while the queue
//! is busy.

use std::sync::Arc;

use tokio::sync::{mpsc, oneshot, Mutex};

use super::sink::{SinkError, UsageSink};
use crate::metrics::consts::{get_environment, TAG_ENVIRONMENT};
use crate::metrics::MetricsServiceTrait;

/// Most messages in one batch call (the queue's own limit).
pub(super) const SQS_BATCH_MAX_MESSAGES: usize = 10;
/// Most summed message bytes in one batch call (the queue's own limit).
pub(super) const SQS_BATCH_MAX_BYTES: usize = 262_144;
/// Messages that may wait for a dispatcher.
const QUEUE_CAPACITY: usize = 1024;
/// Batch calls that may be in flight at once.
const DISPATCHERS: usize = 4;

pub(super) const METRIC_BATCH_SIZE: &str = "cloud_api_usage_sqs_batch_size";

struct Item {
    body: Arc<str>,
    done: oneshot::Sender<bool>,
}

/// The queue in front of the dispatchers. Dispatchers end once every sender is gone and the
/// queue is empty.
pub(super) struct Batcher {
    queue: mpsc::Sender<Item>,
}

/// The queue has no dispatchers: they never started or have stopped.
#[derive(Debug)]
pub(super) struct Closed;

impl Batcher {
    /// Starts the dispatchers on the current runtime. Without one (a process that is not
    /// running a runtime yet) the queue starts closed and every attempt falls back to a
    /// direct send.
    pub(super) fn start(sink: Arc<dyn UsageSink>, metrics: Arc<dyn MetricsServiceTrait>) -> Self {
        let (queue, receiver) = mpsc::channel(QUEUE_CAPACITY);
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let receiver = Arc::new(Mutex::new(receiver));
            let environment_tag = format!("{TAG_ENVIRONMENT}:{}", get_environment());
            for _ in 0..DISPATCHERS {
                runtime.spawn(dispatch(
                    receiver.clone(),
                    sink.clone(),
                    metrics.clone(),
                    environment_tag.clone(),
                ));
            }
        }
        Self { queue }
    }

    /// Puts `body` in line. The receiver yields whether the message was accepted by the
    /// queue; it yields `false` when the batch failed or its dispatcher went away.
    pub(super) async fn enqueue(&self, body: Arc<str>) -> Result<oneshot::Receiver<bool>, Closed> {
        let (done, result) = oneshot::channel();
        self.queue
            .send(Item { body, done })
            .await
            .map_err(|_| Closed)?;
        Ok(result)
    }

    /// One attempt: in line, then sent in a batch. `Ok(sent)`, or `Err(Closed)` when the
    /// caller should send directly.
    pub(super) async fn submit(&self, body: Arc<str>) -> Result<bool, Closed> {
        let result = self.enqueue(body).await?;
        // A dropped sender means the dispatcher died with the message.
        Ok(result.await.unwrap_or(false))
    }
}

async fn dispatch(
    receiver: Arc<Mutex<mpsc::Receiver<Item>>>,
    sink: Arc<dyn UsageSink>,
    metrics: Arc<dyn MetricsServiceTrait>,
    environment_tag: String,
) {
    // The message that did not fit the previous batch starts the next one.
    let mut carry: Option<Item> = None;
    loop {
        let mut batch: Vec<Item> = Vec::with_capacity(SQS_BATCH_MAX_MESSAGES);
        let mut bytes = 0usize;
        {
            // A carried message is ready to go, so it never waits behind a dispatcher that
            // is idle inside `recv`; it only tops its batch up if the queue is free.
            let (first, mut queue) = match carry.take() {
                Some(item) => (item, receiver.try_lock().ok()),
                None => {
                    let mut queue = receiver.lock().await;
                    match queue.recv().await {
                        Some(item) => (item, Some(queue)),
                        None => return,
                    }
                }
            };
            bytes += first.body.len();
            batch.push(first);
            while let Some(queue) = queue.as_mut() {
                if batch.len() >= SQS_BATCH_MAX_MESSAGES {
                    break;
                }
                match queue.try_recv() {
                    Ok(item) if bytes + item.body.len() <= SQS_BATCH_MAX_BYTES => {
                        bytes += item.body.len();
                        batch.push(item);
                    }
                    Ok(item) => {
                        carry = Some(item);
                        break;
                    }
                    Err(_) => break,
                }
            }
        }
        metrics.record_histogram(
            METRIC_BATCH_SIZE,
            batch.len() as f64,
            &[environment_tag.as_str()],
        );
        let bodies: Vec<Arc<str>> = batch.iter().map(|item| item.body.clone()).collect();
        let call = {
            let sink = sink.clone();
            tokio::spawn(async move { sink.send_batch(&bodies).await })
        };
        // A panicked call, or an answer that does not line up with the batch, fails every
        // message of the batch; each one is retried by its own attempt loop.
        let results = match call.await {
            Ok(results) if results.len() == batch.len() => results,
            _ => vec![Err(SinkError); batch.len()],
        };
        for (item, result) in batch.into_iter().zip(results) {
            // The attempt may have given up waiting; the message was still sent.
            let _ = item.done.send(result.is_ok());
        }
    }
}
