//! Groups records into topic batches.
//!
//! The router hands every attempt to a small bounded queue. A few collector tasks take
//! whatever is waiting for one topic (never longer than one await), and send it in one
//! `PublishBatch` call that
//! runs on its own task, so a slow call never stops the collectors from taking more work.
//! At most [`MAX_IN_FLIGHT_BATCHES`] calls run at once. Each message's own result goes back
//! to the attempt that is waiting for it. There is no timer and no linger: a lone message
//! is a batch of one, and batches only grow while the queue is busy.
//!
//! A message whose attempt has already given up is dropped when a collector reaches it:
//! that attempt failed and its publish retries with the same bytes.

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, oneshot, Mutex, Semaphore};

use super::sink::{Destination, SinkError, UsageSink, SEND_TIMEOUT};
use crate::metrics::consts::{get_environment, TAG_ENVIRONMENT};
use crate::metrics::MetricsServiceTrait;

/// Most messages in one batch call (the topic's own `PublishBatch` limit).
pub(super) const BATCH_MAX_MESSAGES: usize = 10;
/// Most summed message bytes in one batch call (the topic's own `PublishBatch` limit).
pub(super) const BATCH_MAX_BYTES: usize = 262_144;
/// Messages that may wait for a dispatcher.
pub(super) const QUEUE_CAPACITY: usize = 1024;
/// Tasks that collect batches. Collecting is cheap (no await beyond the queue), so a few
/// are enough to keep the in-flight limit full; more would only fight over the queue lock.
const COLLECTORS: usize = 4;
/// Batch calls that may be in flight at once.
pub(super) const MAX_IN_FLIGHT_BATCHES: usize = 64;
/// Longest a batch call may run before every message in it counts as failed. A little
/// above the sink's own limit, so the sink's error normally arrives first.
const BATCH_CALL_TIMEOUT: Duration = Duration::from_secs(SEND_TIMEOUT.as_secs() + 1);

pub(super) const METRIC_BATCH_SIZE: &str = "cloud_api_usage_sqs_batch_size";
/// Messages dropped unsent because their attempt had already given up.
pub(super) const METRIC_BATCH_ABANDONED: &str = "cloud_api_usage_sqs_batch_abandoned";

struct Shared {
    sink: Arc<dyn UsageSink>,
    metrics: Arc<dyn MetricsServiceTrait>,
    environment_tag: String,
    in_flight: Arc<Semaphore>,
}

impl Shared {
    /// Whether `item` should go out. A message whose attempt is gone is dropped and counted.
    fn is_live(&self, item: &Item) -> bool {
        let live = !item.done.is_closed();
        if !live {
            self.metrics
                .record_count(METRIC_BATCH_ABANDONED, 1, &[self.environment_tag.as_str()]);
        }
        live
    }
}

struct Item {
    destination: Destination,
    body: Arc<str>,
    done: oneshot::Sender<bool>,
}

/// The queue in front of the collectors. Collectors end once every sender is gone and the
/// queue is empty.
pub(super) struct Batcher {
    queue: mpsc::Sender<Item>,
}

/// The queue has no collectors: they never started or have stopped.
#[derive(Debug)]
pub(super) struct Closed;

impl Batcher {
    /// Starts the collectors on the current runtime. Without one (a process that is not
    /// running a runtime yet) the queue starts closed and every attempt falls back to a
    /// direct send.
    pub(super) fn start(sink: Arc<dyn UsageSink>, metrics: Arc<dyn MetricsServiceTrait>) -> Self {
        let (queue, receiver) = mpsc::channel(QUEUE_CAPACITY);
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            let receiver = Arc::new(Mutex::new(receiver));
            let environment_tag = format!("{TAG_ENVIRONMENT}:{}", get_environment());
            let shared = Arc::new(Shared {
                sink,
                metrics,
                environment_tag,
                in_flight: Arc::new(Semaphore::new(MAX_IN_FLIGHT_BATCHES)),
            });
            for _ in 0..COLLECTORS {
                runtime.spawn(collect(receiver.clone(), shared.clone()));
            }
        }
        Self { queue }
    }

    /// Puts `body` in line for `destination`. The receiver yields whether the topic accepted
    /// the message; it yields `false` when the batch failed or its task went away.
    pub(super) async fn enqueue(
        &self,
        destination: Destination,
        body: Arc<str>,
    ) -> Result<oneshot::Receiver<bool>, Closed> {
        let (done, result) = oneshot::channel();
        self.queue
            .send(Item {
                destination,
                body,
                done,
            })
            .await
            .map_err(|_| Closed)?;
        Ok(result)
    }

    /// One attempt: in line, then sent in a batch. `Ok(sent)`, or `Err(Closed)` when the
    /// caller should send directly.
    pub(super) async fn submit(
        &self,
        destination: Destination,
        body: Arc<str>,
    ) -> Result<bool, Closed> {
        let result = self.enqueue(destination, body).await?;
        // A dropped sender means the message was dropped unsent or its task died.
        Ok(result.await.unwrap_or(false))
    }
}

async fn collect(receiver: Arc<Mutex<mpsc::Receiver<Item>>>, shared: Arc<Shared>) {
    // The message that did not fit the previous batch (by size or topic) starts the next one.
    let mut carry: Option<Item> = None;
    loop {
        let mut batch: Vec<Item> = Vec::with_capacity(BATCH_MAX_MESSAGES);
        let mut bytes = 0usize;
        {
            // A carried message is ready to go, so it never waits behind a collector that
            // is idle inside `recv`; it only tops its batch up if the queue is free.
            let carried = carry.take().filter(|item| shared.is_live(item));
            let (first, mut queue) = match carried {
                Some(item) => (item, receiver.try_lock().ok()),
                None => {
                    let mut queue = receiver.lock().await;
                    let first = loop {
                        match queue.recv().await {
                            Some(item) if shared.is_live(&item) => break item,
                            Some(_) => {}
                            None => return,
                        }
                    };
                    (first, Some(queue))
                }
            };
            let destination = first.destination;
            bytes += first.body.len();
            batch.push(first);
            while let Some(queue) = queue.as_mut() {
                if batch.len() >= BATCH_MAX_MESSAGES {
                    break;
                }
                match queue.try_recv() {
                    Ok(item) if !shared.is_live(&item) => {}
                    Ok(item)
                        if item.destination == destination
                            && bytes + item.body.len() <= BATCH_MAX_BYTES =>
                    {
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
        // Waiting for a free slot is the only back-pressure on the collectors.
        let Ok(permit) = shared.in_flight.clone().acquire_owned().await else {
            return;
        };
        // Attempts may have given up while this batch waited for a slot.
        batch.retain(|item| shared.is_live(item));
        if batch.is_empty() {
            continue;
        }
        shared.metrics.record_histogram(
            METRIC_BATCH_SIZE,
            batch.len() as f64,
            &[shared.environment_tag.as_str()],
        );
        tokio::spawn(send_batch(shared.sink.clone(), batch, permit));
    }
}

/// Sends one batch and reports each message's result. Holds its in-flight slot until done.
async fn send_batch(
    sink: Arc<dyn UsageSink>,
    batch: Vec<Item>,
    _permit: tokio::sync::OwnedSemaphorePermit,
) {
    let Some(destination) = batch.first().map(|item| item.destination) else {
        return;
    };
    let bodies: Vec<Arc<str>> = batch.iter().map(|item| item.body.clone()).collect();
    // The call runs on its own task, so a panic in it fails this batch only.
    let mut call = tokio::spawn(async move { sink.send_batch(destination, &bodies).await });
    // A panicked or hung call, or an answer that does not line up with the batch, fails
    // every message of the batch; each one is retried by its own attempt loop.
    let results = match tokio::time::timeout(BATCH_CALL_TIMEOUT, &mut call).await {
        Ok(Ok(results)) if results.len() == batch.len() => results,
        Ok(_) => vec![Err(SinkError); batch.len()],
        Err(_) => {
            call.abort();
            vec![Err(SinkError); batch.len()]
        }
    };
    for (item, result) in batch.into_iter().zip(results) {
        // The attempt may have given up waiting; the message was still sent.
        let _ = item.done.send(result.is_ok());
    }
}
