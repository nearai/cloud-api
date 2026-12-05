//! Batching of usage messages, against fake sinks that are gated by semaphores instead of
//! timers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tokio::sync::Semaphore;

use super::batch::{
    Batcher, BATCH_MAX_BYTES, BATCH_MAX_MESSAGES, MAX_IN_FLIGHT_BATCHES, METRIC_BATCH_ABANDONED,
    METRIC_BATCH_SIZE, QUEUE_CAPACITY,
};
use super::test_support::test_config;
use super::*;
use crate::metrics::capturing::{CapturingMetricsService, MetricValue};

/// A sink that records every batch call. Behavior is keyed by message content so it does
/// not depend on which dispatcher runs first.
struct FakeSink {
    batches: Mutex<Vec<Vec<String>>>,
    /// The destination of each batch call, in call order.
    destinations: Mutex<Vec<Destination>>,
    /// One permit is added when a batch call starts.
    entered: Semaphore,
    /// A batch call takes a permit before it answers.
    gate: Semaphore,
    /// One permit is added when a batch call has answered.
    finished: Semaphore,
    /// Messages that fail this many more times when they appear in a batch.
    fail_message: Mutex<HashMap<String, u32>>,
    /// Messages whose batch panics this many more times.
    panic_message: Mutex<HashMap<String, u32>>,
    /// Batch calls that fail as a whole.
    fail_calls: AtomicU32,
    /// Batch calls that never answer.
    hang_calls: AtomicU32,
    /// Batch calls running now, and the most that ever ran at once.
    running: AtomicUsize,
    most_running: AtomicUsize,
}

/// Counts a batch call as running until the call ends or is dropped.
struct Running<'a>(&'a AtomicUsize);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl FakeSink {
    fn open() -> Arc<Self> {
        let sink = Self::gated();
        sink.gate.add_permits(1 << 20);
        sink
    }

    fn gated() -> Arc<Self> {
        Arc::new(Self {
            batches: Mutex::default(),
            destinations: Mutex::default(),
            entered: Semaphore::new(0),
            gate: Semaphore::new(0),
            finished: Semaphore::new(0),
            fail_message: Mutex::default(),
            panic_message: Mutex::default(),
            fail_calls: AtomicU32::new(0),
            hang_calls: AtomicU32::new(0),
            running: AtomicUsize::new(0),
            most_running: AtomicUsize::new(0),
        })
    }

    fn batches(&self) -> Vec<Vec<String>> {
        self.batches.lock().unwrap().clone()
    }

    fn times_sent(&self, body: &str) -> usize {
        self.batches()
            .iter()
            .flatten()
            .filter(|sent| *sent == body)
            .count()
    }

    async fn wait_entered(&self, calls: u32) {
        self.entered.acquire_many(calls).await.unwrap().forget();
    }
}

fn take_one(counter: &AtomicU32) -> bool {
    counter
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
        .is_ok()
}

fn take_for(map: &Mutex<HashMap<String, u32>>, body: &str) -> bool {
    let mut map = map.lock().unwrap();
    match map.get_mut(body) {
        Some(left) if *left > 0 => {
            *left -= 1;
            true
        }
        _ => false,
    }
}

#[async_trait]
impl UsageSink for FakeSink {
    async fn send_batch(
        &self,
        destination: Destination,
        bodies: &[Arc<str>],
    ) -> Vec<Result<(), SinkError>> {
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        let _running = Running(&self.running);
        self.most_running.fetch_max(now, Ordering::SeqCst);
        self.entered.add_permits(1);
        self.gate.acquire().await.unwrap().forget();
        if take_one(&self.hang_calls) {
            std::future::pending::<()>().await;
        }
        self.destinations.lock().unwrap().push(destination);
        self.batches
            .lock()
            .unwrap()
            .push(bodies.iter().map(|b| b.to_string()).collect());
        let panics = bodies.iter().any(|b| take_for(&self.panic_message, b));
        if panics {
            self.finished.add_permits(1);
            panic!("fake batch panic");
        }
        let whole = take_one(&self.fail_calls);
        let results = bodies
            .iter()
            .map(|b| {
                if whole || take_for(&self.fail_message, b) {
                    Err(SinkError)
                } else {
                    Ok(())
                }
            })
            .collect();
        self.finished.add_permits(1);
        results
    }
}

fn router_with(
    sink: Arc<FakeSink>,
    attempts: u32,
) -> (UsageSinkRouter, Arc<CapturingMetricsService>) {
    let metrics = Arc::new(CapturingMetricsService::new());
    let spill = Arc::new(MemorySink::default());
    let router = UsageSinkRouter::new(test_config(attempts), sink, spill, metrics.clone());
    (router, metrics)
}

/// A telemetry record with `body` as its bytes: published, never spilled.
fn built(body: &str) -> Built {
    Built {
        destination: Destination::Telemetry,
        body: Arc::from(body),
        request_id: uuid::Uuid::nil(),
        attempt: None,
        org_id: uuid::Uuid::nil(),
        usage: false,
        is_final: false,
    }
}

impl UsageSinkRouter {
    async fn publish_body(&self, body: &str, attempts: u32) -> Result<(), SinkError> {
        self.publish(&built(body), Some(attempts)).await
    }
}

/// Messages enqueued by [`parked_batcher`]: one per in-flight slot, plus one for each
/// collector, which then holds its message while it waits for a slot.
const PARKED: usize = MAX_IN_FLIGHT_BATCHES + 4;

/// Starts a batcher and fills every in-flight slot with a call stuck at the sink's gate,
/// then parks all four collectors on a slot. Whatever is enqueued next stays in the queue
/// until the gate opens.
async fn parked_batcher(
    sink: &Arc<FakeSink>,
) -> (
    Batcher,
    Vec<tokio::sync::oneshot::Receiver<bool>>,
    Arc<CapturingMetricsService>,
) {
    let metrics = Arc::new(CapturingMetricsService::new());
    let batcher = Batcher::start(sink.clone(), metrics.clone());
    let mut parked = Vec::new();
    for index in 0..PARKED {
        // One at a time, so every message is a call of its own.
        parked.push(
            batcher
                .enqueue(Destination::Usage, Arc::from(format!("parked-{index}")))
                .await
                .unwrap(),
        );
        if index < MAX_IN_FLIGHT_BATCHES {
            sink.wait_entered(1).await;
        } else {
            // This one only reaches a collector; let the collectors run.
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
        }
    }
    (batcher, parked, metrics)
}

fn sizes(batches: &[Vec<String>], keep: impl Fn(&str) -> bool) -> Vec<usize> {
    let mut sizes: Vec<usize> = batches
        .iter()
        .filter(|batch| batch.iter().all(|body| keep(body)))
        .map(Vec::len)
        .collect();
    sizes.sort_unstable();
    sizes
}

#[tokio::test]
async fn a_single_message_leaves_as_a_batch_of_one() {
    let sink = FakeSink::open();
    let (router, metrics) = router_with(sink.clone(), 5);
    router.publish_body("only", 5).await.unwrap();
    assert_eq!(sink.batches(), vec![vec!["only".to_string()]]);
    let sizes: Vec<(f64, Vec<String>)> = metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_BATCH_SIZE)
        .map(|m| match m.value {
            MetricValue::Histogram(v) => (v, m.tags),
            other => panic!("unexpected metric value {other:?}"),
        })
        .collect();
    assert_eq!(sizes.len(), 1);
    assert_eq!(sizes[0].0, 1.0);
    assert_eq!(sizes[0].1.len(), 1);
    assert!(sizes[0].1[0].starts_with("environment:"));
}

#[tokio::test]
async fn messages_that_queue_up_leave_in_batches_of_at_most_ten() {
    let sink = FakeSink::gated();
    let (batcher, mut results, _) = parked_batcher(&sink).await;
    for index in 0..25 {
        results.push(
            batcher
                .enqueue(Destination::Usage, Arc::from(format!("m{index}")))
                .await
                .unwrap(),
        );
    }
    sink.gate.add_permits(1 << 20);
    for result in results {
        assert!(result.await.unwrap());
    }
    let batches = sink.batches();
    assert_eq!(batches.iter().map(Vec::len).sum::<usize>(), PARKED + 25);
    assert!(batches.iter().all(|b| b.len() <= BATCH_MAX_MESSAGES));
    assert_eq!(sizes(&batches, |b| b.starts_with('m')), vec![5, 10, 10]);
    for index in 0..25 {
        assert_eq!(sink.times_sent(&format!("m{index}")), 1);
    }
}

#[tokio::test]
async fn batches_stay_within_the_byte_limit() {
    let sink = FakeSink::gated();
    let (batcher, mut results, _) = parked_batcher(&sink).await;
    let big = |c: char| -> Arc<str> { Arc::from(c.to_string().repeat(100_000)) };
    for c in ['a', 'b', 'c', 'd', 'e'] {
        results.push(batcher.enqueue(Destination::Usage, big(c)).await.unwrap());
    }
    sink.gate.add_permits(1 << 20);
    for result in results {
        assert!(result.await.unwrap());
    }
    let batches = sink.batches();
    for batch in &batches {
        assert!(batch.iter().map(String::len).sum::<usize>() <= BATCH_MAX_BYTES);
    }
    assert_eq!(sizes(&batches, |b| b.len() == 100_000), vec![1, 2, 2]);
}

#[tokio::test]
async fn a_message_over_the_byte_limit_is_sent_alone() {
    let sink = FakeSink::gated();
    let (batcher, mut results, _) = parked_batcher(&sink).await;
    let huge: Arc<str> = Arc::from("h".repeat(BATCH_MAX_BYTES + 1));
    for body in [Arc::from("before"), huge, Arc::from("after")] {
        results.push(batcher.enqueue(Destination::Usage, body).await.unwrap());
    }
    sink.gate.add_permits(1 << 20);
    for result in results {
        assert!(result.await.unwrap());
    }
    let batches = sink.batches();
    let alone: Vec<_> = batches
        .iter()
        .filter(|b| b.iter().any(|body| body.len() > BATCH_MAX_BYTES))
        .collect();
    assert_eq!(alone.len(), 1);
    assert_eq!(alone[0].len(), 1);
    assert_eq!(sink.times_sent("before"), 1);
    assert_eq!(sink.times_sent("after"), 1);
}

#[tokio::test]
async fn only_the_failed_messages_are_retried_with_identical_bytes() {
    let sink = FakeSink::open();
    sink.fail_message.lock().unwrap().insert("b".into(), 1);
    let (router, _) = router_with(sink.clone(), 5);
    let (a, b, c) = futures::join!(
        router.publish_body("a", 5),
        router.publish_body("b", 5),
        router.publish_body("c", 5)
    );
    assert!(a.is_ok() && b.is_ok() && c.is_ok());
    assert_eq!(sink.times_sent("a"), 1);
    assert_eq!(sink.times_sent("b"), 2);
    assert_eq!(sink.times_sent("c"), 1);
}

#[tokio::test]
async fn a_failed_call_fails_every_entry_and_each_is_retried() {
    let sink = FakeSink::open();
    sink.fail_calls.store(1, Ordering::SeqCst);
    let (router, _) = router_with(sink.clone(), 5);
    let (a, b) = futures::join!(router.publish_body("a", 5), router.publish_body("b", 5));
    assert!(a.is_ok() && b.is_ok());
    assert_eq!(sink.times_sent("a"), 2);
    assert_eq!(sink.times_sent("b"), 2);
}

#[tokio::test(start_paused = true)]
async fn an_attempt_that_gets_no_answer_times_out_and_retries() {
    let sink = FakeSink::open();
    sink.hang_calls.store(1, Ordering::SeqCst);
    let (router, _) = router_with(sink.clone(), 5);
    router.publish_body("a", 5).await.unwrap();
    assert_eq!(sink.times_sent("a"), 1);
}

#[tokio::test(start_paused = true)]
async fn attempts_are_still_capped_by_count() {
    let sink = FakeSink::open();
    sink.fail_message.lock().unwrap().insert("a".into(), 100);
    let (router, _) = router_with(sink.clone(), 3);
    assert!(router.publish_body("a", u32::MAX).await.is_err());
    assert_eq!(sink.times_sent("a"), 3);
    assert!(router.publish_body("a", 1).await.is_err());
    assert_eq!(sink.times_sent("a"), 4);
}

#[tokio::test]
async fn a_panicking_batch_fails_its_entries_and_they_retry() {
    let sink = FakeSink::open();
    sink.panic_message.lock().unwrap().insert("boom".into(), 1);
    let (router, _) = router_with(sink.clone(), 5);
    let (a, b) = futures::join!(
        router.publish_body("boom", 5),
        router.publish_body("fine", 5)
    );
    assert!(a.is_ok() && b.is_ok());
    // The dispatcher survived the panic and keeps serving.
    router.publish_body("later", 5).await.unwrap();
    assert_eq!(sink.times_sent("later"), 1);
    assert!(sink.times_sent("boom") >= 1);
}

#[test]
fn with_no_dispatcher_an_attempt_is_sent_directly() {
    let sink = FakeSink::open();
    // Built outside any runtime: nothing could start the dispatchers.
    let (router, metrics) = router_with(sink.clone(), 5);
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    runtime.block_on(router.publish_body("direct", 5)).unwrap();
    // One call of its own, counted as a direct send.
    assert_eq!(sink.batches(), vec![vec!["direct".to_string()]]);
    assert_eq!(
        metrics
            .get_metrics()
            .iter()
            .filter(|m| m.name == METRIC_DIRECT_FALLBACK)
            .count(),
        1
    );
}

#[tokio::test]
async fn a_waiter_that_gave_up_does_not_stop_the_collectors() {
    let sink = FakeSink::gated();
    let batcher = Batcher::start(sink.clone(), Arc::new(CapturingMetricsService::new()));
    // The waiter leaves while the call is already in flight: the message still goes out.
    let orphan = batcher
        .enqueue(Destination::Usage, Arc::from("orphan"))
        .await
        .unwrap();
    sink.wait_entered(1).await;
    drop(orphan);
    sink.gate.add_permits(1 << 20);
    sink.finished.acquire().await.unwrap().forget();
    assert_eq!(sink.times_sent("orphan"), 1);
    assert!(batcher
        .submit(Destination::Usage, Arc::from("next"))
        .await
        .unwrap());
}

/// `detached::LIVE` is process-global, so this test is only sound under nextest (one process
/// per test); plain `cargo test` could make `join()` wait on other tests' tasks.
#[tokio::test]
async fn the_drain_flushes_everything_that_was_enqueued() {
    let sink = FakeSink::gated();
    let (router, _) = router_with(sink.clone(), 5);
    let router = Arc::new(router);
    let mut tasks = Vec::new();
    for index in 0..12 {
        let router = router.clone();
        tasks.push(tokio::spawn(crate::detached::track(async move {
            router.publish_body(&format!("flush-{index}"), 5).await
        })));
    }
    let mut drain = Box::pin(crate::detached::join());
    assert!(futures::poll!(drain.as_mut()).is_pending());
    sink.gate.add_permits(1 << 20);
    drain.await;
    for index in 0..12 {
        assert_eq!(sink.times_sent(&format!("flush-{index}")), 1);
    }
    for task in tasks {
        task.await.unwrap().unwrap();
    }
}

#[tokio::test]
async fn a_message_whose_waiter_left_before_dispatch_is_never_sent() {
    let sink = FakeSink::gated();
    let (batcher, parked, metrics) = parked_batcher(&sink).await;
    // Both wait in line behind the full set of in-flight calls.
    let orphan = batcher
        .enqueue(Destination::Usage, Arc::from("orphan"))
        .await
        .unwrap();
    let kept = batcher
        .enqueue(Destination::Usage, Arc::from("kept"))
        .await
        .unwrap();
    drop(orphan);
    sink.gate.add_permits(1 << 20);
    for result in parked {
        assert!(result.await.unwrap());
    }
    assert!(kept.await.unwrap());
    assert_eq!(sink.times_sent("orphan"), 0);
    assert_eq!(sink.times_sent("kept"), 1);
    let skipped: Vec<_> = metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_BATCH_ABANDONED)
        .collect();
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].tags.len(), 1);
    assert!(skipped[0].tags[0].starts_with("environment:"));
}

#[tokio::test]
async fn a_burst_runs_many_calls_at_once_up_to_the_cap_and_every_publish_succeeds() {
    let sink = FakeSink::gated();
    let (router, _) = router_with(sink.clone(), 5);
    let router = Arc::new(router);
    // More than four collectors times ten messages could carry in one round.
    let total = 1000;
    let mut tasks = Vec::new();
    for index in 0..total {
        let router = router.clone();
        tasks.push(tokio::spawn(async move {
            router.publish_body(&format!("burst-{index}"), 5).await
        }));
    }
    // Every slot fills while all calls are stuck: far more than the old four at a time.
    sink.wait_entered(MAX_IN_FLIGHT_BATCHES as u32).await;
    assert_eq!(sink.running.load(Ordering::SeqCst), MAX_IN_FLIGHT_BATCHES);
    sink.gate.add_permits(1 << 20);
    for task in tasks {
        task.await.unwrap().unwrap();
    }
    assert!(sink.most_running.load(Ordering::SeqCst) <= MAX_IN_FLIGHT_BATCHES);
    for index in 0..total {
        assert_eq!(sink.times_sent(&format!("burst-{index}")), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn hung_calls_time_out_and_free_their_slots() {
    let sink = FakeSink::open();
    sink.hang_calls
        .store(MAX_IN_FLIGHT_BATCHES as u32, Ordering::SeqCst);
    let batcher = Batcher::start(sink.clone(), Arc::new(CapturingMetricsService::new()));
    let mut hung = Vec::new();
    for index in 0..MAX_IN_FLIGHT_BATCHES {
        hung.push(
            batcher
                .enqueue(Destination::Usage, Arc::from(format!("hung-{index}")))
                .await
                .unwrap(),
        );
        sink.wait_entered(1).await;
    }
    // Every slot is held by a call that never answers. The outer timeout fails the
    // entries and frees the slots, so a later message still goes out.
    assert!(batcher
        .submit(Destination::Usage, Arc::from("later"))
        .await
        .unwrap());
    for result in hung {
        assert!(!result.await.unwrap());
    }
    assert_eq!(sink.times_sent("later"), 1);
    assert_eq!(sink.running.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_carried_message_does_not_wait_for_a_collector_idle_in_the_queue() {
    let sink = FakeSink::open();
    let batcher = Batcher::start(sink.clone(), Arc::new(CapturingMetricsService::new()));
    let big = |c: char| -> Arc<str> { Arc::from(c.to_string().repeat(100_000)) };
    // The third message does not fit with the first two, so its collector carries it while
    // another collector is already idle inside the queue and holds the receiver lock.
    let results = [
        batcher.enqueue(Destination::Usage, big('a')).await.unwrap(),
        batcher.enqueue(Destination::Usage, big('b')).await.unwrap(),
        batcher.enqueue(Destination::Usage, big('c')).await.unwrap(),
    ];
    for result in results {
        assert!(result.await.unwrap());
    }
    assert_eq!(sizes(&sink.batches(), |_| true), vec![1, 2]);
}

#[tokio::test]
async fn a_full_queue_holds_back_new_messages_until_calls_complete() {
    let sink = FakeSink::gated();
    let (batcher, mut results, _) = parked_batcher(&sink).await;
    for index in 0..QUEUE_CAPACITY {
        results.push(
            batcher
                .enqueue(Destination::Usage, Arc::from(format!("fill-{index}")))
                .await
                .unwrap(),
        );
    }
    let mut extra = Box::pin(batcher.enqueue(Destination::Usage, Arc::from("extra")));
    assert!(futures::poll!(extra.as_mut()).is_pending());
    sink.gate.add_permits(1 << 20);
    results.push(extra.await.unwrap());
    for result in results {
        assert!(result.await.unwrap());
    }
    assert_eq!(sink.times_sent("extra"), 1);
}

#[tokio::test]
async fn a_batch_carries_one_destination_only() {
    let sink = FakeSink::gated();
    let (batcher, parked, _) = parked_batcher(&sink).await;
    let mut waiting = Vec::new();
    for (index, destination) in [
        Destination::Usage,
        Destination::Telemetry,
        Destination::Usage,
        Destination::UsagePriority,
        Destination::Telemetry,
    ]
    .into_iter()
    .enumerate()
    {
        waiting.push(
            batcher
                .enqueue(
                    destination,
                    Arc::from(format!("{}-{index}", destination.label())),
                )
                .await
                .unwrap(),
        );
    }
    sink.gate.add_permits(1 << 20);
    for result in parked.into_iter().chain(waiting) {
        assert!(result.await.unwrap());
    }
    let batches = sink.batches();
    let destinations = sink.destinations.lock().unwrap().clone();
    for (batch, destination) in batches.iter().zip(destinations) {
        assert!(
            batch.iter().all(|body| body.starts_with("parked-")
                || body.starts_with(&format!("{}-", destination.label()))),
            "a batch mixed destinations: {batch:?}"
        );
    }
}
