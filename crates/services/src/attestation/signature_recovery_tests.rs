//! A provider signature fetch that is late, timed out or failed in transport is retried
//! once, on a new connection to the backend that served the chat, while the response is
//! still open; the one task that fetches also stores.
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use config::ExternalProvidersConfig;
use inference_providers::mock::{MockProvider, ScriptedFetch};
use tokio::sync::Semaphore;

use super::{
    chat_signature_lifecycle_tests::{lifecycle_service, owner, RecordingRepository},
    chat_signatures::PROVIDER_SIGNATURE_FETCH_TIMEOUT,
    ports::AttestationServiceTrait,
    signature_recovery::{
        MAX_CONCURRENT_SIGNATURE_RECOVERIES, SIGNATURE_RECOVERY_TIMEOUT, SIGNATURE_RETRY_AFTER,
    },
    AttestationError, AttestationService, STREAM_SIGNATURE_STORE_TIMEOUT,
};
use crate::{
    inference_provider_pool::InferenceProviderPool,
    metrics::{capturing::CapturingMetricsService, consts::*},
};

const CHAT: &str = "chatcmpl-recovery";
const BACKEND_INDEX: u64 = 3;

type Script<'a> = &'a [(&'static str, ScriptedFetch)];

struct Setup {
    service: AttestationService,
    provider: Arc<MockProvider>,
    metrics: Arc<CapturingMetricsService>,
    repository: RecordingRepository,
}

/// `pooled` and `recovery` script the fetches on the pooled and on a new connection;
/// an algorithm that is not listed succeeds.
async fn setup(pooled: Script<'_>, recovery: Script<'_>) -> Setup {
    setup_on(Some(BACKEND_INDEX), pooled, recovery).await
}

async fn setup_on(index: Option<u64>, pooled: Script<'_>, recovery: Script<'_>) -> Setup {
    let pool = Arc::new(InferenceProviderPool::new(
        None,
        ExternalProvidersConfig::default(),
    ));
    let provider = Arc::new(MockProvider::new().with_signature_script(index, pooled, recovery));
    pool.store_chat_id_mapping(CHAT.to_string(), provider.clone())
        .await;
    let repository = RecordingRepository::default();
    let mut service = lifecycle_service(Arc::new(repository.clone()), pool);
    let metrics = Arc::new(CapturingMetricsService::new());
    service.metrics_service = metrics.clone();
    Setup {
        service,
        provider,
        metrics,
        repository,
    }
}

impl Setup {
    /// The stream-end store, as a request with a key and an id runs it.
    async fn end_of_response(&self) -> (Result<(), AttestationError>, Duration) {
        let started = tokio::time::Instant::now();
        let result = crate::caller_credential::with_carried(
            Some("sk-caller".to_string()),
            Some(uuid::Uuid::from_u128(7)),
            self.service
                .store_stream_chat_signature_from_provider(owner(), CHAT),
        )
        .await;
        (result, started.elapsed())
    }

    fn outcomes(&self) -> Vec<String> {
        self.metrics
            .get_metrics()
            .into_iter()
            .filter(|metric| metric.name == METRIC_SIGNATURE_RECOVERY)
            .flat_map(|metric| metric.tags)
            .filter(|tag| tag.starts_with(TAG_OUTCOME))
            .collect()
    }

    fn released(&self) -> usize {
        self.provider.unpinned_chat_ids().len()
    }

    fn stored_algos(&self) -> Vec<String> {
        let mut algos: Vec<_> = self
            .repository
            .stored()
            .into_iter()
            .map(|(_, signature)| signature.signing_algo)
            .collect();
        algos.sort();
        algos
    }
}

/// Waits, in virtual time, for `condition` to hold.
async fn settle(condition: impl Fn() -> bool) {
    for _ in 0..6000 {
        if condition() {
            return;
        }
        // sleep: paused clock; advances virtual time between checks.
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("condition not reached");
}

#[derive(Clone, Default)]
struct LogCapture(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogCapture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for LogCapture {
    type Writer = LogCapture;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

const SECOND: Duration = Duration::from_secs(1);

#[tokio::test(start_paused = true)]
async fn a_stalled_first_fetch_is_recovered_before_the_response_ends() {
    use ScriptedFetch::*;
    let t = setup(&[("ed25519", Stall)], &[]).await;
    let tracked = crate::detached::live();

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_ok());
    assert_eq!(
        elapsed, SIGNATURE_RETRY_AFTER,
        "stored when the retry answers"
    );
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    assert_eq!(t.repository.batch_sizes(), vec![2], "one write");
    assert_eq!(
        t.provider.new_connection_fetches(),
        vec![("ed25519".to_string(), BACKEND_INDEX)],
        "only the missing algorithm is fetched again"
    );
    settle(|| t.outcomes().len() == 1 && t.released() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:recovered".to_string()]);
    let recorded = t.metrics.get_metrics();
    assert!(recorded
        .iter()
        .any(|metric| metric.name == METRIC_SIGNATURE_RECOVERY_DURATION));
    // Shutdown waits for tracked tasks; the store task must not be one. The counter
    // is process-wide, so this holds when each test has its own process (nextest).
    assert_eq!(crate::detached::live(), tracked);
    assert_eq!(
        t.repository.carried().last(),
        Some(&(
            Some("sk-caller".to_string()),
            Some(uuid::Uuid::from_u128(7))
        )),
        "the write carries the caller's key and the request id"
    );
    assert_eq!(t.repository.directly(), vec![false]);
}

#[tokio::test(start_paused = true)]
async fn a_fast_first_fetch_is_not_retried() {
    let t = setup(&[], &[]).await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_ok());
    assert_eq!(elapsed, Duration::ZERO);
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    settle(|| t.released() == 1).await;
    // sleep: paused clock; runs out every retry timer so a late fetch would show.
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(t.provider.new_connection_fetches().is_empty());
    assert!(t.outcomes().is_empty());
    assert!(!t
        .metrics
        .get_metrics()
        .iter()
        .any(|metric| metric.name == METRIC_SIGNATURE_RECOVERY_DURATION));
}

#[tokio::test(start_paused = true)]
async fn a_first_fetch_answering_during_the_retry_is_stored_once() {
    use ScriptedFetch::*;
    // The retry is slower than the first fetch.
    let t = setup(&[("ecdsa", Delay(1500))], &[("ecdsa", Delay(10_000))]).await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_ok());
    assert_eq!(elapsed, Duration::from_millis(1500));
    settle(|| t.outcomes().len() == 1 && t.released() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:unneeded".to_string()]);
    // sleep: paused clock; runs out every retry timer so a late fetch would show.
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    assert_eq!(t.repository.batch_sizes(), vec![2], "stored once");
}

#[tokio::test(start_paused = true)]
async fn an_early_transport_failure_starts_the_retry_at_once() {
    use ScriptedFetch::*;
    let t = setup(&[("ecdsa", Transport), ("ed25519", Stall)], &[]).await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_ok());
    assert_eq!(elapsed, Duration::ZERO, "no wait for the delay");
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    settle(|| t.outcomes().len() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:recovered".to_string()]);
}

/// A first fetch that fails at the deadline while the retry still runs
/// leaves the retry alone.
#[tokio::test(start_paused = true)]
async fn a_retry_answering_after_the_deadline_is_still_stored() {
    use ScriptedFetch::*;
    let t = setup(&[("ecdsa", Stall)], &[("ecdsa", Delay(5000))]).await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(
        matches!(&result, Err(AttestationError::ProviderError(m)) if m.contains("Timed out")),
        "{result:?}"
    );
    assert_eq!(elapsed, PROVIDER_SIGNATURE_FETCH_TIMEOUT, "today's time");
    assert_eq!(t.stored_algos(), vec!["ed25519"], "stored at the report");
    assert_eq!(t.released(), 0, "the retry is still running");

    settle(|| t.outcomes().len() == 1 && t.released() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:recovered".to_string()]);
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    assert_eq!(t.repository.batch_sizes(), vec![1, 1]);
}

/// A stalled algorithm does not hold back one that arrived.
#[tokio::test(start_paused = true)]
async fn a_stalled_algorithm_does_not_hold_back_the_other() {
    use ScriptedFetch::*;
    let log = LogCapture::default();
    let _logging = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_writer(log.clone())
            .with_ansi(false)
            .finish(),
    );
    let t = setup(&[("ecdsa", Stall), ("ed25519", Stall)], &[("ecdsa", Stall)]).await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_err());
    assert!(elapsed < STREAM_SIGNATURE_STORE_TIMEOUT, "today's bound");
    assert_eq!(
        t.stored_algos(),
        vec!["ed25519"],
        "stored before the response ends"
    );
    assert_eq!(t.released(), 0, "the retry still runs for the other");

    settle(|| t.outcomes().len() == 1 && t.released() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:failed".to_string()]);
    assert_eq!(t.stored_algos(), vec!["ed25519"]);
    let logs = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(logs.contains("timeout"), "{logs}");
    assert!(!logs.contains(CHAT) && !logs.contains("synthetic") && !logs.contains("http"));
}

#[tokio::test(start_paused = true)]
async fn an_arrival_after_the_report_is_stored_at_once() {
    use ScriptedFetch::*;
    // The retry starts at 1 s and answers one algorithm at 5 s, never the other.
    let t = setup(
        &[("ecdsa", Stall), ("ed25519", Stall)],
        &[("ecdsa", Delay(4000)), ("ed25519", Stall)],
    )
    .await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(elapsed, PROVIDER_SIGNATURE_FETCH_TIMEOUT);
    assert!(t.stored_algos().is_empty());

    // sleep: paused clock; moves past the arrival of the late signature.
    tokio::time::sleep(SECOND + Duration::from_millis(10)).await;
    assert_eq!(t.stored_algos(), vec!["ecdsa"]);
    assert_eq!(t.released(), 0, "the retry still runs for the other");

    settle(|| t.outcomes().len() == 1 && t.released() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:failed".to_string()]);
    assert_eq!(t.repository.batch_sizes(), vec![1], "stored once");
}

#[tokio::test(start_paused = true)]
async fn a_dropped_caller_does_not_cancel_the_store() {
    use ScriptedFetch::*;
    // Dropped before the retry starts, and after it has.
    for (leaves_after, retry) in [
        (SECOND / 2, &[][..]),
        (2 * SECOND, &[("ecdsa", Delay(2500))][..]),
    ] {
        let t = setup(&[("ecdsa", Stall), ("ed25519", Stall)], retry).await;
        let timed_out = tokio::time::timeout(leaves_after, t.end_of_response()).await;
        assert!(timed_out.is_err(), "the caller left");
        settle(|| t.stored_algos().len() == 2 && t.released() == 1).await;
        settle(|| t.outcomes().len() == 1).await;
        assert_eq!(t.outcomes(), vec!["outcome:recovered".to_string()]);
    }
}

#[tokio::test(start_paused = true)]
async fn a_definitive_http_error_is_not_retried() {
    use ScriptedFetch::*;
    let t = setup(&[("ecdsa", Status), ("ed25519", Status)], &[]).await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(elapsed, Duration::ZERO);
    settle(|| t.released() == 1).await;
    // sleep: paused clock; runs out every retry timer so a late fetch would show.
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(t.provider.new_connection_fetches().is_empty());
    assert!(t.outcomes().is_empty());
    assert!(t.stored_algos().is_empty());
}

#[test]
fn aborting_the_store_task_releases_the_pin() {
    use ScriptedFetch::*;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .unwrap();
    let t = runtime.block_on(async {
        let t = setup(
            &[("ecdsa", Stall), ("ed25519", Stall)],
            &[("ecdsa", Stall), ("ed25519", Stall)],
        )
        .await;
        let (result, _) = t.end_of_response().await;
        assert!(result.is_err());
        assert_eq!(t.released(), 0, "the task owns the pin");
        t
    });
    // Dropping the runtime cancels the pending task, as a shutdown does.
    drop(runtime);
    assert_eq!(t.released(), 1);
}

#[tokio::test(start_paused = true)]
async fn over_the_cap_nothing_is_retried_and_the_result_is_todays() {
    use ScriptedFetch::*;
    let mut t = setup(&[("ecdsa", Stall), ("ed25519", Stall)], &[]).await;
    t.service.signature_recovery = Arc::new(Semaphore::new(0));

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(elapsed, PROVIDER_SIGNATURE_FETCH_TIMEOUT);
    settle(|| t.released() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:skipped".to_string()]);
    // sleep: paused clock; runs out every retry timer so a late fetch would show.
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(t.provider.new_connection_fetches().is_empty());
}

#[tokio::test(start_paused = true)]
async fn retries_at_once_are_capped() {
    use ScriptedFetch::*;
    let t = setup(&[("ecdsa", Stall)], &[("ecdsa", Delay(1000))]).await;
    let stores = MAX_CONCURRENT_SIGNATURE_RECOVERIES + 1;

    futures::future::join_all((0..stores).map(|_| t.end_of_response())).await;
    settle(|| t.outcomes().len() == stores).await;
    assert_eq!(MAX_CONCURRENT_SIGNATURE_RECOVERIES, 4);
    assert_eq!(t.provider.new_connection_fetches().len(), 4);
    let mut outcomes = t.outcomes();
    outcomes.sort();
    assert_eq!(
        outcomes,
        [vec!["outcome:recovered"; 4], vec!["outcome:skipped"]].concat()
    );
}

#[tokio::test(start_paused = true)]
async fn without_a_known_backend_nothing_is_retried() {
    use ScriptedFetch::*;
    let t = setup_on(None, &[("ecdsa", Stall)], &[]).await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(elapsed, PROVIDER_SIGNATURE_FETCH_TIMEOUT);
    assert_eq!(t.stored_algos(), vec!["ed25519"]);
    assert_eq!(t.outcomes(), vec!["outcome:no_backend".to_string()]);
    assert!(t.provider.new_connection_fetches().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_store_without_a_fetch_deadline_ends_within_the_retry_bound() {
    use ScriptedFetch::*;
    let t = setup(
        &[("ecdsa", Stall), ("ed25519", Stall)],
        &[("ecdsa", Stall), ("ed25519", Stall)],
    )
    .await;

    let started = tokio::time::Instant::now();
    let result = t
        .service
        .store_chat_signature_from_provider(owner(), CHAT)
        .await;
    assert!(result.is_err());
    assert_eq!(started.elapsed(), SIGNATURE_RECOVERY_TIMEOUT);
    settle(|| t.released() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:failed".to_string()]);
}

#[tokio::test(start_paused = true)]
async fn direct_storing_is_kept_by_the_task() {
    use ScriptedFetch::*;
    let t = setup(&[("ed25519", Stall)], &[]).await;

    let stored = crate::usage_sink::store_signatures_directly(t.end_of_response()).await;
    assert!(stored.0.is_ok());
    assert_eq!(t.repository.directly(), vec![true]);
}
