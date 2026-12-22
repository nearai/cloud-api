//! A provider signature fetch that timed out or failed in transport is retried once in
//! the background, on a new connection to the backend that served the chat.
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use config::ExternalProvidersConfig;
use inference_providers::mock::{MockProvider, ScriptedFetch};
use tokio::sync::Semaphore;

use super::{
    chat_signature_lifecycle_tests::{lifecycle_service, owner, RecordingRepository},
    ports::AttestationServiceTrait,
    signature_recovery::SIGNATURE_RECOVERY_TIMEOUT,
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
    let pool = Arc::new(InferenceProviderPool::new(
        None,
        ExternalProvidersConfig::default(),
    ));
    let provider =
        Arc::new(MockProvider::new().with_signature_script(BACKEND_INDEX, pooled, recovery));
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

#[tokio::test(start_paused = true)]
async fn a_late_fetch_is_recovered_without_delaying_the_response() {
    use ScriptedFetch::*;
    let log = LogCapture::default();
    let _logging = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_writer(log.clone())
            .with_ansi(false)
            .finish(),
    );
    let t = setup(&[("ecdsa", Transport), ("ed25519", Stall)], &[]).await;
    let tracked = crate::detached::live();

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_err());
    assert!(
        elapsed < STREAM_SIGNATURE_STORE_TIMEOUT,
        "the response ends within today's bound"
    );
    assert!(t.stored_algos().is_empty());
    assert_eq!(t.released(), 0, "the recovery task owns the pin");
    // Shutdown waits for tracked tasks; a pending recovery must not be one. The
    // counter is process-wide, so this holds when each test has its own process
    // (nextest).
    assert_eq!(crate::detached::live(), tracked);

    // The route releases the pin when the store fails; the task does not need it.
    t.service.release_chat_signature_pin(CHAT).await;

    settle(|| t.stored_algos().len() == 2 && t.outcomes().len() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:recovered".to_string()]);
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    assert!(t
        .repository
        .stored_rows()
        .iter()
        .all(|(stored_owner, chat_id, _)| *stored_owner == Some(owner()) && chat_id == CHAT));
    assert_eq!(
        t.repository.carried().last(),
        Some(&(
            Some("sk-caller".to_string()),
            Some(uuid::Uuid::from_u128(7))
        )),
        "the write carries the caller's key and the request id"
    );
    let mut fetches = t.provider.new_connection_fetches();
    fetches.sort();
    assert_eq!(
        fetches,
        vec![
            ("ecdsa".to_string(), BACKEND_INDEX),
            ("ed25519".to_string(), BACKEND_INDEX)
        ]
    );
    settle(|| t.released() == 2).await;

    let logs = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(
        logs.contains("timeout") && logs.contains("transport"),
        "{logs}"
    );
    assert!(!logs.contains(CHAT) && !logs.contains("synthetic") && !logs.contains("http"));
}

#[tokio::test(start_paused = true)]
async fn only_the_missing_algorithm_is_refetched() {
    use ScriptedFetch::*;
    let t = setup(
        &[("ed25519", Stall)],
        // A second fetch of the stored algorithm would fail the recovery.
        &[("ecdsa", Status)],
    )
    .await;

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(t.stored_algos(), vec!["ecdsa"], "stored at once");

    settle(|| t.outcomes().len() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:recovered".to_string()]);
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    assert_eq!(
        t.provider.new_connection_fetches(),
        vec![("ed25519".to_string(), BACKEND_INDEX)]
    );
}

#[tokio::test(start_paused = true)]
async fn a_definitive_http_error_is_not_retried() {
    use ScriptedFetch::*;
    let t = setup(&[("ecdsa", Status), ("ed25519", Status)], &[]).await;

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(t.released(), 1, "released as before");
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(t.provider.new_connection_fetches().is_empty());
    assert!(t.outcomes().is_empty());
    assert!(t.stored_algos().is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_stalled_fetch_does_not_discard_the_one_that_arrived() {
    use ScriptedFetch::*;
    let t = setup(
        &[("ecdsa", Stall), ("ed25519", Stall)],
        &[("ed25519", Stall)],
    )
    .await;

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    tokio::time::sleep(SIGNATURE_RECOVERY_TIMEOUT - Duration::from_secs(10)).await;
    assert_eq!(t.released(), 0, "still owned while the retry runs");
    assert!(t.outcomes().is_empty());

    settle(|| t.outcomes().len() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:failed".to_string()]);
    assert_eq!(t.stored_algos(), vec!["ecdsa"], "the fetched one is stored");
    settle(|| t.released() == 1).await;
}

#[test]
fn aborting_the_recovery_releases_the_pin() {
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
        assert_eq!(t.released(), 0, "the recovery task owns the pin");
        t
    });
    // Dropping the runtime cancels the pending task, as a shutdown does.
    drop(runtime);
    assert_eq!(t.released(), 1);
}

#[tokio::test(start_paused = true)]
async fn over_the_cap_the_pin_is_released_and_nothing_is_retried() {
    use ScriptedFetch::*;
    let mut t = setup(&[("ecdsa", Stall), ("ed25519", Stall)], &[]).await;
    t.service.signature_recovery = Arc::new(Semaphore::new(0));

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(t.released(), 1);
    assert_eq!(t.outcomes(), vec!["outcome:skipped".to_string()]);
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(t.provider.new_connection_fetches().is_empty());
}
