//! A provider signature fetch that timed out or failed in transport is retried once in
//! the background, on a new connection to the backend that served the chat.
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use config::ExternalProvidersConfig;
use inference_providers::{self as ip, mock::MockProvider, InferenceProvider};
use tokio::sync::Semaphore;

use super::{
    chat_signature_lifecycle_tests::{lifecycle_service, owner, RecordingRepository},
    ports::{AttestationRepository, AttestationServiceTrait},
    signature_recovery::{FetchFailure, SIGNATURE_RECOVERY_TIMEOUT},
    AttestationError, AttestationService, ChatSignature, SignatureOwner,
    STREAM_SIGNATURE_STORE_TIMEOUT,
};
use crate::{
    inference_provider_pool::InferenceProviderPool,
    metrics::{capturing::CapturingMetricsService, consts::*},
};

const CHAT: &str = "chatcmpl-recovery";
const BACKEND_INDEX: u64 = 3;

/// How one fetch ends.
#[derive(Clone, Copy)]
enum Fetch {
    Ok,
    Stall,
    Timeout,
    Status,
    Transport,
}

struct ScriptedProvider {
    inner: MockProvider,
    /// Outcome of the pooled fetch, per algorithm.
    first: HashMap<&'static str, Fetch>,
    /// Outcome of the fetch on a new connection, per algorithm.
    recovery: HashMap<&'static str, Fetch>,
    /// `(algorithm, backend index)` of every fetch on a new connection.
    new_connection_fetches: Mutex<Vec<(String, u64)>>,
}

impl ScriptedProvider {
    async fn run(
        &self,
        fetch: Fetch,
        chat_id: &str,
        algo: &str,
    ) -> Result<ip::ChatSignature, ip::CompletionError> {
        match fetch {
            Fetch::Ok => {
                self.inner
                    .get_signature(chat_id, Some(algo.to_string()))
                    .await
            }
            Fetch::Stall => std::future::pending().await,
            Fetch::Timeout => Err(ip::CompletionError::Timeout {
                operation: "signature fetch".into(),
                timeout_seconds: 1,
            }),
            Fetch::Status => Err(ip::CompletionError::HttpError {
                status_code: 500,
                message: "synthetic".into(),
                is_external: false,
            }),
            Fetch::Transport => Err(ip::CompletionError::CompletionError("synthetic".into())),
        }
    }

    fn fetches(&self) -> Vec<(String, u64)> {
        self.new_connection_fetches.lock().unwrap().clone()
    }
}

#[async_trait]
impl InferenceProvider for ScriptedProvider {
    async fn get_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<ip::ChatSignature, ip::CompletionError> {
        let algo = signing_algo.unwrap_or_default();
        self.run(self.first[algo.as_str()], chat_id, &algo).await
    }

    fn chat_signature_backend_index(&self, _chat_id: &str) -> Option<u64> {
        Some(BACKEND_INDEX)
    }

    async fn get_signature_on_new_connection(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
        backend_index: u64,
    ) -> Result<ip::ChatSignature, ip::CompletionError> {
        let algo = signing_algo.unwrap_or_default();
        self.new_connection_fetches
            .lock()
            .unwrap()
            .push((algo.clone(), backend_index));
        self.run(self.recovery[algo.as_str()], chat_id, &algo).await
    }

    fn unpin_chat_connection(&self, chat_id: &str) {
        self.inner.unpin_chat_connection(chat_id);
    }

    async fn models(&self) -> Result<ip::models::ModelsResponse, ip::models::ListModelsError> {
        self.inner.models().await
    }

    async fn chat_completion_stream(
        &self,
        params: ip::ChatCompletionParams,
        request_hash: String,
    ) -> Result<ip::StreamingResult, ip::CompletionError> {
        self.inner
            .chat_completion_stream(params, request_hash)
            .await
    }

    async fn chat_completion(
        &self,
        params: ip::ChatCompletionParams,
        request_hash: String,
    ) -> Result<ip::ChatCompletionResponseWithBytes, ip::CompletionError> {
        self.inner.chat_completion(params, request_hash).await
    }

    async fn text_completion_stream(
        &self,
        params: ip::CompletionParams,
    ) -> Result<ip::StreamingResult, ip::CompletionError> {
        self.inner.text_completion_stream(params).await
    }

    async fn image_generation(
        &self,
        params: ip::ImageGenerationParams,
        request_hash: String,
    ) -> Result<ip::ImageGenerationResponseWithBytes, ip::ImageGenerationError> {
        self.inner.image_generation(params, request_hash).await
    }

    async fn image_edit(
        &self,
        params: Arc<ip::ImageEditParams>,
        request_hash: String,
    ) -> Result<ip::ImageEditResponseWithBytes, ip::ImageEditError> {
        self.inner.image_edit(params, request_hash).await
    }

    async fn score(
        &self,
        params: ip::ScoreParams,
        request_hash: String,
    ) -> Result<ip::ScoreResponse, ip::ScoreError> {
        self.inner.score(params, request_hash).await
    }

    async fn rerank(
        &self,
        params: ip::RerankParams,
    ) -> Result<ip::RerankResponse, ip::RerankError> {
        self.inner.rerank(params).await
    }

    async fn embeddings_raw(
        &self,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, ip::EmbeddingError> {
        self.inner.embeddings_raw(body, extra).await
    }

    async fn privacy_classify_raw(
        &self,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, ip::PrivacyClassifyError> {
        self.inner.privacy_classify_raw(body, extra).await
    }

    async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, ip::models::AttestationError> {
        self.inner
            .get_attestation_report(
                model,
                signing_algo,
                nonce,
                signing_address,
                include_tls_fingerprint,
            )
            .await
    }

    async fn audio_transcription(
        &self,
        params: ip::AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<ip::AudioTranscriptionResponse, ip::AudioTranscriptionError> {
        self.inner.audio_transcription(params, request_hash).await
    }
}

/// The caller's key and the request id in scope at a write.
type Carried = (Option<String>, Option<uuid::Uuid>);

/// A repository that notes the caller's key and request id in scope at each write.
#[derive(Clone, Default)]
struct CarryingRepository {
    inner: RecordingRepository,
    carried: Arc<Mutex<Vec<Carried>>>,
}

#[async_trait]
impl AttestationRepository for CarryingRepository {
    async fn add_chat_signature(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signature: ChatSignature,
    ) -> Result<(), AttestationError> {
        self.inner
            .add_chat_signature(owner, chat_id, signature)
            .await
    }

    async fn add_chat_signatures(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signatures: Vec<ChatSignature>,
    ) -> Result<(), AttestationError> {
        self.carried.lock().unwrap().push((
            crate::caller_credential::current_caller_credential(),
            crate::request_id::current_request_id(),
        ));
        self.inner
            .add_chat_signatures(owner, chat_id, signatures)
            .await
    }

    async fn get_chat_signature(
        &self,
        chat_id: &str,
        signing_algo: &str,
    ) -> Result<ChatSignature, AttestationError> {
        self.inner.get_chat_signature(chat_id, signing_algo).await
    }
}

struct Setup {
    service: AttestationService,
    provider: Arc<ScriptedProvider>,
    metrics: Arc<CapturingMetricsService>,
    repository: CarryingRepository,
}

async fn setup(first: [(&'static str, Fetch); 2], recovery: [(&'static str, Fetch); 2]) -> Setup {
    let pool = Arc::new(InferenceProviderPool::new(
        None,
        ExternalProvidersConfig::default(),
    ));
    let provider = Arc::new(ScriptedProvider {
        inner: MockProvider::new(),
        first: first.into_iter().collect(),
        recovery: recovery.into_iter().collect(),
        new_connection_fetches: Mutex::new(Vec::new()),
    });
    pool.store_chat_id_mapping(CHAT.to_string(), provider.clone())
        .await;
    let repository = CarryingRepository::default();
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
        self.provider.inner.unpinned_chat_ids().len()
    }

    fn stored_algos(&self) -> Vec<String> {
        let mut algos: Vec<_> = self
            .repository
            .inner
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
    let log = LogCapture::default();
    let _logging = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_writer(log.clone())
            .with_ansi(false)
            .finish(),
    );
    let t = setup(
        [("ecdsa", Fetch::Transport), ("ed25519", Fetch::Stall)],
        [("ecdsa", Fetch::Ok), ("ed25519", Fetch::Ok)],
    )
    .await;

    let (result, elapsed) = t.end_of_response().await;
    assert!(result.is_err());
    assert!(
        elapsed < STREAM_SIGNATURE_STORE_TIMEOUT,
        "the response ends within today's bound"
    );
    assert!(t.stored_algos().is_empty());
    assert_eq!(t.released(), 0, "the recovery task owns the pin");

    // The route releases the pin when the store fails; the task does not need it.
    t.service.release_chat_signature_pin(CHAT).await;

    settle(|| t.stored_algos().len() == 2 && t.outcomes().len() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:recovered".to_string()]);
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    assert!(t
        .repository
        .inner
        .stored_rows()
        .iter()
        .all(|(stored_owner, chat_id, _)| *stored_owner == Some(owner()) && chat_id == CHAT));
    assert_eq!(
        t.repository.carried.lock().unwrap().clone(),
        vec![(
            Some("sk-caller".to_string()),
            Some(uuid::Uuid::from_u128(7))
        )],
        "the write carries the caller's key and the request id"
    );
    let mut fetches = t.provider.fetches();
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
    let t = setup(
        [("ecdsa", Fetch::Ok), ("ed25519", Fetch::Stall)],
        // A second fetch of the stored algorithm would fail the recovery.
        [("ecdsa", Fetch::Status), ("ed25519", Fetch::Ok)],
    )
    .await;

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(t.stored_algos(), vec!["ecdsa"], "stored at once");

    settle(|| t.outcomes().len() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:recovered".to_string()]);
    assert_eq!(t.stored_algos(), vec!["ecdsa", "ed25519"]);
    assert_eq!(
        t.provider.fetches(),
        vec![("ed25519".to_string(), BACKEND_INDEX)]
    );
}

#[tokio::test(start_paused = true)]
async fn a_definitive_http_error_is_not_retried() {
    let t = setup(
        [("ecdsa", Fetch::Status), ("ed25519", Fetch::Status)],
        [("ecdsa", Fetch::Ok), ("ed25519", Fetch::Ok)],
    )
    .await;

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(t.released(), 1, "released as before");
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(t.provider.fetches().is_empty());
    assert!(t.outcomes().is_empty());
    assert!(t.stored_algos().is_empty());
}

#[tokio::test(start_paused = true)]
async fn the_pin_is_released_when_the_retry_fails() {
    let t = setup(
        [("ecdsa", Fetch::Stall), ("ed25519", Fetch::Stall)],
        [("ecdsa", Fetch::Status), ("ed25519", Fetch::Timeout)],
    )
    .await;

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    settle(|| t.outcomes().len() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:failed".to_string()]);
    settle(|| t.released() == 1).await;
    assert!(t.stored_algos().is_empty());
}

#[tokio::test(start_paused = true)]
async fn the_pin_is_released_when_the_retry_runs_out_of_time() {
    let t = setup(
        [("ecdsa", Fetch::Stall), ("ed25519", Fetch::Stall)],
        [("ecdsa", Fetch::Stall), ("ed25519", Fetch::Stall)],
    )
    .await;

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    tokio::time::sleep(SIGNATURE_RECOVERY_TIMEOUT - Duration::from_secs(1)).await;
    assert_eq!(t.released(), 0, "still owned while the retry runs");
    assert!(t.outcomes().is_empty());

    settle(|| t.outcomes().len() == 1).await;
    assert_eq!(t.outcomes(), vec!["outcome:failed".to_string()]);
    settle(|| t.released() == 1).await;
}

#[tokio::test(start_paused = true)]
async fn over_the_cap_the_pin_is_released_and_nothing_is_retried() {
    let mut t = setup(
        [("ecdsa", Fetch::Stall), ("ed25519", Fetch::Stall)],
        [("ecdsa", Fetch::Ok), ("ed25519", Fetch::Ok)],
    )
    .await;
    t.service.signature_recovery = Arc::new(Semaphore::new(0));

    let (result, _) = t.end_of_response().await;
    assert!(result.is_err());
    assert_eq!(t.released(), 1);
    assert_eq!(t.outcomes(), vec!["outcome:skipped".to_string()]);
    tokio::time::sleep(Duration::from_secs(60)).await;
    assert!(t.provider.fetches().is_empty());
}

#[test]
fn timeout_transport_and_status_failures_have_distinct_kinds() {
    let timeout = FetchFailure::of(&ip::CompletionError::Timeout {
        operation: "x".into(),
        timeout_seconds: 1,
    });
    let transport = FetchFailure::of(&ip::CompletionError::CompletionError("x".into()));
    let status = FetchFailure::of(&ip::CompletionError::HttpError {
        status_code: 500,
        message: "x".into(),
        is_external: false,
    });
    let kinds = [timeout.kind(), transport.kind(), status.kind()];
    assert_eq!(kinds, ["timeout", "transport", "http_status"]);
    assert!(timeout.is_retryable() && transport.is_retryable() && !status.is_retryable());
}
