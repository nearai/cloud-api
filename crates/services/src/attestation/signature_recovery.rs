//! The provider signature fetches of one response, and their one retry.
//!
//! One task per store owns the routing pin and runs the first fetches. A first fetch
//! still unanswered after [`SIGNATURE_RETRY_AFTER`], or failed in timeout or transport,
//! starts one retry in the same loop: the algorithms without a signature are fetched
//! over one new verified connection to the backend that served the chat, each result
//! delivered as it arrives. The task is the only writer. When everything is settled or
//! the first fetches' deadline has passed it stores what has arrived in one call and
//! reports to the caller; each later arrival is stored at once. The response waits for
//! the report, so it can also wait for the retry of a fetch that failed early, up to
//! that deadline. The task does not hold the request's usage scope and is not tracked by
//! `detached`: shutdown does not wait for it, and dropping the caller does not cancel it.

use std::{sync::Arc, time::Duration};

use futures::{future::BoxFuture, stream::FuturesUnordered, StreamExt};
use inference_providers::{ChatSignature, CompletionError, InferenceProvider};
use tokio::{
    sync::{mpsc, oneshot, Semaphore},
    time::Instant,
};

use super::{
    chat_signatures::{provider_tee_signature, store_signatures},
    ports::AttestationRepository,
    AttestationError, AttestationService, SignatureOwner,
};
use crate::metrics::consts::{
    get_environment, METRIC_SIGNATURE_RECOVERY, METRIC_SIGNATURE_RECOVERY_DURATION,
    TAG_ENVIRONMENT, TAG_OUTCOME,
};

/// How long a first fetch may stay unanswered before the retry starts.
pub(super) const SIGNATURE_RETRY_AFTER: Duration = Duration::from_secs(1);

/// Total time the background retry may take, the signature write included.
pub(super) const SIGNATURE_RECOVERY_TIMEOUT: Duration = Duration::from_secs(30);

/// Reserve the final second of the retry for persisting fetched signatures, so a
/// stalled fetch cannot drop one that arrived.
pub(super) const SIGNATURE_RECOVERY_FETCH_TIMEOUT: Duration =
    SIGNATURE_RECOVERY_TIMEOUT.saturating_sub(Duration::from_secs(1));

/// Retries that may run at once; over it a late or failed fetch is not retried and
/// counts as `skipped`. They take no provider verification permit, so this is the
/// only bound on the work.
pub(super) const MAX_CONCURRENT_SIGNATURE_RECOVERIES: usize = 4;

pub(super) fn new_limit() -> Arc<Semaphore> {
    Arc::new(Semaphore::new(MAX_CONCURRENT_SIGNATURE_RECOVERIES))
}

/// Why a provider signature fetch failed. Only a timeout or a transport failure
/// is worth another attempt: any other failure is definitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FetchFailure {
    Timeout,
    Transport,
    HttpStatus,
    Other,
}

impl FetchFailure {
    pub(super) fn of(error: &CompletionError) -> Self {
        match error {
            CompletionError::Timeout { .. } => Self::Timeout,
            // Providers report a failed request (connection, TLS, stream) this way.
            CompletionError::CompletionError(_) => Self::Transport,
            CompletionError::HttpError { .. } => Self::HttpStatus,
            _ => Self::Other,
        }
    }

    /// A constant label for logs: the error text can carry URLs and ids.
    pub(super) fn kind(self) -> &'static str {
        match self {
            Self::Timeout => "timeout",
            Self::Transport => "transport",
            Self::HttpStatus => "http_status",
            Self::Other => "other",
        }
    }

    pub(super) fn is_retryable(self) -> bool {
        matches!(self, Self::Timeout | Self::Transport)
    }
}

/// Releases the routing pin of a chat when dropped, whichever way the task ends.
struct PinGuard {
    provider: Arc<dyn InferenceProvider + Send + Sync>,
    chat_id: String,
}

impl Drop for PinGuard {
    fn drop(&mut self) {
        self.provider.unpin_chat_connection(&self.chat_id);
    }
}

type FirstFetch = Result<ChatSignature, (FetchFailure, AttestationError)>;

/// One first fetch of `algo`, bounded by `deadline` when there is one.
async fn first_fetch(
    provider: &(dyn InferenceProvider + Send + Sync),
    chat_id: &str,
    algo: &'static str,
    deadline: Option<Instant>,
) -> (&'static str, FirstFetch) {
    let fetch = async {
        provider
            .get_signature(chat_id, Some(algo.to_string()))
            .await
            .map_err(|e| {
                (
                    FetchFailure::of(&e),
                    AttestationError::ProviderError(e.to_string()),
                )
            })
    };
    let result = match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, fetch)
            .await
            .unwrap_or_else(|_| {
                Err((
                    FetchFailure::Timeout,
                    AttestationError::ProviderError(format!(
                        "Timed out fetching chat signature for algorithm: {algo}"
                    )),
                ))
            }),
        None => fetch.await,
    };
    let result = result.and_then(|signature| {
        if signature.signing_algo.eq_ignore_ascii_case(algo) {
            return Ok(signature);
        }
        Err((
            FetchFailure::Other,
            AttestationError::ProviderError(
                "Signature algorithm differs from the requested algorithm".into(),
            ),
        ))
    });
    (algo, result)
}

/// What the caller learns when the task reports: the first error of an algorithm still
/// missing, and the result of the one write that carried what had arrived.
pub(super) struct Settled {
    pub fetch_error: Option<AttestationError>,
    pub stored: Result<(), AttestationError>,
}

/// One algorithm: what is held and which attempts are still running. Whether an
/// attempt runs is tracked here, never inferred from an error.
struct Slot {
    signature: Option<ChatSignature>,
    /// The first attempt's failure.
    error: Option<(FetchFailure, AttestationError)>,
    first_running: bool,
    retry_running: bool,
    from_retry: bool,
    stored: bool,
}

type Slots = [(&'static str, Slot)];

impl Slot {
    /// A first failure other than a timeout or transport one is not retried.
    fn is_final(&self) -> bool {
        matches!(&self.error, Some((failure, _)) if !failure.is_retryable())
    }

    /// A retry still to start covers every algorithm whose first failure is not final.
    fn needs_retry(&self) -> bool {
        self.signature.is_none() && !self.is_final()
    }

    /// Nothing more can arrive: a signature is held, or no attempt is running or will start.
    fn settled(&self, retry_may_start: bool) -> bool {
        self.signature.is_some()
            || !(self.first_running || self.retry_running || (retry_may_start && !self.is_final()))
    }
}

fn slot<'a>(slots: &'a mut Slots, algo: &str) -> Option<&'a mut Slot> {
    slots.iter_mut().find(|(a, _)| *a == algo).map(|(_, s)| s)
}

fn first_result(slots: &mut Slots, algo: &str, result: FirstFetch) {
    let Some(slot) = slot(slots, algo) else {
        return;
    };
    slot.first_running = false;
    match result {
        Ok(signature) => {
            slot.signature.get_or_insert(signature);
        }
        Err(error) => slot.error = Some(error),
    }
}

fn retry_result(slots: &mut Slots, algo: &str, result: Result<ChatSignature, CompletionError>) {
    let Some(slot) = slot(slots, algo) else {
        return;
    };
    slot.retry_running = false;
    let kind = match result {
        Ok(signature) if signature.signing_algo.eq_ignore_ascii_case(algo) => {
            if slot.signature.is_none() {
                slot.signature = Some(signature);
                slot.from_retry = true;
            }
            return;
        }
        Ok(_) => FetchFailure::Other,
        Err(error) => FetchFailure::of(&error),
    };
    if slot.signature.is_none() {
        tracing::error!(
            signing_algo = algo,
            error_kind = kind.kind(),
            "Signature recovery fetch failed"
        );
    }
}

/// Logs the algorithms still missing and returns the first one's error.
fn missing_error(slots: &Slots) -> Option<AttestationError> {
    let mut first = None;
    for (algo, slot) in slots.iter().filter(|(_, s)| s.signature.is_none()) {
        let (failure, error) = slot.error.clone().unwrap_or_else(|| {
            (
                FetchFailure::Timeout,
                AttestationError::ProviderError(format!(
                    "Timed out fetching chat signature for algorithm: {algo}"
                )),
            )
        });
        tracing::error!(
            signing_algo = algo,
            error_kind = failure.kind(),
            "Failed to get chat signature from provider"
        );
        first.get_or_insert(error);
    }
    first
}

struct Writer {
    repository: Arc<dyn AttestationRepository + Send + Sync>,
    owner: SignatureOwner,
    chat_id: String,
    ok: bool,
}

impl Writer {
    /// Stores what has arrived and not been stored, in one call.
    async fn store(&mut self, slots: &mut Slots) -> Result<(), AttestationError> {
        let mut signatures = Vec::new();
        for (_, slot) in slots.iter_mut().filter(|(_, s)| !s.stored) {
            if let Some(signature) = &slot.signature {
                slot.stored = true;
                signatures.push(provider_tee_signature(signature.clone()));
            }
        }
        let result =
            store_signatures(&self.repository, self.owner, &self.chat_id, signatures).await;
        self.ok &= result.is_ok();
        result
    }

    async fn report(&mut self, slots: &mut Slots, tx: oneshot::Sender<Settled>) {
        let fetch_error = missing_error(slots);
        let stored = self.store(slots).await;
        // The caller may have left; the task goes on.
        let _ = tx.send(Settled {
            fetch_error,
            stored,
        });
    }
}

impl AttestationService {
    /// Start the task that fetches and stores the signatures of `chat_id`. It owns the
    /// routing pin from here on; the receiver yields the report. `retry_index` is the
    /// backend that holds the signatures, when the provider knows it; without it nothing
    /// is retried.
    #[expect(
        clippy::too_many_lines,
        reason = "mostly the spawned store task, which owns the captured request state"
    )]
    pub(super) fn spawn_signature_store(
        &self,
        provider: Arc<dyn InferenceProvider + Send + Sync>,
        owner: SignatureOwner,
        chat_id: String,
        retry_index: Option<u64>,
        deadline: Option<Instant>,
    ) -> oneshot::Receiver<Settled> {
        let (report, rx) = oneshot::channel();
        let (limit, metrics) = (
            self.signature_recovery.clone(),
            self.metrics_service.clone(),
        );
        let mut writer = Writer {
            repository: self.repository.clone(),
            owner,
            chat_id: chat_id.clone(),
            ok: true,
        };
        // What the signature write needs: the caller's key and the request's id.
        let credential = crate::caller_credential::current_caller_credential();
        let request_id = crate::request_id::current_request_id();
        let stores_directly = crate::usage_sink::stores_directly();
        // Taken before the task first runs: releasing the pin clears what they read.
        let algorithms = provider.chat_signature_algorithms(&chat_id);
        let pin = PinGuard {
            provider: provider.clone(),
            chat_id: chat_id.clone(),
        };
        let task = async move {
            let _pin = pin;
            let env_tag = format!("{TAG_ENVIRONMENT}:{}", get_environment());
            let started = Instant::now();
            let mut slots: Vec<(&'static str, Slot)> = algorithms
                .iter()
                .map(|algo| {
                    let slot = Slot {
                        signature: None,
                        error: None,
                        first_running: true,
                        retry_running: false,
                        from_retry: false,
                        stored: false,
                    };
                    (*algo, slot)
                })
                .collect();
            let mut firsts: FuturesUnordered<_> = algorithms
                .iter()
                .map(|algo| first_fetch(provider.as_ref(), &chat_id, algo, deadline))
                .collect();
            let (retry_tx, mut retry_rx) = mpsc::unbounded_channel();
            let (mut retry_tx, mut retry_may_start) = (Some(retry_tx), true);
            let mut retry: BoxFuture<'static, ()> = Box::pin(std::future::pending());
            let (mut retry_live, mut retried_at, mut permit) = (false, None, None);
            // The first fetches end by their own deadline; without one, the task is bounded.
            let mut end = deadline.unwrap_or(started) + SIGNATURE_RECOVERY_TIMEOUT;
            let retry_timer = tokio::time::sleep(SIGNATURE_RETRY_AFTER);
            let hard = tokio::time::sleep_until(end);
            let report_at = tokio::time::sleep_until(deadline.unwrap_or(end));
            tokio::pin!(retry_timer, hard, report_at);
            let mut report = Some(report);
            loop {
                let failed = slots
                    .iter()
                    .any(|(_, s)| !s.first_running && s.needs_retry());
                if retry_may_start && (failed || retry_timer.is_elapsed()) {
                    retry_may_start = false;
                    let missing: Vec<&'static str> = slots
                        .iter()
                        .filter(|(_, s)| s.needs_retry())
                        .map(|(algo, _)| *algo)
                        .collect();
                    if !missing.is_empty() {
                        let start = match retry_index {
                            None => Err("no_backend"),
                            Some(index) => match limit.clone().try_acquire_owned() {
                                Ok(held) => Ok((index, held)),
                                Err(_) => Err("skipped"),
                            },
                        };
                        match start {
                            Err(outcome) => count_outcome(metrics.as_ref(), &env_tag, outcome),
                            Ok((index, held)) => {
                                permit = Some(held);
                                let now = Instant::now();
                                (retried_at, end) = (Some(now), now + SIGNATURE_RECOVERY_TIMEOUT);
                                hard.as_mut().reset(end);
                                for (algo, slot) in &mut slots {
                                    slot.retry_running = missing.contains(algo);
                                }
                                let (provider, chat_id) = (provider.clone(), chat_id.clone());
                                let results = retry_tx.take().expect("one retry");
                                retry = Box::pin(async move {
                                    provider
                                        .get_signatures_on_new_connection(
                                            &chat_id,
                                            &missing,
                                            index,
                                            now + SIGNATURE_RECOVERY_FETCH_TIMEOUT,
                                            results,
                                        )
                                        .await
                                });
                                retry_live = true;
                            }
                        }
                    }
                }
                // The caller has its report: an arrival does not wait for the others.
                if report.is_none() {
                    let _ = writer.store(&mut slots).await;
                }
                if slots.iter().all(|(_, s)| s.settled(retry_may_start)) {
                    break;
                }
                tokio::select! {
                    biased;
                    Some((algo, result)) = firsts.next() => first_result(&mut slots, algo, result),
                    Some((algo, result)) = retry_rx.recv() => retry_result(&mut slots, algo, result),
                    _ = &mut retry, if retry_live => {
                        retry_live = false;
                        while let Ok((algo, result)) = retry_rx.try_recv() {
                            retry_result(&mut slots, algo, result);
                        }
                        slots.iter_mut().for_each(|(_, s)| s.retry_running = false);
                    }
                    _ = &mut retry_timer, if retry_may_start => {}
                    _ = &mut report_at, if report.is_some() => {
                        if let Some(tx) = report.take() {
                            writer.report(&mut slots, tx).await;
                        }
                    }
                    _ = &mut hard => break,
                }
            }
            if let Some(tx) = report.take() {
                writer.report(&mut slots, tx).await;
            }
            // A retry that was started ends in one outcome.
            if let Some(retried_at) = retried_at {
                let used_retry = slots.iter().any(|(_, s)| s.from_retry);
                let outcome = if slots.iter().any(|(_, s)| s.signature.is_none()) {
                    "failed"
                } else if !used_retry {
                    "unneeded"
                } else if writer.ok {
                    "recovered"
                } else {
                    "failed"
                };
                if outcome == "recovered" {
                    metrics.record_latency(
                        METRIC_SIGNATURE_RECOVERY_DURATION,
                        retried_at.elapsed(),
                        &[&env_tag],
                    );
                }
                count_outcome(metrics.as_ref(), &env_tag, outcome);
            }
            drop(permit);
        };
        // Not `detached::track`: shutdown waits for tracked tasks to drain usage
        // records, and a pending signature store is not one.
        let task = crate::caller_credential::with_carried(
            credential,
            request_id,
            inference_providers::tracing_context::scoped(task),
        );
        let task: BoxFuture<'static, ()> = if stores_directly {
            Box::pin(crate::usage_sink::store_signatures_directly(task))
        } else {
            Box::pin(task)
        };
        tokio::spawn(task);
        rx
    }
}

fn count_outcome(metrics: &dyn crate::metrics::MetricsServiceTrait, env_tag: &str, outcome: &str) {
    metrics.record_count(
        METRIC_SIGNATURE_RECOVERY,
        1,
        &[&format!("{TAG_OUTCOME}:{outcome}"), env_tag],
    );
}
