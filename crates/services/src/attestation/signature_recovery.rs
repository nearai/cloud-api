//! One background retry of a provider signature fetch that timed out or failed in
//! transport when the response ended.
//!
//! The retry runs on a new verified connection to the backend that served the chat.
//! The task owns the routing pin from the moment it starts and releases it on every
//! exit. It does not hold the request's usage scope, so the response and its usage
//! are never delayed by it.

use std::{sync::Arc, time::Duration};

use inference_providers::{CompletionError, InferenceProvider};
use tokio::sync::Semaphore;

use super::{chat_signatures::provider_tee_signature, AttestationService, SignatureOwner};
use crate::metrics::consts::*;

/// Total time the background retry may take.
pub(super) const SIGNATURE_RECOVERY_TIMEOUT: Duration = Duration::from_secs(30);

/// Recoveries that may run at once; past it a failed fetch is not retried.
pub(super) const MAX_CONCURRENT_SIGNATURE_RECOVERIES: usize = 32;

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

impl AttestationService {
    /// Start the background retry of `algorithms`. Returns whether a task now owns
    /// the pin; when it does not (no known backend, or over the cap) nothing was
    /// started and the caller releases the pin as before.
    pub(super) fn start_signature_recovery(
        &self,
        provider: Arc<dyn InferenceProvider + Send + Sync>,
        owner: SignatureOwner,
        chat_id: &str,
        backend_index: Option<u64>,
        algorithms: Vec<&'static str>,
    ) -> bool {
        let count_outcome = |metrics: &dyn crate::metrics::MetricsServiceTrait, outcome: &str| {
            metrics.record_count(
                METRIC_SIGNATURE_RECOVERY,
                1,
                &[&format!("{TAG_OUTCOME}:{outcome}")],
            );
        };
        let Some(backend_index) = backend_index else {
            count_outcome(self.metrics_service.as_ref(), "skipped");
            return false;
        };
        let Ok(permit) = self.signature_recovery.clone().try_acquire_owned() else {
            count_outcome(self.metrics_service.as_ref(), "skipped");
            return false;
        };

        let pin = PinGuard {
            provider: provider.clone(),
            chat_id: chat_id.to_string(),
        };
        let chat_id = chat_id.to_string();
        let repository = self.repository.clone();
        let metrics = self.metrics_service.clone();
        // What the signature write needs: the caller's key and the request's id.
        let credential = crate::caller_credential::current_caller_credential();
        let request_id = crate::request_id::current_request_id();
        tokio::spawn(crate::detached::track(
            crate::caller_credential::with_carried(
                credential,
                request_id,
                inference_providers::tracing_context::scoped(async move {
                    let _permit = permit;
                    let _pin = pin;
                    let attempt = async {
                        let fetched = futures::future::join_all(algorithms.iter().map(|algo| {
                            let provider = provider.clone();
                            let chat_id = chat_id.clone();
                            async move {
                                let result = provider
                                    .get_signature_on_new_connection(
                                        &chat_id,
                                        Some(algo.to_string()),
                                        backend_index,
                                    )
                                    .await;
                                (*algo, result)
                            }
                        }))
                        .await;
                        let mut signatures = Vec::new();
                        let mut complete = true;
                        for (algo, result) in fetched {
                            match result {
                                Ok(signature)
                                    if signature.signing_algo.eq_ignore_ascii_case(algo) =>
                                {
                                    signatures.push(provider_tee_signature(signature));
                                }
                                Ok(_) => {
                                    complete = false;
                                    tracing::error!(
                                        signing_algo = algo,
                                        error_kind = FetchFailure::Other.kind(),
                                        "Signature recovery fetch returned another algorithm"
                                    );
                                }
                                Err(error) => {
                                    complete = false;
                                    tracing::error!(
                                        signing_algo = algo,
                                        error_kind = FetchFailure::of(&error).kind(),
                                        "Signature recovery fetch failed"
                                    );
                                }
                            }
                        }
                        if !signatures.is_empty() {
                            if let Err(error) = repository
                                .add_chat_signatures(owner, &chat_id, signatures)
                                .await
                            {
                                complete = false;
                                tracing::error!(
                                    organization_id = %owner.organization_id,
                                    workspace_id = %owner.workspace_id,
                                    error_kind = error.kind(),
                                    "Failed to store recovered chat signatures"
                                );
                            }
                        }
                        complete
                    };
                    let outcome =
                        match tokio::time::timeout(SIGNATURE_RECOVERY_TIMEOUT, attempt).await {
                            Ok(true) => "recovered",
                            Ok(false) => "failed",
                            Err(_) => {
                                tracing::error!(
                                    error_kind = FetchFailure::Timeout.kind(),
                                    "Signature recovery ran out of time"
                                );
                                "failed"
                            }
                        };
                    count_outcome(metrics.as_ref(), outcome);
                }),
            ),
        ));
        true
    }
}
