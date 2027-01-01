use super::*;
use crate::metrics::consts::{
    ERROR_TYPE_INFERENCE_ERROR, ERROR_TYPE_INTERNAL_ERROR, ERROR_TYPE_INVALID_MODEL,
    ERROR_TYPE_INVALID_PARAMS, ERROR_TYPE_RATE_LIMIT, ERROR_TYPE_SERVICE_OVERLOADED,
    METRIC_REQUEST_ERRORS, TAG_ERROR_TYPE,
};

fn is_model_not_found(message: &str) -> bool {
    message.contains("not found in any configured provider")
}

/// Select the client-facing message for both completion responses and stream events.
pub fn public_provider_error_message(
    error: &inference_providers::CompletionError,
    model: Option<&str>,
) -> String {
    use inference_providers::CompletionError as ProviderError;

    const UNAVAILABLE: &str = "The model is currently unavailable. Please try again later.";
    const MODEL_TIMEOUT: &str =
        "The request timed out waiting for the model to respond. Please try again.";

    match error {
        ProviderError::Admission { message, .. } => message.clone(),
        ProviderError::HttpError {
            status_code,
            message,
            is_external,
        } => match (*status_code, *is_external) {
            (status, false) if is_ephemeral_replica_unavailable(status, message) => message.clone(),
            (400 | 413 | 422, _) => InferenceProviderPool::sanitize_error_message(message),
            (408, _) => "The request timed out. Please try again.".into(),
            (429, _) => match model {
                Some(model) => format!(
                    "Rate limit exceeded by upstream provider for model '{model}'. Please retry with exponential backoff."
                ),
                None => "Rate limit exceeded by upstream provider. Please retry with exponential backoff.".into(),
            },
            (503, _) => "The service is temporarily overloaded. Please retry with exponential backoff.".into(),
            (504, false) => MODEL_TIMEOUT.into(),
            (401 | 403 | 407 | 500..=599, _) | (_, true) => UNAVAILABLE.into(),
            (400..=499, false) => InferenceProviderPool::sanitize_error_message(message),
            (_, false) => UNAVAILABLE.into(),
        },
        ProviderError::ClientMediaError(_) => {
            "One or more image or video inputs could not be fetched or decoded. \
             Ensure each URL is reachable and resolves to a valid image or video.".into()
        }
        ProviderError::NoPubKeyProvider(_) => {
            "The encryption key is no longer valid. Please refresh your attestation report and retry.".into()
        }
        ProviderError::E2eeReplay(message) => InferenceProviderPool::sanitize_error_message(message),
        ProviderError::CompletionError(message) if is_model_not_found(message) => {
            InferenceProviderPool::sanitize_error_message(message)
        }
        ProviderError::CompletionError(_)
        | ProviderError::InvalidResponse(_)
        | ProviderError::Unknown(_) => UNAVAILABLE.into(),
        ProviderError::Timeout { .. } => MODEL_TIMEOUT.into(),
    }
}

impl CompletionServiceImpl {
    #[expect(
        clippy::too_many_lines,
        reason = "one exhaustive match from provider errors to client errors"
    )]
    pub(crate) fn map_provider_error(
        model: &str,
        error: &inference_providers::CompletionError,
        operation: &str,
        organization_id: Uuid,
    ) -> ports::CompletionError {
        let public_message = public_provider_error_message(error, Some(model));
        match error {
            inference_providers::CompletionError::Admission { status_code, .. } => {
                ports::CompletionError::Admission {
                    status_code: *status_code,
                    message: public_message,
                }
            }
            inference_providers::CompletionError::HttpError {
                status_code,
                message,
                is_external: false,
            } if is_ephemeral_replica_unavailable(*status_code, message) => {
                ports::CompletionError::ProviderError {
                    status_code: *status_code,
                    message: public_message,
                }
            }
            inference_providers::CompletionError::HttpError {
                status_code,
                message,
                is_external,
            } => match (*status_code, *is_external) {
                // --- Client errors that should be passed through (both internal and external) ---
                // 400 Bad Request = invalid params (context too long, bad format, etc.)
                (400, _) => {
                    tracing::warn!(%organization_id, model, status_code, "Client error during {}", operation);
                    ports::CompletionError::InvalidParams(public_message)
                }
                // 413 Payload Too Large = client sent too much data
                (413, _) => {
                    tracing::warn!(%organization_id, model, status_code, "Payload too large during {}", operation);
                    ports::CompletionError::InvalidParams(public_message)
                }
                // 422 Unprocessable Entity = invalid request content
                (422, _) => {
                    tracing::warn!(
                        %organization_id,
                        model,
                        status_code,
                        "Unprocessable entity during {}",
                        operation
                    );
                    ports::CompletionError::InvalidParams(public_message)
                }
                // 429 Too Many Requests = rate limited
                (429, _) => {
                    tracing::warn!(%organization_id, model, status_code, "Rate limited during {}", operation);
                    ports::CompletionError::RateLimitExceeded(public_message)
                }

                // --- Infrastructure errors that should be masked ---

                // 401/403/407 = auth errors from our infrastructure — never leak details
                (401 | 403 | 407, _) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "Auth error during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 500,
                        message: public_message,
                    }
                }
                // 404 from external provider = provider can't serve the model, not client's fault
                (404, true) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "External provider not found during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: public_message,
                    }
                }
                // 404 from vLLM = model not found in our infrastructure
                (404, false) => {
                    tracing::warn!(%organization_id, model, status_code, "Not found during {}", operation);
                    ports::CompletionError::InvalidModel(public_message)
                }
                // 408 Request Timeout = provider timed out
                (408, _) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "Provider timeout during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 504,
                        message: public_message,
                    }
                }
                // 503 Service Unavailable = service overloaded
                (503, _) => {
                    tracing::warn!(
                        %organization_id,
                        model,
                        status_code,
                        "Service overloaded during {}",
                        operation
                    );
                    ports::CompletionError::ServiceOverloaded(public_message)
                }
                // 504 Gateway Timeout = TTFB timeout waiting for our vLLM infrastructure
                (504, false) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        "TTFB timeout waiting for inference backend during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 504,
                        message: public_message,
                    }
                }
                // 5xx = provider error, use generic message
                (500..=599, _) => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "Provider error during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: public_message,
                    }
                }
                // Any other external provider error = infrastructure problem, use generic message
                _ if *is_external => {
                    tracing::error!(
                        %organization_id,
                        model,
                        status_code,
                        error_message_len = message.len(),
                        "External provider error during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: public_message,
                    }
                }
                // Preserve other internal provider status codes.
                _ => {
                    tracing::warn!(%organization_id, model, status_code, "Provider error during {}", operation);
                    ports::CompletionError::ProviderError {
                        status_code: *status_code,
                        message: public_message,
                    }
                }
            },
            // The pool already determined (on the RAW upstream body, before URL
            // redaction) that the engine couldn't fetch/decode a client-supplied
            // image/video. Surface a 400 (non-retryable) — not a 502 — and use a
            // generic message: the carried body holds the user's URL and internal
            // paths, which must not be echoed to the client or logged here.
            inference_providers::CompletionError::ClientMediaError(_) => {
                tracing::warn!(
                    %organization_id,
                    model,
                    "Client media fetch/decode error during {}",
                    operation
                );
                ports::CompletionError::InvalidParams(public_message)
            }
            inference_providers::CompletionError::NoPubKeyProvider(msg) => {
                tracing::warn!(
                    model,
                    error_message_len = msg.len(),
                    "E2EE pubkey routing failed during {} (stale attestation?)",
                    operation
                );
                ports::CompletionError::ProviderError {
                    status_code: 421,
                    message: public_message,
                }
            }
            inference_providers::CompletionError::E2eeReplay(_) => {
                tracing::warn!(
                    %organization_id,
                    model,
                    "E2EE v4 replay nonce rejected during {}",
                    operation
                );
                ports::CompletionError::E2eeReplay(public_message)
            }
            inference_providers::CompletionError::CompletionError(msg) => {
                if is_model_not_found(msg) {
                    ports::CompletionError::InvalidModel(public_message)
                } else {
                    tracing::error!(
                        %organization_id,
                        model,
                        error_message_len = msg.len(),
                        "Provider error during {}",
                        operation
                    );
                    ports::CompletionError::ProviderError {
                        status_code: 502,
                        message: public_message,
                    }
                }
            }
            inference_providers::CompletionError::InvalidResponse(msg) => {
                tracing::error!(
                    %organization_id,
                    model,
                    error_message_len = msg.len(),
                    "Invalid response during {}",
                    operation
                );
                ports::CompletionError::ProviderError {
                    status_code: 502,
                    message: public_message,
                }
            }
            inference_providers::CompletionError::Unknown(msg) => {
                tracing::error!(
                    %organization_id,
                    model,
                    error_message_len = msg.len(),
                    "Unknown error during {}",
                    operation
                );
                ports::CompletionError::ProviderError {
                    status_code: 502,
                    message: public_message,
                }
            }
            inference_providers::CompletionError::Timeout {
                operation: op,
                timeout_seconds,
            } => {
                tracing::error!(
                    %organization_id,
                    model,
                    timeout_seconds,
                    inference_op = op,
                    "Provider per-call timeout during {}",
                    operation
                );
                ports::CompletionError::ProviderError {
                    status_code: 504,
                    message: public_message,
                }
            }
        }
    }

    /// Record an error metric with the appropriate error type tag
    pub(super) fn record_error(&self, error: &ports::CompletionError, model_name: Option<&str>) {
        let error_type = match error {
            ports::CompletionError::InvalidModel(_) => ERROR_TYPE_INVALID_MODEL,
            ports::CompletionError::InvalidParams(_) | ports::CompletionError::E2eeReplay(_) => {
                ERROR_TYPE_INVALID_PARAMS
            }
            ports::CompletionError::RateLimitExceeded(_) => ERROR_TYPE_RATE_LIMIT,
            ports::CompletionError::Admission { .. } => "admission",
            ports::CompletionError::ProviderError { .. } => ERROR_TYPE_INFERENCE_ERROR,
            ports::CompletionError::ServiceOverloaded(_)
            | ports::CompletionError::UpstreamOverloaded { .. } => ERROR_TYPE_SERVICE_OVERLOADED,
            ports::CompletionError::InternalError(_) => ERROR_TYPE_INTERNAL_ERROR,
        };

        let environment = get_environment();
        let mut tags = vec![
            format!("{}:{}", TAG_ERROR_TYPE, error_type),
            format!("{}:{}", TAG_ENVIRONMENT, environment),
        ];

        // Add model tag if available (for model-specific errors)
        if let Some(model) = model_name {
            tags.push(format!("{TAG_MODEL}:{model}"));
        }

        let tags_str: Vec<&str> = tags.iter().map(|s| s.as_str()).collect();
        self.metrics_service
            .record_count(METRIC_REQUEST_ERRORS, 1, &tags_str);
    }
}
