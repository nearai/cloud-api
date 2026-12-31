use super::{
    billing, debug, gateway_json_response, header, insert_encryption_headers, receipt_response,
    require_usage_ticket, store_provider_signature_before_response, utoipa, AppState,
    AuthenticatedApiKey, Body, Bytes, ErrorResponse, Extension, IntoResponse, ModelCaller,
    RequestBodyHash, RequestedModel, ResponseJson, State, StatusCode,
};
use services::inference_provider_pool::scrub_python_object_reprs;

/// Text embeddings endpoint (passthrough)
///
/// Proxies embedding requests to the appropriate backend model.
/// Only the `model` field is read from the request for routing; the rest is forwarded as-is.
///
/// These documentation-only types approximate the request and response bodies
/// for OpenAPI schema generation. The runtime handler still accepts a raw
/// `Bytes` body and forwards it transparently to the provider.
#[derive(utoipa::ToSchema, serde::Serialize, serde::Deserialize)]
struct EmbeddingsRequestDoc {
    /// ID of the model to use for generating embeddings.
    model: String,
    /// Input text or tokens to embed. This may be a string, array of strings,
    /// or other JSON-compatible structure, so we document it generically.
    #[serde(default)]
    input: serde_json::Value,
}

#[derive(utoipa::ToSchema, serde::Serialize, serde::Deserialize)]
struct EmbeddingsResponseDoc {
    /// Provider-specific embeddings payload; documented generically.
    #[serde(default)]
    data: serde_json::Value,
}

/// Classify an upstream provider HTTP error into the (status, error_type, message)
/// triple we surface to the client.
///
/// Rules:
/// - 401/403/407 from upstream mean *our* credentials to the backend are wrong
///   (or our backend's auth config is broken). The client did nothing to cause
///   it, so we return 500 with a generic message instead of echoing an auth
///   failure that would be misleading.
/// - 404 → 404 not_found_error (e.g. model not found at this provider).
/// - 429 → 429 rate_limit_error.
/// - Other 4xx → preserve upstream status with `invalid_request_error`. The
///   upstream message is surfaced so the user can see *why* their request was
///   rejected (e.g. "dimensions is not supported for this model").
/// - 5xx (and anything else) → 500 server_error with a generic message. The
///   upstream body may contain stack traces or internal details we don't want
///   to leak.
pub(super) fn classify_provider_error(
    upstream_status: u16,
    upstream_message: String,
) -> (StatusCode, &'static str, String) {
    classify_provider_error_with(
        upstream_status,
        upstream_message,
        "Embeddings request failed. Please try again later.",
    )
}

/// [`classify_provider_error`] with the endpoint's own generic 5xx message.
pub(super) fn classify_provider_error_with(
    upstream_status: u16,
    upstream_message: String,
    failure_message: &'static str,
) -> (StatusCode, &'static str, String) {
    if !(400..=499).contains(&upstream_status) || matches!(upstream_status, 401 | 403 | 407) {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            failure_message.to_string(),
        );
    }
    let error_type = match upstream_status {
        404 => "not_found_error",
        429 => "rate_limit_error",
        _ => "invalid_request_error",
    };
    (
        StatusCode::from_u16(upstream_status).unwrap_or(StatusCode::BAD_REQUEST),
        error_type,
        scrub_python_object_reprs(&upstream_message),
    )
}

/// Classify a provider error for `/v1/rerank` and `/v1/score`.
///
/// Pre-v4 requests preserve the legacy contract (generic `server_error`
/// keeping `status_code`, e.g. HTTP 502 when all providers fail, without
/// exposing upstream provider text), except HTTP 421 for stale `X-Model-Pub-Key`
/// pinning. E2EE v4 requests surface sanitized 4xx client errors while keeping
/// generic 502/500 responses for upstream server failures.
pub(super) fn classify_rerank_or_score_provider_error(
    is_e2ee_v4: bool,
    upstream_status: u16,
    upstream_message: String,
    failure_message: &'static str,
) -> (StatusCode, &'static str, String) {
    if !is_e2ee_v4 && upstream_status != StatusCode::MISDIRECTED_REQUEST.as_u16() {
        let http_status =
            StatusCode::from_u16(upstream_status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        return (http_status, "server_error", failure_message.to_string());
    }
    if upstream_status == StatusCode::BAD_GATEWAY.as_u16() {
        return (
            StatusCode::BAD_GATEWAY,
            "server_error",
            failure_message.to_string(),
        );
    }
    classify_provider_error_with(upstream_status, upstream_message, failure_message)
}

#[utoipa::path(
    post,
    path = "/v1/embeddings",
    tag = "Embeddings",
    request_body = EmbeddingsRequestDoc,
    responses(
        (status = 200, description = "Embeddings generated successfully", body = EmbeddingsResponseDoc, headers(("Inference-Id" = String, description = "Request id of the call, the same value as x-request-id"))),
        (status = 400, description = "Invalid request", body = ErrorResponse),
        (status = 401, description = "Unauthorized", body = ErrorResponse),
        (status = 404, description = "Model not found", body = ErrorResponse),
        (status = 429, description = "Rate limited or overloaded — retry with backoff. Check error.type: rate_limit_exceeded or service_overloaded.", body = ErrorResponse),
        (status = 500, description = "Server error", body = ErrorResponse),
    ),
    security(
        ("api_key" = [])
    )
)]
pub async fn embeddings(
    State(app_state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    Extension(body_hash): Extension<RequestBodyHash>,
    headers: header::HeaderMap,
    requested_model: RequestedModel,
    body: Bytes,
) -> axum::response::Response {
    // Minimal deserialization: extract only the model name for routing
    #[derive(serde::Deserialize)]
    struct ModelExtract {
        model: String,
    }

    let invalid_body = |e: serde_json::Error| {
        (
            StatusCode::BAD_REQUEST,
            ResponseJson(ErrorResponse::new(
                format!("Invalid request body: {e}"),
                "invalid_request_error".to_string(),
            )),
        )
            .into_response()
    };
    let model_name = match serde_json::from_slice::<ModelExtract>(&body) {
        Ok(extract) => extract.model,
        Err(e) => return invalid_body(e),
    };
    requested_model.set(&model_name);

    debug!(
        "Embeddings request: model={}, org={}, workspace={}",
        model_name, api_key.organization.id, api_key.workspace.id.0
    );

    // Resolve model to get UUID for usage tracking
    let model = match app_state
        .models_service
        .get_model_by_name(
            &model_name,
            ModelCaller::Organization(api_key.organization.id.0),
        )
        .await
    {
        Ok(model) => model,
        Err(services::models::ModelsError::NotFound(_)) => {
            return (
                StatusCode::NOT_FOUND,
                ResponseJson(ErrorResponse::new(
                    format!("Model '{}' not found", model_name),
                    "not_found_error".to_string(),
                )),
            )
                .into_response();
        }
        Err(_) => {
            tracing::error!("Failed to resolve model for embeddings");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to resolve model".to_string(),
                    "server_error".to_string(),
                )),
            )
                .into_response();
        }
    };
    let model_id = model.id;
    let organization_id = api_key.organization.id.0;

    // Extract and validate encryption headers if present
    let encryption_headers = match crate::routes::common::validate_non_chat_v4_encryption_headers(
        &headers,
        app_state.config.min_e2ee_version,
        Some(app_state.metrics_service.as_ref()),
    ) {
        Ok(headers) => headers,
        Err(err) => return err.into_response(),
    };
    if encryption_headers.is_e2ee_v4() {
        if let Err(err) = crate::routes::common::reject_auto_redact_for_v4(&headers) {
            return err.into_response();
        }
        if let Err(err) = crate::routes::common::require_attestation_for_v4(
            model.attestation_supported,
            &model_name,
        ) {
            return err.into_response();
        }
        if let Err(err) = crate::routes::common::validate_e2ee_v4_outer_envelope(&body, false) {
            return err.into_response();
        }
    } else if let Some(declared) = model.input_modalities.as_deref().filter(|m| !m.is_empty()) {
        #[derive(serde::Deserialize)]
        struct EmbeddingModalityExtract {
            #[serde(default)]
            input: Option<serde_json::Value>,
            #[serde(default)]
            messages: Option<serde_json::Value>,
        }

        let extract = match serde_json::from_slice::<EmbeddingModalityExtract>(&body) {
            Ok(extract) => extract,
            Err(e) => return invalid_body(e),
        };
        for (param, value) in [("input", extract.input), ("messages", extract.messages)] {
            let Some(value) = value else { continue };
            let invalid_input = |message| {
                (
                    StatusCode::BAD_REQUEST,
                    ResponseJson(ErrorResponse::with_param(
                        message,
                        "invalid_request_error".into(),
                        param.into(),
                    )),
                )
                    .into_response()
            };
            let requested = match crate::models::requested_embedding_input_modalities(&value) {
                Ok(requested) => requested,
                Err(message) => return invalid_input(message.into()),
            };
            if let Some(unsupported) =
                crate::models::unsupported_input_modality(&requested, Some(declared))
            {
                return invalid_input(format!(
                    "Model '{model_name}' does not support {unsupported} input. Supported input modalities: {}.",
                    declared.join(", ")
                ));
            }
        }
    }
    let mut extra = std::collections::HashMap::new();
    insert_encryption_headers(&encryption_headers, &mut extra);

    // Taken before the provider is called: a request without one is refused.
    let usage_ticket = match require_usage_ticket(organization_id) {
        Ok(ticket) => ticket,
        Err(response) => return response,
    };

    match app_state
        .completion_service
        .try_embeddings(
            organization_id,
            model_id,
            &model_name,
            crate::routes::common::strip_client_engine_control(body),
            extra,
        )
        .await
    {
        Ok(response_bytes) => {
            let mut stored = true;
            let ephemeral_v4 =
                encryption_headers.is_e2ee_v4() && encryption_headers.key_mode.is_some();
            let embedding_id = inference_providers::extract_json_response_id(&response_bytes);
            let release = async |id: &str| {
                app_state
                    .attestation_service
                    .release_chat_signature_pin(id)
                    .await;
                app_state.inference_provider_pool.finish_embedding(id).await;
            };
            let store = async |id: &str| {
                let stored = store_provider_signature_before_response(
                    app_state.attestation_service.clone(),
                    api_key.signature_owner(),
                    id.to_owned(),
                    "embeddings",
                )
                .await;
                app_state.inference_provider_pool.finish_embedding(id).await;
                stored
            };
            if encryption_headers.is_e2ee_v4() {
                if let Err(err) =
                    crate::routes::common::require_v4_encrypted_response_bytes(&response_bytes)
                {
                    if let Some(id) = embedding_id.as_deref() {
                        release(id).await;
                    }
                    return err.into_response();
                }
                if ephemeral_v4 {
                    stored = match embedding_id.as_deref() {
                        Some(id) => store(id).await,
                        None => false,
                    };
                }
            }
            let prepared = (|| {
                // Minimal deserialization: extract only usage for billing
                #[derive(serde::Deserialize)]
                struct UsageExtract {
                    usage: Option<UsageFields>,
                }
                #[derive(serde::Deserialize)]
                struct UsageFields {
                    prompt_tokens: Option<i32>,
                    total_tokens: Option<i32>,
                }

                let token_count = serde_json::from_slice::<UsageExtract>(&response_bytes)
                    .ok()
                    .and_then(|u| u.usage)
                    .map(|u| billing::reported_input_tokens(u.total_tokens, u.prompt_tokens))
                    .unwrap_or(0);

                // Token anomaly detection
                let token_count = billing::cap_reported_tokens(
                    app_state.metrics_service.as_ref(),
                    &model_name,
                    organization_id,
                    token_count,
                    &billing::TokenAnomalyMessages {
                        overflow: "Provider returned unreasonable token count for embeddings - capping",
                        zero: "Provider returned zero tokens for embeddings",
                        anomaly: "Token count anomaly: Provider data quality issue detected. Recommendation: Check provider logs and configuration.",
                    },
                );
                let token_count = billing::require_positive_units(token_count)?;

                // Record usage synchronously
                let workspace_id = api_key.workspace.id.0;
                let api_key_id = billing::billing_api_key_id(&api_key).map_err(|r| *r)?;

                let inference_id = usage_ticket.request_id();
                let usage_request = services::usage::RecordUsageServiceRequest {
                    input_tokens: token_count,
                    inference_id: Some(inference_id),
                    provider_request_id: embedding_id.clone(),
                    stop_reason: Some(services::usage::StopReason::Completed),
                    ..services::usage::RecordUsageServiceRequest::base(
                        services::usage::BillingIdentity {
                            organization_id,
                            workspace_id,
                            api_key_id,
                            model_id,
                        },
                        services::usage::ports::InferenceType::Embedding,
                    )
                };
                Ok((usage_request, usage_ticket))
            })();
            if !ephemeral_v4 {
                if let Some(id) = embedding_id.as_deref() {
                    // Plaintext ML-DSA uses only the gateway receipt under Inference-Id.
                    if api_key.gateway_profile.is_some() || prepared.is_err() {
                        release(id).await;
                    } else {
                        stored = store(id).await;
                    }
                }
            }
            let (usage_request, usage_ticket) = match prepared {
                Ok(pair) => pair,
                Err(response) => return response,
            };

            if services::usage_sink::record(usage_request, usage_ticket, &model.model_name)
                .await
                .is_err()
            {
                tracing::error!("Failed to record embeddings usage");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    ResponseJson(ErrorResponse::new(
                        "Failed to record usage - please retry".to_string(),
                        "server_error".to_string(),
                    )),
                )
                    .into_response();
            }

            if api_key.gateway_profile.is_some() {
                return gateway_json_response(&app_state, &api_key, body_hash.hash, response_bytes)
                    .await;
            }

            // Return raw response bytes
            receipt_response(&encryption_headers, stored)
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(response_bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(e) => {
            if let services::completions::ports::CompletionError::E2eeReplay(msg) = e {
                tracing::warn!(model = %model_name, "Embeddings E2EE replay rejected");
                return (
                    StatusCode::BAD_REQUEST,
                    ResponseJson(ErrorResponse::with_code(
                        msg,
                        "invalid_request_error".to_string(),
                        "e2ee_replay".to_string(),
                    )),
                )
                    .into_response();
            }
            let (status_code, error_type, message) = match e {
                services::completions::ports::CompletionError::RateLimitExceeded(msg) => {
                    tracing::warn!("Concurrent request limit exceeded for embeddings");
                    (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg)
                }
                services::completions::ports::CompletionError::ProviderError {
                    status_code,
                    message,
                } => {
                    if let Some(response) = super::chat::ephemeral_recovery_response(
                        status_code,
                        &message,
                        &encryption_headers,
                    ) {
                        return response;
                    }

                    let classified = classify_provider_error(status_code, message.clone());
                    if classified.0.is_client_error() {
                        tracing::warn!(
                            model = %model_name,
                            upstream_status = status_code,
                            error_message_len = message.len(),
                            "Embeddings rejected by upstream with client error"
                        );
                    } else {
                        tracing::error!(
                            model = %model_name,
                            upstream_status = status_code,
                            error_message_len = message.len(),
                            "Embeddings provider error"
                        );
                    }
                    classified
                }
                services::completions::ports::CompletionError::InvalidModel(msg) => {
                    tracing::warn!("Embeddings model not found");
                    (StatusCode::NOT_FOUND, "not_found_error", msg)
                }
                services::completions::ports::CompletionError::ServiceOverloaded(_) => {
                    tracing::warn!("Embeddings service overloaded");
                    (
                        crate::routes::common::status_overloaded(),
                        "service_overloaded",
                        "All inference backends are overloaded. Please retry with exponential backoff.".to_string(),
                    )
                }
                _ => {
                    tracing::error!("Unexpected embeddings error");
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "Embeddings request failed".to_string(),
                    )
                }
            };

            (
                status_code,
                ResponseJson(ErrorResponse::new(message, error_type.to_string())),
            )
                .into_response()
        }
    }
}
