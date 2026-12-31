use super::{
    billing, debug, gateway_serialized_response, header, insert_encryption_headers,
    receipt_response, record_usage_before_response, require_usage_ticket,
    store_provider_signature_before_response, utoipa, AppState, AuthenticatedApiKey, Body,
    ErrorResponse, Extension, IntoResponse, ModelCaller, OpenAiJson, RequestBodyHash,
    RequestedModel, ResponseJson, State, StatusCode,
};

/// Text similarity scoring endpoint
///
/// Scores the similarity between two texts using a scoring/ranking model.
///
/// **Concurrent Request Limits:** Each organization has a per-model concurrent request limit (default: 64).
/// When the limit is reached, new requests will fail with 429 status code. Wait for in-flight requests to complete before retrying.
#[utoipa::path(
    post,
    path = "/v1/score",
    tag = "Score",
    request_body = crate::models::ScoreRequest,
    responses(
        (status = 200, description = "Successful score", body = crate::models::ScoreResponse, headers(("Inference-Id" = String, description = "Request id of the call, the same value as x-request-id"))),
        (status = 400, description = "Invalid request (empty texts, invalid model, etc.)", body = ErrorResponse),
        (status = 401, description = "Unauthorized (missing or invalid API key)", body = ErrorResponse),
        (status = 404, description = "Model not found", body = ErrorResponse),
        (status = 429, description = "Rate limited or overloaded — retry with backoff. Check error.type: rate_limit_exceeded or service_overloaded.", body = ErrorResponse),
        (status = 500, description = "Server error (billing failure, provider error)", body = ErrorResponse),
    ),
    security(("ApiKeyAuth" = []))
)]
pub async fn score(
    State(app_state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    Extension(body_hash): Extension<RequestBodyHash>,
    headers: header::HeaderMap,
    requested_model: RequestedModel,
    OpenAiJson(request): OpenAiJson<crate::models::ScoreRequest>,
) -> axum::response::Response {
    requested_model.set(&request.model);
    debug!(
        "Score request: org={}, workspace={}",
        api_key.organization.id, api_key.workspace.id.0
    );

    // Extract and validate encryption headers before body validation so E2EE v4
    // outer envelopes without plaintext text_1/text_2 are validated strictly.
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
        if let Err(err) =
            crate::routes::common::validate_e2ee_v4_outer_envelope(&body_hash.body_bytes, false)
        {
            return err.into_response();
        }
    } else if let Err(error) = request.validate() {
        return (
            StatusCode::BAD_REQUEST,
            ResponseJson(ErrorResponse::new(
                error,
                "invalid_request_error".to_string(),
            )),
        )
            .into_response();
    }

    // Resolve model to get UUID for usage tracking - fail fast if not found
    // Models must be registered in the database to be available for use
    let model = match app_state
        .models_service
        .get_model_by_name(
            &request.model,
            ModelCaller::Organization(api_key.organization.id.0),
        )
        .await
    {
        Ok(model) => model,
        Err(services::models::ModelsError::NotFound(_)) => {
            return (
                StatusCode::NOT_FOUND,
                ResponseJson(ErrorResponse::new(
                    format!("Model '{}' not found", request.model),
                    "not_found_error".to_string(),
                )),
            )
                .into_response();
        }
        Err(_) => {
            tracing::error!("Failed to resolve model for score");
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
    if encryption_headers.is_e2ee_v4() {
        if let Err(err) = crate::routes::common::require_attestation_for_v4(
            model.attestation_supported,
            &request.model,
        ) {
            return err.into_response();
        }
    }
    let organization_id = api_key.organization.id.0;

    // Taken before the provider is called: a request without one is refused.
    let usage_ticket = match require_usage_ticket(organization_id) {
        Ok(ticket) => ticket,
        Err(response) => return response,
    };

    // Call completion service which handles concurrent request limiting
    // Each organization has a per-model concurrent request limit (default: 64 concurrent requests).
    // This prevents resource exhaustion and ensures fair usage. Returns 429 if limit exceeded.
    match app_state
        .completion_service
        .try_score(
            organization_id,
            model_id,
            &request.model,
            body_hash.hash.clone(),
            {
                let mut extra = std::collections::HashMap::new();
                insert_encryption_headers(&encryption_headers, &mut extra);

                inference_providers::ScoreParams {
                    model: request.model.clone(),
                    text_1: request.text_1.clone(),
                    text_2: request.text_2.clone(),
                    extra,
                    raw_body: encryption_headers
                        .is_e2ee_v4()
                        .then(|| body_hash.body_bytes.clone()),
                }
            },
        )
        .await
    {
        Ok(response) => {
            let mut stored = true;
            if encryption_headers.is_e2ee_v4() {
                let Some(raw_bytes) = response.raw_bytes.as_deref() else {
                    return (
                        StatusCode::BAD_GATEWAY,
                        ResponseJson(ErrorResponse::new(
                            "Upstream did not return raw bytes for E2EE v4 response".to_string(),
                            "server_error".to_string(),
                        )),
                    )
                        .into_response();
                };
                if let Err(err) =
                    crate::routes::common::require_v4_encrypted_response_bytes(raw_bytes)
                {
                    return err.into_response();
                }
                if encryption_headers.key_mode.is_some() {
                    stored = store_provider_signature_before_response(
                        app_state.attestation_service.clone(),
                        api_key.signature_owner(),
                        response.id.clone(),
                        "score",
                    )
                    .await;
                }
            }
            let organization_id = api_key.organization.id.0;
            let workspace_id = api_key.workspace.id.0;

            let token_count = response
                .usage
                .as_ref()
                .map(|usage| {
                    billing::reported_score_input_tokens(
                        usage.prompt_tokens,
                        usage.total_tokens,
                        usage.completion_tokens,
                    )
                })
                .unwrap_or(0);
            let token_count = billing::cap_reported_tokens(
                app_state.metrics_service.as_ref(),
                &request.model,
                organization_id,
                token_count,
                &billing::TokenAnomalyMessages {
                    overflow: "Score provider returned unreasonable token count - capping",
                    zero: "Score provider returned zero tokens",
                    anomaly: "Score provider token count anomaly detected",
                },
            );
            let token_count = match billing::require_positive_units(token_count) {
                Ok(count) => count,
                Err(response) => return response,
            };

            // Parse API key ID to UUID
            let api_key_id = match billing::billing_api_key_id(&api_key) {
                Ok(id) => id,
                Err(response) => return *response,
            };

            let inference_id = usage_ticket.request_id();

            let usage_request = services::usage::ports::RecordUsageServiceRequest {
                input_tokens: token_count,
                inference_id: Some(inference_id),
                stop_reason: Some(services::usage::StopReason::Completed),
                ..services::usage::ports::RecordUsageServiceRequest::base(
                    services::usage::ports::BillingIdentity {
                        organization_id,
                        workspace_id,
                        api_key_id,
                        model_id,
                    },
                    services::usage::ports::InferenceType::Score,
                )
            };

            if let Err(response) = record_usage_before_response(
                usage_request,
                "Score",
                usage_ticket,
                &model.model_name,
            )
            .await
            {
                return response;
            }
            if api_key.gateway_profile.is_some() {
                return gateway_serialized_response(
                    &app_state,
                    &api_key,
                    body_hash.hash,
                    &response,
                )
                .await;
            }

            if response.encrypted_response.is_some() {
                if let Some(raw_bytes) = response.raw_bytes {
                    receipt_response(&encryption_headers, stored)
                        .status(StatusCode::OK)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(raw_bytes))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
                } else {
                    ResponseJson(response).into_response()
                }
            } else {
                ResponseJson(response).into_response()
            }
        }
        Err(e) => {
            if let services::completions::ports::CompletionError::E2eeReplay(msg) = e {
                tracing::warn!(model = %request.model, "Score E2EE replay rejected");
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
                    tracing::warn!("Concurrent request limit exceeded for score");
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

                    let classified = super::embeddings::classify_rerank_or_score_provider_error(
                        encryption_headers.is_e2ee_v4(),
                        status_code,
                        message.clone(),
                        "Scoring failed. Please try again later.",
                    );
                    if classified.0.is_client_error() {
                        tracing::warn!(
                            model = %request.model,
                            upstream_status = status_code,
                            error_message_len = message.len(),
                            "Score rejected by upstream with client error"
                        );
                    } else {
                        tracing::error!(
                            model = %request.model,
                            upstream_status = status_code,
                            error_message_len = message.len(),
                            "Score provider error"
                        );
                    }
                    classified
                }
                services::completions::ports::CompletionError::InvalidModel(msg) => {
                    tracing::warn!("Score model not found");
                    (StatusCode::NOT_FOUND, "not_found_error", msg)
                }
                services::completions::ports::CompletionError::ServiceOverloaded(_) => {
                    tracing::warn!("Score service overloaded");
                    (
                        crate::routes::common::status_overloaded(),
                        "service_overloaded",
                        "All inference backends are overloaded. Please retry with exponential backoff.".to_string(),
                    )
                }
                _ => {
                    tracing::error!("Unexpected score error");
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "Scoring failed".to_string(),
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
