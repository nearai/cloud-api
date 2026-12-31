use super::{
    billing, debug, gateway_serialized_response, header, insert_encryption_headers,
    receipt_response, require_usage_ticket, store_provider_signature_before_response, utoipa,
    AppState, AuthenticatedApiKey, Body, ErrorResponse, Extension, IntoResponse, ModelCaller,
    OpenAiJson, RequestBodyHash, RequestedModel, ResponseJson, State, StatusCode,
};

fn apply_rerank_response_options(
    request: &crate::models::RerankRequest,
    response: &mut inference_providers::RerankResponse,
) {
    // The model proxy sorts encrypted scores before encryption.
    if response
        .results
        .iter()
        .all(|r| r.relevance_score.as_number().is_some())
    {
        response.results.sort_by(|a, b| {
            b.relevance_score
                .as_number()
                .expect("checked above: every score is a number")
                .total_cmp(
                    &a.relevance_score
                        .as_number()
                        .expect("checked above: every score is a number"),
                )
        });
    }

    if let Some(top_n) = request.top_n {
        response.results.truncate(top_n);
    }

    for result in &mut response.results {
        if request.return_documents == Some(false) {
            result.document = None;
            continue;
        }

        if let Some(serde_json::Value::Object(document)) = result.document.as_mut() {
            if document
                .get("multi_modal")
                .is_some_and(serde_json::Value::is_null)
            {
                document.remove("multi_modal");
            }
        }
    }
}

#[cfg(test)]
mod rerank_response_options_tests {
    use super::*;
    use serde_json::json;

    fn request(
        top_n: Option<usize>,
        return_documents: Option<bool>,
    ) -> crate::models::RerankRequest {
        crate::models::RerankRequest {
            model: "Qwen/Qwen3-Reranker-0.6B".to_string(),
            query: "capital of France".to_string(),
            documents: vec![
                "Paris".to_string(),
                "Berlin".to_string(),
                "Tokyo".to_string(),
            ],
            encrypted_request: None,
            top_n,
            return_documents,
        }
    }

    fn response() -> inference_providers::RerankResponse {
        inference_providers::RerankResponse {
            id: "rerank-test".to_string(),
            model: "Qwen/Qwen3-Reranker-0.6B".to_string(),
            results: vec![
                inference_providers::RerankResult {
                    index: 2,
                    relevance_score: 0.4.into(),
                    document: Some(json!({"text": "Tokyo", "multi_modal": null})),
                },
                inference_providers::RerankResult {
                    index: 0,
                    relevance_score: 0.9.into(),
                    document: Some(json!({"text": "Paris", "multi_modal": null})),
                },
                inference_providers::RerankResult {
                    index: 1,
                    relevance_score: 0.1.into(),
                    document: Some(json!({"text": "Berlin", "multi_modal": null})),
                },
            ],
            usage: Some(inference_providers::RerankUsage {
                prompt_tokens: Some(10),
                total_tokens: Some(15),
            }),
            encrypted_response: None,
            raw_bytes: None,
        }
    }

    #[test]
    fn top_n_sorts_by_relevance_and_truncates_results() {
        let mut response = response();

        apply_rerank_response_options(&request(Some(2), None), &mut response);

        let indices: Vec<i32> = response.results.iter().map(|result| result.index).collect();
        assert_eq!(indices, vec![0, 2]);
    }

    #[test]
    fn encrypted_scores_preserve_provider_order_and_ciphertext() {
        let wire = json!({
            "id": "rerank-encrypted", "model": "test",
            "results": [
                {"index": 2, "relevance_score": "aabb", "document": {"text": "ccdd"}},
                {"index": 0, "relevance_score": "eeff"},
                {"index": 1, "relevance_score": "0011"}
            ]
        });
        let mut response: inference_providers::RerankResponse =
            serde_json::from_value(wire).unwrap();
        apply_rerank_response_options(&request(Some(2), Some(false)), &mut response);
        let output = serde_json::to_value(response).unwrap();
        assert_eq!(output["results"][0]["index"], 2);
        assert_eq!(output["results"][1]["index"], 0);
        assert_eq!(output["results"][0]["relevance_score"], "aabb");
        assert_eq!(output["results"][1]["relevance_score"], "eeff");
        assert_eq!(output["results"].as_array().unwrap().len(), 2);
        assert!(output["results"][0].get("document").is_none());
    }

    #[test]
    fn return_documents_false_omits_documents() {
        let mut response = response();

        apply_rerank_response_options(&request(None, Some(false)), &mut response);

        assert!(response
            .results
            .iter()
            .all(|result| result.document.is_none()));
    }

    #[test]
    fn null_multi_modal_is_stripped_from_document_objects() {
        let mut response = response();

        apply_rerank_response_options(&request(None, None), &mut response);

        for result in response.results {
            let document = result.document.expect("document should be returned");
            assert!(document.get("text").is_some());
            assert!(document.get("multi_modal").is_none());
        }
    }

    #[test]
    fn top_n_zero_is_invalid() {
        assert_eq!(
            request(Some(0), None).validate().unwrap_err(),
            "top_n must be at least 1"
        );
    }
}

/// Document reranking endpoint
///
/// Ranks documents by relevance to a query using a reranker model.
///
/// **Concurrent Request Limits:** Each organization has a per-model concurrent request limit (default: 64).
/// When the limit is reached, new requests will fail with 429 status code. Wait for in-flight requests to complete before retrying.
#[utoipa::path(
    post,
    path = "/v1/rerank",
    tag = "Rerank",
    request_body = crate::models::RerankRequest,
    responses(
        (status = 200, description = "Successful rerank", body = crate::models::RerankResponse, headers(("Inference-Id" = String, description = "Request id of the call, the same value as x-request-id"))),
        (status = 400, description = "Invalid request (empty documents, invalid model, etc.)", body = ErrorResponse),
        (status = 401, description = "Unauthorized (missing or invalid API key)", body = ErrorResponse),
        (status = 404, description = "Model not found", body = ErrorResponse),
        (status = 429, description = "Rate limited or overloaded — retry with backoff. Check error.type: rate_limit_exceeded or service_overloaded.", body = ErrorResponse),
        (status = 500, description = "Server error (billing failure, provider error)", body = ErrorResponse),
    ),
    security(("ApiKeyAuth" = []))
)]
pub async fn rerank(
    State(app_state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    Extension(body_hash): Extension<RequestBodyHash>,
    headers: header::HeaderMap,
    requested_model: RequestedModel,
    OpenAiJson(request): OpenAiJson<crate::models::RerankRequest>,
) -> axum::response::Response {
    requested_model.set(&request.model);
    debug!(
        "Rerank request: org={}, workspace={}",
        api_key.organization.id, api_key.workspace.id.0
    );

    // Extract and validate encryption headers before body validation so E2EE v4
    // outer envelopes without plaintext query/documents are validated strictly.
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
            tracing::error!("Failed to resolve model for rerank");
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

    // Convert API request to provider params
    let mut extra = std::collections::HashMap::new();
    insert_encryption_headers(&encryption_headers, &mut extra);

    let params = inference_providers::RerankParams {
        model: request.model.clone(),
        query: request.query.clone(),
        documents: request.documents.clone(),
        extra,
        raw_body: encryption_headers
            .is_e2ee_v4()
            .then(|| body_hash.body_bytes.clone()),
    };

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
        .try_rerank(organization_id, model_id, &request.model, params)
        .await
    {
        Ok(mut response) => {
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
                        "rerank",
                    )
                    .await;
                }
            } else if response.encrypted_response.is_none() {
                apply_rerank_response_options(&request, &mut response);
            }

            // Record usage for rerank SYNCHRONOUSLY to ensure billing accuracy
            // This is critical for revenue tracking and must complete before returning response
            let organization_id = api_key.organization.id.0;
            let workspace_id = api_key.workspace.id.0;
            let token_count = response
                .usage
                .as_ref()
                .map(|u| billing::reported_input_tokens(u.total_tokens, u.prompt_tokens))
                .unwrap_or(0);

            // Validate token count is reasonable (prevent provider misreporting)
            let token_count = billing::cap_reported_tokens(
                app_state.metrics_service.as_ref(),
                &request.model,
                organization_id,
                token_count,
                &billing::TokenAnomalyMessages {
                    overflow: "Provider returned unreasonable token count - capping to prevent billing errors. This may indicate provider misconfiguration or a bug.",
                    zero: "Provider returned zero tokens for rerank - no cost will be charged. This may indicate provider misconfiguration or incomplete response.",
                    anomaly: "Token count anomaly: Provider data quality issue detected. Recommendation: Check provider logs and configuration.",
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
            let usage_request = services::usage::RecordUsageServiceRequest {
                input_tokens: token_count,
                inference_id: Some(inference_id),
                stop_reason: Some(services::usage::StopReason::Completed),
                ..services::usage::RecordUsageServiceRequest::base(
                    services::usage::BillingIdentity {
                        organization_id,
                        workspace_id,
                        api_key_id,
                        model_id,
                    },
                    services::usage::ports::InferenceType::Rerank,
                )
            };

            // Record usage synchronously - this is billing-critical and must succeed
            // If usage recording fails, we must fail the request to prevent revenue loss
            if services::usage_sink::record(usage_request, usage_ticket, &model.model_name)
                .await
                .is_err()
            {
                tracing::error!(
                    "Failed to record rerank usage - blocking request to ensure billing accuracy"
                );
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
                    (StatusCode::OK, ResponseJson(response)).into_response()
                }
            } else {
                (StatusCode::OK, ResponseJson(response)).into_response()
            }
        }
        Err(e) => {
            if let services::completions::ports::CompletionError::E2eeReplay(msg) = e {
                tracing::warn!(model = %request.model, "Rerank E2EE replay rejected");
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
                    tracing::warn!("Concurrent request limit exceeded for rerank");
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
                        "Reranking failed. Please try again later.",
                    );
                    if classified.0.is_client_error() {
                        tracing::warn!(
                            model = %request.model,
                            upstream_status = status_code,
                            error_message_len = message.len(),
                            "Rerank rejected by upstream with client error"
                        );
                    } else {
                        tracing::error!(
                            model = %request.model,
                            upstream_status = status_code,
                            error_message_len = message.len(),
                            "Rerank provider error"
                        );
                    }
                    classified
                }
                services::completions::ports::CompletionError::InvalidModel(msg) => {
                    tracing::warn!("Rerank model not found");
                    (StatusCode::NOT_FOUND, "not_found_error", msg)
                }
                services::completions::ports::CompletionError::ServiceOverloaded(_) => {
                    tracing::warn!("Rerank service overloaded");
                    (
                        crate::routes::common::status_overloaded(),
                        "service_overloaded",
                        "All inference backends are overloaded. Please retry with exponential backoff.".to_string(),
                    )
                }
                _ => {
                    tracing::error!("Unexpected rerank error");
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "server_error",
                        "Reranking failed".to_string(),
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
