use super::*;

/// Text similarity scoring endpoint
///
/// Scores the similarity between two texts using a scoring/ranking model.
///
/// **Concurrent Request Limits:** A request over the organization's concurrent request limit
/// fails with 429 status code. Wait for in-flight requests to complete before retrying.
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
#[expect(
    clippy::too_many_lines,
    reason = "validation, dispatch, error mapping and usage share one handler"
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
        api_key.organization_id, api_key.workspace_id
    );

    // Extract and validate encryption headers before body validation so E2EE v4
    // outer envelopes without plaintext text_1/text_2 are validated strictly.
    let encryption_headers =
        match check_encryption_envelope(&app_state, &headers, &body_hash.body_bytes) {
            Ok(headers) => headers,
            Err(response) => return response,
        };
    if !encryption_headers.is_e2ee_v4() {
        if let Err(error) = request.validate() {
            return (
                StatusCode::BAD_REQUEST,
                ResponseJson(ErrorResponse::new(
                    error,
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
    }

    // Resolve model to get UUID for usage tracking - fail fast if not found
    // Models must be registered in the database to be available for use
    let model = match find_model(&app_state, api_key.organization_id, &request.model, "score").await
    {
        Ok(model) => model,
        Err(response) => return response,
    };
    if encryption_headers.is_e2ee_v4() {
        if let Err(err) = crate::routes::common::require_attestation_for_v4(
            model.attestation_supported,
            &request.model,
        ) {
            return err.into_response();
        }
    }
    let organization_id = api_key.organization_id;

    // Taken before the provider is called: a request without one is refused.
    let usage_ticket = match require_usage_ticket(organization_id) {
        Ok(ticket) => ticket,
        Err(response) => return response,
    };

    match app_state
        .completion_service
        .try_score(body_hash.hash.clone(), {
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
        })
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
            let organization_id = api_key.organization_id;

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

            let usage_request = services::usage::ports::RecordUsageServiceRequest {
                input_tokens: token_count,
                stop_reason: Some(services::usage::StopReason::Completed),
                ..services::usage::ports::RecordUsageServiceRequest::base(
                    organization_id,
                    services::usage::ports::InferenceType::Score,
                )
            };

            if let Err(response) = record_usage_before_response(
                usage_request,
                "Score",
                usage_ticket,
                &model.model_name,
                app_state.usage_recording_limit,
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
        Err(error) => ranking_error_response(
            RankingRoute::Score,
            error,
            &request.model,
            &encryption_headers,
        ),
    }
}
