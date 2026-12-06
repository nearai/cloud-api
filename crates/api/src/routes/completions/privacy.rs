use super::*;

mod signatures;
use signatures::{PrivacyIdentity, PrivacyResponse};

/// Which privacy endpoint an error response is built for.
#[derive(Clone, Copy, Debug)]
enum PrivacyEndpoint {
    Classify,
    Redact,
}

impl PrivacyEndpoint {
    fn label(self) -> &'static str {
        match self {
            Self::Classify => "classify",
            Self::Redact => "redact",
        }
    }
}

/// Map a `try_privacy_classify` failure to the client-facing
/// `(status, error.type, error.message)` for `endpoint`.
fn privacy_error_parts(
    endpoint: PrivacyEndpoint,
    e: services::completions::ports::CompletionError,
) -> (StatusCode, &'static str, String) {
    use services::completions::ports::CompletionError;
    let label = endpoint.label();
    match e {
        CompletionError::RateLimitExceeded(msg) => {
            // Either the org's concurrent-request limit or a detector-side
            // 429; `try_privacy_classify` maps both to RateLimitExceeded.
            tracing::warn!(endpoint = label, "Privacy request rate limited");
            (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg)
        }
        CompletionError::ProviderError {
            status_code: 504, ..
        } => {
            // The detector passed its deadline; the work may still be
            // running upstream, so this is not retried and is reported as a
            // timeout rather than a generic failure.
            tracing::warn!(endpoint = label, "Privacy request timed out upstream");
            let message = match endpoint {
                PrivacyEndpoint::Classify => "Privacy classify request timed out. Please retry.",
                PrivacyEndpoint::Redact => "Privacy redact request timed out. Please retry.",
            };
            (
                StatusCode::GATEWAY_TIMEOUT,
                "gateway_timeout",
                message.to_string(),
            )
        }
        CompletionError::ProviderError {
            status_code,
            message,
        } => {
            // Upstream 4xx keeps its status (the client sent something the
            // model rejected, so retrying will not help); auth failures and
            // 5xx become a generic 500. `message` is the pool's sanitized
            // "PII detector returned HTTP N", never the upstream body.
            let failure_message = match endpoint {
                PrivacyEndpoint::Classify => {
                    "Privacy classify request failed. Please try again later."
                }
                PrivacyEndpoint::Redact => "Privacy redact request failed. Please try again later.",
            };
            let classified = super::embeddings::classify_provider_error_with(
                status_code,
                message.clone(),
                failure_message,
            );
            if classified.0.is_client_error() {
                tracing::warn!(
                    endpoint = label,
                    upstream_status = status_code,
                    error_message_len = message.len(),
                    "Privacy request rejected by upstream with client error"
                );
            } else {
                tracing::error!(
                    endpoint = label,
                    upstream_status = status_code,
                    error_message_len = message.len(),
                    "Privacy provider error"
                );
            }
            classified
        }
        CompletionError::InvalidModel(msg) => {
            tracing::warn!(endpoint = label, "Privacy model not found");
            (StatusCode::NOT_FOUND, "not_found_error", msg)
        }
        CompletionError::ServiceOverloaded(_) | CompletionError::UpstreamOverloaded { .. } => {
            // 429 + Retry-After (added by `privacy_error_response`).
            tracing::warn!(endpoint = label, "Privacy service overloaded");
            (
                crate::routes::common::status_overloaded(),
                "service_overloaded",
                "All inference backends are overloaded. Please retry with exponential backoff."
                    .to_string(),
            )
        }
        _ => {
            tracing::error!(endpoint = label, "Unexpected privacy endpoint error");
            let message = match endpoint {
                PrivacyEndpoint::Classify => "Privacy classify request failed",
                PrivacyEndpoint::Redact => "Privacy redact request failed",
            };
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                message.to_string(),
            )
        }
    }
}

fn privacy_error_response(
    endpoint: PrivacyEndpoint,
    e: services::completions::ports::CompletionError,
) -> axum::response::Response {
    use services::completions::ports::CompletionError;
    let retry_after = match &e {
        CompletionError::UpstreamOverloaded { retry_after_secs } => Some(*retry_after_secs),
        CompletionError::ServiceOverloaded(_) => Some(None),
        _ => None,
    }
    .map(crate::middleware::retry_after::retry_after_seconds);
    let (status_code, error_type, message) = privacy_error_parts(endpoint, e);
    let mut response = (
        status_code,
        ResponseJson(ErrorResponse::new(message, error_type.to_string())),
    )
        .into_response();
    if let Some(secs) = retry_after {
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, header::HeaderValue::from(secs));
    }
    response
}

/// The engine assigns its own request id: drop a client `rid` (SGLang) or
/// `request_id` (vLLM) from a classify body. Any other body is forwarded byte
/// for byte.
fn strip_client_request_ids(body: Bytes) -> Bytes {
    let Ok(serde_json::Value::Object(mut fields)) = serde_json::from_slice(&body) else {
        return body;
    };
    let removed_rid = fields.remove("rid").is_some();
    let removed_request_id = fields.remove("request_id").is_some();
    if !removed_rid && !removed_request_id {
        return body;
    }
    serde_json::to_vec(&fields).map_or(body, Bytes::from)
}

/// Upper bound on input tokens billed for one privacy call; larger provider
/// reports are treated as anomalies and capped.
const MAX_REASONABLE_PRIVACY_TOKENS: i32 = 1_000_000;

/// Bill one privacy call: clamp the provider-reported `token_sum` into
/// `[0, MAX_REASONABLE_PRIVACY_TOKENS]`, flag zero or oversized counts as
/// provider anomalies, and record the usage. Classify and redact share this
/// so their thresholds, anomaly metrics and billing cannot drift apart.
/// Returns an error when the billing identity or both bounded usage writes
/// fail, so no completed response advertises an unrecorded inference.
async fn settle_privacy_usage(
    app_state: &AppState,
    api_key: &AuthenticatedApiKey,
    model_id: Uuid,
    model_name: &str,
    endpoint: PrivacyEndpoint,
    token_sum: i64,
    identity: &PrivacyIdentity,
) -> Result<(), axum::response::Response> {
    let label = endpoint.label();
    let organization_id = api_key.organization.id.0;
    let mut token_count = token_sum.clamp(0, i32::MAX as i64) as i32;
    let mut token_anomaly_detected = false;

    if token_count > MAX_REASONABLE_PRIVACY_TOKENS {
        tracing::error!(
            endpoint = label,
            token_count = token_count,
            max_expected = MAX_REASONABLE_PRIVACY_TOKENS,
            model = %model_name,
            organization_id = %organization_id,
            "Provider returned unreasonable token count for privacy endpoint - capping"
        );
        token_anomaly_detected = true;
        let model_tag = format!("model:{}", model_name);
        let reason_tag = format!(
            "reason:{}",
            services::metrics::consts::REASON_TOKEN_OVERFLOW
        );
        let anomaly_tags = [model_tag.as_str(), reason_tag.as_str()];
        app_state.metrics_service.record_count(
            services::metrics::consts::METRIC_PROVIDER_TOKEN_ANOMALIES,
            1,
            &anomaly_tags,
        );
        token_count = MAX_REASONABLE_PRIVACY_TOKENS;
    }

    if token_count == 0 {
        tracing::warn!(
            endpoint = label,
            model = %model_name,
            organization_id = %organization_id,
            "Provider returned zero tokens for privacy endpoint"
        );
        token_anomaly_detected = true;
        let model_tag = format!("model:{}", model_name);
        let reason_tag = format!("reason:{}", services::metrics::consts::REASON_MISSING_USAGE);
        let zero_tokens_tags = [model_tag.as_str(), reason_tag.as_str()];
        app_state.metrics_service.record_count(
            services::metrics::consts::METRIC_PROVIDER_ZERO_TOKENS,
            1,
            &zero_tokens_tags,
        );
    }

    if token_anomaly_detected {
        tracing::info!(
            endpoint = label,
            model = %model_name,
            organization_id = %organization_id,
            final_token_count = token_count,
            "Token count anomaly: Provider data quality issue detected. Recommendation: Check provider logs and configuration."
        );
    }

    billing::require_positive_units(token_count)?;

    let api_key_id = match Uuid::parse_str(&api_key.api_key.id.0) {
        Ok(id) => id,
        Err(_) => {
            tracing::error!("Invalid API key ID for usage tracking");
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to record usage".to_string(),
                    "server_error".to_string(),
                )),
            )
                .into_response());
        }
    };

    let usage_request = services::usage::RecordUsageServiceRequest {
        budget_id: None,
        organization_id,
        workspace_id: api_key.workspace.id.0,
        api_key_id,
        model_id,
        input_tokens: token_count,
        output_tokens: 0,
        cache_read_tokens: 0,
        cache_write: None,
        profiled_cache_write_tokens: 0,
        requested_service_tier: None,
        provider_service_tier: None,
        // Redact reuses the privacy-filter classifier under the hood, so
        // both endpoints bill as PrivacyClassify. Distinguishing them in
        // analytics would need a separate InferenceType variant.
        inference_type: services::usage::ports::InferenceType::PrivacyClassify,
        ttft_ms: None,
        avg_itl_ms: None,
        inference_id: Some(identity.inference_id),
        provider_request_id: identity.response_id.clone(),
        stop_reason: Some(services::usage::StopReason::Completed),
        response_id: None,
        image_count: None,
        discount: None,
        provider_attribution: services::usage::ProviderAttribution::default(),
        dedupe_on_conflict: true,
    };

    record_usage_before_response(
        app_state.usage_service.clone(),
        usage_request,
        endpoint.label(),
        identity.minted_inference_id,
        model_name,
    )
    .await?;

    Ok(())
}

/// Privacy classification endpoint (passthrough)
///
/// Proxies privacy classification requests to a token-classification model
/// (e.g. `openai/privacy-filter`) that returns PII spans with categories and scores.
/// Only the `model` field is read from the request for routing; the rest is forwarded as-is.
///
/// These documentation-only types approximate the request and response bodies
/// for OpenAPI schema generation. The runtime handler still accepts a raw
/// `Bytes` body and forwards it transparently to the provider.
#[derive(utoipa::ToSchema, serde::Serialize, serde::Deserialize)]
struct PrivacyClassifyRequestDoc {
    /// ID of the model to use for privacy classification.
    model: String,
    /// Text or list of texts to classify. Either a string or array of strings.
    #[serde(default)]
    input: serde_json::Value,
    /// Optional minimum confidence score for returned spans (0.0–1.0).
    #[serde(default)]
    threshold: Option<f64>,
}

#[derive(utoipa::ToSchema, serde::Serialize, serde::Deserialize)]
struct PrivacyClassifyResponseDoc {
    /// Upstream response ID; use this ID at /v1/signature/{id}.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    /// Model identifier that produced the classification.
    #[serde(default)]
    model: String,
    /// Per-input classification results; each entry contains `spans` and per-input `usage`.
    #[serde(default)]
    data: serde_json::Value,
}

#[utoipa::path(
    post,
    path = "/v1/privacy/classify",
    tag = "Privacy",
    request_body = PrivacyClassifyRequestDoc,
    responses(
        (status = 200, description = "Classification supports a Gateway receipt keyed by a valid upstream id. Inference-Id is the request id of the call.", body = PrivacyClassifyResponseDoc, headers(("Inference-Id" = String, description = "Request id of the call, the same value as x-request-id"))),
        (status = 400, description = "Invalid request", body = ErrorResponse),
        (status = 401, description = "Unauthorized", body = ErrorResponse),
        (status = 404, description = "Model not found", body = ErrorResponse),
        (status = 429, description = "Rate limited or overloaded — retry with backoff. Check error.type: rate_limit_exceeded or service_overloaded.", body = ErrorResponse, headers(("Retry-After" = u64, description = "Seconds to wait before retrying"))),
        (status = "4XX", description = "Request rejected by the privacy-filter model; the upstream 4xx status is kept. error.type: invalid_request_error", body = ErrorResponse),
        (status = 500, description = "Server error", body = ErrorResponse),
        (status = 504, description = "The privacy-filter model did not finish in time. error.type: gateway_timeout", body = ErrorResponse)
    ),
    security(
        ("api_key" = [])
    )
)]
pub async fn privacy_classify(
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

    let model_name = match serde_json::from_slice::<ModelExtract>(&body) {
        Ok(extract) => extract.model,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                ResponseJson(ErrorResponse::new(
                    format!("Invalid request body: {e}"),
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
    };
    requested_model.set(&model_name);

    debug!(
        "Privacy classify request: model={}, org={}, workspace={}",
        model_name, api_key.organization.id, api_key.workspace.id.0
    );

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
            tracing::error!("Failed to resolve model for privacy classify");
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

    let encryption_headers = match crate::routes::common::validate_encryption_headers_with_policy(
        &headers,
        app_state.config.min_e2ee_version,
        Some(app_state.metrics_service.as_ref()),
    ) {
        Ok(headers) => headers,
        Err(err) => return err.into_response(),
    };
    if encryption_headers.is_e2ee_v4() {
        return (
            StatusCode::BAD_REQUEST,
            ResponseJson(ErrorResponse::new(
                "E2EE v4 is not supported on privacy endpoints".to_string(),
                "unsupported_encryption_version".to_string(),
            )),
        )
            .into_response();
    }
    let mut extra = std::collections::HashMap::new();
    insert_encryption_headers(&encryption_headers, &mut extra);

    match app_state
        .completion_service
        .try_privacy_classify(
            organization_id,
            model_id,
            &model_name,
            strip_client_request_ids(body),
            extra,
        )
        .await
    {
        Ok(response_bytes) => {
            // Sum every entry's input_tokens for billing. Saturating so a
            // provider returning huge or many counts cannot wrap before the
            // MAX_REASONABLE_TOKENS check below.
            let token_sum_i64: i64 = services::auto_redact::parse_usage_entries(&response_bytes)
                .iter()
                .fold(0i64, |acc, e| acc.saturating_add(e.input_tokens));
            let identity = PrivacyIdentity::from_response(&response_bytes);
            signatures::finalize(
                app_state,
                api_key,
                model_id,
                model_name,
                PrivacyEndpoint::Classify,
                token_sum_i64,
                PrivacyResponse {
                    identity,
                    request_hash: body_hash.hash,
                    body: response_bytes,
                },
            )
            .await
        }
        Err(e) => privacy_error_response(PrivacyEndpoint::Classify, e),
    }
}

/// Privacy redaction endpoint
///
/// Sends each input text through the privacy-filter model and returns it
/// rewritten with realistic-looking dummies in place of detected PII
/// (e.g. `redacted1@example.com`, `+1-555-0100`, `Redacted001`). Useful as
/// a one-shot sanitizer ahead of calling a third-party LLM. The original
/// PII is **never** echoed back; only the redacted form is returned.
///
/// Internally this is a `/v1/privacy/classify` call plus local span-apply
/// — same billing (one input_tokens charge per input), same concurrency
/// limits, same model routing.
#[derive(utoipa::ToSchema, serde::Serialize, serde::Deserialize)]
struct PrivacyRedactRequestDoc {
    /// ID of the model to use for redaction (typically `openai/privacy-filter`).
    model: String,
    /// Text or list of texts to redact. Either a string or array of strings.
    #[serde(default)]
    input: serde_json::Value,
    /// Optional minimum confidence score for redacted spans (0.0–1.0).
    #[serde(default)]
    threshold: Option<f64>,
}

#[derive(utoipa::ToSchema, serde::Serialize, serde::Deserialize)]
struct PrivacyRedactDataEntryDoc {
    /// Index of this entry into the input list (matches input order).
    index: usize,
    /// Input text rewritten with placeholders in place of detected PII.
    redacted: String,
    /// Per-input usage (input_tokens billed for this entry).
    #[serde(default)]
    usage: serde_json::Value,
}

#[derive(utoipa::ToSchema, serde::Serialize, serde::Deserialize)]
struct PrivacyRedactResponseDoc {
    /// Upstream response ID; use this ID at /v1/signature/{id}.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    /// Model identifier that produced the redaction.
    #[serde(default)]
    model: String,
    /// Per-input redaction results.
    data: Vec<PrivacyRedactDataEntryDoc>,
}

#[utoipa::path(
    post,
    path = "/v1/privacy/redact",
    tag = "Privacy",
    request_body = PrivacyRedactRequestDoc,
    responses(
        (status = 200, description = "Redacted text supports a Gateway receipt keyed by a valid upstream id. Inference-Id is the request id of the call.", body = PrivacyRedactResponseDoc, headers(("Inference-Id" = String, description = "Request id of the call, the same value as x-request-id"))),
        (status = 400, description = "Invalid request", body = ErrorResponse),
        (status = 401, description = "Unauthorized", body = ErrorResponse),
        (status = 404, description = "Model not found", body = ErrorResponse),
        (status = 429, description = "Rate limited or overloaded — retry with backoff. Check error.type: rate_limit_exceeded or service_overloaded.", body = ErrorResponse, headers(("Retry-After" = u64, description = "Seconds to wait before retrying"))),
        (status = "4XX", description = "Request rejected by the privacy-filter model; the upstream 4xx status is kept. error.type: invalid_request_error", body = ErrorResponse),
        (status = 500, description = "Server error", body = ErrorResponse),
        (status = 504, description = "The privacy-filter model did not finish in time. error.type: gateway_timeout", body = ErrorResponse)
    ),
    security(
        ("api_key" = [])
    )
)]
pub async fn privacy_redact(
    State(app_state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    Extension(body_hash): Extension<RequestBodyHash>,
    headers: header::HeaderMap,
    requested_model: RequestedModel,
    body: Bytes,
) -> axum::response::Response {
    #[derive(serde::Deserialize)]
    struct RedactRequest {
        model: String,
        #[serde(default)]
        input: serde_json::Value,
        #[serde(default)]
        threshold: Option<f64>,
    }

    let parsed = match serde_json::from_slice::<RedactRequest>(&body) {
        Ok(req) => req,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                ResponseJson(ErrorResponse::new(
                    format!("Invalid request body: {e}"),
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
    };

    // Normalize input into Vec<String>. Accept either a single string or
    // an array of strings — matches the privacy-filter request shape and
    // the classify endpoint's behavior.
    let texts: Vec<String> = match &parsed.input {
        serde_json::Value::String(s) => vec![s.clone()],
        serde_json::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                match item.as_str() {
                    Some(s) => out.push(s.to_string()),
                    None => {
                        return (
                            StatusCode::BAD_REQUEST,
                            ResponseJson(ErrorResponse::new(
                                format!("input[{i}] must be a string"),
                                "invalid_request_error".to_string(),
                            )),
                        )
                            .into_response();
                    }
                }
            }
            out
        }
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                ResponseJson(ErrorResponse::new(
                    "input must be a string or array of strings".to_string(),
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
    };

    if texts.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            ResponseJson(ErrorResponse::new(
                "input must not be empty".to_string(),
                "invalid_request_error".to_string(),
            )),
        )
            .into_response();
    }

    if let Some(t) = parsed.threshold {
        // Boundary validation: range-check before forwarding upstream so a
        // bad value surfaces as a 400 here, not a confusing 5xx from the
        // model. NaN must be rejected explicitly — `0.0..=1.0` would let
        // it slip through because all comparisons against NaN are false
        // (so `!contains` is false too).
        if t.is_nan() || !(0.0..=1.0).contains(&t) {
            return (
                StatusCode::BAD_REQUEST,
                ResponseJson(ErrorResponse::new(
                    "threshold must be a number in [0.0, 1.0]".to_string(),
                    "invalid_request_error".to_string(),
                )),
            )
                .into_response();
        }
    }

    let model_name = parsed.model;
    requested_model.set(&model_name);

    debug!(
        "Privacy redact request: model={}, org={}, workspace={}, n_inputs={}",
        model_name,
        api_key.organization.id,
        api_key.workspace.id.0,
        texts.len()
    );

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
            tracing::error!("Failed to resolve model for privacy redact");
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

    let encryption_headers = match crate::routes::common::validate_encryption_headers_with_policy(
        &headers,
        app_state.config.min_e2ee_version,
        Some(app_state.metrics_service.as_ref()),
    ) {
        Ok(headers) => headers,
        Err(err) => return err.into_response(),
    };
    if encryption_headers.is_e2ee_v4() {
        return (
            StatusCode::BAD_REQUEST,
            ResponseJson(ErrorResponse::new(
                "E2EE v4 is not supported on privacy endpoints".to_string(),
                "unsupported_encryption_version".to_string(),
            )),
        )
            .into_response();
    }
    let mut extra = std::collections::HashMap::new();
    insert_encryption_headers(&encryption_headers, &mut extra);

    // Forward a normalized classify request to the upstream model. We
    // deliberately rebuild the body rather than passing the client body
    // through: the redact endpoint accepts the same wire shape as classify,
    // but we want a single canonical form (array input) for the upstream
    // call so downstream parsing always yields one data entry per text.
    //
    // Threshold passes through verbatim — only include it if the client
    // sent one. Injecting a default here would diverge from /privacy/classify
    // (which is a pure passthrough and lets the model pick its own default).
    let mut upstream_body = serde_json::json!({
        "model": &model_name,
        "input": &texts,
    });
    if let Some(t) = parsed.threshold {
        upstream_body["threshold"] = serde_json::json!(t);
    }
    let upstream_bytes = match serde_json::to_vec(&upstream_body) {
        Ok(b) => bytes::Bytes::from(b),
        Err(_) => {
            tracing::error!("Failed to encode upstream redact body");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to encode upstream request".to_string(),
                    "server_error".to_string(),
                )),
            )
                .into_response();
        }
    };

    let response_bytes = match app_state
        .completion_service
        .try_privacy_classify(
            organization_id,
            model_id,
            &model_name,
            upstream_bytes,
            extra,
        )
        .await
    {
        Ok(b) => b,
        Err(e) => return privacy_error_response(PrivacyEndpoint::Redact, e),
    };

    // Apply spans locally. `apply_detected_spans` only does in-process work
    // (JSON parse + UTF-8 boundary checks), so only `Internal` can fire here
    // — handle every variant uniformly as a 500.
    let redacted = match services::auto_redact::apply_detected_spans(&texts, &response_bytes) {
        Ok(r) => r,
        Err(_) => {
            tracing::error!("Privacy redact apply failed");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to apply redactions".to_string(),
                    "server_error".to_string(),
                )),
            )
                .into_response();
        }
    };

    // Pull per-entry usage from the upstream response (same shape as
    // classify) so we can both bill the org and surface per-entry
    // input_tokens to the client.
    // Accumulate per index. The detector may split one input's detections
    // across several entries with the same `index` (see
    // `auto_redact::detect::parse_response`); each entry's usage is real
    // work, so sum them — as /privacy/classify does for this same upstream
    // call — and surface the per-input total. Out-of-range indexes and
    // negative counts are dropped.
    let mut per_index_tokens: std::collections::HashMap<usize, i64> =
        std::collections::HashMap::new();
    for entry in services::auto_redact::parse_usage_entries(&response_bytes) {
        let Some(index) = entry.index.filter(|i| *i < texts.len()) else {
            continue;
        };
        let total = per_index_tokens.entry(index).or_insert(0);
        *total = total.saturating_add(entry.input_tokens);
    }
    let token_sum_i64: i64 = per_index_tokens
        .values()
        .fold(0i64, |acc, t| acc.saturating_add(*t));
    let identity = PrivacyIdentity::from_response(&response_bytes);

    let data: Vec<serde_json::Value> = redacted
        .into_iter()
        .enumerate()
        .map(|(idx, redacted_text)| {
            let usage_json = per_index_tokens
                .get(&idx)
                .map(|t| serde_json::json!({ "input_tokens": t }))
                .unwrap_or_else(|| serde_json::json!({}));
            serde_json::json!({
                "index": idx,
                "redacted": redacted_text,
                "usage": usage_json,
            })
        })
        .collect();

    let mut body = serde_json::json!({
        "model": model_name,
        "data": data,
    });
    // This is the classifier's response ID, also used for receipt lookup and
    // derived billing. Do not replace it with a separate redaction ID.
    if let Some(id) = &identity.response_id {
        body["id"] = serde_json::Value::String(id.clone());
    }
    let body_bytes = match serde_json::to_vec(&body) {
        Ok(b) => b,
        Err(_) => {
            tracing::error!("Failed to encode privacy redact response");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to encode response".to_string(),
                    "server_error".to_string(),
                )),
            )
                .into_response();
        }
    };

    signatures::finalize(
        app_state,
        api_key,
        model_id,
        model_name,
        PrivacyEndpoint::Redact,
        token_sum_i64,
        PrivacyResponse {
            identity,
            request_hash: body_hash.hash,
            body: Bytes::from(body_bytes),
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use services::completions::ports::CompletionError;

    #[test]
    fn classify_body_drops_client_request_ids_only() {
        let stripped = strip_client_request_ids(Bytes::from_static(
            br#"{"model":"m","input":["a"],"rid":"x","request_id":"y","threshold":0.5}"#,
        ));
        let value: serde_json::Value = serde_json::from_slice(&stripped).unwrap();
        assert_eq!(
            value,
            serde_json::json!({"model": "m", "input": ["a"], "threshold": 0.5})
        );

        let untouched = Bytes::from_static(br#"{"model":"m",  "input":"a"}"#);
        assert_eq!(strip_client_request_ids(untouched.clone()), untouched);
    }

    fn parts(endpoint: PrivacyEndpoint, e: CompletionError) -> (u16, &'static str, String) {
        let (status, ty, msg) = privacy_error_parts(endpoint, e);
        (status.as_u16(), ty, msg)
    }

    #[test]
    fn rate_limit_is_429_for_both_endpoints() {
        for endpoint in [PrivacyEndpoint::Classify, PrivacyEndpoint::Redact] {
            assert_eq!(
                parts(
                    endpoint,
                    CompletionError::RateLimitExceeded("slow down".into())
                ),
                (429, "rate_limit_error", "slow down".to_string())
            );
        }
    }

    #[test]
    fn invalid_model_is_404_for_both_endpoints() {
        for endpoint in [PrivacyEndpoint::Classify, PrivacyEndpoint::Redact] {
            assert_eq!(
                parts(
                    endpoint,
                    CompletionError::InvalidModel("no such model".into())
                ),
                (404, "not_found_error", "no such model".to_string())
            );
        }
    }

    /// Redact used to answer 503 here, which its OpenAPI doc never declared
    /// and which gateways count as downtime. Both endpoints now follow the
    /// codebase convention (`status_overloaded()`, 429) with one message.
    #[test]
    fn overloaded_is_429_for_both_endpoints() {
        for endpoint in [PrivacyEndpoint::Classify, PrivacyEndpoint::Redact] {
            assert_eq!(
                parts(endpoint, CompletionError::ServiceOverloaded("busy".into())),
                (
                    429,
                    "service_overloaded",
                    "All inference backends are overloaded. Please retry with exponential backoff."
                        .to_string()
                )
            );
        }
    }

    /// The 429 carries a `Retry-After`: the upstream value when it gave one,
    /// else the default, clamped to the maximum.
    #[test]
    fn overloaded_429_carries_retry_after_for_both_endpoints() {
        for endpoint in [PrivacyEndpoint::Classify, PrivacyEndpoint::Redact] {
            for (err, retry_after) in [
                (
                    CompletionError::UpstreamOverloaded {
                        retry_after_secs: Some(4),
                    },
                    "4",
                ),
                (
                    CompletionError::UpstreamOverloaded {
                        retry_after_secs: None,
                    },
                    "2",
                ),
                (
                    CompletionError::UpstreamOverloaded {
                        retry_after_secs: Some(0),
                    },
                    "1",
                ),
                (
                    CompletionError::UpstreamOverloaded {
                        retry_after_secs: Some(86_400),
                    },
                    "30",
                ),
                (CompletionError::ServiceOverloaded("busy".into()), "2"),
            ] {
                let label = format!("{endpoint:?} {err:?}");
                let response = privacy_error_response(endpoint, err);
                assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS, "{label}");
                assert_eq!(
                    response.headers().get(header::RETRY_AFTER).unwrap(),
                    retry_after,
                    "{label}"
                );
            }
        }
    }

    #[test]
    fn upstream_timeout_is_504_without_retry_after() {
        for (endpoint, message) in [
            (
                PrivacyEndpoint::Classify,
                "Privacy classify request timed out. Please retry.",
            ),
            (
                PrivacyEndpoint::Redact,
                "Privacy redact request timed out. Please retry.",
            ),
        ] {
            let err = || CompletionError::ProviderError {
                status_code: 504,
                message: "PII detector returned HTTP 504".into(),
            };
            assert_eq!(
                parts(endpoint, err()),
                (504, "gateway_timeout", message.to_string())
            );
            let response = privacy_error_response(endpoint, err());
            assert!(response.headers().get(header::RETRY_AFTER).is_none());
        }
    }

    /// Every ProviderError used to come back as `server_error` "try again
    /// later", even for an upstream 4xx caused by the client's own payload
    /// (classify forwards the body verbatim). It now goes through the same
    /// classification as embeddings: 4xx keeps its status as
    /// `invalid_request_error` (404 as `not_found_error`), while auth
    /// failures and 5xx collapse to a generic 500.
    #[test]
    fn provider_error_keeps_client_status_and_masks_the_rest() {
        let msg = |s: u16| format!("PII detector returned HTTP {s}");
        for (endpoint, generic) in [
            (
                PrivacyEndpoint::Classify,
                "Privacy classify request failed. Please try again later.",
            ),
            (
                PrivacyEndpoint::Redact,
                "Privacy redact request failed. Please try again later.",
            ),
        ] {
            for (status, expected) in [
                (400u16, (400u16, "invalid_request_error", msg(400))),
                (422, (422, "invalid_request_error", msg(422))),
                (404, (404, "not_found_error", msg(404))),
                (401, (500, "server_error", generic.to_string())),
                (407, (500, "server_error", generic.to_string())),
                (500, (500, "server_error", generic.to_string())),
                (502, (500, "server_error", generic.to_string())),
            ] {
                assert_eq!(
                    parts(
                        endpoint,
                        CompletionError::ProviderError {
                            status_code: status,
                            message: msg(status),
                        }
                    ),
                    expected,
                    "{endpoint:?} upstream {status}"
                );
            }
        }
    }

    #[test]
    fn other_errors_are_500_server_error() {
        assert_eq!(
            parts(
                PrivacyEndpoint::Classify,
                CompletionError::InternalError("boom".into())
            ),
            (
                500,
                "server_error",
                "Privacy classify request failed".to_string()
            )
        );
        assert_eq!(
            parts(
                PrivacyEndpoint::Redact,
                CompletionError::InvalidParams("bad".into())
            ),
            (
                500,
                "server_error",
                "Privacy redact request failed".to_string()
            )
        );
    }
}
