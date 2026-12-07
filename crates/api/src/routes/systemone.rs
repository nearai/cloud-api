//! TypeSafe-compatible typed decisions, with the same billing and trust policy
//! for external and self-hosted providers.
use crate::{
    middleware::{auth::AuthenticatedApiKey, RequestBodyHash, RequestedModel},
    models::ErrorResponse,
    routes::{api::AppState, common, completions, extractors::OpenAiJson},
};
use axum::{
    body::Body,
    extract::{Extension, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use inference_providers::tracing_context::without_tracing_context;
use inference_providers::{
    CompletionError, ProviderSource, ProviderTier, ServingProvider, SystemOneRequest,
    SystemOneResponse,
};
use services::{
    attestation::SignatureKind,
    completions::hash_inference_id_to_uuid,
    models::{ModelCaller, ModelsError},
    usage::{InferenceType, ProviderAttribution, RecordUsageServiceRequest, StopReason},
};
use sha2::{Digest, Sha256};
use uuid::Uuid;

pub const HEADER_GENERATION_ID: &str = "x-generation-id";

#[utoipa::path(
    post,
    path = "/v1/systemone",
    tag = "Decisions",
    request_body = SystemOneRequest,
    params(
        ("x-model-pub-key" = Option<String>, Header, description = "Signing public key from the model attestation, used for plaintext routing")
    ),
    responses(
        (status = 200, description = "Typed decisions. X-Generation-Id identifies the receipt at /v1/signature/{id}; Inference-Id identifies billing usage.", body = SystemOneResponse),
        (status = 400, description = "Invalid request or model modality", body = ErrorResponse),
        (status = 401, description = "Authentication required", body = ErrorResponse),
        (status = 421, description = "Selected model signing key is unavailable", body = ErrorResponse),
        (status = 429, description = "Rate or concurrency limit", body = ErrorResponse),
        (status = 502, description = "Invalid provider response", body = ErrorResponse),
        (status = 500, description = "Internal billing or finalization error", body = ErrorResponse)
    ),
    security(("ApiKeyAuth" = []))
)]
pub async fn systemone(
    State(state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    Extension(body_hash): Extension<RequestBodyHash>,
    headers: HeaderMap,
    requested_model: RequestedModel,
    OpenAiJson(mut request): OpenAiJson<SystemOneRequest>,
) -> Response {
    requested_model.set(&request.model);
    if let Err(message) = request.validate() {
        return error(StatusCode::BAD_REQUEST, message);
    }
    let encryption = match common::validate_encryption_headers(&headers) {
        Ok(value) => value,
        Err(response) => return response.into_response(),
    };
    // A model public key selects the signer without enabling encryption.
    if encryption.signing_algo.is_some()
        || encryption.client_pub_key.is_some()
        || encryption.encryption_version.is_some()
        || encryption.encrypt_all_fields.is_some()
    {
        return error(
            StatusCode::BAD_REQUEST,
            "Encryption headers are unavailable for System One",
        );
    }
    let model = match state
        .models_service
        .resolve_and_get_model(
            &request.model,
            ModelCaller::Organization(api_key.organization.id.0),
        )
        .await
    {
        Ok(model) => model,
        Err(ModelsError::NotFound(_) | ModelsError::InvalidParams(_)) => {
            return error(StatusCode::BAD_REQUEST, "Unknown or inactive model");
        }
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "Failed to resolve model"),
    };
    if let Err(message) = model.validate_endpoint(services::models::InferenceEndpoint::SystemOne) {
        return error(StatusCode::BAD_REQUEST, message);
    }
    let alias = if request.model != model.model_name {
        if common::no_aliasing_requested(&headers) {
            return error(
                StatusCode::BAD_REQUEST,
                "Model alias resolution is disabled for this request",
            );
        }
        // The warning belongs in a header: changing the body would break signatures.
        match HeaderValue::from_str(&format!("{} -> {}", request.model, model.model_name)) {
            Ok(value) => Some(value),
            Err(_) => return error(StatusCode::BAD_REQUEST, "Invalid model alias"),
        }
    } else {
        None
    };
    request.model = model.model_name.clone();
    let long_context_allowed = match state
        .completion_service
        .try_long_context_allowed(api_key.organization.id.0, &model.model_name)
        .await
    {
        Ok(allowed) => allowed,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse::new(
                    "Internal error".to_string(),
                    "internal_server_error".to_string(),
                )),
            )
                .into_response();
        }
    };
    if let Some(limit) = state
        .inference_provider_pool
        .systemone_long_context_limit_exceeded(&request, long_context_allowed)
    {
        tracing::info!(
            model = %model.model_name,
            limit,
            "Rejected a System One request above the organization's long-context limit"
        );
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse::from(
                services::completions::CompletionError::ContextLengthExceeded { limit },
            )),
        )
            .into_response();
    }
    let api_key_id = match Uuid::parse_str(&api_key.api_key.id.0) {
        Ok(id) => id,
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "Invalid billing context"),
    };
    let slot = match state
        .completion_service
        .acquire_concurrent_slot(api_key.organization.id.0, model.id, &model.model_name)
        .await
    {
        Ok(slot) => slot,
        Err(services::completions::CompletionError::RateLimitExceeded(message)) => {
            return error(StatusCode::TOO_MANY_REQUESTS, &message);
        }
        Err(err) => {
            return error(
                common::map_domain_error_to_status(&err),
                "Failed to acquire concurrency slot",
            )
        }
    };
    let metadata = match serde_json::to_value(&request) {
        Ok(value) => value,
        Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "Cannot estimate request"),
    };
    let features =
        services::usage::budget::UsageFeatures::measure_json(InferenceType::Decisions, &metadata);
    let budget =
        match common::usage_execution(&state, &api_key, model.id, features.with_model(&model)) {
            Ok(budget) => budget,
            Err(response) => return response.into_response(),
        };
    // System One backends receive no tenant ids: the inference call and the
    // signature fetch in `finalize` both run with the tracing context cleared.
    let served = match budget
        .run(without_tracing_context(
            state.inference_provider_pool.systemone_with_attribution(
                request,
                body_hash.hash.clone(),
                encryption.model_pub_key.as_deref(),
                !api_key.organization.fallback_enabled(),
                long_context_allowed,
            ),
        ))
        .await
    {
        Ok(response) => response,
        Err(err) => {
            tracing::warn!(model = %model.model_name, "System One inference failed");
            return provider_error(err);
        }
    };
    // Once inference succeeds, finalize billing and signature pins even if the
    // client disconnects while waiting for persistence.
    let signature_owner = api_key.signature_owner();
    // The finalizer runs in its own task: the signature write needs the caller's key.
    let caller_credential = services::caller_credential::current_caller_credential();
    let finalize = services::detached::spawn_tracked(without_tracing_context(
        services::caller_credential::with_optional_caller_credential(
            caller_credential,
            async move {
                let _slot = slot;
                let decision_id = &served.decision_id;
                let minted_inference_id = services::usage_sink::mint();
                let inference_id =
                    minted_inference_id.unwrap_or_else(|| hash_inference_id_to_uuid(decision_id));
                let usage = &served.response.response.usage;
                let usage_request = RecordUsageServiceRequest {
                    budget_id: budget.id().await.ok().flatten(),
                    input_tokens: usage.input_tokens,
                    output_tokens: usage.output_tokens,
                    inference_id: Some(inference_id),
                    provider_request_id: Some(decision_id.clone()),
                    stop_reason: Some(StopReason::Completed),
                    provider_attribution: served.provider_attribution,
                    ..RecordUsageServiceRequest::base(
                        services::usage::BillingIdentity {
                            organization_id: api_key.organization.id.0,
                            workspace_id: api_key.workspace.id.0,
                            api_key_id,
                            model_id: model.id,
                        },
                        InferenceType::Decisions,
                    )
                };
                let signature = async {
                    let result = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                        match served.signature_kind {
                            SignatureKind::ProviderTee => {
                                state
                                    .attestation_service
                                    .store_stream_chat_signature_from_provider(
                                        signature_owner,
                                        decision_id,
                                    )
                                    .await
                            }
                            SignatureKind::Gateway => {
                                state
                                    .attestation_service
                                    .store_chat_signature_and_unpin(
                                        signature_owner,
                                        decision_id,
                                        body_hash.hash,
                                        hex::encode(Sha256::digest(&served.response.raw_bytes)),
                                    )
                                    .await
                            }
                        }
                    })
                    .await;
                    // The provider helper bounds fetching, but its database write can
                    // stall. Always release the affinity pin even if the outer budget
                    // cancels that write or the gateway helper's own cleanup.
                    state
                        .attestation_service
                        .release_chat_signature_pin(decision_id)
                        .await;
                    if !matches!(result, Ok(Ok(()))) {
                        tracing::error!("System One signature finalization failed or timed out");
                    }
                };
                // The signature is stored first: it leaves in the usage message of this response.
                signature.await;
                if let Err(response) = completions::record_usage_before_response(
                    state.usage_service,
                    usage_request,
                    "System One",
                    minted_inference_id,
                    &model.model_name,
                )
                .await
                {
                    return response;
                }
                let tier = serving_from_attribution(&served.provider_attribution).label();
                let mut response = Response::builder()
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(HEADER_GENERATION_ID, decision_id)
                    .header(completions::HEADER_INFERENCE_ID, inference_id.to_string())
                    .header("x-serving-provider", tier)
                    .header(
                        header::ACCESS_CONTROL_EXPOSE_HEADERS,
                        "X-Generation-Id, Inference-Id, X-Serving-Provider, X-Model-Alias-Resolved",
                    );
                if let Some(alias) = alias {
                    response = response.header(common::HEADER_MODEL_ALIAS_RESOLVED, alias);
                }
                response
                    .body(Body::from(served.response.raw_bytes))
                    .expect("validated System One response headers")
            },
        ),
    ));
    finalize.await.unwrap_or_else(|_| {
        error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Failed to finalize inference",
        )
    })
}

fn error(status: StatusCode, message: &str) -> Response {
    let kind = if status == StatusCode::TOO_MANY_REQUESTS {
        "rate_limit_exceeded"
    } else if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(ErrorResponse::new(message.to_owned(), kind.to_owned())),
    )
        .into_response()
}

fn provider_error(err: CompletionError) -> Response {
    if let CompletionError::Admission {
        status_code,
        message,
    } = err
    {
        return (
            StatusCode::from_u16(status_code).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
            Json(ErrorResponse::new(message, "budget_admission_error".into())),
        )
            .into_response();
    }
    if matches!(err, CompletionError::NoPubKeyProvider(_)) {
        return error(
            StatusCode::MISDIRECTED_REQUEST,
            "The selected model signing key is unavailable. Refresh your attestation report and retry.",
        );
    }
    if matches!(
        err,
        CompletionError::HttpError {
            status_code: 429,
            ..
        }
    ) {
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(ErrorResponse::new(
                "System One provider is rate limited".into(),
                "upstream_rate_limit_exceeded".into(),
            )),
        )
            .into_response();
    }
    let status = match err {
        CompletionError::HttpError {
            status_code: 401 | 403,
            ..
        } => StatusCode::BAD_GATEWAY,
        CompletionError::HttpError { status_code, .. } => StatusCode::from_u16(status_code)
            .ok()
            .filter(|status| status.is_client_error() || status.is_server_error())
            .unwrap_or(StatusCode::BAD_GATEWAY),
        CompletionError::Timeout { .. } => StatusCode::GATEWAY_TIMEOUT,
        _ => StatusCode::BAD_GATEWAY,
    };
    error(status, "System One provider could not complete the request")
}

/// Rebuild the serving provider from the recorded usage attribution so the
/// `x-serving-provider` label matches the chat-completions routes.
fn serving_from_attribution(a: &ProviderAttribution) -> ServingProvider {
    let tier = a
        .served_provider_tier
        .map_or(ProviderTier::NonAttested, ProviderTier::from);
    let source = a
        .served_provider_type
        .map_or(ProviderSource::External, ProviderSource::from);
    ServingProvider { tier, source }
}

#[cfg(test)]
mod tests {
    use super::*;
    use services::usage::{ServedProviderTier, ServedProviderType};
    use utoipa::OpenApi;

    fn attribution(
        tier: Option<ServedProviderTier>,
        ty: Option<ServedProviderType>,
    ) -> ProviderAttribution {
        ProviderAttribution {
            served_provider_tier: tier,
            served_provider_type: ty,
            served_via_fallback: false,
        }
    }

    #[test]
    fn serving_label_from_attribution() {
        let label = |t, y| serving_from_attribution(&attribution(t, y)).label();
        assert_eq!(
            label(
                Some(ServedProviderTier::Near),
                Some(ServedProviderType::Vllm)
            ),
            "near"
        );
        assert_eq!(
            label(
                Some(ServedProviderTier::Attested3p),
                Some(ServedProviderType::Chutes)
            ),
            "chutes"
        );
        assert_eq!(
            label(
                Some(ServedProviderTier::Attested3p),
                Some(ServedProviderType::Tinfoil)
            ),
            "tinfoil"
        );
        assert_eq!(
            label(
                Some(ServedProviderTier::NonAttested),
                Some(ServedProviderType::External)
            ),
            "non-attested"
        );
        assert_eq!(label(None, None), "non-attested");
    }

    #[tokio::test]
    async fn systemone_upstream_rate_limit_is_distinct_from_gateway_limit() {
        let response = super::provider_error(inference_providers::CompletionError::HttpError {
            status_code: 429,
            message: "private upstream body".into(),
            is_external: true,
        });
        assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
        let body = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["type"], "upstream_rate_limit_exceeded");
        assert!(!value.to_string().contains("private upstream body"));
    }

    #[test]
    fn systemone_openapi_matches_request_and_usage_contracts() {
        let spec = serde_json::to_value(crate::openapi::ApiDoc::openapi()).unwrap();
        assert_eq!(
            spec["paths"]["/v1/systemone"]["post"]["requestBody"]["content"]["application/json"]
                ["schema"]["$ref"],
            "#/components/schemas/SystemOneRequest",
        );
        let schemas = &spec["components"]["schemas"];
        assert_eq!(
            schemas["SystemOneRequest"]["properties"]["assets"]["additionalProperties"]["$ref"],
            "#/components/schemas/SystemOneImageAsset"
        );
        assert_eq!(
            schemas["SystemOneImageAsset"]["additionalProperties"],
            serde_json::json!(false)
        );
        assert!(schemas["SystemOneImageAsset"]["properties"]
            .get("part")
            .is_none());
        for question in schemas["SystemOneQuestion"]["oneOf"].as_array().unwrap() {
            assert!(question["required"]
                .as_array()
                .unwrap()
                .contains(&serde_json::json!("instructions")));
        }
        let box_answer = schemas["SystemOneAnswer"]["oneOf"]
            .as_array()
            .unwrap()
            .iter()
            .find(|answer| answer["properties"]["type"]["enum"] == serde_json::json!(["box"]))
            .unwrap();
        assert_eq!(
            box_answer["properties"]["box"]["$ref"],
            "#/components/schemas/SystemOneBoxCoordinates"
        );
        assert!(!box_answer["required"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("confidence")));
        assert!(schemas["Usage"]["properties"].get("total_tokens").is_some());
        assert!(schemas["SystemOneUsage"]["properties"]
            .get("total_tokens")
            .is_none());
        assert_eq!(
            schemas["SystemOneResponse"]["properties"]["usage"]["$ref"],
            "#/components/schemas/SystemOneUsage",
        );
    }

    #[tokio::test]
    async fn systemone_rejects_multipart_at_the_json_boundary() {
        use axum::extract::FromRequest;

        let request = axum::http::Request::builder()
            .header(
                header::CONTENT_TYPE,
                "multipart/form-data; boundary=fixture",
            )
            .body(Body::from("--fixture--\r\n"))
            .unwrap();
        assert!(OpenAiJson::<SystemOneRequest>::from_request(request, &())
            .await
            .is_err());
    }

    #[tokio::test]
    async fn systemone_requires_instructions_at_the_json_boundary() {
        use axum::extract::FromRequest;
        use serde_json::{json, Value};

        for question in [
            json!({"type":"noul"}),
            json!({"type":"choice","criteria":{"billing":null,"other":null}}),
            json!({"type":"score","criteria":["low","high"]}),
            json!({"type":"box"}),
        ] {
            for (case, instructions) in [("missing", None), ("null", Some(Value::Null))] {
                let mut question = question.clone();
                let missing = instructions.is_none();
                if let Some(value) = instructions {
                    question["instructions"] = value;
                }
                let request = axum::http::Request::builder()
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({"model":"jev","state":"Refund please","questions":{"q":question}})
                            .to_string(),
                    ))
                    .unwrap();
                let rejection = match OpenAiJson::<SystemOneRequest>::from_request(request, &())
                    .await
                {
                    Ok(_) => panic!("{case} instructions must be rejected; question: {question}"),
                    Err(rejection) => rejection,
                };
                let response = rejection.into_response();
                let status = response.status();
                let bytes = axum::body::to_bytes(response.into_body(), 4096)
                    .await
                    .unwrap();
                let error: Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "{case} instructions; question: {question}; error: {error}"
                );
                assert_eq!(
                    error["error"]["type"], "invalid_request_error",
                    "{case} instructions; question: {question}; error: {error}"
                );
                if missing {
                    assert!(
                        error["error"]["message"]
                            .as_str()
                            .is_some_and(|message| message.contains("missing field `instructions`")),
                        "{case} instructions; question: {question}; error: {error}"
                    );
                }
            }
        }
    }
}
