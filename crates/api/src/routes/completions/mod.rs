use crate::{
    middleware::{auth::AuthenticatedApiKey, RequestBodyHash, RequestCorrelation, RequestedModel},
    models::{
        AudioTranscriptionRequestSchema, AudioTranscriptionResponse, CatalogPricingAmounts,
        ChatCompletionRequest, ChatCompletionResponse, CompletionChoice, CompletionRequest,
        CompletionResponse, CompletionUsage, ErrorResponse, ImageEditRequestSchema,
        ImageGenerationRequest, ImageGenerationResponse, InputTokensDetails, Message,
        MessageContent, MessageContentPart, ModelArchitecture, ModelInfo, ModelsResponse,
        TopProvider,
    },
    routes::{
        api::AppState,
        common::{
            alias_warning_message, inject_chat_warning_field, inject_warning_field,
            map_domain_error_to_status, no_aliasing_requested, HEADER_MODEL_ALIAS_RESOLVED,
            HEADER_NO_ALIASING, SIGNATURE_STORE_TIMEOUT,
        },
        extractors::OpenAiJson,
    },
};
use axum::{
    body::{Body, Bytes},
    extract::{Extension, Multipart, State},
    http::{header, StatusCode},
    response::{IntoResponse, Json as ResponseJson, Response},
};
use futures::stream::StreamExt;
use services::auto_redact::{self, AutoRedactError, RedactionMap, StreamUnredact};
use services::common::encryption_headers as service_encryption_headers;
use services::completions::{
    ports::{CompletionMessage, CompletionRequest as ServiceCompletionRequest},
    MAX_PROVIDER_DONE_EVENT_BYTES,
};
use services::models::ModelCaller;
use sha2::{Digest, Sha256};
use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, Instrument};
use utoipa;
use uuid::Uuid;

mod chat;
mod chat_auto_redact;
mod chat_stream;
mod models;
mod text;

pub use chat::*;
use chat_auto_redact::{
    auto_redact_error_response, bill_auto_redact_classify, build_flush_chunks, maybe_redact,
    unredact_chat_response_in_place, unredact_chunk_in_place, ChunkTemplate, StreamUnredactStates,
    AUTO_REDACT_BILL_TIMEOUT,
};
use chat_stream::{
    auto_redact_requires_gateway_signature, build_final_usage_chunk_bytes,
    chat_stream_include_usage_requested, chat_stream_usage_mode, completion_stream_error_category,
    defer_upstream_terminal, prepare_stream_chunk_for_client, rewritten_control_event_bytes,
    sse_error_frame, synthesized_done_requires_gateway_signature,
    try_append_held_provider_terminal_bytes,
};
pub use models::*;
pub use text::*;

mod audio;
mod billing;
mod embeddings;
mod images;
mod privacy;
mod rerank;
mod score;

pub use audio::*;
pub use embeddings::*;
pub use images::*;
pub use privacy::*;
pub use rerank::*;
pub use score::*;

// Upper bound on leading SSE control events (keepalive comments, blank
// lines) consumed while peeking for the first parsed chunk. Real upstreams
// emit zero before the first data chunk; the cap stops a misbehaving or
// malicious upstream from stalling response start or growing the stash
// unbounded. Past the cap we proceed without the peeked chat id and let
// the remaining stream (including the buffered control events) flow through.
const MAX_LEADING_CONTROL_EVENTS: usize = 32;

// A deferred upstream terminal contains only `data: [DONE]` and, when the
// lossless parser emits it separately, its blank SSE separator.
const MAX_HELD_PROVIDER_TERMINAL_BYTES: usize = MAX_PROVIDER_DONE_EVENT_BYTES;

/// Remove internal E2EE marker keys from a provider `extra` HashMap so
/// client-supplied JSON fields can never enable encryption or bypass
/// `CLOUD_API_MIN_E2EE_VERSION`.
pub(super) fn strip_encryption_headers(
    extra: &mut std::collections::HashMap<String, serde_json::Value>,
) {
    for key in [
        service_encryption_headers::SIGNING_ALGO,
        service_encryption_headers::CLIENT_PUB_KEY,
        service_encryption_headers::MODEL_PUB_KEY,
        service_encryption_headers::ENCRYPTION_VERSION,
        service_encryption_headers::KEY_MODE,
        service_encryption_headers::ENCRYPT_ALL_FIELDS,
    ] {
        extra.remove(key);
    }
}

/// Stores the provider's signature of `id` before the response is returned, so a client
/// that fetches it as soon as it has the response finds it. The usage record
/// waits for it. The store runs as its own task, with the caller's key and the request's
/// ids, and is awaited: it finishes if the client leaves first. The provider fetch is
/// bounded like the end of a stream, and a store that runs out of time releases the
/// routing pin it had taken.
async fn store_provider_signature_before_response(
    attestation_service: Arc<dyn services::attestation::ports::AttestationServiceTrait>,
    owner: services::attestation::SignatureOwner,
    id: String,
    operation: &'static str,
) -> bool {
    if id.trim().is_empty() {
        return false;
    }

    let ticket = services::usage_sink::expect_signature(owner.organization_id, &id);
    let store = async move {
        let _ticket = ticket;
        let outcome = tokio::time::timeout(
            SIGNATURE_STORE_TIMEOUT,
            attestation_service.store_stream_chat_signature_from_provider(owner, &id),
        )
        .await;
        match outcome {
            Ok(Ok(())) => return true,
            Ok(Err(error)) => tracing::warn!(
                operation,
                error_kind = error.kind(),
                "Provider signature storage failed"
            ),
            Err(_elapsed) => {
                tracing::warn!(
                    operation,
                    error_kind = "signature_store_timeout",
                    "Provider signature storage failed"
                );
                // A timeout cancels the store before it releases the routing pin.
                attestation_service.release_chat_signature_pin(&id).await;
            }
        }
        false
    };
    let stored = inference_providers::tracing_context::spawn_with_tracing_context(
        services::caller_credential::with_carried(
            services::caller_credential::current_caller_credential(),
            services::request_id::current_request_id(),
            store,
        ),
    );
    stored.await.unwrap_or_else(|_| {
        tracing::error!(operation, "Provider signature task failed");
        false
    })
}

/// Plaintext non-chat responses need not carry a provider id. Sign the
/// exact bytes returned to the caller under the server-issued Inference-Id.
async fn gateway_json_response(
    state: &AppState,
    api_key: &AuthenticatedApiKey,
    request_hash: String,
    bytes: Bytes,
) -> Response {
    let stored = if let Some(id) = services::request_id::current_request_id() {
        let response_hash = hex::encode(Sha256::digest(&bytes));
        let id = id.to_string();

        // The Gateway receipt uses Inference-Id even when the provider returned its own ID.
        services::usage_sink::note_served_chat(&id);
        let write = state.attestation_service.store_response_signature(
            api_key.signature_owner(),
            &id,
            request_hash,
            response_hash,
        );
        matches!(
            tokio::time::timeout(SIGNATURE_STORE_TIMEOUT, write).await,
            Ok(Ok(()))
        )
    } else {
        false
    };

    let mut response = ([(header::CONTENT_TYPE, "application/json")], bytes).into_response();
    if !stored {
        tracing::warn!("Gateway receipt unavailable");
        response.headers_mut().insert(
            "x-receipt-status",
            header::HeaderValue::from_static("unavailable"),
        );
    }
    response
}

async fn gateway_serialized_response(
    state: &AppState,
    api_key: &AuthenticatedApiKey,
    request_hash: String,
    response: &impl serde::Serialize,
) -> Response {
    match serde_json::to_vec(response) {
        Ok(bytes) => gateway_json_response(state, api_key, request_hash, bytes.into()).await,
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

fn receipt_response(
    headers: &crate::routes::common::EncryptionHeaders,
    stored: bool,
) -> axum::http::response::Builder {
    let response = Response::builder();
    if !stored
        && matches!(
            headers.signing_algo.as_deref(),
            Some("ml-dsa-65" | "ml-dsa-87")
        )
    {
        response.header("x-receipt-status", "unavailable")
    } else {
        response
    }
}

/// Insert validated E2EE headers into a provider `extra` HashMap.
fn insert_encryption_headers(
    encryption_headers: &crate::routes::common::EncryptionHeaders,
    extra: &mut std::collections::HashMap<String, serde_json::Value>,
) {
    strip_encryption_headers(extra);

    if let Some(ref signing_algo) = encryption_headers.signing_algo {
        extra.insert(
            service_encryption_headers::SIGNING_ALGO.to_string(),
            serde_json::Value::String(signing_algo.clone()),
        );
    }
    if let Some(ref client_pub_key) = encryption_headers.client_pub_key {
        extra.insert(
            service_encryption_headers::CLIENT_PUB_KEY.to_string(),
            serde_json::Value::String(client_pub_key.clone()),
        );
    }
    if let Some(ref model_pub_key) = encryption_headers.model_pub_key {
        extra.insert(
            service_encryption_headers::MODEL_PUB_KEY.to_string(),
            serde_json::Value::String(model_pub_key.clone()),
        );
    }
    if let Some(ref encryption_version) = encryption_headers.encryption_version {
        extra.insert(
            service_encryption_headers::ENCRYPTION_VERSION.to_string(),
            serde_json::Value::String(encryption_version.clone()),
        );
    }
    if let Some(ref mode) = encryption_headers.key_mode {
        extra.insert(
            service_encryption_headers::KEY_MODE.to_string(),
            serde_json::Value::String(mode.clone()),
        );
    }
    if let Some(ref encrypt_all_fields) = encryption_headers.encrypt_all_fields {
        extra.insert(
            service_encryption_headers::ENCRYPT_ALL_FIELDS.to_string(),
            serde_json::Value::String(encrypt_all_fields.clone()),
        );
    }
}

// Header name for the inference id. The ingress middleware overwrites the value
// with the request id on every response, so a route-set value never reaches the
// client.
pub(crate) const HEADER_INFERENCE_ID: &str = "Inference-Id";

// Custom header surfacing which trust tier served a completion.
// Value is "near" for NEAR AI's own TEE fleet, "non-attested" for external
// (non-TEE) providers, or the attested third party's source name ("chutes",
// "tinfoil").
const HEADER_SERVING_PROVIDER: &str = "x-serving-provider";

/// True when a client encryption header was supplied. `X-Model-Pub-Key` alone
/// only pins routing and does not make the request or response encrypted.
/// E2EE bodies are opaque to the gateway, so alias warnings use the response
/// header rather than being injected into the body.
fn e2ee_requested(encryption_headers: &crate::routes::common::EncryptionHeaders) -> bool {
    encryption_headers.signing_algo.is_some()
        || encryption_headers.client_pub_key.is_some()
        || encryption_headers.encryption_version.is_some()
        || encryption_headers.encrypt_all_fields.is_some()
}

/// Enforce the `x-no-aliasing` strict mode (issue #573): if the client set
/// the header and the requested model is an alias, refuse with 400 before
/// any inference happens — i.e. before tokens are billed and, for E2EE
/// clients, before a payload is bound to a different model TD's signing key.
///
/// Unknown models fall through (`Ok`) so the completion service returns its
/// canonical "not a valid model name or alias" error. So does an alias of a
/// model `caller` may not use: naming its canonical model here would disclose
/// it.
async fn reject_if_aliased(
    models_service: &Arc<dyn services::models::ModelsServiceTrait>,
    caller: ModelCaller,
    headers: &header::HeaderMap,
    requested_model: &str,
) -> Result<(), Response> {
    reject_if_aliased_with_force(models_service, caller, headers, requested_model, false).await
}

async fn reject_if_aliased_with_force(
    models_service: &Arc<dyn services::models::ModelsServiceTrait>,
    caller: ModelCaller,
    headers: &header::HeaderMap,
    requested_model: &str,
    force_for_e2ee_v4: bool,
) -> Result<(), Response> {
    if !force_for_e2ee_v4 && !no_aliasing_requested(headers) {
        return Ok(());
    }
    match models_service
        .resolve_and_get_model(requested_model, caller)
        .await
    {
        Ok(m) if m.model_name != requested_model => {
            let msg = if force_for_e2ee_v4 && !no_aliasing_requested(headers) {
                format!(
                    "Model '{requested_model}' is an alias of '{}'. Model aliases are not supported with E2EE v4; use the canonical model name '{}'.",
                    m.model_name, m.model_name
                )
            } else {
                format!(
                    "Model '{requested_model}' is an alias of '{}' and the request set \
                     {HEADER_NO_ALIASING}. Use the canonical model name '{}'.",
                    m.model_name, m.model_name
                )
            };
            Err((
                StatusCode::BAD_REQUEST,
                ResponseJson(ErrorResponse::new(msg, "model_alias_rejected".to_string())),
            )
                .into_response())
        }
        Ok(_) => Ok(()),
        Err(services::models::ModelsError::NotFound(_)) => Ok(()),
        Err(_) => {
            // Strict mode must fail closed: if the catalog can't be
            // consulted, we can't guarantee no alias was applied.
            Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to resolve model for alias check".to_string(),
                    "internal_server_error".to_string(),
                )),
            )
                .into_response())
        }
    }
}

struct ImageUsageRecord<'a> {
    organization_id: Uuid,
    provider_request_id: &'a str,
    image_count: i32,
    provider_attribution: services::usage::ProviderAttribution,
    inference_type: services::usage::InferenceType,
}

/// Build a `RecordUsageServiceRequest` for image operations (generation or editing).
fn build_image_usage_request(
    record: ImageUsageRecord<'_>,
) -> services::usage::RecordUsageServiceRequest {
    services::usage::RecordUsageServiceRequest {
        provider_request_id: Some(record.provider_request_id.to_string()),
        stop_reason: Some(services::usage::StopReason::Completed),
        image_count: Some(record.image_count),
        provider_attribution: record.provider_attribution,
        ..services::usage::RecordUsageServiceRequest::base(
            record.organization_id,
            record.inference_type,
        )
    }
}

/// Complete a bounded idempotent usage write before returning a billable 200.
/// The second attempt handles a transient write failure or timeout, but a
/// process-local task is not enough to establish a billing record.
#[allow(
    clippy::result_large_err,
    reason = "Shared route helper returns a complete HTTP error response"
)]
pub(super) async fn record_usage_before_response(
    request: services::usage::RecordUsageServiceRequest,
    operation_label: &str,
    usage_ticket: services::usage_sink::UsageTicket,
    model_name: &str,
    limit: Duration,
) -> Result<(), Response> {
    let organization_id = request.organization_id;
    let Some(inference_id) = request.inference_id else {
        tracing::error!(
            operation = operation_label,
            %organization_id,
            "Usage write lacks an idempotent inference identifier"
        );
        return Err(usage_recording_error());
    };

    let counted_ticket = usage_ticket.clone();
    // Decided and built once: both attempts send the same bytes.
    let planned = tokio::time::timeout(
        limit,
        services::usage_sink::plan(request.clone(), usage_ticket, model_name),
    )
    .await;
    let plan = match planned {
        Ok(Ok(plan)) => plan,
        _ => {
            counted_ticket.count_unpublished("plan_failed");
            tracing::error!(
                operation = operation_label,
                %organization_id,
                %inference_id,
                failure_kind = "plan_failed",
                "Usage write failed before response"
            );
            return Err(usage_recording_error());
        }
    };

    for attempt in 1..=2 {
        let failure_kind = match tokio::time::timeout(
            limit,
            // The publish runs on its own task with its whole budget (topic retries, then the
            // spill queue, about 55 s); this limit bounds only how long the route waits. A
            // publish that fails outright inside the limit gets one more try.
            services::usage_sink::execute(&plan),
        )
        .await
        {
            Ok(Ok(_)) => {
                return Ok(());
            }
            Ok(Err(_)) => "write_error",
            // A published record keeps going on its own task past this limit (topic retries,
            // then the spill queue), so the response is delivered and its charge lands when
            // that publish ends; sending the same bytes again would only add a copy.
            Err(_) => {
                counted_ticket.count_still_publishing();
                return Ok(());
            }
        };
        if attempt == 1 {
            tracing::warn!(
                operation = operation_label,
                %organization_id,
                %inference_id,
                failure_kind,
                "Retrying usage write before response"
            );
        } else {
            tracing::error!(
                operation = operation_label,
                %organization_id,
                %inference_id,
                failure_kind,
                "Usage write failed before response"
            );
        }
    }
    Err(usage_recording_error())
}

/// The ticket of the admitted request in scope, or the 500 that refuses a metered request
/// that has none. Called before the provider is.
#[allow(
    clippy::result_large_err,
    reason = "Shared route helper returns a complete HTTP error response"
)]
pub(super) fn require_usage_ticket(
    organization_id: Uuid,
) -> Result<services::usage_sink::UsageTicket, Response> {
    services::usage_sink::require_ticket(organization_id).ok_or_else(|| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            ResponseJson(ErrorResponse::new(
                "Usage was not admitted".to_string(),
                "server_error".to_string(),
            )),
        )
            .into_response()
    })
}

fn usage_recording_error() -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        ResponseJson(ErrorResponse::new(
            "Failed to record usage".to_string(),
            "server_error".to_string(),
        )),
    )
        .into_response()
}

/// The model `name` stands for, as the caller's organization may use it, or the 404 or 500
/// that ends the request. Aliases are not resolved. `operation` names the endpoint in the
/// log line of the 500.
#[allow(
    clippy::result_large_err,
    reason = "Shared route helper returns a complete HTTP error response"
)]
async fn find_model(
    app_state: &AppState,
    organization_id: Uuid,
    name: &str,
    operation: &'static str,
) -> Result<services::models::ModelWithPricing, Response> {
    match app_state
        .models_service
        .get_model_by_name(name, ModelCaller::Organization(organization_id))
        .await
    {
        Ok(model) => Ok(model),
        Err(services::models::ModelsError::NotFound(_)) => Err((
            StatusCode::NOT_FOUND,
            ResponseJson(ErrorResponse::new(
                format!("Model '{name}' not found"),
                "not_found_error".to_string(),
            )),
        )
            .into_response()),
        Err(_) => {
            tracing::error!("Failed to resolve model for {operation}");
            Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                ResponseJson(ErrorResponse::new(
                    "Failed to resolve model".to_string(),
                    "server_error".to_string(),
                )),
            )
                .into_response())
        }
    }
}

/// The encryption headers of a route that takes an E2EE v4 envelope in place of its plain
/// body. For v4 the outer envelope is checked here; a plain body is the caller's to validate.
#[allow(
    clippy::result_large_err,
    reason = "Shared route helper returns a complete HTTP error response"
)]
fn check_encryption_envelope(
    app_state: &AppState,
    headers: &header::HeaderMap,
    body: &[u8],
) -> Result<crate::routes::common::EncryptionHeaders, Response> {
    let encryption_headers = crate::routes::common::validate_non_chat_v4_encryption_headers(
        headers,
        app_state.config.min_e2ee_version,
        Some(app_state.metrics_service.as_ref()),
    )
    .map_err(IntoResponse::into_response)?;

    if encryption_headers.is_e2ee_v4() {
        crate::routes::common::reject_auto_redact_for_v4(headers)
            .map_err(IntoResponse::into_response)?;
        crate::routes::common::validate_e2ee_v4_outer_envelope(body, false)
            .map_err(IntoResponse::into_response)?;
    }
    Ok(encryption_headers)
}

/// The two routes that rank text, named as their logs and error messages name them.
#[derive(Clone, Copy)]
enum RankingRoute {
    Rerank,
    Score,
}

/// The response to a failed rerank or score call, logged under the route's name.
fn ranking_error_response(
    route: RankingRoute,
    error: services::completions::ports::CompletionError,
    model: &str,
    encryption_headers: &crate::routes::common::EncryptionHeaders,
) -> Response {
    use services::completions::ports::CompletionError;
    let (title, name, activity) = match route {
        RankingRoute::Rerank => ("Rerank", "rerank", "Reranking"),
        RankingRoute::Score => ("Score", "score", "Scoring"),
    };

    if let CompletionError::E2eeReplay(msg) = error {
        tracing::warn!(model = %model, "{title} E2EE replay rejected");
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
    let (status_code, error_type, message) = match error {
        CompletionError::RateLimitExceeded(msg) => {
            tracing::warn!("Provider rate limited {name}");
            (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg)
        }
        CompletionError::ProviderError {
            status_code,
            message,
        } => {
            if let Some(response) =
                chat::ephemeral_recovery_response(status_code, &message, encryption_headers)
            {
                return response;
            }

            let classified = embeddings::classify_rerank_or_score_provider_error(
                encryption_headers.is_e2ee_v4(),
                status_code,
                message.clone(),
                match route {
                    RankingRoute::Rerank => "Reranking failed. Please try again later.",
                    RankingRoute::Score => "Scoring failed. Please try again later.",
                },
            );
            if classified.0.is_client_error() {
                tracing::warn!(
                    model = %model,
                    upstream_status = status_code,
                    error_message_len = message.len(),
                    "{title} rejected by upstream with client error"
                );
            } else {
                tracing::error!(
                    model = %model,
                    upstream_status = status_code,
                    error_message_len = message.len(),
                    "{title} provider error"
                );
            }
            classified
        }
        CompletionError::InvalidModel(msg) => {
            tracing::warn!("{title} model not found");
            (StatusCode::NOT_FOUND, "not_found_error", msg)
        }
        CompletionError::ServiceOverloaded(_) => {
            tracing::warn!("{title} service overloaded");
            (
                crate::routes::common::status_overloaded(),
                "service_overloaded",
                "All inference backends are overloaded. Please retry with exponential backoff."
                    .to_string(),
            )
        }
        _ => {
            tracing::error!("Unexpected {name} error");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("{activity} failed"),
            )
        }
    };

    (
        status_code,
        ResponseJson(ErrorResponse::new(message, error_type.to_string())),
    )
        .into_response()
}

// Helper function to provide detailed error context for multipart parsing failures
fn analyze_multipart_error(e: &axum::extract::multipart::MultipartError) -> (StatusCode, String) {
    let error_str = e.to_string();

    // Match against known multipart error patterns to provide specific guidance
    let (status, message) = if error_str.contains("boundary") {
        (
            StatusCode::BAD_REQUEST,
            "Invalid Content-Type boundary in multipart request. Ensure the boundary parameter in the Content-Type header matches the actual boundary markers in the message body.".to_string(),
        )
    } else if error_str.contains("unexpected end") || error_str.contains("unexpected EOF") {
        (
            StatusCode::BAD_REQUEST,
            "Request body ended unexpectedly. The multipart message may be truncated or missing the final boundary marker.".to_string(),
        )
    } else if error_str.contains("field") && error_str.contains("size") {
        (
            StatusCode::PAYLOAD_TOO_LARGE,
            "Individual form field size exceeded. A single field in the multipart request is too large.".to_string(),
        )
    } else if error_str.contains("field") {
        (
            StatusCode::BAD_REQUEST,
            "Invalid form field in multipart request. Check field encoding and format.".to_string(),
        )
    } else if error_str.contains("content") {
        (
            StatusCode::BAD_REQUEST,
            "Invalid Content-Type or content encoding in multipart request.".to_string(),
        )
    } else {
        (
            StatusCode::BAD_REQUEST,
            "Invalid multipart form data. The request does not conform to multipart/form-data format.".to_string(),
        )
    };

    (status, message)
}

#[cfg(test)]
mod tests;
