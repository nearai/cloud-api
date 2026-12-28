//! Anthropic Messages routes with native forwarding and Chat Completions translation.
//!
//! The native request body stays schema-free on purpose. Cloud API validates only the
//! fields needed for routing, billing, and explicit feature gates, then the raw
//! transport rewrites `model` and forwards the rest to Anthropic.
//!
//! `anthropic-beta` is transport, not policy: tokens are syntax-checked and
//! relayed verbatim, leaving Anthropic (which rejects names it does not know)
//! as the authority on validity. Body-gated billing and product restrictions
//! remain enforced by [`reject_unsupported_features`]. An accepted beta can still
//! introduce header-only pricing or change the response shape: incompatible
//! non-streaming usage yields a 502 after upstream may already have billed the
//! work. `ANTHROPIC_DENIED_BETAS` is the global operator kill-switch for these
//! cases; model-specific pricing restrictions need separate policy.

mod chat_compat;
mod signatures;
#[cfg(test)]
mod usage_tests;

use crate::middleware::auth::AuthenticatedApiKey;
use crate::middleware::{RequestBodyHash, RequestCorrelation, RequestedModel};
use crate::models::AnthropicErrorResponse;
use crate::routes::api::AppState;
use crate::routes::common::{
    no_aliasing_requested, HEADER_MODEL_ALIAS_RESOLVED, HEADER_NO_ALIASING,
};
use crate::routes::completions::HEADER_INFERENCE_ID;
use axum::body::{Body, Bytes};
use axum::extract::{Extension, RawQuery, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::Stream;
use inference_providers::{
    anthropic_raw::AnthropicRawBody, AnthropicRawEndpoint, AnthropicRawError, AnthropicRawHeaders,
    AnthropicRawRequest, AnthropicRawResponse,
};
use services::completions::ports::{CompletionError, ConcurrentRequestGuard};
use services::models::{ModelCaller, ModelWithPricing, ModelsError, ModelsServiceTrait};
use services::usage::{
    five_minute_cache_write_rate, CacheWriteBilling, InferenceType, ProviderAttribution,
    RecordUsageServiceRequest, StopReason,
};
use std::collections::VecDeque;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;
use uuid::Uuid;

use signatures::{valid_message_id, MessageSigningContext};

const MAX_SSE_USAGE_LINE_BYTES: usize = 256 * 1024;
/// Cap on bytes buffered while waiting for `message_start` to reveal the
/// provider message id at stream start. The id normally arrives in the first
/// few hundred bytes; past the cap the response streams without an
/// message id rather than stalling or buffering unbounded.
const MAX_STREAM_ID_PEEK_BYTES: usize = 64 * 1024;
/// Elapsed-time bound on the same peek. The provider timeout covers only
/// connection setup, not body reads, so an upstream that stalls (or drips
/// keepalives that never reach the byte cap) before `message_start` would
/// otherwise delay response start indefinitely. Generous because the peek
/// ends at the first stream event, well before first content.
const STREAM_ID_PEEK_TIMEOUT: Duration = Duration::from_secs(30);
/// Upper bound on a single `anthropic-beta` token. Roughly triple the longest
/// name Anthropic has published, so the endpoint is never the reason a
/// plausible future token is refused.
const MAX_BETA_TOKEN_LEN: usize = 128;
/// Upper bound on distinct `anthropic-beta` tokens in one request. Current
/// Claude Code sends thirteen.
const MAX_BETA_TOKENS: usize = 64;

struct PreparedRequest {
    body: serde_json::Value,
    requested_model: String,
    stream: bool,
    beta_query: bool,
    headers: AnthropicRawHeaders,
}

struct MessagesRequestContext {
    endpoint: AnthropicRawEndpoint,
    requested_model: RequestedModel,
    signing: Option<(Uuid, MessageSigningContext)>,
}

#[derive(Debug)]
struct AnthropicRouteError {
    status: StatusCode,
    error_type: String,
    message: String,
}

impl AnthropicRouteError {
    fn new(status: StatusCode, error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            error_type: error_type.into(),
            message: message.into(),
        }
    }
}

impl IntoResponse for AnthropicRouteError {
    fn into_response(self) -> Response {
        anthropic_error(self.status, self.error_type, self.message)
    }
}

type RouteResult<T> = Result<T, AnthropicRouteError>;

#[derive(Debug, Default, Clone)]
struct NativeUsage {
    provider_request_id: Option<String>,
    input_tokens: i64,
    output_tokens: i64,
    output_bytes: usize,
    output_bytes_at_last_usage: usize,
    cache_read_input_tokens: i64,
    cache_creation_input_tokens: i64,
    stop_reason: Option<StopReason>,
}

impl NativeUsage {
    fn apply_usage(&mut self, usage: &serde_json::Value) {
        if let Some(usage) = usage.as_object() {
            self.apply_usage_object(usage);
        }
    }

    fn apply_usage_object(&mut self, usage: &serde_json::Map<String, serde_json::Value>) {
        update_non_negative(&mut self.input_tokens, usage.get("input_tokens"));
        if usage
            .get("output_tokens")
            .and_then(serde_json::Value::as_i64)
            .is_some_and(|n| n >= 0)
        {
            update_non_negative(&mut self.output_tokens, usage.get("output_tokens"));
            self.output_bytes_at_last_usage = self.output_bytes;
        }
        update_non_negative(
            &mut self.cache_read_input_tokens,
            usage.get("cache_read_input_tokens"),
        );
        update_non_negative(
            &mut self.cache_creation_input_tokens,
            usage.get("cache_creation_input_tokens"),
        );
    }

    fn supplement_output(&mut self, stop_reason: &StopReason) {
        if *stop_reason != StopReason::ProviderError
            && self.output_bytes > self.output_bytes_at_last_usage
        {
            let estimate = (self.output_bytes / 4).max(1).min(i64::MAX as usize) as i64;
            self.output_tokens = self.output_tokens.max(estimate);
        }
    }

    fn input_tokens_for_billing(&self) -> i32 {
        saturating_token_count(
            self.input_tokens
                .saturating_add(self.cache_read_input_tokens)
                .saturating_add(self.cache_creation_input_tokens),
        )
    }

    fn output_tokens_for_billing(&self) -> i32 {
        saturating_token_count(self.output_tokens)
    }

    fn cache_read_tokens_for_billing(&self) -> i32 {
        saturating_token_count(self.cache_read_input_tokens).min(self.input_tokens_for_billing())
    }

    fn cache_write_tokens_for_billing(&self) -> i32 {
        let input_tokens = self.input_tokens_for_billing();
        saturating_token_count(self.cache_creation_input_tokens)
            .min(input_tokens.saturating_sub(self.cache_read_tokens_for_billing()))
    }

    /// Usage-record key: the same deterministic hash of the provider message
    /// id that the OpenAI-compatible plane stores. The `inference-id` response
    /// header is the request id, not this key. `None` when the upstream
    /// response carried no id (the usage record then falls back to a random
    /// UUID so the row still exists, but it is not client-correlatable).
    fn inference_id(&self) -> Option<Uuid> {
        self.provider_request_id
            .as_deref()
            .map(services::usage::database_row_id)
    }
}

#[derive(Clone)]
struct NativeBillingContext {
    organization_id: Uuid,
    workspace_id: Uuid,
    api_key_id: Uuid,
    model_id: Uuid,
    inference_type: InferenceType,
    provider_attribution: ProviderAttribution,
    cache_write_cost_per_token: i64,
    /// The admitted request's usage, when it goes to the usage destination.
    usage_ticket: Option<services::usage_sink::UsageTicket>,
    /// Canonical name of the model that served the request.
    model_name: String,
}

#[derive(Debug, PartialEq)]
struct NativeBillingSeed {
    api_key_id: Uuid,
    cache_write_cost_per_token: i64,
}

#[derive(Default)]
struct SseUsageParser {
    line_buffer: Vec<u8>,
    data_buffer: Vec<u8>,
    usage: NativeUsage,
    discarding_oversized_line: bool,
    discarding_oversized_event: bool,
    message_started: bool,
    finished: bool,
    #[cfg(test)]
    parsed_events: usize,
}

impl SseUsageParser {
    fn push(&mut self, bytes: &[u8]) {
        if self.finished {
            return;
        }
        // Scan each incoming byte once, without repeatedly draining/shifting
        // a chunk containing many short lines.
        for segment in bytes.split_inclusive(|byte| *byte == b'\n') {
            if !self.discarding_oversized_line {
                if self.line_buffer.len() + segment.len() > MAX_SSE_USAGE_LINE_BYTES {
                    self.discarding_oversized_line = true;
                    self.discarding_oversized_event = true;
                    self.line_buffer.clear();
                    self.data_buffer.clear();
                    tracing::warn!("Native Anthropic usage tee skipped an oversized SSE line");
                } else {
                    self.line_buffer.extend_from_slice(segment);
                }
            }
            if !segment.ends_with(b"\n") {
                continue;
            }
            if self.discarding_oversized_line {
                self.discarding_oversized_line = false;
                continue;
            }
            let mut line = std::mem::take(&mut self.line_buffer);
            while matches!(line.last(), Some(b'\n' | b'\r')) {
                line.pop();
            }
            self.process_line(&line);
            if self.finished {
                break;
            }
        }
    }

    fn finish(&mut self) -> NativeUsage {
        if !self.discarding_oversized_line && !self.line_buffer.is_empty() {
            let line = std::mem::take(&mut self.line_buffer);
            self.process_line(&line);
        }
        // EOF/disconnect may leave valid usage without the final SSE separator.
        self.finish_event();
        std::mem::take(&mut self.usage)
    }

    fn process_line(&mut self, line: &[u8]) {
        if self.finished {
            return;
        }
        if line.is_empty() {
            self.finish_event();
            self.discarding_oversized_event = false;
            return;
        }
        if self.discarding_oversized_event {
            return;
        }
        let Some(data) = line.strip_prefix(b"data:") else {
            return;
        };
        let data = data.strip_prefix(b" ").unwrap_or(data);
        if data == b"[DONE]" {
            return;
        }
        if self.data_buffer.len() + data.len() + 1 > MAX_SSE_USAGE_LINE_BYTES {
            self.data_buffer.clear();
            self.discarding_oversized_event = true;
            return;
        }
        if !self.data_buffer.is_empty() {
            self.data_buffer.push(b'\n');
        }
        self.data_buffer.extend_from_slice(data);
    }

    fn finish_event(&mut self) {
        let data = std::mem::take(&mut self.data_buffer);
        if self.finished || self.discarding_oversized_event || data.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            self.parsed_events += 1;
        }
        // SSE joins all data lines before dispatch. Parse only at the event
        // boundary, rather than re-scanning a growing, incomplete JSON value.
        if let Ok(event) = serde_json::from_slice::<serde_json::Value>(&data) {
            self.apply_event(&event);
        }
    }

    fn apply_event(&mut self, event: &serde_json::Value) {
        match event.get("type").and_then(serde_json::Value::as_str) {
            Some("message_start") => {
                if self.message_started {
                    return;
                }
                // An unusable ID still ends the initial peek. It must not
                // hold back the stream or be replaced by a later start event.
                self.message_started = true;
                let Some(message) = event.get("message") else {
                    return;
                };
                self.usage.provider_request_id = message
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .filter(|id| valid_message_id(id))
                    .map(str::to_string);
                if let Some(usage) = message.get("usage") {
                    self.usage.apply_usage(usage);
                }
            }
            Some("content_block_delta") => {
                let delta = &event["delta"];
                let field = match delta["type"].as_str() {
                    Some("text_delta") => "text",
                    Some("thinking_delta") => "thinking",
                    Some("input_json_delta") => "partial_json",
                    _ => return,
                };
                if let Some(text) = delta[field].as_str() {
                    self.usage.output_bytes = self.usage.output_bytes.saturating_add(text.len());
                }
            }
            Some("message_delta") => {
                if let Some(usage) = event.get("usage") {
                    self.usage.apply_usage(usage);
                }
                if let Some(reason) = event
                    .get("delta")
                    .and_then(|delta| delta.get("stop_reason"))
                    .and_then(serde_json::Value::as_str)
                {
                    self.usage.stop_reason = Some(map_stop_reason(reason));
                }
            }
            Some("error") => self.usage.stop_reason = Some(StopReason::ProviderError),
            Some("message_stop") => {
                self.usage.stop_reason.get_or_insert(StopReason::Completed);
                self.finished = true;
            }
            _ => {}
        }
    }
}

struct NativeUsageStream {
    inner: AnthropicRawBody,
    parser: SseUsageParser,
    /// Bytes (and at most one trailing error) already read while peeking for
    /// the `message_start` id. They were fed to `parser` at peek time, so
    /// they are replayed to the client verbatim without re-parsing.
    prelude: VecDeque<Result<Bytes, AnthropicRawError>>,
    /// True when the peek already observed the upstream end (EOF or error):
    /// `inner` must not be polled again after the prelude drains.
    inner_done: bool,
    billing: Option<NativeBillingContext>,
    concurrent_slot: Option<ConcurrentRequestGuard>,
    runtime_handle: tokio::runtime::Handle,
}

impl NativeUsageStream {
    fn finish_billing(&mut self, default_reason: StopReason) {
        // The upstream request no longer occupies provider capacity after its
        // stream ends, errors, or is dropped by a disconnected client.
        self.concurrent_slot.take();
        let Some(context) = self.billing.take() else {
            return;
        };
        let mut usage = self.parser.finish();
        let stop_reason = usage.stop_reason.take().unwrap_or(default_reason);
        usage.supplement_output(&stop_reason);
        spawn_native_usage_recording(self.runtime_handle.clone(), context, usage, stop_reason);
    }
}

fn spawn_native_usage_recording(
    handle: tokio::runtime::Handle,
    context: NativeBillingContext,
    usage: NativeUsage,
    stop_reason: StopReason,
) {
    let task_handle = handle.clone();
    // A record published to the queue keeps the stream cap of the chat path, so its
    // attempts are not cut short; a database write keeps its short one.
    let cap = if context.usage_ticket.is_some() {
        Duration::from_secs(30)
    } else {
        Duration::from_secs(2)
    };
    // Counted from now, so a shutdown drain waits for it even before the thread starts.
    let tracked = services::detached::track(async move {
        match tokio::time::timeout(cap, record_native_usage(context, usage, stop_reason)).await {
            Ok(Ok(())) => {}
            Ok(Err(_)) => {
                tracing::error!(
                    error_kind = "usage_write_failed",
                    "Failed to record native Anthropic stream usage"
                );
            }
            Err(_) => {
                services::usage_sink::count_unpublished("write_timeout");
                tracing::error!("Timed out recording native Anthropic stream usage");
            }
        }
    });
    let spawned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        handle.spawn_blocking(move || {
            task_handle.block_on(tracked);
        });
    }));
    if spawned.is_err() {
        tracing::error!("Could not schedule native Anthropic usage recording during shutdown");
    }
}

impl Stream for NativeUsageStream {
    type Item = Result<Bytes, AnthropicRawError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(item) = this.prelude.pop_front() {
            if item.is_err() {
                this.finish_billing(StopReason::ProviderError);
            }
            return Poll::Ready(Some(item));
        }
        if this.inner_done {
            this.finish_billing(StopReason::Incomplete);
            return Poll::Ready(None);
        }
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(Some(Ok(bytes))) => {
                this.parser.push(&bytes);
                Poll::Ready(Some(Ok(bytes)))
            }
            Poll::Ready(Some(Err(error))) => {
                this.finish_billing(StopReason::ProviderError);
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                this.finish_billing(StopReason::Incomplete);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for NativeUsageStream {
    fn drop(&mut self) {
        self.finish_billing(StopReason::ClientDisconnect);
    }
}

impl NativeUsageStream {
    /// Read leading upstream bytes until the SSE parser sees the
    /// `message_start` id, so the usage key is known before the body starts.
    /// Peeked
    /// bytes (and a terminal error, if one arrives) land in `self.prelude`
    /// for verbatim replay to the client.
    ///
    /// All state lives in `self` so the peek is cancellation-safe: wrapping
    /// it in a timeout, or the client disconnecting mid-peek, cannot lose
    /// already-peeked bytes or skip billing — dropping the stream still runs
    /// `finish_billing` with everything the parser has seen.
    async fn peek_message_id(&mut self) {
        use futures_util::StreamExt as _;
        let mut peeked_bytes = 0usize;
        while !self.parser.message_started
            && !self.parser.finished
            && peeked_bytes < MAX_STREAM_ID_PEEK_BYTES
        {
            match self.inner.next().await {
                Some(Ok(bytes)) => {
                    self.parser.push(&bytes);
                    peeked_bytes += bytes.len();
                    self.prelude.push_back(Ok(bytes));
                }
                Some(Err(error)) => {
                    self.prelude.push_back(Err(error));
                    self.inner_done = true;
                    return;
                }
                None => {
                    self.inner_done = true;
                    return;
                }
            }
        }
    }
}

pub async fn messages(
    State(app_state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    Extension(body_hash): Extension<RequestBodyHash>,
    Extension(correlation): Extension<RequestCorrelation>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    requested_model: RequestedModel,
) -> Response {
    let signing = MessageSigningContext::new(
        app_state.attestation_service.clone(),
        api_key.signature_owner(),
        body_hash.hash,
    );
    handle_request(
        app_state,
        api_key,
        query,
        headers,
        body_hash.body_bytes,
        MessagesRequestContext {
            endpoint: AnthropicRawEndpoint::Messages,
            requested_model,
            signing: Some((correlation.request_id, signing)),
        },
    )
    .await
}

pub async fn count_tokens(
    State(app_state): State<AppState>,
    Extension(api_key): Extension<AuthenticatedApiKey>,
    RawQuery(query): RawQuery,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    handle_request(
        app_state,
        api_key,
        query,
        headers,
        body,
        MessagesRequestContext {
            endpoint: AnthropicRawEndpoint::CountTokens,
            // Token counting is not inference: nothing reads this slot.
            requested_model: RequestedModel::default(),
            signing: None,
        },
    )
    .await
}

async fn handle_request(
    app_state: AppState,
    api_key: AuthenticatedApiKey,
    query: Option<String>,
    headers: HeaderMap,
    body: Bytes,
    context: MessagesRequestContext,
) -> Response {
    let MessagesRequestContext {
        endpoint,
        requested_model,
        signing,
    } = context;
    let prepared = match prepare_request(
        &headers,
        query.as_deref(),
        &body,
        endpoint,
        &app_state.config.external_providers.anthropic_denied_betas,
    ) {
        Ok(prepared) => prepared,
        Err(error) => return error.into_response(),
    };

    let (model, alias_from) = match resolve_model(
        app_state.models_service.as_ref(),
        ModelCaller::Organization(api_key.organization.id.0),
        &headers,
        &prepared.requested_model,
    )
    .await
    {
        Ok(model) => model,
        Err(response) => return response,
    };
    // The canonical name: the client's spelling may have been normalized
    // before it resolved.
    requested_model.set(&model.model_name);

    if !model.is_anthropic_backend() {
        let Some((request_id, signing)) = signing else {
            return anthropic_error(
                StatusCode::NOT_FOUND,
                "not_found_error",
                "Token counting is unavailable for this model",
            );
        };
        if let Err(message) =
            model.validate_endpoint(services::models::InferenceEndpoint::ChatCompletions)
        {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", message);
        }
        return chat_compat::respond(
            &app_state,
            &api_key,
            prepared.body,
            &model,
            request_id,
            signing,
            &headers,
            alias_from,
        )
        .await
        .unwrap_or_else(IntoResponse::into_response);
    }

    let billing_seed = match prepare_billing_seed(
        endpoint,
        &api_key.api_key.id.0,
        model.input_cost_per_token,
    ) {
        Ok(seed) => seed,
        Err(error) => {
            tracing::error!(model = %model.model_name, "Invalid native Anthropic billing context");
            return error.into_response();
        }
    };

    let concurrent_slot = if endpoint == AnthropicRawEndpoint::Messages {
        match app_state
            .completion_service
            .acquire_concurrent_slot(api_key.organization.id.0, model.id, &model.model_name)
            .await
        {
            Ok(slot) => Some(slot),
            Err(CompletionError::RateLimitExceeded(message)) => {
                return anthropic_error(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", message);
            }
            Err(_) => {
                tracing::error!(error_kind = "concurrency_slot", model = %model.model_name, "Failed to acquire native Anthropic concurrency slot");
                return anthropic_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    "Failed to enforce the organization concurrency limit",
                );
            }
        }
    } else {
        None
    };

    let request = AnthropicRawRequest {
        endpoint,
        beta: prepared.beta_query,
        body: prepared.body,
        headers: prepared.headers,
    };
    let call = app_state
        .inference_provider_pool
        .anthropic_raw(&model.model_name, request);
    let served = match call.await {
        Ok(response) => response,
        Err(AnthropicRawError::UnsupportedProvider) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "The requested model is not available through the Anthropic Messages API",
            );
        }
        Err(AnthropicRawError::InvalidRequest(message)) => {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", message);
        }
        Err(AnthropicRawError::Transport(_)) => {
            tracing::error!(error_kind = "upstream_transport", model = %model.model_name, "Native Anthropic transport failed");
            return anthropic_error(
                StatusCode::BAD_GATEWAY,
                "api_error",
                "Anthropic upstream request failed",
            );
        }
    };

    let billing = billing_seed.map(|seed| NativeBillingContext {
        organization_id: api_key.organization.id.0,
        workspace_id: api_key.workspace.id.0,
        api_key_id: seed.api_key_id,
        model_id: model.id,
        inference_type: if prepared.stream {
            InferenceType::ChatCompletionStream
        } else {
            InferenceType::ChatCompletion
        },
        provider_attribution: served.provider_attribution,
        cache_write_cost_per_token: seed.cache_write_cost_per_token,
        usage_ticket: services::usage_sink::ticket(),
        model_name: model.model_name.clone(),
    });

    build_upstream_response(
        served.response,
        endpoint,
        prepared.stream,
        billing,
        concurrent_slot,
        alias_from,
        signing.map(|(_, signing)| signing),
    )
    .await
}

fn prepare_billing_seed(
    endpoint: AnthropicRawEndpoint,
    api_key_id: &str,
    input_cost_per_token: i64,
) -> RouteResult<Option<NativeBillingSeed>> {
    if endpoint == AnthropicRawEndpoint::CountTokens {
        return Ok(None);
    }

    let api_key_id = Uuid::parse_str(api_key_id).map_err(|_| {
        AnthropicRouteError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            "Internal server error",
        )
    })?;
    let cache_write_cost_per_token = five_minute_cache_write_rate(input_cost_per_token)
        .ok_or_else(|| {
            AnthropicRouteError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "The requested model has invalid cache pricing",
            )
        })?;

    Ok(Some(NativeBillingSeed {
        api_key_id,
        cache_write_cost_per_token,
    }))
}

/// How long a count made for admission may take.
pub(crate) const ADMISSION_COUNT_TIMEOUT: Duration = Duration::from_secs(10);
/// The most of a count answer that is read: it is a one-field object.
const ADMISSION_COUNT_MAX_BYTES: usize = 4096;
/// The fields of a Messages body that the count endpoint accepts and that size the input.
/// Anything else (`max_tokens`, `stream`, sampling fields, `metadata`, ...) is dropped.
const COUNT_BODY_FIELDS: [&str; 6] = [
    "model",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "thinking",
];

/// The input tokens Anthropic counts for the Messages request `body`, plus the estimate of the
/// fields left out of the count request (`output_config` and any unrecognised field), or `None` when the
/// request cannot be sent to the count endpoint, the call fails, is refused or takes longer
/// than [`ADMISSION_COUNT_TIMEOUT`]. The request goes through [`prepare_request`] as the public
/// count route's does; only the fields the endpoint accepts are sent. Nothing about the
/// request or the answer is logged.
pub(crate) async fn count_for_admission(
    pool: &services::inference_provider_pool::InferenceProviderPool,
    denied_betas: &[String],
    model: &str,
    headers: &HeaderMap,
    query: Option<&str>,
    body: &[u8],
) -> Option<u64> {
    use futures_util::StreamExt as _;

    let mut prepared = prepare_request(
        headers,
        query,
        body,
        AnthropicRawEndpoint::CountTokens,
        denied_betas,
    )
    .ok()?;
    // The fields the endpoint does not take still occupy the window, so they are sized apart
    // and added to the count.
    let (sent, left_out): (serde_json::Map<_, _>, serde_json::Map<_, _>) = prepared
        .body
        .as_object_mut()
        .map(std::mem::take)?
        .into_iter()
        .partition(|(field, _)| COUNT_BODY_FIELDS.contains(&field.as_str()));
    prepared.body = serde_json::Value::Object(sent);
    let left_out =
        services::inference_provider_pool::body_requirement(&serde_json::Value::Object(left_out));
    let request = AnthropicRawRequest {
        endpoint: AnthropicRawEndpoint::CountTokens,
        beta: prepared.beta_query,
        body: prepared.body,
        headers: prepared.headers,
    };
    let counted = async {
        let served = pool.anthropic_raw(model, request).await.ok()?;
        if served.response.status != StatusCode::OK {
            return None;
        }
        let mut stream = served.response.body;
        let mut answer = Vec::new();
        while let Some(chunk) = stream.next().await {
            answer.extend_from_slice(&chunk.ok()?);
            if answer.len() > ADMISSION_COUNT_MAX_BYTES {
                return None;
            }
        }
        serde_json::from_slice::<serde_json::Value>(&answer)
            .ok()?
            .get("input_tokens")?
            .as_u64()
    };
    let counted = tokio::time::timeout(ADMISSION_COUNT_TIMEOUT, counted)
        .await
        .ok()
        .flatten()?;
    Some(counted.saturating_add(left_out))
}

fn prepare_request(
    headers: &HeaderMap,
    query: Option<&str>,
    body: &[u8],
    endpoint: AnthropicRawEndpoint,
    denied_betas: &[String],
) -> RouteResult<PreparedRequest> {
    reject_unsupported_anthropic_headers(headers)?;
    reject_e2ee(headers)?;

    let body: serde_json::Value = serde_json::from_slice(body).map_err(|_| {
        AnthropicRouteError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Request body must be valid JSON",
        )
    })?;
    let object = body.as_object().ok_or_else(|| {
        AnthropicRouteError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Request body must be a JSON object",
        )
    })?;

    reject_unsupported_features(headers, object)?;

    let requested_model = object
        .get("model")
        .and_then(serde_json::Value::as_str)
        .filter(|model| !model.trim().is_empty())
        .map(str::to_string)
        .ok_or_else(|| {
            AnthropicRouteError::new(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "model must be a non-empty string",
            )
        })?;

    let stream = if endpoint == AnthropicRawEndpoint::Messages {
        match object.get("stream") {
            Some(serde_json::Value::Bool(value)) => *value,
            Some(_) => {
                return Err(AnthropicRouteError::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "stream must be a boolean",
                ));
            }
            None => false,
        }
    } else {
        false
    };

    Ok(PreparedRequest {
        body,
        requested_model,
        stream,
        beta_query: normalize_query(query)?,
        headers: AnthropicRawHeaders {
            version: single_header(headers, "anthropic-version")?,
            beta: normalized_beta_header(headers, denied_betas)?,
        },
    })
}

fn normalize_query(query: Option<&str>) -> RouteResult<bool> {
    match query.filter(|query| !query.is_empty()) {
        None => Ok(false),
        Some("beta=true") => Ok(true),
        Some(_) => Err(AnthropicRouteError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "Only the beta=true query parameter is supported",
        )),
    }
}

fn reject_unsupported_features(
    headers: &HeaderMap,
    body: &serde_json::Map<String, serde_json::Value>,
) -> RouteResult<()> {
    if headers.contains_key(services::auto_redact::AUTO_REDACT_HEADER)
        || body.contains_key(services::auto_redact::AUTO_REDACT_BODY_FIELD)
    {
        return Err(unsupported_feature("auto_redact"));
    }
    if body.get("speed").and_then(serde_json::Value::as_str) == Some("fast") {
        return Err(unsupported_feature("speed=fast"));
    }
    if body
        .get("service_tier")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|tier| tier != "standard_only")
    {
        return Err(unsupported_feature(
            "service_tier values other than standard_only",
        ));
    }
    if body.contains_key("inference_geo") {
        return Err(unsupported_feature("inference_geo"));
    }
    if body.contains_key("mcp_servers") {
        return Err(unsupported_feature("mcp_servers"));
    }
    if body.contains_key("container") {
        return Err(unsupported_feature("container"));
    }
    if body.contains_key("fallbacks") {
        return Err(unsupported_feature("server-side fallbacks"));
    }
    if let Some(tools) = body.get("tools").and_then(serde_json::Value::as_array) {
        // Client-executed tools may omit their type or explicitly use
        // `type: "custom"`. Other typed tools are Anthropic-hosted products;
        // reject those so new billable server features cannot bypass policy.
        if tools.iter().any(|tool| {
            tool.get("type")
                .is_some_and(|kind| kind.as_str() != Some("custom"))
        }) {
            return Err(unsupported_feature("typed Anthropic tools"));
        }
    }
    if request_contains_one_hour_cache_control(body) {
        return Err(unsupported_feature("one-hour prompt caching"));
    }
    Ok(())
}

fn cache_control_is_one_hour(cache_control: Option<&serde_json::Value>) -> bool {
    cache_control
        .and_then(|cache_control| cache_control.get("ttl"))
        .and_then(serde_json::Value::as_str)
        == Some("1h")
}

/// Scans one content block, or a list of them, including the blocks nested in its `content`
/// (tool and search results) or its `source.content` (documents). Other fields, such as a
/// tool call's `input`, hold arbitrary caller JSON and are not searched.
fn blocks_have_one_hour_cache_control(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(block) => {
            cache_control_is_one_hour(block.get("cache_control"))
                || block
                    .get("content")
                    .is_some_and(blocks_have_one_hour_cache_control)
                || block
                    .get("source")
                    .and_then(|source| source.get("content"))
                    .is_some_and(blocks_have_one_hour_cache_control)
        }
        serde_json::Value::Array(blocks) => blocks.iter().any(blocks_have_one_hour_cache_control),
        _ => false,
    }
}

fn request_contains_one_hour_cache_control(
    body: &serde_json::Map<String, serde_json::Value>,
) -> bool {
    cache_control_is_one_hour(body.get("cache_control"))
        || body
            .get("system")
            .is_some_and(blocks_have_one_hour_cache_control)
        || body
            .get("messages")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|messages| {
                messages.iter().any(|message| {
                    message
                        .get("content")
                        .is_some_and(blocks_have_one_hour_cache_control)
                })
            })
        || body
            .get("tools")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|tools| {
                tools
                    .iter()
                    .any(|tool| cache_control_is_one_hour(tool.get("cache_control")))
            })
}

fn unsupported_feature(feature: &str) -> AnthropicRouteError {
    AnthropicRouteError::new(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        format!("{feature} is not supported by the native Anthropic endpoint yet"),
    )
}

fn reject_e2ee(headers: &HeaderMap) -> RouteResult<()> {
    const E2EE_HEADERS: &[&str] = &[
        "x-key-mode",
        "x-signing-algo",
        "x-client-pub-key",
        "x-model-pub-key",
        "x-encryption-version",
        "x-encrypt-all-fields",
    ];
    if E2EE_HEADERS.iter().any(|name| headers.contains_key(*name)) {
        return Err(unsupported_feature("E2EE and attestation headers"));
    }
    Ok(())
}

fn reject_unsupported_anthropic_headers(headers: &HeaderMap) -> RouteResult<()> {
    for name in headers.keys() {
        let name = name.as_str();
        if name.starts_with("anthropic-")
            && !matches!(
                name,
                "anthropic-beta"
                    | "anthropic-dangerous-direct-browser-access"
                    | "anthropic-version"
            )
        {
            return Err(unsupported_feature(name));
        }
    }
    Ok(())
}

fn single_header(headers: &HeaderMap, name: &'static str) -> RouteResult<Option<String>> {
    let values = headers.get_all(name);
    let mut iter = values.iter();
    let Some(value) = iter.next() else {
        return Ok(None);
    };
    if iter.next().is_some() {
        return Err(AnthropicRouteError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{name} must not be repeated"),
        ));
    }
    value
        .to_str()
        .map(|value| Some(value.to_string()))
        .map_err(|_| {
            AnthropicRouteError::new(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("{name} must contain visible ASCII characters"),
            )
        })
}

/// Whether a token is safe to relay verbatim in the upstream header.
///
/// Anthropic's published names are lowercase alphanumerics and dashes; upper
/// case, `_` and `.` are admitted so a plausible future spelling is not refused
/// here. Everything else (whitespace, quotes, separators, control characters)
/// is rejected to keep the relayed header value unambiguous.
fn beta_token_is_well_formed(token: &str) -> bool {
    !token.is_empty()
        && token.len() <= MAX_BETA_TOKEN_LEN
        && token
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn malformed_beta_token(token: &str) -> AnthropicRouteError {
    // Echoing is safe: the value already passed `to_str`, and the error body is
    // JSON-escaped. Never log it — beta tokens travel with customer requests.
    let shown: String = token.chars().take(64).collect();
    AnthropicRouteError::new(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        format!(
            "anthropic-beta token '{shown}' is malformed: use ASCII letters, digits, \
             '-', '_' or '.' (at most {MAX_BETA_TOKEN_LEN} characters)"
        ),
    )
}

/// Collect the client's `anthropic-beta` tokens for relay.
///
/// Unknown tokens are forwarded on purpose. Anthropic answers a name it does
/// not recognise with its own 400, so an allowlist here adds no protection and
/// only goes stale on every client release (nearai/cloud-api#970, #988, #1068).
/// `ANTHROPIC_DENIED_BETAS` remains as an operator kill-switch, and the body
/// gates in [`reject_unsupported_features`] still enforce billing policy.
fn normalized_beta_header(
    headers: &HeaderMap,
    denied_betas: &[String],
) -> RouteResult<Option<String>> {
    let mut betas = Vec::<String>::new();
    for value in headers.get_all("anthropic-beta") {
        let value = value.to_str().map_err(|_| {
            AnthropicRouteError::new(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "anthropic-beta must contain visible ASCII characters",
            )
        })?;
        for token in value
            .split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
        {
            if !beta_token_is_well_formed(token) {
                return Err(malformed_beta_token(token));
            }
            if denied_betas
                .iter()
                .any(|denied| denied.eq_ignore_ascii_case(token))
            {
                return Err(AnthropicRouteError::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!(
                        "anthropic-beta token '{token}' is disabled on this endpoint by \
                         operator policy"
                    ),
                ));
            }
            if betas.iter().any(|existing| existing == token) {
                continue;
            }
            if betas.len() == MAX_BETA_TOKENS {
                return Err(AnthropicRouteError::new(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("anthropic-beta lists more than {MAX_BETA_TOKENS} distinct tokens"),
                ));
            }
            betas.push(token.to_string());
        }
    }
    Ok((!betas.is_empty()).then(|| betas.join(",")))
}

async fn resolve_model(
    models_service: &dyn ModelsServiceTrait,
    caller: ModelCaller,
    headers: &HeaderMap,
    requested: &str,
) -> Result<(ModelWithPricing, Option<String>), Response> {
    let normalized = if requested.contains('/') {
        requested.to_owned()
    } else {
        format!("anthropic/{requested}")
    };
    let (model, matched_name) = match models_service
        .resolve_and_get_model(&normalized, caller)
        .await
    {
        Ok(model) => (model, normalized.as_str()),
        Err(ModelsError::NotFound(_)) if normalized != requested => (
            models_service
                .resolve_and_get_model(requested, caller)
                .await
                .map_err(model_resolution_error)?,
            requested,
        ),
        Err(error) => return Err(model_resolution_error(error)),
    };

    let resolved_from_alias = model.model_name != matched_name;
    if resolved_from_alias && no_aliasing_requested(headers) {
        return Err(anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "Model '{requested}' resolves to '{}' and the request set {HEADER_NO_ALIASING}",
                model.model_name
            ),
        ));
    }
    let alias_header =
        resolved_from_alias.then(|| format!("{matched_name} -> {}", model.model_name));
    Ok((model, alias_header))
}

fn model_resolution_error(error: ModelsError) -> Response {
    match error {
        ModelsError::NotFound(_) => anthropic_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "The requested model was not found",
        ),
        _ => {
            tracing::error!(
                error_kind = "model_resolution",
                "Failed to resolve native Anthropic model"
            );
            anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "Failed to resolve model",
            )
        }
    }
}

async fn build_upstream_response(
    mut upstream: AnthropicRawResponse,
    endpoint: AnthropicRawEndpoint,
    stream: bool,
    billing: Option<NativeBillingContext>,
    concurrent_slot: Option<ConcurrentRequestGuard>,
    alias_from: Option<String>,
    signing: Option<MessageSigningContext>,
) -> Response {
    let status = upstream.status;
    if status.is_success() && endpoint == AnthropicRawEndpoint::Messages && !stream {
        let bytes = match collect_body(&mut upstream).await {
            Ok(bytes) => bytes,
            Err(_) => {
                tracing::error!(
                    error_kind = "upstream_body",
                    "Failed to read native Anthropic response body"
                );
                return anthropic_error(
                    StatusCode::BAD_GATEWAY,
                    "api_error",
                    "Anthropic upstream response was interrupted",
                );
            }
        };
        let usage = match parse_non_stream_usage(&bytes) {
            Ok(usage) => usage,
            Err(_) => {
                tracing::error!(
                    error_kind = "invalid_upstream_usage",
                    "Native Anthropic response omitted valid usage"
                );
                return anthropic_error(
                    StatusCode::BAD_GATEWAY,
                    "api_error",
                    "Anthropic upstream response omitted valid usage",
                );
            }
        };
        let reason = usage.stop_reason.clone().unwrap_or(StopReason::Incomplete);
        let inference_id = billing
            .as_ref()
            .and_then(|b| b.usage_ticket.as_ref())
            .map(|ticket| ticket.request_id());
        let message_id = usage.provider_request_id.clone();
        let response_hash = signatures::body_hash(&bytes);
        // Once a full response has arrived, cancellation must not interrupt
        // billing or receipt storage. Only hashes/IDs enter the signing task.
        let finalized = tokio::spawn(services::detached::track(async move {
            let mut receipt = signing.zip(message_id);
            if let Some(billing) = billing {
                record_native_usage(billing, usage, reason).await?;
            }
            if let Some((signing, id)) = receipt.take() {
                signing.store(id, response_hash).await;
            }
            Ok::<_, services::usage::UsageError>(())
        }))
        .await;
        let failed = match finalized {
            Ok(Ok(())) => false,
            Ok(Err(_)) => {
                tracing::error!(
                    error_kind = "usage_write_failed",
                    "Failed to record native Anthropic usage"
                );
                true
            }
            Err(error) => {
                // JoinError's Display can include an arbitrary panic payload.
                tracing::error!(
                    task_panicked = error.is_panic(),
                    task_cancelled = error.is_cancelled(),
                    "Native Anthropic usage finalization task failed"
                );
                true
            }
        };
        if failed {
            return anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "Failed to record usage",
            );
        }
        return response_from_bytes(status, upstream.headers, bytes, alias_from, inference_id);
    }

    let request_usage_id = billing
        .as_ref()
        .and_then(|b| b.usage_ticket.as_ref())
        .map(|ticket| ticket.request_id());
    let mut inference_id = None;
    let body = if status.is_success() && endpoint == AnthropicRawEndpoint::Messages && stream {
        // Construct the billing-owning stream before the first await so a
        // client disconnect (or the peek timeout) during the peek still runs
        // its Drop and records whatever usage the parser has seen.
        let mut usage_stream = NativeUsageStream {
            // Observe usage before signature framing so cancellation cannot
            // lose usage in an upstream chunk or an incomplete SSE frame.
            inner: upstream.body,
            parser: SseUsageParser::default(),
            prelude: VecDeque::new(),
            inner_done: false,
            billing,
            concurrent_slot,
            runtime_handle: tokio::runtime::Handle::current(),
        };
        let _ = tokio::time::timeout(STREAM_ID_PEEK_TIMEOUT, usage_stream.peek_message_id()).await;
        inference_id = request_usage_id;
        if usage_stream.parser.usage.provider_request_id.is_none() {
            tracing::warn!(
                "Native Anthropic stream did not reveal a message id before response start"
            );
        }
        let usage_stream: AnthropicRawBody = Box::pin(usage_stream);
        Body::from_stream(match signing {
            Some(signing) => signatures::signed_stream(usage_stream, signing),
            None => usage_stream,
        })
    } else {
        Body::from_stream(upstream.body)
    };
    response_from_body(status, upstream.headers, body, alias_from, inference_id)
}

async fn collect_body(upstream: &mut AnthropicRawResponse) -> Result<Vec<u8>, AnthropicRawError> {
    use futures_util::StreamExt as _;
    let mut body = Vec::new();
    while let Some(chunk) = upstream.body.next().await {
        body.extend_from_slice(&chunk?);
    }
    Ok(body)
}

fn parse_non_stream_usage(body: &[u8]) -> Result<NativeUsage, &'static str> {
    let response = serde_json::from_slice::<serde_json::Value>(body)
        .map_err(|_| "response body was not valid JSON")?;
    let raw_usage = response
        .get("usage")
        .and_then(serde_json::Value::as_object)
        .ok_or("response body did not contain a usage object")?;
    let input_tokens = required_non_negative_token_count(raw_usage, "input_tokens")?;
    let output_tokens = required_non_negative_token_count(raw_usage, "output_tokens")?;
    let mut usage = NativeUsage {
        provider_request_id: response
            .get("id")
            .and_then(serde_json::Value::as_str)
            .filter(|id| valid_message_id(id))
            .map(str::to_string),
        input_tokens,
        output_tokens,
        stop_reason: response
            .get("stop_reason")
            .and_then(serde_json::Value::as_str)
            .map(map_stop_reason),
        ..Default::default()
    };
    usage.apply_usage_object(raw_usage);
    Ok(usage)
}

fn required_non_negative_token_count(
    usage: &serde_json::Map<String, serde_json::Value>,
    field: &'static str,
) -> Result<i64, &'static str> {
    usage
        .get(field)
        .and_then(serde_json::Value::as_i64)
        .filter(|value| *value >= 0)
        .ok_or("usage token counts must be non-negative integers")
}

async fn record_native_usage(
    context: NativeBillingContext,
    usage: NativeUsage,
    stop_reason: StopReason,
) -> Result<(), services::usage::UsageError> {
    let input_tokens = usage.input_tokens_for_billing();
    let output_tokens = usage.output_tokens_for_billing();
    if input_tokens == 0 && output_tokens == 0 {
        tracing::warn!("Native Anthropic response carried no billable usage");
        return Ok(());
    }

    // The request id when the usage goes to the usage destination; a process with none keys
    // its database row by the provider message id (a random id when it has none).
    let inference_id = context
        .usage_ticket
        .as_ref()
        .map(|ticket| ticket.request_id())
        .or_else(|| usage.inference_id())
        .unwrap_or_else(Uuid::new_v4);
    let request = RecordUsageServiceRequest {
        input_tokens,
        output_tokens,
        cache_read_tokens: usage.cache_read_tokens_for_billing(),
        cache_write: (usage.cache_write_tokens_for_billing() > 0).then_some(CacheWriteBilling {
            tokens: usage.cache_write_tokens_for_billing(),
            cost_per_token: context.cache_write_cost_per_token,
        }),
        inference_id: Some(inference_id),
        provider_request_id: usage.provider_request_id,
        stop_reason: Some(stop_reason),
        provider_attribution: context.provider_attribution,
        ..RecordUsageServiceRequest::base(
            services::usage::BillingIdentity {
                organization_id: context.organization_id,
                workspace_id: context.workspace_id,
                api_key_id: context.api_key_id,
                model_id: context.model_id,
            },
            context.inference_type,
        )
    };

    services::usage_sink::record(request, context.usage_ticket, &context.model_name).await
}

fn response_from_bytes(
    status: StatusCode,
    headers: HeaderMap,
    body: Vec<u8>,
    alias_from: Option<String>,
    inference_id: Option<Uuid>,
) -> Response {
    response_from_body(status, headers, Body::from(body), alias_from, inference_id)
}

fn response_from_body(
    status: StatusCode,
    headers: HeaderMap,
    body: Body,
    alias_from: Option<String>,
    inference_id: Option<Uuid>,
) -> Response {
    let mut response = Response::new(body);
    *response.status_mut() = status;
    for (name, value) in headers {
        let Some(name) = name else { continue };
        if is_forwardable_upstream_header(&name) {
            response.headers_mut().append(name, value);
        }
    }
    response.headers_mut().insert(
        "x-serving-provider",
        HeaderValue::from_static("non-attested"),
    );
    add_model_headers(&mut response, alias_from, inference_id);
    response
}

fn add_model_headers(
    response: &mut Response,
    alias_from: Option<String>,
    inference_id: Option<Uuid>,
) {
    if let Some(inference_id) = inference_id {
        if let Ok(value) = HeaderValue::from_str(&inference_id.to_string()) {
            response.headers_mut().insert(HEADER_INFERENCE_ID, value);
        }
    }
    if let Some(alias) = alias_from.and_then(|alias| HeaderValue::from_str(&alias).ok()) {
        response
            .headers_mut()
            .insert(HEADER_MODEL_ALIAS_RESOLVED, alias);
    }
}

fn is_forwardable_upstream_header(name: &header::HeaderName) -> bool {
    matches!(name.as_str(), "content-type" | "request-id" | "retry-after")
}

fn admission_error(status_code: u16, message: String) -> AnthropicRouteError {
    AnthropicRouteError::new(
        StatusCode::from_u16(status_code).unwrap_or(StatusCode::SERVICE_UNAVAILABLE),
        match status_code {
            400 => "invalid_request_error",
            402 => "billing_error",
            403 => "permission_error",
            429 => "rate_limit_error",
            _ => "api_error",
        },
        message,
    )
}

fn anthropic_error(
    status: StatusCode,
    error_type: impl Into<String>,
    message: impl Into<String>,
) -> Response {
    (
        status,
        axum::Json(AnthropicErrorResponse::new(error_type, message)),
    )
        .into_response()
}

fn update_non_negative(target: &mut i64, value: Option<&serde_json::Value>) {
    if let Some(value) = value
        .and_then(serde_json::Value::as_i64)
        .filter(|value| *value >= 0)
    {
        *target = value;
    }
}

fn saturating_token_count(value: i64) -> i32 {
    i32::try_from(value.max(0)).unwrap_or(i32::MAX)
}

fn map_stop_reason(reason: &str) -> StopReason {
    match reason {
        "end_turn" => StopReason::Completed,
        "max_tokens" => StopReason::Length,
        "refusal" => StopReason::ContentFilter,
        "stop_sequence" => StopReason::Stop,
        "tool_use" => StopReason::ToolCalls,
        other => StopReason::Other(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn request_headers() -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));
        headers
    }

    fn base_body() -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap()
    }

    #[test]
    fn ephemeral_key_mode_alone_is_rejected() {
        let mut headers = HeaderMap::new();
        headers.insert("x-key-mode", HeaderValue::from_static("ephemeral"));

        let error = reject_e2ee(&headers).unwrap_err();

        assert_eq!(error.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn admission_errors_have_protocol_specific_types() {
        for (code, kind) in [
            (400, "invalid_request_error"),
            (402, "billing_error"),
            (403, "permission_error"),
            (429, "rate_limit_error"),
            (503, "api_error"),
        ] {
            let response = admission_error(code, "admission message".into()).into_response();
            assert_eq!(response.status().as_u16(), code);
            let bytes = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["type"], kind);
            assert_eq!(body["error"]["message"], "admission message");
        }
    }

    #[test]
    fn preparation_keeps_unknown_body_fields() {
        let mut body: serde_json::Value = serde_json::from_slice(&base_body()).unwrap();
        body["future_field"] = serde_json::json!({"nested": [1, 2, 3]});
        let prepared = prepare_request(
            &request_headers(),
            None,
            &serde_json::to_vec(&body).unwrap(),
            AnthropicRawEndpoint::Messages,
            &[],
        )
        .unwrap();

        assert_eq!(prepared.body["future_field"], body["future_field"]);
        assert_eq!(prepared.requested_model, "claude-sonnet-4-6");
        assert!(!prepared.stream);
    }

    /// The default `anthropic-beta` header sent by Claude Code 2.1.272, plus
    /// `redact-thinking-2026-02-12`, which it adds conditionally.
    const CLAUDE_CODE_BETAS: &str = "claude-code-20250219,interleaved-thinking-2025-05-14,\
thinking-token-count-2026-05-13,context-management-2025-06-27,\
prompt-caching-scope-2026-01-05,mid-conversation-system-2026-04-07,\
advisor-tool-2026-03-01,effort-2025-11-24,fallback-credit-2026-06-01,afk-mode-2026-01-31,\
per-turn-control-2026-07-01,mid-conversation-tool-changes-2026-07-01,\
redact-thinking-2026-02-12";

    #[test]
    fn beta_tokens_are_relayed_verbatim_and_deduplicated() {
        let mut headers = request_headers();
        headers.append(
            "anthropic-beta",
            HeaderValue::from_static("claude-code-20250219,interleaved-thinking-2025-05-14"),
        );
        headers.append(
            "anthropic-beta",
            HeaderValue::from_static("claude-code-20250219, future-beta-2099-12-31"),
        );
        assert_eq!(
            normalized_beta_header(&headers, &[]).unwrap().as_deref(),
            Some("claude-code-20250219,interleaved-thinking-2025-05-14,future-beta-2099-12-31")
        );

        // A token this endpoint has never heard of is Anthropic's call, not ours.
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_static("fast-mode-2026-02-01"),
        );
        assert_eq!(
            normalized_beta_header(&headers, &[]).unwrap().as_deref(),
            Some("fast-mode-2026-02-01")
        );

        assert_eq!(
            normalized_beta_header(&request_headers(), &[]).unwrap(),
            None
        );
    }

    #[test]
    fn beta_token_deduplication_preserves_case() {
        let mut headers = request_headers();
        headers.insert("anthropic-beta", HeaderValue::from_static("beta,BETA,beta"));
        // Preserve provider-visible spelling; only identical tokens deduplicate.
        // Operator denial intentionally covers all case variants instead.
        assert_eq!(
            normalized_beta_header(&headers, &[]).unwrap().as_deref(),
            Some("beta,BETA")
        );
        assert!(normalized_beta_header(&headers, &["BeTa".to_string()]).is_err());
    }

    #[test]
    fn current_claude_code_beta_set_and_query_are_accepted() {
        let mut headers = request_headers();
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_str(CLAUDE_CODE_BETAS).unwrap(),
        );
        let prepared = prepare_request(
            &headers,
            Some("beta=true"),
            &base_body(),
            AnthropicRawEndpoint::Messages,
            &[],
        )
        .unwrap();

        assert!(prepared.beta_query);
        assert_eq!(prepared.headers.beta.as_deref(), Some(CLAUDE_CODE_BETAS));
        assert!(normalize_query(Some("future=true")).is_err());
    }

    #[test]
    fn denied_beta_tokens_are_rejected_case_insensitively() {
        let denied = vec!["fast-mode-2026-02-01".to_string()];
        let mut headers = request_headers();
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_static("Fast-Mode-2026-02-01,claude-code-20250219"),
        );
        let error = normalized_beta_header(&headers, &denied).unwrap_err();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(error.message.contains("disabled"));

        headers.insert(
            "anthropic-beta",
            HeaderValue::from_static("claude-code-20250219"),
        );
        assert_eq!(
            normalized_beta_header(&headers, &denied)
                .unwrap()
                .as_deref(),
            Some("claude-code-20250219")
        );
    }

    #[test]
    fn malformed_beta_tokens_are_rejected() {
        let over_long = "a".repeat(MAX_BETA_TOKEN_LEN + 1);
        let too_many = (0..=MAX_BETA_TOKENS)
            .map(|index| format!("beta-{index}"))
            .collect::<Vec<_>>()
            .join(",");
        for value in [
            "claude code",
            "foo;bar",
            "\"quoted\"",
            &over_long,
            &too_many,
        ] {
            let mut headers = request_headers();
            headers.insert("anthropic-beta", HeaderValue::from_str(value).unwrap());
            let error = normalized_beta_header(&headers, &[]).unwrap_err();
            assert_eq!(error.status, StatusCode::BAD_REQUEST);
            // Must not read like the retired allowlist: an operator or syntax
            // refusal has to be distinguishable from a stale gate in triage.
            assert!(!error.message.contains("is not supported"), "{value}");
        }

        let mut headers = request_headers();
        headers.insert("anthropic-beta", HeaderValue::from_bytes(b"\xff").unwrap());
        assert!(normalized_beta_header(&headers, &[]).is_err());
    }

    #[test]
    fn beta_token_limits_are_inclusive() {
        // Exactly the maximum token length and distinct-token count are valid.
        let mut headers = request_headers();
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_str(&"a".repeat(MAX_BETA_TOKEN_LEN)).unwrap(),
        );
        assert!(normalized_beta_header(&headers, &[]).is_ok());

        let at_limit = (0..MAX_BETA_TOKENS)
            .map(|index| format!("beta-{index}"))
            .collect::<Vec<_>>()
            .join(",");
        headers.insert("anthropic-beta", HeaderValue::from_str(&at_limit).unwrap());
        assert_eq!(
            normalized_beta_header(&headers, &[]).unwrap().as_deref(),
            Some(at_limit.as_str())
        );
        // A duplicate does not consume another distinct-token slot.
        headers.append("anthropic-beta", HeaderValue::from_static("beta-0"));
        assert_eq!(
            normalized_beta_header(&headers, &[]).unwrap().as_deref(),
            Some(at_limit.as_str())
        );
        headers.append("anthropic-beta", HeaderValue::from_static("beta-extra"));
        let error = normalized_beta_header(&headers, &[]).unwrap_err();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(error.message.contains("more than 64 distinct tokens"));
    }

    #[test]
    fn beta_header_alone_never_unlocks_a_body_gated_feature() {
        let mut headers = request_headers();
        headers.insert(
            "anthropic-beta",
            HeaderValue::from_static("fast-mode-2026-02-01"),
        );
        let prepared = prepare_request(
            &headers,
            None,
            &base_body(),
            AnthropicRawEndpoint::Messages,
            &[],
        )
        .unwrap();
        assert_eq!(
            prepared.headers.beta.as_deref(),
            Some("fast-mode-2026-02-01")
        );

        // `PreparedRequest` is deliberately not `Debug` (it holds the customer
        // body), so inspect the error arm directly rather than `unwrap_err`.
        let mut body: serde_json::Value = serde_json::from_slice(&base_body()).unwrap();
        body["speed"] = serde_json::json!("fast");
        let Err(error) = prepare_request(
            &headers,
            None,
            &serde_json::to_vec(&body).unwrap(),
            AnthropicRawEndpoint::Messages,
            &[],
        ) else {
            panic!("speed=fast must stay rejected regardless of the beta header");
        };
        assert!(error.message.contains("speed=fast"));
    }

    #[test]
    fn premium_and_server_features_are_rejected_but_client_tools_are_allowed() {
        let headers = request_headers();
        let client_tool = serde_json::json!({
            "model": "claude-sonnet-4-6",
            "tools": [
                {"name": "lookup", "input_schema": {"type": "object"}},
                {"type": "custom", "name": "explicit", "input_schema": {
                    "type": "object",
                    "properties": {"cache_control": {"ttl": "1h"}},
                    "cache_control": {"ttl": "1h"}
                }}
            ]
        });
        assert!(reject_unsupported_features(&headers, client_tool.as_object().unwrap()).is_ok());

        for body in [
            serde_json::json!({"speed": "fast"}),
            serde_json::json!({"service_tier": "auto"}),
            serde_json::json!({"inference_geo": "us"}),
            serde_json::json!({"mcp_servers": []}),
            serde_json::json!({"tools": [{"type": "web_search_20260209", "name": "web_search"}]}),
            serde_json::json!({"tools": [{"type": "future_server_tool", "name": "future"}]}),
            serde_json::json!({"container": "container_1"}),
            serde_json::json!({"fallbacks": [{"model": "claude-fallback"}]}),
            serde_json::json!({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral", "ttl": "1h"}}]}]}),
        ] {
            assert!(reject_unsupported_features(&headers, body.as_object().unwrap()).is_err());
        }

        let tool_input_with_cache_shaped_data = serde_json::json!({
            "messages": [{
                "role": "assistant",
                "content": [{
                    "type": "tool_use",
                    "name": "remember",
                    "input": {"cache_control": {"ttl": "1h"}}
                }]
            }]
        });
        assert!(reject_unsupported_features(
            &headers,
            tool_input_with_cache_shaped_data.as_object().unwrap(),
        )
        .is_ok());
    }

    /// A request whose one `cache_control`, at each position the Messages API defines, has
    /// the given value.
    fn cache_control_positions(
        cache_control: serde_json::Value,
    ) -> Vec<(&'static str, serde_json::Value)> {
        let text = serde_json::json!([
            {"type": "text", "text": "hi", "cache_control": cache_control}
        ]);
        let message = |content: serde_json::Value| {
            let message = serde_json::json!({"role": "user", "content": content});
            serde_json::json!({ "messages": [message] })
        };
        vec![
            (
                "top level",
                serde_json::json!({"cache_control": cache_control}),
            ),
            ("system", serde_json::json!({"system": text})),
            (
                "tool",
                serde_json::json!({"tools": [
                    {"name": "lookup", "input_schema": {}, "cache_control": cache_control}
                ]}),
            ),
            ("message", message(text.clone())),
            (
                "tool result content",
                message(serde_json::json!([
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": text}
                ])),
            ),
            (
                "search result content",
                message(serde_json::json!([
                    {"type": "search_result", "source": "https://example.com", "title": "t",
                     "content": text}
                ])),
            ),
            (
                "document content",
                message(serde_json::json!([
                    {"type": "document", "source": {"type": "content", "content": text}}
                ])),
            ),
            (
                "document in a tool result",
                message(serde_json::json!([
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [
                        {"type": "document", "source": {"type": "content", "content": text}}
                    ]}
                ])),
            ),
        ]
    }

    #[test]
    fn one_hour_cache_ttl_is_rejected_at_every_protocol_position() {
        let headers = request_headers();
        let one_hour = serde_json::json!({"type": "ephemeral", "ttl": "1h"});
        for (position, body) in cache_control_positions(one_hour) {
            let error = reject_unsupported_features(&headers, body.as_object().unwrap())
                .expect_err(position);
            assert_eq!(error.status, StatusCode::BAD_REQUEST, "{position}");
        }
        for allowed in [
            serde_json::json!({"type": "ephemeral"}),
            serde_json::json!({"type": "ephemeral", "ttl": "5m"}),
        ] {
            for (position, body) in cache_control_positions(allowed) {
                assert!(
                    reject_unsupported_features(&headers, body.as_object().unwrap()).is_ok(),
                    "{position}"
                );
            }
        }
    }

    #[test]
    fn non_stream_usage_keeps_anthropic_cache_accounting_invariants() {
        let usage = parse_non_stream_usage(
            br#"{"id":"msg_1","stop_reason":"end_turn","usage":{"input_tokens":10,"cache_read_input_tokens":80,"cache_creation_input_tokens":5,"output_tokens":7}}"#,
        )
        .unwrap();
        assert_eq!(usage.input_tokens_for_billing(), 95);
        assert_eq!(usage.cache_read_tokens_for_billing(), 80);
        assert_eq!(usage.cache_write_tokens_for_billing(), 5);
        assert_eq!(usage.output_tokens_for_billing(), 7);
        assert_eq!(usage.provider_request_id.as_deref(), Some("msg_1"));
        assert_eq!(usage.stop_reason, Some(StopReason::Completed));
    }

    #[test]
    fn non_stream_usage_rejects_missing_or_invalid_required_counts() {
        for body in [
            br#"{}"#.as_slice(),
            br#"{"usage":{}}"#.as_slice(),
            br#"{"usage":{"input_tokens":1,"output_tokens":-1}}"#.as_slice(),
            br#"{"usage":{"input_tokens":"1","output_tokens":1}}"#.as_slice(),
            br#"not-json"#.as_slice(),
        ] {
            assert!(parse_non_stream_usage(body).is_err());
        }
    }

    #[test]
    fn five_minute_cache_write_rate_rounds_non_divisible_prices() {
        assert_eq!(five_minute_cache_write_rate(3_000), Some(3_750));
        assert_eq!(five_minute_cache_write_rate(1), Some(1));
        assert_eq!(five_minute_cache_write_rate(-1), None);
        assert_eq!(five_minute_cache_write_rate(i64::MAX), None);
    }

    #[test]
    fn count_tokens_never_requires_or_creates_billing_state() {
        assert_eq!(
            prepare_billing_seed(AnthropicRawEndpoint::CountTokens, "not-a-uuid", -1).unwrap(),
            None
        );

        let api_key_id = Uuid::new_v4();
        let seed = prepare_billing_seed(
            AnthropicRawEndpoint::Messages,
            &api_key_id.to_string(),
            3_000,
        )
        .unwrap()
        .unwrap();
        assert_eq!(seed.api_key_id, api_key_id);
        assert_eq!(seed.cache_write_cost_per_token, 3_750);
    }

    #[test]
    fn sse_usage_parser_handles_fragmented_events() {
        let mut parser = SseUsageParser::default();
        parser.push(b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"usage\":{\"input_tokens\":4,\"cache_read_input_tokens\":20,\"cache_creation_input_tokens\":3}}}\n\nevent: message_delta\nda");
        parser.push(b"ta: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":9}}\n\n");
        let usage = parser.finish();

        assert_eq!(usage.provider_request_id.as_deref(), Some("msg_stream"));
        assert_eq!(usage.input_tokens_for_billing(), 27);
        assert_eq!(usage.cache_read_tokens_for_billing(), 20);
        assert_eq!(usage.cache_write_tokens_for_billing(), 3);
        assert_eq!(usage.output_tokens_for_billing(), 9);
        assert_eq!(usage.stop_reason, Some(StopReason::ToolCalls));
    }

    #[test]
    fn sse_usage_parser_resumes_after_oversized_content_line() {
        let mut parser = SseUsageParser::default();
        parser.push(
            b"data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"usage\":{\"input_tokens\":4}}}\n\n",
        );
        parser.push(&vec![b'x'; MAX_SSE_USAGE_LINE_BYTES + 1]);
        parser.push(
            b"\n\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n",
        );
        let usage = parser.finish();

        assert_eq!(usage.input_tokens_for_billing(), 4);
        assert_eq!(usage.output_tokens_for_billing(), 9);
        assert_eq!(usage.stop_reason, Some(StopReason::Completed));
    }

    #[test]
    fn upstream_response_headers_use_a_small_safe_allowlist() {
        let mut headers = HeaderMap::new();
        headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("123"));
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        headers.insert(header::RETRY_AFTER, HeaderValue::from_static("7"));
        headers.insert("request-id", HeaderValue::from_static("req_synthetic"));
        headers.insert(
            "anthropic-organization-id",
            HeaderValue::from_static("org_synthetic"),
        );
        headers.insert(
            "anthropic-ratelimit-requests-remaining",
            HeaderValue::from_static("42"),
        );
        let response = response_from_bytes(
            StatusCode::TOO_MANY_REQUESTS,
            headers,
            br#"{"type":"error"}"#.to_vec(),
            None,
            None,
        );
        assert!(response.headers().get(header::CONTENT_LENGTH).is_none());
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        assert_eq!(response.headers().get(header::RETRY_AFTER).unwrap(), "7");
        assert_eq!(
            response.headers().get("request-id").unwrap(),
            "req_synthetic"
        );
        assert!(response
            .headers()
            .get("anthropic-organization-id")
            .is_none());
        assert!(response
            .headers()
            .get("anthropic-ratelimit-requests-remaining")
            .is_none());
    }

    #[test]
    fn usage_inference_id_matches_the_chat_plane_hash_of_the_message_id() {
        let usage = parse_non_stream_usage(
            br#"{"id":"msg_1","usage":{"input_tokens":1,"output_tokens":1}}"#,
        )
        .unwrap();
        assert_eq!(
            usage.inference_id(),
            Some(services::usage::database_row_id("msg_1"))
        );

        let no_id =
            parse_non_stream_usage(br#"{"usage":{"input_tokens":1,"output_tokens":1}}"#).unwrap();
        assert_eq!(no_id.inference_id(), None);
    }

    #[test]
    fn responses_expose_the_inference_id_header_when_known() {
        let inference_id = services::usage::database_row_id("msg_header");
        let response = response_from_bytes(
            StatusCode::OK,
            HeaderMap::new(),
            br#"{"type":"message"}"#.to_vec(),
            None,
            Some(inference_id),
        );
        assert_eq!(
            response.headers().get(HEADER_INFERENCE_ID).unwrap(),
            &inference_id.to_string()
        );
    }

    fn raw_body_from(items: Vec<Result<Bytes, AnthropicRawError>>) -> AnthropicRawBody {
        Box::pin(futures_util::stream::iter(items))
    }

    fn usage_stream_over(
        items: Vec<Result<Bytes, AnthropicRawError>>,
        billing: Option<NativeBillingContext>,
    ) -> NativeUsageStream {
        NativeUsageStream {
            inner: raw_body_from(items),
            parser: SseUsageParser::default(),
            prelude: VecDeque::new(),
            inner_done: false,
            billing,
            concurrent_slot: None,
            runtime_handle: tokio::runtime::Handle::current(),
        }
    }

    #[tokio::test]
    async fn stream_peek_reveals_the_message_id_and_replays_bytes_verbatim() {
        let first = Bytes::from_static(b"event: message_start\nda");
        let second = Bytes::from_static(
            b"ta: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"usage\":{\"input_tokens\":4}}}\n\n",
        );
        let tail = Bytes::from_static(
            b"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n\n",
        );
        let mut stream = usage_stream_over(
            vec![Ok(first.clone()), Ok(second.clone()), Ok(tail.clone())],
            None,
        );
        stream.peek_message_id().await;

        assert_eq!(
            stream.parser.usage.inference_id(),
            Some(services::usage::database_row_id("msg_stream"))
        );
        assert!(!stream.inner_done);

        // The client must receive every byte exactly once and in order, and
        // the tee parser must keep accounting for post-peek usage events.
        use futures_util::StreamExt as _;
        let mut stream = Box::pin(stream);
        let mut replayed = Vec::new();
        while let Some(item) = stream.next().await {
            replayed.extend_from_slice(&item.unwrap());
        }
        let mut expected = Vec::new();
        expected.extend_from_slice(&first);
        expected.extend_from_slice(&second);
        expected.extend_from_slice(&tail);
        assert_eq!(replayed, expected);
        assert_eq!(stream.parser.finish().output_tokens_for_billing(), 9);
    }

    #[tokio::test]
    async fn stream_peek_gives_up_at_the_byte_cap_without_dropping_bytes() {
        let preamble = Bytes::from(vec![b'x'; MAX_STREAM_ID_PEEK_BYTES + 1]);
        let mut stream = usage_stream_over(
            vec![Ok(preamble.clone()), Ok(Bytes::from_static(b"tail"))],
            None,
        );
        stream.peek_message_id().await;

        assert_eq!(stream.parser.usage.inference_id(), None);
        assert!(!stream.inner_done);
        assert_eq!(stream.prelude.len(), 1);
        assert_eq!(stream.prelude[0].as_ref().unwrap(), &preamble);
    }

    #[tokio::test]
    async fn stream_peek_captures_an_immediate_upstream_end() {
        let mut stream = usage_stream_over(vec![], None);
        stream.peek_message_id().await;
        assert!(stream.prelude.is_empty());
        assert!(stream.inner_done);
    }

    /// What a native usage record billed.
    pub(super) struct RecordedUsage {
        pub(super) input_tokens: u64,
        pub(super) output_tokens: u64,
        pub(super) cache_read_tokens: u64,
        pub(super) cache_write_tokens: u64,
        pub(super) stop_reason: Option<StopReason>,
    }

    static SINK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A usage destination installed for one test (tests that bill share the process-wide
    /// destination, so they run one at a time).
    pub(super) struct RecordingUsageService {
        pub(super) sink: Arc<services::usage_sink::MemorySink>,
        _serial: std::sync::MutexGuard<'static, ()>,
    }

    impl Drop for RecordingUsageService {
        fn drop(&mut self) {
            services::usage_sink::uninstall();
        }
    }

    impl RecordingUsageService {
        pub(super) fn new() -> Self {
            let serial = SINK_LOCK.lock().unwrap_or_else(|p| p.into_inner());
            let sink = Arc::new(services::usage_sink::MemorySink::default());
            services::usage_sink::install_from_config(
                services::usage_sink::UsageSinkConfig {
                    max_attempts: 1,
                    topics: services::usage_sink::TopicArns {
                        usage: "usage-topic".into(),
                        usage_priority: "usage-priority-topic".into(),
                    },
                    spill_queue_url: "spill-location".into(),
                    credentials_url: "http://127.0.0.1:9912".into(),
                    region: "us-east-1".into(),
                    test_endpoint_url: None,
                    producer: services::usage_sink::Producer::new(
                        "dev",
                        "api-test",
                        "api-test",
                        &"0".repeat(40),
                    )
                    .unwrap(),
                    drain: std::time::Duration::from_secs(60),
                },
                sink.clone(),
                sink.clone(),
                Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
            );
            Self {
                sink,
                _serial: serial,
            }
        }

        /// A destination that refuses every record.
        pub(super) fn failing() -> Self {
            let usage = Self::new();
            usage
                .sink
                .down
                .store(true, std::sync::atomic::Ordering::SeqCst);
            usage
                .sink
                .spill_down
                .store(true, std::sync::atomic::Ordering::SeqCst);
            usage
        }

        /// The usage records published so far.
        pub(super) fn published(&self) -> Vec<serde_json::Value> {
            self.sink
                .sent_to(services::usage_sink::Destination::Usage)
                .iter()
                .map(|body| serde_json::from_str(body).unwrap())
                .collect()
        }
    }

    pub(super) async fn billing_context(usage: &RecordingUsageService) -> NativeBillingContext {
        let _ = usage;
        let organization_id = Uuid::new_v4();
        let workspace_id = Uuid::new_v4();
        let api_key_id = Uuid::new_v4();
        let request_id = Uuid::now_v7();
        let allowed: cp_client::admit::AdmitAllowed = serde_json::from_value(serde_json::json!({
            "decision": "allow", "status": "ok", "tier": "headroom",
            "org_id": organization_id.to_string(),
            "api_key_id": api_key_id.to_string(),
            "identity": {"workspace_id": workspace_id.to_string(),
                "created_by_user_id": Uuid::nil().to_string()},
            "admission": {"est_micro": 10, "est_tokens": 10, "dp": "dp1", "scopes": [],
                "prices": [[{"meter": "input_tokens", "price_per_m_nano": 1000},
                            {"meter": "output_tokens", "price_per_m_nano": 2000},
                            {"meter": "cached_input_tokens", "price_per_m_nano": 100},
                            {"meter": "cache_write_tokens", "price_per_m_nano": 1250}]]},
            "route": [{"provider_id": "p", "provider_type": "vllm", "upstream_model": "m",
                "endpoint_ref": "f", "price_idx": 0}],
            "catalog_version": 1, "request_id": request_id.to_string(),
        }))
        .unwrap();
        let admitted = services::usage_sink::request_usage(services::usage_sink::AdmissionFacts {
            started: std::time::Instant::now(),
            request_id,
            first_attempt: 0,
            product: cp_client::admit::Product::Chat,
            allowed,
        });
        let usage_ticket = services::usage_sink::with_request_usage(admitted, async {
            services::usage_sink::ticket()
        })
        .await;
        NativeBillingContext {
            organization_id,
            workspace_id,
            api_key_id,
            model_id: Uuid::new_v4(),
            inference_type: InferenceType::ChatCompletionStream,
            provider_attribution: ProviderAttribution::default(),
            cache_write_cost_per_token: 0,
            usage_ticket,
            model_name: "claude-test".to_string(),
        }
    }

    /// Billing runs on a spawned blocking task after the stream finishes;
    /// poll briefly instead of racing it.
    pub(super) async fn wait_for_recorded_usage(
        usage_service: &RecordingUsageService,
    ) -> RecordedUsage {
        for _ in 0..200 {
            if let Some(record) = usage_service.published().pop() {
                let qty = |meter: &str| -> u64 {
                    record["payload"]["meters"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .find(|line| line["meter"] == meter)
                        .map_or(0, |line| line["qty"].as_u64().unwrap())
                };
                let stop_reason =
                    record["payload"]["stop_reason"]
                        .as_str()
                        .map(|reason| match reason {
                            "completed" => StopReason::Completed,
                            "incomplete" => StopReason::Incomplete,
                            "client_disconnect" => StopReason::ClientDisconnect,
                            "provider_error" => StopReason::ProviderError,
                            other => panic!("unexpected stop reason {other}"),
                        });
                return RecordedUsage {
                    input_tokens: qty("input_tokens")
                        + qty("cached_input_tokens")
                        + qty("cache_write_tokens"),
                    output_tokens: qty("output_tokens"),
                    cache_read_tokens: qty("cached_input_tokens"),
                    cache_write_tokens: qty("cache_write_tokens"),
                    stop_reason,
                };
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("usage was not recorded within 2s");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn disconnected_native_output_uses_estimate_and_preserves_cache_usage() {
        for (final_usage, expected) in [(false, 12), (true, 7)] {
            let service = RecordingUsageService::new();
            let context = billing_context(&service).await;
            let mut stream = usage_stream_over(vec![], Some(context));
            let start = serde_json::json!({"type":"message_start", "message": {"id":"msg_estimate", "usage":{"input_tokens":4,"output_tokens":1,"cache_read_input_tokens":20,"cache_creation_input_tokens":3}}});
            stream.parser.apply_event(&start);
            for (kind, field) in [
                ("text_delta", "text"),
                ("thinking_delta", "thinking"),
                ("input_json_delta", "partial_json"),
            ] {
                stream.parser.apply_event(&serde_json::json!({"type":"content_block_delta", "delta": {"type":kind, field:"abcdefghijklmnop"}}));
            }
            if final_usage {
                stream.parser.apply_event(
                    &serde_json::json!({"type":"message_delta", "usage":{"output_tokens":7}}),
                );
            }
            drop(stream);
            let recorded = wait_for_recorded_usage(&service).await;
            assert_eq!(recorded.output_tokens, expected);
            assert_eq!(recorded.input_tokens, 27);
            assert_eq!(recorded.cache_read_tokens, 20);
            assert_eq!(recorded.cache_write_tokens, 3);
            assert_eq!(recorded.stop_reason, Some(StopReason::ClientDisconnect));
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_published_stream_records_under_its_request_id() {
        let usage_service = RecordingUsageService::new();
        let context = billing_context(&usage_service).await;
        let request_id = context.usage_ticket.as_ref().unwrap().request_id();
        let mut stream = usage_stream_over(
            vec![
                Ok(Bytes::from_static(
                    b"data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"usage\":{\"input_tokens\":4}}}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n\n",
                )),
            ],
            Some(context),
        );
        stream.peek_message_id().await;

        use futures_util::StreamExt as _;
        let mut stream = Box::pin(stream);
        while let Some(item) = stream.next().await {
            item.unwrap();
        }
        drop(stream);
        let recorded = wait_for_recorded_usage(&usage_service).await;
        assert_eq!(recorded.stop_reason, Some(StopReason::Completed));
        let sent = usage_service
            .sink
            .sent_to(services::usage_sink::Destination::Usage);
        assert_eq!(sent.len(), 1);
        let record: serde_json::Value = serde_json::from_str(&sent[0]).unwrap();
        assert_eq!(record["payload"]["request_id"], request_id.to_string());
        assert_eq!(record["payload"]["meters"][0]["qty"], 4);
        assert_eq!(record["payload"]["meters"][1]["qty"], 9);
        assert!(
            !sent[0].contains("msg_stream"),
            "no provider id in a record"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stream_ending_without_a_declared_stop_reason_is_billed_as_incomplete() {
        let usage_service = RecordingUsageService::new();
        let context = billing_context(&usage_service).await;
        let mut stream = usage_stream_over(
            vec![
                Ok(Bytes::from_static(
                    b"data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"usage\":{\"input_tokens\":4}}}\n\n",
                )),
                Ok(Bytes::from_static(
                    b"data: {\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"output_tokens\":9}}\n\n",
                )),
            ],
            Some(context),
        );
        stream.peek_message_id().await;

        use futures_util::StreamExt as _;
        let mut stream = Box::pin(stream);
        while let Some(item) = stream.next().await {
            item.unwrap();
        }
        drop(stream);

        let recorded = wait_for_recorded_usage(&usage_service).await;
        assert_eq!(recorded.stop_reason, Some(StopReason::Incomplete));
        assert_eq!(recorded.output_tokens, 9);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn upstream_ending_before_a_parseable_id_is_billed_as_incomplete() {
        let usage_service = RecordingUsageService::new();
        let context = billing_context(&usage_service).await;
        let leading = Bytes::from_static(
            b"data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"usage\":{\"input_tokens\":4}}}",
        );
        let mut stream = usage_stream_over(vec![Ok(leading)], Some(context));
        stream.peek_message_id().await;
        assert!(stream.inner_done);

        use futures_util::StreamExt as _;
        let mut stream = Box::pin(stream);
        while let Some(item) = stream.next().await {
            item.unwrap();
        }
        drop(stream);

        let recorded = wait_for_recorded_usage(&usage_service).await;
        assert_eq!(recorded.stop_reason, Some(StopReason::Incomplete));
        assert_eq!(recorded.input_tokens, 4);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn upstream_error_during_peek_is_replayed_and_billed_as_provider_error() {
        let usage_service = RecordingUsageService::new();
        let context = billing_context(&usage_service).await;
        // No trailing newline: the peek cannot parse the id from the
        // buffered line, so it keeps reading and captures the error;
        // `finish()` still recovers the id and tokens for billing.
        let leading = Bytes::from_static(
            b"data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",\"usage\":{\"input_tokens\":4}}}",
        );
        let mut stream = usage_stream_over(
            vec![
                Ok(leading.clone()),
                Err(AnthropicRawError::Transport("upstream died".to_string())),
            ],
            Some(context),
        );
        stream.peek_message_id().await;
        assert!(stream.inner_done);
        assert_eq!(stream.prelude.len(), 2);

        use futures_util::StreamExt as _;
        let mut stream = Box::pin(stream);
        let first = stream.next().await.expect("peeked bytes replay first");
        assert_eq!(first.unwrap(), leading);
        let second = stream.next().await.expect("the captured error replays");
        assert!(second.is_err());
        assert!(stream.next().await.is_none());
        drop(stream);

        let recorded = wait_for_recorded_usage(&usage_service).await;
        assert_eq!(recorded.stop_reason, Some(StopReason::ProviderError));
        assert_eq!(recorded.input_tokens, 4);
    }
}
