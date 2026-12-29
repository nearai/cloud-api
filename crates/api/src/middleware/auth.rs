use axum::{
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::Response,
};
use services::attestation::GatewayProfile;
use services::models::ModelsServiceTrait;
use std::sync::Arc;
use tracing::debug;

use super::admission_ctx::RequestAdmission;
use super::admit_input::{self, RouteFamily};
use super::authorize::{invalid_key, unavailable, AuthRejection};
use cp_client::admit::MAX_MODEL_LEN;

type AnthropicAuthRejection = (
    StatusCode,
    axum::http::HeaderMap,
    axum::Json<crate::models::AnthropicErrorResponse>,
);

fn anthropic_auth_token(headers: &axum::http::HeaderMap) -> Result<&str, &'static str> {
    if let Some(value) = headers.get("x-api-key") {
        return value
            .to_str()
            .ok()
            .filter(|value| !value.is_empty())
            .ok_or("Invalid x-api-key header");
    }

    headers
        .get("authorization")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .filter(|value| !value.is_empty())
        .ok_or("Missing x-api-key or Bearer authorization")
}

fn anthropic_auth_rejection(
    status: StatusCode,
    message: impl Into<String>,
) -> AnthropicAuthRejection {
    // A 402 for credit or spend keeps the type the usage check gave it.
    let error_type = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        _ => super::usage::anthropic_refusal_type(status),
    };
    (
        status,
        axum::http::HeaderMap::new(),
        axum::Json(crate::models::AnthropicErrorResponse::new(
            error_type, message,
        )),
    )
}

/// A key-middleware refusal in the Anthropic envelope, keeping its `Retry-After`.
fn anthropic_from(rejection: AuthRejection) -> AnthropicAuthRejection {
    let (status, mut headers, body) =
        anthropic_auth_rejection(rejection.status, rejection.body.error.message);
    if let Some(secs) = rejection.retry_after_secs {
        headers.insert(
            axum::http::header::RETRY_AFTER,
            axum::http::HeaderValue::from(secs),
        );
    }
    (status, headers, body)
}

/// Authenticated API key with workspace and organization context
#[derive(Clone, Debug)]
pub struct AuthenticatedApiKey {
    pub gateway_profile: Option<services::attestation::GatewayProfile>,
    pub api_key: services::workspace::ApiKey,
    pub workspace: services::workspace::Workspace,
    pub organization: services::organization::Organization,
    /// What the platform API decided for this request (models allowed, concurrency limit,
    /// long-context policy); `None` when the key was authenticated locally.
    pub policy: Option<Arc<services::request_policy::RequestPolicy>>,
}

impl AuthenticatedApiKey {
    /// The owner recorded with every signature this key creates. Signature
    /// reads are not limited to it.
    pub fn signature_owner(&self) -> services::attestation::SignatureOwner {
        services::attestation::SignatureOwner {
            gateway_profile: self.gateway_profile,
            organization_id: self.organization.id.0,
            workspace_id: self.workspace.id.0,
        }
    }
}
/// The caller's API key to carry into cloud-platform reads. Copied only for a
/// successful key.
fn caller_key(token: Option<&str>) -> Option<String> {
    token.map(str::to_owned)
}

fn bearer(auth_header: Option<&str>) -> Option<&str> {
    auth_header.and_then(|value| value.strip_prefix("Bearer "))
}

/// Runs the rest of an API-key request with the caller's key in scope, for the
/// cloud-platform reads that answer only for that key (model access).
async fn with_caller_key(
    token: Option<String>,
    policy: Option<Arc<services::request_policy::RequestPolicy>>,
    request: impl std::future::Future<Output = Response>,
) -> Response {
    let request = async move {
        match policy {
            Some(policy) => services::request_policy::with_request_policy(policy, request).await,
            None => request.await,
        }
    };
    match token {
        Some(token) => cp_client::with_caller_credential(token, request).await,
        None => request.await,
    }
}

/// The authenticated request's ids, which the self-hosted inference calls
/// made while serving it send upstream. Taken from the server-chosen request
/// id and the authenticated key only, never from client headers or the body.
fn tracing_context_for(
    request: &Request,
    api_key: &AuthenticatedApiKey,
) -> Option<inference_providers::tracing_context::TracingContext> {
    let correlation = request
        .extensions()
        .get::<super::request_correlation::RequestCorrelation>()?;
    Some(inference_providers::tracing_context::TracingContext {
        request_id: correlation.request_id,
        org_id: api_key.organization.id.0,
        workspace_id: api_key.workspace.id.0,
    })
}

/// Name the authenticated tenant on the request's span, so every line logged
/// while serving it carries the ids.
pub(crate) fn record_tenant_on_span(api_key: &AuthenticatedApiKey) {
    let span = tracing::Span::current();
    span.record("org_id", tracing::field::display(api_key.organization.id.0));
    span.record(
        "workspace_id",
        tracing::field::display(api_key.workspace.id.0),
    );
    span.record("api_key_id", tracing::field::display(&api_key.api_key.id.0));
}

/// Runs the rest of an inference request with the caller's key and the
/// request's tenant ids in scope.
///
/// A metered request with a usage destination runs on a task of its own: when the client goes
/// away the server drops this future, and the request still runs to its end there, so the
/// usage the provider reports is recorded and billed (a cancelled request is billed for what
/// its provider charges). A request that finished before the client left is unaffected.
async fn with_inference_scope(
    token: Option<String>,
    policy: Option<Arc<services::request_policy::RequestPolicy>>,
    tracing: Option<inference_providers::tracing_context::TracingContext>,
    admission: Option<&RequestAdmission>,
    request: impl std::future::Future<Output = Response> + Send + 'static,
) -> Response {
    // The request's usage is in scope for the work that records it.
    let usage = admission.and_then(|admission| admission.usage.clone());
    let Some(usage) = usage else {
        return run_in_scope(token, policy, tracing, None, request).await;
    };
    let gone = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let streams = admission.is_some_and(|admission| admission.streams);
    let stops_before_dispatch = admission.is_some_and(|admission| admission.reports_dispatch);
    let task = {
        let gone = gone.clone();
        let usage = usage.clone();
        let request_id = services::request_id::current_request_id();
        let span = tracing::Span::current();
        services::detached::spawn_tracked(tracing::Instrument::instrument(
            services::request_id::with_optional_request_id(request_id, async move {
                let response =
                    run_in_scope(token, policy, tracing, Some(usage.clone()), request).await;
                if gone.load(std::sync::atomic::Ordering::SeqCst) {
                    // The client left before the response: say where, before the response (a
                    // stream) is dropped with nobody to send it to, so what that drop
                    // records is billed as a cancel.
                    usage.mark_cancelled(if streams {
                        services::usage_sink::CancelKind::PreFirstByte
                    } else {
                        services::usage_sink::CancelKind::NonStreaming
                    });
                }
                response
            }),
            span,
        ))
    };
    let mut waiting = ClientGone {
        gone: Some(gone),
        stop: stops_before_dispatch.then(|| (task.abort_handle(), usage)),
    };
    let joined = task.await;
    waiting.gone = None;
    match joined {
        Ok(response) => response,
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        Err(_) => {
            // The runtime is shutting down: the request did not finish.
            let mut response = Response::new(axum::body::Body::empty());
            *response.status_mut() = StatusCode::SERVICE_UNAVAILABLE;
            response
        }
    }
}

/// Set when the handler future is dropped while its request still runs: the client left.
struct ClientGone {
    gone: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// The request and its usage, for a route that reports its dispatch.
    stop: Option<(
        tokio::task::AbortHandle,
        Arc<services::usage_sink::RequestUsage>,
    )>,
}

impl Drop for ClientGone {
    fn drop(&mut self) {
        let Some(gone) = self.gone.take() else { return };
        gone.store(true, std::sync::atomic::Ordering::SeqCst);
        // A client that leaves before its request went out to the provider costs the provider
        // nothing: the request stops, and ends `not_billed`. After that point it runs on.
        if let Some((task, usage)) = self.stop.take() {
            if !usage.dispatched() {
                task.abort();
            }
        }
    }
}

async fn run_in_scope(
    token: Option<String>,
    policy: Option<Arc<services::request_policy::RequestPolicy>>,
    tracing: Option<inference_providers::tracing_context::TracingContext>,
    usage: Option<Arc<services::usage_sink::RequestUsage>>,
    request: impl std::future::Future<Output = Response>,
) -> Response {
    let request = services::usage_sink::with_request_usage(usage, request);
    match tracing {
        Some(context) => {
            inference_providers::tracing_context::with_tracing_context(
                context,
                with_caller_key(token, policy, request),
            )
            .await
        }
        None => with_caller_key(token, policy, request).await,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PqSigner {
    Model,
    Gateway(GatewayProfile),
}

fn invalid_signing(message: &'static str) -> AuthRejection {
    AuthRejection::new(StatusCode::BAD_REQUEST, message, "invalid_request_error")
}

/// Resolve signing before admission. Only the model path forwards the ML-DSA
/// header to the encryption parser and ultimately to the provider.
fn pq_signer(request: &Request, state: &AuthState) -> Result<Option<PqSigner>, AuthRejection> {
    let headers = request.headers();
    let mut values = headers.get_all("x-signing-algo").iter();
    let Some(value) = values.next() else {
        return Ok(None);
    };
    let algorithm = value
        .to_str()
        .map_err(|_| invalid_signing("Invalid signing algorithm"))?;
    if values.next().is_some() {
        return Err(invalid_signing("Expected a single X-Signing-Algo"));
    }
    if algorithm.eq_ignore_ascii_case("ecdsa") || algorithm.eq_ignore_ascii_case("ed25519") {
        return Ok(None);
    }
    let profile = GatewayProfile::parse(algorithm)
        .ok_or_else(|| invalid_signing("Invalid signing algorithm"))?;

    let path = request
        .extensions()
        .get::<axum::extract::OriginalUri>()
        .map_or_else(|| request.uri().path(), |uri| uri.0.path());
    let family = RouteFamily::of_path(path);
    let supports_model = matches!(
        family,
        Some(
            RouteFamily::Chat
                | RouteFamily::Embeddings
                | RouteFamily::Score
                | RouteFamily::Rerank
                | RouteFamily::ImageGeneration
        )
    );
    if state.mode != AuthMode::Admit
        || !(supports_model
            || matches!(
                family,
                Some(RouteFamily::Text | RouteFamily::Messages | RouteFamily::Responses)
            ))
    {
        return Err(invalid_signing(
            "ML-DSA signing is unsupported on this route",
        ));
    }

    if headers.contains_key("x-encryption-version") {
        // The route validates the complete v4 key bundle and encrypted envelope.
        if !supports_model || headers.get("x-encryption-version").is_none_or(|v| v != "4") {
            return Err(invalid_signing("ML-DSA model signing requires E2EE v4"));
        }
        return Ok(Some(PqSigner::Model));
    }

    // A plaintext routing pin is allowed. A 65-byte PQ bundle without
    // its encryption headers is ambiguous, even if the body looks plaintext.
    let mut pins = headers.get_all("x-model-pub-key").iter();
    let ambiguous_pin = pins.next().is_some_and(|pin| pin.len() == 130) || pins.next().is_some();
    if headers.contains_key("x-key-mode")
        || headers.contains_key("x-client-pub-key")
        || headers.contains_key("x-encrypt-all-fields")
        || ambiguous_pin
    {
        return Err(invalid_signing("Incomplete E2EE headers for ML-DSA"));
    }
    if !state.gateway_pq_available {
        return Err(AuthRejection::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Gateway signing is unavailable",
            "gateway_signing_unavailable",
        ));
    }
    Ok(Some(PqSigner::Gateway(profile)))
}

fn consume_gateway_header(request: &mut Request, authenticated: &AuthenticatedApiKey) {
    if authenticated.gateway_profile.is_some() {
        request.headers_mut().remove("x-signing-algo");
    }
}

/// API Key middleware with workspace/organization context resolution
pub async fn auth_middleware_with_workspace_context(
    State(state): State<AuthState>,
    request: Request,
    next: Next,
) -> Result<Response, AuthRejection> {
    let signer = pq_signer(&request, &state)?;
    let auth_header = request
        .headers()
        .get("authorization")
        .and_then(|h| h.to_str().ok());

    tracing::debug!(
        authorization_present = auth_header.is_some(),
        "Auth API KEY with workspace middleware"
    );

    let auth_result = if let Some(auth_value) = auth_header {
        debug!("Found Authorization header");
        if let Some(token) = auth_value.strip_prefix("Bearer ") {
            authenticate_api_key_with_context(&state, token, admit_source(&request, signer)).await
        } else {
            debug!("Authorization header uses unsupported scheme");
            Err(AuthRejection::new(
                StatusCode::UNAUTHORIZED,
                "Invalid authorization header format",
                "invalid_auth_header",
            ))
        }
    } else {
        Err(AuthRejection::new(
            StatusCode::UNAUTHORIZED,
            "Missing authorization header",
            "missing_auth_header",
        ))
    };

    match auth_result {
        Ok((authenticated_api_key, admission)) => {
            debug!("Adding authenticated API key with workspace context to request");
            let caller_token = caller_key(bearer(auth_header));
            let tracing = tracing_context_for(&request, &authenticated_api_key);
            record_tenant_on_span(&authenticated_api_key);
            let policy = authenticated_api_key.policy.clone();
            let mut request = request;
            consume_gateway_header(&mut request, &authenticated_api_key);
            if let Some(admission) = admission.clone() {
                request.extensions_mut().insert(admission);
            }
            request.extensions_mut().insert(authenticated_api_key);
            Ok(with_inference_scope(
                caller_token,
                policy,
                tracing,
                admission.as_deref(),
                next.run(request),
            )
            .await)
        }
        Err(error) => Err(error),
    }
}

/// Optional API key with workspace/organization context resolution.
///
/// A request without an `Authorization` header passes through with no
/// `AuthenticatedApiKey` extension, so the handler serves it anonymously. A
/// header that is present is validated exactly as in
/// `auth_middleware_with_workspace_context`: a malformed, unknown, expired or
/// revoked key still gets a 401 rather than silently falling back.
pub async fn optional_auth_middleware_with_workspace_context(
    State(state): State<AuthState>,
    request: Request,
    next: Next,
) -> Result<Response, AuthRejection> {
    if !request.headers().contains_key("authorization") {
        debug!("No Authorization header, serving anonymously");
        return Ok(next.run(request).await);
    }
    auth_middleware_with_workspace_context(State(state), request, next).await
}

/// Authentication for the public model catalog (`GET /v1/models`), which
/// answers an organization that set `allowed_models` with those models only.
///
/// It never rejects a request. A request goes on with an `AuthenticatedApiKey`
/// extension only when it carries a valid API key of an organization with a
/// filter. Anything else is served the public catalog as before: no header, a
/// session token, a key that does not authenticate, or a key of an
/// organization without a filter.
///
/// A key that fails to authenticate falls back to the public catalog, so a
/// lookup error can show a filtered organization the public list. That is a
/// listing only: every route that serves a model checks the filter itself.
pub async fn filtered_catalog_middleware(
    State(state): State<AuthState>,
    request: Request,
    next: Next,
) -> Response {
    // Either header form: Anthropic SDK clients send the key as `x-api-key`.
    let token = anthropic_auth_token(request.headers())
        .ok()
        .filter(|token| token.starts_with("sk-"))
        .map(str::to_owned);
    let Some(token) = token else {
        return next.run(request).await;
    };
    // Authenticating the key counts as using it, like any other call with it:
    // a key-cache miss updates `last_used_at`.
    match authenticate_api_key_with_context(&state, &token, Err("identity")).await {
        Ok((api_key, _)) if api_key.organization.allowed_models().is_some() => {
            let caller_token = caller_key(Some(&token));
            let policy = api_key.policy.clone();
            let mut request = request;
            request.extensions_mut().insert(api_key);
            with_caller_key(caller_token, policy, next.run(request)).await
        }
        _ => next.run(request).await,
    }
}

/// Native Anthropic auth accepts the SDK's `x-api-key` header as well as the
/// Cloud API Bearer form, while keeping Cloud API as the credential authority.
pub async fn anthropic_auth_middleware_with_workspace_context(
    State(state): State<AuthState>,
    request: Request,
    next: Next,
) -> Result<Response, AnthropicAuthRejection> {
    let token = anthropic_auth_token(request.headers())
        .map_err(|message| anthropic_auth_rejection(StatusCode::UNAUTHORIZED, message))?
        .to_owned();
    let token = token.as_str();

    let signer = pq_signer(&request, &state).map_err(anthropic_from)?;
    let (authenticated, admission) =
        authenticate_api_key_with_context(&state, token, admit_source(&request, signer))
            .await
            .map_err(anthropic_from)?;

    let caller_token = caller_key(Some(token));
    let tracing = tracing_context_for(&request, &authenticated);
    record_tenant_on_span(&authenticated);
    let policy = authenticated.policy.clone();
    let mut request = request;
    consume_gateway_header(&mut request, &authenticated);
    if let Some(admission) = admission.clone() {
        request.extensions_mut().insert(admission);
    }
    request.extensions_mut().insert(authenticated);
    Ok(with_inference_scope(
        caller_token,
        policy,
        tracing,
        admission.as_deref(),
        next.run(request),
    )
    .await)
}

/// Authenticates the key of `request`. On a metered route (an [`AuthMode::Admit`] state) this
/// is the request's one admission call, and its admission comes back with the key context; on
/// any other route it is the key's identity only.
async fn authenticate_api_key_with_context(
    state: &AuthState,
    api_key: &str,
    source: Result<AdmitSource, &'static str>,
) -> Result<(AuthenticatedApiKey, Option<Arc<RequestAdmission>>), AuthRejection> {
    // The platform API alone answers. Nothing is read from the database and no
    // `last_used_at` is written.
    if !services::common::is_valid_api_key_format(api_key) {
        return Err(invalid_key());
    }
    if state.mode == AuthMode::Identity {
        return Ok((state.platform.identify(api_key).await?, None));
    }
    // A metered request is admitted or refused: it never goes on without an admission.
    let source = source.map_err(|reason| {
        state.platform.count_unadmitted(reason);
        AuthRejection::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Internal server error",
            "internal_server_error",
        )
    })?;
    // The permit covers the parse only: it is released before the admit call.
    let mut input = read_bounded(
        &state.body_parses,
        source.family,
        source.content_type.as_deref(),
        &source.body,
    )
    .await
    .map_err(|refused| {
        state.platform.count_unadmitted(refused.reason);
        AuthRejection::of(refused.status, refused.body)
    })?;
    if matches!(source.signer, Some(PqSigner::Gateway(_))) && input.has_encrypted_request {
        return Err(invalid_signing(
            "An encrypted request requires E2EE v4 headers",
        ));
    }
    if source.family == RouteFamily::Messages {
        input.model = messages_model(state.models.as_ref(), &input.model).await?;
    }
    // A document whose size is not in the body is admitted against the model's whole context
    // first; a credit refusal of that is answered by counting it (see `admit_counted`).
    let anthropic = match source.family == RouteFamily::Messages && input.documents.any() {
        true => anthropic_model(state.models.as_ref(), &input.model).await?,
        false => None,
    };
    if let (Some(model), Some(estimate)) = (&anthropic, input.input_tokens_est) {
        input.input_tokens_est = Some(estimate.max(model.context_length));
    }
    let admitted = state
        .platform
        .admit(api_key, source.request_id, &input)
        .await;
    let (mut authenticated, admission) = match (admitted, anthropic) {
        (Err(refusal), Some(model)) if refusal.short_of_credit => {
            admit_counted(state, api_key, &source, input, &model.name, refusal).await?
        }
        (admitted, _) => admitted?,
    };
    if source.signer.is_some()
        && (!state.pq_access.permits(authenticated.organization.id.0)
            || admission
                .contract_version
                .is_none_or(|version| version < 10))
    {
        return Err(AuthRejection::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Post-quantum receipts unavailable",
            "receipt_unavailable",
        ));
    }
    if let Some(PqSigner::Gateway(profile)) = source.signer {
        authenticated.gateway_profile = Some(profile);
    }
    Ok((authenticated, Some(admission)))
}

/// What counts a request's documents for admission: the provider pool, the key's
/// token-counting bucket and the betas the Messages routes refuse.
#[derive(Clone)]
pub struct DocumentCounter {
    pub pool: Arc<services::inference_provider_pool::InferenceProviderPool>,
    pub limits: super::rate_limit::RateLimitState,
    pub denied_betas: Vec<String>,
    /// Bounds the counts in flight at once.
    pub in_flight: Arc<tokio::sync::Semaphore>,
}

/// How many counts for admission run at once in this process: each holds its request body, up
/// to the route's body cap, until it is answered or times out.
pub const MAX_ADMISSION_COUNTS: usize = 8;

/// `Retry-After` of a request that found [`MAX_ADMISSION_COUNTS`] counts running.
const COUNT_RETRY_AFTER_SECS: u64 = 2;

/// A model served by the Anthropic backend: its catalog name and context length in tokens.
struct AnthropicModel {
    name: String,
    context_length: u64,
}

/// The catalog entry of `name` (a model name or alias) when the Anthropic backend serves it.
/// Read from the cached list, like [`messages_model`].
async fn anthropic_model(
    models: &dyn ModelsServiceTrait,
    name: &str,
) -> Result<Option<AnthropicModel>, AuthRejection> {
    if !is_admissible_model_name(name) {
        return Ok(None);
    }
    let catalog = models
        .get_models_with_pricing()
        .await
        .map_err(|_| unavailable())?;
    Ok(catalog
        .iter()
        .find(|model| model.model_name == name || model.aliases.iter().any(|a| a == name))
        .filter(|model| model.is_anthropic_backend())
        .and_then(|model| {
            Some(AnthropicModel {
                name: model.model_name.clone(),
                context_length: u64::try_from(model.context_length)
                    .ok()
                    .filter(|n| *n > 0)?,
            })
        }))
}

/// The answer to a credit refusal of a request with documents admitted against the model's
/// whole context: when every document is base64, count the request upstream and admit it once
/// more, under the same request id, with that count as its input estimate. The platform
/// writes nothing for a credit refusal, so the second call is a fresh decision. Every other
/// case, and any failure to count (key bucket spent, error, timeout), gives `refusal`, with a
/// note to a url or file document that a base64 one can be counted. Too many counts in flight
/// says nothing about the credit, so that is a 503 to retry.
async fn admit_counted(
    state: &AuthState,
    api_key: &str,
    source: &AdmitSource,
    mut input: admit_input::AdmitInput,
    model: &str,
    refusal: AuthRejection,
) -> Result<(AuthenticatedApiKey, Arc<RequestAdmission>), AuthRejection> {
    if input.documents.other > 0 {
        return Err(refusal
            .with_note("A PDF sent as a base64 document can be counted, which may reserve less."));
    }
    let (Some(counter), Some(headers)) = (&state.documents, &source.headers) else {
        return Err(refusal);
    };
    // Not queued: a request over the bound is answered at once.
    let Ok(in_flight) = counter.in_flight.try_acquire() else {
        return Err(AuthRejection::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "Too many documents are being counted right now. Please retry shortly.",
            "service_unavailable",
        )
        .retry_after(Some(COUNT_RETRY_AFTER_SECS)));
    };
    // The key is valid (the refusal came after the key check); its id names the bucket.
    let Ok(key) = state.platform.identify(api_key).await else {
        return Err(refusal);
    };
    if !super::rate_limit::take_anthropic_count(&counter.limits, &key).await {
        return Err(refusal);
    }
    let counted = crate::routes::anthropic::count_for_admission(
        &counter.pool,
        &counter.denied_betas,
        model,
        headers,
        source.query.as_deref(),
        &source.body,
    )
    .await;
    drop(in_flight);
    let Some(tokens) = counted else {
        return Err(refusal);
    };
    input.input_tokens_est = Some(tokens);
    state
        .platform
        .admit(api_key, source.request_id, &input)
        .await
}

/// Reads the admit inputs while holding one of the pre-admission parse permits.
async fn read_bounded(
    permits: &tokio::sync::Semaphore,
    family: RouteFamily,
    content_type: Option<&str>,
    body: &bytes::Bytes,
) -> Result<admit_input::AdmitInput, admit_input::Unreadable> {
    // The semaphore is never closed.
    let _permit = permits.acquire().await.ok();
    admit_input::read(family, content_type, body).await
}

/// Whether `name` can be a model name the admit call accepts: non-empty, at most
/// [`MAX_MODEL_LEN`] bytes, printable ASCII without whitespace. A name outside this is refused
/// by admission, so it is never looked up.
fn is_admissible_model_name(name: &str) -> bool {
    (1..=MAX_MODEL_LEN).contains(&name.len()) && name.bytes().all(|b| b.is_ascii_graphic())
}

/// The name `/v1/messages` serves a requested model under: a name without a `/` is tried as
/// `anthropic/{name}` first, as the handler does, and kept as written when the catalog has no
/// such model. Resolution only names the model; the platform decides access on the admit call.
///
/// The catalog is read as the one cached list the service already holds, never per name: a
/// name that cannot pass admission is not looked up, and no caller-chosen string is stored or
/// sent to the platform. A catalog that cannot be read gives the 503 an unavailable platform
/// gives on admission.
async fn messages_model(
    models: &dyn ModelsServiceTrait,
    requested: &str,
) -> Result<String, AuthRejection> {
    if requested.contains('/') {
        return Ok(requested.to_owned());
    }
    let prefixed = format!("anthropic/{requested}");
    if !is_admissible_model_name(requested) || !is_admissible_model_name(&prefixed) {
        return Ok(requested.to_owned());
    }
    let catalog = models
        .get_models_with_pricing()
        .await
        .map_err(|_| unavailable())?;
    let known = catalog
        .iter()
        .any(|model| model.model_name == prefixed || model.aliases.iter().any(|a| a == &prefixed));
    Ok(if known {
        prefixed
    } else {
        requested.to_owned()
    })
}

/// What a metered request's admission is read from, copied out of the request before any
/// await: its id, route family, content type and buffered body.
struct AdmitSource {
    signer: Option<PqSigner>,
    request_id: uuid::Uuid,
    family: RouteFamily,
    content_type: Option<String>,
    body: bytes::Bytes,
    /// The headers and query, kept for a Messages request only: a count for admission sends
    /// the same version and beta headers.
    headers: Option<axum::http::HeaderMap>,
    query: Option<String>,
}

/// Why a request on a metered route has nothing to admit from: a fixed label
/// (`no_request_id`, `unmatched_path`, `no_body`), each a wiring fault.
fn admit_source(request: &Request, signer: Option<PqSigner>) -> Result<AdmitSource, &'static str> {
    let extensions = request.extensions();
    let request_id = extensions
        .get::<super::request_correlation::RequestCorrelation>()
        .ok_or("no_request_id")?
        .request_id;
    let path = extensions
        .get::<axum::extract::OriginalUri>()
        .map_or_else(|| request.uri().path(), |uri| uri.0.path());
    let family = RouteFamily::of_path(path).ok_or("unmatched_path")?;
    let body = extensions
        .get::<super::body_hash::RequestBodyHash>()
        .ok_or("no_body")?
        .body_bytes
        .clone();
    let content_type = request
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let messages = family == RouteFamily::Messages;
    Ok(AdmitSource {
        signer,
        request_id,
        family,
        content_type,
        body,
        headers: messages.then(|| request.headers().clone()),
        query: request
            .uri()
            .query()
            .filter(|_| messages)
            .map(str::to_owned),
    })
}

/// How the key of a request is decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthMode {
    /// A metered route: one admission call decides the key, credit, model and route.
    Admit,
    /// A route that is not metered: the key's identity only, never a credit refusal.
    Identity,
}

/// State for authentication middleware
#[derive(Clone)]
pub struct AuthState {
    pub gateway_pq_available: bool,
    pub pq_access: config::PqAccess,
    /// The platform API: API keys are authenticated by it alone.
    pub platform: Arc<super::authorize::Admission>,
    /// How the routes this state guards are decided.
    pub mode: AuthMode,
    /// The cached catalog, read to name a requested model before admission.
    pub models: Arc<dyn ModelsServiceTrait>,
    /// Bounds the request bodies parsed at once before admission.
    pub body_parses: Arc<tokio::sync::Semaphore>,
    /// Counts a request's PDFs for admission; `None` counts nothing.
    pub documents: Option<DocumentCounter>,
}

/// How many request bodies are parsed at once before admission: half the workers, so parses
/// never occupy them all.
fn body_parse_permits(parallelism: usize) -> usize {
    (parallelism / 2).max(1)
}

impl AuthState {
    pub fn new(
        platform: Arc<super::authorize::Admission>,
        models: Arc<dyn ModelsServiceTrait>,
    ) -> Self {
        let parallelism = std::thread::available_parallelism().map_or(4, usize::from);
        Self::with_body_parses(platform, models, body_parse_permits(parallelism))
    }

    pub fn with_body_parses(
        platform: Arc<super::authorize::Admission>,
        models: Arc<dyn ModelsServiceTrait>,
        permits: usize,
    ) -> Self {
        Self {
            platform,
            gateway_pq_available: false,
            pq_access: config::PqAccess::default(),
            mode: AuthMode::Admit,
            models,
            body_parses: Arc::new(tokio::sync::Semaphore::new(permits.max(1))),
            documents: None,
        }
    }

    /// This state for routes that are not metered: the platform answers the key's identity
    /// and fields and never refuses for credit or spend.
    pub fn identity_only(&self) -> Self {
        Self {
            mode: AuthMode::Identity,
            ..self.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{HeaderMap, HeaderValue};

    /// A credit or spend refusal from the platform reads on `/v1/messages` exactly as the
    /// local usage check read it: same status, same error type and message.
    #[test]
    fn an_anthropic_402_keeps_the_body_the_usage_check_gave() {
        let message = "Insufficient credits";
        let (status, _, axum::Json(body)) =
            anthropic_auth_rejection(StatusCode::PAYMENT_REQUIRED, message);
        assert_eq!(status, StatusCode::PAYMENT_REQUIRED);
        let today = crate::models::AnthropicErrorResponse::new(
            super::super::usage::anthropic_refusal_type(StatusCode::PAYMENT_REQUIRED),
            message,
        );
        assert_eq!(
            serde_json::to_value(&body).unwrap(),
            serde_json::to_value(&today).unwrap()
        );
        assert_eq!(body.error.type_, "invalid_request_error");
        let (_, _, axum::Json(unauthorized)) =
            anthropic_auth_rejection(StatusCode::UNAUTHORIZED, "x");
        assert_eq!(unauthorized.error.type_, "authentication_error");
        let (_, _, axum::Json(outage)) =
            anthropic_auth_rejection(StatusCode::SERVICE_UNAVAILABLE, "x");
        assert_eq!(outage.error.type_, "api_error");
    }

    #[test]
    fn anthropic_auth_accepts_sdk_and_bearer_credentials() {
        let mut headers = HeaderMap::new();
        headers.insert("x-api-key", HeaderValue::from_static("sk-sdk"));
        assert_eq!(anthropic_auth_token(&headers), Ok("sk-sdk"));

        headers.remove("x-api-key");
        headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer sk-bearer"),
        );
        assert_eq!(anthropic_auth_token(&headers), Ok("sk-bearer"));
    }

    #[test]
    fn anthropic_auth_prefers_x_api_key_and_rejects_missing_credentials() {
        let mut headers = HeaderMap::new();
        headers.insert("x-api-key", HeaderValue::from_static("sk-sdk"));
        headers.insert(
            "authorization",
            HeaderValue::from_static("Bearer sk-bearer"),
        );
        assert_eq!(anthropic_auth_token(&headers), Ok("sk-sdk"));

        assert!(anthropic_auth_token(&HeaderMap::new()).is_err());
    }
}

#[cfg(test)]
#[path = "auth_model_tests.rs"]
mod model_tests;
