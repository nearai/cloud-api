use axum::{
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::Response,
};
use std::sync::Arc;
use tracing::debug;

type AnthropicAuthRejection = (
    StatusCode,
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
    let error_type = if status == StatusCode::UNAUTHORIZED {
        "authentication_error"
    } else {
        super::usage::anthropic_refusal_type(status)
    };
    (
        status,
        axum::Json(crate::models::AnthropicErrorResponse::new(
            error_type, message,
        )),
    )
}

/// Authenticated API key with workspace and organization context
#[derive(Clone, Debug)]
pub struct AuthenticatedApiKey {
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
            organization_id: self.organization.id.0,
            workspace_id: self.workspace.id.0,
        }
    }
}
/// The caller's API key to carry into cloud-platform reads. Copied only for a
/// successful key, and only when some cloud-platform area is on.
fn caller_key(token: Option<&str>) -> Option<String> {
    if !cp_client::client::configured() {
        return None;
    }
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
async fn with_inference_scope(
    token: Option<String>,
    policy: Option<Arc<services::request_policy::RequestPolicy>>,
    tracing: Option<inference_providers::tracing_context::TracingContext>,
    request: impl std::future::Future<Output = Response>,
) -> Response {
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

pub async fn auth_middleware_with_api_key(
    State(state): State<AuthState>,
    request: Request,
    next: Next,
) -> Result<Response, (StatusCode, axum::Json<crate::models::ErrorResponse>)> {
    let auth_header = request
        .headers()
        .get("authorization")
        .and_then(|h| h.to_str().ok());

    tracing::debug!(
        authorization_present = auth_header.is_some(),
        "Auth API KEY middleware"
    );

    let auth_result = if let Some(auth_value) = auth_header {
        debug!("Found Authorization header");
        if let Some(token) = auth_value.strip_prefix("Bearer ") {
            authenticate_api_key_with_context(&state, token).await
        } else {
            debug!("Authorization header uses unsupported scheme");
            Err((
                StatusCode::UNAUTHORIZED,
                axum::Json(crate::models::ErrorResponse::new(
                    "Invalid authorization header format".to_string(),
                    "invalid_auth_header".to_string(),
                )),
            ))
        }
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            axum::Json(crate::models::ErrorResponse::new(
                "Missing authorization header".to_string(),
                "missing_auth_header".to_string(),
            )),
        ))
    };

    match auth_result {
        Ok(authenticated) => {
            // Clone request to add extension
            debug!(api_key_id = %authenticated.api_key.id.0, "Adding API key to request");
            let caller_token = caller_key(bearer(auth_header));
            let policy = authenticated.policy.clone();
            let mut request = request;
            request.extensions_mut().insert(authenticated.api_key);
            Ok(with_caller_key(caller_token, policy, next.run(request)).await)
        }
        Err(error) => Err(error),
    }
}

/// API Key middleware with workspace/organization context resolution
pub async fn auth_middleware_with_workspace_context(
    State(state): State<AuthState>,
    request: Request,
    next: Next,
) -> Result<Response, (StatusCode, axum::Json<crate::models::ErrorResponse>)> {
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
            authenticate_api_key_with_context(&state, token).await
        } else {
            debug!("Authorization header uses unsupported scheme");
            Err((
                StatusCode::UNAUTHORIZED,
                axum::Json(crate::models::ErrorResponse::new(
                    "Invalid authorization header format".to_string(),
                    "invalid_auth_header".to_string(),
                )),
            ))
        }
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            axum::Json(crate::models::ErrorResponse::new(
                "Missing authorization header".to_string(),
                "missing_auth_header".to_string(),
            )),
        ))
    };

    match auth_result {
        Ok(authenticated_api_key) => {
            debug!("Adding authenticated API key with workspace context to request");
            let caller_token = caller_key(bearer(auth_header));
            let tracing = tracing_context_for(&request, &authenticated_api_key);
            record_tenant_on_span(&authenticated_api_key);
            let policy = authenticated_api_key.policy.clone();
            let mut request = request;
            request.extensions_mut().insert(authenticated_api_key);
            Ok(with_inference_scope(caller_token, policy, tracing, next.run(request)).await)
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
) -> Result<Response, (StatusCode, axum::Json<crate::models::ErrorResponse>)> {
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
    match authenticate_api_key_with_context(&state, &token).await {
        Ok(api_key) if api_key.organization.allowed_models().is_some() => {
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
        .map_err(|message| anthropic_auth_rejection(StatusCode::UNAUTHORIZED, message))?;

    let authenticated = authenticate_api_key_with_context(&state, token)
        .await
        .map_err(|(status, axum::Json(error))| {
            anthropic_auth_rejection(status, error.error.message)
        })?;

    let caller_token = caller_key(Some(token));
    let tracing = tracing_context_for(&request, &authenticated);
    record_tenant_on_span(&authenticated);
    let policy = authenticated.policy.clone();
    let mut request = request;
    request.extensions_mut().insert(authenticated);
    Ok(with_inference_scope(caller_token, policy, tracing, next.run(request)).await)
}

/// Authenticate using API key and resolve workspace/organization context
async fn authenticate_api_key_with_context(
    state: &AuthState,
    api_key: &str,
) -> Result<AuthenticatedApiKey, (StatusCode, axum::Json<crate::models::ErrorResponse>)> {
    // The platform API alone answers: the key, its workspace and organization, their
    // status and settings, and the credit decision. Nothing is read from the database and
    // no `last_used_at` is written.
    if !services::common::is_valid_api_key_format(api_key) {
        return Err((
            StatusCode::UNAUTHORIZED,
            axum::Json(crate::models::ErrorResponse::new(
                "Invalid or expired API key".to_string(),
                "invalid_api_key".to_string(),
            )),
        ));
    }
    state
        .platform
        .authenticate_scoped(api_key, state.scope)
        .await
}

/// State for authentication middleware
#[derive(Clone)]
pub struct AuthState {
    /// The platform API: API keys are authenticated by it alone.
    pub platform: Arc<super::authorize::Admission>,
    /// What the platform decides for a key on the routes this state guards.
    pub scope: cp_client::Scope,
}

impl AuthState {
    pub fn new(platform: Arc<super::authorize::Admission>) -> Self {
        Self {
            platform,
            scope: cp_client::Scope::Full,
        }
    }

    /// This state for routes that are not metered: the platform answers the key's identity
    /// and fields and never refuses for credit or spend.
    pub fn identity_only(&self) -> Self {
        Self {
            scope: cp_client::Scope::Identity,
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
        let (status, axum::Json(body)) =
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
        let (_, axum::Json(unauthorized)) = anthropic_auth_rejection(StatusCode::UNAUTHORIZED, "x");
        assert_eq!(unauthorized.error.type_, "authentication_error");
        let (_, axum::Json(outage)) =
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
