use axum::{
    extract::State,
    response::{IntoResponse, Json as ResponseJson, Response},
};
use services::attestation::pins_view::{
    render_pins_view, source_versions, PinsViewMemo, ProviderPinsSource,
};
use std::sync::Arc;

use crate::models::ErrorResponse;

/// State of the pins route: the backup providers' pin sources and the rendered
/// body for the latest version of each.
pub struct AttestedPinsState {
    sources: Vec<Arc<dyn ProviderPinsSource>>,
    memo: Arc<PinsViewMemo>,
}

impl AttestedPinsState {
    pub fn new(sources: Vec<Arc<dyn ProviderPinsSource>>) -> Arc<Self> {
        Arc::new(Self {
            sources,
            memo: Arc::new(PinsViewMemo::default()),
        })
    }
}

/// Which attested backup-provider trust inputs are live
///
/// No API key is needed. The body is an object keyed by provider name
/// (`tinfoil`, `chutes`). Chutes lists the measurement rows it accepts. Tinfoil
/// lists whether its router is admitted through its Sigstore release
/// attestation (`runtime.router_sigstore`) and that models are accepted by
/// registry project, with no model measurement checked (`models`).
// Public on purpose: see `build_public_attestation_routes`. It carries no customer
// data and is rendered once per set of provider trust versions.
#[utoipa::path(
    get,
    path = "/v1/attestation/pins",
    responses(
        (status = 200, description = "Live backup-provider trust inputs, keyed by provider", body = serde_json::Value),
        (status = 500, description = "Pins view could not be built", body = ErrorResponse)
    ),
    security(()),
    tag = "Attestation"
)]
pub async fn get_attested_pins(State(state): State<Arc<AttestedPinsState>>) -> Response {
    // Versions are read before the views, so a body is never older than the
    // versions it is stored under.
    let versions = source_versions(&state.sources);
    let body = match state.memo.get(&versions) {
        Some(hit) => hit,
        None => {
            // Verification is CPU-bound; keep it off the executor and outside
            // any lock.
            let sources = state.sources.clone();
            let memo = state.memo.clone();
            let built = tokio::task::spawn_blocking(move || {
                memo.get_or_build(versions, || render_pins_view(&sources))
            })
            .await;
            let body = match built {
                Ok(body) => body,
                Err(e) => {
                    tracing::error!(
                        error = %e,
                        "attested pins view build failed; the next request will rebuild"
                    );
                    return (
                        axum::http::StatusCode::INTERNAL_SERVER_ERROR,
                        ResponseJson(ErrorResponse::new(
                            "Pins unavailable".to_string(),
                            "internal_server_error".to_string(),
                        )),
                    )
                        .into_response();
                }
            };
            body
        }
    };
    // No route-level Cache-Control: the request-correlation middleware sets
    // `no-store` on every response (each carries a per-request id). The
    // per-version memo above keeps repeated requests cheap instead.
    ResponseJson(body).into_response()
}
