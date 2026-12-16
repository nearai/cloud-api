use axum::{extract::State, http::StatusCode, response::Json as ResponseJson};
use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

/// Health check response
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
pub struct HealthResponse {
    /// Service status: `ok`, or `starting` until the runtime configuration has loaded
    pub status: String,
    /// Service version (optional)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

/// What the health route reports on. Without a runtime configuration to wait for (no
/// cloud-platform configured, which only the test harnesses run) the service is ready as
/// soon as it is up.
#[derive(Clone, Default)]
pub struct HealthState {
    pub runtime_config: Option<cp_client::RuntimeConfig>,
}

impl HealthState {
    fn ready(&self) -> bool {
        self.runtime_config
            .as_ref()
            .is_none_or(cp_client::RuntimeConfig::is_ready)
    }
}

/// Health check
///
/// Check service health status. No authentication required. The service reports
/// `503` with status `starting` until the runtime configuration served by cloud-platform
/// has loaded for the first time, and keeps reporting `200` afterwards (a later refresh
/// failure keeps the last good configuration).
#[utoipa::path(
    get,
    path = "/v1/health",
    responses(
        (status = 200, description = "Service is healthy", body = HealthResponse),
        (status = 503, description = "Service is starting: the runtime configuration has not loaded yet", body = HealthResponse),
    ),
    tag = "Health"
)]
pub async fn health_check(
    State(state): State<HealthState>,
) -> (StatusCode, ResponseJson<HealthResponse>) {
    let (status, label) = if state.ready() {
        (StatusCode::OK, "ok")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "starting")
    };
    (
        status,
        ResponseJson(HealthResponse {
            status: label.to_string(),
            version: option_env!("CARGO_PKG_VERSION").map(|v| v.to_string()),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_health_check() {
        let (status, ResponseJson(response)) = health_check(State(HealthState::default())).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(response.status, "ok");
    }
}
