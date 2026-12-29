//! What the platform API decided for the current request, for the checks that used to
//! read the organization from the database: the models it allows. The API-key middleware
//! puts it in scope for the request. It stays in memory for the request and is never logged.
//!
//! On a metered route the decision is admission's: admission already refused a model the key
//! may not use, so the policy in scope allows every model.
//!
//! A task-local does not follow `tokio::spawn`: work spawned off a request must carry it,
//! as [`crate::caller_credential::spawn_with_caller_credential`] does.

use std::collections::HashSet;
use std::future::Future;
use std::sync::Arc;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RequestPolicy {
    /// The canonical names the organization allows; `None` allows every model.
    pub allowed_models: Option<Arc<HashSet<String>>>,
}

tokio::task_local! {
    static REQUEST_POLICY: Arc<RequestPolicy>;
}

/// Run `fut` with `policy` in scope.
pub async fn with_request_policy<F: Future>(policy: Arc<RequestPolicy>, fut: F) -> F::Output {
    REQUEST_POLICY.scope(policy, fut).await
}

static REQUIRED: std::sync::OnceLock<Arc<dyn crate::metrics::MetricsServiceTrait>> =
    std::sync::OnceLock::new();

/// Metric for a request that needed the platform's decision and had none in scope.
pub const METRIC_POLICY_MISSING: &str = "cloud_api.request_policy.missing";

/// Called once at startup when the platform API decides every request: from then on a
/// check that finds no policy in scope is an error, never a database read.
pub fn require_policy(metrics: Arc<dyn crate::metrics::MetricsServiceTrait>) {
    let _ = REQUIRED.set(metrics);
}

/// Whether a check at `site` found no policy where the platform decides every request. If
/// so it is counted and logged (a site name only), and the caller must fail.
pub fn policy_missing(site: &'static str) -> bool {
    match REQUIRED.get() {
        Some(metrics) if current_request_policy().is_none() => {
            metrics.record_count(METRIC_POLICY_MISSING, 1, &[&format!("site:{site}")]);
            tracing::error!(
                site,
                error_kind = "request_policy_missing",
                "No platform decision in scope"
            );
            true
        }
        _ => false,
    }
}

/// The policy in scope, if the request was decided by the platform API.
pub fn current_request_policy() -> Option<Arc<RequestPolicy>> {
    REQUEST_POLICY.try_with(Arc::clone).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn the_policy_is_in_scope_only_inside() {
        assert!(current_request_policy().is_none());
        let policy = Arc::new(RequestPolicy {
            allowed_models: Some(Arc::new(["m".to_string()].into())),
        });
        let seen = with_request_policy(policy.clone(), async { current_request_policy() }).await;
        assert_eq!(seen, Some(policy));
        assert!(current_request_policy().is_none());
    }
}
