//! The wire types of `POST /v1/admission/admit`.
//!
//! They are owned by the public events crate, which the platform uses for the same JSON, so
//! nothing here is copied or redefined: this module only names the types the admit client
//! and the route dispatch use, so they import them from one place.
//!
//! The request's `Debug` output never prints the credential, and a route candidate whose
//! `provider_type` the events crate does not know is left out of `route` when the body is
//! read and counted in [`AdmitAllowed::route_unknown_provider`].

pub use cloud_platform_events::admit::{
    candidate_attempt, is_incarnation, AdmissionGrant, AdmitAllowedV2 as AdmitAllowed, AdmitDenied,
    AdmitRequest, Capabilities, Decision, DenialReason, DenialStatus, Dispatch, ErrorCode,
    IdentityV2 as Identity, MeterPrice, RouteCandidate, RouteLimits, Status, MAX_MODEL_LEN,
};
pub use cloud_platform_events::ids::MAX_ATTEMPT;
pub use cloud_platform_events::registry::{Meter, Product, ScopeKind, Tier};
pub use cloud_platform_events::v3::{Id, Receipt, ScopeRef};
pub use cloud_platform_events::ServedProviderType;

/// The path of the admit call on cloud-platform.
pub const ADMIT_PATH: &str = "/v1/admission/admit";

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A route candidate of a provider type this build does not know is skipped and counted
    /// through the re-exported type, so a platform that adds a provider type before cloud-api
    /// knows it still gets the candidates cloud-api can serve.
    #[test]
    fn an_unknown_provider_type_is_skipped_and_counted() {
        let candidate = |provider_type: &str| {
            json!({
                "provider_id": "p", "provider_type": provider_type, "upstream_model": "m",
                "endpoint_ref": "e", "price_idx": 0,
            })
        };
        let body = json!({
            "decision": "allow", "status": "ok", "tier": "headroom",
            "org_id": "11111111-2222-4333-8444-555555555555",
            "api_key_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
            "identity": {
                "workspace_id": "22222222-3333-4444-8555-666666666666",
                "created_by_user_id": "33333333-4444-4555-8666-777777777777",
            },
            "admission": {
                "est_micro": 1, "est_tokens": 1, "dp": "dp1", "holder": null,
                "prices": [[{"meter": "input_tokens", "price_per_m_nano": 1}]],
                "scopes": [],
            },
            "route": [candidate("a_future_provider_type"), candidate("vllm")],
            "catalog_version": 1,
            "request_id": "0197a3b2-5c4d-7e8f-9a0b-1c2d3e4f5a6b",
        });
        let allowed: AdmitAllowed = serde_json::from_value(body).unwrap();
        assert_eq!(allowed.route.len(), 1);
        assert_eq!(allowed.route[0].provider_type, ServedProviderType::Vllm);
        assert_eq!(allowed.route_unknown_provider, 1);
    }
}
