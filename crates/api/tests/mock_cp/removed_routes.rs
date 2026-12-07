//! Removed account and billing routes, through the assembled app: a static `410 Gone` with
//! no authentication, no database access and no call to cloud-platform, and the app-wide CORS
//! layer treats a browser preflight for them like any other route.

use crate::stack::{Stack, MOCK_USER_AGENT};
use axum::http::Method;
use serde_json::Value;

/// A removed read route and a removed write route.
const REMOVED: &[(&str, &str)] = &[
    ("GET", "/v1/organizations"),
    ("POST", "/v1/workspaces/w/api-keys"),
];

#[tokio::test]
async fn removed_routes_answer_gone_without_calling_the_platform() {
    let stack = Stack::start().await;
    let mark = stack.cp.mark().await;

    for (method, path) in REMOVED {
        let method: Method = method.parse().unwrap();
        for authorization in [None, Some("Bearer sk-live-not-checked")] {
            let mut request = stack
                .server
                .method(method.clone(), path)
                .add_header("User-Agent", MOCK_USER_AGENT);
            if let Some(value) = authorization {
                request = request.add_header("Authorization", value);
            }
            let response = request.await;
            let label = format!("{method} {path} authorization={authorization:?}");
            assert_eq!(response.status_code(), 410, "{label}");
            assert_eq!(response.json::<Value>()["error"]["type"], "gone", "{label}");
            assert_eq!(
                response.header("x-should-retry").to_str().unwrap(),
                "false",
                "{label}"
            );
        }
    }

    // Neither the credential nor the request reached cloud-platform.
    stack.cp.assert_only_calls(mark, &[]).await;
}

#[tokio::test]
async fn a_preflight_for_a_removed_route_is_answered_like_any_other_route() {
    let stack = Stack::start().await;
    let mark = stack.cp.mark().await;
    // Public API routes accept every origin; only /v1/admin/* narrows the list.
    let origin = "https://browser-client.example";

    let mut answers = Vec::new();
    for (path, requested) in [
        ("/v1/chat/completions", "POST"),
        ("/v1/organizations", "GET"),
        ("/v1/workspaces/w/api-keys", "POST"),
    ] {
        let response = stack
            .server
            .method(Method::OPTIONS, path)
            .add_header("Origin", origin)
            .add_header("Access-Control-Request-Method", requested)
            .add_header("Access-Control-Request-Headers", "authorization")
            .await;
        let allow_origin = response
            .maybe_header("access-control-allow-origin")
            .map(|v| v.to_str().unwrap().to_string());
        let allow_methods = response
            .maybe_header("access-control-allow-methods")
            .map(|v| v.to_str().unwrap().to_string());
        answers.push((path, response.status_code(), allow_origin, allow_methods));
    }

    let (_, baseline_status, baseline_origin, baseline_methods) = &answers[0];
    assert!(baseline_status.is_success(), "{baseline_status}");
    assert!(
        baseline_origin.is_some(),
        "the CORS layer answers the inference preflight with an allowed origin"
    );
    for (path, status, allow_origin, allow_methods) in &answers[1..] {
        assert_eq!(status, baseline_status, "{path}");
        assert_eq!(allow_origin, baseline_origin, "{path}");
        assert_eq!(allow_methods, baseline_methods, "{path}");
    }
    stack.cp.assert_only_calls(mark, &[]).await;
}
