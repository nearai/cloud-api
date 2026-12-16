//! Authentication of the attestation routes.
//!
//! - `GET /v1/attestation/report`: an API key is optional. Without a header the report is
//!   served; a key that is sent but malformed, unknown or revoked is a 401; a valid key is
//!   checked with the identity scope only, so the call is not billable.
//! - `GET /v1/signature/{chat_id}`: an API key is required.
//! - `GET /v1/attestation/ita-token`: public.

use crate::common::E2E_QWEN_MODEL_NAME as MODEL;
use crate::cp::{key, GrantFixture};
use crate::stack::Stack;
use serde_json::Value;

fn report_url(extra: &str) -> String {
    let encoded = url::form_urlencoded::byte_serialize(MODEL.as_bytes()).collect::<String>();
    format!("/v1/attestation/report?model={encoded}{extra}")
}

fn nonce() -> String {
    // 32 bytes as 64 hex characters.
    "deadbeef".repeat(8)
}

#[tokio::test]
async fn the_report_is_served_without_a_key_and_its_parameters_are_still_validated() {
    let stack = Stack::start().await;
    for url in [
        report_url(""),
        report_url(&format!("&signing_algo=ecdsa&nonce={}", nonce())),
    ] {
        let response = stack.server.get(&url).await;
        assert_eq!(response.status_code(), 200, "{url}: {}", response.text());
        assert!(
            response
                .json::<Value>()
                .get("gateway_attestation")
                .is_some(),
            "{url}"
        );
    }

    let response = stack.server.get(&report_url("&nonce=ff")).await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    assert_eq!(
        response.json::<Value>()["error"]["type"],
        "invalid_request_error"
    );
    // Nothing was asked of the platform for an anonymous caller.
    assert!(stack.cp.calls("POST", "/v1/check_api_key").await.is_empty());
}

#[tokio::test]
async fn a_key_that_is_sent_but_not_good_is_a_401_on_the_report() {
    let stack = Stack::start().await;
    let revoked = key("revoked");
    stack.cp.reject_key(&revoked).await;

    let malformed_scheme = stack
        .server
        .get(&report_url(""))
        .add_header("Authorization", "Basic dXNlcjpwYXNz")
        .await;
    assert_eq!(malformed_scheme.status_code(), 401);
    assert_eq!(
        malformed_scheme.json::<Value>()["error"]["type"],
        "invalid_auth_header"
    );

    for (bearer, why) in [
        ("sk-this-key-does-not-exist", "not a well formed key"),
        (revoked.as_str(), "a key the platform rejects"),
    ] {
        let response = stack
            .server
            .get(&report_url(""))
            .add_header("Authorization", format!("Bearer {bearer}"))
            .await;
        assert_eq!(response.status_code(), 401, "{why}: {}", response.text());
        assert_eq!(
            response.json::<Value>()["error"]["type"],
            "invalid_api_key",
            "{why}"
        );
    }
}

#[tokio::test]
async fn a_valid_key_gets_the_report_through_the_identity_scope_and_is_not_billed() {
    let stack = Stack::start().await;
    let (api_key, _) = stack.tenant("attester").await;

    let variants = [
        report_url(""),
        report_url("&signing_algo=ecdsa"),
        report_url("&signing_algo=ed25519"),
        report_url(&format!("&signing_algo=ecdsa&nonce={}", nonce())),
    ];
    for url in &variants {
        let response = stack
            .server
            .get(url)
            .add_header("Authorization", format!("Bearer {api_key}"))
            .await;
        assert_eq!(response.status_code(), 200, "{url}: {}", response.text());
        assert!(response
            .json::<Value>()
            .get("gateway_attestation")
            .is_some());
    }
    // Validation still runs behind the key: a bad nonce is a 400, not a 401.
    let response = stack
        .server
        .get(&report_url("&nonce=ff"))
        .add_header("Authorization", format!("Bearer {api_key}"))
        .await;
    assert_eq!(response.status_code(), 400, "{}", response.text());

    let checks = stack.cp.calls("POST", "/v1/check_api_key").await;
    assert_eq!(checks.len(), variants.len() + 1);
    assert!(
        checks
            .iter()
            .all(|check| check.url.query() == Some("scope=identity")),
        "{:?}",
        checks.iter().map(|c| c.url.to_string()).collect::<Vec<_>>()
    );
    stack.published_exactly(0).await;

    // The key is checked for identity only, so a key that is out of credit still gets a report.
    let broke = key("broke");
    stack
        .cp
        .identity_only(&broke, &GrantFixture::tenant())
        .await;
    stack.cp.refuse_credit(&broke).await;
    let response = stack
        .server
        .get(&report_url(""))
        .add_header("Authorization", format!("Bearer {broke}"))
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
}

#[tokio::test]
async fn the_signature_route_needs_a_key_and_the_ita_token_route_does_not() {
    let stack = Stack::start().await;
    let response = stack
        .server
        .get("/v1/signature/chatcmpl-does-not-exist?signing_algo=ecdsa")
        .await;
    assert_eq!(response.status_code(), 401, "{}", response.text());
    assert_eq!(
        response.json::<Value>()["error"]["type"],
        "missing_auth_header"
    );
    assert!(stack
        .cp
        .calls(
            "GET",
            "/v1/internal/chat-signatures/chatcmpl-does-not-exist"
        )
        .await
        .is_empty());

    // Public: without credentials it is never rejected for them (without an ITA service
    // configured it answers 503).
    let response = stack.server.get("/v1/attestation/ita-token").await;
    assert_ne!(response.status_code(), 401, "{}", response.text());
    assert_ne!(response.status_code(), 403, "{}", response.text());
}
