//! A metered request with no usage ticket is refused with a 500 before any provider is
//! called. Every request that passes admission carries a ticket while a usage destination is
//! installed, so the test removes the destination after the app is built: admission then
//! allows the request and hands the route no usage to bill.

use crate::usage_routes::{cases, stack};

#[tokio::test]
async fn a_metered_request_without_a_ticket_is_refused_before_the_provider() {
    let stack = stack().await;
    let (key, _grant) = stack.tenant("refused").await;
    let send = |case: &crate::usage_routes::Case| {
        stack
            .post(&key, case.path, case.body.clone())
            .add_header("x-api-key", &key)
            .add_header("anthropic-version", "2023-06-01")
    };

    // Control: with the destination installed every route reaches the provider, so an empty
    // provider log below means the route refused, not that the log records nothing.
    let cases = cases();
    for case in &cases {
        let before = stack.provider.tracing_calls().len();
        let response = send(case).await;
        assert_eq!(
            response.status_code(),
            200,
            "{}: {}",
            case.name,
            response.text()
        );
        let _ = response.text();
        assert!(
            stack.provider.tracing_calls().len() > before,
            "{}: the control request reached the provider",
            case.name
        );
    }
    stack.settled().await;

    services::usage_sink::uninstall();
    let before = stack.provider.tracing_calls().len();
    for case in &cases {
        let response = send(case).await;
        assert_eq!(
            response.status_code(),
            500,
            "{}: {}",
            case.name,
            response.text()
        );
        assert!(
            !response.text().contains("Hello"),
            "{}: the refusal carries no request content",
            case.name
        );
    }
    // A streamed response is refused the same way, before its stream starts.
    let response = stack
        .post(
            &key,
            "/v1/responses",
            serde_json::json!({"model": crate::common::E2E_QWEN_MODEL_NAME, "input": "Hi", "stream": true, "max_output_tokens": 10}),
        )
        .await;
    assert_eq!(
        response.status_code(),
        500,
        "responses stream: {}",
        response.text()
    );
    stack.settled().await;
    assert_eq!(
        stack.provider.tracing_calls().len(),
        before,
        "no refused request reached a provider"
    );
}
