//! TypeSafe-compatible System One transport. base_url includes the API version
//! (https://api.typesafe.ai/v1, or https://openrouter.ai/api/v1).
use super::backend::{BackendConfig, ExternalBackend};
use crate::{
    systemone, ChatCompletionParams, ChatCompletionResponseWithBytes, CompletionError,
    StreamingResult, SystemOneRequest, SystemOneResponseWithBytes,
};
use async_trait::async_trait;
use std::time::Duration;

#[derive(Default)]
pub struct TypeSafeBackend {
    client: reqwest::Client,
}

#[async_trait]
impl ExternalBackend for TypeSafeBackend {
    fn backend_type(&self) -> &'static str {
        "typesafe"
    }

    async fn chat_completion_stream(
        &self,
        _config: &BackendConfig,
        _model: &str,
        _params: ChatCompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        Err(CompletionError::CompletionError(
            "Use /v1/systemone for decision models".into(),
        ))
    }

    async fn chat_completion(
        &self,
        _config: &BackendConfig,
        _model: &str,
        _params: ChatCompletionParams,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        Err(CompletionError::CompletionError(
            "Use /v1/systemone for decision models".into(),
        ))
    }

    async fn systemone(
        &self,
        config: &BackendConfig,
        model: &str,
        mut request: SystemOneRequest,
    ) -> Result<SystemOneResponseWithBytes, CompletionError> {
        request.model = model.to_owned();
        let wire = wire_request(&config.base_url, &request);
        let timeout_seconds = config.timeout_seconds.max(1) as u64;
        let response = self
            .client
            .post(format!(
                "{}/systemone",
                config.base_url.trim_end_matches('/')
            ))
            .bearer_auth(&config.api_key)
            .timeout(Duration::from_secs(timeout_seconds))
            .json(wire.as_ref())
            .send()
            .await
            .map_err(|error| systemone::transport_error(error, timeout_seconds))?;
        systemone::read_response(response, &request, true).await
    }
}

/// OpenRouter's System One endpoint reads provider options only under
/// `provider.options["near-ai"]` and ignores top-level option fields.
fn wire_request<'a>(
    base_url: &str,
    request: &'a SystemOneRequest,
) -> std::borrow::Cow<'a, SystemOneRequest> {
    let is_openrouter = reqwest::Url::parse(base_url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_owned))
        .is_some_and(|host| host.eq_ignore_ascii_case("openrouter.ai"));
    if is_openrouter {
        let mut scoped = request.clone();
        scoped.scope_options_under_provider("near-ai");
        std::borrow::Cow::Owned(scoped)
    } else {
        std::borrow::Cow::Borrowed(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExternalProvider, ExternalProviderConfig, InferenceProvider, ProviderConfig};
    use serde_json::json;
    use wiremock::{
        matchers::{body_partial_json, header, method, path},
        Mock, MockServer, ResponseTemplate,
    };

    fn request() -> SystemOneRequest {
        serde_json::from_value(json!({"model":"catalog/jev","state":["text",{"x":1}],
            "questions":{"q":{"type":"noul","instructions":"Is this about billing?"}}}))
        .unwrap()
    }

    fn provider(base_url: String) -> ExternalProvider {
        ExternalProvider::new(ExternalProviderConfig {
            model_name: "catalog/jev".into(),
            provider_config: ProviderConfig::TypeSafe {
                base_url,
                model_name: Some("jev-latest".into()),
            },
            api_key: "fixture-key".into(),
            timeout_seconds: 2,
        })
    }

    #[tokio::test]
    async fn systemone_transport_selects_generation_id_and_preserves_bytes() {
        for (body_id, header_id, expected) in [
            (Some("body-id"), None, Some("body-id")),
            (None, Some("header-id"), Some("header-id")),
            (Some("body-id"), Some("header-id"), Some("body-id")),
            (
                Some("urn:decision/123.abc"),
                None,
                Some("urn:decision/123.abc"),
            ),
            (
                None,
                Some("urn:decision/123.abc"),
                Some("urn:decision/123.abc"),
            ),
            (None, None, None),
        ] {
            let server = MockServer::start().await;
            let mut body = json!({"model":"jev-1.13.0",
                "answers":{"q":{"type":"noul","noul":0.8}},
                "usage":{"input_tokens":7,"output_tokens":1},"extra":true});
            if let Some(id) = body_id {
                body["id"] = json!(id);
            }
            let raw = serde_json::to_string_pretty(&body).unwrap();
            let mut template = ResponseTemplate::new(200)
                .insert_header("x-typesafe-request-id", "shared-trace-id")
                .set_body_raw(raw.clone(), "application/json");
            if let Some(id) = header_id {
                template = template.insert_header("x-generation-id", id);
            }
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .and(header("authorization", "Bearer fixture-key"))
                .and(body_partial_json(
                    json!({"model":"jev-latest","state":["text",{"x":1}],
                        "questions":{"q":{"type":"noul","instructions":"Is this about billing?"}}}),
                ))
                .respond_with(template)
                .expect(1)
                .mount(&server)
                .await;
            let provider = provider(format!("{}/v1/", server.uri()));
            let response = provider
                .systemone(request(), "client-hash".into(), None)
                .await
                .unwrap();
            assert_eq!(response.raw_bytes, raw.as_bytes());
            assert_eq!(response.response.id.as_deref(), body_id);
            assert_eq!(response.decision_id.as_deref(), expected);
            // A generation header alone does not satisfy the self-hosted TEE contract.
            assert_eq!(response.provider_decision_id().is_ok(), body_id.is_some());
        }
    }

    #[tokio::test]
    async fn systemone_transport_rejects_empty_generation_headers() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "")
                    .set_body_json(
                        json!({"model":"jev", "answers":{"q":{"type":"noul","noul":0.8}},
                        "usage":{"input_tokens":7,"output_tokens":1}}),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let error = provider(format!("{}/v1", server.uri()))
            .systemone(request(), "hash".into(), None)
            .await
            .unwrap_err();
        assert!(matches!(error, CompletionError::InvalidResponse(_)));
    }

    #[tokio::test]
    async fn systemone_transport_keeps_status_without_echoing_state_or_secrets() {
        for status in [400, 422, 429, 529] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/systemone"))
                .respond_with(ResponseTemplate::new(status).set_body_json(json!({
                    "detail":{"input":"private-state","api_key":"fixture-key"}
                })))
                .expect(1)
                .mount(&server)
                .await;
            let error = provider(format!("{}/v1", server.uri()))
                .systemone(request(), "hash".into(), None)
                .await
                .unwrap_err();
            assert!(
                matches!(&error,CompletionError::HttpError{status_code,is_external:true,..} if *status_code == status)
            );
            assert!(!error.to_string().contains("private-state"));
            assert!(!error.to_string().contains("fixture-key"));
        }
    }

    #[tokio::test]
    async fn systemone_near_transport_forwards_original_hash_and_requires_receipt() {
        let server = MockServer::start().await;
        let raw = r#"{ "id":"decision-tee-123", "model":"catalog/jev",
            "answers":{"q":{"type":"noul","noul":0.8}},
            "usage":{"input_tokens":7,"output_tokens":1} }"#;
        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .and(header("x-request-hash", "original-client-hash"))
            .and(body_partial_json(json!({"model":"catalog/jev"})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(raw, "application/json"))
            .expect(1)
            .mount(&server)
            .await;
        let near =
            crate::nearai::Provider::new(crate::nearai::Config::new(server.uri(), None, Some(2)));
        let response = near
            .systemone(
                request(),
                "original-client-hash".into(),
                Some("selected-key"),
            )
            .await
            .unwrap();
        assert_eq!(response.raw_bytes, raw.as_bytes());
        assert_eq!(response.provider_decision_id().unwrap(), "decision-tee-123");
        assert_eq!(near.tier(), crate::ProviderTier::Near);
    }

    #[test]
    fn openrouter_base_url_scopes_options_under_near_ai_without_mutating_request() {
        let mut req: SystemOneRequest = serde_json::from_value(json!({
            "model": "example/decision",
            "state": {"items": ["a", "b"]},
            "questions": {"q": {"type": "noul", "instructions": "Check?"}},
            "reasoning": "on",
            "sort": {"rank": {"items": "items", "instructions": "Order"}}
        }))
        .unwrap();
        req.prepare_for_inference().unwrap();

        let direct =
            serde_json::to_value(wire_request("https://decisions.example/v1", &req).as_ref())
                .unwrap();
        assert_eq!(direct["reasoning"], "on");
        assert!(direct.get("provider").is_none());

        let routed =
            serde_json::to_value(wire_request("https://openrouter.ai/api/v1", &req).as_ref())
                .unwrap();
        assert!(routed.get("reasoning").is_none());
        assert!(routed.get("sort").is_none());
        assert_eq!(routed["provider"]["options"]["near-ai"]["reasoning"], "on");
        assert_eq!(
            routed["provider"]["options"]["near-ai"]["sort"]["rank"]["items"],
            "items"
        );
        assert!(routed["provider"]["options"]["near-ai"]
            .get("latency_mode")
            .is_none());
        // The caller's request keeps `sort` so response validation still runs.
        assert!(req.sort.is_some());

        // Requests without options do not gain an empty `provider` object.
        let plain =
            serde_json::to_value(wire_request("https://openrouter.ai/api/v1", &request()).as_ref())
                .unwrap();
        assert!(plain.get("provider").is_none());
    }
}
