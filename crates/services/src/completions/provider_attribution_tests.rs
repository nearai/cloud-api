use super::*;
use crate::metrics::capturing::CapturingMetricsService;
use crate::models::ModelWithPricing;
use crate::test_utils::MockAttestationService;
use std::sync::Arc;
use std::time::Duration;

pub(super) struct StaticModelsRepository {
    pub(super) model: ModelWithPricing,
}

#[async_trait::async_trait]
impl ModelsRepository for StaticModelsRepository {
    async fn get_all_active_models(&self) -> Result<Vec<ModelWithPricing>, anyhow::Error> {
        Ok(vec![self.model.clone()])
    }

    async fn get_model_by_name(
        &self,
        model_name: &str,
    ) -> Result<Option<ModelWithPricing>, anyhow::Error> {
        Ok((model_name == self.model.model_name).then(|| self.model.clone()))
    }

    async fn resolve_and_get_model(
        &self,
        identifier: &str,
    ) -> Result<Option<ModelWithPricing>, anyhow::Error> {
        Ok((identifier == self.model.model_name
            || self.model.aliases.iter().any(|alias| alias == identifier))
        .then(|| self.model.clone()))
    }

    async fn get_configured_model_names(&self) -> Result<Vec<String>, anyhow::Error> {
        Ok(vec![self.model.model_name.clone()])
    }
}

pub(super) fn test_model(model_name: &str) -> ModelWithPricing {
    ModelWithPricing {
        upcoming_pricing: None,
        id: Uuid::new_v4(),
        model_name: model_name.to_string(),
        model_display_name: model_name.to_string(),
        model_description: "test model".to_string(),
        model_icon: None,
        input_cost_per_token: 1,
        output_cost_per_token: 1,
        cost_per_image: 0,
        cache_read_cost_per_token: None,
        text_pricing: None,
        context_length: 4096,
        verifiable: true,
        aliases: Vec::new(),
        owned_by: "near".to_string(),
        provider_type: "vllm".to_string(),
        provider_config: None,
        attestation_supported: true,
        input_modalities: Some(vec!["text".to_string()]),
        output_modalities: Some(vec!["text".to_string()]),
        inference_url: Some("mock://near".to_string()),
        hugging_face_id: None,
        quantization: None,
        max_output_length: None,
        supported_sampling_parameters: Vec::new(),
        supported_features: Vec::new(),
        datacenters: None,
        is_ready: None,
        deprecation_date: None,
        successor_model_name: None,
        openrouter_slug: None,
        is_listed: true,
        created_at: jiff::Timestamp::now(),
    }
}

pub(super) fn completion_request(model: &str) -> ports::CompletionRequest {
    ports::CompletionRequest {
        request_priority: 0,
        session_hint: None,
        request_id: Uuid::new_v4(),
        model: model.to_string(),
        messages: vec![ports::CompletionMessage {
            reasoning_content: None,
            role: "user".to_string(),
            content: serde_json::Value::String("hello".to_string()),
            tool_call_id: None,
            tool_calls: None,
        }],
        max_tokens: None,
        temperature: None,
        top_p: None,
        stop: None,
        stream: Some(false),
        n: None,
        service_tier: None,
        user_id: crate::UserId(Uuid::new_v4()),
        api_key_id: Uuid::new_v4().to_string(),
        organization_id: Uuid::new_v4(),
        workspace_id: Uuid::new_v4(),
        fallback_enabled: true,
        metadata: None,
        store: None,
        body_hash: "test-body-hash".to_string(),
        response_id: None,
        usage: None,
        skip_provider_chat_signature: true,
        original_request: None,
        raw_body: None,
        extra: std::collections::HashMap::new(),
    }
}

async fn estimate_service(
    model_name: &str,
    tier: inference_providers::ProviderTier,
    source: inference_providers::ProviderSource,
    attestation_supported: bool,
) -> (CompletionServiceImpl, Arc<CapturingMetricsService>) {
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};

    let pool = Arc::new(InferenceProviderPool::new(
        None,
        config::ExternalProvidersConfig::default(),
    ));
    let provider = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(tier)
            .with_provider_source(source),
    );
    provider
        .when(RequestMatcher::Any)
        .respond_with(
            ResponseTemplate::new("hello from the model, streamed without a usage summary")
                .with_usage_omitted(),
        )
        .await;
    pool.register_provider(model_name.to_string(), provider)
        .await;

    let mut model = test_model(model_name);
    model.attestation_supported = attestation_supported;
    let metrics = Arc::new(CapturingMetricsService::new());
    let service = CompletionServiceImpl::new(
        pool,
        Arc::new(MockAttestationService),
        metrics.clone(),
        Arc::new(StaticModelsRepository { model }),
    );
    (service, metrics)
}

async fn drain_stream(service: &CompletionServiceImpl, model_name: &str, header: Option<&str>) {
    use futures::StreamExt;

    let mut request = completion_request(model_name);
    request.stream = Some(true);
    if let Some(key) = header {
        request
            .extra
            .insert(key.to_string(), serde_json::json!("value"));
    }
    let stream = service
        .create_chat_completion_stream(request)
        .await
        .expect("the stream should start");
    let _ = stream.collect::<Vec<_>>().await;
    // The usage write and its metrics run after the stream is dropped.
    tokio::time::sleep(Duration::from_millis(200)).await;
}

/// How many streams the metrics say were billed an estimate.
fn estimates(metrics: &CapturingMetricsService) -> usize {
    metrics
        .get_metrics()
        .iter()
        .filter(|metric| metric.name == METRIC_ESTIMATED_STREAM_USAGE)
        .count()
}

#[tokio::test]
async fn plaintext_request_on_the_near_fleet_records_an_estimate() {
    use inference_providers::{ProviderSource, ProviderTier};

    let model_name = "z-ai/glm-5.1";
    let (service, metrics) =
        estimate_service(model_name, ProviderTier::Near, ProviderSource::Vllm, true).await;

    drain_stream(&service, model_name, None).await;

    assert_eq!(estimates(&metrics), 1);
}

#[tokio::test]
async fn encrypted_request_on_the_near_fleet_records_no_estimate() {
    use inference_providers::{ProviderSource, ProviderTier};

    let model_name = "z-ai/glm-5.1";
    let (service, metrics) =
        estimate_service(model_name, ProviderTier::Near, ProviderSource::Vllm, true).await;

    drain_stream(
        &service,
        model_name,
        Some(crate::common::encryption_headers::CLIENT_PUB_KEY),
    )
    .await;

    assert_eq!(
        estimates(&metrics),
        0,
        "byte counts over ciphertext must not be billed"
    );
}

#[tokio::test]
async fn encryption_headers_do_not_turn_off_estimates_on_other_providers() {
    use inference_providers::{ProviderSource, ProviderTier};

    let cases = [
        (
            ProviderTier::NonAttested,
            ProviderSource::External,
            false,
            crate::common::encryption_headers::ENCRYPTION_VERSION,
        ),
        (
            ProviderTier::Attested3p,
            ProviderSource::Chutes,
            true,
            crate::common::encryption_headers::CLIENT_PUB_KEY,
        ),
        (
            ProviderTier::Attested3p,
            ProviderSource::Tinfoil,
            true,
            crate::common::encryption_headers::SIGNING_ALGO,
        ),
    ];
    for (tier, source, attested, header) in cases {
        let model_name = "z-ai/glm-5.1";
        let (service, metrics) = estimate_service(model_name, tier, source, attested).await;

        drain_stream(&service, model_name, Some(header)).await;

        assert_eq!(
            estimates(&metrics),
            1,
            "{source:?} with {header} must still be estimated"
        );
    }
}
