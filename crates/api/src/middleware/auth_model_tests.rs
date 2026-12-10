use super::*;
use async_trait::async_trait;
use jiff::Timestamp;
use services::models::{ModelCaller, ModelInfo, ModelWithPricing, ModelsError};
use std::sync::atomic::{AtomicUsize, Ordering};
use uuid::Uuid;

/// A catalog that holds `models`, or cannot be read, and counts every read.
struct Catalog {
    models: Result<Vec<ModelWithPricing>, ()>,
    reads: AtomicUsize,
}

impl Catalog {
    fn of(names: &[&str]) -> Self {
        Self {
            models: Ok(names.iter().map(|name| model(name)).collect()),
            reads: AtomicUsize::new(0),
        }
    }

    fn unreadable() -> Self {
        Self {
            models: Err(()),
            reads: AtomicUsize::new(0),
        }
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }

    fn read(&self) {
        self.reads.fetch_add(1, Ordering::SeqCst);
    }
}

#[async_trait]
impl ModelsServiceTrait for Catalog {
    async fn get_models(&self) -> Result<Vec<ModelInfo>, ModelsError> {
        self.read();
        Ok(Vec::new())
    }
    async fn get_models_with_pricing(&self) -> Result<Vec<ModelWithPricing>, ModelsError> {
        self.read();
        self.models
            .clone()
            .map_err(|()| ModelsError::InternalError("down".to_string()))
    }
    async fn get_model_by_name(
        &self,
        name: &str,
        _caller: ModelCaller,
    ) -> Result<ModelWithPricing, ModelsError> {
        self.read();
        Err(ModelsError::NotFound(name.to_string()))
    }
    async fn resolve_and_get_model(
        &self,
        identifier: &str,
        _caller: ModelCaller,
    ) -> Result<ModelWithPricing, ModelsError> {
        self.read();
        Err(ModelsError::NotFound(identifier.to_string()))
    }
    async fn resolve_public_model(
        &self,
        identifier: &str,
    ) -> Result<ModelWithPricing, ModelsError> {
        self.read();
        Err(ModelsError::NotFound(identifier.to_string()))
    }
    async fn resolve_alias_cached(
        &self,
        _identifier: &str,
        _caller: ModelCaller,
    ) -> Option<String> {
        self.read();
        None
    }
    async fn get_configured_model_names(&self) -> Result<Vec<String>, ModelsError> {
        self.read();
        Ok(Vec::new())
    }
    async fn invalidate_models_cache(&self) {}
}

fn model(name: &str) -> ModelWithPricing {
    ModelWithPricing {
        upcoming_pricing: None,
        id: Uuid::new_v4(),
        model_name: name.to_string(),
        model_display_name: "Served".to_string(),
        model_description: "test model".to_string(),
        model_icon: None,
        input_cost_per_token: 0,
        output_cost_per_token: 0,
        cost_per_image: 0,
        cache_read_cost_per_token: None,
        text_pricing: None,
        context_length: 16_384,
        verifiable: false,
        aliases: vec!["short-alias".to_string()],
        owned_by: "test".to_string(),
        provider_type: "vllm".to_string(),
        provider_config: None,
        attestation_supported: false,
        input_modalities: None,
        output_modalities: None,
        inference_url: None,
        hugging_face_id: None,
        quantization: None,
        max_output_length: None,
        supported_sampling_parameters: vec![],
        supported_features: vec![],
        datacenters: None,
        is_ready: Some(true),
        deprecation_date: None,
        successor_model_name: None,
        openrouter_slug: None,
        is_listed: true,
        created_at: Timestamp::now(),
    }
}

#[tokio::test]
async fn a_bare_name_in_the_catalog_maps_to_the_anthropic_model() {
    let catalog = Catalog::of(&["anthropic/claude-x"]);
    assert_eq!(
        messages_model(&catalog, "claude-x").await.unwrap(),
        "anthropic/claude-x"
    );
    // A name the catalog lacks, and a name with a `/`, stay as written.
    assert_eq!(messages_model(&catalog, "other").await.unwrap(), "other");
    assert_eq!(messages_model(&catalog, "org/m").await.unwrap(), "org/m");
}

#[tokio::test]
async fn a_name_admission_would_refuse_makes_no_catalog_call() {
    let catalog = Catalog::of(&["anthropic/claude-x"]);
    let too_long = "m".repeat(MAX_MODEL_LEN);
    // The bare name fits but `anthropic/{name}` does not.
    assert_eq!(messages_model(&catalog, &too_long).await.unwrap(), too_long);
    let huge = "m".repeat(70_000);
    assert_eq!(messages_model(&catalog, &huge).await.unwrap(), huge);
    for odd in ["", "has space", "tab\t", "new\nline", "caf\u{e9}"] {
        assert_eq!(messages_model(&catalog, odd).await.unwrap(), odd);
    }
    assert_eq!(catalog.reads(), 0);
}

#[tokio::test]
async fn an_unreadable_catalog_is_the_unavailable_refusal() {
    let catalog = Catalog::unreadable();
    let refused = messages_model(&catalog, "claude-x").await.unwrap_err();
    assert_eq!(refused.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(catalog.reads(), 1);
}

/// Parses may hold at most half the workers, so with the real sizing a full set of parses
/// leaves the next one waiting.
#[tokio::test]
async fn parses_are_limited_to_half_the_workers() {
    for workers in [1_usize, 2, 8] {
        let permits = tokio::sync::Semaphore::new(body_parse_permits(workers));
        assert!(permits.available_permits() <= workers.max(1));
        let held: Vec<_> = {
            let mut held = Vec::new();
            for _ in 0..permits.available_permits() {
                held.push(permits.acquire().await.unwrap());
            }
            held
        };
        let body = bytes::Bytes::from_static(br#"{"model":"org/m"}"#);
        let waiting = read_bounded(&permits, RouteFamily::Chat, None, &body);
        tokio::pin!(waiting);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut waiting)
                .await
                .is_err()
        );
        drop(held);
        assert_eq!(waiting.await.unwrap().model, "org/m");
    }
}
