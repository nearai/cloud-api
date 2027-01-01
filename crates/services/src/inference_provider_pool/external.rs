//! Loading and refreshing third-party providers.

use super::*;
use inference_providers::{ExternalProvider, ExternalProviderConfig, ProviderConfig};

/// Trait for fetching external model configurations from a data source (e.g., database).
/// This decouples the InferenceProviderPool from the database crate (hexagonal architecture).
#[async_trait::async_trait]
pub trait ExternalModelsSource: Send + Sync {
    async fn fetch_external_models(&self) -> Result<Vec<(String, serde_json::Value)>, String>;

    /// Fetch models that have a direct inference URL configured.
    /// Returns (model_name, inference_url, context_length) triples for active models with inference_url set.
    /// These models are routed directly to the URL, bypassing the discovery server.
    async fn fetch_inference_url_models(
        &self,
    ) -> Result<Vec<(String, String, Option<u32>)>, String>;

    /// Fetch active rows whose `provider_type` is an attested third party
    /// (`chutes` / `tinfoil`). The row says who serves the model.
    ///
    /// Required: a read failure must be an `Err` (the pool then keeps the live
    /// providers); `Ok(vec![])` means "no active rows", which the pool also
    /// treats as a failed read while attested providers are held.
    async fn fetch_attested_3p_models(&self) -> Result<Vec<Attested3pRow>, String>;
}

/// An active catalog row served by an attested third party.
#[derive(Debug, Clone)]
pub struct Attested3pRow {
    pub model_name: String,
    pub provider_type: String,
    /// Non-secret provider configuration; `upstream_model` names the model id
    /// the third party knows.
    pub provider_config: Option<serde_json::Value>,
    pub context_length: i32,
}

/// Builds and replaces attested third-party providers from catalog rows.
/// Implemented by the API layer, which owns provider keys and verifiers; the
/// pool calls it at startup and on every periodic refresh with the complete
/// set of active rows, so rows added, removed or changed take effect without
/// a restart.
pub trait Attested3pReconciler: Send + Sync {
    fn reconcile<'a>(
        &'a self,
        pool: &'a InferenceProviderPool,
        rows: Vec<Attested3pRow>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>>;
}

impl InferenceProviderPool {
    /// Load external providers (OpenAI, Anthropic, Gemini, etc.) into provider_mappings.
    pub async fn load_external_providers(
        &self,
        models: Vec<(String, serde_json::Value)>,
    ) -> Result<(), String> {
        let mut generation = self.external_provider_reload_generation.lock().await;
        *generation = generation.wrapping_add(1);
        let result = self.load_external_providers_inner(models).await;
        drop(generation);
        result
    }

    async fn load_external_providers_inner(
        &self,
        models: Vec<(String, serde_json::Value)>,
    ) -> Result<(), String> {
        let mut success_count = 0;
        let mut error_count = 0;

        let pinned = self
            .pinned_models
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let mut mappings = self.provider_mappings.write().await;
        for (model_name, provider_config) in models {
            // Never overwrite a pinned (out-of-band, attested) provider with a
            // DB-discovered external one (the external refresh routes here).
            if pinned.contains(&model_name) {
                warn!(model = %model_name, "Skipping external provider for a pinned (attested) model");
                continue;
            }
            match self.create_external_provider(&model_name, provider_config) {
                Ok((provider, backend_type)) => {
                    mappings
                        .model_to_providers
                        .insert(model_name.clone(), vec![provider]);
                    info!(model = %model_name, backend = %backend_type, "Registered external provider");
                    success_count += 1;
                }
                Err(e) => {
                    // A rejected external-config update must not leave an older
                    // route serving. Unknown or misspelled fields may represent
                    // a failed attempt to add a mandatory privacy restriction.
                    mappings.model_to_providers.remove(&model_name);
                    warn!(model = %model_name, error_message_len = e.len(), "Failed to register external provider");
                    error_count += 1;
                }
            }
        }

        info!(
            success = success_count,
            errors = error_count,
            "Loaded external providers"
        );

        if error_count > 0 && success_count == 0 {
            Err(format!(
                "All {} external provider(s) failed to load",
                error_count
            ))
        } else {
            Ok(())
        }
    }

    /// Install the attested third-party reconciler (first call wins).
    pub fn set_attested_3p_reconciler(&self, reconciler: Arc<dyn Attested3pReconciler>) {
        let _ = self.attested_3p_reconciler.set(reconciler);
    }

    /// Reconcile attested third-party providers with the active catalog rows.
    /// A failed read keeps whatever is live, and so does a successful but empty
    /// read while attested providers are held (treated like a failed read).
    pub async fn sync_attested_3p_providers(&self, source: &dyn ExternalModelsSource) {
        let Some(reconciler) = self.attested_3p_reconciler.get() else {
            return;
        };
        match source.fetch_attested_3p_models().await {
            Ok(rows) => {
                let held = self
                    .pinned_models
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .len();
                if rows.is_empty() && held > 0 {
                    warn!(
                        failure_kind = "empty_catalog",
                        held_providers = held,
                        "Attested catalog returned no rows; keeping existing providers"
                    );
                    return;
                }
                reconciler.reconcile(self, rows).await
            }
            Err(e) => warn!(
                error_message_len = e.len(),
                "Failed to refresh attested 3P models"
            ),
        }
    }

    /// Create an external provider from a model name and provider config JSON.
    /// Returns a tuple of (provider Arc, backend_type string) without inserting it into any map.
    fn create_external_provider(
        &self,
        model_name: &str,
        provider_config: serde_json::Value,
    ) -> Result<(Arc<InferenceProviderTrait>, String), String> {
        let mut provider_config = provider_config;
        inference_providers::non_attested::external::validate_external_provider_config(
            &provider_config,
        )
        .map_err(str::to_string)?;

        // Extract and remove per-model api_key / api_key_ref after validating the
        // complete raw shape, then deserialize the remaining backend-specific
        // configuration.
        let per_model_api_key = provider_config
            .as_object_mut()
            .and_then(|obj| obj.remove("api_key"))
            .and_then(|v| v.as_str().map(String::from));
        let api_key_ref = provider_config
            .as_object_mut()
            .and_then(|obj| obj.remove("api_key_ref"))
            .and_then(|v| v.as_str().map(String::from));
        // A row that names its key is served only with that key: never a stored
        // key (including the "***" placeholder) or a server key in its place.
        if let Some(key_ref) = api_key_ref {
            let Some(key) = self.external_configs.provider_keys.get(&key_ref) else {
                tracing::warn!(
                    model = %model_name,
                    api_key_ref = %key_ref,
                    "api_key_ref not in EXTERNAL_PROVIDER_KEYS; provider not registered"
                );
                return Err(format!(
                    "api_key_ref '{key_ref}' is not configured in EXTERNAL_PROVIDER_KEYS"
                ));
            };
            let config: ProviderConfig = serde_json::from_value(provider_config)
                .map_err(|e| format!("Failed to parse provider config: {e}"))?;
            return Ok(self.build_external_provider(model_name, config, key.clone()));
        }
        // The catalog returns a stored key as "***", so a row with a key and no
        // `api_key_ref` has no usable key here. Fail closed rather than send the
        // placeholder upstream or fall back to a server key.
        if per_model_api_key.as_deref() == Some(crate::common::REDACTED_API_KEY) {
            tracing::warn!(
                model = %model_name,
                "providerConfig has a stored api_key but no api_key_ref; provider not registered. \
                 Set api_key_ref on the model's providerConfig"
            );
            return Err("providerConfig has a stored api_key but no api_key_ref; \
                 set api_key_ref to a key configured in EXTERNAL_PROVIDER_KEYS"
                .to_string());
        }
        let config: ProviderConfig = serde_json::from_value(provider_config)
            .map_err(|e| format!("Failed to parse provider config: {e}"))?;

        let (backend_type, base_url) = match &config {
            ProviderConfig::OpenAiCompatible { base_url, .. } => ("openai_compatible", base_url),
            ProviderConfig::Anthropic { base_url, .. } => ("anthropic", base_url),
            ProviderConfig::Gemini { base_url, .. } => ("gemini", base_url),
            ProviderConfig::TypeSafe { base_url, .. } => ("typesafe", base_url),
        };
        let backend_type = backend_type.to_string();

        let api_key = per_model_api_key
            .or_else(|| {
                self.external_configs
                    .get_api_key(&backend_type, base_url)
                    .map(|s| s.to_string())
            })
            .ok_or_else(|| {
                format!(
                    "No API key configured for backend type '{}'. \
                     Server keys (OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, TYPESAFE_API_KEY) \
                     are only used for their provider's official HTTPS host; \
                     for any other base_url set 'api_key_ref' in the model's providerConfig",
                    backend_type
                )
            })?;

        Ok(self.build_external_provider(model_name, config, api_key))
    }

    fn build_external_provider(
        &self,
        model_name: &str,
        config: ProviderConfig,
        api_key: String,
    ) -> (Arc<InferenceProviderTrait>, String) {
        let backend_type = match &config {
            ProviderConfig::OpenAiCompatible { .. } => "openai_compatible",
            ProviderConfig::Anthropic { .. } => "anthropic",
            ProviderConfig::Gemini { .. } => "gemini",
            ProviderConfig::TypeSafe { .. } => "typesafe",
        }
        .to_string();
        let external_config = ExternalProviderConfig {
            model_name: model_name.to_string(),
            provider_config: config,
            api_key,
            timeout_seconds: self.external_configs.timeout_seconds,
        };
        let provider =
            Arc::new(ExternalProvider::new(external_config)) as Arc<InferenceProviderTrait>;
        (provider, backend_type)
    }

    pub(super) async fn external_provider_reload_generation(&self) -> u64 {
        *self.external_provider_reload_generation.lock().await
    }

    /// Apply one periodic external-provider snapshot and stale cleanup only if
    /// no admin-triggered external reload completed after the snapshot began.
    /// The generation lock covers both replacement and cleanup, so an admin
    /// reload cannot be removed by the tail end of an older refresh cycle.
    pub(super) async fn apply_periodic_provider_refresh(
        &self,
        external_models: Option<Vec<(String, serde_json::Value)>>,
        valid_model_names: &std::collections::HashSet<String>,
        expected_generation: u64,
    ) -> Result<bool, String> {
        let generation = self.external_provider_reload_generation.lock().await;
        if *generation != expected_generation {
            debug!(
                expected_generation,
                current_generation = *generation,
                "Skipping stale periodic provider refresh after an admin reload"
            );
            return Ok(false);
        }

        // A successful but empty catalog while the pool holds providers is treated like
        // a failed read: keep the mappings. A cold start with an empty catalog stays empty.
        if valid_model_names.is_empty()
            && !self
                .provider_mappings
                .read()
                .await
                .model_to_providers
                .is_empty()
        {
            warn!(
                failure_kind = "empty_catalog",
                "Catalog returned no models; keeping existing providers"
            );
            return Ok(false);
        }

        let load_result = if let Some(models) = external_models {
            self.load_external_providers_inner(models).await
        } else {
            Ok(())
        };
        self.remove_stale_providers(valid_model_names).await;
        drop(generation);
        load_result.map(|()| true)
    }
}
