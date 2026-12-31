use super::discovery::{record_backend_key_divergence, DiscoveryOutcome};
use super::verifier::PoolBackendVerifier;
use super::*;
use inference_providers::{nearai, ExternalProvider, ExternalProviderConfig, ProviderConfig};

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

    /// Combine the discovered (e.g. NEAR) providers for the models in THIS cycle
    /// with the out-of-band pinned providers (e.g. Chutes), upholding the invariant
    /// that DB discovery can never DROP or overwrite a pinned (attested) provider:
    /// each discovered model keeps its providers PLUS any pinned providers for it,
    /// re-appended and deduped by Arc pointer (`[fresh NEAR..] + [Chutes]`).
    ///
    /// This is **re-append only** and touches ONLY the models present in
    /// `discovered`, so it is safe for a PARTIAL batch (a registration that names only
    /// some models): models not in the batch are untouched. The stale-prune of pinned ids that have *left* discovery lives in
    /// [`Self::prune_stale_pinned`], which is complete-set-only.
    ///
    /// Pure (no I/O / no locks) so the merge logic is unit-testable.
    pub(super) fn merge_discovered_and_pinned(
        discovered: HashMap<String, Vec<Arc<InferenceProviderTrait>>>,
        pinned: &HashMap<String, Vec<Arc<InferenceProviderTrait>>>,
    ) -> Vec<(String, Vec<Arc<InferenceProviderTrait>>)> {
        let ptr = |p: &Arc<InferenceProviderTrait>| Arc::as_ptr(p) as *const () as usize;
        let mut out: Vec<(String, Vec<Arc<InferenceProviderTrait>>)> = Vec::new();
        for (name, mut providers) in discovered {
            if let Some(extra) = pinned.get(&name) {
                let present: std::collections::HashSet<usize> =
                    providers.iter().map(&ptr).collect();
                for p in extra {
                    if !present.contains(&ptr(p)) {
                        providers.push(p.clone());
                    }
                }
            }
            out.push((name, providers));
        }
        out
    }

    /// Complete-set-only counterpart to [`Self::merge_discovered_and_pinned`]: given
    /// the COMPLETE set of model names served by this discovery cycle, rebuild any
    /// pinned id ABSENT from it as pinned-only — dropping a now-stale discovered
    /// (e.g. NEAR) backend that has left discovery, so the attested fallback serves
    /// immediately instead of being tried tier-first until ~10 failure-demotions.
    /// Dropped provider Arcs are pruned from `pubkey_to_providers` and the failure
    /// counters so they don't linger as orphaned / `NoPubKeyProvider`-routable entries.
    ///
    /// MUST be called ONLY on the complete-discovery path (the periodic refresh via
    /// [`Self::sync_inference_url_models`]), NEVER on a partial batch (a registration
    /// that names only some models) — otherwise it would reset models merely absent
    /// from the batch to pinned-only.
    pub(super) async fn prune_stale_pinned(
        &self,
        complete_names: &std::collections::HashSet<String>,
    ) {
        let pinned_providers = self
            .pinned_providers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if pinned_providers.is_empty() {
            return;
        }
        let ptr = |p: &Arc<InferenceProviderTrait>| Arc::as_ptr(p) as *const () as usize;
        let mut dropped: std::collections::HashSet<usize> = std::collections::HashSet::new();
        {
            let mut mappings = self.provider_mappings.write().await;
            for (name, pinned) in &pinned_providers {
                if complete_names.contains(name) {
                    continue; // still discovery-served; the merge handled it this cycle
                }
                let pinned_ptrs: std::collections::HashSet<usize> =
                    pinned.iter().map(&ptr).collect();
                let cur_ptrs: std::collections::HashSet<usize> = mappings
                    .model_to_providers
                    .get(name)
                    .map(|cur| cur.iter().map(&ptr).collect())
                    .unwrap_or_default();
                for &p in cur_ptrs.difference(&pinned_ptrs) {
                    dropped.insert(p);
                }
                // Rewrite only when the current list isn't already exactly the pinned
                // set (compare pointer SETS, not lengths — a future partial overwrite
                // could match on length but differ in membership).
                if cur_ptrs != pinned_ptrs {
                    mappings
                        .model_to_providers
                        .insert(name.clone(), pinned.clone());
                }
            }
            // Shared-Arc guard: providers are cached per-URL, so two model names can
            // share one Arc. Don't prune a dropped pointer's pubkey/counter entries
            // if that exact Arc still backs another (still-served) model — that would
            // transiently break the sibling's pubkey-routed selection.
            if !dropped.is_empty() {
                let still_referenced: std::collections::HashSet<usize> = mappings
                    .model_to_providers
                    .values()
                    .flat_map(|ps| ps.iter().map(&ptr))
                    .collect();
                dropped.retain(|p| !still_referenced.contains(p));
            }
            if !dropped.is_empty() {
                mappings.pubkey_to_providers.retain(|_, ps| {
                    ps.retain(|p| !dropped.contains(&ptr(p)));
                    !ps.is_empty()
                });
            }
        }
        if !dropped.is_empty() {
            self.provider_failure_counts
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|k, _| !dropped.contains(k));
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

    /// Drop the per-provider failure counters for providers replaced this refresh.
    ///
    /// `candidate_ptrs` is the over-approximate "replaced" set built from the old
    /// `model_to_providers` (it can include a pinned provider, which is never in the
    /// URL-cache reused set). `live_ptrs` is the set of pointers still backing some
    /// model after the merge. A counter is pruned only when its provider is a
    /// candidate AND no longer live — so a still-served pinned fallback, or an Arc
    /// shared by another still-served model, keeps its consecutive-failure counter
    /// and can stay demoted. Pure so the invariant is unit-testable without driving
    /// the (network/attestation-bound) refresh path.
    pub(super) fn prune_replaced_failure_counts(
        counts: &mut HashMap<usize, u32>,
        candidate_ptrs: &std::collections::HashSet<usize>,
        live_ptrs: &std::collections::HashSet<usize>,
    ) {
        counts.retain(|ptr, _| live_ptrs.contains(ptr) || !candidate_ptrs.contains(ptr));
    }

    /// Load (or refresh) a set of inference_url models into the provider pool.
    ///
    /// Reuses the existing provider (and its warm TLS connections) for each model
    /// whose inference_url hasn't changed since last load; creates new providers
    /// only for models whose URL changed or that are new.
    ///
    /// The `partial` flag controls whether this is a merge or a replace.
    /// Pass `partial = true` from the admin PATCH path to upsert only the
    /// provided models without evicting untouched entries.  Pass
    /// `partial = false` from the periodic sync / startup paths to replace
    /// the URL-provider cache wholesale and prune stale entries.
    pub async fn load_inference_url_models(
        &self,
        models: Vec<(String, String, Option<u32>)>,
        partial: bool,
    ) {
        if models.is_empty() {
            return;
        }

        let api_key = self.api_key.clone();
        let pool_load_state = self.provider_load_state.clone();

        // Check which models can reuse their existing provider (URL unchanged)
        let existing_cache = self.inference_url_providers.read().await;
        let mut reused: Vec<(String, String, Arc<InferenceProviderTrait>)> = Vec::new();
        let mut needs_creation: Vec<(String, String, Option<u32>)> = Vec::new();

        for (model_name, url, context_length) in &models {
            if let Some(existing) = existing_cache.get(url) {
                // Keep the declared capacity fresh on reuse too — an admin
                // PATCH that only changes context numbers (same URLs) must
                // take effect without provider recreation.
                if let Some(ctx) = context_length {
                    let ptr = Arc::as_ptr(existing) as *const () as usize;
                    let mut states = pool_load_state.write().unwrap_or_else(|e| e.into_inner());
                    states.entry(ptr).or_default().max_context_tokens = Some(*ctx);
                }
                reused.push((model_name.clone(), url.clone(), existing.clone()));
            } else {
                needs_creation.push((model_name.clone(), url.clone(), *context_length));
            }
        }
        drop(existing_cache);

        if !needs_creation.is_empty() {
            info!(
                new = needs_creation.len(),
                reused = reused.len(),
                "Creating new providers for changed/new inference URLs"
            );
        }

        // Phase 1: Create providers for new/changed URLs, probe attestation, and verify.
        // Discovery uses rotation SNI (model-proxy PR #27): fetch the healthy
        // backend count, then fan out one fresh-TCP call per backend index.
        // One cycle = full coverage. The serving provider shares the per-URL
        // `FingerprintState` with discovery, so every pin propagates.
        let verifier = self.attestation_verifier.clone();
        let tls_roots = self.tls_roots.clone();
        let metrics_service = self.metrics_service.get().cloned();
        let metrics_sink = self.metrics_service.clone();
        let endpoint_futures: Vec<_> = needs_creation
            .iter()
            .map(|(model_name, url, context_length)| {
                let model_name = model_name.clone();
                let url = url.clone();
                let context_length = *context_length;
                let api_key = api_key.clone();
                let verifier = verifier.clone();
                let tls_roots = tls_roots.clone();
                let pool_load_state = pool_load_state.clone();
                let metrics_service = metrics_service.clone();
                let metrics_sink = metrics_sink.clone();
                async move {
                    let state =
                        Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));

                    let outcome = Self::discover_model(
                        &url,
                        &model_name,
                        state.clone(),
                        &tls_roots,
                        &verifier,
                        metrics_service.as_deref(),
                    )
                    .await;
                    record_backend_key_divergence(
                        metrics_service.as_deref(),
                        &model_name,
                        &outcome,
                    );

                    // Serving provider with inline backend verification.
                    // Bucket clients are created lazily: on first use, the verifier
                    // connects to a backend, verifies attestation, and pins the
                    // fingerprint. This eliminates failures from undiscovered backends.
                    let backend_verifier = Arc::new(PoolBackendVerifier {
                        api_key: api_key.clone(),
                        model_name: model_name.clone(),
                        tls_roots: tls_roots.clone(),
                        attestation_verifier: verifier.clone(),
                        fingerprint_state: state.clone(),
                        metrics_service: metrics_sink,
                    });
                    let serving_provider =
                        Arc::new(nearai::Provider::new_with_verifier(
                            nearai::Config::new(url.clone(), api_key.clone(), None),
                            state.clone(),
                            backend_verifier,
                        ));

                    // Seed the provider's backend_count cache so traffic-time
                    // rotation-SNI fallback knows how many indices to iterate
                    // on the first 5xx — without this, the very first 5xx
                    // before any refresh cycle would skip rotation entirely.
                    serving_provider.set_backend_count(outcome.backend_count);
                    serving_provider.set_backend_keys(outcome.key_index_map());
                    serving_provider.set_known_backend_keys(outcome.homogeneous_pubkeys());

                    // Store the configured context length so latency routing can
                    // filter out providers that can't serve oversized requests.
                    if let Some(ctx_tokens) = context_length {
                        let ptr = Arc::as_ptr(&serving_provider) as *const () as usize;
                        let mut states = pool_load_state
                            .write()
                            .unwrap_or_else(|e| e.into_inner());
                        states.entry(ptr).or_default().max_context_tokens =
                            Some(ctx_tokens);
                    }

                    if outcome.total_pinned == 0 {
                        // Fail closed: reject all TLS until a future refresh's
                        // cumulative discovery pins at least one fingerprint.
                        serving_provider.block_connections();
                        warn!(
                            model = %model_name,
                            url = %url,
                            successful_calls = outcome.successful_calls,
                            failed_calls = outcome.failed_calls,
                            verify_failures = outcome.verify_failures,
                            failure_reason_count = outcome.failure_reasons.len(),
                            "No TLS fingerprints pinned during initial discovery — provider will reject connections until attestation succeeds"
                        );
                    } else {
                        info!(
                            model = %model_name,
                            url = %url,
                            backend_count = outcome.backend_count,
                            successful_calls = outcome.successful_calls,
                            failed_calls = outcome.failed_calls,
                            verify_failures = outcome.verify_failures,
                            new_fingerprints = outcome.new_fingerprints,
                            total_pinned = outcome.total_pinned,
                            replaced_state = outcome.replaced_state,
                            distinct_keys = outcome.distinct_pubkeys().len(),
                            distinct_identities = outcome.distinct_identities().len(),
                            divergent_algo_count = outcome.divergent_algos().len(),
                            observed_fingerprint_count = outcome.observed_fingerprints.len(),
                            failure_reason_count = outcome.failure_reasons.len(),
                            "Initial attestation discovery complete"
                        );
                        // Pre-warm all bucket clients in the background so the
                        // inline verification cost is paid at startup rather than
                        // on the first request to each bucket.
                        serving_provider.clone().pre_warm();
                    }

                    let serving_trait =
                        serving_provider.clone() as Arc<InferenceProviderTrait>;
                    let pub_keys: Vec<(String, Arc<InferenceProviderTrait>)> = outcome
                        .distinct_pubkeys()
                        .into_iter()
                        .map(|pk| (pk, serving_trait.clone()))
                        .collect();

                    (
                        model_name,
                        url,
                        serving_trait,
                        pub_keys,
                        outcome.total_pinned as u32,
                        state,
                    )
                }
            })
            .collect();

        use futures::stream::{self, StreamExt};
        let new_results: Vec<_> = stream::iter(endpoint_futures)
            .buffer_unordered(20)
            .collect()
            .await;

        // Phase 2: Merge reused and new providers, update mappings.
        let mut model_providers: HashMap<String, Vec<Arc<InferenceProviderTrait>>> = HashMap::new();
        let mut pub_key_updates: Vec<(String, Arc<InferenceProviderTrait>)> = Vec::new();
        let mut new_url_cache: HashMap<String, Arc<InferenceProviderTrait>> = HashMap::new();

        // Reused providers (URL unchanged — keep warm TLS connections).
        //
        // For providers whose per-URL `FingerprintState` is tracked (normal prod
        // case), run a small cumulative-discovery pass: N fresh attestation calls
        // with their own reqwest clients, hitting (hopefully) different L4 backends.
        // This accumulates verified TLS fingerprints over time into the shared
        // `FingerprintState`, and harvests signing pubkeys from any responses. A
        // single initial discovery only sees the backend(s) the first few TCP
        // connections happen to hash to; subsequent cycles cover the rest. Once a
        // backend's fingerprint is pinned it stays pinned for the life of the
        // provider (Pinned state only grows).
        //
        // Cumulative discovery also serves as PR #537's self-heal: if a provider
        // has no pubkey mapping (lost during a failed initial fetch), the pubkeys
        // harvested here backfill the mapping. If discovery turns up nothing at
        // all AND the mapping is still missing, evict the URL so it's recreated
        // from a fresh Bootstrap state next cycle.
        //
        // For reused providers WITHOUT tracked fingerprint state (e.g., mock
        // providers injected directly into the cache by tests), fall back to the
        // legacy per-algo refetch path which works against the trait object.
        {
            // Snapshot `pubkey_to_providers` as an immutable set of `(pubkey,
            // provider_ptr)` pairs. Using pairs (not just pointers) is key:
            // a provider can be registered for one algo (ECDSA) but missing
            // the other (Ed25519) — we want to backfill the missing algo's
            // pubkey without skipping just because *some* mapping exists.
            //
            // Kept immutable during the classify loop. A previous revision
            // used `known_ptrs.insert(ptr)` to deduplicate, which mutated the
            // set as we iterated; when two models shared one provider the
            // second iteration wrongly saw "already mapped" because the first
            // iteration had just inserted. Dedup of per-provider work is now
            // tracked separately in `processed_ptrs` below.
            let (mapped_ptrs, existing_pubkey_entries): (HashSet<usize>, HashSet<(String, usize)>) = {
                let mappings = self.provider_mappings.read().await;
                let ptrs = mappings
                    .pubkey_to_providers
                    .values()
                    .flatten()
                    .map(|p| Arc::as_ptr(p) as *const () as usize)
                    .collect();
                let pairs = mappings
                    .pubkey_to_providers
                    .iter()
                    .flat_map(|(pk, providers)| {
                        let pk = pk.clone();
                        providers
                            .iter()
                            .map(move |p| (pk.clone(), Arc::as_ptr(p) as *const () as usize))
                    })
                    .collect();
                (ptrs, pairs)
            };

            // Snapshot tracked fingerprint states — releasing the lock before
            // we await so we don't block other refresh operations.
            let tracked_states: HashMap<String, Arc<std::sync::RwLock<FingerprintState>>> = {
                let map = self.inference_url_fingerprint_states.read().await;
                map.clone()
            };

            // Classify each reused provider and build parallel work queues.
            // Running the per-provider discovery/refetch calls concurrently
            // keeps refresh latency bounded regardless of pool size — with
            // dozens of models, a sequential loop could add minutes per
            // cycle and starve the background refresh task.
            #[derive(Debug)]
            enum ReusedClassification {
                /// Blocked state — short-circuit, no network call, evict.
                EvictBlocked,
                /// Cumulative discovery with the tracked fingerprint_state.
                Discover(Arc<std::sync::RwLock<FingerprintState>>),
                /// Legacy refetch — no tracked fingerprint_state but provider
                /// has no pubkey mapping either. Falls back to the per-algo
                /// refetch path against the trait object (preserves the old
                /// behavior for test-injected MockProviders).
                LegacyRefetch,
                /// No action — provider is healthy; nothing to do this cycle.
                Skip,
            }

            use futures::FutureExt;

            type DiscoveryTask = futures::future::BoxFuture<
                'static,
                (
                    String,
                    String,
                    Arc<InferenceProviderTrait>,
                    u64,
                    DiscoveryOutcome,
                ),
            >;
            type LegacyTask = futures::future::BoxFuture<
                'static,
                (String, String, Vec<(String, Arc<InferenceProviderTrait>)>),
            >;

            let mut urls_to_evict: Vec<String> = Vec::new();
            let mut evicted_models: Vec<String> = Vec::new();
            let mut evicted_provider_ptrs: HashSet<usize> = HashSet::new();
            let mut discovery_tasks: Vec<DiscoveryTask> = Vec::new();
            let mut legacy_tasks: Vec<LegacyTask> = Vec::new();

            // `processed_ptrs` is only used to deduplicate work per provider
            // (the same Arc can back multiple models). Membership lookups
            // against `mapped_ptrs` use the immutable snapshot above.
            let mut processed_ptrs: HashSet<usize> = HashSet::new();

            for (model_name, url, provider) in &reused {
                let ptr = Arc::as_ptr(provider) as *const () as usize;
                let already_processed = !processed_ptrs.insert(ptr);
                if already_processed {
                    // Same provider already classified under another model in
                    // this loop — skip to avoid enqueuing duplicate work.
                    continue;
                }
                let provider_has_any_pubkey_mapping = mapped_ptrs.contains(&ptr);

                let classification = match tracked_states.get(url) {
                    Some(state) => {
                        let is_blocked = matches!(
                            *state.read().unwrap_or_else(|e| e.into_inner()),
                            FingerprintState::Blocked
                        );
                        if is_blocked {
                            ReusedClassification::EvictBlocked
                        } else {
                            // Always run cumulative discovery for tracked
                            // providers: accumulates fingerprints and merges
                            // any missing-algo pubkeys below. The old
                            // "only-if-missing" gate let partial pubkey
                            // mappings (e.g. ECDSA registered, Ed25519
                            // missing) persist forever.
                            ReusedClassification::Discover(state.clone())
                        }
                    }
                    None => {
                        if !provider_has_any_pubkey_mapping {
                            ReusedClassification::LegacyRefetch
                        } else {
                            ReusedClassification::Skip
                        }
                    }
                };

                match classification {
                    ReusedClassification::EvictBlocked => {
                        warn!(
                            model = %model_name,
                            url = %url,
                            "Reused provider is in Blocked state — evicting for fresh recreation"
                        );
                        urls_to_evict.push(url.clone());
                        evicted_models.push(model_name.clone());
                        evicted_provider_ptrs.insert(ptr);
                    }
                    ReusedClassification::Discover(state) => {
                        let model_name = model_name.clone();
                        let url = url.clone();
                        let provider = provider.clone();
                        // Read before the cycle starts: a push applied
                        // meanwhile makes this cycle's push stale.
                        let generation = provider.count_generation();
                        let metrics_service = metrics_service.clone();
                        let verifier = verifier.clone();
                        let tls_roots = tls_roots.clone();
                        // No inter-model stagger: rotation routes each call
                        // to a distinct backend, so per-backend GPU evidence
                        // pressure per cycle is exactly one attestation,
                        // regardless of how many models refresh together.
                        discovery_tasks.push(
                            async move {
                                let outcome = Self::discover_model(
                                    &url,
                                    &model_name,
                                    state,
                                    &tls_roots,
                                    &verifier,
                                    metrics_service.as_deref(),
                                )
                                .await;
                                (model_name, url, provider, generation, outcome)
                            }
                            .boxed(),
                        );
                    }
                    ReusedClassification::LegacyRefetch => {
                        let model_name = model_name.clone();
                        let url = url.clone();
                        let provider = provider.clone();
                        legacy_tasks.push(
                            async move {
                                let (keys, _, _) =
                                    Self::fetch_signing_public_keys_for_both_algorithms(
                                        &provider,
                                        &model_name,
                                        &url,
                                    )
                                    .await;
                                (model_name, url, keys)
                            }
                            .boxed(),
                        );
                    }
                    ReusedClassification::Skip => {}
                }
            }

            use futures::stream::{self as fstream, StreamExt};

            // Run both buckets in parallel. Concurrency cap (10) is smaller
            // than the new-provider path's 20 because cumulative discovery
            // isn't critical-path and we don't want to pile on during refresh.
            //
            // Drained manually with `while let Some(x) = stream.next().await`
            // instead of `.collect::<Vec<_>>()` because the collector's HRTB
            // inference trips on tuples containing trait objects like
            // `Arc<dyn InferenceProvider + Send + Sync>` in this context.
            let drive_discovery = async {
                let mut stream = fstream::iter(discovery_tasks).buffer_unordered(10);
                let mut out = Vec::new();
                while let Some(x) = stream.next().await {
                    out.push(x);
                }
                out
            };
            let drive_legacy = async {
                let mut stream = fstream::iter(legacy_tasks).buffer_unordered(10);
                let mut out = Vec::new();
                while let Some(x) = stream.next().await {
                    out.push(x);
                }
                out
            };
            let (discovery_results, legacy_results) = tokio::join!(drive_discovery, drive_legacy);

            for (model_name, url, provider, generation, outcome) in discovery_results {
                record_backend_key_divergence(
                    self.metrics_service.get().map(Arc::as_ref),
                    &model_name,
                    &outcome,
                );
                if outcome.new_fingerprints > 0 || outcome.replaced_state {
                    info!(
                        model = %model_name,
                        url = %url,
                        backend_count = outcome.backend_count,
                        new_fingerprints = outcome.new_fingerprints,
                        total_pinned = outcome.total_pinned,
                        verify_failures = outcome.verify_failures,
                        replaced_state = outcome.replaced_state,
                        observed_fingerprint_count = outcome.observed_fingerprints.len(),
                        failure_reason_count = outcome.failure_reasons.len(),
                        "Cumulative discovery expanded pinned backend set"
                    );
                } else {
                    info!(
                        model = %model_name,
                        url = %url,
                        backend_count = outcome.backend_count,
                        successful_calls = outcome.successful_calls,
                        failed_calls = outcome.failed_calls,
                        verify_failures = outcome.verify_failures,
                        total_pinned = outcome.total_pinned,
                        replaced_state = outcome.replaced_state,
                        observed_fingerprint_count = outcome.observed_fingerprints.len(),
                        failure_reason_count = outcome.failure_reasons.len(),
                        "Cumulative discovery cycle (no new fingerprints)"
                    );
                }

                // Refresh the provider's backend_count cache so the
                // rotation-SNI traffic fallback uses the latest known healthy
                // count. A `count_zero` cycle yields 0 — that's still a
                // useful update because it disables rotation fallback for
                // this provider until the next cycle proves at least one
                // backend healthy again.
                //
                // Applied as one versioned push: if another push landed after
                // this cycle began, it is newer, so this one is discarded.
                let applied = provider.apply_discovery(inference_providers::DiscoveryPush {
                    generation,
                    count: outcome.backend_count,
                    keys: outcome.key_index_map(),
                    known_keys: outcome.homogeneous_pubkeys(),
                    complete: outcome.replaced_state,
                });
                if !applied {
                    info!(
                        model = %model_name,
                        backend_count = outcome.backend_count,
                        "Discovery push older than an applied one; discarded"
                    );
                }

                let ptr = Arc::as_ptr(&provider) as *const () as usize;
                let provider_has_any_pubkey_mapping = mapped_ptrs.contains(&ptr);

                // Merge any pubkeys we harvested. Dedup by (pubkey, provider)
                // pair so we don't accumulate duplicates when an algo's
                // mapping already exists but another algo was missing.
                let mut backfilled = 0usize;
                for pk in outcome.distinct_pubkeys() {
                    if !existing_pubkey_entries.contains(&(pk.clone(), ptr)) {
                        backfilled += 1;
                        pub_key_updates.push((pk, provider.clone()));
                    }
                }
                if backfilled > 0 {
                    info!(
                        model = %model_name,
                        url = %url,
                        backfilled_pubkeys = backfilled,
                        "Added signing keys for reused provider via cumulative discovery"
                    );
                }

                // Evict only when the provider has no mapping AT ALL and this
                // round produced none either — a complete failure. Providers
                // with partial mappings keep serving while we retry other
                // algos on the next cycle.
                if backfilled == 0 && !provider_has_any_pubkey_mapping && outcome.total_pinned == 0
                {
                    warn!(
                        model = %model_name,
                        url = %url,
                        successful_calls = outcome.successful_calls,
                        failed_calls = outcome.failed_calls,
                        "Reused provider has no pubkey mapping and cumulative discovery found nothing — evicting for fresh recreation"
                    );
                    urls_to_evict.push(url);
                    evicted_models.push(model_name);
                    evicted_provider_ptrs.insert(ptr);
                }
            }

            for (model_name, url, keys) in legacy_results {
                if keys.is_empty() {
                    warn!(
                        model = %model_name,
                        url = %url,
                        "Legacy refetch failed — evicting from cache for fresh recreation"
                    );
                    // Find the provider Arc for this model so we can prune its
                    // pubkey mappings at eviction time.
                    if let Some((_, _, provider)) =
                        reused.iter().find(|(_, u, _)| u == &url).cloned()
                    {
                        evicted_provider_ptrs.insert(Arc::as_ptr(&provider) as *const () as usize);
                    }
                    urls_to_evict.push(url);
                    evicted_models.push(model_name);
                } else {
                    info!(
                        model = %model_name,
                        pub_keys = keys.len(),
                        "Legacy refetch recovered signing keys"
                    );
                    pub_key_updates.extend(keys);
                }
            }

            if !urls_to_evict.is_empty() {
                let evict_set: HashSet<&str> = urls_to_evict.iter().map(|u| u.as_str()).collect();
                reused.retain(|(_, url, _)| !evict_set.contains(url.as_str()));

                {
                    // Never evict a pinned (out-of-band, attested) model — a DB
                    // inference-url model sharing its name (e.g. a Blocked
                    // fingerprint) must not remove the pinned provider, which the
                    // insert guards would then refuse to restore. Mirrors the
                    // guards on the insert paths and remove_stale_providers.
                    let pinned = self
                        .pinned_models
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone();
                    let mut mappings = self.provider_mappings.write().await;
                    for model in &evicted_models {
                        if pinned.contains(model) {
                            warn!(model = %model, "Skipping eviction of a pinned (attested) provider");
                            continue;
                        }
                        mappings.model_to_providers.remove(model);
                    }
                    // Prune pubkey_to_providers of entries pointing at the
                    // evicted provider Arcs. Otherwise evicted providers stay
                    // alive via their pubkey mapping (keeping their reqwest
                    // clients and, via mapped_ptrs on future refreshes, being
                    // incorrectly classified as "mapped").
                    if !evicted_provider_ptrs.is_empty() {
                        mappings.pubkey_to_providers.retain(|_, providers| {
                            providers.retain(|p| {
                                !evicted_provider_ptrs
                                    .contains(&(Arc::as_ptr(p) as *const () as usize))
                            });
                            !providers.is_empty()
                        });
                    }
                }
                {
                    let mut cache = self.inference_url_providers.write().await;
                    for url in &urls_to_evict {
                        cache.remove(url);
                    }
                }
                {
                    let mut states = self.inference_url_fingerprint_states.write().await;
                    for url in &urls_to_evict {
                        states.remove(url);
                    }
                }
                info!(
                    count = urls_to_evict.len(),
                    "Evicted blocked/dead providers from cache — will recreate next refresh"
                );
            }
        }

        for (model_name, url, provider) in &reused {
            model_providers
                .entry(model_name.clone())
                .or_default()
                .push(provider.clone());
            new_url_cache.insert(url.clone(), provider.clone());
        }

        // Newly created providers
        let mut new_fingerprint_states: HashMap<String, Arc<std::sync::RwLock<FingerprintState>>> =
            HashMap::new();
        for (model_name, url, provider, pub_keys, pinned_count, state) in &new_results {
            info!(
                model = %model_name,
                url = %url,
                pub_keys = pub_keys.len(),
                pinned_fingerprints = pinned_count,
                "Registered inference_url model"
            );
            model_providers
                .entry(model_name.clone())
                .or_default()
                .push(provider.clone());
            pub_key_updates.extend(pub_keys.iter().cloned());
            new_url_cache.insert(url.clone(), provider.clone());
            new_fingerprint_states.insert(url.clone(), state.clone());
        }

        // In partial mode (admin PATCH), identify stale URL-cache entries for models
        // whose `inference_url` is changing.  Two cases arise:
        //
        // 1. Non-pinned models: the admin route calls `unregister_provider` before
        //    this function, which already evicts the old URL entries from both caches
        //    (see the cleanup added to `unregister_provider`).  No further action
        //    needed here for that case.
        //
        // 2. Pinned models: the admin route skips `unregister_provider` for pinned
        //    models (a model with a Chutes fallback, for example).  For those models
        //    the old NEAR provider is still in `model_to_providers` when we arrive
        //    here.  We capture the old provider pointers for models being replaced,
        //    excluding reused providers, and use them to evict the corresponding old
        //    URL entries from the caches.
        //
        // Lock ordering: we read `provider_mappings` here (before the write below),
        // drop it, then separately read `inference_url_providers` — no two locks are
        // held simultaneously.
        let stale_url_cache_entries: std::collections::HashSet<String> = if partial {
            let reused_ptrs: std::collections::HashSet<usize> = reused
                .iter()
                .map(|(_, _, p)| Arc::as_ptr(p) as *const () as usize)
                .collect();
            let new_urls: std::collections::HashSet<&str> =
                new_url_cache.keys().map(|u| u.as_str()).collect();
            let old_ptrs: std::collections::HashSet<usize> = {
                let mappings = self.provider_mappings.read().await;
                let mut ptrs = std::collections::HashSet::new();
                for model_name in model_providers.keys() {
                    if let Some(old) = mappings.model_to_providers.get(model_name) {
                        for p in old {
                            let ptr = Arc::as_ptr(p) as *const () as usize;
                            if !reused_ptrs.contains(&ptr) {
                                ptrs.insert(ptr);
                            }
                        }
                    }
                }
                ptrs
            };
            if old_ptrs.is_empty() {
                std::collections::HashSet::new()
            } else {
                let cache = self.inference_url_providers.read().await;
                cache
                    .iter()
                    .filter_map(|(url, p)| {
                        let ptr = Arc::as_ptr(p) as *const () as usize;
                        if old_ptrs.contains(&ptr) && !new_urls.contains(url.as_str()) {
                            Some(url.clone())
                        } else {
                            None
                        }
                    })
                    .collect()
            }
        } else {
            std::collections::HashSet::new()
        };

        // Atomic update: replace model providers and rebuild pubkey mappings
        {
            let mut mappings = self.provider_mappings.write().await;

            // Collect reused provider ptrs so we can exclude them from pruning.
            // Reused providers keep the same Arc, so their pubkey mappings are still valid.
            let reused_provider_ptrs: std::collections::HashSet<usize> = reused
                .iter()
                .map(|(_, _, p)| Arc::as_ptr(p) as *const () as usize)
                .collect();

            // Collect old provider ptrs for models being replaced, so we can prune pubkeys.
            // Exclude reused providers — they keep their existing pubkey mappings.
            let mut old_provider_ptrs = std::collections::HashSet::new();
            for model_name in model_providers.keys() {
                if let Some(old) = mappings.model_to_providers.get(model_name) {
                    for p in old {
                        let ptr = Arc::as_ptr(p) as *const () as usize;
                        if !reused_provider_ptrs.contains(&ptr) {
                            old_provider_ptrs.insert(ptr);
                        }
                    }
                }
            }

            // Combine the discovered (NEAR) providers with the out-of-band pinned
            // (Chutes) ones so discovery can never DROP or overwrite a pinned
            // provider — see [`Self::merge_discovered_and_pinned`]. This is the exact
            // substitution-prevention the pinning exists for.
            let pinned_providers = self
                .pinned_providers
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            for (model_name, providers) in
                Self::merge_discovered_and_pinned(model_providers, &pinned_providers)
            {
                mappings.model_to_providers.insert(model_name, providers);
            }
            if !old_provider_ptrs.is_empty() {
                mappings.pubkey_to_providers.retain(|_, providers| {
                    providers.retain(|p| {
                        !old_provider_ptrs.contains(&(Arc::as_ptr(p) as *const () as usize))
                    });
                    !providers.is_empty()
                });
                // Prune the per-provider failure counters for genuinely-replaced
                // providers. `old_provider_ptrs` OVER-approximates "replaced": a
                // pinned (Chutes) provider is collected into it on every refresh — it
                // isn't in the URL-cache `reused_provider_ptrs` set — yet it is
                // re-merged into `model_to_providers` just above, and one Arc can back
                // several models. So filter against the post-merge live pointers
                // (mirrors `prune_stale_pinned`'s shared-Arc guard): a counter is
                // dropped only when its provider is replaced AND no longer referenced.
                // Without this the prune would reset a still-served pinned fallback's
                // consecutive-failure counter every refresh, so it could never stay
                // demoted (demotion needs >=10 consecutive failures); the map is also
                // keyed by Arc pointer address, so a stale entry could let a future
                // provider at a recycled address inherit a demotion-level count.
                let live_ptrs: std::collections::HashSet<usize> = mappings
                    .model_to_providers
                    .values()
                    .flat_map(|ps| ps.iter().map(|p| Arc::as_ptr(p) as *const () as usize))
                    .collect();
                Self::prune_replaced_failure_counts(
                    &mut self
                        .provider_failure_counts
                        .write()
                        .unwrap_or_else(|e| e.into_inner()),
                    &old_provider_ptrs,
                    &live_ptrs,
                );
            }

            for (key, provider) in pub_key_updates {
                mappings
                    .pubkey_to_providers
                    .entry(key)
                    .or_default()
                    .push(provider);
            }
        }

        // Log pubkey mapping state for debugging E2EE routing issues
        let (pubkey_count, pubkey_summaries) = {
            let mappings = self.provider_mappings.read().await;
            let count = mappings.pubkey_to_providers.len();
            let summaries: Vec<String> = mappings
                .pubkey_to_providers
                .iter()
                .take(10)
                .map(|(k, v)| {
                    let prefix: String = k.chars().take(16).collect();
                    format!("{}...({}chars,{}providers)", prefix, k.len(), v.len())
                })
                .collect();
            (count, summaries)
        };
        info!(
            pubkey_mapping_count = pubkey_count,
            pubkey_summaries = ?pubkey_summaries,
            "pubkey_to_providers state after update"
        );

        // Update the URL→provider cache.
        //
        // Partial mode (admin PATCH): merge new entries into the existing map
        // so that untouched models keep their warm providers and fingerprint
        // state.  Full mode (periodic sync): replace the map entirely so that
        // URLs for models that have been removed are pruned.
        {
            let mut cache = self.inference_url_providers.write().await;
            if partial {
                // Evict stale URL entries for models whose inference_url changed.
                // Without this, the old URL key would stay warm in the cache even
                // after the model's URL was updated via a PATCH, leaking state.
                for url in &stale_url_cache_entries {
                    cache.remove(url);
                }
                // Merge: only insert/replace the URLs we just processed.
                for (url, provider) in new_url_cache {
                    cache.insert(url, provider);
                }
            } else {
                *cache = new_url_cache;
            }
        }

        // Rebuild the URL → FingerprintState map so its key set exactly
        // matches the active inference_url set:
        // - Newly-created URLs take the freshly-discovered state.
        // - Reused URLs keep their existing entries (cumulative discovery
        //   mutated the Arc in place).
        // - URLs no longer in the active set are pruned on a full sync —
        //   prevents a slow leak of stale per-URL state as models are added
        //   and removed.  On a partial sync we only insert new states and
        //   leave existing ones untouched, except stale entries for models
        //   whose URL changed are evicted to match the URL cache cleanup above.
        {
            let mut states = self.inference_url_fingerprint_states.write().await;
            if partial {
                for url in &stale_url_cache_entries {
                    states.remove(url);
                }
            }
            for (url, state) in new_fingerprint_states {
                states.insert(url, state);
            }
            if !partial {
                let active_urls = self.inference_url_providers.read().await;
                states.retain(|url, _| active_urls.contains_key(url));
            }
        }

        info!(
            total = models.len(),
            reused = reused.len(),
            created = new_results.len(),
            "Loaded inference_url models"
        );
    }

    /// Refresh inference_url models from the database.
    /// Existing entries in provider_mappings are overwritten with new providers.
    pub(super) async fn sync_inference_url_models(
        &self,
        models: Vec<(String, String, Option<u32>)>,
    ) {
        // Complete-set discovery path (periodic refresh): re-append pinned providers
        // for the discovered models (inside load_inference_url_models's merge), then
        // prune any pinned id that has LEFT discovery to pinned-only. The complete
        // name set is captured here so it works even when `models` is empty (the
        // last NEAR backend disappeared and every pinned id must drop its stale NEAR)
        // — load_inference_url_models early-returns on empty, so the prune is what
        // rebuilds those. Only the refresh calls this; the admin PATCH path calls
        // load_inference_url_models directly (partial batch, no prune).
        let complete_names: std::collections::HashSet<String> =
            models.iter().map(|(name, _, _)| name.clone()).collect();
        self.load_inference_url_models(models, false).await;
        self.prune_stale_pinned(&complete_names).await;
    }

    /// Remove models from provider_mappings that are not in `valid_model_names`.
    /// Also cleans up load_balancer_index and provider_failure_counts for removed providers.
    pub(super) async fn remove_stale_providers(
        &self,
        valid_model_names: &std::collections::HashSet<String>,
    ) {
        // Skip ids that have an actual pinned PROVIDER (e.g. a registered Chutes
        // fallback) — they're served out-of-band and aren't in the DB-backed
        // `valid_model_names`. A *reserved-only* id (in `pinned_models` for the
        // fail-closed external block, but with no provider because Chutes failed to
        // build / the key was missing) is deliberately NOT skipped: if NEAR also
        // drops it, it has no serving provider and must be removed (fail-closed 404)
        // with full cleanup rather than lingering as a dead NEAR mapping.
        let pinned: std::collections::HashSet<String> = self
            .pinned_providers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect();
        let mut mappings = self.provider_mappings.write().await;

        let stale_models: Vec<String> = mappings
            .model_to_providers
            .keys()
            .filter(|k| !valid_model_names.contains(k.as_str()) && !pinned.contains(k.as_str()))
            .cloned()
            .collect();

        if stale_models.is_empty() {
            return;
        }

        // Collect provider ptrs being removed for ancillary cleanup
        let mut removed_ptrs = std::collections::HashSet::new();
        for model_name in &stale_models {
            if let Some(providers) = mappings.model_to_providers.remove(model_name) {
                for p in &providers {
                    removed_ptrs.insert(Arc::as_ptr(p) as *const () as usize);
                }
            }
        }

        // Prune pubkey entries
        mappings.pubkey_to_providers.retain(|_, providers| {
            providers.retain(|p| !removed_ptrs.contains(&(Arc::as_ptr(p) as *const () as usize)));
            !providers.is_empty()
        });

        // Drop mappings lock before touching std::sync locks
        drop(mappings);

        // Clean up load balancer indices and failure counts
        {
            let mut lb = self
                .load_balancer_index
                .write()
                .unwrap_or_else(|e| e.into_inner());
            for model_name in &stale_models {
                lb.remove(model_name);
            }
        }
        self.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|key, _| !removed_ptrs.contains(key));
        self.provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|key, _| !removed_ptrs.contains(key));

        info!(
            removed = stale_models.len(),
            models = ?stale_models,
            "Removed stale providers not in database"
        );
    }

    /// Start a periodic background task that refreshes all providers from the database.
    ///
    /// Refreshes both inference_url models (VLlm providers) and external providers
    /// (OpenAI, Anthropic, etc.) on each tick. Removes providers for models that
    /// are no longer in the database.
    ///
    /// The first tick is skipped because providers are already loaded at startup.
    /// If `refresh_interval_secs` is 0, this is a no-op.
    pub async fn start_refresh_task(
        self: Arc<Self>,
        source: Arc<dyn ExternalModelsSource>,
        refresh_interval_secs: u64,
    ) {
        if refresh_interval_secs == 0 {
            debug!("Provider refresh disabled (interval is 0)");
            return;
        }

        let handle = tokio::spawn({
            let pool = self.clone();
            async move {
                let mut interval =
                    tokio::time::interval(tokio::time::Duration::from_secs(refresh_interval_secs));
                // Skip the first immediate tick (providers already loaded at startup)
                interval.tick().await;
                loop {
                    interval.tick().await;
                    debug!("Running periodic provider refresh");

                    let mut valid_model_names = std::collections::HashSet::new();

                    // Refresh inference_url models
                    match source.fetch_inference_url_models().await {
                        Ok(models) => {
                            for (name, _, _) in &models {
                                valid_model_names.insert(name.clone());
                            }
                            pool.sync_inference_url_models(models).await;
                        }
                        Err(e) => {
                            warn!(
                                error_message_len = e.len(),
                                "Failed to refresh inference_url models"
                            );
                            // On failure, keep all existing inference_url models
                            // (we don't know which are still valid)
                            let mappings = pool.provider_mappings.read().await;
                            valid_model_names.extend(mappings.model_to_providers.keys().cloned());
                            drop(mappings);
                        }
                    }

                    // Snapshot before the database read. If an admin PATCH
                    // reloads an external model while this read is in flight,
                    // its newer provider must win over this periodic snapshot.
                    let external_generation = pool.external_provider_reload_generation().await;
                    let external_models = match source.fetch_external_models().await {
                        Ok(models) => {
                            for (name, _) in &models {
                                valid_model_names.insert(name.clone());
                            }
                            Some(models)
                        }
                        Err(e) => {
                            warn!(
                                error_message_len = e.len(),
                                "Failed to refresh external providers"
                            );
                            // On failure, keep all existing providers
                            let mappings = pool.provider_mappings.read().await;
                            valid_model_names.extend(mappings.model_to_providers.keys().cloned());
                            drop(mappings);
                            None
                        }
                    };

                    if let Err(e) = pool
                        .apply_periodic_provider_refresh(
                            external_models,
                            &valid_model_names,
                            external_generation,
                        )
                        .await
                    {
                        warn!(
                            error_message_len = e.len(),
                            "Failed to sync external providers"
                        );
                    }

                    pool.sync_attested_3p_providers(source.as_ref()).await;
                }
            }
        });

        let mut task_handle = self.refresh_task_handle.lock().await;
        *task_handle = Some(handle);
        info!(
            "Provider refresh task started with interval: {} seconds",
            refresh_interval_secs
        );
    }
}
