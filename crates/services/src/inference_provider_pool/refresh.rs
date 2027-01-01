//! Periodic refresh and removal of stale providers.

use super::*;

impl InferenceProviderPool {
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
