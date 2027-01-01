use super::discovery::{
    apply_pin_update, collect_probe_results, probe_plan, record_backend_key_divergence,
    tee_identity, BackendProbe, DiscoveryOutcome, PinUpdate, ALGOS, PROBE_CONCURRENCY,
};
use super::failover::BudgetOperation;
use super::failover::TTFT_WARMUP_SAMPLES;
use super::provider_attribution::ServedProviderResult;
use super::verifier::{ChannelBinding, PoolBackendVerifier, PINNED_PROBE_TIMEOUT};
use super::*;
use crate::common::encryption_headers;
use inference_providers::nearai;
use inference_providers::{
    models::CompletionError, AudioTranscriptionError, AudioTranscriptionParams,
    AudioTranscriptionResponse, ImageEditError, ImageEditParams, ImageEditResponseWithBytes,
    ImageGenerationError, ImageGenerationParams, ImageGenerationResponseWithBytes, RerankError,
    RerankParams, RerankResponse,
};
use inference_providers::{ChatCompletionParams, StreamingResult};

fn provider_model(
    model_id: &str,
    context_length: Option<i32>,
    max_output_length: Option<i32>,
) -> inference_providers::ModelInfo {
    inference_providers::ModelInfo {
        id: model_id.to_string(),
        object: "model".to_string(),
        created: 0,
        owned_by: "test".to_string(),
        context_length,
        max_model_len: None,
        max_output_length,
        top_provider: None,
    }
}

struct FailingModelsProvider;

#[async_trait::async_trait]
impl inference_providers::InferenceProvider for FailingModelsProvider {
    async fn models(
        &self,
    ) -> Result<
        inference_providers::models::ModelsResponse,
        inference_providers::models::ListModelsError,
    > {
        Err(inference_providers::models::ListModelsError::FetchError(
            "test metadata failure".to_string(),
        ))
    }

    async fn chat_completion_stream(
        &self,
        _params: ChatCompletionParams,
        _request_hash: String,
    ) -> Result<StreamingResult, CompletionError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn chat_completion(
        &self,
        _params: ChatCompletionParams,
        _request_hash: String,
    ) -> Result<inference_providers::ChatCompletionResponseWithBytes, CompletionError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn text_completion_stream(
        &self,
        _params: inference_providers::CompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn image_generation(
        &self,
        _params: ImageGenerationParams,
        _request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn image_edit(
        &self,
        _params: Arc<ImageEditParams>,
        _request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn score(
        &self,
        _params: inference_providers::ScoreParams,
        _request_hash: String,
    ) -> Result<inference_providers::ScoreResponse, inference_providers::ScoreError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn rerank(&self, _params: RerankParams) -> Result<RerankResponse, RerankError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn embeddings_raw(
        &self,
        _body: bytes::Bytes,
        _extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, inference_providers::EmbeddingError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn privacy_classify_raw(
        &self,
        _body: bytes::Bytes,
        _extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, inference_providers::PrivacyClassifyError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn get_signature(
        &self,
        _chat_id: &str,
        _signing_algo: Option<String>,
    ) -> Result<inference_providers::ChatSignature, CompletionError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn get_attestation_report(
        &self,
        _model: String,
        _signing_algo: Option<String>,
        _nonce: Option<String>,
        _signing_address: Option<String>,
        _include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }

    async fn audio_transcription(
        &self,
        _params: AudioTranscriptionParams,
        _request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        panic!("FailingModelsProvider only supports models() in tests")
    }
}

#[tokio::test]
async fn max_model_metadata_by_model_takes_the_largest_limits_of_the_matching_models() {
    use inference_providers::mock::MockProvider;
    const MODEL: &str = "test/model";
    let serving =
        |models| -> Arc<InferenceProviderTrait> { Arc::new(MockProvider::with_models(models)) };
    struct Row<'a> {
        name: &'a str,
        /// The first is registered, the others pinned.
        providers: Vec<Arc<InferenceProviderTrait>>,
        context_length: i32,
        max_output_length: i32,
    }
    let rows = [
        Row {
            name: "maximum of each limit across providers",
            providers: vec![
                serving(vec![provider_model(MODEL, Some(32_768), Some(8_192))]),
                serving(vec![provider_model(MODEL, Some(65_536), Some(4_096))]),
            ],
            context_length: 65_536,
            max_output_length: 8_192,
        },
        Row {
            name: "a provider that fails to list models is skipped",
            providers: vec![
                serving(vec![provider_model(MODEL, Some(32_768), Some(4_096))]),
                Arc::new(FailingModelsProvider),
            ],
            context_length: 32_768,
            max_output_length: 4_096,
        },
        Row {
            name: "a single model under another id still counts",
            providers: vec![serving(vec![provider_model(
                "backend/internal",
                Some(65_536),
                Some(8_192),
            )])],
            context_length: 65_536,
            max_output_length: 8_192,
        },
        Row {
            name: "the exact id wins over a larger other model",
            providers: vec![serving(vec![
                provider_model("test/other", Some(131_072), Some(16_384)),
                provider_model(MODEL, Some(32_768), Some(4_096)),
            ])],
            context_length: 32_768,
            max_output_length: 4_096,
        },
    ];
    for row in rows {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let mut providers = row.providers.into_iter();
        pool.register_provider(MODEL.to_string(), providers.next().unwrap())
            .await;
        for provider in providers {
            pool.register_pinned_provider(MODEL.to_string(), provider, None)
                .await;
        }

        let metadata = pool.max_model_metadata_by_model().await;

        assert_eq!(
            metadata.get(MODEL),
            Some(&BackendModelMetadata {
                context_length: Some(row.context_length),
                max_output_length: Some(row.max_output_length),
            }),
            "{}",
            row.name
        );
    }
}

#[tokio::test]
async fn max_model_metadata_by_model_ignores_zero_and_negative_values() {
    let model_id = "test/model".to_string();
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    pool.register_provider(
        model_id.clone(),
        Arc::new(inference_providers::mock::MockProvider::with_models(vec![
            provider_model(&model_id, Some(0), Some(-1)),
        ])),
    )
    .await;

    let metadata = pool.max_model_metadata_by_model().await;

    assert!(!metadata.contains_key(&model_id));
}

#[test]
fn discovery_probe_plan_covers_every_backend_algo_pair() {
    // Given: representative single- and multi-backend fleet sizes.
    for backend_count in [1, 2, 4] {
        // When: discovery builds its probe plan.
        let plan = probe_plan(backend_count);
        let actual = plan.iter().copied().collect::<HashSet<_>>();
        let expected = (0..backend_count)
            .flat_map(|index| {
                ["ecdsa", "ed25519"]
                    .into_iter()
                    .map(move |algo| (index, algo))
            })
            .collect::<HashSet<_>>();

        // Then: every pair appears exactly once.
        assert_eq!(
            actual, expected,
            "incomplete plan for {backend_count} backends"
        );
        assert_eq!(plan.len(), actual.len(), "duplicate probe pair");
    }
}

#[tokio::test]
async fn discovery_probe_collection_caps_concurrency_and_preserves_order() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Given: probe plans below, at, and above the per-model concurrency cap.
    for backend_count in [1, 2, 4, 8] {
        let expected = probe_plan(backend_count);
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let futures = expected
            .iter()
            .copied()
            .map(|pair| {
                let in_flight = Arc::clone(&in_flight);
                let peak = Arc::clone(&peak);
                async move {
                    let active = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(active, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    pair
                }
            })
            .collect();

        // When: discovery collects the plan through its production seam.
        let actual = collect_probe_results(futures).await;

        // Then: every result stays in launch order and no more than eight run at once.
        assert_eq!(actual, expected);
        assert_eq!(
            peak.load(Ordering::SeqCst),
            actual.len().min(PROBE_CONCURRENCY)
        );
    }
}

fn backend_probe(
    index: usize,
    algo: &str,
    pubkey: &str,
    identity: Option<(&str, &str)>,
) -> BackendProbe {
    BackendProbe {
        index,
        algo: algo.to_string(),
        pubkey: pubkey.to_string(),
        identity: identity.map(|(root_id, app_id)| (root_id.to_string(), app_id.to_string())),
    }
}

fn discovery_outcome_with_probes(
    backend_count: usize,
    backend_probes: Vec<BackendProbe>,
) -> DiscoveryOutcome {
    DiscoveryOutcome {
        backend_count,
        successful_calls: backend_probes.len(),
        failed_calls: 0,
        new_fingerprints: 0,
        total_pinned: backend_count,
        backend_probes,
        observed_fingerprints: Vec::new(),
        failure_reasons: Vec::new(),
        verify_failures: 0,
        replaced_state: false,
    }
}

#[test]
fn partial_probe_coverage_on_a_homogeneous_fleet_does_not_restrict() {
    // Given: some probes failed, leaving only one observed algo per index,
    // while every successful response carries the same TEE identity.
    let identity = Some(("root-a", "app-a"));
    let outcome = discovery_outcome_with_probes(
        4,
        vec![
            backend_probe(0, "ecdsa", "key-a", identity),
            backend_probe(1, "ed25519", "key-b", identity),
            backend_probe(2, "ecdsa", "key-a", identity),
            backend_probe(3, "ed25519", "key-b", identity),
        ],
    );

    // When: key groups and divergence are derived.
    let key_index_map = outcome.key_index_map();

    // Then: homogeneous identity is the explicit unrestricted signal. In
    // particular, ecdsa key-a must not be restricted to observed {0, 2}.
    assert_eq!(key_index_map, HashMap::new());
    assert!(!key_index_map.contains_key("key-a"));
    assert!(outcome.divergent_algos().is_empty());
}

#[test]
fn divergent_keys_restrict_when_one_identity_is_unknown() {
    // Given: one ecdsa probe has a parsed identity while the other reports
    // a distinct key but no parseable identity.
    let outcome = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "key-b", None),
        ],
    );

    // When.
    let key_index_map = outcome.key_index_map();

    // Then: key divergence activates affinity even though identity parsing
    // did not succeed for every probe.
    assert!(!key_index_map.is_empty());
    assert_eq!(key_index_map.get("key-a"), Some(&vec![0]));
    assert_eq!(key_index_map.get("key-b"), Some(&vec![1]));
}

#[test]
fn homogeneous_keys_with_unknown_identities_do_not_restrict_the_fleet() {
    // Given: some probes have no parseable identity, but each algorithm
    // still reports only one distinct key.
    let outcome = discovery_outcome_with_probes(
        3,
        vec![
            backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "key-a", None),
            backend_probe(2, "ed25519", "key-b", None),
        ],
    );

    // When.
    let key_index_map = outcome.key_index_map();

    // Then: unknown identity alone never enables affinity restrictions.
    assert!(outcome.divergent_algos().is_empty());
    assert!(key_index_map.is_empty());
}

#[test]
fn mixed_roots_group_every_algo_by_tee_identity() {
    // Given: two roots each answer one ecdsa and one ed25519 probe.
    let outcome = discovery_outcome_with_probes(
        4,
        vec![
            backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "key-b", Some(("root-2", "app"))),
            backend_probe(2, "ed25519", "key-c", Some(("root-1", "app"))),
            backend_probe(3, "ed25519", "key-d", Some(("root-2", "app"))),
        ],
    );

    // When.
    let key_index_map = outcome.key_index_map();

    // Then: unprobed algo/index pairs are filled from identity, not from
    // whichever indices happened to serve each algorithm.
    assert_eq!(key_index_map.get("key-a"), Some(&vec![0, 2]));
    assert_eq!(key_index_map.get("key-b"), Some(&vec![1, 3]));
    assert_eq!(key_index_map.get("key-c"), Some(&vec![0, 2]));
    assert_eq!(key_index_map.get("key-d"), Some(&vec![1, 3]));
    assert_eq!(
        outcome.divergent_algos(),
        vec!["ecdsa".to_string(), "ed25519".to_string()]
    );
}

#[test]
fn mixed_root_two_backends_registers_all_four_keys() {
    // Given: each of two backend indices is under a different KMS root.
    let probes = probe_plan(2)
        .into_iter()
        .map(|(index, algo)| {
            let (pubkey, identity) = match (index, algo) {
                (0, "ecdsa") => ("root-a-ecdsa", ("root-a", "app")),
                (0, "ed25519") => ("root-a-ed25519", ("root-a", "app")),
                (1, "ecdsa") => ("root-b-ecdsa", ("root-b", "app")),
                (1, "ed25519") => ("root-b-ed25519", ("root-b", "app")),
                _ => unreachable!("probe plan returned an unsupported pair"),
            };
            backend_probe(index, algo, pubkey, Some(identity))
        })
        .collect();
    let outcome = discovery_outcome_with_probes(2, probes);

    // When: discovery produces registration keys and affinity groups.
    let distinct_pubkeys = outcome.distinct_pubkeys();
    let key_index_map = outcome.key_index_map();

    // Then: no root/algo key can miss pubkey_to_providers registration.
    assert_eq!(
        distinct_pubkeys,
        vec![
            "root-a-ecdsa".to_string(),
            "root-a-ed25519".to_string(),
            "root-b-ecdsa".to_string(),
            "root-b-ed25519".to_string(),
        ]
    );
    assert!(distinct_pubkeys
        .iter()
        .all(|pubkey| key_index_map.contains_key(pubkey)));
}

#[test]
fn backend_key_divergence_emits_one_event_per_divergent_algo() {
    use crate::metrics::capturing::{CapturingMetricsService, MetricValue};

    // Given: one algorithm has two distinct KMS-root-derived keys.
    let outcome = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "key-a", Some(("root-a", "app"))),
            backend_probe(1, "ecdsa", "key-b", Some(("root-b", "app"))),
        ],
    );
    let metrics = CapturingMetricsService::new();

    // When: divergence telemetry is recorded.
    record_backend_key_divergence(Some(&metrics), "test/model", &outcome);

    // Then: one event is emitted and the distinct-key level stays log-only.
    let recorded = metrics.get_metrics();
    assert_eq!(recorded.len(), 1);
    assert!(matches!(recorded[0].value, MetricValue::Count(1)));
    assert!(
        !matches!(recorded[0].value, MetricValue::Count(2)),
        "distinct_keys must not be encoded as the counter value"
    );
    assert_eq!(
        recorded[0].tags,
        vec!["model:test/model".to_string(), "algo:ecdsa".to_string()]
    );
    assert!(
        recorded[0]
            .tags
            .iter()
            .all(|tag| !tag.starts_with("distinct_keys:")),
        "distinct_keys must not be encoded as a metric tag"
    );
}

#[test]
fn unknown_identity_never_excludes_an_index_from_any_key_group() {
    // Given: index 2 has an older report with no usable TEE identity.
    let outcome = discovery_outcome_with_probes(
        3,
        vec![
            backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "key-b", Some(("root-2", "app"))),
            backend_probe(2, "ed25519", "key-c", None),
        ],
    );

    // When.
    let key_index_map = outcome.key_index_map();

    // Then: unknown identity fails open for every group.
    assert!(key_index_map.values().all(|indices| indices.contains(&2)));
}

#[test]
fn distinct_pubkeys_keeps_divergent_keys_for_one_algo() {
    // Given: the same algo returns a different key under each root.
    let outcome = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "key-b", Some(("root-2", "app"))),
        ],
    );

    // When / Then: neither key is collapsed by first-write-wins behavior.
    assert_eq!(
        outcome.distinct_pubkeys(),
        vec!["key-a".to_string(), "key-b".to_string()]
    );
}

#[test]
fn key_index_map_normalizes_keys_without_changing_probe_pubkeys() {
    // Given: each KMS root returns the same key with different casing.
    let outcome = discovery_outcome_with_probes(
        4,
        vec![
            backend_probe(0, "ecdsa", "AbCd", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "EfGh", Some(("root-2", "app"))),
            backend_probe(2, "ecdsa", "aBcD", Some(("root-1", "app"))),
            backend_probe(3, "ecdsa", "eFgH", Some(("root-2", "app"))),
        ],
    );

    // When: raw registration keys and fleet-local index groups are derived.
    let distinct_pubkeys = outcome.distinct_pubkeys();
    let key_index_map = outcome.key_index_map();

    // Then: registration preserves exactly what clients pin, while fleet
    // affinity normalizes and groups equivalent keys case-insensitively.
    assert_eq!(
        distinct_pubkeys,
        vec![
            "AbCd".to_string(),
            "EfGh".to_string(),
            "aBcD".to_string(),
            "eFgH".to_string(),
        ]
    );
    assert_eq!(key_index_map.get("abcd"), Some(&vec![0, 2]));
    assert_eq!(key_index_map.get("efgh"), Some(&vec![1, 3]));
    assert_eq!(key_index_map.len(), 2);
}

#[test]
fn homogeneous_pubkeys_requires_complete_discovery_and_no_divergence() {
    let identity = Some(("root-1", "app"));

    // Incomplete discovery (e.g. only one root probed on a multi-replica
    // fleet): homogeneous_pubkeys MUST stay empty so strict v4 fails closed.
    let incomplete = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "0xAbCd", identity),
            backend_probe(0, "ed25519", "EfGh", identity),
        ],
    );
    assert!(incomplete.key_index_map().is_empty());
    assert!(incomplete.homogeneous_pubkeys().is_empty());

    // Even if replaced_state is true (e.g. backend 1's fingerprint verified
    // while its TLS channel binding mismatched so backend_probe() dropped
    // its signing key), missing per-backend probe coverage MUST stay empty.
    let mut channel_binding_gap = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "0xAbCd", identity),
            backend_probe(0, "ed25519", "EfGh", identity),
        ],
    );
    channel_binding_gap.replaced_state = true;
    assert!(channel_binding_gap.key_index_map().is_empty());
    assert!(channel_binding_gap.homogeneous_pubkeys().is_empty());

    // Missing one algorithm on a backend also fails closed even with replaced_state = true.
    let mut missing_algo = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "0xAbCd", identity),
            backend_probe(0, "ed25519", "EfGh", identity),
            backend_probe(1, "ecdsa", "0xabcd", identity),
        ],
    );
    missing_algo.replaced_state = true;
    assert!(missing_algo.key_index_map().is_empty());
    assert!(missing_algo.homogeneous_pubkeys().is_empty());

    // Complete homogeneous discovery: key_index_map stays empty while
    // homogeneous_pubkeys carries every lowercased verified signing key.
    let mut complete = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "0xAbCd", identity),
            backend_probe(0, "ed25519", "EfGh", identity),
            backend_probe(1, "ecdsa", "0xabcd", identity),
            backend_probe(1, "ed25519", "efgh", identity),
        ],
    );
    complete.replaced_state = true;
    assert!(complete.key_index_map().is_empty());
    assert_eq!(
        complete.homogeneous_pubkeys(),
        HashSet::from(["0xabcd".to_string(), "efgh".to_string()])
    );

    // Complete divergent discovery: key_index_map is populated and
    // homogeneous_pubkeys stays empty.
    let mut divergent = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "key-a", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "key-b", Some(("root-2", "app"))),
        ],
    );
    divergent.replaced_state = true;
    assert!(!divergent.key_index_map().is_empty());
    assert!(divergent.homogeneous_pubkeys().is_empty());
}

#[test]
fn homogeneous_pubkeys_cover_backends_sharing_certificates() {
    // 5 backends (3 certificates) serve one key per algorithm.
    let identity = Some(("root-1", "app"));
    let probes = (0..5)
        .flat_map(|i| {
            [
                backend_probe(i, "ecdsa", "0xabcd", identity),
                backend_probe(i, "ed25519", "efgh", identity),
            ]
        })
        .collect();
    let mut outcome = discovery_outcome_with_probes(5, probes);
    let (update, _) = run_pin_update(None, &["a", "b", "c"], 10, 5, 0, 0);
    outcome.replaced_state = update.replaced;
    assert_eq!(
        outcome.homogeneous_pubkeys(),
        HashSet::from(["0xabcd".to_string(), "efgh".to_string()])
    );
}

#[test]
fn case_variant_pubkeys_do_not_diverge() {
    // Given: one algorithm returns the same key in different ASCII cases
    // from backends with the same TEE identity.
    let outcome = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "AbCd", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "abcd", Some(("root-1", "app"))),
        ],
    );

    // When: diagnostic divergence and key count are derived.
    let divergent_algos = outcome.divergent_algos();
    let distinct_key_count = outcome.distinct_key_count_for_algo("ecdsa");

    // Then: key casing alone does not report a divergent fleet.
    assert!(divergent_algos.is_empty());
    assert_eq!(distinct_key_count, 1);
}

#[test]
fn key_prefixes_and_count_deduplicate_case_variants_consistently() {
    // Given: one algorithm returns the same key in two cases.
    let outcome = discovery_outcome_with_probes(
        2,
        vec![
            backend_probe(0, "ecdsa", "AbCdEf0123456789", Some(("root-1", "app"))),
            backend_probe(1, "ecdsa", "aBcDeF0123456789", Some(("root-1", "app"))),
        ],
    );

    // When: diagnostic prefixes and the adjacent key count are derived.
    let key_prefixes = outcome.key_prefixes_for_algo("ecdsa");
    let distinct_key_count = outcome.distinct_key_count_for_algo("ecdsa");

    // Then: the original backend casing is retained without contradicting the count.
    assert_eq!(key_prefixes, vec!["AbCdEf0123456789".to_string()]);
    assert_eq!(key_prefixes.len(), distinct_key_count);
    assert_eq!(distinct_key_count, 1);
}

#[test]
fn tee_identity_accepts_object_and_json_string_key_provider_info() {
    // Given: current and older inference-proxy report shapes.
    let object_report = serde_json::json!({
        "info": {
            "app_id": "app-a",
            "key_provider_info": {"name": "kms", "id": "root-a"}
        }
    })
    .as_object()
    .expect("test report is an object")
    .clone();
    let string_report = serde_json::json!({
        "info": {
            "app_id": "app-b",
            "key_provider_info": "{\"name\":\"kms\",\"id\":\"root-b\"}"
        }
    })
    .as_object()
    .expect("test report is an object")
    .clone();

    // When / Then.
    assert_eq!(
        tee_identity(&object_report),
        Some(("root-a".to_string(), "app-a".to_string()))
    );
    assert_eq!(
        tee_identity(&string_report),
        Some(("root-b".to_string(), "app-b".to_string()))
    );
}

/// Helper for `apply_pin_update` tests: build a state, run the policy,
/// return the (PinUpdate, current pinned-set) pair.
fn run_pin_update(
    initial: Option<&[&str]>,
    observed: &[&str],
    verified_probes: usize,
    backend_count: usize,
    failed_calls: usize,
    verify_failures: usize,
) -> (PinUpdate, HashSet<String>) {
    let state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
    if let Some(initial) = initial {
        let mut guard = state.write().unwrap();
        for fp in initial {
            guard.add_fingerprint((*fp).to_string());
        }
    }
    let verified: HashSet<String> = observed.iter().map(|s| (*s).to_string()).collect();
    let update = apply_pin_update(
        &state,
        &verified,
        &vec![ChannelBinding::Match; verified_probes],
        backend_count,
        failed_calls,
        verify_failures,
    );
    let after = match &*state.read().unwrap() {
        FingerprintState::Pinned(s) => s.clone(),
        _ => HashSet::new(),
    };
    (update, after)
}

#[test]
fn pin_update_complete_coverage_replaces_set() {
    // Steady state: pin set already has 5 fingerprints, cycle reconfirms
    // all 5. Coverage is complete → replace (no-op replacement).
    let (update, after) = run_pin_update(
        Some(&["a", "b", "c", "d", "e"]),
        &["a", "b", "c", "d", "e"],
        10,
        5,
        0,
        0,
    );
    assert!(update.replaced);
    assert_eq!(update.total_pinned, 5);
    assert!(update.newly_pinned.is_empty());
    assert!(update.evicted.is_empty());
    assert_eq!(after.len(), 5);
}

#[test]
fn pin_update_complete_coverage_evicts_dead_backend() {
    // Backend "e" just went unhealthy → count drops to 4, cycle observes
    // 4 distinct fingerprints, full coverage → replace → "e" is gone.
    let (update, after) = run_pin_update(
        Some(&["a", "b", "c", "d", "e"]),
        &["a", "b", "c", "d"],
        8,
        4,
        0,
        0,
    );
    assert!(update.replaced);
    assert_eq!(update.total_pinned, 4);
    assert!(update.newly_pinned.is_empty());
    assert_eq!(update.evicted, vec!["e".to_string()]);
    assert!(!after.contains("e"));
    assert!(after.contains("a"));
}

/// A cycle with any failure cannot prove the backend that owns 'e' is gone, so the new
/// observations are merged instead of replacing the set.
#[test]
fn pin_update_incomplete_cycle_keeps_existing_fingerprints() {
    struct Cycle<'a> {
        name: &'a str,
        observed: &'a [&'a str],
        verified_probes: usize,
        backend_count: usize,
        failed_calls: usize,
        verify_failures: usize,
    }
    let cycles = [
        Cycle {
            name: "a backend call failed, every other probe matched",
            observed: &["a", "b", "c", "d"],
            verified_probes: 5 * ALGOS.len(),
            backend_count: 5,
            failed_calls: 1,
            verify_failures: 0,
        },
        Cycle {
            name: "a verification failed, every other probe matched",
            observed: &["a", "b", "c"],
            verified_probes: 4 * ALGOS.len(),
            backend_count: 4,
            failed_calls: 0,
            verify_failures: 1,
        },
        Cycle {
            name: "a backend call failed, probes missing",
            observed: &["a", "b", "c", "d"],
            verified_probes: 8,
            backend_count: 5,
            failed_calls: 1,
            verify_failures: 0,
        },
        Cycle {
            name: "a verification failed, probes missing",
            observed: &["a", "b", "c"],
            verified_probes: 6,
            backend_count: 4,
            failed_calls: 0,
            verify_failures: 1,
        },
    ];
    for cycle in cycles {
        let (update, after) = run_pin_update(
            Some(&["a", "b", "c", "d", "e"]),
            cycle.observed,
            cycle.verified_probes,
            cycle.backend_count,
            cycle.failed_calls,
            cycle.verify_failures,
        );
        assert!(!update.replaced, "{}", cycle.name);
        assert_eq!(update.total_pinned, 5, "{}", cycle.name);
        assert!(after.contains("e"), "{}", cycle.name);
    }
}

#[test]
fn pin_update_partial_cycle_with_new_fingerprint_grows_additively() {
    // A previously-unknown backend showed up mid-cycle (perhaps the
    // count grew). One other call failed, so coverage is partial — but
    // we still pin the new fingerprint we did verify.
    let (update, after) = run_pin_update(Some(&["a", "b"]), &["a", "b", "f"], 6, 4, 1, 0);
    assert!(!update.replaced);
    assert_eq!(update.newly_pinned, vec!["f".to_string()]);
    assert_eq!(update.total_pinned, 3);
    assert!(after.contains("f"));
}

#[test]
fn pin_update_shared_certificates_are_complete_coverage() {
    // 5 backends share 3 certificates; every one of the 10 probes
    // verified, so coverage is complete and the departed "x" is evicted.
    let (update, after) =
        run_pin_update(Some(&["a", "b", "c", "x"]), &["a", "b", "c"], 10, 5, 0, 0);
    assert!(update.replaced);
    assert_eq!(update.evicted, vec!["x".to_string()]);
    assert_eq!(after.len(), 3);
    assert!(!after.contains("x"));

    // One probe yielded no fingerprint: partial, nothing evicted.
    let (update, after) = run_pin_update(Some(&["a", "b", "c", "x"]), &["a", "b", "c"], 9, 5, 0, 0);
    assert!(!update.replaced);
    assert!(update.evicted.is_empty());
    assert!(after.contains("x"));
}

#[test]
fn pin_update_unbound_probe_blocks_replacement() {
    // Certificate renewal: the backend attests "new" but still serves
    // "old". Evicting "old" would reject its live certificate.
    for binding in [
        ChannelBinding::Mismatch,
        ChannelBinding::Unattested,
        ChannelBinding::Missing,
    ] {
        let state = Arc::new(std::sync::RwLock::new(FingerprintState::Pinned(
            HashSet::from(["old".to_string()]),
        )));
        let update = apply_pin_update(
            &state,
            &HashSet::from(["new".to_string()]),
            &[ChannelBinding::Match, binding],
            1,
            0,
            0,
        );
        assert!(!update.replaced, "{binding:?}");
        assert!(update.evicted.is_empty());
        assert_eq!(update.total_pinned, 2, "both certificates stay usable");
    }
}

#[test]
fn pin_update_zero_backend_count_is_partial() {
    // backend_count=0 means we couldn't get a count or proxy reports
    // no healthy backends — never replace.
    let (update, after) = run_pin_update(Some(&["a", "b"]), &[], 0, 0, 0, 0);
    assert!(!update.replaced);
    assert_eq!(after.len(), 2, "must not evict on zero-count cycle");
}

#[test]
fn pin_update_from_bootstrap_first_full_coverage() {
    // First-ever discovery: state starts Bootstrap, all calls succeed,
    // full coverage. Result is Pinned with exactly the observed set.
    let (update, after) = run_pin_update(None, &["a", "b", "c"], 6, 3, 0, 0);
    assert!(update.replaced);
    assert_eq!(update.newly_pinned.len(), 3);
    assert!(update.evicted.is_empty());
    assert_eq!(after.len(), 3);
}

#[test]
fn test_classify_error_kind() {
    let cases: &[(CompletionError, &str)] = &[
        (
            CompletionError::CompletionError("anything".to_string()),
            "completion_error",
        ),
        (
            CompletionError::HttpError {
                status_code: 502,
                message: String::new(),
                is_external: false,
            },
            "http_5xx",
        ),
        (
            CompletionError::HttpError {
                status_code: 429,
                message: String::new(),
                is_external: false,
            },
            "http_429",
        ),
        (
            CompletionError::HttpError {
                status_code: 408,
                message: String::new(),
                is_external: false,
            },
            "http_408",
        ),
        (
            CompletionError::HttpError {
                status_code: 404,
                message: String::new(),
                is_external: false,
            },
            "http_4xx",
        ),
        (
            CompletionError::HttpError {
                status_code: 200,
                message: String::new(),
                is_external: false,
            },
            "http_other",
        ),
        (
            CompletionError::InvalidResponse(String::new()),
            "invalid_response",
        ),
        (CompletionError::Unknown(String::new()), "unknown"),
        (
            CompletionError::NoPubKeyProvider(String::new()),
            "no_pubkey_provider",
        ),
        (
            CompletionError::Timeout {
                operation: String::new(),
                timeout_seconds: 0,
            },
            "timeout",
        ),
    ];
    for (err, want) in cases {
        assert_eq!(
            InferenceProviderPool::classify_error_kind(err),
            *want,
            "wrong kind for {err:?}"
        );
    }
}

#[test]
fn provider_error_fields_are_bounded() {
    let text = "x".repeat(37);
    let http = CompletionError::HttpError {
        status_code: 400,
        message: text.clone(),
        is_external: false,
    };
    assert_eq!(
        InferenceProviderPool::completion_error_status(&http),
        Some(400)
    );
    assert_eq!(
        InferenceProviderPool::completion_error_message_len(&http),
        37
    );

    let media = CompletionError::ClientMediaError(text);
    assert_eq!(InferenceProviderPool::completion_error_status(&media), None);
    assert_eq!(
        InferenceProviderPool::completion_error_message_len(&media),
        37
    );

    let timeout = CompletionError::Timeout {
        operation: String::new(),
        timeout_seconds: 1,
    };
    assert_eq!(
        InferenceProviderPool::completion_error_message_len(&timeout),
        0
    );

    for (status, want) in [
        (Some(401), "unauthorized"),
        (Some(403), "unauthorized"),
        (Some(429), "rate_limited"),
        (Some(503), "unavailable"),
        (Some(500), "server_error"),
        (Some(422), "client_error"),
        (Some(200), "http_other"),
        (None, "request_failed"),
    ] {
        assert_eq!(
            InferenceProviderPool::provider_error_category(status),
            want,
            "wrong category for {status:?}"
        );
    }
}

#[test]
fn test_classify_retry_decision() {
    // The "Failed to create verified client … Attestation request timed out"
    // string is what we suspect is leaking through as non-retryable on prod;
    // pin its label here so a later refactor can't silently change it.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
            "Failed to create verified client after 3 attempts: Attestation request timed out"
                .to_string()
        )),
        "non_retryable_no_keyword_match",
    );
    // "operation timed out" without "connect" → inference timeout, non-retryable.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
            "vLLM: operation timed out after 90s".to_string()
        )),
        "non_retryable_inference_timeout",
    );
    // Same string with "connect" present → retryable.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
            "error sending request: operation timed out (connect)".to_string()
        )),
        "retryable_connection_keyword",
    );
    // Plain connection-keyword match.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
            "connection reset by peer".to_string()
        )),
        "retryable_connection_keyword",
    );
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::CompletionError(
            "error decoding response body".to_string()
        )),
        "retryable_connection_keyword",
    );
    // HTTP statuses.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
            status_code: 503,
            message: String::new(),
            is_external: false,
        }),
        "retryable_http_5xx",
    );
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
            status_code: 429,
            message: String::new(),
            is_external: false,
        }),
        "retryable_http_429",
    );
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
            status_code: 408,
            message: String::new(),
            is_external: false,
        }),
        "non_retryable_http_408",
    );
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
            status_code: 404,
            message: String::new(),
            is_external: false,
        }),
        "non_retryable_http",
    );
    // Explicit timeout variant.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::Timeout {
            operation: "chat".to_string(),
            timeout_seconds: 90,
        }),
        "non_retryable_explicit_timeout",
    );
    // Other variants are explicitly non-retryable (no catch-all so a new
    // CompletionError variant fails to compile until classified here).
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::NoPubKeyProvider(
            String::new()
        )),
        "non_retryable_no_pubkey_provider",
    );
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::InvalidResponse(
            String::new()
        )),
        "non_retryable_invalid_response",
    );
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::Unknown(String::new())),
        "non_retryable_unknown",
    );

    // Upstream 5xx caused by a broken client media URL — must NOT retry
    // (would otherwise amplify load 4x on every broken URL the client sends).
    // Test fixtures use dummy URLs; the matcher only depends on the marker
    // substrings (`loading IMAGE/VIDEO data`, `cannot identify image file`,
    // `Failed to open input buffer`, aiohttp wrapper shape).

    // SGLang gemma4 image-load failure shape:
    assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading IMAGE data at index 0: Error while loading data ImageData(url='https://example.test/img.jpg'): 403 Client Error: Forbidden for url: ...".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
    // vLLM Qwen3.5-122B torchcodec video-load failure shape:
    assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading VIDEO data at index 0: Error while loading data https://example.test/vid: SingleStreamDecoder, Failed to open input buffer: Invalid data found when processing input".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
    // PIL UnidentifiedImageError (client sent base64 mp4 as image_url):
    assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading IMAGE data at index 0: Error while loading data ...: cannot identify image file <Buffer object at 0x7f1234567890>".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
    // aiohttp wrapper format: 500 wrapping a 4xx (client fetch failed):
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
            status_code: 500,
            message: "HTTP error 500: 404, message='Not Found', url='https://example.test/img'"
                .to_string(),
            is_external: false,
        }),
        "non_retryable_client_media_error",
    );
    // aiohttp wrapper format: 500 wrapping a 5xx (transient backend) — MUST
    // remain retryable. The new check requires the wrapped status to be a
    // 4xx; this guards against the regression PierreLeGuen flagged.
    assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "HTTP error 500: 503, message='Service Unavailable', url='https://example.test/backend'".to_string(),
                is_external: false,
            }),
            "retryable_http_5xx",
        );
    // 5xx WITHOUT the media-fetch markers — still retryable (real backend hiccup).
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
            status_code: 500,
            message: "engine: KV cache full, retract".to_string(),
            is_external: false,
        }),
        "retryable_http_5xx",
    );
    // Generic 5xx message that happens to contain a url=... but no
    // wrapper-shape and no media markers — still retryable.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
            status_code: 500,
            message:
                "internal: failed to dial postgres url='postgres://...' message='conn refused'"
                    .to_string(),
            is_external: false,
        }),
        "retryable_http_5xx",
    );

    // cloud-api#606: Wikimedia (and other hosts with a User-Agent policy)
    // return 400 to the inference engine's default UA. The engine collapses
    // that client-fetch 400 into a 500. This is a permanent client-input
    // fault — the same URL re-fetched with the same UA fails identically —
    // so it must be non-retryable and surface as a 4xx, not a 502.
    // aiohttp-wrapper shape wrapping a 400:
    assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "HTTP error 500: 400, message='Bad Request', url='https://upload.wikimedia.org/wikipedia/commons/x.jpg'".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
    // SGLang "loading IMAGE data ... 400 Client Error: Bad Request" shape:
    assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading IMAGE data at index 0: 400 Client Error: Bad Request for url: https://upload.wikimedia.org/wikipedia/commons/x.jpg".to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
        );
    // vLLM MediaConnector fetch-side phrasings (no aiohttp wrapper, no
    // "loading IMAGE data" prefix) — the broadened markers must catch them,
    // but ONLY when they carry an explicit upstream 4xx (PR #721 review). A
    // bare "Failed to fetch image from <url>" with no status is covered by
    // the negative cases below (stays retryable).
    for msg in [
            "Error fetching image: ClientResponseError, status=400, message='Bad Request'",
            "Failed to load image from url: 403 Client Error: Forbidden for url: https://host/x.png",
            "Internal Server Error: Failed to fetch image: 404 Client Error: Not Found for url: https://upload.wikimedia.org/x.jpg",
            // aiohttp `ClientResponseError.__str__` from raise_for_status():
            // `NNN, message='...', url='...'` (no `status=`, no `Client Error:`).
            // PR #721 review 3 (PierreLeGuen) — the Wikimedia default-UA 400 takes
            // this exact shape and must be non-retryable, not a 502.
            "Failed to fetch image: 400, message='Bad Request', url='https://upload.wikimedia.org/wikipedia/commons/x.jpg'",
            "ClientResponseError: 403, message='Forbidden', url='https://host/x.png'",
        ] {
            assert_eq!(
                InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                    status_code: 500,
                    message: msg.to_string(),
                    is_external: false,
                }),
                "non_retryable_client_media_error",
                "expected non-retryable client-media error for: {msg}",
            );
        }

    // PR #721 review (PierreLeGuen): fetch-side markers wrapping a 5xx — or
    // carrying NO determinable status — describe a transient remote-host
    // failure, NOT a permanent client-input fault. They MUST stay retryable
    // so we don't mask a backend hiccup as a 400 client-media error.
    for msg in [
            // aiohttp ClientResponseError carrying a 5xx → retry.
            "Error fetching image: ClientResponseError, status=503, message='Service Unavailable'",
            "Failed to fetch image: ClientResponseError, status=500, message='Internal Server Error'",
            // requests/urllib phrasing carrying a 5xx → retry.
            "Failed to load image from url: 502 Client Error: Bad Gateway for url: https://host/x.png",
            // Fetch marker with no determinable status → retry (can't prove 4xx).
            "Error fetching image: ClientResponseError, message='connection closed'",
            "Failed to fetch image from https://upload.wikimedia.org/x.jpg",
            // aiohttp raise_for_status() str form carrying a 5xx → retry (the
            // `NNN, message=` parser must keep these retryable). PR #721 review 3.
            "Failed to fetch image: 503, message='Service Unavailable', url='https://host/x.jpg'",
            "ClientResponseError: 502, message='Bad Gateway', url='https://host/x.png'",
            // aiohttp wrapper around a 5xx → retry (regression guard, kept here too).
            "Error fetching image: HTTP error 500: 503, message='Service Unavailable', url='https://host/x.jpg'",
            // SGLang "loading IMAGE/VIDEO data" prefix wrapping a transient 5xx →
            // retry. This is the case the 2nd #721 review (PierreLeGuen) flagged:
            // these markers were previously treated as decode-only and would
            // short-circuit a 503 into a client 400.
            "Internal server error: An exception occurred while loading IMAGE data at index 0: 503 Client Error: Service Unavailable for url: https://upload.wikimedia.org/x.jpg",
            "Internal server error: An exception occurred while loading VIDEO data at index 0: 502 Client Error: Bad Gateway for url: https://host/v.mp4",
        ] {
            assert_eq!(
                InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                    status_code: 500,
                    message: msg.to_string(),
                    is_external: false,
                }),
                "retryable_http_5xx",
                "fetch-side error without a 4xx must stay retryable: {msg}",
            );
        }
    // Positive control alongside the negatives: same ClientResponseError
    // phrasing but with an explicit 4xx → non-retryable client-media.
    for msg in [
        "Error fetching image: ClientResponseError, status=403, message='Forbidden'",
        "Error fetching video: ClientResponseError, status=404, message='Not Found'",
    ] {
        assert_eq!(
            InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
                status_code: 500,
                message: msg.to_string(),
                is_external: false,
            }),
            "non_retryable_client_media_error",
            "fetch-side error with an explicit 4xx must be client-media: {msg}",
        );
    }

    // Classification is now driven by the embedded upstream status, not by
    // the URL surviving redaction. sanitize_error_message only redacts the
    // URL/IP, so the `404` status survives and the sanitized aiohttp wrapper
    // STILL classifies as a non-retryable client-media error. This is more
    // robust than the prior URL-anchored regex: the verdict no longer depends
    // on classifying before sanitization. (The production flow still
    // classifies on the raw body — see test_client_media_error_verdict_survives_sanitize.)
    let raw_wrapped_4xx =
        "HTTP error 500: 404, message='Not Found', url='https://example.test/img'".to_string();
    let sanitized = InferenceProviderPool::sanitize_error_message(&raw_wrapped_4xx);
    assert!(
        sanitized.contains("[URL_REDACTED]"),
        "sanitize_error_message should redact URLs (got: {sanitized})"
    );
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::HttpError {
            status_code: 500,
            message: sanitized,
            is_external: false,
        }),
        "non_retryable_client_media_error",
        "embedded 404 survives sanitization, so the wrapper still classifies \
             as a non-retryable client-media error (status-driven, not URL-driven)",
    );
}

#[test]
fn test_client_media_error_verdict_survives_sanitize() {
    // The media short-circuit classifies on the RAW body, then carries the
    // verdict as a typed ClientMediaError so the status mapping doesn't have
    // to re-derive it from the sanitized message. The embedded 404 here is a
    // genuine 4xx client-media fault, so it classifies non-retryable on the
    // raw body and is carried as a typed variant regardless of redaction.
    let raw = CompletionError::HttpError {
        status_code: 500,
        message: "HTTP error 500: 404, message='Not Found', url='https://example.test/img.jpg'"
            .to_string(),
        is_external: false,
    };
    // Detected as a client-media error on the raw body.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&raw),
        "non_retryable_client_media_error",
    );
    // What the short-circuit returns: ClientMediaError(raw), sanitized.
    let carried = InferenceProviderPool::sanitize_completion_error(
        CompletionError::ClientMediaError(raw.to_string()),
        "test-model",
    );
    match carried {
        // Verdict preserved → map_provider_error maps it to 400 directly.
        CompletionError::ClientMediaError(msg) => {
            assert!(
                msg.contains("[URL_REDACTED]"),
                "URL must be redacted: {msg}"
            );
            assert!(!msg.contains("https://"), "raw URL must not survive: {msg}");
        }
        other => panic!("expected ClientMediaError to survive sanitize, got {other:?}"),
    }
    // And it still classifies non-retryable as a typed variant.
    assert_eq!(
        InferenceProviderPool::classify_retry_decision(&CompletionError::ClientMediaError(
            "x".to_string()
        )),
        "non_retryable_client_media_error",
    );
}

#[test]
fn ephemeral_dispatch_error_sanitization_preserves_recovery_codes() {
    let error = CompletionError::HttpError {
        status_code: 422,
        message: "Provider rejected https://example.test/resource".to_string(),
        is_external: false,
    };

    let sanitized = InferenceProviderPool::sanitize_completion_error(error, "test-model");

    assert!(matches!(
        sanitized,
        CompletionError::HttpError {
            status_code: 422,
            message,
            is_external: false,
        } if message.contains("[URL_REDACTED]") && !message.contains("example.test")
    ));

    for status_code in [429, 503] {
        let code = inference_providers::attested::nearai::ephemeral::EPHEMERAL_REPLICA_UNAVAILABLE;
        let error = CompletionError::HttpError {
            status_code,
            message: code.into(),
            is_external: false,
        };
        let sanitized = InferenceProviderPool::sanitize_completion_error(error, "test-model");
        assert!(
            matches!(sanitized, CompletionError::HttpError {status_code: actual, message, ..}
                if actual == status_code && message == code)
        );
    }

    let stale_code = inference_providers::attested::nearai::ephemeral::STALE_MODEL_KEY;
    let stale = CompletionError::HttpError {
        status_code: 409,
        message: stale_code.to_string(),
        is_external: false,
    };

    let sanitized = InferenceProviderPool::sanitize_completion_error(stale, "test-model");

    assert!(matches!(
        sanitized,
        CompletionError::HttpError {
            status_code: 409,
            message,
            is_external: false,
        } if message == stale_code
    ));
}

#[test]
fn sanitized_messages_replace_only_python_object_reprs() {
    let message =
        "Input <Buffer object at 0x7f1234567890>, <function <lambda> at 0x7f1234567890>, \
                       <Item  at\t0xAbC>, <label> and 0x123";
    assert_eq!(
        InferenceProviderPool::sanitize_error_message(message),
        "Input <object>, <object>, <object>, <label> and 0x123"
    );
}

#[test]
fn test_sanitize_error_message() {
    // Test URL sanitization
    let error = "Failed to perform completion: error sending request for url (http://192.168.0.1:8000/v1/chat/completions)";
    let sanitized = InferenceProviderPool::sanitize_error_message(error);
    assert!(!sanitized.contains("http://"));
    assert!(!sanitized.contains("192.168.0.1"));
    assert!(sanitized.contains("[URL_REDACTED]"));
    assert!(sanitized.contains("provider connection failed"));

    // Test IP with port sanitization
    let error = "Connection failed to 192.168.1.100:8080";
    let sanitized = InferenceProviderPool::sanitize_error_message(error);
    assert!(!sanitized.contains("192.168.1.100"));
    assert!(!sanitized.contains("8080"));
    assert!(sanitized.contains("[IP_REDACTED]"));

    // Test standalone IP sanitization
    let error = "Server at 10.0.0.1 is unreachable";
    let sanitized = InferenceProviderPool::sanitize_error_message(error);
    assert!(!sanitized.contains("10.0.0.1"));
    assert!(sanitized.contains("[IP_REDACTED]"));

    // Test HTTPS URLs
    let error = "Failed to connect to https://api.example.com/v1/endpoint";
    let sanitized = InferenceProviderPool::sanitize_error_message(error);
    assert!(!sanitized.contains("https://api.example.com"));
    assert!(sanitized.contains("[URL_REDACTED]"));

    // Test complex error message (like the one from the screenshot)
    let error = "Failed to perform completion: All 2 provider(s) failed for model 'Qwen/Qwen3-30B-A3B-Instruct-2507' during chat_completion: Provider 1: Failed to perform completion: error sending request for url (http://192.168.0.1:8000/v1/chat/completions): Provider 2: Failed to perform completion: HTTP 401 Unauthorized";
    let sanitized = InferenceProviderPool::sanitize_error_message(error);
    assert!(!sanitized.contains("http://"));
    assert!(!sanitized.contains("192.168.0.1"));
    assert!(!sanitized.contains("8000"));
    assert!(!sanitized.contains("/v1/chat/completions"));
    assert!(sanitized.contains("[URL_REDACTED]"));
    assert!(sanitized.contains("provider connection failed"));

    // Model name should still be present
    assert!(sanitized.contains("Qwen/Qwen3-30B-A3B-Instruct-2507"));

    // HTTP status should still be present (not sensitive)
    assert!(sanitized.contains("401 Unauthorized"));

    // Test that "not found" keywords are preserved for error detection
    // This is important because route handlers check for "not found" to return 404 errors
    let error_not_found = "Model 'Qwen/Qwen3-Reranker-0.6B' not found at http://192.168.0.1:8000";
    let sanitized_not_found = InferenceProviderPool::sanitize_error_message(error_not_found);
    assert!(
        sanitized_not_found.contains("not found"),
        "Keywords 'not found' must be preserved for error detection"
    );
    assert!(!sanitized_not_found.contains("http://"));
    assert!(!sanitized_not_found.contains("192.168.0.1"));

    let error_does_not_exist = "Model 'gpt-4' does not exist on the server https://api.example.com";
    let sanitized_exists = InferenceProviderPool::sanitize_error_message(error_does_not_exist);
    assert!(
        sanitized_exists.contains("does not exist"),
        "Keywords 'does not exist' must be preserved for error detection"
    );
    assert!(!sanitized_exists.contains("https://api.example.com"));
}

#[tokio::test]
async fn text_admission_failure_does_not_retry_or_change_provider_health() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    pool.register_provider(
        "admission-test".into(),
        Arc::new(inference_providers::mock::MockProvider::new()),
    )
    .await;
    let calls = std::sync::atomic::AtomicUsize::new(0);
    // An admission refusal reaches the provider once and leaves its health alone.
    for status_code in [403, 429, 503] {
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let result = pool
            .retry_with_fallback("admission-test", "chat_completion", None, |_| async {
                calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err::<(), _>(CompletionError::Admission {
                    status_code,
                    message: "local admission".into(),
                })
            })
            .await;
        assert!(
            matches!(result, Err(CompletionError::Admission { status_code: actual, .. }) if actual == status_code)
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(pool.provider_failure_counts.read().unwrap().is_empty());
    }
    pool.retry_with_fallback("admission-test", "embeddings", None, |_| async {
        calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    })
    .await
    .unwrap();
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn test_streaming_chat_id_mapping_available_immediately() {
    use futures_util::StreamExt;
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    let mock_provider = Arc::new(MockProvider::new());
    let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
    pool.register_provider(model_id.clone(), mock_provider)
        .await;

    let params = inference_providers::ChatCompletionParams {
        routing: Default::default(),
        request_priority: 0,
        model: model_id,
        messages: vec![inference_providers::ChatMessage {
            reasoning_content: None,
            role: inference_providers::MessageRole::User,
            content: Some(serde_json::Value::String("Hello".to_string())),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        max_tokens: None,
        temperature: None,
        top_p: None,
        stop: None,
        stream: Some(true),
        tools: None,
        max_completion_tokens: None,
        n: None,
        frequency_penalty: None,
        presence_penalty: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        user: None,
        seed: None,
        tool_choice: None,
        parallel_tool_calls: None,
        metadata: None,
        store: None,
        stream_options: None,
        service_tier: None,
        modalities: None,
        original_request: None,
        upstream_cache_salt: None,
        raw_body: None,
        extra: std::collections::HashMap::new(),
    };

    let mut stream = pool
        .chat_completion_stream(
            params,
            "test-request-hash".to_string(),
            ChatRoutingHints::default(),
        )
        .await
        .expect("Should create stream");

    let first_event = stream.next().await.unwrap().unwrap();
    let chat_id = match first_event.chunk {
        Some(inference_providers::StreamChunk::Chat(chunk)) => chunk.id,
        _ => panic!("Expected chat chunk"),
    };

    // Mapping must be available immediately (no race with spawn)
    assert!(pool.get_provider_by_chat_id(&chat_id).await.is_some());

    while stream.next().await.is_some() {}
    assert!(pool.get_provider_by_chat_id(&chat_id).await.is_some());
}

#[tokio::test]
async fn test_first_stream_error_is_returned_before_stream() {
    use futures::StreamExt;
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::ProviderTier;

    let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507";
    const MESSAGE: &str = "Grammar error: unsupported schema keyword";
    // (keep-alive before it, first error of the primary, error the caller gets)
    let cases = [
        (false, Some(400), Some(400)),
        (true, Some(400), Some(400)),
        // Retryable: the fallback serves instead.
        (false, Some(503), None),
        (true, Some(503), None),
        (true, None, None),
    ];

    for case @ (keepalive, error, expected) in cases {
        // Given
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let primary = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        let mut template = ResponseTemplate::new("from primary");
        if keepalive {
            template = template.with_leading_keepalive();
        }
        if let Some(status_code) = error {
            template = template.with_stream_error_after(
                0,
                CompletionError::HttpError {
                    status_code,
                    message: MESSAGE.to_string(),
                    is_external: true,
                },
            );
        }
        primary
            .when(RequestMatcher::Any)
            .respond_with(template)
            .await;
        let fallback = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        pool.provider_mappings
            .write()
            .await
            .model_to_providers
            .insert(
                model_id.to_string(),
                vec![
                    primary.clone() as Arc<InferenceProviderTrait>,
                    fallback.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        let mut params = fallback_params(model_id);
        params.stream = Some(true);

        // When
        let result = pool
            .chat_completion_stream(
                params,
                "test-request-hash".to_string(),
                ChatRoutingHints::default(),
            )
            .await;

        // Then
        match (result, expected) {
            (
                Err(CompletionError::HttpError {
                    status_code,
                    message,
                    is_external,
                }),
                Some(expected),
            ) => {
                assert_eq!(status_code, expected, "{case:?}");
                assert_eq!(message, MESSAGE, "{case:?}");
                assert!(is_external, "{case:?}");
            }
            (Ok(stream), None) => {
                let events: Vec<_> = stream.collect().await;
                let first = events[0].as_ref().expect("stream starts cleanly");
                // The keep-alive is part of the signed bytes, so it stays in front.
                assert_eq!(
                    first.raw_bytes.starts_with(b": keep-alive"),
                    error.is_none(),
                    "{case:?}"
                );
                assert_eq!(fallback.last_chat_params().await.is_some(), error.is_some());
            }
            (result, _) => panic!("{case:?}: {:?}", result.err()),
        }
        // No chat ID was promoted, so a failed attempt releases only its pending request.
        if error.is_some() {
            assert_eq!(primary.pinned_chat_ids(), vec![String::new()], "{case:?}");
            assert!(primary.unpinned_chat_ids().is_empty(), "{case:?}");
        }
    }
}

// ==================== Provider Tests ====================

/// Each backend takes its own API key. A model whose key is missing is skipped without
/// failing the others.
#[tokio::test]
async fn load_external_providers_registers_the_models_that_have_a_key() {
    let models = [
        (
            "gpt-4",
            serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"}),
        ),
        (
            "claude-3",
            serde_json::json!({"backend": "anthropic", "base_url": "https://api.anthropic.com/v1"}),
        ),
        (
            "gemini-pro",
            serde_json::json!({"backend": "gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta"}),
        ),
    ];
    struct Row<'a> {
        name: &'a str,
        openai_key: Option<&'a str>,
        anthropic_key: Option<&'a str>,
        gemini_key: Option<&'a str>,
        loaded: &'a [&'a str],
    }
    let rows = [
        Row {
            name: "every key",
            openai_key: Some("sk-test"),
            anthropic_key: Some("sk-ant-test"),
            gemini_key: Some("AIza-test"),
            loaded: &["gpt-4", "claude-3", "gemini-pro"],
        },
        Row {
            name: "openai key only",
            openai_key: Some("sk-test"),
            anthropic_key: None,
            gemini_key: None,
            loaded: &["gpt-4"],
        },
        Row {
            name: "anthropic key only",
            openai_key: None,
            anthropic_key: Some("sk-ant-test"),
            gemini_key: None,
            loaded: &["claude-3"],
        },
        Row {
            name: "gemini key only",
            openai_key: None,
            anthropic_key: None,
            gemini_key: Some("AIza-test"),
            loaded: &["gemini-pro"],
        },
    ];
    for row in rows {
        let name = row.name;
        let pool = InferenceProviderPool::new(
            None,
            ExternalProvidersConfig {
                openai_api_key: row.openai_key.map(str::to_string),
                anthropic_api_key: row.anthropic_key.map(str::to_string),
                gemini_api_key: row.gemini_key.map(str::to_string),
                timeout_seconds: 60,
                refresh_interval_secs: 0,
                ..Default::default()
            },
        );

        let result = pool
            .load_external_providers(
                models
                    .iter()
                    .map(|(model, config)| (model.to_string(), config.clone()))
                    .collect(),
            )
            .await;

        assert!(result.is_ok(), "{name}: {result:?}");
        for (model, _) in &models {
            assert_eq!(
                pool.has_provider(model).await,
                row.loaded.contains(model),
                "{name}: {model}"
            );
        }
    }
}

#[tokio::test]
async fn test_load_external_provider_missing_api_key() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    let result = pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await;

    assert!(result.is_err());
    assert!(result.unwrap_err().contains("failed to load"));
}

#[tokio::test]
async fn test_server_api_key_is_not_sent_to_another_host() {
    let pool = InferenceProviderPool::new(
        None,
        ExternalProvidersConfig {
            openai_api_key: Some("sk-test-key".to_string()),
            typesafe_api_key: Some("ts-test-key".to_string()),
            ..Default::default()
        },
    );

    for (model, config) in [
        (
            "aggregator-model",
            serde_json::json!({"backend": "openai_compatible",
                "base_url": "https://openrouter.ai/api/v1"}),
        ),
        (
            "aggregator-decisions",
            serde_json::json!({"backend": "typesafe",
                "base_url": "https://openrouter.ai/api/v1"}),
        ),
    ] {
        let result = pool
            .load_external_providers(vec![(model.to_string(), config)])
            .await;
        assert!(result.is_err(), "{model}");
        assert!(!pool.has_provider(model).await, "{model}");
    }

    pool.load_external_providers(vec![(
        "aggregator-model".to_string(),
        serde_json::json!({"backend": "openai_compatible",
                "base_url": "https://openrouter.ai/api/v1", "api_key": "sk-per-model"}),
    )])
    .await
    .unwrap();
    assert!(pool.has_provider("aggregator-model").await);
}

/// A row's `api_key_ref` is the only key it is served with: the named key
/// reaches the upstream; a ref missing from the map is not served (even
/// where a server key would apply) and removes a route already serving.
#[tokio::test]
async fn api_key_ref_resolves_from_the_key_map_and_a_missing_ref_is_not_served() {
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(header("authorization", "Bearer sk-from-ref"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })))
        .expect(1)
        .mount(&upstream)
        .await;
    let pool = InferenceProviderPool::new(
        None,
        ExternalProvidersConfig {
            openai_api_key: Some("sk-server".to_string()),
            provider_keys: [("agg-1".to_string(), "sk-from-ref".to_string())].into(),
            timeout_seconds: 5,
            ..Default::default()
        },
    );
    let row = |base_url: &str, key_ref: &str| {
        serde_json::json!({"backend": "openai_compatible", "base_url": base_url,
                "api_key_ref": key_ref, "api_key": null})
    };

    pool.load_external_providers(vec![("m".to_string(), row(&upstream.uri(), "agg-1"))])
        .await
        .unwrap();
    let params: ChatCompletionParams = serde_json::from_value(serde_json::json!({
        "model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4
    }))
    .unwrap();
    let provider = pool.provider_mappings.read().await.model_to_providers["m"][0].clone();
    provider
        .chat_completion(params, String::new())
        .await
        .unwrap();

    // The ref disappears from the map's view of this row: the route goes.
    pool.load_external_providers(vec![("m".to_string(), row(&upstream.uri(), "gone"))])
        .await
        .unwrap_err();
    assert!(!pool.has_provider("m").await);
    // With a ref present the ref wins: a "***" stored key is ignored.
    pool.load_external_providers(vec![(
        "m2".to_string(),
        serde_json::json!({"backend": "openai_compatible", "base_url": upstream.uri(),
                "api_key_ref": "agg-1", "api_key": "***"}),
    )])
    .await
    .unwrap();
    assert!(pool.has_provider("m2").await);
    // No server-key fallback for a named ref, even on the official host.
    pool.load_external_providers(vec![(
        "official".to_string(),
        row("https://api.openai.com/v1", "gone"),
    )])
    .await
    .unwrap_err();
    assert!(!pool.has_provider("official").await);
}

/// The periodic refresh path (not only `load_external_providers`) drops the
/// route of an external row whose `api_key_ref` is no longer in the key map,
/// even though the model name is still in the valid set.
#[tokio::test]
async fn periodic_refresh_drops_route_when_api_key_ref_is_unresolvable() {
    let pool = InferenceProviderPool::new(
        None,
        ExternalProvidersConfig {
            provider_keys: [("agg-1".to_string(), "sk-from-ref".to_string())].into(),
            timeout_seconds: 5,
            ..Default::default()
        },
    );
    let row = |key_ref: &str| {
        serde_json::json!({"backend": "openai_compatible",
                "base_url": "https://agg.example.com/v1", "api_key_ref": key_ref})
    };
    pool.load_external_providers(vec![("m".to_string(), row("agg-1"))])
        .await
        .unwrap();
    assert!(pool.has_provider("m").await);

    let valid_names = HashSet::from(["m".to_string()]);
    let generation = pool.external_provider_reload_generation().await;
    pool.apply_periodic_provider_refresh(
        Some(vec![("m".to_string(), row("gone"))]),
        &valid_names,
        generation,
    )
    .await
    .unwrap_err();
    assert!(!pool.has_provider("m").await);
}

#[tokio::test]
async fn test_placeholder_api_key_fails_closed() {
    let pool = InferenceProviderPool::new(
        None,
        ExternalProvidersConfig {
            openai_api_key: Some("sk-test-key".to_string()),
            ..Default::default()
        },
    );
    let config = |api_key: &str| {
        serde_json::json!({"backend": "openai_compatible",
                "base_url": "https://api.openai.com/v1", "api_key": api_key})
    };
    pool.load_external_providers(vec![("placeholder-key".to_string(), config("sk-real"))])
        .await
        .unwrap();
    assert!(pool.has_provider("placeholder-key").await);

    // Neither sent upstream nor replaced by the server key.
    let result = pool
        .load_external_providers(vec![("placeholder-key".to_string(), config("***"))])
        .await;
    assert!(result.is_err());
    assert!(!pool.has_provider("placeholder-key").await);
}

#[tokio::test]
async fn test_load_external_provider_invalid_config() {
    let pool = InferenceProviderPool::new(
        None,
        ExternalProvidersConfig {
            openai_api_key: Some("sk-test".to_string()),
            anthropic_api_key: None,
            gemini_api_key: None,
            timeout_seconds: 60,
            refresh_interval_secs: 0,
            ..Default::default()
        },
    );

    let result = pool
        .load_external_providers(vec![(
            "test-model".to_string(),
            serde_json::json!({"backend": "unknown_backend", "base_url": "https://example.com"}),
        )])
        .await;

    assert!(result.is_err());
}

#[tokio::test]
async fn test_invalid_external_config_removes_existing_provider() {
    for config in [
        serde_json::json!({"backend": "anthropic", "base_url": "https://example.com",
                "api_key": "synthetic-test-key", "enforced_request_body": {"provider": {"zdr": true}}}),
        serde_json::json!({"backend": "gemini", "base_url": "https://example.com",
                "api_key": "synthetic-test-key", "enforced_request_body": {"provider": {"zdr": true}}}),
        serde_json::json!({"backend": "openai_compatible", "base_url": "https://example.com",
                "api_key": "synthetic-test-key", "enforced_request_body": {"model": "override"}}),
        serde_json::json!({"backend": "openai_compatible", "base_url": "https://example.com",
                "api_key": "synthetic-test-key", "enforce_request_body": {"provider": {"zdr": true}}}),
        serde_json::json!({"base_url": "https://example.com", "api_key": "synthetic-test-key",
                "enforced_body": {"provider": {"zdr": true}}}),
    ] {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        pool.load_external_providers(vec![(
            "policy-test".into(),
            serde_json::json!({
                "backend": "openai_compatible", "base_url": "https://example.com",
                "api_key": "synthetic-test-key"
            }),
        )])
        .await
        .unwrap();
        assert!(pool.has_provider("policy-test").await);
        assert!(pool
            .load_external_providers(vec![("policy-test".into(), config)])
            .await
            .is_err());
        assert!(!pool.has_provider("policy-test").await);
    }
}

#[tokio::test]
async fn test_has_provider_for_registered_model() {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    let mock_provider = Arc::new(MockProvider::new());
    pool.register_provider("vllm-model".to_string(), mock_provider)
        .await;

    assert!(pool.has_provider("vllm-model").await);
    assert!(!pool.has_provider("unknown-model").await);
}

#[tokio::test]
async fn test_shutdown_clears_providers() {
    let pool = InferenceProviderPool::new(
        None,
        ExternalProvidersConfig {
            openai_api_key: Some("sk-test".to_string()),
            anthropic_api_key: None,
            gemini_api_key: None,
            timeout_seconds: 60,
            refresh_interval_secs: 0,
            ..Default::default()
        },
    );

    pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await.unwrap();

    assert!(pool.has_provider("gpt-4").await);
    pool.shutdown().await;
    assert!(!pool.has_provider("gpt-4").await);
}

#[tokio::test]
async fn test_unregister_provider() {
    let pool = InferenceProviderPool::new(
        None,
        ExternalProvidersConfig {
            openai_api_key: Some("sk-test".to_string()),
            anthropic_api_key: None,
            gemini_api_key: None,
            timeout_seconds: 60,
            refresh_interval_secs: 0,
            ..Default::default()
        },
    );

    pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await.unwrap();

    assert!(pool.has_provider("gpt-4").await);
    assert!(pool.unregister_provider("gpt-4").await);
    assert!(!pool.has_provider("gpt-4").await);
    assert!(!pool.unregister_provider("gpt-4").await);
}

#[tokio::test]
async fn test_unregister_nonexistent_provider() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    assert!(!pool.unregister_provider("nonexistent-model").await);
}

#[tokio::test]
async fn empty_catalog_refresh_keeps_populated_pool() {
    use inference_providers::mock::MockProvider;
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    pool.register_provider("db-model".to_string(), Arc::new(MockProvider::new()))
        .await;
    let generation = pool.external_provider_reload_generation().await;
    let applied = pool
        .apply_periodic_provider_refresh(
            Some(vec![]),
            &std::collections::HashSet::new(),
            generation,
        )
        .await
        .unwrap();
    assert!(!applied);
    assert!(pool.has_provider("db-model").await);

    // Cold start: an empty pool stays empty and the refresh applies normally.
    let cold = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let generation = cold.external_provider_reload_generation().await;
    assert!(cold
        .apply_periodic_provider_refresh(
            Some(vec![]),
            &std::collections::HashSet::new(),
            generation,
        )
        .await
        .unwrap());
}

#[tokio::test]
async fn empty_attested_read_keeps_held_providers() {
    use inference_providers::mock::MockProvider;

    struct EmptySource;
    #[async_trait::async_trait]
    impl ExternalModelsSource for EmptySource {
        async fn fetch_external_models(&self) -> Result<Vec<(String, serde_json::Value)>, String> {
            Ok(vec![])
        }
        async fn fetch_inference_url_models(
            &self,
        ) -> Result<Vec<(String, String, Option<u32>)>, String> {
            Ok(vec![])
        }
        async fn fetch_attested_3p_models(&self) -> Result<Vec<Attested3pRow>, String> {
            Ok(vec![])
        }
    }

    // Mirrors the real reconciler: an empty row set unregisters everything held.
    struct DropAll;
    impl Attested3pReconciler for DropAll {
        fn reconcile<'a>(
            &'a self,
            pool: &'a InferenceProviderPool,
            rows: Vec<Attested3pRow>,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + 'a>> {
            Box::pin(async move {
                if rows.is_empty() {
                    pool.unregister_provider("chutes-model").await;
                }
            })
        }
    }

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    pool.set_attested_3p_reconciler(Arc::new(DropAll));
    pool.register_pinned_provider(
        "chutes-model".to_string(),
        Arc::new(MockProvider::new()),
        None,
    )
    .await;

    pool.sync_attested_3p_providers(&EmptySource).await;
    assert!(pool.has_provider("chutes-model").await);

    // Startup: nothing held, an empty read still reaches the reconciler (no-op).
    let cold = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    cold.set_attested_3p_reconciler(Arc::new(DropAll));
    cold.sync_attested_3p_providers(&EmptySource).await;
    assert!(!cold.has_provider("chutes-model").await);
}

#[tokio::test]
async fn pinned_provider_survives_refresh() {
    use inference_providers::mock::MockProvider;
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    // A DB-discovered provider + a config-pinned (e.g. Chutes) provider.
    pool.register_provider("db-model".to_string(), Arc::new(MockProvider::new()))
        .await;
    pool.register_pinned_provider(
        "chutes-model".to_string(),
        Arc::new(MockProvider::new()),
        None,
    )
    .await;

    // A refresh tick's `valid_model_names` comes only from the DB sources, so
    // it knows "db-model" but not the config-pinned "chutes-model".
    let mut valid = std::collections::HashSet::new();
    valid.insert("db-model".to_string());
    pool.remove_stale_providers(&valid).await;

    assert!(
        pool.has_provider("chutes-model").await,
        "pinned provider must survive a refresh that doesn't list it"
    );
    assert!(pool.has_provider("db-model").await);

    // Sanity: a non-pinned model absent from the valid set IS removed.
    pool.register_provider("ephemeral".to_string(), Arc::new(MockProvider::new()))
        .await;
    pool.remove_stale_providers(&valid).await;
    assert!(
        !pool.has_provider("ephemeral").await,
        "non-pinned stale model must be removed"
    );
    assert!(pool.has_provider("chutes-model").await);
}

#[tokio::test]
async fn pinned_provider_not_overwritten_by_discovery() {
    use inference_providers::mock::MockProvider;
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    let pinned: Arc<InferenceProviderTrait> = Arc::new(MockProvider::new());
    pool.register_pinned_provider("chutes-model".to_string(), pinned.clone(), None)
        .await;

    // A DB-discovered external model with the SAME id must NOT replace the
    // attested, per-request-verified pinned provider.
    let _ = pool
        .load_external_providers(vec![(
            "chutes-model".to_string(),
            serde_json::json!({
                "backend": "openai_compatible",
                "base_url": "https://example.com/v1",
                "api_key": "sk-x"
            }),
        )])
        .await;

    let got = pool
        .get_providers_for_model("chutes-model")
        .await
        .expect("model still registered");
    assert_eq!(got.len(), 1);
    assert!(
        Arc::ptr_eq(&got[0], &pinned),
        "DB discovery must not overwrite a pinned (attested) provider"
    );
}

#[tokio::test]
async fn is_pinned_reports_pinned_models_and_guards_admin_unregister() {
    use inference_providers::mock::MockProvider;
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    pool.register_pinned_provider(
        "chutes-model".to_string(),
        Arc::new(MockProvider::new()),
        None,
    )
    .await;
    pool.register_provider("db-model".to_string(), Arc::new(MockProvider::new()))
        .await;

    assert!(pool.is_pinned("chutes-model"));
    assert!(!pool.is_pinned("db-model"));
    assert!(!pool.is_pinned("absent-model"));

    // Regression for the admin PATCH unregister guard (admin.rs): a PATCH
    // carrying `provider_type` (e.g. "chutes") would otherwise unregister the
    // provider, and the inference-url/external re-registration below would NOT
    // restore a pinned one — leaving an active catalog row with no provider.
    // The guard skips pinned models, so the pinned provider must survive.
    for model in ["chutes-model", "db-model"] {
        let provider_type_present = true; // PATCH includes provider_type
        if !pool.is_pinned(model) && provider_type_present {
            pool.unregister_provider(model).await;
        }
    }
    assert!(
        pool.has_provider("chutes-model").await,
        "pinned provider must survive an admin PATCH carrying provider_type"
    );
    assert!(
        !pool.has_provider("db-model").await,
        "a non-pinned provider is still unregistered on a provider_type change"
    );
}

/// A NEAR-served (verifiable) model orders its own attested fleet first, an
/// attested third party (Chutes) as fallback, and NEVER includes a
/// non-attested (plaintext) provider — even when one is registered under the
/// same canonical id (e.g. a stray OpenRouter/external row).
#[tokio::test]
async fn verifiable_model_prefers_near_then_chutes_and_never_plaintext() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "zai-org/GLM-5.1-FP8".to_string();

    // Insert in deliberately-wrong order to prove tier sorting + the filter.
    pool.register_pinned_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::NonAttested)),
        None,
    )
    .await;
    pool.register_pinned_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
        None,
    )
    .await;
    pool.register_pinned_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near)),
        None,
    )
    .await;

    let providers = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .expect("model has providers");
    let tiers: Vec<ProviderTier> = providers.iter().map(|p| p.tier()).collect();
    assert_eq!(
        tiers,
        vec![ProviderTier::Near, ProviderTier::Attested3p],
        "verifiable model: NEAR primary, Chutes fallback, NON-attested dropped entirely"
    );
}

#[tokio::test]
async fn disabled_source_is_excluded_from_chat_and_attestation() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{DisabledSources, ProviderFilter, ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "m-ks".to_string();
    let near: Arc<InferenceProviderTrait> =
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
    let chutes: Arc<InferenceProviderTrait> = Arc::new(
        MockProvider::new()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    pool.register_pinned_provider(model.clone(), near.clone(), None)
        .await;
    pool.register_pinned_provider(model.clone(), chutes.clone(), None)
        .await;

    let before = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .unwrap();
    assert!(before.iter().any(|p| Arc::ptr_eq(p, &chutes)));
    // Baseline: the Chutes attestation report succeeds before disabling.
    pool.get_attestation_report(
        model.clone(),
        None,
        None,
        None,
        false,
        Some(ProviderFilter::Source(ProviderSource::Chutes)),
    )
    .await
    .expect("attestation succeeds before the source is disabled");

    let mut d = DisabledSources::default();
    d.insert(ProviderSource::Chutes);
    pool.attested_3p_disabled().store(Arc::new(d));

    let order = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .unwrap();
    assert!(!order.is_empty());
    assert!(order.iter().all(|p| !Arc::ptr_eq(p, &chutes)));
    let err = pool
        .get_attestation_report(
            model.clone(),
            None,
            None,
            None,
            false,
            Some(ProviderFilter::Source(ProviderSource::Chutes)),
        )
        .await
        .unwrap_err();
    assert!(matches!(err, AttestationError::ProviderNotFound(_)));
}

#[tokio::test]
async fn disabled_sole_3p_source_returns_empty_not_unknown_model() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{DisabledSources, ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "m-ks-sole".to_string();
    let chutes: Arc<InferenceProviderTrait> = Arc::new(
        MockProvider::new()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    pool.register_pinned_provider(model.clone(), chutes, None)
        .await;
    let mut d = DisabledSources::default();
    d.insert(ProviderSource::Chutes);
    pool.attested_3p_disabled().store(Arc::new(d));

    let r = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await;
    assert_eq!(
        r.map(|v| v.len()),
        Some(0),
        "known model, no eligible provider"
    );
}

/// Registers `specs` as Attested3p mocks of the given source and declared
/// ctx, in order, and returns the pool plus the providers.
async fn attested_3p_pool(
    model: &str,
    specs: &[(inference_providers::ProviderSource, Option<u32>)],
) -> (InferenceProviderPool, Vec<Arc<InferenceProviderTrait>>) {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let providers: Vec<Arc<InferenceProviderTrait>> = specs
        .iter()
        .map(|(src, _)| {
            Arc::new(
                MockProvider::new()
                    .with_tier(ProviderTier::Attested3p)
                    .with_provider_source(*src),
            ) as Arc<InferenceProviderTrait>
        })
        .collect();
    for (p, (_, ctx)) in providers.iter().zip(specs) {
        pool.register_pinned_provider(model.to_string(), p.clone(), None)
            .await;
        if let Some(ctx) = ctx {
            pool.set_declared_ctx(p, *ctx);
        }
    }
    (pool, providers)
}

/// Among attested third parties the best capacity fit leads; at equal capacity Chutes
/// precedes Tinfoil on every call.
#[tokio::test]
async fn attested_3p_order_is_best_fit_then_chutes() {
    use inference_providers::ProviderSource::{self, Chutes, Tinfoil};
    struct Row<'a> {
        name: &'a str,
        providers: &'a [(ProviderSource, Option<u32>)],
        /// Indices into `providers`.
        order: [usize; 2],
    }
    // The expected leader is registered second, so a mixed rotation would show.
    let rows = [
        Row {
            name: "equal capacity",
            providers: &[(Tinfoil, Some(200_000)), (Chutes, Some(200_000))],
            order: [1, 0],
        },
        Row {
            name: "smaller sufficient context",
            providers: &[(Chutes, Some(1_000_000)), (Tinfoil, Some(128_000))],
            order: [1, 0],
        },
    ];
    for row in rows {
        let (pool, p) = attested_3p_pool("m-src", row.providers).await;
        for _ in 0..8 {
            let order = pool
                .get_providers_with_fallback("m-src", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert!(Arc::ptr_eq(&order[0], &p[row.order[0]]), "{}", row.name);
            assert!(Arc::ptr_eq(&order[1], &p[row.order[1]]), "{}", row.name);
        }
    }
}

#[tokio::test]
async fn same_source_attested_replicas_still_rotate() {
    use inference_providers::ProviderSource::{Chutes, Tinfoil};
    let (pool, p) = attested_3p_pool(
        "m-src-c",
        &[
            (Chutes, Some(200_000)),
            (Chutes, Some(200_000)),
            (Tinfoil, Some(200_000)),
        ],
    )
    .await;
    let mut leaders = std::collections::HashSet::new();
    for _ in 0..6 {
        let order = pool
            .get_providers_with_fallback("m-src-c", None, &ChatRoutingHints::default())
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&order[2], &p[2]), "Tinfoil stays last");
        leaders.insert(Arc::as_ptr(&order[0]) as *const () as usize);
    }
    assert_eq!(leaders.len(), 2, "both Chutes replicas must lead in turn");
}

#[tokio::test]
async fn disabled_tinfoil_is_excluded_but_chutes_stays() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{DisabledSources, ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "m-ks-tin".to_string();
    let mk = |src| -> Arc<InferenceProviderTrait> {
        Arc::new(
            MockProvider::new()
                .with_tier(ProviderTier::Attested3p)
                .with_provider_source(src),
        )
    };
    let chutes = mk(ProviderSource::Chutes);
    let tinfoil = mk(ProviderSource::Tinfoil);
    pool.register_pinned_provider(model.clone(), chutes.clone(), None)
        .await;
    pool.register_pinned_provider(model.clone(), tinfoil.clone(), None)
        .await;
    let mut d = DisabledSources::default();
    d.insert(ProviderSource::Tinfoil);
    pool.attested_3p_disabled().store(Arc::new(d));

    let order = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .unwrap();
    assert!(order.iter().any(|p| Arc::ptr_eq(p, &chutes)));
    assert!(order.iter().all(|p| !Arc::ptr_eq(p, &tinfoil)));
}

/// A Chutes-only model (NEAR does not serve it) has the single attested
/// provider as primary.
#[tokio::test]
async fn chutes_only_model_serves_as_single_attested_primary() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "moonshotai/kimi-k2.6".to_string();
    pool.register_pinned_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
        None,
    )
    .await;

    let providers = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .expect("model has providers");
    assert_eq!(providers.len(), 1);
    assert_eq!(providers[0].tier(), ProviderTier::Attested3p);
}

/// A model with NO attested provider (a plain external model) is unaffected by
/// the verifiable filter and is still served by its non-attested provider.
#[tokio::test]
async fn non_verifiable_model_is_served_by_its_non_attested_provider() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "openai/gpt-4o".to_string();
    pool.register_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::NonAttested)),
    )
    .await;

    let providers = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .expect("model has providers");
    assert_eq!(providers.len(), 1);
    assert_eq!(providers[0].tier(), ProviderTier::NonAttested);
}

/// `register_pinned_provider` PUSHES (coexists) rather than
/// overwriting: a DB-discovered NEAR provider and the pinned Chutes fallback
/// live under one canonical id, NEAR ordered first.
#[tokio::test]
async fn pinned_secondary_chutes_coexists_with_db_near_provider() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "zai-org/GLM-5.1-FP8".to_string();

    // NEAR registered via the DB-discovery path (overwrite semantics)...
    pool.register_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near)),
    )
    .await;
    // ...then Chutes pinned as a secondary (push, not overwrite).
    pool.register_pinned_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
        None,
    )
    .await;

    assert!(pool.is_pinned(&model));
    let providers = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .expect("model has providers");
    let tiers: Vec<ProviderTier> = providers.iter().map(|p| p.tier()).collect();
    assert_eq!(
        tiers,
        vec![ProviderTier::Near, ProviderTier::Attested3p],
        "DB NEAR provider and pinned Chutes secondary must coexist, NEAR first"
    );
}

/// Streaming-capability filter (review #2 / F1): for a streaming op, a Chutes
/// fallback with streaming disabled is dropped when a streaming-capable NEAR
/// sibling exists — so a NEAR failure doesn't fall through to Chutes' hard
/// "streaming disabled" error. A non-streaming op is untouched; a model whose
/// only provider can't stream keeps it so the clear error still surfaces.
#[test]
fn filter_streaming_capable_prefers_streaming_providers() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let near =
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near)) as Arc<InferenceProviderTrait>;
    let chutes_no_stream = Arc::new(
        MockProvider::new()
            .with_tier(ProviderTier::Attested3p)
            .with_streaming_support(false),
    ) as Arc<InferenceProviderTrait>;

    // Streaming op, NEAR can stream + Chutes can't → Chutes dropped.
    let out = InferenceProviderPool::filter_streaming_capable(
        vec![near.clone(), chutes_no_stream.clone()],
        "chat_completion_stream",
    );
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].tier(), ProviderTier::Near);

    // Non-streaming op → no filtering, both kept.
    let out = InferenceProviderPool::filter_streaming_capable(
        vec![near.clone(), chutes_no_stream.clone()],
        "chat_completion",
    );
    assert_eq!(out.len(), 2);

    // Streaming op, the ONLY provider can't stream → kept (clear error surfaces).
    let out = InferenceProviderPool::filter_streaming_capable(
        vec![chutes_no_stream.clone()],
        "chat_completion_stream",
    );
    assert_eq!(out.len(), 1);
}

/// The shared merge is re-append-only and PARTIAL-BATCH SAFE (review round 2,
/// Pierre's blocking): it re-attaches pinned providers for the DISCOVERED models
/// and never emits/rebuilds a pinned id absent from this batch — so a partial
/// inference_url batch can't reset unrelated NEAR+Chutes models to Chutes-only.
#[test]
fn merge_discovered_and_pinned_reappends_and_leaves_absent_pinned_untouched() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;
    use std::collections::HashMap;

    let near =
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near)) as Arc<InferenceProviderTrait>;
    let chutes = Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p))
        as Arc<InferenceProviderTrait>;

    let mut pinned: HashMap<String, Vec<Arc<InferenceProviderTrait>>> = HashMap::new();
    pinned.insert("near+chutes".to_string(), vec![chutes.clone()]);
    pinned.insert("other-pinned".to_string(), vec![chutes.clone()]);

    // A PARTIAL batch: only "near+chutes" is discovered this call.
    let mut discovered: HashMap<String, Vec<Arc<InferenceProviderTrait>>> = HashMap::new();
    discovered.insert("near+chutes".to_string(), vec![near.clone()]);

    let merged: HashMap<String, Vec<ProviderTier>> =
        InferenceProviderPool::merge_discovered_and_pinned(discovered, &pinned)
            .into_iter()
            .map(|(k, v)| (k, v.iter().map(|p| p.tier()).collect()))
            .collect();

    // Discovered model: NEAR refreshed + Chutes re-attached (never dropped).
    assert_eq!(
        merged.get("near+chutes"),
        Some(&vec![ProviderTier::Near, ProviderTier::Attested3p])
    );
    // A pinned model NOT in this batch must NOT be emitted (left untouched) —
    // the partial-batch safety the admin PATCH path depends on.
    assert!(!merged.contains_key("other-pinned"));
    assert_eq!(merged.len(), 1);
}

/// The refresh failure-counter prune (review round 3, Pierre's blocking) must
/// NOT reset a still-served pinned (Chutes) fallback's consecutive-failure
/// counter. `old_provider_ptrs` over-approximates "replaced" — a pinned provider
/// lands in it every refresh (it's never in the URL-cache reused set) yet stays
/// in `model_to_providers` — so the prune is filtered against the post-merge live
/// pointers. Without that filter a persistently-failing Chutes fallback would be
/// re-promoted every ~5 min and could never stay demoted.
#[test]
fn prune_replaced_failure_counts_keeps_live_pinned_and_shared_drops_replaced() {
    use std::collections::{HashMap, HashSet};

    // 1 = replaced NEAR provider: a candidate, no longer live  -> pruned
    // 2 = pinned Chutes fallback: a candidate (not in reused set) but STILL live
    //     after the merge                                       -> kept
    // 3 = Arc shared with another still-served model: candidate but live -> kept
    // 4 = untouched provider for an unrelated model: not a candidate    -> kept
    let mut counts: HashMap<usize, u32> = [(1usize, 12u32), (2, 9), (3, 7), (4, 3)]
        .into_iter()
        .collect();
    let candidates: HashSet<usize> = [1usize, 2, 3].into_iter().collect();
    let live: HashSet<usize> = [2usize, 3, 4].into_iter().collect();

    InferenceProviderPool::prune_replaced_failure_counts(&mut counts, &candidates, &live);

    assert!(
        !counts.contains_key(&1),
        "a genuinely-replaced provider's counter must be pruned"
    );
    assert_eq!(
        counts.get(&2),
        Some(&9),
        "a still-served pinned fallback must keep its counter (would have caught the round-3 bug)"
    );
    assert_eq!(
        counts.get(&3),
        Some(&7),
        "a still-referenced shared Arc must keep its counter"
    );
    assert_eq!(
        counts.get(&4),
        Some(&3),
        "an untouched provider's counter must survive"
    );
}

/// Complete-set stale-prune (review round 2): on the refresh path, a pinned id
/// absent from the COMPLETE discovery set is rebuilt pinned-only (dropping a
/// stale NEAR backend), while one still present is left coexisting.
#[tokio::test]
async fn prune_stale_pinned_rebuilds_absent_pinned_only() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;
    use std::collections::HashSet;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "zai-org/GLM-5.1-FP8".to_string();
    pool.register_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near)),
    )
    .await;
    pool.register_pinned_provider(
        model.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
        None,
    )
    .await;

    // Still discovery-served → coexistence preserved.
    let mut complete = HashSet::new();
    complete.insert(model.clone());
    pool.prune_stale_pinned(&complete).await;
    let tiers: Vec<ProviderTier> = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .expect("providers")
        .iter()
        .map(|p| p.tier())
        .collect();
    assert_eq!(tiers, vec![ProviderTier::Near, ProviderTier::Attested3p]);

    // NEAR dropped it (absent from the complete set) → rebuilt pinned-only.
    pool.prune_stale_pinned(&HashSet::new()).await;
    let tiers: Vec<ProviderTier> = pool
        .get_providers_with_fallback(&model, None, &ChatRoutingHints::default())
        .await
        .expect("providers")
        .iter()
        .map(|p| p.tier())
        .collect();
    assert_eq!(tiers, vec![ProviderTier::Attested3p]);
}

/// The streaming-operations list is explicit (review round 2 minor): the known
/// streaming op routed through `retry_with_fallback` must be registered, so a
/// rename/new op can't silently bypass the streaming-capability filter.
#[test]
fn streaming_operations_list_is_explicit() {
    assert!(InferenceProviderPool::STREAMING_OPERATIONS.contains(&"chat_completion_stream"));
}

/// Client-E2EE capability filter (review round 3 blocking): when a request needs
/// client-facing E2EE and a capable (NEAR) provider exists, a non-capable Chutes
/// fallback is dropped — so a NEAR failure can't fall through to Chutes' hard
/// "client E2EE not supported" rejection. When the request doesn't need it, or no
/// provider supports it, the list is unchanged (clear error still surfaces).
#[test]
fn filter_client_e2ee_capable_prefers_capable_providers() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let near =
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near)) as Arc<InferenceProviderTrait>;
    let chutes_no_client_e2ee = Arc::new(
        MockProvider::new()
            .with_tier(ProviderTier::Attested3p)
            .with_client_e2ee_support(false),
    ) as Arc<InferenceProviderTrait>;

    // needs client-E2EE, NEAR supports it + Chutes doesn't → Chutes dropped.
    let out = InferenceProviderPool::filter_client_e2ee_capable(
        vec![near.clone(), chutes_no_client_e2ee.clone()],
        true,
    );
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].tier(), ProviderTier::Near);

    // request doesn't need client-E2EE → no filtering.
    let out = InferenceProviderPool::filter_client_e2ee_capable(
        vec![near.clone(), chutes_no_client_e2ee.clone()],
        false,
    );
    assert_eq!(out.len(), 2);

    // needs it, but the ONLY provider can't → kept (clear rejection surfaces).
    let out = InferenceProviderPool::filter_client_e2ee_capable(
        vec![chutes_no_client_e2ee.clone()],
        true,
    );
    assert_eq!(out.len(), 1);
}

/// A model with no pinned provider is removed when stale; a real pinned
/// provider survives.
#[tokio::test]
async fn unpinned_id_is_removed_when_stale_but_real_pinned_survives() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;
    use std::collections::HashSet;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    // A NEAR provider with no pinned provider.
    let reserved_only = "reserved/only".to_string();
    pool.register_provider(
        reserved_only.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near)),
    )
    .await;

    // Real pinned: has an actual Chutes provider.
    let real_pinned = "real/pinned".to_string();
    pool.register_pinned_provider(
        real_pinned.clone(),
        Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p)),
        None,
    )
    .await;

    // A refresh where NEAR serves neither (empty valid set).
    pool.remove_stale_providers(&HashSet::new()).await;

    assert!(
        !pool.has_provider(&reserved_only).await,
        "an id with no pinned provider must be removed when stale"
    );
    assert!(
        pool.has_provider(&real_pinned).await,
        "a real pinned (Chutes) provider must survive stale removal"
    );
}

/// Verify that reused providers (URL unchanged) keep their pubkey mappings
/// after load_inference_url_models refreshes.
///
/// Regression test: previously, reused provider Arc pointers were collected
/// as "old" and pruned from pubkey_to_providers, but never re-added because
/// only new providers had their pub_keys collected. This caused E2EE routing
/// to fail after the first refresh cycle.
#[tokio::test]
async fn test_reused_providers_keep_pubkey_mapping() {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "test-model".to_string();

    // Register a provider with known pubkeys
    let mock_provider = Arc::new(MockProvider::new());
    pool.register_provider(model_id.clone(), mock_provider.clone())
        .await;

    // Verify pubkey routing works initially
    let ecdsa_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    {
        let mappings = pool.provider_mappings.read().await;
        assert!(
            mappings.pubkey_to_providers.contains_key(ecdsa_key),
            "ECDSA key should be in pubkey_to_providers after registration"
        );
        let providers = mappings.pubkey_to_providers.get(ecdsa_key).unwrap();
        assert_eq!(providers.len(), 1);
        assert!(Arc::ptr_eq(
            &providers[0],
            &(mock_provider.clone() as Arc<InferenceProviderTrait>)
        ));
    }

    // Now simulate what load_inference_url_models does when a provider is reused:
    // 1. The same Arc is added to model_providers
    // 2. Old ptrs are collected (including the reused one)
    // 3. pubkey_to_providers is pruned
    // 4. Only NEW provider pubkeys are re-added
    //
    // We simulate this by calling the internal logic path with
    // the same provider being "reused" (same Arc pointer).
    {
        let mut mappings = pool.provider_mappings.write().await;

        // Simulated reused provider
        let reused_provider = mock_provider.clone() as Arc<InferenceProviderTrait>;
        let reused_ptr = Arc::as_ptr(&reused_provider) as *const () as usize;

        // Build reused set (the fix)
        let reused_ptrs: std::collections::HashSet<usize> = [reused_ptr].into_iter().collect();

        // Collect "old" provider ptrs, excluding reused ones
        let mut old_provider_ptrs = std::collections::HashSet::new();
        if let Some(old) = mappings.model_to_providers.get(&model_id) {
            for p in old {
                let ptr = Arc::as_ptr(p) as *const () as usize;
                if !reused_ptrs.contains(&ptr) {
                    old_provider_ptrs.insert(ptr);
                }
            }
        }

        // Replace model providers with "new" list (same Arc)
        mappings
            .model_to_providers
            .insert(model_id.clone(), vec![reused_provider]);

        // Prune old (non-reused) provider pubkeys
        if !old_provider_ptrs.is_empty() {
            mappings.pubkey_to_providers.retain(|_, providers| {
                providers.retain(|p| {
                    !old_provider_ptrs.contains(&(Arc::as_ptr(p) as *const () as usize))
                });
                !providers.is_empty()
            });
        }

        // Verify: reused provider's pubkey mapping should still exist
        assert!(
            mappings.pubkey_to_providers.contains_key(ecdsa_key),
            "ECDSA key should be PRESERVED for reused providers after refresh"
        );
    }
}

/// Verify that the self-healing recovery path re-fetches pubkeys for reused
/// providers that are missing from pubkey_to_providers.
///
/// Regression test: if the initial pubkey fetch failed during provider creation
/// (transient network error), the provider was cached in inference_url_providers
/// but had no pubkey mappings. Subsequent refreshes reused the provider and never
/// retried the pubkey fetch, leaving E2EE permanently broken for that model.
#[tokio::test]
async fn test_reused_provider_missing_pubkeys_are_refetched() {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "test-model".to_string();

    // Register a provider with known pubkeys
    let mock_provider = Arc::new(MockProvider::new());
    pool.register_provider(model_id.clone(), mock_provider.clone())
        .await;

    let ecdsa_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    // Verify pubkeys exist after registration
    {
        let mappings = pool.provider_mappings.read().await;
        assert!(
            mappings.pubkey_to_providers.contains_key(ecdsa_key),
            "ECDSA key should exist after registration"
        );
    }

    // Simulate the bug: clear pubkey mappings (as if initial fetch failed)
    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings.pubkey_to_providers.clear();
    }

    // Seed the URL cache so the provider is "reused" on next load
    let url = "https://test.completions.near.ai".to_string();
    {
        let mut cache = pool.inference_url_providers.write().await;
        cache.insert(
            url.clone(),
            mock_provider.clone() as Arc<InferenceProviderTrait>,
        );
    }

    // Call load_inference_url_models — the provider should be reused and
    // the self-healing path should detect missing pubkeys and re-fetch them.
    pool.load_inference_url_models(vec![(model_id.clone(), url, None)], false)
        .await;

    // Verify pubkeys were recovered
    {
        let mappings = pool.provider_mappings.read().await;
        assert!(
            mappings.pubkey_to_providers.contains_key(ecdsa_key),
            "ECDSA key should be RECOVERED after refresh via self-healing path"
        );
    }

    // Verify E2EE routing works
    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", Some(ecdsa_key), |_provider| async {
            Ok(())
        })
        .await;
    assert!(
        result.is_ok(),
        "E2EE routing should work after pubkey recovery, got: {:?}",
        result.err()
    );
}

/// Test that E2EE routing via pubkey works end-to-end after register_provider.
/// This exercises: register_provider → fetch attestation → store pubkey → route by pubkey.
#[tokio::test]
async fn test_e2ee_pubkey_routing_after_register() {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "test-e2ee-model".to_string();

    // Register provider (fetches attestation, stores pubkeys)
    let mock_provider = Arc::new(MockProvider::new());
    pool.register_provider(model_id.clone(), mock_provider)
        .await;

    // The mock provider returns this ECDSA key
    let ecdsa_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    // Test 1: routing WITHOUT pubkey should work
    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, |_provider| async { Ok(()) })
        .await;
    assert!(result.is_ok(), "Routing without pubkey should succeed");

    // Test 2: routing WITH correct pubkey should work
    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", Some(ecdsa_key), |_provider| async {
            Ok(())
        })
        .await;
    assert!(
        result.is_ok(),
        "Routing with correct ECDSA pubkey should succeed, got: {:?}",
        result.err()
    );

    // Test 3: routing with WRONG pubkey should fail
    let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(
                &model_id,
                "test_op",
                Some("deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000deadbeef00000000"),
                |_provider| async { Ok(()) },
            )
            .await;
    assert!(result.is_err(), "Routing with wrong pubkey should fail");
}

#[tokio::test]
async fn chat_completion_carries_model_pub_key_to_provider() {
    use inference_providers::mock::MockProvider;

    // Given: a registered provider and a request pinned to its ECDSA key.
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
    let mock = Arc::new(MockProvider::new());
    pool.register_provider(model_id.clone(), mock.clone()).await;
    let pinned_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let mut params = fallback_params(&model_id);
    params.extra.insert(
        encryption_headers::MODEL_PUB_KEY.to_string(),
        serde_json::Value::String(pinned_key.to_string()),
    );

    // When: the request crosses the non-streaming pool boundary.
    pool.chat_completion(params, "test-request-hash".to_string())
        .await
        .expect("provider was called");

    // Then: the dispatched clone still carries the routing pin.
    let received = mock.last_chat_params().await.expect("provider was called");
    assert_eq!(
        received
            .extra
            .get(encryption_headers::MODEL_PUB_KEY)
            .and_then(|value| value.as_str()),
        Some(pinned_key),
        "pin must reach the provider or backend-key affinity is inert",
    );
}

#[tokio::test]
async fn chat_completion_stream_carries_model_pub_key_to_provider() {
    use inference_providers::mock::MockProvider;

    // Given: a registered provider and a streaming request pinned to its ECDSA key.
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
    let mock = Arc::new(MockProvider::new());
    pool.register_provider(model_id.clone(), mock.clone()).await;
    let pinned_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let mut params = fallback_params(&model_id);
    params.stream = Some(true);
    params.extra.insert(
        encryption_headers::MODEL_PUB_KEY.to_string(),
        serde_json::Value::String(pinned_key.to_string()),
    );

    // When: the request crosses the streaming pool boundary.
    let _stream = pool
        .chat_completion_stream(
            params,
            "test-request-hash".to_string(),
            ChatRoutingHints::default(),
        )
        .await
        .expect("provider was called");

    // Then: the dispatched clone still carries the routing pin.
    let received = mock.last_chat_params().await.expect("provider was called");
    assert_eq!(
        received
            .extra
            .get(encryption_headers::MODEL_PUB_KEY)
            .and_then(|value| value.as_str()),
        Some(pinned_key),
        "pin must reach the provider or backend-key affinity is inert",
    );
}

#[tokio::test]
async fn test_reload_external_providers() {
    let pool = InferenceProviderPool::new(
        None,
        ExternalProvidersConfig {
            openai_api_key: Some("sk-test".to_string()),
            anthropic_api_key: None,
            gemini_api_key: None,
            timeout_seconds: 60,
            refresh_interval_secs: 0,
            ..Default::default()
        },
    );

    pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
        ]).await.unwrap();

    assert!(pool.has_provider("gpt-4").await);

    // Sync with partial failures
    assert!(pool.load_external_providers(vec![
            ("gpt-4".to_string(), serde_json::json!({"backend": "openai_compatible", "base_url": "https://api.openai.com/v1"})),
            ("claude-3".to_string(), serde_json::json!({"backend": "anthropic", "base_url": "https://api.anthropic.com/v1"})),
        ]).await.is_ok());

    assert!(pool.has_provider("gpt-4").await);
    assert!(!pool.has_provider("claude-3").await);
}

#[tokio::test]
async fn stale_periodic_snapshot_cannot_replace_or_remove_admin_reload() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let stale_config = serde_json::json!({
        "backend": "openai_compatible",
        "base_url": "https://old.example.com/v1",
        "api_key": "synthetic-test-key"
    });
    pool.load_external_providers(vec![("policy-test".into(), stale_config.clone())])
        .await
        .unwrap();

    // This is the generation a periodic task records before fetching its
    // now-stale database snapshot.
    let periodic_generation = pool.external_provider_reload_generation().await;

    let enforced_config = serde_json::json!({
        "backend": "openai_compatible",
        "base_url": "https://new.example.com/v1",
        "api_key": "synthetic-test-key",
        "enforced_request_body": {"provider": {"zdr": true}}
    });
    pool.load_external_providers(vec![
        ("policy-test".into(), enforced_config),
        (
            "admin-only".into(),
            serde_json::json!({
                "backend": "openai_compatible",
                "base_url": "https://admin.example.com/v1",
                "api_key": "synthetic-test-key"
            }),
        ),
    ])
    .await
    .unwrap();
    let admin_provider = {
        let mappings = pool.provider_mappings.read().await;
        mappings.model_to_providers["policy-test"][0].clone()
    };

    let valid_names = HashSet::from(["policy-test".to_string()]);
    let applied = pool
        .apply_periodic_provider_refresh(
            Some(vec![("policy-test".into(), stale_config)]),
            &valid_names,
            periodic_generation,
        )
        .await
        .unwrap();

    assert!(!applied, "the stale periodic snapshot must be discarded");
    let mappings = pool.provider_mappings.read().await;
    assert!(Arc::ptr_eq(
        &mappings.model_to_providers["policy-test"][0],
        &admin_provider
    ));
    assert!(
        mappings.model_to_providers.contains_key("admin-only"),
        "stale cleanup must not remove a model loaded by the newer admin update"
    );
}

// ==================== 4xx Retry Behavior Tests ====================

/// Helper to create a pool with a registered mock provider
async fn pool_with_mock_provider() -> (InferenceProviderPool, String) {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let mock_provider = Arc::new(inference_providers::mock::MockProvider::new());
    let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
    pool.register_provider(model_id.clone(), mock_provider)
        .await;
    (pool, model_id)
}

#[tokio::test]
async fn test_4xx_error_does_not_retry() {
    let (pool, model_id) = pool_with_mock_provider().await;

    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, |_provider| async {
            Err(CompletionError::HttpError {
                status_code: 400,
                message: "Bad request".to_string(),
                is_external: false,
            })
        })
        .await;

    assert!(result.is_err());
    let err = result.err().expect("Expected an error");
    match err {
        CompletionError::HttpError { status_code, .. } => {
            assert_eq!(status_code, 400);
        }
        other => panic!("Expected HttpError, got: {:?}", other),
    }
    assert!(
        pool.provider_failure_counts
            .read()
            .expect("provider failure counts lock")
            .is_empty(),
        "client 4xx responses must not mark a provider unhealthy"
    );
}

#[tokio::test(start_paused = true)]
async fn provider_error_logs_keep_diagnostics_without_upstream_content() {
    use crate::completions::{ports, CompletionServiceImpl};
    use crate::test_utils::CapturedLogs;

    for (status, message, expected_status, diagnostic) in [
        (
            400,
            "PROVIDER_BODY_SENTINEL",
            400,
            "Client error from provider",
        ),
        (
            500,
            "PROVIDER_BODY_SENTINEL",
            502,
            "Provider failed, will try next provider",
        ),
        (
            500,
            "cannot identify image file <Buffer PROVIDER_BODY_SENTINEL>",
            400,
            "Client media-fetch failure",
        ),
    ] {
        let (pool, model_id) = pool_with_mock_provider().await;
        let logs = CapturedLogs::default();
        let _subscriber = tracing::subscriber::set_default(logs.subscriber());
        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, |_provider| async move {
                Err(CompletionError::HttpError {
                    status_code: status,
                    message: message.to_owned(),
                    is_external: false,
                })
            })
            .await;
        let error = result.err().expect("provider must fail");
        let mapped = CompletionServiceImpl::map_provider_error(
            &model_id,
            &error,
            "test_op",
            uuid::Uuid::nil(),
        );
        match mapped {
            ports::CompletionError::InvalidParams(message) => {
                assert_eq!(expected_status, 400);
                if status == 400 {
                    assert!(message.contains("PROVIDER_BODY_SENTINEL"));
                }
            }
            ports::CompletionError::ProviderError {
                status_code,
                message,
            } => {
                assert_eq!(status_code, expected_status);
                assert!(!message.contains("PROVIDER_BODY_SENTINEL"));
            }
            other => panic!("unexpected mapped error: {other:?}"),
        }

        let captured = logs.contents();
        assert!(captured.contains(diagnostic), "{captured}");
        assert!(captured.contains(&model_id), "{captured}");
        assert!(captured.contains("error_kind="), "{captured}");
        assert!(!captured.contains("PROVIDER_BODY_SENTINEL"), "{captured}");
    }
}

#[tokio::test]
async fn embeddings_error_logs_exclude_upstream_content() {
    use crate::test_utils::CapturedLogs;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let provider = Arc::new(inference_providers::mock::MockProvider::new());
    provider
        .set_embedding_error_override(Some(inference_providers::EmbeddingError::HttpError {
            status_code: 400,
            message: "EMBEDDING_BODY_SENTINEL".to_owned(),
        }))
        .await;
    pool.register_provider("test-embedding".to_owned(), provider)
        .await;
    let logs = CapturedLogs::default();
    let _subscriber = tracing::subscriber::set_default(logs.subscriber());
    let result = pool
        .embeddings("test-embedding", bytes::Bytes::new(), Default::default())
        .await;
    assert!(matches!(
        result,
        Err(inference_providers::EmbeddingError::HttpError {
            status_code: 400,
            ..
        })
    ));
    let captured = logs.contents();
    assert!(
        captured.contains("Embeddings failed with provider"),
        "{captured}"
    );
    assert!(captured.contains("status_code=400"), "{captured}");
    assert!(!captured.contains("EMBEDDING_BODY_SENTINEL"), "{captured}");
}

/// Multi-provider, alternating-error test pinning Pierre's blocker: provider
/// A returns a non-retryable client-media 5xx, provider B (if reached)
/// would return a retryable 5xx. Without the short-circuit, the for-loop
/// would walk through both providers; B's `retryable_*` decision would
/// then flip the outer gate to retry, and the round would loop hitting
/// provider A with the same bad payload again (~8 attempts across 4
/// rounds × 2 providers). With the short-circuit, provider A's media
/// failure returns immediately and B is never tried.
#[tokio::test(start_paused = true)]
async fn test_client_media_error_short_circuits_across_providers() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string();
    // Register two providers — Pierre's exact scenario shape.
    for _ in 0..2 {
        pool.register_provider(
            model_id.clone(),
            Arc::new(inference_providers::mock::MockProvider::new()),
        )
        .await;
    }

    let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let count_clone = attempt_count.clone();

    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
            let count = count_clone.clone();
            async move {
                let n = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n == 0 {
                    // Provider A: non-retryable client-media 5xx.
                    Err(CompletionError::HttpError {
                        status_code: 500,
                        message: "Internal server error: An exception occurred \
                                      while loading IMAGE data at index 0: cannot \
                                      identify image file <Buffer ...>"
                            .to_string(),
                        is_external: false,
                    })
                } else {
                    // Provider B (and any further round) would be a transient 502.
                    Err(CompletionError::HttpError {
                        status_code: 502,
                        message: "Bad gateway".to_string(),
                        is_external: false,
                    })
                }
            }
        })
        .await;

    assert!(result.is_err());
    assert_eq!(
        attempt_count.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "client-media 5xx from the first provider must short-circuit immediately; \
             the second provider must not be tried and the round must not retry"
    );
    // And the returned error must be the typed client-media verdict from the
    // first provider (classified on its raw 500 body, carried so the status
    // layer maps it to 400) — not a 502 from a later provider.
    match result.err().expect("err") {
        CompletionError::ClientMediaError(_) => {}
        other => panic!("Expected ClientMediaError, got: {:?}", other),
    }
}

#[tokio::test(start_paused = true)]
async fn test_429_error_retries_with_exponential_backoff() {
    let (pool, model_id) = pool_with_mock_provider().await;

    let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let count_clone = attempt_count.clone();

    // 429 should retry with exponential backoff across all rounds
    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
            let count = count_clone.clone();
            async move {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Err(CompletionError::HttpError {
                    status_code: 429,
                    message: "Rate limit exceeded".to_string(),
                    is_external: false,
                })
            }
        })
        .await;

    assert!(result.is_err());
    // Should have tried 4 times (1 provider × 4 rounds with exponential backoff)
    assert_eq!(
        attempt_count.load(std::sync::atomic::Ordering::Relaxed),
        4,
        "429 errors should be retried with exponential backoff across all rounds"
    );
    let err = result.err().expect("Expected an error");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("Provider failed for model"),
        "Expected sanitized error (went through retry path), got: {}",
        err_msg
    );
}

#[tokio::test]
async fn test_408_error_retries_with_fallback() {
    let (pool, model_id) = pool_with_mock_provider().await;

    // 408 should NOT short-circuit - it should fall through to the normal retry path
    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, |_provider| async {
            Err(CompletionError::HttpError {
                status_code: 408,
                message: "Request timeout".to_string(),
                is_external: false,
            })
        })
        .await;

    assert!(result.is_err());
    let err = result.err().expect("Expected an error");
    let err_msg = err.to_string();
    assert!(
        err_msg.contains("Provider failed for model"),
        "Expected sanitized error (went through retry path), got: {}",
        err_msg
    );
}

/// String-form errors are retried (1 attempt + 3 rounds) only when the request cannot have
/// reached the model: a connection failure, or a connect-level timeout. An inference
/// timeout would hit the same wall again.
#[tokio::test(start_paused = true)]
async fn string_errors_are_retried_only_for_connection_failures() {
    let mut failures = Vec::new();
    for (error, attempts) in [
        ("error sending request: connection refused", 4),
        (
            "error sending request for url (https://x): operation timed out (connect)",
            4,
        ),
        ("error sending request: operation timed out", 1),
        ("Failed to parse JSON response", 1),
    ] {
        let (pool, model_id) = pool_with_mock_provider().await;
        let attempt_count = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count_clone = attempt_count.clone();

        let result: Result<ServedProviderResult<()>, _> = pool
            .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
                let count = count_clone.clone();
                async move {
                    count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Err(CompletionError::CompletionError(error.to_string()))
                }
            })
            .await;

        let got = attempt_count.load(std::sync::atomic::Ordering::Relaxed);
        if result.is_ok() || got != attempts {
            failures.push(format!("{error}: {got} attempts, ok={}", result.is_ok()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Per-call timeouts surface as `CompletionError::Timeout` and must NOT
/// trigger the retry loop: re-sending the same request to the same backend
/// hits the same wall, and 4× a 600s timeout would be 40 minutes of waste.
#[tokio::test]
async fn test_timeout_error_does_not_retry() {
    let (pool, model_id) = pool_with_mock_provider().await;

    let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let count_clone = attempt_count.clone();

    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
            let count = count_clone.clone();
            async move {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Err(CompletionError::Timeout {
                    operation: "chat_completion".to_string(),
                    timeout_seconds: 600,
                })
            }
        })
        .await;

    assert!(result.is_err());
    assert_eq!(
        attempt_count.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "Timeout errors must short-circuit the retry loop"
    );
    // Variant must survive sanitization for the route handler to map it to 504.
    match result.err().expect("Expected an error") {
        CompletionError::Timeout {
            operation,
            timeout_seconds,
        } => {
            assert_eq!(operation, "chat_completion");
            assert_eq!(timeout_seconds, 600);
        }
        other => panic!("Expected CompletionError::Timeout, got: {:?}", other),
    }
}

#[tokio::test(start_paused = true)]
async fn test_5xx_error_retries_with_exponential_backoff() {
    let (pool, model_id) = pool_with_mock_provider().await;

    let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let count_clone = attempt_count.clone();

    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
            let count = count_clone.clone();
            async move {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Err(CompletionError::HttpError {
                    status_code: 502,
                    message: "Bad gateway".to_string(),
                    is_external: false,
                })
            }
        })
        .await;

    assert!(result.is_err());
    // 5xx should be retried with exponential backoff (4 rounds)
    assert_eq!(
        attempt_count.load(std::sync::atomic::Ordering::Relaxed),
        4,
        "5xx errors should be retried with exponential backoff"
    );
}

#[tokio::test(start_paused = true)]
async fn test_retry_succeeds_on_second_attempt() {
    let (pool, model_id) = pool_with_mock_provider().await;

    let attempt_count = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
    let count_clone = attempt_count.clone();

    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, move |_provider| {
            let count = count_clone.clone();
            async move {
                let n = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n == 0 {
                    Err(CompletionError::CompletionError(
                        "error sending request: connection refused".to_string(),
                    ))
                } else {
                    Ok(())
                }
            }
        })
        .await;

    assert!(result.is_ok(), "Should succeed on retry");
    assert_eq!(attempt_count.load(std::sync::atomic::Ordering::Relaxed), 2,);
}

#[tokio::test]
async fn test_4xx_error_is_sanitized() {
    let (pool, model_id) = pool_with_mock_provider().await;

    let result: Result<ServedProviderResult<()>, _> = pool
        .retry_with_fallback(&model_id, "test_op", None, |_provider| async {
            Err(CompletionError::HttpError {
                status_code: 400,
                message: "Error at http://192.168.0.1:8000/v1/chat/completions".to_string(),
                is_external: false,
            })
        })
        .await;

    assert!(result.is_err());
    let err = result.err().expect("Expected an error");
    match err {
        CompletionError::HttpError { message, .. } => {
            assert!(
                !message.contains("192.168.0.1"),
                "Error message should be sanitized, but contained IP: {}",
                message
            );
            assert!(
                message.contains("[URL_REDACTED]"),
                "Error message should contain redacted URL marker: {}",
                message
            );
        }
        other => panic!("Expected HttpError, got: {:?}", other),
    }
}

/// Verify that when pubkey re-fetch fails for a reused provider (e.g., because
/// the provider's TLS connections are blocked), the provider is evicted from the
/// URL cache so it gets recreated from scratch on the next refresh cycle.
///
/// Regression test for the staging deadlock: when all attestation discovery calls
/// fail during provider creation, block_connections() is called. The blocked
/// provider is cached, and on subsequent refreshes it's "reused" — but the
/// re-fetch goes through the same blocked provider, failing forever.
#[tokio::test]
async fn test_blocked_provider_evicted_from_cache_on_refetch_failure() {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "test-blocked-model".to_string();
    let url = "https://blocked-test.completions.near.ai".to_string();

    // Create a mock provider and register it with pubkeys
    let mock_provider = Arc::new(MockProvider::new());
    pool.register_provider(model_id.clone(), mock_provider.clone())
        .await;

    // Seed the URL cache so it's "reused" on next load
    {
        let mut cache = pool.inference_url_providers.write().await;
        cache.insert(
            url.clone(),
            mock_provider.clone() as Arc<InferenceProviderTrait>,
        );
    }

    // Clear pubkey mappings (simulates initial fetch failure)
    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings.pubkey_to_providers.clear();
    }

    // Now make attestation fail (simulates blocked provider)
    mock_provider.set_fail_attestation(true);

    // Load — the provider is reused, pubkeys are missing, re-fetch fails
    pool.load_inference_url_models(vec![(model_id.clone(), url.clone(), None)], false)
        .await;

    // The URL should have been evicted from the cache
    {
        let cache = pool.inference_url_providers.read().await;
        assert!(
            !cache.contains_key(&url),
            "Blocked provider URL should be evicted from cache after failed re-fetch, \
                 but it's still present. This means the provider will be 'reused' forever \
                 and never recreated."
        );
    }

    // The evicted model should also be removed from model_to_providers
    // so it doesn't serve requests with a blocked provider during this cycle.
    {
        let mappings = pool.provider_mappings.read().await;
        assert!(
            !mappings.model_to_providers.contains_key(&model_id),
            "Evicted model should be removed from model_to_providers"
        );
    }

    // Simulate next refresh cycle — now the URL is not in the cache,
    // so it goes through needs_creation (fresh bootstrap TLS provider).
    // The nearai::Provider creation will fail (test URL not reachable), but
    // the important thing is it was NOT reused from the blocked cache.
    let cache_before = {
        let cache = pool.inference_url_providers.read().await;
        cache.contains_key(&url)
    };
    assert!(
        !cache_before,
        "URL should still be absent from cache before second load"
    );
}

/// A reused provider whose per-URL `FingerprintState` is `Blocked` cannot
/// recover via cumulative discovery (every TLS handshake would be rejected
/// by the pinned verifier). The refresh must detect the Blocked state,
/// short-circuit before making network calls, and evict all three
/// tracking maps so the next cycle creates a fresh Bootstrap provider.
#[tokio::test]
async fn test_reused_provider_with_blocked_fingerprint_state_is_evicted() {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "test-blocked-state-model".to_string();
    let url = "https://blocked-state.completions.near.ai".to_string();

    let mock = Arc::new(MockProvider::new());
    pool.register_provider(model_id.clone(), mock.clone()).await;

    // Seed URL cache, tracked fingerprint state (Blocked), and pubkey
    // mappings — so the reused path has everything it needs and would
    // otherwise not trip the legacy refetch branch.
    {
        let mut cache = pool.inference_url_providers.write().await;
        cache.insert(url.clone(), mock.clone() as Arc<InferenceProviderTrait>);
    }
    {
        let mut states = pool.inference_url_fingerprint_states.write().await;
        states.insert(
            url.clone(),
            Arc::new(std::sync::RwLock::new(FingerprintState::Blocked)),
        );
    }
    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings
            .pubkey_to_providers
            .insert("pretend-pubkey".to_string(), vec![mock.clone()]);
    }

    pool.load_inference_url_models(vec![(model_id.clone(), url.clone(), None)], false)
        .await;

    // Blocked URL evicted from URL cache
    {
        let cache = pool.inference_url_providers.read().await;
        assert!(
            !cache.contains_key(&url),
            "URL with Blocked fingerprint state should be evicted from URL cache"
        );
    }
    // Evicted from fingerprint state map too
    {
        let states = pool.inference_url_fingerprint_states.read().await;
        assert!(
            !states.contains_key(&url),
            "URL with Blocked fingerprint state should be evicted from fingerprint_states map"
        );
    }
    // Model removed from provider mappings
    {
        let mappings = pool.provider_mappings.read().await;
        assert!(
            !mappings.model_to_providers.contains_key(&model_id),
            "Model backed by a Blocked provider should be removed from model_to_providers"
        );
    }
}

// -------------------------------------------------------------------
// Fast-path tests for `PoolBackendVerifier`
//
// The fast path runs an HTTP probe against `/v1/models` and returns
// the client without re-attestation when the TLS handshake succeeds.
// These tests use plain HTTP (the rustls verifier is only consulted
// for HTTPS URLs, so the TLS-pinning layer is short-circuited) and a
// hand-rolled TCP responder — same pattern as
// `crates/inference_providers/src/vllm/mod.rs`. The goal is to verify
// the control flow (Bootstrap → skip fast path; pinned + 200 → return;
// pinned + 5xx → fall back; pinned + hang → time out and fall back),
// not the TLS verifier itself which has its own tests.
// -------------------------------------------------------------------

use inference_providers::spki_verifier::SharedTlsRoots;
use inference_providers::BackendVerifier as _;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Behavior of the mock HTTP server when `/v1/models` is hit.
#[derive(Clone, Copy)]
enum ModelsBehavior {
    /// Reply with the given status code and body.
    Reply(u16, &'static str),
    /// Accept the TCP connection but never reply — exercises the
    /// 5-second probe timeout.
    Hang,
}

struct FastPathTestServer {
    addr: std::net::SocketAddr,
    models_hits: Arc<AtomicUsize>,
    attestation_hits: Arc<AtomicUsize>,
    _acceptor: tokio::task::JoinHandle<()>,
}

/// Spawn a minimal HTTP/1.1 responder. `/v1/attestation/report` always
/// returns 500 (so the slow-path call from the Bootstrap test errors
/// out quickly); `/v1/models` is governed by `models_behavior`.
async fn start_fast_path_server(models_behavior: ModelsBehavior) -> FastPathTestServer {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let models_hits = Arc::new(AtomicUsize::new(0));
    let attestation_hits = Arc::new(AtomicUsize::new(0));
    let m = models_hits.clone();
    let a = attestation_hits.clone();
    let acceptor = tokio::spawn(async move {
        // Sockets that we choose to leave hanging — kept alive so the
        // peer reads "no data yet" rather than an immediate EOF.
        let mut held = Vec::new();
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let mut buf = [0u8; 1024];
            let n = match sock.read(&mut buf).await {
                Ok(n) if n > 0 => n,
                _ => continue,
            };
            let head = String::from_utf8_lossy(&buf[..n.min(256)]);
            let path = head
                .lines()
                .next()
                .and_then(|l| l.split_whitespace().nth(1))
                .unwrap_or("");
            if path.starts_with("/v1/models") {
                m.fetch_add(1, AtomicOrdering::SeqCst);
                match models_behavior {
                    ModelsBehavior::Reply(status, body) => {
                        let resp = format!(
                                "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                        let _ = sock.write_all(resp.as_bytes()).await;
                    }
                    ModelsBehavior::Hang => {
                        held.push(sock);
                    }
                }
            } else if path.starts_with("/v1/attestation") {
                a.fetch_add(1, AtomicOrdering::SeqCst);
                let body = "{\"error\":\"test\"}";
                let resp = format!(
                    "HTTP/1.1 500 X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            }
        }
    });
    FastPathTestServer {
        addr,
        models_hits,
        attestation_hits,
        _acceptor: acceptor,
    }
}

fn pinned_state(fps: &[&str]) -> FingerprintState {
    let mut s = FingerprintState::Bootstrap;
    for fp in fps {
        s.add_fingerprint((*fp).to_string());
    }
    s
}

fn make_verifier(state: FingerprintState) -> PoolBackendVerifier {
    PoolBackendVerifier {
        api_key: None,
        model_name: "test-model".to_string(),
        tls_roots: SharedTlsRoots::load(),
        attestation_verifier: Arc::new(AttestationVerifier::new(HashSet::new(), None, false)),
        fingerprint_state: Arc::new(std::sync::RwLock::new(state)),
        metrics_service: Default::default(),
    }
}

#[tokio::test]
async fn fast_path_returns_client_on_200() {
    let server = start_fast_path_server(ModelsBehavior::Reply(200, "{}")).await;
    let verifier = make_verifier(pinned_state(&["aa", "bb"]));
    let base_url = format!("http://{}", server.addr);
    let result = verifier
        .try_pinned_fast_path(&base_url, pinned_state(&["aa", "bb"]), PINNED_PROBE_TIMEOUT)
        .await;
    assert!(result.is_ok(), "expected Ok, got {result:?}");
    assert_eq!(server.models_hits.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(server.attestation_hits.load(AtomicOrdering::SeqCst), 0);
}

#[tokio::test]
async fn fast_path_returns_err_on_http_5xx() {
    let server = start_fast_path_server(ModelsBehavior::Reply(503, "down")).await;
    let verifier = make_verifier(pinned_state(&["aa"]));
    let base_url = format!("http://{}", server.addr);
    let result = verifier
        .try_pinned_fast_path(&base_url, pinned_state(&["aa"]), PINNED_PROBE_TIMEOUT)
        .await;
    let err = result.expect_err("expected Err on HTTP 503");
    assert!(
        err.contains("503"),
        "err should mention status code, got: {err}"
    );
    assert_eq!(server.models_hits.load(AtomicOrdering::SeqCst), 1);
}

#[tokio::test]
async fn create_verified_client_skips_fast_path_in_bootstrap() {
    // Bootstrap state → fast path must not be invoked, slow path runs
    // instead. We don't care that the slow path fails (mock /v1/attestation
    // returns 500); we only assert which endpoint(s) were hit.
    let server = start_fast_path_server(ModelsBehavior::Reply(200, "{}")).await;
    let verifier = make_verifier(FingerprintState::Bootstrap);
    let base_url = format!("http://{}", server.addr);
    let _ = verifier.create_verified_client(&base_url).await;
    assert_eq!(
        server.models_hits.load(AtomicOrdering::SeqCst),
        0,
        "fast path probe must not run when fingerprint_state is Bootstrap"
    );
    assert!(
        server.attestation_hits.load(AtomicOrdering::SeqCst) >= 1,
        "slow path should have attempted /v1/attestation/report"
    );
}

#[tokio::test]
async fn create_verified_client_uses_fast_path_when_pinned() {
    let server = start_fast_path_server(ModelsBehavior::Reply(200, "{}")).await;
    let verifier = make_verifier(pinned_state(&["aa"]));
    let base_url = format!("http://{}", server.addr);
    let client = verifier
        .create_verified_client(&base_url)
        .await
        .expect("fast path should succeed");
    // Successful fast path means the slow path is never reached.
    assert_eq!(server.models_hits.load(AtomicOrdering::SeqCst), 1);
    assert_eq!(
        server.attestation_hits.load(AtomicOrdering::SeqCst),
        0,
        "slow path must not run when fast path succeeds"
    );
    drop(client);
}

/// A backend that accepts the connection but never replies ends the probe at its
/// budget, and the error message must surface the timeout reason so the fallback debug
/// log is informative.
#[tokio::test]
async fn fast_path_returns_err_on_timeout() {
    assert_eq!(PINNED_PROBE_TIMEOUT, Duration::from_secs(5));
    let server = start_fast_path_server(ModelsBehavior::Hang).await;
    let verifier = make_verifier(pinned_state(&["aa"]));
    let base_url = format!("http://{}", server.addr);
    let start = std::time::Instant::now();
    let result = verifier
        .try_pinned_fast_path(&base_url, pinned_state(&["aa"]), Duration::from_millis(500))
        .await;
    let elapsed = start.elapsed();
    let err = result.expect_err("expected Err on hanging probe");
    assert!(
        err.contains("timed out"),
        "err should mention timeout, got: {err}"
    );
    assert!(
        elapsed < Duration::from_secs(4),
        "probe should give up at its budget, took {elapsed:?}"
    );
    assert_eq!(server.models_hits.load(AtomicOrdering::SeqCst), 1);
}

// ==================== Embeddings Error Propagation Tests ====================

#[tokio::test]
async fn test_embeddings_preserves_http_error_status_code() {
    // Upstream rejects an embedding request with HTTP 400 (e.g. unsupported
    // `dimensions` param). The pool MUST preserve the HttpError variant so
    // the route can return HTTP 400 — not collapse it to RequestFailed,
    // which previously caused every upstream error to surface as HTTP 502.
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "Qwen/Qwen3-Embedding-0.6B".to_string();
    let mock = Arc::new(MockProvider::new_accept_all());
    mock.set_embedding_error_override(Some(inference_providers::EmbeddingError::HttpError {
        status_code: 400,
        message: "dimensions parameter is not supported for this model".to_string(),
    }))
    .await;
    pool.register_provider(model_id.clone(), mock).await;

    let body = bytes::Bytes::from(
        r#"{"model":"Qwen/Qwen3-Embedding-0.6B","input":"hi","dimensions":256}"#,
    );
    let result = pool
        .embeddings(&model_id, body, std::collections::HashMap::new())
        .await;

    match result {
        Err(inference_providers::EmbeddingError::HttpError {
            status_code,
            message,
        }) => {
            assert_eq!(status_code, 400);
            assert!(
                message.contains("dimensions parameter is not supported"),
                "Expected upstream message to be preserved, got: {message}"
            );
        }
        other => panic!("Expected HttpError(400, ...), got: {:?}", other),
    }
}

#[tokio::test]
async fn test_embeddings_request_failed_stays_request_failed() {
    // Non-HTTP errors (e.g. network/connection failure) should still
    // surface as RequestFailed so the route maps them to 502.
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "Qwen/Qwen3-Embedding-0.6B".to_string();
    let mock = Arc::new(MockProvider::new_accept_all());
    mock.set_embedding_error_override(Some(inference_providers::EmbeddingError::RequestFailed(
        "connection reset by peer".to_string(),
    )))
    .await;
    pool.register_provider(model_id.clone(), mock).await;

    let result = pool
        .embeddings(
            &model_id,
            bytes::Bytes::from(r#"{"model":"x","input":"hi"}"#),
            std::collections::HashMap::new(),
        )
        .await;

    match result {
        Err(inference_providers::EmbeddingError::RequestFailed(msg)) => {
            assert!(msg.contains("connection reset"));
        }
        other => panic!("Expected RequestFailed, got: {:?}", other),
    }
}

// ==================== Per-request NEAR→Chutes fallback ====================
//
// These exercise the END-TO-END per-request fallback through
// `chat_completion` (→ `retry_with_fallback_caps`), the behavior a staging
// backend-drain could NOT validate: cloud-api holds sticky keepalive
// connections to NEAR backends, so a model-proxy registry change never makes
// the live request fail. The fallback only triggers on a genuine
// request-level failure, which is deterministic to inject with a mock.

fn fallback_params(model: &str) -> inference_providers::ChatCompletionParams {
    inference_providers::ChatCompletionParams {
        routing: Default::default(),
        request_priority: 0,
        model: model.to_string(),
        messages: vec![inference_providers::ChatMessage {
            reasoning_content: None,
            role: inference_providers::MessageRole::User,
            content: Some(serde_json::Value::String("hello".to_string())),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }],
        max_tokens: None,
        temperature: None,
        top_p: None,
        stop: None,
        stream: Some(false),
        tools: None,
        max_completion_tokens: None,
        n: None,
        frequency_penalty: None,
        presence_penalty: None,
        logit_bias: None,
        logprobs: None,
        top_logprobs: None,
        user: None,
        seed: None,
        tool_choice: None,
        parallel_tool_calls: None,
        metadata: None,
        store: None,
        stream_options: None,
        service_tier: None,
        modalities: None,
        original_request: None,
        upstream_cache_salt: None,
        raw_body: None,
        extra: std::collections::HashMap::new(),
    }
}

/// A retryable NEAR primary failure (upstream 5xx) MUST fall through to the
/// Chutes (Attested3p) provider within the SAME request — the client sees a
/// success, not the NEAR error. Also asserts NEAR is attempted first (it's
/// the primary tier) and that the fallback is immediate (no long backoff
/// before trying the next tier).
#[tokio::test]
async fn near_5xx_falls_back_to_chutes_within_one_request() {
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{CompletionError, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "z-ai/glm-5.1".to_string();

    // NEAR primary: always returns a retryable upstream 5xx.
    let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 503,
        message: "backend overloaded".to_string(),
        is_external: true,
    }))
    .await;

    // Chutes fallback: healthy, returns a recognizable response.
    let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
    chutes
        .when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("served-by-chutes-fallback"))
        .await;

    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    let mut params = fallback_params(&model_id);
    params.request_priority = -2;
    let started = std::time::Instant::now();
    let resp = pool
        .chat_completion(params, "test-hash".to_string())
        .await
        .expect("NEAR 5xx must fall back to Chutes, not fail the client request");
    let elapsed = started.elapsed();

    // NEAR was attempted first (primary tier), not skipped.
    assert!(
        near.last_chat_params().await.is_some(),
        "NEAR (primary) must be attempted before falling back"
    );
    // Chutes actually served the request.
    assert!(
        chutes.last_chat_params().await.is_some(),
        "Chutes must serve the fallback after the NEAR 5xx"
    );
    assert_eq!(near.last_chat_params().await.unwrap().request_priority, -2);
    assert_eq!(
        chutes.last_chat_params().await.unwrap().request_priority,
        -2
    );
    let body = String::from_utf8_lossy(&resp.raw_bytes);
    assert!(
        body.contains("served-by-chutes-fallback"),
        "response must be the Chutes one, got: {body}"
    );
    // Fallback is within the same round (next provider tried immediately) —
    // no client-facing retry/backoff latency.
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "fallback should be immediate, took {elapsed:?}"
    );
}

/// A Tinfoil 401/402/403 (our key or billing) is mapped by the provider to a
/// retryable external 503, so it never short-circuits past Chutes and the
/// client never sees an upstream auth error. This test injects the 503 the
/// provider produces; the real status -> 503 mapping is exercised by
/// `inference_providers::attested::tinfoil::tests::upstream_statuses_map_per_spec`.
#[tokio::test]
async fn tinfoil_auth_failure_falls_through_to_chutes() {
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{CompletionError, ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "z-ai/glm-5.1".to_string();

    let unavailable = || CompletionError::HttpError {
        status_code: 503,
        message: "Tinfoil temporarily unavailable (upstream_auth)".to_string(),
        is_external: true,
    };
    let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 503,
        message: "backend overloaded".to_string(),
        is_external: true,
    }))
    .await;
    let tinfoil = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Tinfoil),
    );
    tinfoil.set_error_override(Some(unavailable())).await;
    let chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    chutes
        .when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("served-by-chutes"))
        .await;

    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                tinfoil.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    // Tinfoil's smaller window sorts it ahead of Chutes (best-fit precedes the
    // Chutes-first source tie-break), so it is attempted first and must fall through.
    pool.set_declared_ctx(&(tinfoil.clone() as Arc<InferenceProviderTrait>), 128_000);
    pool.set_declared_ctx(&(chutes.clone() as Arc<InferenceProviderTrait>), 1_000_000);

    let resp = pool
        .chat_completion(fallback_params(&model_id), "test-hash".to_string())
        .await
        .expect("a Tinfoil auth failure must fall through to Chutes");
    assert!(near.last_chat_params().await.is_some());
    assert!(tinfoil.last_chat_params().await.is_some());
    assert!(chutes.last_chat_params().await.is_some());
    assert!(String::from_utf8_lossy(&resp.raw_bytes).contains("served-by-chutes"));
}

/// When the NEAR primary AND the Chutes fallback both fail with a retryable
/// 5xx, the error must SURFACE to the client — the pool must not invent a
/// false success once every provider is exhausted.
#[tokio::test(start_paused = true)]
async fn all_providers_5xx_surfaces_error() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{CompletionError, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "z-ai/glm-5.1".to_string();
    let err = || CompletionError::HttpError {
        status_code: 503,
        message: "down".to_string(),
        is_external: true,
    };

    let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    near.set_error_override(Some(err())).await;
    let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
    chutes.set_error_override(Some(err())).await;

    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    let result = pool
        .chat_completion(fallback_params(&model_id), "test-hash".to_string())
        .await;
    assert!(
        result.is_err(),
        "all providers failing must surface an error, not a false success"
    );
    // Both tiers were genuinely attempted.
    assert!(near.last_chat_params().await.is_some());
    assert!(chutes.last_chat_params().await.is_some());
}

/// A healthy NEAR primary serves the request itself; the Chutes fallback must
/// NOT be invoked when the primary succeeds (no needless fallback / billing).
#[tokio::test]
async fn healthy_near_serves_without_invoking_chutes() {
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "z-ai/glm-5.1".to_string();

    let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    near.when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("served-by-near-primary"))
        .await;
    let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));

    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    let resp = pool
        .chat_completion(fallback_params(&model_id), "test-hash".to_string())
        .await
        .expect("healthy NEAR must serve");
    let body = String::from_utf8_lossy(&resp.raw_bytes);
    assert!(
        body.contains("served-by-near-primary"),
        "NEAR must serve, got: {body}"
    );
    assert!(
        chutes.last_chat_params().await.is_none(),
        "Chutes must NOT be invoked when the NEAR primary succeeds"
    );
}

/// nearai/cloud-api#797: a NEAR provider that returns a "model not found"
/// 4xx (OpenAI-compatible engines do this for an unrecognized model id, e.g.
/// a renamed canonical the backend hasn't picked up) must fall through to the
/// Chutes fallback — NOT fast-return as a client error. Both 404 and 400
/// phrasings are exercised.
#[tokio::test]
async fn near_model_not_found_falls_back_to_chutes() {
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{CompletionError, ProviderTier};

    for (status_code, message) in [
        (404u16, "The model `z-ai/glm-5.1` does not exist."),
        (400u16, "The model `z-ai/glm-5.1` does not exist."),
    ] {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        near.set_error_override(Some(CompletionError::HttpError {
            status_code,
            message: message.to_string(),
            is_external: true,
        }))
        .await;

        let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("served-by-chutes-fallback"))
            .await;

        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }

        let resp = pool
            .chat_completion(fallback_params(&model_id), "test-hash".to_string())
            .await
            .unwrap_or_else(|e| {
                panic!("NEAR {status_code} model-not-found must fall back to Chutes, got: {e}")
            });
        assert!(
            near.last_chat_params().await.is_some(),
            "NEAR must be attempted first ({status_code})"
        );
        assert!(
            chutes.last_chat_params().await.is_some(),
            "Chutes must serve after NEAR model-not-found ({status_code})"
        );
        let body = String::from_utf8_lossy(&resp.raw_bytes);
        assert!(
            body.contains("served-by-chutes-fallback"),
            "response must be Chutes's ({status_code}), got: {body}"
        );
    }
}

/// A "model not found" 404 from one NEAR provider must fall through to another NEAR
/// provider of the same model within the same request.
#[tokio::test]
async fn near_model_not_found_falls_through_to_second_near_provider() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{CompletionError, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "z-ai/glm-5.1".to_string();

    let missing = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    missing
        .set_error_override(Some(CompletionError::HttpError {
            status_code: 404,
            message: "model not found".to_string(),
            is_external: true,
        }))
        .await;
    let serving = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                missing.clone() as Arc<InferenceProviderTrait>,
                serving.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    pool.chat_completion(fallback_params(&model_id), "test-hash".to_string())
        .await
        .expect("model-not-found must fall through to the second NEAR provider");
    assert!(missing.last_chat_params().await.is_some());
    assert!(serving.last_chat_params().await.is_some());
}

/// A negative request priority must not change the order in which providers are tried.
#[tokio::test(start_paused = true)]
async fn request_priority_does_not_change_provider_order() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{CompletionError, ProviderTier};

    const SMALL: usize = 0;
    const LARGE: usize = 1;
    const THIRD_PARTY: usize = 2;
    let model = "z-ai/glm-5.3-flash".to_string();

    for (prompt_bytes, order) in [
        (5, [SMALL, LARGE, THIRD_PARTY]),
        (1_200_000, [LARGE, THIRD_PARTY, SMALL]),
    ] {
        for request_priority in [0, -2] {
            // With the first `failing` providers down, exactly those and the next one
            // in the order are tried.
            for failing in 0..order.len() {
                let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
                let mocks = [
                    ProviderTier::Near,
                    ProviderTier::Near,
                    ProviderTier::Attested3p,
                ]
                .map(|tier| Arc::new(MockProvider::new_accept_all().with_tier(tier)));
                for &i in &order[..failing] {
                    mocks[i]
                        .set_error_override(Some(CompletionError::HttpError {
                            status_code: 503,
                            message: "backend overloaded".to_string(),
                            is_external: true,
                        }))
                        .await;
                }
                pool.provider_mappings
                    .write()
                    .await
                    .model_to_providers
                    .insert(
                        model.clone(),
                        [LARGE, THIRD_PARTY, SMALL]
                            .map(|i| mocks[i].clone() as Arc<InferenceProviderTrait>)
                            .to_vec(),
                    );
                {
                    let mut states = pool
                        .provider_load_state
                        .write()
                        .unwrap_or_else(|e| e.into_inner());
                    for (i, capacity) in [(SMALL, 262_144), (LARGE, 1_048_576)] {
                        states
                            .entry(Arc::as_ptr(&mocks[i]) as *const () as usize)
                            .or_default()
                            .max_context_tokens = Some(capacity);
                    }
                }

                let mut params = fallback_params(&model);
                params.request_priority = request_priority;
                params.messages[0].content =
                    Some(serde_json::Value::String("a".repeat(prompt_bytes)));
                pool.chat_completion(params, "test-hash".to_string())
                    .await
                    .expect("a healthy provider remains");

                for (position, &i) in order.iter().enumerate() {
                    assert_eq!(
                        mocks[i].last_chat_params().await.is_some(),
                        position <= failing,
                        "priority={request_priority} bytes={prompt_bytes} \
                             failing={failing} position={position}"
                    );
                }
            }
        }
    }
}

#[test]
fn context_length_exceeded_matcher_covers_engine_phrasings_only() {
    for (status, msg, expect) in [
        // vLLM/OpenAI-compatible phrasing.
        (
            400u16,
            "This model's maximum context length is 262144 tokens.",
            true,
        ),
        // SGLang phrasings.
        (
            400,
            "the input (300000 tokens) is longer than the model's context length (262144 tokens)",
            true,
        ),
        (
            400,
            "Requested input length 300000 exceeds the maximum allowed",
            true,
        ),
        (400, "max_tokens exceeds the model's context length", true),
        // Same wording on a non-400 must not match (5xx has its own path).
        (503, "maximum context length", false),
        // Unrelated 400s must not match.
        (
            400,
            "Invalid value for 'temperature': must be between 0 and 2",
            false,
        ),
        (400, "The model `x` does not exist.", false),
    ] {
        assert_eq!(
            InferenceProviderPool::is_context_length_exceeded_error(status, msg),
            expect,
            "status={status} msg={msg}"
        );
    }
}

/// Context routing: a 400 whose body says the input exceeds THIS
/// backend's context window must fall through to the next provider (a
/// bigger-window sibling or the Chutes fallback) instead of fast-returning
/// — an under-estimated long request self-heals. Covers both the vLLM and
/// SGLang phrasings.
#[tokio::test]
async fn near_context_length_400_falls_through_to_bigger_provider() {
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{CompletionError, ProviderTier};

    for message in [
            "This model's maximum context length is 262144 tokens. However, you requested 300000 tokens. Please reduce the length of the messages or completion.",
            "the input (300000 tokens) is longer than the model's context length (262144 tokens)",
            "Requested input length 300000 exceeds the maximum allowed",
        ] {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            let model_id = "z-ai/glm-5.2".to_string();

            let small = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
            small.set_error_override(Some(CompletionError::HttpError {
                status_code: 400,
                message: message.to_string(),
                is_external: true,
            }))
            .await;

            let large = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
            large.when(RequestMatcher::Any)
                .respond_with(ResponseTemplate::new("served-by-large-window"))
                .await;

            {
                let mut m = pool.provider_mappings.write().await;
                m.model_to_providers.insert(
                    model_id.clone(),
                    vec![
                        small.clone() as Arc<InferenceProviderTrait>,
                        large.clone() as Arc<InferenceProviderTrait>,
                    ],
                );
            }
            // The fall-through requires a sibling with a strictly larger
            // DECLARED window — declare both providers' capacities.
            {
                let mut states = pool
                    .provider_load_state
                    .write()
                    .unwrap_or_else(|e| e.into_inner());
                states
                    .entry(Arc::as_ptr(&small) as *const () as usize)
                    .or_default()
                    .max_context_tokens = Some(262_144);
                states
                    .entry(Arc::as_ptr(&large) as *const () as usize)
                    .or_default()
                    .max_context_tokens = Some(1_048_576);
            }

            let resp = pool
                .chat_completion(fallback_params(&model_id), "test-hash".to_string())
                .await
                .unwrap_or_else(|e| {
                    panic!("context-length 400 must fall through to the bigger provider, got: {e} (message: {message})")
                });
            let body = String::from_utf8_lossy(&resp.raw_bytes);
            assert!(
                body.contains("served-by-large-window"),
                "response must come from the bigger-window sibling, got: {body}"
            );
            // Not a health signal: the smaller-window provider's failure counter must not move.
            let counts = pool
                .provider_failure_counts
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let small_ptr = Arc::as_ptr(&small) as *const () as usize;
            assert_eq!(
                counts.get(&small_ptr).copied().unwrap_or(0),
                0,
                "context-length 400 must not bump the failure counter"
            );
        }
}

/// Guard for existing models (e.g. GLM-5.1 + a Chutes fallback with no
/// declared window): a context-length 400 with NO strictly-larger
/// declared sibling must keep today's fast-return — no full-payload
/// re-upload to a fallback that can't fit the request either, and the
/// engine's actionable error stays the terminal one.
#[tokio::test]
async fn context_length_400_without_bigger_sibling_fast_returns() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{CompletionError, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "zai-org/GLM-5.1-FP8".to_string();

    let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 400,
        message: "This model's maximum context length is 202752 tokens.".to_string(),
        is_external: true,
    }))
    .await;
    let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));

    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }
    // NEAR declares its window; Chutes declares none (unknown ≠ larger).
    {
        let mut states = pool
            .provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        states
            .entry(Arc::as_ptr(&near) as *const () as usize)
            .or_default()
            .max_context_tokens = Some(202_752);
    }

    let result = pool
        .chat_completion(fallback_params(&model_id), "test-hash".to_string())
        .await;
    assert!(result.is_err(), "context-length 400 must propagate");
    assert!(
        chutes.last_chat_params().await.is_none(),
        "no fall-through without a strictly larger declared window"
    );
}

/// A context-length 400 falling through from the smaller-window provider
/// must not clobber an earlier RETRYABLE error from the capable one: a
/// long request whose larger-window provider 503s (queue full) and whose
/// smaller-window one then 400s must terminate with the retryable 503 —
/// the request is genuinely servable once the larger one drains — not a
/// misleading "maximum context length" client error that would stop the
/// caller from retrying.
#[tokio::test(start_paused = true)]
async fn context_400_fall_through_does_not_clobber_retryable_error() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{CompletionError, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "z-ai/glm-5.2".to_string();

    let large = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    large
        .set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "queue full".to_string(),
            is_external: true,
        }))
        .await;
    let small = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    small
        .set_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "This model's maximum context length is 262144 tokens.".to_string(),
            is_external: true,
        }))
        .await;

    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                small.clone() as Arc<InferenceProviderTrait>,
                large.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }
    {
        let mut states = pool
            .provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        states
            .entry(Arc::as_ptr(&small) as *const () as usize)
            .or_default()
            .max_context_tokens = Some(262_144);
        states
            .entry(Arc::as_ptr(&large) as *const () as usize)
            .or_default()
            .max_context_tokens = Some(1_048_576);
    }

    // ~1.2MB of text → the internally-computed requirement (~360k) puts
    // the larger-window provider first: order [large(503), small(400)].
    let mut params = fallback_params(&model_id);
    params.messages[0].content = Some(serde_json::Value::String("a".repeat(1_200_000)));

    let err = pool
        .chat_completion(params, "test-hash".to_string())
        .await
        .expect_err("both providers fail");
    assert!(
        small.last_chat_params().await.is_some(),
        "the smaller-window provider must have been tried via the fall-through"
    );
    match err {
        CompletionError::HttpError { status_code, .. } => assert_eq!(
            status_code, 503,
            "the retryable 503 must be the terminal error, not the smaller-window 400"
        ),
        other => panic!("expected the larger-window provider's HttpError(503), got: {other}"),
    }
}

/// The requirement refinement only activates for models whose providers
/// declare ≥2 distinct capacities — for every other model the hint is
/// left exactly as the caller set it (byte-identical routing). For
/// multi-capacity models the hint becomes
/// ceil(countable × safety_factor) + overhead (never `max_tokens`),
/// computed from the request itself (whatever the incoming hint was).
#[tokio::test]
async fn refine_context_requirement_gates_on_multi_capacity() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model = "z-ai/glm-5.2".to_string();

    let small: Arc<InferenceProviderTrait> =
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
    let large: Arc<InferenceProviderTrait> =
        Arc::new(MockProvider::new().with_tier(ProviderTier::Near));
    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers
            .insert(model.clone(), vec![small.clone(), large.clone()]);
    }

    // 400k bytes of text → countable = 100_000 tokens; 1 message → 4
    // tokens overhead; max_tokens 8_000 is ignored.
    let mut params = fallback_params(&model);
    params.messages[0].content = Some(serde_json::Value::String("a".repeat(400_000)));
    params.max_tokens = Some(8_000);

    // Homogeneous capacities: refinement must leave the hint untouched
    // (both the None non-streaming form and a caller-set estimate).
    {
        let mut states = pool
            .provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        for p in [&small, &large] {
            states
                .entry(Arc::as_ptr(p) as *const () as usize)
                .or_default()
                .max_context_tokens = Some(262_144);
        }
    }
    let mut hints = ChatRoutingHints::default();
    pool.refine_context_requirement(&model, &params, &mut hints)
        .await;
    assert_eq!(
        hints.estimated_tokens, None,
        "single-capacity model: hint must stay untouched"
    );

    // Heterogeneous capacities: requirement computed from the request.
    {
        let mut states = pool
            .provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        states
            .entry(Arc::as_ptr(&large) as *const () as usize)
            .or_default()
            .max_context_tokens = Some(1_048_576);
    }
    let mut hints = ChatRoutingHints::default();
    pool.refine_context_requirement(&model, &params, &mut hints)
        .await;
    assert_eq!(
        hints.estimated_tokens,
        Some((100_000f64 * context_routing::safety_factor()).ceil() as u32 + 4),
        "multi-capacity model: requirement = ceil(countable × factor) + overhead"
    );
}

// ==================== Tier ranks above latency (spec §3.8) ====================

impl InferenceProviderPool {
    /// Seed a warmed-up TTFT EWMA for `p`.
    fn seed_ttft(&self, p: &Arc<InferenceProviderTrait>, ewma_ms: f64) {
        let mut states = self
            .provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let s = states
            .entry(Arc::as_ptr(p) as *const () as usize)
            .or_default();
        s.ttft_samples = TTFT_WARMUP_SAMPLES;
        s.ttft_ewma_ms = ewma_ms;
    }

    /// Seed a consecutive-failure count for `p`.
    fn seed_failures(&self, p: &Arc<InferenceProviderTrait>, failures: u32) {
        self.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(Arc::as_ptr(p) as *const () as usize, failures);
    }

    /// Declare a context window for `p`.
    fn set_declared_ctx(&self, p: &Arc<InferenceProviderTrait>, ctx: u32) {
        self.provider_load_state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .entry(Arc::as_ptr(p) as *const () as usize)
            .or_default()
            .max_context_tokens = Some(ctx);
    }
}

/// A pool serving `model` from the given (tier, declared ctx) providers,
/// registered in order.
async fn tiered_pool(
    model: &str,
    specs: &[(inference_providers::ProviderTier, Option<u32>)],
) -> (
    InferenceProviderPool,
    Vec<Arc<inference_providers::mock::MockProvider>>,
) {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let providers: Vec<Arc<MockProvider>> = specs
        .iter()
        .map(|(tier, _)| Arc::new(MockProvider::new_accept_all().with_tier(*tier)))
        .collect();
    let as_trait: Vec<Arc<InferenceProviderTrait>> = providers
        .iter()
        .map(|p| p.clone() as Arc<InferenceProviderTrait>)
        .collect();
    pool.provider_mappings
        .write()
        .await
        .model_to_providers
        .insert(model.to_string(), as_trait.clone());
    for (p, (_, ctx)) in as_trait.iter().zip(specs) {
        if let Some(ctx) = ctx {
            pool.set_declared_ctx(p, *ctx);
        }
    }
    (pool, providers)
}

fn as_trait(p: &Arc<inference_providers::mock::MockProvider>) -> Arc<InferenceProviderTrait> {
    p.clone() as Arc<InferenceProviderTrait>
}

async fn pool_with_near_and_chutes(
    model: &str,
) -> (
    InferenceProviderPool,
    Arc<InferenceProviderTrait>,
    Arc<InferenceProviderTrait>,
) {
    use inference_providers::ProviderTier::{Attested3p, Near};
    let (pool, p) = tiered_pool(model, &[(Near, None), (Attested3p, None)]).await;
    (pool, as_trait(&p[0]), as_trait(&p[1]))
}

async fn pool_with_near_and_two_backups(
    model: &str,
    ctx1: Option<u32>,
    ctx2: Option<u32>,
) -> (
    InferenceProviderPool,
    Arc<InferenceProviderTrait>,
    Arc<InferenceProviderTrait>,
    Arc<InferenceProviderTrait>,
) {
    use inference_providers::ProviderTier::{Attested3p, Near};
    let (pool, p) = tiered_pool(
        model,
        &[(Near, None), (Attested3p, ctx1), (Attested3p, ctx2)],
    )
    .await;
    (pool, as_trait(&p[0]), as_trait(&p[1]), as_trait(&p[2]))
}

/// Latency demotion compares a provider only with its own tier, and never drops a NEAR
/// provider behind a third party.
#[tokio::test]
async fn latency_demotion_reorders_only_within_a_tier() {
    use inference_providers::ProviderTier::{self, Attested3p, Near};
    struct Row<'a> {
        name: &'a str,
        /// (tier, time to first token in ms), in registration order.
        providers: &'a [(ProviderTier, f64)],
        /// Indices into `providers`.
        order: &'a [usize],
    }
    // The slow NEAR provider is registered first, so only demotion can put it second.
    let rows = [
        Row {
            name: "slow NEAR replica behind its fast sibling",
            providers: &[(Near, 3000.0), (Near, 200.0)],
            order: &[1, 0],
        },
        // With one global baseline (100ms) both NEAR providers would be demoted, tie
        // and rotate.
        Row {
            name: "the baseline is per tier",
            providers: &[(Near, 3000.0), (Near, 700.0), (Attested3p, 100.0)],
            order: &[1, 0, 2],
        },
        Row {
            name: "demoted NEAR still precedes a healthy 3P",
            providers: &[(Near, 3000.0), (Near, 200.0), (Attested3p, 100.0)],
            order: &[1, 0, 2],
        },
    ];
    for row in rows {
        let name = row.name;
        let specs: Vec<_> = row.providers.iter().map(|(t, _)| (*t, None)).collect();
        let (pool, p) = tiered_pool("m-lat", &specs).await;
        let providers: Vec<_> = p.iter().map(as_trait).collect();
        for (provider, (_, ttft)) in providers.iter().zip(row.providers) {
            pool.seed_ttft(provider, *ttft);
        }
        for _ in 0..4 {
            let order = pool
                .get_providers_with_fallback("m-lat", None, &ChatRoutingHints::default())
                .await
                .unwrap();
            assert_eq!(order.len(), row.order.len(), "{name}");
            for (position, index) in row.order.iter().enumerate() {
                assert!(
                    Arc::ptr_eq(&order[position], &providers[*index]),
                    "{name}: position {position}"
                );
            }
        }
    }
}

#[tokio::test]
async fn latency_cold_tier_never_demoted() {
    use inference_providers::ProviderTier::{Attested3p, Near};
    // (a) A warmed NEAR next to a cold NEAR (no samples): the warmed one is
    // its own tier minimum, so nothing is demoted and the pair keeps
    // rotating (both appear first across calls).
    let (pool, p) = tiered_pool("m-cold-a", &[(Near, None), (Near, None)]).await;
    let warm = as_trait(&p[0]);
    pool.seed_ttft(&warm, 3000.0);
    let mut leaders = Vec::new();
    for _ in 0..4 {
        let order = pool
            .get_providers_with_fallback("m-cold-a", None, &ChatRoutingHints::default())
            .await
            .unwrap();
        leaders.push(Arc::ptr_eq(&order[0], &warm));
    }
    assert!(
        leaders.contains(&true) && leaders.contains(&false),
        "warm and cold NEAR must stay tied and rotate, got {leaders:?}"
    );

    // (b) A warmed NEAR next to a cold Attested3p: NEAR stays first.
    let (pool, p) = tiered_pool("m-cold-b", &[(Attested3p, None), (Near, None)]).await;
    let (cold_3p, warm_near) = (as_trait(&p[0]), as_trait(&p[1]));
    pool.seed_ttft(&warm_near, 3000.0);
    for _ in 0..4 {
        let order = pool
            .get_providers_with_fallback("m-cold-b", None, &ChatRoutingHints::default())
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&order[0], &warm_near));
        assert!(Arc::ptr_eq(&order[1], &cold_3p));
    }
}

/// End-to-end through the retry loop: a latency-demoted-looking NEAR
/// (slow, but the only NEAR) must serve the request, not a faster
/// Attested3p backup, and the result must not be attributed as fallback.
#[tokio::test]
async fn chat_completion_keeps_slow_near_ahead_of_attested_backup() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "m-e2e-slow-near".to_string();
    let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    let backup = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
    let near_dyn = as_trait(&near);
    let backup_dyn = as_trait(&backup);
    pool.register_provider(model_id.clone(), near_dyn.clone())
        .await;
    pool.register_pinned_provider(model_id.clone(), backup_dyn.clone(), None)
        .await;
    pool.seed_ttft(&near_dyn, 3000.0);
    pool.seed_ttft(&backup_dyn, 100.0);

    let served = pool
        .chat_completion_stream_with_attribution(
            fallback_params(&model_id),
            "slow-near".to_string(),
            ChatRoutingHints::default(),
        )
        .await
        .expect("slow NEAR must still serve");
    assert!(near.last_chat_params().await.is_some());
    assert!(
        backup.last_chat_params().await.is_none(),
        "faster attested backup must not serve while NEAR is available"
    );
    assert!(!served.provider_attribution.served_via_fallback);
}

#[tokio::test]
async fn hard_demoted_near_lets_3p_lead() {
    let (pool, near, chutes) = pool_with_near_and_chutes("m-lat-4").await;
    pool.seed_failures(&near, 10); // MAX_CONSECUTIVE_FAILURES
    let order = pool
        .get_providers_with_fallback("m-lat-4", None, &ChatRoutingHints::default())
        .await
        .unwrap();
    assert_eq!(order.len(), 2);
    assert!(Arc::ptr_eq(&order[0], &chutes));
    assert!(Arc::ptr_eq(&order[1], &near));
}

#[tokio::test]
async fn equal_window_backups_keep_registration_order_behind_near() {
    let (pool, near, b1, b2) =
        pool_with_near_and_two_backups("m-tie", Some(262_144), Some(262_144)).await;
    for _ in 0..4 {
        let order = pool
            .get_providers_with_fallback("m-tie", None, &ChatRoutingHints::default())
            .await
            .unwrap();
        assert!(Arc::ptr_eq(&order[0], &near));
        assert!(Arc::ptr_eq(&order[1], &b1));
        assert!(Arc::ptr_eq(&order[2], &b2));
    }
}

#[tokio::test]
async fn distinct_backup_windows_route_oversized_to_fitting_backup() {
    let (pool, near, b1, b2) =
        pool_with_near_and_two_backups("m-ref", Some(262_144), Some(1_048_576)).await;
    pool.set_declared_ctx(&near, 131_072);
    let hints = ChatRoutingHints {
        estimated_tokens: Some(500_000),
        ..Default::default()
    };
    let order = pool
        .get_providers_with_fallback("m-ref", None, &hints)
        .await
        .unwrap();
    assert_eq!(order.len(), 3);
    assert!(Arc::ptr_eq(&order[0], &b2));
    assert!(Arc::ptr_eq(&order[1], &near));
    assert!(Arc::ptr_eq(&order[2], &b1));
}

/// A pool serving `model` from NEAR mock providers with the given
/// declared capacities, in that registration order.
async fn capacity_pool(
    model: &str,
    caps: &[u32],
) -> (
    InferenceProviderPool,
    Vec<Arc<inference_providers::mock::MockProvider>>,
) {
    let specs: Vec<_> = caps
        .iter()
        .map(|c| (inference_providers::ProviderTier::Near, Some(*c)))
        .collect();
    tiered_pool(model, &specs).await
}

/// `fallback_params` with `bytes` of text (countable = bytes / 4).
fn sized_params(model: &str, bytes: usize) -> inference_providers::ChatCompletionParams {
    let mut params = fallback_params(model);
    params.messages[0].content = Some(serde_json::Value::String("a".repeat(bytes)));
    params
}

/// The expected prompt tokens of `sized_params` (one message: 4 tokens
/// of template overhead).
fn heuristic_requirement(bytes: usize) -> u64 {
    ((bytes / 4) as f64 * context_routing::safety_factor()).ceil() as u64 + 4
}

async fn served_routing(
    provider: &inference_providers::mock::MockProvider,
) -> inference_providers::RoutingContext {
    provider
        .last_chat_params()
        .await
        .expect("provider was called")
        .routing
}

/// Output length never enters routing: a short prompt with a huge
/// `max_tokens` keeps its prompt-only estimate and stays on the smaller window.
#[tokio::test]
async fn max_tokens_does_not_change_provider_order() {
    let model = "z-ai/glm-5.3-flash";
    let (pool, providers) = capacity_pool(model, &[100_000, 1_048_576]).await;
    let (small, large) = (&providers[0], &providers[1]);

    let mut params = sized_params(model, 4_000);
    params.max_tokens = Some(900_000);
    params.max_completion_tokens = Some(900_000);
    let mut hints = ChatRoutingHints::default();
    pool.apply_context_routing(model, &mut params, &mut hints)
        .await;
    let prompt = heuristic_requirement(4_000);
    assert_eq!(hints.estimated_tokens.map(u64::from), Some(prompt));
    assert_eq!(params.routing.prompt_tokens, Some(prompt));

    let _stream = pool
        .chat_completion_stream(params, "h".to_string(), ChatRoutingHints::default())
        .await
        .expect("served");
    assert!(
        small.last_chat_params().await.is_some(),
        "a short prompt sorts the smaller window first"
    );
    assert!(
        large.last_chat_params().await.is_none(),
        "max_tokens must not push a short prompt to the larger window"
    );
}

/// Routing never asks a backend for a token count (the trait has no such
/// method): a prompt right at the smaller capacity is sized by the byte
/// estimate alone, with no band or factor switch around the boundary.
#[tokio::test]
async fn routing_never_calls_count_tokens() {
    let model = "z-ai/glm-5.3-flash";
    let (pool, _providers) = capacity_pool(model, &[100_000, 1_048_576]).await;
    for bytes in [280_000usize, 330_000, 400_000] {
        let mut params = sized_params(model, bytes);
        let mut hints = ChatRoutingHints::default();
        pool.apply_context_routing(model, &mut params, &mut hints)
            .await;
        let prompt = heuristic_requirement(bytes);
        assert_eq!(hints.estimated_tokens.map(u64::from), Some(prompt));
        assert_eq!(params.routing.prompt_tokens, Some(prompt));
    }
}

/// The model's one provider takes a request of any length its window
/// holds: there is no size boundary that routes or refuses it.
#[tokio::test]
async fn the_only_provider_serves_a_long_request() {
    let model = "z-ai/glm-5.3-flash";
    let (pool, providers) = capacity_pool(model, &[1_048_576]).await;

    // About 500k tokens of input.
    pool.chat_completion(sized_params(model, 2_000_000), "h".to_string())
        .await
        .expect("served");
    assert!(providers[0].last_chat_params().await.is_some());
}

/// Every model gets its routing context: there is no allow-list.
#[tokio::test]
async fn any_model_gets_routing_context() {
    let model = "acme/any-new-model";
    let (pool, providers) = capacity_pool(model, &[262_144, 1_048_576]).await;

    let _stream = pool
        .chat_completion_stream(
            sized_params(model, 1_200_000),
            "h".to_string(),
            ChatRoutingHints::default(),
        )
        .await
        .expect("served");
    let ctx = served_routing(&providers[1]).await;
    assert_eq!(ctx.prompt_tokens, Some(heuristic_requirement(1_200_000)));
}

#[tokio::test]
async fn non_streaming_path_sets_routing_context() {
    let model = "z-ai/glm-5.3-flash";
    let (pool, providers) = capacity_pool(model, &[100_000, 1_048_576]).await;

    let mut params = sized_params(model, 400_000);
    // The service's affinity survives the pool's context.
    params.routing.legacy_session_affinity =
        Some(inference_providers::AffinityKey::from_bytes([1; 16]));
    pool.chat_completion(params, "h".to_string())
        .await
        .expect("served");
    let ctx = served_routing(&providers[1]).await;
    assert_eq!(ctx.prompt_tokens, Some(heuristic_requirement(400_000)));
    assert_eq!(
        ctx.legacy_session_affinity
            .map(|key| key.legacy_route_key()),
        Some(0x0101_0101_0101_0101)
    );
}

/// Refine and the routing context share one formula: the tier sort's
/// requirement is the context's `prompt_tokens`.
#[tokio::test]
async fn refine_and_routing_context_share_one_requirement() {
    let model = "z-ai/glm-5.3-flash";
    let (pool, _providers) = capacity_pool(model, &[100_000, 1_048_576]).await;
    let mut params = sized_params(model, 400_000);
    params.max_completion_tokens = Some(3_000);
    let mut hints = ChatRoutingHints::default();
    pool.apply_context_routing(model, &mut params, &mut hints)
        .await;
    assert_eq!(
        hints.estimated_tokens.map(u64::from),
        params.routing.prompt_tokens
    );
}

/// `register_pinned_provider` records the declared context
/// window (the catalog row's context_length) so capacity ordering sees it.
#[tokio::test]
async fn pinned_secondary_provider_records_declared_capacity() {
    use inference_providers::mock::MockProvider;
    use inference_providers::ProviderTier;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let chutes: Arc<InferenceProviderTrait> =
        Arc::new(MockProvider::new().with_tier(ProviderTier::Attested3p));
    pool.register_pinned_provider("z-ai/glm-5.2".to_string(), chutes.clone(), Some(1_048_576))
        .await;

    let states = pool
        .provider_load_state
        .read()
        .unwrap_or_else(|e| e.into_inner());
    let cap = states
        .get(&(Arc::as_ptr(&chutes) as *const () as usize))
        .and_then(|s| s.max_context_tokens);
    assert_eq!(cap, Some(1_048_576));
}

/// Guard against over-reaching the #797 fix: a GENUINE client 4xx (bad
/// params, not model-not-found) must still fast-return without trying the
/// fallback — retrying an invalid request on Chutes would only waste it.
#[tokio::test]
async fn genuine_client_4xx_does_not_fall_back() {
    use inference_providers::mock::MockProvider;
    use inference_providers::{CompletionError, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "z-ai/glm-5.1".to_string();

    // NOTE: deliberately NOT a context-length message — those now fall
    // through to a bigger-window sibling (see
    // `near_context_length_400_falls_through_to_bigger_provider`).
    let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 400,
        message: "Invalid value for 'temperature': must be between 0 and 2".to_string(),
        is_external: true,
    }))
    .await;
    let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));

    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    let result = pool
        .chat_completion(fallback_params(&model_id), "test-hash".to_string())
        .await;
    assert!(result.is_err(), "a genuine client 4xx must propagate");
    assert!(
        chutes.last_chat_params().await.is_none(),
        "Chutes must NOT be tried for a genuine client 4xx"
    );
}

/// Observability: the pool emits `cloud_api.provider.requests` tagged with the
/// serving tier and a `fallback` flag, so dashboards can see Chutes-served
/// traffic and the NEAR→fallback rate. A NEAR-5xx→Chutes request must record
/// `provider_tier:attested_3p, fallback:true`; a healthy NEAR primary must
/// record `provider_tier:near, fallback:false`.
#[tokio::test]
async fn provider_requests_metric_tags_tier_and_fallback() {
    use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
    use crate::metrics::consts::METRIC_PROVIDER_REQUESTS;
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{CompletionError, ProviderTier};

    // Helper: run one request through a pool wired with capturing metrics and
    // return the recorded provider-requests tag sets.
    async fn served_tags(near_fails: bool) -> Vec<Vec<String>> {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let metrics = Arc::new(CapturingMetricsService::new());
        pool.set_metrics_service(metrics.clone());
        let model_id = "z-ai/glm-5.1".to_string();

        let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
        if near_fails {
            near.set_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "overloaded".to_string(),
                is_external: true,
            }))
            .await;
        } else {
            near.when(RequestMatcher::Any)
                .respond_with(ResponseTemplate::new("near"))
                .await;
        }
        let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
        chutes
            .when(RequestMatcher::Any)
            .respond_with(ResponseTemplate::new("chutes"))
            .await;
        {
            let mut m = pool.provider_mappings.write().await;
            m.model_to_providers.insert(
                model_id.clone(),
                vec![
                    near.clone() as Arc<InferenceProviderTrait>,
                    chutes.clone() as Arc<InferenceProviderTrait>,
                ],
            );
        }
        pool.chat_completion(fallback_params(&model_id), "h".to_string())
            .await
            .expect("served");

        metrics
            .get_metrics()
            .into_iter()
            .filter(|m| m.name == METRIC_PROVIDER_REQUESTS)
            .inspect(|m| assert!(matches!(m.value, MetricValue::Count(1))))
            .map(|m| m.tags)
            .collect()
    }

    let fb = served_tags(true).await;
    assert_eq!(fb.len(), 1, "exactly one provider-requests metric");
    assert_eq!(
        fb[0],
        vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:attested_3p".to_string(),
            "fallback:true".to_string(),
            "operation:chat_completion".to_string(),
            // No declared capacities and no size constraint in this setup.
            "provider_ctx:unbounded".to_string(),
        ]
    );

    let primary = served_tags(false).await;
    assert_eq!(primary.len(), 1, "exactly one provider-requests metric");
    assert_eq!(
        primary[0],
        vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:near".to_string(),
            "fallback:false".to_string(),
            "operation:chat_completion".to_string(),
            "provider_ctx:unbounded".to_string(),
        ]
    );
}

#[tokio::test]
async fn provider_attempts_metric_records_success_attempt() {
    use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
    use crate::metrics::consts::METRIC_PROVIDER_ATTEMPTS;
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let metrics = Arc::new(CapturingMetricsService::new());
    pool.set_metrics_service(metrics.clone());
    let model_id = "z-ai/glm-5.1".to_string();

    let near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    near.when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("near-success"))
        .await;

    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings.model_to_providers.insert(
            model_id.clone(),
            vec![near.clone() as Arc<InferenceProviderTrait>],
        );
    }

    pool.chat_completion(fallback_params(&model_id), "h".to_string())
        .await
        .expect("NEAR primary should serve");

    let attempt_metrics: Vec<_> = metrics
        .get_metrics()
        .into_iter()
        .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
        .inspect(|metric| assert!(matches!(metric.value, MetricValue::Count(1))))
        .collect();
    assert_eq!(
        attempt_metrics.len(),
        1,
        "exactly one provider-attempt metric"
    );
    assert_eq!(
        attempt_metrics[0].tags,
        vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:near".to_string(),
            "provider_type:vllm".to_string(),
            "fallback:false".to_string(),
            "operation:chat_completion".to_string(),
            "attempt_result:success".to_string(),
            "retry_decision:none".to_string(),
            "retry_round:0".to_string(),
            "attempt_index:1".to_string(),
        ]
    );
}

#[tokio::test]
async fn provider_attempts_metric_records_failed_retry_and_chutes_success() {
    use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
    use crate::metrics::consts::METRIC_PROVIDER_ATTEMPTS;
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{CompletionError, ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let metrics = Arc::new(CapturingMetricsService::new());
    pool.set_metrics_service(metrics.clone());
    let model_id = "z-ai/glm-5.1".to_string();

    let near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 503,
        message: "overloaded".to_string(),
        is_external: true,
    }))
    .await;

    let chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    chutes
        .when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("chutes-success"))
        .await;

    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    pool.chat_completion(fallback_params(&model_id), "h".to_string())
        .await
        .expect("Chutes fallback should serve after retryable NEAR failure");

    let attempt_metrics: Vec<_> = metrics
        .get_metrics()
        .into_iter()
        .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
        .inspect(|metric| assert!(matches!(metric.value, MetricValue::Count(1))))
        .collect();
    assert_eq!(
        attempt_metrics.len(),
        2,
        "exactly two provider-attempt metrics"
    );
    assert_eq!(
        attempt_metrics[0].tags,
        vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:near".to_string(),
            "provider_type:vllm".to_string(),
            "fallback:false".to_string(),
            "operation:chat_completion".to_string(),
            "attempt_result:failed".to_string(),
            "retry_decision:retryable_http_5xx".to_string(),
            "retry_round:0".to_string(),
            "attempt_index:1".to_string(),
        ]
    );
    assert_eq!(
        attempt_metrics[1].tags,
        vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:attested_3p".to_string(),
            "provider_type:chutes".to_string(),
            "fallback:true".to_string(),
            "operation:chat_completion".to_string(),
            "attempt_result:success".to_string(),
            "retry_decision:none".to_string(),
            "retry_round:0".to_string(),
            "attempt_index:2".to_string(),
        ]
    );
    assert!(
        !attempt_metrics
            .iter()
            .flat_map(|metric| metric.tags.iter())
            .any(|tag| tag.contains("overloaded")),
        "provider-attempt metric tags must not include raw provider errors: {attempt_metrics:?}"
    );
}

/// An admitted request reaches only the providers its route allows: a provider whose type
/// a candidate names. A pinned (ephemeral) request whose route names no NEAR type is
/// refused before any key discovery.
#[tokio::test]
async fn an_admitted_request_is_dispatched_only_to_providers_its_route_allows() {
    use crate::usage_sink::test_support::{facts, install_sink};
    use cloud_platform_events::registry::Tier;
    use cloud_platform_events::ServedProviderType as Ty;
    use inference_providers::{MockProvider, ProviderSource};

    let _installed = install_sink(1);
    let model = "test-model";
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(inference_providers::ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    pool.register_provider(model.to_string(), near).await;
    let chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(inference_providers::ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    pool.register_pinned_provider(model.to_string(), chutes, None)
        .await;
    let admitted = |types: &[Ty]| {
        let mut facts = facts(types.len() as u32, 0, Tier::Headroom);
        for (candidate, ty) in facts.allowed.route.iter_mut().zip(types) {
            candidate.provider_type = *ty;
        }
        crate::usage_sink::request_usage(facts)
    };
    let sources = |types: &'static [Ty]| {
        let pool = &pool;
        async move {
            crate::usage_sink::with_request_usage(
                admitted(types),
                pool.get_providers_with_fallback(model, None, &ChatRoutingHints::default()),
            )
            .await
            .unwrap_or_default()
            .iter()
            .map(|p| p.provider_source())
            .collect::<Vec<_>>()
        }
    };

    // A route naming only the NEAR type leaves the third party out.
    assert_eq!(sources(&[Ty::Vllm]).await, vec![ProviderSource::Vllm]);
    let mut two = sources(&[Ty::Vllm, Ty::External]).await;
    two.sort_by_key(|s| s.as_str());
    assert_eq!(two, vec![ProviderSource::Vllm]);
    // A route that names both types reaches both.
    let mut both = sources(&[Ty::Vllm, Ty::Chutes]).await;
    both.sort_by_key(|s| s.as_str());
    assert_eq!(both, vec![ProviderSource::Chutes, ProviderSource::Vllm]);
    // A route that names no candidate of the fleet's type: nothing is dispatched.
    assert!(sources(&[Ty::External]).await.is_empty());

    let pinned = crate::usage_sink::with_request_usage(
        admitted(&[Ty::External]),
        pool.resolve_ephemeral_provider(
            model,
            Some(&"ab".repeat(32)),
            &ChatRoutingHints::default(),
        ),
    )
    .await;
    assert!(matches!(
        pinned,
        Err(CompletionError::HttpError {
            status_code: 400,
            ..
        })
    ));
}

#[tokio::test]
async fn ephemeral_model_without_near_provider_is_a_bad_request() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let result = pool
        .resolve_ephemeral_provider(
            "test-model",
            Some(&"ab".repeat(32)),
            &ChatRoutingHints::default(),
        )
        .await;

    assert!(matches!(
        result,
        Err(CompletionError::HttpError {
            status_code: 400,
            ..
        })
    ));
}

#[tokio::test]
async fn ephemeral_inference_records_one_provider_attempt() {
    use crate::metrics::capturing::CapturingMetricsService;
    use crate::metrics::consts::{METRIC_PROVIDER_ATTEMPTS, METRIC_PROVIDER_REQUESTS};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let backend = MockServer::start().await;
    let model = "test-model";
    let key = "ab".repeat(32);
    Mock::given(method("GET"))
        .and(path("/v1/attestation/report"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "key_mode": "ephemeral",
            "model_name": model,
            "signing_algo": "ed25519",
            "signing_public_key": key,
        })))
        .expect(2)
        .mount(&backend)
        .await;

    for fail in [false, true] {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let metrics = Arc::new(CapturingMetricsService::new());
        pool.set_metrics_service(metrics.clone());
        let provider = Arc::new(nearai::Provider::new(nearai::Config::new(
            backend.uri(),
            None,
            Some(2),
        )));
        pool.provider_mappings
            .write()
            .await
            .model_to_providers
            .insert(model.to_string(), vec![provider]);
        let dispatches = AtomicUsize::new(0);

        let result = pool
            .retry_with_fallback_inner(
                model,
                BudgetOperation::Chat,
                Some(&key),
                true,
                true,
                true,
                &ChatRoutingHints::default(),
                |_| {
                    dispatches.fetch_add(1, Ordering::Relaxed);
                    std::future::ready(if fail {
                        Err(CompletionError::HttpError {
                            status_code: 503,
                            message: "temporarily unavailable".into(),
                            is_external: false,
                        })
                    } else {
                        Ok(())
                    })
                },
            )
            .await;

        assert_eq!(result.is_err(), fail);
        assert_eq!(dispatches.load(Ordering::Relaxed), 1);
        let captured = metrics.get_metrics();
        let attempts: Vec<_> = captured
            .iter()
            .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
            .collect();
        assert_eq!(attempts.len(), 1);
        let outcome = if fail {
            "attempt_result:short_circuited"
        } else {
            "attempt_result:success"
        };
        assert!(attempts[0].tags.iter().any(|tag| tag == outcome));
        assert_eq!(
            captured
                .iter()
                .filter(|metric| metric.name == METRIC_PROVIDER_REQUESTS)
                .count(),
            usize::from(!fail)
        );
    }
    backend.verify().await;
}

#[tokio::test(start_paused = true)]
async fn provider_attempts_metric_records_all_failed_retries() {
    use crate::metrics::capturing::{CapturingMetricsService, MetricValue};
    use crate::metrics::consts::{METRIC_PROVIDER_ATTEMPTS, METRIC_PROVIDER_REQUESTS};
    use inference_providers::mock::MockProvider;
    use inference_providers::{CompletionError, ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let metrics = Arc::new(CapturingMetricsService::new());
    pool.set_metrics_service(metrics.clone());
    let model_id = "z-ai/glm-5.1".to_string();

    let near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 503,
        message: "near overloaded".to_string(),
        is_external: true,
    }))
    .await;

    let chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    chutes
        .set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "chutes overloaded".to_string(),
            is_external: true,
        }))
        .await;

    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    let result = pool
        .chat_completion(fallback_params(&model_id), "h".to_string())
        .await;

    assert!(
        result.is_err(),
        "all providers failing must return an error"
    );
    let captured_metrics = metrics.get_metrics();
    let attempt_metrics: Vec<_> = captured_metrics
        .iter()
        .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
        .inspect(|metric| assert!(matches!(metric.value, MetricValue::Count(1))))
        .collect();
    assert_eq!(
        attempt_metrics.len(),
        8,
        "MAX_RETRIES=3 means 4 rounds x 2 providers"
    );

    let mut expected_tags = Vec::new();
    for retry_round in 0..=3 {
        expected_tags.push(vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:near".to_string(),
            "provider_type:vllm".to_string(),
            "fallback:false".to_string(),
            "operation:chat_completion".to_string(),
            "attempt_result:failed".to_string(),
            "retry_decision:retryable_http_5xx".to_string(),
            format!("retry_round:{retry_round}"),
            "attempt_index:1".to_string(),
        ]);
        expected_tags.push(vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:attested_3p".to_string(),
            "provider_type:chutes".to_string(),
            "fallback:true".to_string(),
            "operation:chat_completion".to_string(),
            "attempt_result:failed".to_string(),
            "retry_decision:retryable_http_5xx".to_string(),
            format!("retry_round:{retry_round}"),
            "attempt_index:2".to_string(),
        ]);
    }
    assert_eq!(
        attempt_metrics
            .iter()
            .map(|metric| metric.tags.clone())
            .collect::<Vec<_>>(),
        expected_tags
    );
    assert!(
            attempt_metrics
                .iter()
                .flat_map(|metric| metric.tags.iter())
                .all(|tag| tag.contains("attempt_result:failed")
                    || !tag.starts_with("attempt_result:")),
            "all all-provider-fail attempt records must be failed: {attempt_metrics:?}"
        );
    assert!(
        !captured_metrics
            .iter()
            .any(|metric| metric.name == METRIC_PROVIDER_REQUESTS),
        "provider-requests metric must remain served-only on total failure: {captured_metrics:?}"
    );
}

#[tokio::test]
async fn provider_attempts_metric_records_short_circuit_failures() {
    use crate::metrics::capturing::{CapturingMetricsService, MetricValue, RecordedMetric};
    use crate::metrics::consts::METRIC_PROVIDER_ATTEMPTS;
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{CompletionError, ProviderSource, ProviderTier};

    fn provider_attempt_metrics(metrics: &CapturingMetricsService) -> Vec<RecordedMetric> {
        metrics
            .get_metrics()
            .into_iter()
            .filter(|metric| metric.name == METRIC_PROVIDER_ATTEMPTS)
            .inspect(|metric| assert!(matches!(metric.value, MetricValue::Count(1))))
            .collect()
    }

    fn assert_no_forbidden_attempt_labels(attempt_metrics: &[RecordedMetric]) {
        let forbidden_fragments = [
            ["org", "_id"].concat(),
            ["workspace", "_id"].concat(),
            ["api", "_key"].concat(),
            ["api", "-key"].concat(),
            ["tok", "en"].concat(),
            ["author", "ization"].concat(),
            ["pro", "mpt"].concat(),
            ["res", "ponse"].concat(),
            ["u", "rl"].concat(),
            ["bo", "dy"].concat(),
            ["sign", "ature"].concat(),
            ["oa", "uth"].concat(),
            ["em", "ail"].concat(),
            ["error", "_detail"].concat(),
            ["cannot identify ", "image file"].concat(),
        ];
        let leaked_tags: Vec<_> = attempt_metrics
            .iter()
            .flat_map(|metric| metric.tags.iter())
            .filter(|tag| {
                forbidden_fragments
                    .iter()
                    .any(|fragment| tag.contains(fragment.as_str()))
            })
            .collect();
        assert!(
            leaked_tags.is_empty(),
            "provider-attempt metric tags must stay bounded and private: {leaked_tags:?}"
        );
    }

    let model_id = "z-ai/glm-5.1".to_string();

    let genuine_4xx_pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let genuine_4xx_metrics = Arc::new(CapturingMetricsService::new());
    genuine_4xx_pool.set_metrics_service(genuine_4xx_metrics.clone());
    let genuine_4xx_near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    genuine_4xx_near
        .set_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "requested length exceeds the model context".to_string(),
            is_external: true,
        }))
        .await;
    let genuine_4xx_chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    genuine_4xx_chutes
        .when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("must-not-be-tried"))
        .await;
    {
        let mut mappings = genuine_4xx_pool.provider_mappings.write().await;
        mappings.model_to_providers.insert(
            model_id.clone(),
            vec![
                genuine_4xx_near.clone() as Arc<InferenceProviderTrait>,
                genuine_4xx_chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    let genuine_4xx_result = genuine_4xx_pool
        .chat_completion(fallback_params(&model_id), "h".to_string())
        .await;
    assert!(
        genuine_4xx_result.is_err(),
        "genuine client 4xx must still return the provider error"
    );
    assert!(
        genuine_4xx_chutes.last_chat_params().await.is_none(),
        "fallback provider must not be tried for genuine client 4xx"
    );
    let genuine_4xx_attempts = provider_attempt_metrics(&genuine_4xx_metrics);
    assert_eq!(genuine_4xx_attempts.len(), 1);
    assert_eq!(
        genuine_4xx_attempts[0].tags,
        vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:near".to_string(),
            "provider_type:vllm".to_string(),
            "fallback:false".to_string(),
            "operation:chat_completion".to_string(),
            "attempt_result:short_circuited".to_string(),
            "retry_decision:non_retryable_client_4xx".to_string(),
            "retry_round:0".to_string(),
            "attempt_index:1".to_string(),
        ]
    );
    assert_no_forbidden_attempt_labels(&genuine_4xx_attempts);

    let client_media_pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let client_media_metrics = Arc::new(CapturingMetricsService::new());
    client_media_pool.set_metrics_service(client_media_metrics.clone());
    let client_media_near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    client_media_near
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 500,
                message: "Internal server error: An exception occurred while loading IMAGE data at index 0: cannot identify image file".to_string(),
                is_external: true,
            }))
            .await;
    let client_media_chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    client_media_chutes
        .when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("must-not-be-tried"))
        .await;
    {
        let mut mappings = client_media_pool.provider_mappings.write().await;
        mappings.model_to_providers.insert(
            model_id.clone(),
            vec![
                client_media_near.clone() as Arc<InferenceProviderTrait>,
                client_media_chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    let client_media_result = client_media_pool
        .chat_completion(fallback_params(&model_id), "h".to_string())
        .await;
    assert!(
        matches!(
            client_media_result,
            Err(CompletionError::ClientMediaError(_))
        ),
        "client media failures must keep returning the typed client-media verdict"
    );
    assert!(
        client_media_chutes.last_chat_params().await.is_none(),
        "fallback provider must not be tried for client-media short-circuit"
    );
    let client_media_attempts = provider_attempt_metrics(&client_media_metrics);
    assert_eq!(client_media_attempts.len(), 1);
    assert_eq!(
        client_media_attempts[0].tags,
        vec![
            "model:z-ai/glm-5.1".to_string(),
            "provider_tier:near".to_string(),
            "provider_type:vllm".to_string(),
            "fallback:false".to_string(),
            "operation:chat_completion".to_string(),
            "attempt_result:short_circuited".to_string(),
            "retry_decision:non_retryable_client_media_error".to_string(),
            "retry_round:0".to_string(),
            "attempt_index:1".to_string(),
        ]
    );
    assert_no_forbidden_attempt_labels(&client_media_attempts);
}

#[tokio::test]
async fn demoted_near_chutes_first_success_is_still_fallback_attribution() {
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "z-ai/glm-5.1".to_string();

    let near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    let chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    chutes
        .when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("served-by-demotion-fallback"))
        .await;

    let near_provider = near.clone() as Arc<InferenceProviderTrait>;
    let chutes_provider = chutes.clone() as Arc<InferenceProviderTrait>;
    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings.model_to_providers.insert(
            model_id.clone(),
            vec![near_provider.clone(), chutes_provider],
        );
    }
    {
        let near_key = Arc::as_ptr(&near_provider) as *const () as usize;
        pool.provider_failure_counts
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(near_key, 10);
    }

    let served = pool
        .chat_completion_with_attribution(fallback_params(&model_id), "h".to_string())
        .await
        .expect("demoted NEAR should allow Chutes to serve");

    let body = String::from_utf8_lossy(&served.response.raw_bytes);
    assert!(
        body.contains("served-by-demotion-fallback"),
        "Chutes should serve while demoted NEAR is behind it, got: {body}"
    );
    assert!(
        near.last_chat_params().await.is_none(),
        "demoted NEAR should not be attempted before healthy Chutes succeeds"
    );
    assert!(
        chutes.last_chat_params().await.is_some(),
        "Chutes should be the first successful provider"
    );
    assert_eq!(
        served.provider_attribution.served_provider_tier,
        Some(crate::usage::ServedProviderTier::Attested3p)
    );
    assert_eq!(
        served.provider_attribution.served_provider_type,
        Some(crate::usage::ServedProviderType::Chutes)
    );
    assert!(
            served.provider_attribution.served_via_fallback,
            "Chutes/attested_3p service under a demoted NEAR primary must be fallback even at attempt index 0"
        );
}

#[tokio::test]
async fn chutes_only_pinned_model_remains_primary_attribution() {
    use inference_providers::mock::{MockProvider, RequestMatcher, ResponseTemplate};
    use inference_providers::{ProviderSource, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let model_id = "chutes-only/model".to_string();

    let chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes),
    );
    chutes
        .when(RequestMatcher::Any)
        .respond_with(ResponseTemplate::new("served-by-primary-chutes"))
        .await;

    pool.register_pinned_provider(model_id.clone(), chutes, None)
        .await;

    let served = pool
        .chat_completion_with_attribution(fallback_params(&model_id), "h".to_string())
        .await
        .expect("Chutes-only model should serve");

    let body = String::from_utf8_lossy(&served.response.raw_bytes);
    assert!(
        body.contains("served-by-primary-chutes"),
        "Chutes-only model should serve, got: {body}"
    );
    assert_eq!(
        served.provider_attribution.served_provider_tier,
        Some(crate::usage::ServedProviderTier::Attested3p)
    );
    assert_eq!(
        served.provider_attribution.served_provider_type,
        Some(crate::usage::ServedProviderType::Chutes)
    );
    assert!(
        !served.provider_attribution.served_via_fallback,
        "a true Chutes-only model should not be labeled as NEAR fallback"
    );
}

#[tokio::test(start_paused = true)]
async fn provider_requests_metric_not_emitted_when_all_providers_fail() {
    use crate::metrics::capturing::CapturingMetricsService;
    use crate::metrics::consts::METRIC_PROVIDER_REQUESTS;
    use inference_providers::mock::MockProvider;
    use inference_providers::{CompletionError, ProviderTier};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let metrics = Arc::new(CapturingMetricsService::new());
    pool.set_metrics_service(metrics.clone());
    let model_id = "z-ai/glm-5.1".to_string();

    let near = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 503,
        message: "near overloaded".to_string(),
        is_external: true,
    }))
    .await;

    let chutes = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Attested3p));
    chutes
        .set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "chutes overloaded".to_string(),
            is_external: true,
        }))
        .await;

    {
        let mut m = pool.provider_mappings.write().await;
        m.model_to_providers.insert(
            model_id.clone(),
            vec![
                near.clone() as Arc<InferenceProviderTrait>,
                chutes.clone() as Arc<InferenceProviderTrait>,
            ],
        );
    }

    let result = pool
        .chat_completion(fallback_params(&model_id), "h".to_string())
        .await;

    assert!(
        result.is_err(),
        "all providers failing must return an error"
    );
    let provider_request_metrics: Vec<_> = metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == METRIC_PROVIDER_REQUESTS)
        .collect();
    assert!(
            provider_request_metrics.is_empty(),
            "provider-requests metric must only count served requests, got: {provider_request_metrics:?}"
        );
}

/// When `load_inference_url_models` is called in partial mode (`partial = true`),
/// it must merge into the existing URL-provider cache and fingerprint-state map
/// rather than replacing them.  Providers for models not in the input set must
/// be preserved so they do not need to re-attest on the next periodic refresh.
///
/// Regression test for issue #775: `batch_upsert_models` was calling
/// `load_inference_url_models` with only the PATCHed models, which caused the
/// full URL cache and fingerprint-state map to be replaced by a subset, evicting
/// all untouched providers and forcing unnecessary re-attestation.
#[tokio::test]
async fn test_partial_load_preserves_untouched_providers() {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    // Pre-seed the URL cache with two "existing" models as if they were
    // loaded during a prior full sync.
    let untouched_url = "https://untouched.completions.near.ai".to_string();
    let untouched_provider = Arc::new(MockProvider::new());

    let patched_model = "model-patched".to_string();
    let patched_url = "https://patched.completions.near.ai".to_string();
    let patched_provider = Arc::new(MockProvider::new());

    {
        let mut cache = pool.inference_url_providers.write().await;
        cache.insert(
            untouched_url.clone(),
            untouched_provider.clone() as Arc<InferenceProviderTrait>,
        );
        cache.insert(
            patched_url.clone(),
            patched_provider.clone() as Arc<InferenceProviderTrait>,
        );
    }

    // Also seed fingerprint states for both.
    {
        let mut states = pool.inference_url_fingerprint_states.write().await;
        states.insert(
            untouched_url.clone(),
            Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
        );
        states.insert(
            patched_url.clone(),
            Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
        );
    }

    // Partial load — only the patched model is included.
    pool.load_inference_url_models(
        vec![(patched_model.clone(), patched_url.clone(), None)],
        true,
    )
    .await;

    // The untouched model's URL must still be present in the URL cache.
    {
        let cache = pool.inference_url_providers.read().await;
        assert!(
            cache.contains_key(&untouched_url),
            "partial load must not evict untouched provider from URL cache"
        );
    }

    // The untouched model's fingerprint state must also be preserved.
    {
        let states = pool.inference_url_fingerprint_states.read().await;
        assert!(
            states.contains_key(&untouched_url),
            "partial load must not prune fingerprint state for untouched provider"
        );
    }
}

/// When a model's `inference_url` changes via a partial PATCH, the old URL key must
/// be evicted from `inference_url_providers` and `inference_url_fingerprint_states`.
///
/// Without the fix, the old URL would stay warm in both maps after a URL change,
/// pointing to a stale/leaked provider that is no longer registered for any model.
///
/// Regression test for the lloydmak99 "changes requested" review on PR #802.
#[tokio::test]
async fn test_partial_load_evicts_old_url_on_url_change() {
    use inference_providers::mock::MockProvider;

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());

    let model_name = "my-model".to_string();
    let old_url = "https://old.completions.near.ai".to_string();
    let new_url = "https://new.completions.near.ai".to_string();

    // Seed the pool as if a prior full sync registered the model at old_url.
    let old_provider = Arc::new(MockProvider::new()) as Arc<InferenceProviderTrait>;
    {
        let mut cache = pool.inference_url_providers.write().await;
        cache.insert(old_url.clone(), old_provider.clone());
    }
    {
        let mut states = pool.inference_url_fingerprint_states.write().await;
        states.insert(
            old_url.clone(),
            Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
        );
    }
    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings
            .model_to_providers
            .insert(model_name.clone(), vec![old_provider.clone()]);
    }

    // Simulate the admin PATCH path: unregister (removes from model_to_providers),
    // then call load_inference_url_models in partial mode with the new URL.
    pool.unregister_provider(&model_name).await;

    // Partial load with the new URL — as if the admin PATCH changed inference_url.
    pool.load_inference_url_models(vec![(model_name.clone(), new_url.clone(), None)], true)
        .await;

    // The new URL must be present in the URL cache.
    {
        let cache = pool.inference_url_providers.read().await;
        assert!(
            cache.contains_key(&new_url),
            "new URL must be present in the URL cache after a URL change"
        );
    }

    // The old URL must have been evicted from the URL cache.
    {
        let cache = pool.inference_url_providers.read().await;
        assert!(
            !cache.contains_key(&old_url),
            "old URL must be evicted from the URL cache when inference_url changes"
        );
    }

    // The old URL's fingerprint state must also have been evicted.
    {
        let states = pool.inference_url_fingerprint_states.read().await;
        assert!(
            !states.contains_key(&old_url),
            "old URL fingerprint state must be evicted when inference_url changes"
        );
    }

    // The new URL's fingerprint state must be present (freshly created).
    {
        let states = pool.inference_url_fingerprint_states.read().await;
        assert!(
            states.contains_key(&new_url),
            "new URL fingerprint state must be created after a URL change"
        );
    }
}

struct V4NonChatProbeProvider {
    calls: std::sync::atomic::AtomicUsize,
    saw_model_pub_key: std::sync::Mutex<Vec<Option<String>>>,
    http_status: u16,
    replay: bool,
}

impl V4NonChatProbeProvider {
    fn new(http_status: u16) -> Self {
        Self {
            calls: std::sync::atomic::AtomicUsize::new(0),
            saw_model_pub_key: std::sync::Mutex::new(Vec::new()),
            http_status,
            replay: false,
        }
    }

    fn new_replay() -> Self {
        Self {
            calls: std::sync::atomic::AtomicUsize::new(0),
            saw_model_pub_key: std::sync::Mutex::new(Vec::new()),
            http_status: 400,
            replay: true,
        }
    }
}

#[async_trait::async_trait]
impl inference_providers::InferenceProvider for V4NonChatProbeProvider {
    async fn models(
        &self,
    ) -> Result<
        inference_providers::models::ModelsResponse,
        inference_providers::models::ListModelsError,
    > {
        Ok(inference_providers::models::ModelsResponse {
            object: "list".to_string(),
            data: vec![],
        })
    }

    async fn chat_completion_stream(
        &self,
        _params: ChatCompletionParams,
        _request_hash: String,
    ) -> Result<StreamingResult, CompletionError> {
        unreachable!()
    }

    async fn chat_completion(
        &self,
        _params: ChatCompletionParams,
        _request_hash: String,
    ) -> Result<inference_providers::ChatCompletionResponseWithBytes, CompletionError> {
        unreachable!()
    }

    async fn text_completion_stream(
        &self,
        _params: inference_providers::CompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        unreachable!()
    }

    async fn image_generation(
        &self,
        params: ImageGenerationParams,
        _request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let pin = params
            .extra
            .get(crate::common::encryption_headers::MODEL_PUB_KEY)
            .and_then(|v| v.as_str())
            .map(str::to_string);
        self.saw_model_pub_key.lock().unwrap().push(pin);
        if self.replay {
            return Err(ImageGenerationError::E2eeReplay(
                "Duplicate encrypted request nonce".to_string(),
            ));
        }
        Err(ImageGenerationError::HttpError {
            status_code: self.http_status,
            message: "Invalid encrypted request".to_string(),
        })
    }

    async fn image_edit(
        &self,
        _params: Arc<ImageEditParams>,
        _request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        unreachable!()
    }

    async fn score(
        &self,
        _params: inference_providers::ScoreParams,
        _request_hash: String,
    ) -> Result<inference_providers::ScoreResponse, inference_providers::ScoreError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.replay {
            return Err(inference_providers::ScoreError::E2eeReplay(
                "Duplicate encrypted request nonce".to_string(),
            ));
        }
        Err(inference_providers::ScoreError::HttpError {
            status_code: self.http_status,
            message: "Invalid encrypted request".to_string(),
        })
    }

    async fn rerank(&self, _params: RerankParams) -> Result<RerankResponse, RerankError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.replay {
            return Err(RerankError::E2eeReplay(
                "Duplicate encrypted request nonce".to_string(),
            ));
        }
        Err(RerankError::HttpError {
            status_code: self.http_status,
            message: "Invalid encrypted request".to_string(),
        })
    }

    async fn embeddings_raw(
        &self,
        _body: bytes::Bytes,
        _extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, inference_providers::EmbeddingError> {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        if self.replay {
            return Err(inference_providers::EmbeddingError::E2eeReplay(
                "Duplicate encrypted request nonce".to_string(),
            ));
        }
        Err(inference_providers::EmbeddingError::HttpError {
            status_code: self.http_status,
            message: "Invalid encrypted request".to_string(),
        })
    }

    async fn privacy_classify_raw(
        &self,
        _body: bytes::Bytes,
        _extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, inference_providers::PrivacyClassifyError> {
        unreachable!()
    }

    async fn get_signature(
        &self,
        _chat_id: &str,
        _signing_algo: Option<String>,
    ) -> Result<inference_providers::ChatSignature, CompletionError> {
        unreachable!()
    }

    async fn get_attestation_report(
        &self,
        _model: String,
        _signing_algo: Option<String>,
        _nonce: Option<String>,
        _signing_address: Option<String>,
        _include_tls_fingerprint: bool,
    ) -> Result<
        serde_json::Map<String, serde_json::Value>,
        inference_providers::models::AttestationError,
    > {
        unreachable!()
    }

    async fn audio_transcription(
        &self,
        _params: inference_providers::AudioTranscriptionParams,
        _request_hash: String,
    ) -> Result<
        inference_providers::AudioTranscriptionResponse,
        inference_providers::AudioTranscriptionError,
    > {
        unreachable!()
    }
}

#[tokio::test]
async fn test_pool_v4_non_chat_preserves_pin_and_stops_on_http_400() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let p1 = Arc::new(V4NonChatProbeProvider::new(400));
    let p2 = Arc::new(V4NonChatProbeProvider::new(400));
    let model = "v4-nonchat-model".to_string();
    let pub_key = "aa".repeat(32);

    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings.model_to_providers.insert(
            model.clone(),
            vec![
                p1.clone() as Arc<InferenceProviderTrait>,
                p2.clone() as Arc<InferenceProviderTrait>,
            ],
        );
        mappings.pubkey_to_providers.insert(
            pub_key.clone(),
            vec![p1.clone() as Arc<InferenceProviderTrait>],
        );
    }

    let v4_extra = || {
        let mut extra = std::collections::HashMap::new();
        extra.insert(
            crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
            serde_json::json!("4"),
        );
        extra.insert(
            crate::common::encryption_headers::MODEL_PUB_KEY.to_string(),
            serde_json::json!(pub_key),
        );
        extra
    };

    // 1. Image generation preserves MODEL_PUB_KEY pin and surfaces HTTP 400 (not 500).
    let img_err = match pool
        .image_generation_with_attribution(
            ImageGenerationParams {
                model: model.clone(),
                prompt: String::new(),
                n: None,
                size: None,
                response_format: None,
                quality: None,
                style: None,
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-nonchat-model","encrypted_request":"aabb"}"#,
                )),
            },
            "img-hash".to_string(),
        )
        .await
    {
        Ok(_) => panic!("expected image_generation_with_attribution to return HttpError 400"),
        Err(err) => err,
    };
    assert!(
        matches!(
            img_err,
            ImageGenerationError::HttpError {
                status_code: 400,
                ..
            }
        ),
        "expected HttpError 400, got {img_err:?}"
    );
    assert_eq!(
        p1.saw_model_pub_key.lock().unwrap().as_slice(),
        &[Some(pub_key.clone())],
        "image_generation_with_attribution must forward MODEL_PUB_KEY pin to provider"
    );
    assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 0);

    // 2. Rerank stops on HTTP 400 without retrying p2 or masking as GenerationError(502).
    let rerank_err = pool
        .rerank(RerankParams {
            model: model.clone(),
            query: String::new(),
            documents: vec![],
            extra: v4_extra(),
            raw_body: Some(bytes::Bytes::from_static(
                br#"{"model":"v4-nonchat-model","encrypted_request":"aabb"}"#,
            )),
        })
        .await
        .unwrap_err();
    assert!(
        matches!(
            rerank_err,
            RerankError::HttpError {
                status_code: 400,
                ..
            }
        ),
        "expected RerankError::HttpError 400, got {rerank_err:?}"
    );
    assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 0);

    // 3. Score stops on HTTP 400 without retrying p2 or masking as GenerationError(502).
    let score_err = pool
        .score(
            inference_providers::ScoreParams {
                model: model.clone(),
                text_1: String::new(),
                text_2: String::new(),
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-nonchat-model","encrypted_request":"aabb"}"#,
                )),
            },
            "score-hash".to_string(),
        )
        .await
        .unwrap_err();
    assert!(
        matches!(
            score_err,
            inference_providers::ScoreError::HttpError {
                status_code: 400,
                ..
            }
        ),
        "expected ScoreError::HttpError 400, got {score_err:?}"
    );
    assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 3);
    assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn test_pre_v4_non_chat_preserves_provider_fallback_on_404() {
    use inference_providers::mock::MockProvider;

    let model = "legacy-fallback-model".to_string();
    let make_pool = || {
        let model = model.clone();
        async move {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            let p1 = Arc::new(V4NonChatProbeProvider::new(404));
            let p2 = Arc::new(MockProvider::new_accept_all());
            {
                let mut mappings = pool.provider_mappings.write().await;
                mappings.model_to_providers.insert(
                    model,
                    vec![
                        p1.clone() as Arc<InferenceProviderTrait>,
                        p2.clone() as Arc<InferenceProviderTrait>,
                    ],
                );
            }
            (pool, p1)
        }
    };

    let legacy_modes = [
        std::collections::HashMap::new(),
        std::collections::HashMap::from([(
            crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
            serde_json::json!("3"),
        )]),
    ];

    // Plaintext and v1-v3 requests must fall back to p2 when p1 returns 404.
    for extra in legacy_modes {
        let (pool, p1) = make_pool().await;
        assert!(pool
            .embeddings(
                &model,
                bytes::Bytes::from_static(br#"{"model":"legacy-fallback-model","input":"hi"}"#),
                extra.clone(),
            )
            .await
            .is_ok());

        let (pool, p1_rerank) = make_pool().await;
        assert!(pool
            .rerank(RerankParams {
                model: model.clone(),
                query: "q".to_string(),
                documents: vec!["d".to_string()],
                extra: extra.clone(),
                raw_body: None,
            })
            .await
            .is_ok());

        let (pool, p1_score) = make_pool().await;
        assert!(pool
            .score(
                inference_providers::ScoreParams {
                    model: model.clone(),
                    text_1: "a".to_string(),
                    text_2: "b".to_string(),
                    extra,
                    raw_body: None,
                },
                "score-hash".to_string(),
            )
            .await
            .is_ok());

        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(p1_rerank.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(p1_score.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    // Under E2EE v4, HTTP 404 on p1 stops immediately without falling back to p2.
    let v4_extra = std::collections::HashMap::from([(
        crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
        serde_json::json!("4"),
    )]);
    let (pool, p1) = make_pool().await;
    assert!(matches!(
        pool.embeddings(
            &model,
            bytes::Bytes::from_static(
                br#"{"model":"legacy-fallback-model","encrypted_request":"aabb"}"#
            ),
            v4_extra.clone(),
        )
        .await,
        Err(inference_providers::EmbeddingError::HttpError {
            status_code: 404,
            ..
        })
    ));
    assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let (pool, p1) = make_pool().await;
    assert!(matches!(
        pool.rerank(RerankParams {
            model: model.clone(),
            query: String::new(),
            documents: vec![],
            extra: v4_extra.clone(),
            raw_body: Some(bytes::Bytes::from_static(
                br#"{"model":"legacy-fallback-model","encrypted_request":"aabb"}"#
            )),
        })
        .await,
        Err(RerankError::HttpError {
            status_code: 404,
            ..
        })
    ));
    assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

    let (pool, p1) = make_pool().await;
    assert!(matches!(
        pool.score(
            inference_providers::ScoreParams {
                model: model.clone(),
                text_1: String::new(),
                text_2: String::new(),
                extra: v4_extra,
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"legacy-fallback-model","encrypted_request":"aabb"}"#
                )),
            },
            "score-hash".to_string(),
        )
        .await,
        Err(inference_providers::ScoreError::HttpError {
            status_code: 404,
            ..
        })
    ));
    assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test(start_paused = true)]
async fn test_pre_v4_rerank_and_score_all_providers_failed_returns_generation_error() {
    let model = "legacy-all-failed-model".to_string();
    let make_pool = || {
        let model = model.clone();
        async move {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            let p1 = Arc::new(V4NonChatProbeProvider::new(404));
            let p2 = Arc::new(V4NonChatProbeProvider::new(404));
            {
                let mut mappings = pool.provider_mappings.write().await;
                mappings.model_to_providers.insert(
                    model,
                    vec![
                        p1.clone() as Arc<InferenceProviderTrait>,
                        p2.clone() as Arc<InferenceProviderTrait>,
                    ],
                );
            }
            (pool, p1, p2)
        }
    };

    let legacy_modes = [
        std::collections::HashMap::new(),
        std::collections::HashMap::from([(
            crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
            serde_json::json!("3"),
        )]),
    ];

    for extra in legacy_modes {
        let (pool, p1, p2) = make_pool().await;
        let rerank_err = pool
            .rerank(RerankParams {
                model: model.clone(),
                query: "q".to_string(),
                documents: vec!["d".to_string()],
                extra: extra.clone(),
                raw_body: None,
            })
            .await
            .unwrap_err();
        assert!(
            matches!(rerank_err, RerankError::GenerationError(_)),
            "pre-v4 all-providers-failed rerank must return GenerationError, got {rerank_err:?}"
        );
        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        let (pool, p1, p2) = make_pool().await;
        let score_err = pool
            .score(
                inference_providers::ScoreParams {
                    model: model.clone(),
                    text_1: "a".to_string(),
                    text_2: "b".to_string(),
                    extra,
                    raw_body: None,
                },
                "score-hash".to_string(),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(
                score_err,
                inference_providers::ScoreError::GenerationError(_)
            ),
            "pre-v4 all-providers-failed score must return GenerationError, got {score_err:?}"
        );
        assert_eq!(p1.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn test_v4_native_endpoints_preserve_typed_e2ee_replay_and_prior_retry_error() {
    let model = "v4-replay-native-model".to_string();
    let v4_extra = || {
        std::collections::HashMap::from([(
            crate::common::encryption_headers::ENCRYPTION_VERSION.to_string(),
            serde_json::json!("4"),
        )])
    };
    let make_pool = |p1: Arc<V4NonChatProbeProvider>, p2: Arc<V4NonChatProbeProvider>| {
        let model = model.clone();
        async move {
            let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
            {
                let mut mappings = pool.provider_mappings.write().await;
                mappings.model_to_providers.insert(
                    model,
                    vec![
                        p1 as Arc<InferenceProviderTrait>,
                        p2 as Arc<InferenceProviderTrait>,
                    ],
                );
            }
            pool
        }
    };

    // First-attempt replay preserves typed E2eeReplay without falling over to p2.
    let p2 = Arc::new(V4NonChatProbeProvider::new(500));
    let pool = make_pool(Arc::new(V4NonChatProbeProvider::new_replay()), p2.clone()).await;
    assert!(matches!(
        pool.embeddings(
            &model,
            bytes::Bytes::from_static(
                br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
            ),
            v4_extra(),
        )
        .await,
        Err(inference_providers::EmbeddingError::E2eeReplay(_))
    ));

    let pool = make_pool(Arc::new(V4NonChatProbeProvider::new_replay()), p2.clone()).await;
    assert!(matches!(
        pool.rerank(RerankParams {
            model: model.clone(),
            query: String::new(),
            documents: vec![],
            extra: v4_extra(),
            raw_body: Some(bytes::Bytes::from_static(
                br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
            )),
        })
        .await,
        Err(RerankError::E2eeReplay(_))
    ));

    let pool = make_pool(Arc::new(V4NonChatProbeProvider::new_replay()), p2.clone()).await;
    assert!(matches!(
        pool.score(
            inference_providers::ScoreParams {
                model: model.clone(),
                text_1: String::new(),
                text_2: String::new(),
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                )),
            },
            "score-hash".to_string(),
        )
        .await,
        Err(inference_providers::ScoreError::E2eeReplay(_))
    ));

    let pool = make_pool(Arc::new(V4NonChatProbeProvider::new_replay()), p2.clone()).await;
    assert!(matches!(
        pool.image_generation_with_attribution(
            ImageGenerationParams {
                model: model.clone(),
                prompt: String::new(),
                n: None,
                size: None,
                quality: None,
                style: None,
                response_format: None,
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                )),
            },
            "img-hash".to_string(),
        )
        .await,
        Err(ImageGenerationError::E2eeReplay(_))
    ));
    assert_eq!(p2.calls.load(std::sync::atomic::Ordering::SeqCst), 0);

    // Replay after an earlier retryable 503 surfaces the prior 503 instead of E2eeReplay.
    let pool = make_pool(
        Arc::new(V4NonChatProbeProvider::new(503)),
        Arc::new(V4NonChatProbeProvider::new_replay()),
    )
    .await;
    assert!(matches!(
        pool.embeddings(
            &model,
            bytes::Bytes::from_static(
                br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
            ),
            v4_extra(),
        )
        .await,
        Err(inference_providers::EmbeddingError::HttpError {
            status_code: 503,
            ..
        })
    ));

    let pool = make_pool(
        Arc::new(V4NonChatProbeProvider::new(503)),
        Arc::new(V4NonChatProbeProvider::new_replay()),
    )
    .await;
    assert!(matches!(
        pool.rerank(RerankParams {
            model: model.clone(),
            query: String::new(),
            documents: vec![],
            extra: v4_extra(),
            raw_body: Some(bytes::Bytes::from_static(
                br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
            )),
        })
        .await,
        Err(RerankError::HttpError {
            status_code: 503,
            ..
        })
    ));

    let pool = make_pool(
        Arc::new(V4NonChatProbeProvider::new(503)),
        Arc::new(V4NonChatProbeProvider::new_replay()),
    )
    .await;
    assert!(matches!(
        pool.score(
            inference_providers::ScoreParams {
                model: model.clone(),
                text_1: String::new(),
                text_2: String::new(),
                extra: v4_extra(),
                raw_body: Some(bytes::Bytes::from_static(
                    br#"{"model":"v4-replay-native-model","encrypted_request":"aabb"}"#
                )),
            },
            "score-hash".to_string(),
        )
        .await,
        Err(inference_providers::ScoreError::HttpError {
            status_code: 503,
            ..
        })
    ));
}
