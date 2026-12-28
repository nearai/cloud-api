//! Pool behaviour for an organization that may not use a model's
//! long-context tier (`ChatRoutingHints::long_context_allowed == false`).

use std::sync::Arc;

use config::ExternalProvidersConfig;
use inference_providers::mock::MockProvider;
use inference_providers::{ChatCompletionParams, CompletionError, ProviderTier};

use super::{AttestationError, ChatRoutingHints, InferenceProviderPool, InferenceProviderTrait};

const MODEL: &str = "org/tiered";
const BASE_CAPACITY: u32 = 1_000;
const LONG_CAPACITY: u32 = 10_000;

fn restricted() -> ChatRoutingHints {
    ChatRoutingHints {
        long_context_allowed: false,
        ..Default::default()
    }
}

/// A chat request whose prompt estimate is about `bytes / 4 * 1.2` tokens.
fn params(model: &str, bytes: usize) -> ChatCompletionParams {
    serde_json::from_value(serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": "a".repeat(bytes)}]
    }))
    .unwrap()
}

/// Fits the base tier.
fn small(model: &str) -> ChatCompletionParams {
    params(model, 400)
}

/// About 6_000 tokens: above the base tier, inside the long one.
fn oversized(model: &str) -> ChatCompletionParams {
    params(model, 20_000)
}

fn provider(tier: ProviderTier) -> Arc<MockProvider> {
    Arc::new(MockProvider::new_accept_all().with_tier(tier))
}

/// Register `providers` for `model` with their declared capacities.
async fn register(
    pool: &InferenceProviderPool,
    model: &str,
    providers: &[(&Arc<MockProvider>, Option<u32>)],
) {
    pool.provider_mappings
        .write()
        .await
        .model_to_providers
        .insert(
            model.to_string(),
            providers
                .iter()
                .map(|(provider, _)| (*provider).clone() as Arc<InferenceProviderTrait>)
                .collect(),
        );
    let mut states = pool
        .provider_load_state
        .write()
        .unwrap_or_else(|e| e.into_inner());
    for (provider, capacity) in providers {
        states
            .entry(Arc::as_ptr(*provider) as *const () as usize)
            .or_default()
            .max_context_tokens = *capacity;
    }
}

/// Record `model`'s configured tiers (base `BASE_CAPACITY`, long
/// `LONG_CAPACITY`), as an inference-URL load of its catalog row does.
fn configure_tiers(pool: &InferenceProviderPool, model: &str) {
    pool.record_long_context_boundaries(&[
        (
            model.to_string(),
            "https://base.example".to_string(),
            Some(BASE_CAPACITY),
        ),
        (
            model.to_string(),
            "https://long.example".to_string(),
            Some(LONG_CAPACITY),
        ),
    ]);
}

/// A model with a base tier, a long tier and an attested third-party
/// fallback whose window matches the long tier.
async fn tiered_pool() -> (
    InferenceProviderPool,
    Arc<MockProvider>,
    Arc<MockProvider>,
    Arc<MockProvider>,
) {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let base = provider(ProviderTier::Near);
    let long = provider(ProviderTier::Near);
    let fallback = provider(ProviderTier::Attested3p);
    register(
        &pool,
        MODEL,
        &[
            (&base, Some(BASE_CAPACITY)),
            (&long, Some(LONG_CAPACITY)),
            (&fallback, Some(LONG_CAPACITY)),
        ],
    )
    .await;
    configure_tiers(&pool, MODEL);
    (pool, base, long, fallback)
}

fn served_by(result: &Result<impl Sized, CompletionError>) -> Result<(), String> {
    match result {
        Ok(_) => Ok(()),
        Err(error) => Err(error.to_string()),
    }
}

#[tokio::test]
async fn oversized_restricted_request_is_rejected_before_any_provider_call() {
    let (pool, base, long, fallback) = tiered_pool().await;

    let non_streaming = pool
        .chat_completion_with_attribution_and_hints(oversized(MODEL), "h1".into(), restricted())
        .await;
    let streaming = pool
        .chat_completion_stream(oversized(MODEL), "h2".into(), restricted())
        .await;

    for error in [non_streaming.err(), streaming.err()] {
        match error {
            Some(CompletionError::HttpError {
                status_code,
                message,
                is_external,
            }) => {
                assert_eq!(status_code, 400);
                assert!(!is_external);
                assert_eq!(message, super::long_context_limit_message(BASE_CAPACITY));
                assert!(message.contains("limit: 1000 tokens"), "{message}");
            }
            Some(other) => panic!("expected a 400, got: {other}"),
            None => panic!("an oversized restricted request must be rejected"),
        }
    }
    for provider in [&base, &long, &fallback] {
        assert_eq!(provider.chat_completion_call_count(), 0);
    }

    // The typed pre-check agrees.
    assert_eq!(
        pool.long_context_limit_exceeded(&oversized(MODEL), false),
        Some(BASE_CAPACITY)
    );
    assert_eq!(
        pool.long_context_limit_exceeded(&oversized(MODEL), true),
        None
    );
    assert_eq!(pool.long_context_limit_exceeded(&small(MODEL), false), None);
}

#[tokio::test]
async fn oversized_unrestricted_request_is_served_by_the_long_tier() {
    let (pool, base, long, _) = tiered_pool().await;
    let result = pool
        .chat_completion_with_attribution_and_hints(
            oversized(MODEL),
            "h".into(),
            ChatRoutingHints::default(),
        )
        .await;
    served_by(&result).unwrap();
    assert_eq!(long.chat_completion_call_count(), 1);
    assert_eq!(base.chat_completion_call_count(), 0);
}

/// A retryable error on the base tier fails over to the long tier for an
/// unrestricted organization, never for a restricted one; the third-party
/// fallback still serves both.
#[tokio::test(start_paused = true)]
async fn retryable_base_error_never_reaches_the_long_tier_when_restricted() {
    for (hints, long_may_serve) in [(restricted(), false), (ChatRoutingHints::default(), true)] {
        let (pool, base, long, fallback) = tiered_pool().await;
        base.set_error_override(Some(CompletionError::HttpError {
            status_code: 503,
            message: "queue full".to_string(),
            is_external: false,
        }))
        .await;
        // Without a fallback the restricted request has nowhere else to go.
        fallback
            .set_error_override(Some(CompletionError::HttpError {
                status_code: 503,
                message: "queue full".to_string(),
                is_external: true,
            }))
            .await;

        let result = pool
            .chat_completion_with_attribution_and_hints(small(MODEL), "h".into(), hints)
            .await;

        assert!(base.chat_completion_call_count() > 0);
        if long_may_serve {
            served_by(&result).unwrap();
            assert!(long.chat_completion_call_count() > 0);
        } else {
            assert!(matches!(
                result,
                Err(CompletionError::HttpError {
                    status_code: 503,
                    ..
                })
            ));
            assert_eq!(
                long.chat_completion_call_count(),
                0,
                "a restricted request must never reach the long tier, also not on retry"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn retryable_base_error_falls_back_to_the_third_party_when_restricted() {
    let (pool, base, long, fallback) = tiered_pool().await;
    base.set_error_override(Some(CompletionError::HttpError {
        status_code: 503,
        message: "queue full".to_string(),
        is_external: false,
    }))
    .await;

    let result = pool
        .chat_completion_with_attribution_and_hints(small(MODEL), "h".into(), restricted())
        .await;

    served_by(&result).unwrap();
    assert_eq!(fallback.chat_completion_call_count(), 1);
    assert_eq!(long.chat_completion_call_count(), 0);
}

/// A context-length 400 from the base tier falls through to the larger long
/// tier for an unrestricted organization only.
#[tokio::test]
async fn context_length_400_never_falls_through_to_the_long_tier_when_restricted() {
    for (hints, long_may_serve) in [(restricted(), false), (ChatRoutingHints::default(), true)] {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let base = provider(ProviderTier::Near);
        let long = provider(ProviderTier::Near);
        register(
            &pool,
            MODEL,
            &[(&base, Some(BASE_CAPACITY)), (&long, Some(LONG_CAPACITY))],
        )
        .await;
        configure_tiers(&pool, MODEL);
        base.set_error_override(Some(CompletionError::HttpError {
            status_code: 400,
            message: "This model's maximum context length is 1000 tokens.".to_string(),
            is_external: false,
        }))
        .await;

        let streaming = pool
            .chat_completion_stream(small(MODEL), "h".into(), hints)
            .await;

        assert_eq!(base.chat_completion_call_count(), 1);
        if long_may_serve {
            served_by(&streaming).unwrap();
            assert_eq!(long.chat_completion_call_count(), 1);
        } else {
            assert!(matches!(
                streaming,
                Err(CompletionError::HttpError {
                    status_code: 400,
                    ..
                })
            ));
            assert_eq!(long.chat_completion_call_count(), 0);
        }
    }
}

#[tokio::test]
async fn restricted_flag_does_not_change_a_single_tier_model() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let near = provider(ProviderTier::Near);
    // A fallback with a smaller window must not make the NEAR fleet look like
    // a long tier.
    let fallback = provider(ProviderTier::Attested3p);
    register(
        &pool,
        MODEL,
        &[
            (&near, Some(LONG_CAPACITY)),
            (&fallback, Some(BASE_CAPACITY)),
        ],
    )
    .await;

    assert_eq!(pool.long_context_base_capacity(MODEL), None);
    assert_eq!(
        pool.long_context_limit_exceeded(&oversized(MODEL), false),
        None
    );

    let restricted_order = pool
        .get_providers_with_fallback(MODEL, None, &restricted())
        .await
        .unwrap();
    assert_eq!(restricted_order.len(), 2);

    let result = pool
        .chat_completion_with_attribution_and_hints(oversized(MODEL), "h".into(), restricted())
        .await;
    served_by(&result).unwrap();
    assert_eq!(near.chat_completion_call_count(), 1);
}

#[tokio::test]
async fn restricted_candidates_exclude_only_the_long_tier() {
    let (pool, base, long, fallback) = tiered_pool().await;
    assert_eq!(pool.long_context_base_capacity(MODEL), Some(BASE_CAPACITY));

    let ptr = |provider: &Arc<InferenceProviderTrait>| Arc::as_ptr(provider) as *const () as usize;
    let mock_ptr = |provider: &Arc<MockProvider>| Arc::as_ptr(provider) as *const () as usize;

    let restricted_order: Vec<usize> = pool
        .get_providers_with_fallback(MODEL, None, &restricted())
        .await
        .unwrap()
        .iter()
        .map(ptr)
        .collect();
    assert_eq!(restricted_order.len(), 2);
    assert!(restricted_order.contains(&mock_ptr(&base)));
    assert!(restricted_order.contains(&mock_ptr(&fallback)));
    assert!(!restricted_order.contains(&mock_ptr(&long)));

    let unrestricted = pool
        .get_providers_with_fallback(MODEL, None, &ChatRoutingHints::default())
        .await
        .unwrap();
    assert_eq!(unrestricted.len(), 3);
}

#[tokio::test]
async fn a_signing_key_of_the_long_tier_finds_no_provider_when_restricted() {
    let (pool, _base, long, _fallback) = tiered_pool().await;
    let key = "long-tier-signing-key";
    pool.provider_mappings
        .write()
        .await
        .pubkey_to_providers
        .insert(
            key.to_string(),
            vec![long.clone() as Arc<InferenceProviderTrait>],
        );

    assert!(pool
        .get_providers_with_fallback(MODEL, Some(key), &restricted())
        .await
        .is_none());
    assert_eq!(
        pool.get_providers_with_fallback(MODEL, Some(key), &ChatRoutingHints::default())
            .await
            .map(|providers| providers.len()),
        Some(1)
    );
}

#[tokio::test]
async fn restricted_attestation_report_leaves_out_the_long_tier() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let fleet = |name: &'static str| {
        Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_attestation_reports_handler(move |_, _, _, _, _| {
                    let mut report = serde_json::Map::new();
                    report.insert("fleet".to_string(), serde_json::json!(name));
                    Ok(vec![report])
                }),
        )
    };
    let (base, long) = (fleet("base"), fleet("long"));
    register(
        &pool,
        MODEL,
        &[(&base, Some(BASE_CAPACITY)), (&long, Some(LONG_CAPACITY))],
    )
    .await;
    configure_tiers(&pool, MODEL);

    let fleets = |reports: Vec<serde_json::Map<String, serde_json::Value>>| -> Vec<String> {
        reports
            .iter()
            .map(|report| report["fleet"].as_str().unwrap().to_string())
            .collect()
    };
    let restricted = pool
        .get_attestation_report(MODEL.into(), None, None, None, false, None, false)
        .await
        .unwrap();
    assert_eq!(fleets(restricted), vec!["base"]);
    let full = pool
        .get_attestation_report(MODEL.into(), None, None, None, false, None, true)
        .await
        .unwrap();
    assert_eq!(fleets(full), vec!["base", "long"]);
}

async fn ephemeral_reports(
    base: Arc<MockProvider>,
    long: Arc<MockProvider>,
) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let third_party = Arc::new(
        MockProvider::new()
            .with_tier(ProviderTier::Attested3p)
            .with_attestation_reports_handler(|_, _, _, _, _| {
                panic!("unexpected third-party request")
            }),
    );
    register(
        &pool,
        MODEL,
        &[
            (&base, Some(BASE_CAPACITY)),
            (&long, Some(LONG_CAPACITY)),
            (&third_party, Some(LONG_CAPACITY)),
        ],
    )
    .await;
    configure_tiers(&pool, MODEL);
    pool.get_ephemeral_attestation_reports(
        MODEL.into(),
        "ed25519".into(),
        "challenge".into(),
        None,
        true,
    )
    .await
}

fn ephemeral_fleet(result: Result<&'static str, AttestationError>) -> Arc<MockProvider> {
    Arc::new(
        MockProvider::new()
            .with_tier(ProviderTier::Near)
            .with_attestation_reports_handler(move |_, algo, nonce, _, _| {
                let fleet = result.clone()?;
                assert_eq!(algo.as_deref(), Some("ed25519"));
                assert_eq!(nonce.as_deref(), Some("challenge"));
                let mut report = serde_json::Map::new();
                report.insert("fleet".into(), fleet.into());
                Ok(vec![report])
            }),
    )
}

#[tokio::test]
async fn ephemeral_attestation_uses_the_base_tier_when_the_long_fleet_is_empty() {
    let reports = ephemeral_reports(
        ephemeral_fleet(Ok("base")),
        ephemeral_fleet(Err(AttestationError::NoServingBackends)),
    )
    .await
    .unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0]["fleet"], "base");
}

#[tokio::test]
async fn ephemeral_attestation_fails_when_both_tiers_are_empty() {
    let empty = || ephemeral_fleet(Err(AttestationError::NoServingBackends));
    assert!(matches!(
        ephemeral_reports(empty(), empty()).await,
        Err(AttestationError::ProviderNotFound(model)) if model == MODEL
    ));
}

#[tokio::test]
async fn ephemeral_attestation_only_probes_base_for_a_confirmed_empty_long_tier() {
    let base = Arc::new(
        MockProvider::new()
            .with_tier(ProviderTier::Near)
            .with_attestation_reports_handler(|_, _, _, _, _| panic!("unexpected base request")),
    );
    let reports = ephemeral_reports(base.clone(), ephemeral_fleet(Ok("long")))
        .await
        .unwrap();
    assert_eq!(reports[0]["fleet"], "long");
    let failed = AttestationError::FetchError("count failed".into());
    assert!(matches!(
        ephemeral_reports(base.clone(), ephemeral_fleet(Err(failed))).await,
        Err(AttestationError::FetchError(_))
    ));
    let unavailable = AttestationError::ProviderNotFound(MODEL.into());
    assert!(matches!(
        ephemeral_reports(base, ephemeral_fleet(Err(unavailable))).await,
        Err(AttestationError::ProviderNotFound(_))
    ));
}

/// System One builds its own hints: a restricted call never reaches the long
/// tier, also when the base tier fails with a retryable error.
#[tokio::test(start_paused = true)]
async fn systemone_never_reaches_the_long_tier_when_restricted() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    for (long_context_allowed, long_may_be_called) in [(false, false), (true, true)] {
        let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
        let tier = |calls: Arc<AtomicUsize>| {
            Arc::new(
                MockProvider::new_accept_all()
                    .with_tier(ProviderTier::Near)
                    .with_systemone_handler(move |_, _| {
                        calls.fetch_add(1, Ordering::SeqCst);
                        Err(CompletionError::HttpError {
                            status_code: 503,
                            message: "queue full".to_string(),
                            is_external: false,
                        })
                    }),
            )
        };
        let (base_calls, long_calls) =
            (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (base, long) = (tier(base_calls.clone()), tier(long_calls.clone()));
        register(
            &pool,
            MODEL,
            &[(&base, Some(BASE_CAPACITY)), (&long, Some(LONG_CAPACITY))],
        )
        .await;
        configure_tiers(&pool, MODEL);
        let request = serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "state": {"message": "m"},
            "questions": {"q": {"type": "noul", "instructions": "i"}}
        }))
        .unwrap();

        let result = pool
            .systemone_with_attribution(request, "h".into(), None, long_context_allowed)
            .await;

        assert!(result.is_err());
        assert!(base_calls.load(Ordering::SeqCst) > 0);
        assert_eq!(
            long_calls.load(Ordering::SeqCst) > 0,
            long_may_be_called,
            "long_context_allowed: {long_context_allowed}"
        );
    }
}

/// The boundary comes from the configured tiers, not from the providers that
/// are registered: with the base fleet gone, a restricted organization gets
/// no provider (never the long one), and its attestation report has no
/// fleet from the long tier.
#[tokio::test]
async fn evicted_base_tier_never_exposes_the_long_tier() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let long = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_attestation_reports_handler(|_, _, _, _, _| {
                let mut report = serde_json::Map::new();
                report.insert("fleet".to_string(), serde_json::json!("long"));
                Ok(vec![report])
            }),
    );
    configure_tiers(&pool, MODEL);
    // Only the long provider is registered.
    register(&pool, MODEL, &[(&long, Some(LONG_CAPACITY))]).await;

    assert_eq!(pool.long_context_base_capacity(MODEL), Some(BASE_CAPACITY));
    assert_eq!(
        pool.get_providers_with_fallback(MODEL, None, &restricted())
            .await
            .map(|providers| providers.len()),
        Some(0)
    );
    assert!(pool
        .chat_completion_with_attribution_and_hints(small(MODEL), "h1".into(), restricted())
        .await
        .is_err());
    assert!(pool
        .chat_completion_stream(small(MODEL), "h2".into(), restricted())
        .await
        .is_err());
    assert!(matches!(
        pool.chat_completion_with_attribution_and_hints(
            oversized(MODEL),
            "h3".into(),
            restricted()
        )
        .await,
        Err(CompletionError::HttpError {
            status_code: 400,
            ..
        })
    ));
    assert_eq!(long.chat_completion_call_count(), 0);
    assert!(pool
        .get_attestation_report(MODEL.into(), None, None, None, false, None, false)
        .await
        .is_err());

    // Unrestricted organizations still reach it.
    served_by(
        &pool
            .chat_completion_with_attribution_and_hints(
                small(MODEL),
                "h4".into(),
                ChatRoutingHints::default(),
            )
            .await,
    )
    .unwrap();
    assert_eq!(long.chat_completion_call_count(), 1);
}

/// An oversized System One request of a restricted organization is refused
/// before any provider call, like a chat request.
#[tokio::test]
async fn oversized_systemone_request_is_rejected_when_restricted() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let tier = || {
        let calls = calls.clone();
        Arc::new(
            MockProvider::new_accept_all()
                .with_tier(ProviderTier::Near)
                .with_systemone_handler(move |_, _| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Err(CompletionError::HttpError {
                        status_code: 503,
                        message: "unused".to_string(),
                        is_external: false,
                    })
                }),
        )
    };
    let (base, long) = (tier(), tier());
    register(
        &pool,
        MODEL,
        &[(&base, Some(BASE_CAPACITY)), (&long, Some(LONG_CAPACITY))],
    )
    .await;
    configure_tiers(&pool, MODEL);
    let request = |state: String| -> inference_providers::SystemOneRequest {
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "state": state,
            "questions": {"q": {"type": "noul", "instructions": "i"}}
        }))
        .unwrap()
    };

    let oversized = request("a".repeat(20_000));
    assert_eq!(
        pool.systemone_long_context_limit_exceeded(&oversized, false),
        Some(BASE_CAPACITY)
    );
    assert_eq!(
        pool.systemone_long_context_limit_exceeded(&oversized, true),
        None
    );
    assert_eq!(
        pool.systemone_long_context_limit_exceeded(&request("s".into()), false),
        None
    );

    match pool
        .systemone_with_attribution(oversized, "h".into(), None, false)
        .await
    {
        Err(CompletionError::HttpError {
            status_code,
            message,
            ..
        }) => {
            assert_eq!(status_code, 400);
            assert_eq!(message, super::long_context_limit_message(BASE_CAPACITY));
        }
        Err(other) => panic!("expected a 400, got: {other}"),
        Ok(_) => panic!("the request must be rejected"),
    }
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// A load publishes a model's boundary with its new providers. While a load
/// that moves the model to one endpoint is paused before its discovery, the
/// old boundary still keeps a restricted organization off the old long tier;
/// once the load completes, the boundary and the old providers are gone
/// together.
#[tokio::test]
async fn a_load_publishes_the_boundary_together_with_its_providers() {
    let pool = Arc::new(InferenceProviderPool::new(
        None,
        ExternalProvidersConfig::default(),
    ));
    let base = provider(ProviderTier::Near);
    let long = provider(ProviderTier::Near);
    register(
        &pool,
        MODEL,
        &[(&base, Some(BASE_CAPACITY)), (&long, Some(LONG_CAPACITY))],
    )
    .await;
    configure_tiers(&pool, MODEL);
    let ptr = |provider: &Arc<InferenceProviderTrait>| Arc::as_ptr(provider) as *const () as usize;
    let mock_ptr = |provider: &Arc<MockProvider>| Arc::as_ptr(provider) as *const () as usize;
    let restricted_candidates = || async {
        pool.get_providers_with_fallback(MODEL, None, &restricted())
            .await
            .unwrap()
            .iter()
            .map(ptr)
            .collect::<Vec<usize>>()
    };

    // Pause the load before discovery: it waits for the URL-provider cache.
    let cache_guard = pool.inference_url_providers.write().await;
    let load = {
        let pool = pool.clone();
        tokio::spawn(async move {
            pool.load_inference_url_models(
                vec![(
                    MODEL.to_string(),
                    "https://single.invalid".to_string(),
                    Some(LONG_CAPACITY),
                )],
                true,
            )
            .await;
        })
    };
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(!load.is_finished(), "the load must still be paused");
    assert_eq!(pool.long_context_base_capacity(MODEL), Some(BASE_CAPACITY));
    assert_eq!(restricted_candidates().await, vec![mock_ptr(&base)]);

    // Resume: the load (discovery fails fast here) publishes both at once.
    drop(cache_guard);
    load.await.unwrap();
    assert_eq!(pool.long_context_base_capacity(MODEL), None);
    let candidates = restricted_candidates().await;
    assert_eq!(candidates.len(), 1);
    assert!(!candidates.contains(&mock_ptr(&base)));
    assert!(!candidates.contains(&mock_ptr(&long)));
}

/// A successful full refresh forgets the boundary of a model it no longer
/// lists, unless one of its long-tier providers is still registered; a
/// partial load never prunes.
#[tokio::test]
async fn a_full_refresh_forgets_boundaries_of_models_it_no_longer_lists() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let moved = "org/moved-to-external";
    let lingering = "org/long-tier-still-registered";
    let listed = "org/still-tiered";
    for model in [moved, lingering, listed] {
        configure_tiers(&pool, model);
    }
    let external = provider(ProviderTier::NonAttested);
    register(&pool, moved, &[(&external, None)]).await;
    let long = provider(ProviderTier::Near);
    register(&pool, lingering, &[(&long, Some(LONG_CAPACITY))]).await;

    pool.load_inference_url_models(
        vec![(
            "org/other".to_string(),
            "https://other.invalid".to_string(),
            Some(8_192),
        )],
        true,
    )
    .await;
    for model in [moved, lingering, listed] {
        assert_eq!(
            pool.long_context_base_capacity(model),
            Some(BASE_CAPACITY),
            "a partial load must not prune {model}"
        );
    }

    pool.sync_inference_url_models(vec![
        (
            listed.to_string(),
            "https://still-base.invalid".to_string(),
            Some(BASE_CAPACITY),
        ),
        (
            listed.to_string(),
            "https://still-long.invalid".to_string(),
            Some(LONG_CAPACITY),
        ),
    ])
    .await;
    assert_eq!(pool.long_context_base_capacity(moved), None);
    assert_eq!(
        pool.long_context_base_capacity(lingering),
        Some(BASE_CAPACITY),
        "kept while its long-tier provider is registered"
    );
    assert_eq!(pool.long_context_base_capacity(listed), Some(BASE_CAPACITY));

    // Once that provider is gone, the next full refresh forgets it.
    pool.provider_mappings
        .write()
        .await
        .model_to_providers
        .remove(lingering);
    pool.sync_inference_url_models(vec![
        (
            listed.to_string(),
            "https://still-base.invalid".to_string(),
            Some(BASE_CAPACITY),
        ),
        (
            listed.to_string(),
            "https://still-long.invalid".to_string(),
            Some(LONG_CAPACITY),
        ),
    ])
    .await;
    assert_eq!(pool.long_context_base_capacity(lingering), None);
}

#[tokio::test]
async fn attestation_selection_filters_a_consistent_catalog_snapshot() {
    let pool = InferenceProviderPool::new(None, ExternalProvidersConfig::default());
    let base = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    let long = Arc::new(MockProvider::new_accept_all().with_tier(ProviderTier::Near));
    register(
        &pool,
        MODEL,
        &[(&base, Some(BASE_CAPACITY)), (&long, Some(LONG_CAPACITY))],
    )
    .await;
    configure_tiers(&pool, MODEL);

    let restricted = pool
        .attestation_providers_for_model(MODEL, false)
        .await
        .unwrap();
    let full = pool
        .attestation_providers_for_model(MODEL, true)
        .await
        .unwrap();

    assert_eq!(restricted.len(), 1);
    assert_eq!(full.len(), 2);
    let ephemeral = pool.ephemeral_attestation_tiers(MODEL, true).await.unwrap();
    assert_eq!(ephemeral.long.len(), 1);
    assert!(Arc::ptr_eq(&ephemeral.long[0], &full[1]));
    assert_eq!(ephemeral.base.len(), 1);
    assert!(Arc::ptr_eq(&ephemeral.base[0], &full[0]));
    let ephemeral_base = pool
        .ephemeral_attestation_tiers(MODEL, false)
        .await
        .unwrap();
    assert_eq!(ephemeral_base.base.len(), 1);
    assert!(Arc::ptr_eq(&ephemeral_base.base[0], &full[0]));
    assert!(ephemeral_base.long.is_empty());

    assert!(Arc::ptr_eq(&restricted[0], &full[0]));

    // Publish a single-tier mapping and its boundary under the same write guard.
    {
        let mut mappings = pool.provider_mappings.write().await;
        mappings
            .model_to_providers
            .insert(MODEL.into(), vec![full[0].clone()]);
        pool.long_context_boundaries.write().unwrap().remove(MODEL);
    }

    let refreshed = pool
        .attestation_providers_for_model(MODEL, false)
        .await
        .unwrap();
    assert_eq!(refreshed.len(), 1);
    assert!(Arc::ptr_eq(&refreshed[0], &full[0]));
}
