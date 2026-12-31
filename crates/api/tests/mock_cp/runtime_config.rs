//! The runtime configuration cloud-platform serves (`GET /v1/internal/runtime-config`):
//! the process is not ready until it has loaded, a `304` keeps what is held, an error keeps
//! the last good copy, and a changed document takes effect on the next poll without a
//! restart. A request never reads the configuration.

use crate::common::E2E_QWEN_MODEL_NAME;
use crate::cp::{
    runtime_config, CatalogModelFixture, MockCp, RUNTIME_CONFIG_CALL, RUNTIME_CONFIG_SECRET,
    TODAY_PER_REQUEST_CALLS,
};
use crate::stack::{Stack, StackOptions, QWEN_INPUT_COST, QWEN_OUTPUT_COST};
use inference_providers::mock::MockProvider;
use inference_providers::{CompletionError, ProviderSource, ProviderTier};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};

const REFRESH_METRIC: &str = "cloud_api.runtime_config.refresh";
const VERSION_METRIC: &str = "cloud_api.runtime_config.version";

/// Polls `condition` until it holds; panics with `what` after `within`.
async fn eventually<F, Fut>(within: Duration, what: &str, mut condition: F)
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let deadline = Instant::now() + within;
    loop {
        if condition().await {
            return;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        // sleep: poll interval of a deadline-bounded wait.
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// How many times a refresh ended with `outcome` (and `kind`, when given).
fn refreshes(stack: &Stack, outcome: &str, kind: Option<&str>) -> usize {
    let outcome = format!("outcome:{outcome}");
    let kind = kind.map(|kind| format!("kind:{kind}"));
    stack
        .metrics
        .get_metrics()
        .iter()
        .filter(|m| m.name == REFRESH_METRIC)
        .filter(|m| m.tags.contains(&outcome))
        .filter(|m| kind.as_ref().is_none_or(|kind| m.tags.contains(kind)))
        .count()
}

async fn health(stack: &Stack) -> (u16, Value) {
    let response = stack.server.get("/v1/health").await;
    (response.status_code().as_u16(), response.json::<Value>())
}

/// A stack over a platform whose runtime configuration the test controls, with the catalog
/// and signature routes mounted as `Stack::start_with` does.
async fn prepared(options: StackOptions, prepare: impl FnOnce(&MockCp)) -> Stack {
    let cp = MockCp::start().await;
    cp.catalog(&options.models).await;
    cp.accept_signature_writes().await;
    prepare(&cp);
    Stack::build(cp, options).await
}

/// Polls at a test's pace: a served interval is whole seconds.
fn fast_poll() -> StackOptions {
    let mut options = StackOptions::default();
    options.runtime_config.poll_interval_override = Some(Duration::from_millis(50));
    options
}

fn chutes_disabled(version: u64, poll_secs: u64) -> Value {
    runtime_config(
        version,
        json!({"attested_3p": {"disabled_sources": ["chutes"]}}),
        poll_secs,
    )
}

fn chutes_is_disabled(stack: &Stack) -> bool {
    stack
        .pool
        .attested_3p_disabled()
        .load()
        .contains(ProviderSource::Chutes)
}

#[tokio::test]
async fn the_process_is_not_ready_until_the_first_load() {
    let options = StackOptions {
        runtime_config: cp_client::RuntimeConfigOptions {
            request_deadline: Duration::from_millis(200),
            initial_attempts: 2,
            initial_pause: Duration::from_millis(20),
            not_ready_retry: Duration::from_millis(100),
            poll_interval_override: None,
        },
        ..StackOptions::default()
    };
    // The platform is down when the process starts.
    let stack = prepared(options, |cp| cp.runtime_config.fail(503)).await;
    let (status, body) = health(&stack).await;
    assert_eq!(status, 503, "{body}");
    assert_eq!(body["status"], "starting");
    assert_eq!(refreshes(&stack, "changed", None), 0);
    assert!(
        chutes_is_disabled(&stack),
        "the attested third-party kill switch fails closed until the first load"
    );
    assert!(
        refreshes(&stack, "error", None) >= 2,
        "the first load retried"
    );

    // It keeps retrying in the background, still not ready, while the platform is slow
    // beyond the request deadline.
    let before = stack
        .cp
        .calls("GET", "/v1/internal/runtime-config")
        .await
        .len();
    stack.cp.runtime_config.slow(Duration::from_secs(2));
    stack
        .cp
        .runtime_config
        .serve(runtime_config(5, json!({}), 300));
    eventually(
        Duration::from_secs(5),
        "a retry against the slow platform",
        || async { refreshes(&stack, "error", Some("timeout")) >= 1 },
    )
    .await;
    assert!(
        stack
            .cp
            .calls("GET", "/v1/internal/runtime-config")
            .await
            .len()
            > before
    );
    assert_eq!(health(&stack).await.0, 503, "a timeout is not a load");

    // The platform answers: the process becomes ready on its own.
    stack.cp.runtime_config.fast();
    eventually(Duration::from_secs(5), "the first load", || async {
        health(&stack).await.0 == 200
    })
    .await;
    let (status, body) = health(&stack).await;
    assert_eq!((status, body["status"].as_str()), (200, Some("ok")));
    assert_eq!(refreshes(&stack, "changed", None), 1);

    // The call is the service's: its own credential, no tenant key.
    let bearers = stack.cp.bearers("GET", "/v1/internal/runtime-config").await;
    assert!(!bearers.is_empty());
    assert!(
        bearers.iter().all(|b| *b == crate::cp::SERVICE_TOKEN),
        "every call carries the service credential"
    );
}

#[tokio::test]
async fn an_unchanged_document_answers_304_and_keeps_the_state() {
    let stack = prepared(fast_poll(), |cp| {
        cp.runtime_config.serve(chutes_disabled(7, 1));
    })
    .await;
    assert_eq!(health(&stack).await.0, 200);
    assert!(chutes_is_disabled(&stack));

    eventually(Duration::from_secs(8), "two polls", || async {
        stack
            .cp
            .calls("GET", "/v1/internal/runtime-config")
            .await
            .len()
            >= 3
    })
    .await;
    let calls = stack.cp.calls("GET", "/v1/internal/runtime-config").await;
    assert!(
        calls[0].headers.get("if-none-match").is_none(),
        "nothing is held at the first load"
    );
    let held: Vec<_> = calls[1..]
        .iter()
        .map(|c| {
            c.headers
                .get("if-none-match")
                .map(|v| v.to_str().unwrap().to_string())
        })
        .collect();
    assert!(
        held.iter()
            .all(|tag| tag.as_deref().is_some_and(|t| t.starts_with("\"rc-"))),
        "every poll is conditional on the tag it holds: {held:?}"
    );
    assert!(held.windows(2).all(|pair| pair[0] == pair[1]));

    assert_eq!(refreshes(&stack, "changed", None), 1);
    assert!(refreshes(&stack, "unchanged", None) >= 1);
    assert_eq!(refreshes(&stack, "error", None), 0);
    assert!(chutes_is_disabled(&stack), "a 304 keeps the held settings");
    let versions: Vec<_> = stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == VERSION_METRIC)
        .collect();
    assert_eq!(
        versions.len(),
        1,
        "the version is recorded when a document is applied"
    );
}

#[tokio::test]
async fn an_error_or_an_unusable_answer_keeps_the_last_good_copy() {
    let stack = prepared(fast_poll(), |cp| {
        cp.runtime_config.serve(chutes_disabled(3, 1));
    })
    .await;
    assert!(chutes_is_disabled(&stack));

    // A server error: the last good copy stays, and so does readiness.
    stack.cp.runtime_config.fail(500);
    eventually(Duration::from_secs(5), "a failed poll", || async {
        refreshes(&stack, "error", None) >= 1
    })
    .await;
    assert!(
        chutes_is_disabled(&stack),
        "a failed poll does not reset the kill switch"
    );
    assert_eq!(health(&stack).await.0, 200, "readiness is not lost");

    // A document without the required `settings` section would silently reset every
    // switch to its default: it is refused.
    stack
        .cp
        .runtime_config
        .serve_refused(json!({"version": 4, "client": {"config_poll_secs": 1}}));
    eventually(Duration::from_secs(5), "the refused document", || async {
        refreshes(&stack, "error", Some("decode")) >= 1
    })
    .await;
    assert!(chutes_is_disabled(&stack));

    // Documents that would relax the switch or the poll are refused whole, one by one:
    // a zero poll, a poll of u64::MAX seconds (it would freeze every later change), an
    // empty `settings` section (it would read as "nothing disabled"), a missing key, and a
    // wrong-typed kill switch.
    let invalid = [
        runtime_config(5, json!({}), 0),
        json!({"version": 5, "settings": {"attested_3p": {}, "tinfoil_trust": {},
            "attested_3p_pins": {"chutes": {"families": []}}},
            "client": {"config_poll_secs": u64::MAX}}),
        json!({"version": 5, "settings": {"attested_3p": {}, "tinfoil_trust": {}},
            "client": {"config_poll_secs": 1}}),
        runtime_config(
            5,
            json!({"attested_3p_pins": {"chutes": {"families": 1}}}),
            1,
        ),
        json!({"version": 5, "settings": {}, "client": {"config_poll_secs": 1}}),
        json!({"version": 5, "settings": {"tinfoil_trust": {}}}),
        runtime_config(5, json!({"attested_3p": "chutes"}), 1),
        runtime_config(5, json!({"attested_3p": {"disabled_sources": null}}), 1),
        runtime_config(5, json!({"tinfoil_trust": {"router_sigstore": "no"}}), 1),
    ];
    for (n, doc) in invalid.into_iter().enumerate() {
        let refused = || {
            refreshes(&stack, "error", Some("invalid")) + refreshes(&stack, "error", Some("decode"))
        };
        let before = refused();
        stack.cp.runtime_config.serve_refused(doc);
        // Two more: a poll already in flight may still carry the previous document.
        eventually(Duration::from_secs(5), "the refused document", || async {
            refused() >= before + 2
        })
        .await;
        assert!(chutes_is_disabled(&stack), "refused document {n}");
        assert_eq!(health(&stack).await.0, 200);
    }

    // While the platform keeps failing, the age of the last good copy is visible.
    let ages: Vec<f64> = stack
        .metrics
        .get_metrics()
        .into_iter()
        .filter(|m| m.name == "cloud_api.runtime_config.last_good_age_seconds")
        .filter_map(|m| match m.value {
            services::metrics::capturing::MetricValue::Histogram(age) => Some(age),
            _ => None,
        })
        .collect();
    assert!(ages.len() >= 3 && ages.last() > ages.first(), "{ages:?}");
    assert_eq!(
        refreshes(&stack, "changed", None),
        1,
        "nothing else was applied"
    );

    // The platform recovers with a good document: it is applied. Its version is lower than
    // the held one: the version is a digest of the settings, not a counter.
    stack
        .cp
        .runtime_config
        .serve(runtime_config(2, json!({}), 1));
    eventually(Duration::from_secs(5), "the recovered document", || async {
        !chutes_is_disabled(&stack)
    })
    .await;
    assert_eq!(refreshes(&stack, "changed", None), 2);
}

#[tokio::test]
async fn a_served_switch_changes_a_routing_decision_without_a_restart() {
    let model = format!("nearai/runtime-config-{}", uuid::Uuid::new_v4());
    let stack = prepared(
        StackOptions {
            models: vec![CatalogModelFixture::listed(
                &model,
                QWEN_INPUT_COST,
                QWEN_OUTPUT_COST,
            )],
            ..fast_poll()
        },
        |cp| cp.runtime_config.serve(runtime_config(1, json!({}), 1)),
    )
    .await;

    // A NEAR provider is registered under the same name but the route names only the
    // attested third party, so the route filter keeps it out of every attempt.
    let near = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Near)
            .with_provider_source(ProviderSource::Vllm),
    );
    near.set_error_override(Some(CompletionError::HttpError {
        status_code: 503,
        message: "unavailable".to_string(),
        is_external: true,
    }))
    .await;
    stack
        .pool
        .register_provider(model.clone(), near.clone())
        .await;
    let chutes = Arc::new(
        MockProvider::new_accept_all()
            .with_tier(ProviderTier::Attested3p)
            .with_provider_source(ProviderSource::Chutes)
            .with_client_e2ee_support(false)
            .with_chat_signature_support(false),
    );
    stack
        .pool
        .register_pinned_provider(model.clone(), chutes.clone(), Some(1_000_000))
        .await;
    // The platform routes the model to the attested third party (a `chutes` candidate).
    let api_key = crate::cp::key("flip");
    let grant = crate::cp::GrantFixture::tenant();
    let mut admitted = grant.admitted();
    admitted.route[0].provider_type = cp_client::admit::ServedProviderType::Chutes;
    stack.cp.grant_admitted(&api_key, &grant, admitted).await;
    let ask = |max_tokens: i64| {
        stack.chat(
            &api_key,
            json!({
                "model": model,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": max_tokens,
            }),
        )
    };

    let response = ask(16).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(response.header("x-serving-provider"), "chutes");

    // cloud-platform switches the source off; the next poll applies it.
    stack.cp.runtime_config.serve(chutes_disabled(2, 1));
    eventually(Duration::from_secs(5), "the switch to apply", || async {
        chutes_is_disabled(&stack)
    })
    .await;
    let response = ask(17).await;
    // 502, not the 429 of the old fallback chain: the route names only the switched-off
    // source, nothing is left to try, and that is the generic "model unavailable"
    // answer. The NEAR provider is not tried in its place.
    assert_eq!(response.status_code(), 502, "{}", response.text());
    assert!(
        near.last_chat_params().await.is_none(),
        "the route excludes NEAR"
    );
    assert_eq!(
        chutes.last_chat_params().await.unwrap().max_tokens,
        Some(16),
        "a disabled source is not invoked"
    );

    // And back on: dropping the entry returns the default.
    stack
        .cp
        .runtime_config
        .serve(runtime_config(3, json!({}), 1));
    eventually(Duration::from_secs(5), "the switch to lift", || async {
        !chutes_is_disabled(&stack)
    })
    .await;
    let response = ask(18).await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert_eq!(response.header("x-serving-provider"), "chutes");
    assert_eq!(
        chutes.last_chat_params().await.unwrap().max_tokens,
        Some(18)
    );
}

#[tokio::test]
async fn a_request_never_reads_the_configuration() {
    let stack = Stack::start().await;
    assert_eq!(
        stack
            .cp
            .calls("GET", "/v1/internal/runtime-config")
            .await
            .len(),
        1,
        "one load at startup"
    );
    let (api_key, _) = stack.tenant("steady").await;
    for round in 1..=3 {
        let mark = stack.cp.mark().await;
        let response = stack
            .chat(
                &api_key,
                json!({
                    "model": E2E_QWEN_MODEL_NAME,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "max_tokens": 8,
                }),
            )
            .await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
        // The per-request pins leave the configuration call out (it is the process's own),
        // so the request is checked against the raw log as well: no configuration call
        // between the mark and now, however many requests ran.
        let mut allowed = TODAY_PER_REQUEST_CALLS.to_vec();
        allowed.push(crate::cp::SIGNATURE_WRITE_CALL);
        stack.cp.assert_only_calls(mark, &allowed).await;
        let raw: Vec<String> = stack
            .cp
            .requests()
            .await
            .iter()
            .skip(mark)
            .map(|r| format!("{} {}", r.method, r.url.path()))
            .collect();
        assert!(
            !raw.contains(&RUNTIME_CONFIG_CALL.to_string()),
            "request {round} read the runtime configuration: {raw:?}"
        );
    }
    // The requests' own background work is done, and none of it read the configuration. (The
    // five-minute poll is the only other caller, and it is not due.)
    stack.settled().await;
    assert_eq!(
        stack
            .cp
            .calls("GET", "/v1/internal/runtime-config")
            .await
            .len(),
        1,
        "requests added no configuration call"
    );
    // The secret the document carries is held, never published.
    assert!(!format!("{:?}", stack.metrics.get_metrics()).contains(RUNTIME_CONFIG_SECRET));
}
