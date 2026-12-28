use super::*;
use crate::attested::nearai::{Config, Provider};
use crate::InferenceProvider;
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use wiremock::matchers::{header, method, path, query_param};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

fn harness(server: &MockServer) -> (Provider, Client, UrlParts) {
    let base_url = format!("http://model.mock.test:{}", server.address().port());
    let provider = Provider::new(Config {
        base_url: base_url.clone(),
        api_key: Some("test-backend-token".into()),
        completion_timeout_seconds: 5,
        control_timeout_seconds: 5,
    });
    let mut builder = Client::builder()
        .no_proxy()
        .resolve("mock.test", *server.address());
    for index in 0..3 {
        builder = builder.resolve(&format!("model-i{index}.mock.test"), *server.address());
    }
    (
        provider,
        builder.build().unwrap(),
        rotation::split_inference_url(&url::Url::parse(&base_url).unwrap()).unwrap(),
    )
}

fn query(address: Option<&str>) -> ReportQuery {
    ReportQuery::new(
        "test/model".into(),
        Some("ed25519".into()),
        Some("aa".repeat(32)),
        address.map(str::to_owned),
        true,
    )
}

async fn count_mock(server: &MockServer, count: usize) {
    Mock::given(method("GET"))
        .and(path("/backends/count"))
        .and(query_param("domain", "model.mock.test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "healthy": count,
            "total": count,
        })))
        .mount(server)
        .await;
}

async fn report_mock(server: &MockServer, index: usize, status: u16) {
    Mock::given(method("GET"))
        .and(path("/v1/attestation/report"))
        .and(header(
            "host",
            format!("model-i{index}.mock.test:{}", server.address().port()),
        ))
        .respond_with(ResponseTemplate::new(status).set_body_json(json!({
            "model_name": "test/model",
            "signing_public_key": "shared-key",
            "request_nonce": "aa".repeat(32),
            "intel_quote": format!("quote-{index}"),
            "compose_manager_attestation": { "actions": [{ "node": index }] },
        })))
        .mount(server)
        .await;
}

#[tokio::test]
async fn attestation_collection_keeps_all_shared_signer_reports_and_parameters() {
    let server = MockServer::start().await;
    count_mock(&server, 3).await;
    for index in 0..3 {
        report_mock(&server, index, 200).await;
    }
    let (provider, client, parts) = harness(&server);
    let reports = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query(None), None)
        .await
        .unwrap();

    assert_eq!(reports.len(), 3);
    for (index, report) in reports.iter().enumerate() {
        assert_eq!(report["intel_quote"], format!("quote-{index}"));
        assert_eq!(report["signing_public_key"], "shared-key");
        assert_eq!(
            report["compose_manager_attestation"]["actions"][0]["node"],
            index
        );
    }
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 5, "two count reads plus three backends");
    for request in requests {
        if request.url.path() == "/backends/count" {
            assert!(!request.headers.contains_key("authorization"));
        } else {
            let params: std::collections::HashMap<_, _> = request.url.query_pairs().collect();
            assert_eq!(params["model"], "test/model");
            assert_eq!(params["signing_algo"], "ed25519");
            assert_eq!(params["nonce"], "aa".repeat(32));
            assert_eq!(params["include_tls_fingerprint"], "true");
            assert_eq!(
                request.headers["authorization"],
                "Bearer test-backend-token"
            );
        }
    }
}

#[tokio::test]
async fn attestation_collection_finds_requested_signer_on_later_backend() {
    let server = MockServer::start().await;
    count_mock(&server, 3).await;
    for (index, status) in [404, 200, 404].into_iter().enumerate() {
        report_mock(&server, index, status).await;
    }
    let (provider, client, parts) = harness(&server);
    let reports = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query(Some("target")), None)
        .await
        .unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0]["intel_quote"], "quote-1");
    for request in server.received_requests().await.unwrap() {
        if request.url.path() == "/v1/attestation/report" {
            assert!(request
                .url
                .query_pairs()
                .any(|(key, value)| key == "signing_address" && value == "target"));
        }
    }
}

#[tokio::test]
async fn attestation_collection_reports_missing_signer_after_searching_backends() {
    let server = MockServer::start().await;
    count_mock(&server, 3).await;
    for index in 0..3 {
        report_mock(&server, index, 404).await;
    }
    let (provider, client, parts) = harness(&server);
    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query(Some("missing")), None)
        .await;
    assert!(matches!(
        result,
        Err(AttestationError::SigningAddressNotFound(address)) if address == "missing"
    ));
    assert_eq!(server.received_requests().await.unwrap().len(), 5);
}

#[tokio::test]
async fn attestation_collection_does_not_return_partial_reports_on_backend_failure() {
    for failed_status in [404, 503] {
        let server = MockServer::start().await;
        count_mock(&server, 3).await;
        for (index, status) in [200, failed_status, 200].into_iter().enumerate() {
            report_mock(&server, index, status).await;
        }
        let (provider, client, parts) = harness(&server);
        let result = provider
            .fleet
            .collect_indexed_reports(&parts, &client, &client, &query(None), None)
            .await;
        let Err(AttestationError::FetchError(message)) = result else {
            panic!("backend failure must reject the entire collection");
        };
        if failed_status == 404 {
            assert!(message.contains("Backend index 1"));
            assert!(message.contains("no attestation report for model test/model (HTTP 404)"));
            assert!(!message.contains("Signing address"));
        }
    }
}

#[tokio::test]
async fn ephemeral_routing_uses_a_matching_report_despite_an_unrelated_failure() {
    let server = MockServer::start().await;
    count_mock(&server, 3).await;
    report_mock(&server, 0, 503).await;
    report_mock(&server, 2, 404).await;
    let key = "ab".repeat(32);
    Mock::given(method("GET"))
        .and(path("/v1/attestation/report"))
        .and(header(
            "host",
            format!("model-i1.mock.test:{}", server.address().port()),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "key_mode": "ephemeral",
            "model_name": "test/model",
            "signing_algo": "ed25519",
            "signing_public_key": key,
        })))
        .mount(&server)
        .await;
    let (provider, client, parts) = harness(&server);
    let lookup = ReportQuery::ephemeral_lookup("test/model".into(), &key).unwrap();

    let reports = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &lookup, Some(&key))
        .await
        .unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0]["signing_public_key"], key);

    let other_key = "cd".repeat(32);
    let other_lookup = ReportQuery::ephemeral_lookup("test/model".into(), &other_key).unwrap();
    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &other_lookup, Some(&other_key))
        .await;
    assert!(matches!(result, Err(AttestationError::FetchError(_))));

    let public_query = ReportQuery::ephemeral(
        "test/model".into(),
        "ed25519".into(),
        "aa".repeat(32),
        Some(key),
    );
    let public_result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &public_query, None)
        .await;
    assert_eq!(public_result.unwrap().len(), 1);
}

struct ChangingCount(AtomicUsize);

impl Respond for ChangingCount {
    fn respond(&self, _: &Request) -> ResponseTemplate {
        let count = if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
            3
        } else {
            2
        };
        ResponseTemplate::new(200).set_body_json(json!({ "healthy": count }))
    }
}

#[tokio::test]
async fn attestation_collection_rejects_count_change() {
    let server = MockServer::start().await;
    Mock::given(path("/backends/count"))
        .respond_with(ChangingCount(AtomicUsize::new(0)))
        .mount(&server)
        .await;
    for index in 0..3 {
        report_mock(&server, index, 200).await;
    }
    let (provider, client, parts) = harness(&server);
    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query(None), None)
        .await;
    assert!(matches!(
        result,
        Err(AttestationError::FetchError(message)) if message.contains("count changed")
    ));
}

struct UnavailableRecheck(AtomicUsize);

impl Respond for UnavailableRecheck {
    fn respond(&self, _: &Request) -> ResponseTemplate {
        if self.0.fetch_add(1, Ordering::Relaxed) == 0 {
            ResponseTemplate::new(200).set_body_json(json!({ "healthy": 3 }))
        } else {
            ResponseTemplate::new(503)
        }
    }
}

#[tokio::test]
async fn attestation_collection_rejects_unavailable_recheck_with_context() {
    let server = MockServer::start().await;
    Mock::given(path("/backends/count"))
        .respond_with(UnavailableRecheck(AtomicUsize::new(0)))
        .mount(&server)
        .await;
    for index in 0..3 {
        report_mock(&server, index, 200).await;
    }
    let (provider, client, parts) = harness(&server);
    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query(None), None)
        .await;
    assert!(matches!(
        result,
        Err(AttestationError::FetchError(message))
            if message.contains("count recheck failed after querying 3 backends")
                && message.contains("count_status: 503")
    ));
    assert_eq!(server.received_requests().await.unwrap().len(), 5);
}

#[tokio::test]
async fn attestation_collection_rejects_empty_or_oversized_count_without_probing() {
    for count in [0, rotation::MAX_FANOUT + 1] {
        let server = MockServer::start().await;
        count_mock(&server, count).await;
        let (provider, client, parts) = harness(&server);
        let result = provider
            .fleet
            .collect_indexed_reports(&parts, &client, &client, &query(None), None)
            .await;
        assert!(result.is_err());
        if count == 0 {
            assert!(matches!(result, Err(AttestationError::ProviderNotFound(_))));
        }
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }
}

#[tokio::test]
async fn attestation_collection_reports_no_serving_backends_when_domain_unregistered() {
    let server = MockServer::start().await;
    Mock::given(path("/backends/count"))
        .respond_with(
            ResponseTemplate::new(404)
                .set_body_json(json!({ "error": "no backends registered for domain" })),
        )
        .mount(&server)
        .await;
    let (provider, client, parts) = harness(&server);
    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query(None), None)
        .await;
    assert!(matches!(result, Err(AttestationError::ProviderNotFound(_))));
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[tokio::test]
async fn ephemeral_discovery_distinguishes_an_empty_fleet_from_a_failed_count() {
    let query =
        ReportQuery::ephemeral("test/model".into(), "ed25519".into(), "aa".repeat(32), None);
    for status in [200, 404, 503] {
        let server = MockServer::start().await;
        if status == 200 {
            count_mock(&server, 0).await;
        } else {
            Mock::given(path("/backends/count"))
                .respond_with(ResponseTemplate::new(status))
                .mount(&server)
                .await;
        }
        let (provider, client, parts) = harness(&server);
        let error = provider
            .fleet
            .collect_indexed_reports(&parts, &client, &client, &query, None)
            .await
            .unwrap_err();
        if status == 503 {
            assert!(matches!(error, AttestationError::FetchError(_)));
        } else {
            assert!(matches!(error, AttestationError::NoServingBackends));
        }
    }
}

#[tokio::test]
async fn attestation_collection_fails_when_discovery_is_unavailable() {
    let server = MockServer::start().await;
    Mock::given(path("/backends/count"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&server)
        .await;
    let (provider, client, parts) = harness(&server);
    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query(None), None)
        .await;
    assert!(matches!(result, Err(AttestationError::FetchError(_))));
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[tokio::test]
async fn attestation_collection_deadline_includes_discovery_and_reports() {
    let server = MockServer::start().await;
    Mock::given(path("/backends/count"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({ "healthy": 1 }))
                .set_delay(Duration::from_millis(600)),
        )
        .mount(&server)
        .await;
    Mock::given(path("/v1/attestation/report"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({ "intel_quote": "report" }))
                .set_delay(Duration::from_millis(600)),
        )
        .mount(&server)
        .await;
    let (mut provider, client, parts) = harness(&server);
    Arc::get_mut(&mut provider.fleet)
        .unwrap()
        .config
        .control_timeout_seconds = 1;
    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query(None), None)
        .await;
    assert!(matches!(
        result,
        Err(AttestationError::FetchError(message)) if message == "Attestation collection timed out"
    ));
}

#[tokio::test]
async fn attestation_collection_preserves_nonrotation_provider() {
    let server = MockServer::start().await;
    Mock::given(path("/v1/attestation/report"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "intel_quote": "local-report"
        })))
        .expect(1)
        .mount(&server)
        .await;
    let provider = Provider::new(Config {
        base_url: server.uri(),
        api_key: None,
        completion_timeout_seconds: 5,
        control_timeout_seconds: 5,
    });
    let reports = provider
        .get_attestation_reports("model".into(), None, None, None, false)
        .await
        .unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0]["intel_quote"], "local-report");
    server.verify().await;
}

#[tokio::test]
async fn attestation_collection_preserves_direct_fqdn_without_registry_probe() {
    let server = MockServer::start().await;
    Mock::given(path("/v1/attestation/report"))
        .and(header(
            "host",
            format!("host.docker.internal:{}", server.address().port()),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "intel_quote": "direct-report"
        })))
        .expect(1)
        .mount(&server)
        .await;
    let mut provider = Provider::new(Config {
        base_url: format!("http://host.docker.internal:{}", server.address().port()),
        api_key: None,
        completion_timeout_seconds: 5,
        control_timeout_seconds: 5,
    });
    Arc::get_mut(&mut provider.fleet).unwrap().client = Client::builder()
        .no_proxy()
        .resolve("host.docker.internal", *server.address())
        .build()
        .unwrap();
    let reports = provider
        .get_attestation_reports("model".into(), None, None, None, false)
        .await
        .unwrap();
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0]["intel_quote"], "direct-report");
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
    server.verify().await;
}

#[test]
fn attestation_collection_requires_known_or_discovered_proxy_capability() {
    let provider_for = |base_url: &str| {
        Provider::new(Config {
            base_url: base_url.into(),
            api_key: None,
            completion_timeout_seconds: 5,
            control_timeout_seconds: 5,
        })
    };
    let builtin = provider_for("https://model.completions.near.ai");
    assert_eq!(builtin.fleet.backend_count(), 0);
    assert!(builtin.fleet.attestation_rotation_parts().is_some());

    let lookalike = provider_for("https://model.completions.near.ai.example.org");
    assert!(lookalike.fleet.attestation_rotation_parts().is_none());

    let custom = provider_for("https://model.custom-proxy.example.org");
    assert!(custom.fleet.attestation_rotation_parts().is_none());
    custom.set_backend_count(2);
    assert_eq!(
        custom.fleet.attestation_rotation_parts().unwrap().host,
        "model.custom-proxy.example.org"
    );
    custom.set_backend_count(0);
    assert!(
        custom.fleet.attestation_rotation_parts().is_some(),
        "an empty or unavailable registry must not downgrade a known proxy to singleton"
    );
}

#[tokio::test]
async fn ephemeral_public_collection_keeps_evidence_when_membership_changes() {
    let server = MockServer::start().await;
    Mock::given(path("/backends/count"))
        .respond_with(ChangingCount(AtomicUsize::new(0)))
        .mount(&server)
        .await;
    let key = "ab".repeat(32);
    Mock::given(path("/v1/attestation/report"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "key_mode": "ephemeral", "model_name": "test/model", "signing_algo": "ed25519",
            "signing_public_key": key, "intel_quote": "opaque-quote"
        })))
        .mount(&server)
        .await;
    let (provider, client, parts) = harness(&server);
    let query =
        ReportQuery::ephemeral("test/model".into(), "ed25519".into(), "aa".repeat(32), None);

    let reports = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query, None)
        .await
        .unwrap();

    assert_eq!(reports.len(), 3);
    assert_eq!(reports[0]["intel_quote"], "opaque-quote");
    assert!(provider.fleet.ephemeral_routes.read().unwrap().is_empty());
}

#[tokio::test]
async fn ephemeral_public_collection_with_only_legacy_reports_returns_provider_unavailable() {
    let server = MockServer::start().await;
    count_mock(&server, 3).await;
    for index in 0..3 {
        report_mock(&server, index, 200).await;
    }
    let (provider, client, parts) = harness(&server);
    let query =
        ReportQuery::ephemeral("test/model".into(), "ed25519".into(), "aa".repeat(32), None);

    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query, None)
        .await;

    assert!(
        matches!(result, Err(AttestationError::ProviderNotFound(model)) if model == "test/model")
    );
}

#[tokio::test]
async fn ephemeral_public_collection_preserves_success_at_deadline_in_both_orders() {
    for slow_index in [0, 1] {
        let server = MockServer::start().await;
        count_mock(&server, 2).await;

        for index in 0..2 {
            let delay = if index == slow_index {
                Duration::from_secs(3)
            } else {
                Duration::from_millis(20)
            };
            Mock::given(path("/v1/attestation/report"))
                .and(header(
                    "host",
                    format!("model-i{index}.mock.test:{}", server.address().port()),
                ))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(json!({
                            "key_mode": "ephemeral",
                            "model_name": "test/model",
                            "signing_algo": "ed25519",
                            "signing_public_key": "ab".repeat(32),
                            "intel_quote": format!("quote-{index}"),
                        }))
                        .set_delay(delay),
                )
                .mount(&server)
                .await;
        }

        let (mut provider, client, parts) = harness(&server);
        Arc::get_mut(&mut provider.fleet)
            .unwrap()
            .config
            .control_timeout_seconds = 1;
        let query =
            ReportQuery::ephemeral("test/model".into(), "ed25519".into(), "aa".repeat(32), None);

        let reports = provider
            .fleet
            .collect_indexed_reports(&parts, &client, &client, &query, None)
            .await
            .unwrap();

        assert_eq!(reports.len(), 1);
        assert_eq!(
            reports[0]["intel_quote"],
            format!("quote-{}", 1 - slow_index)
        );
        // The deadline prevents confirming membership, so do not cache indices.
        assert!(provider.fleet.ephemeral_routes.read().unwrap().is_empty());
    }
}

#[tokio::test]
async fn ephemeral_public_collection_without_success_returns_collection_error() {
    let server = MockServer::start().await;
    count_mock(&server, 1).await;
    Mock::given(path("/v1/attestation/report"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(3)))
        .mount(&server)
        .await;

    let (mut provider, client, parts) = harness(&server);
    Arc::get_mut(&mut provider.fleet)
        .unwrap()
        .config
        .control_timeout_seconds = 1;
    let query =
        ReportQuery::ephemeral("test/model".into(), "ed25519".into(), "aa".repeat(32), None);

    let result = provider
        .fleet
        .collect_indexed_reports(&parts, &client, &client, &query, None)
        .await;

    assert!(matches!(result, Err(AttestationError::FetchError(_))));
}

#[tokio::test]
async fn ephemeral_public_collection_returns_healthy_reports_after_short_grace() {
    for slow_index in [0, 1] {
        let server = MockServer::start().await;
        count_mock(&server, 2).await;

        for index in 0..2 {
            let delay = if index == slow_index {
                Duration::from_secs(3)
            } else {
                Duration::from_millis(20)
            };
            Mock::given(path("/v1/attestation/report"))
                .and(header(
                    "host",
                    format!("model-i{index}.mock.test:{}", server.address().port()),
                ))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(json!({
                            "key_mode": "ephemeral",
                            "model_name": "test/model",
                            "signing_algo": "ed25519",
                            "signing_public_key": "ab".repeat(32),
                            "intel_quote": format!("quote-{index}"),
                        }))
                        .set_delay(delay),
                )
                .mount(&server)
                .await;
        }

        let (mut provider, client, parts) = harness(&server);
        Arc::get_mut(&mut provider.fleet)
            .unwrap()
            .config
            .control_timeout_seconds = 300;
        let query =
            ReportQuery::ephemeral("test/model".into(), "ed25519".into(), "aa".repeat(32), None);

        let started = std::time::Instant::now();
        let reports = provider
            .fleet
            .collect_indexed_reports(&parts, &client, &client, &query, None)
            .await
            .unwrap();

        assert!(started.elapsed() < Duration::from_secs(3));
        assert_eq!(reports.len(), 1);
        assert_eq!(
            reports[0]["intel_quote"],
            format!("quote-{}", 1 - slow_index)
        );
        // The deadline prevents confirming membership, so do not cache indices.
        assert!(provider.fleet.ephemeral_routes.read().unwrap().is_empty());
    }
}
