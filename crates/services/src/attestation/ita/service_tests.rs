use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::Value;
use sha2::{Digest, Sha512};

use super::{
    client::client_test_support::{FakeIta, FakeStep},
    ItaGatewaySigningAlg, ItaTokenQuery,
};
use crate::attestation::{ports::AttestationServiceTrait, AttestationError};

use super::service_test_support::{
    ita_config, service_for_fake_ita, service_for_fake_ita_with_timeout, service_with_ita_client,
    RecordingGatewayQuoteCollector, RecordingModelCollector,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[tokio::test]
async fn service_unavailable_when_ita_disabled_or_missing_config() -> TestResult {
    // Given: ITA is disabled on one service and enabled without a client on another.
    let disabled = service_with_ita_client(ita_config(false, "https://ita.example.test")?, None);
    let missing_client =
        service_with_ita_client(ita_config(true, "https://ita.example.test")?, None);

    // When: callers request an ITA attestation token.
    let disabled_error = disabled
        .get_ita_attestation_token(query(None))
        .await
        .expect_err("disabled ITA must fail");
    let missing_error = missing_client
        .get_ita_attestation_token(query(None))
        .await
        .expect_err("missing ITA client must fail");

    // Then: both errors are service-unavailable style variants for Task 5 mapping.
    assert!(matches!(
        disabled_error,
        AttestationError::ItaUnavailable { .. }
    ));
    assert!(matches!(
        missing_error,
        AttestationError::ItaUnavailable { .. }
    ));
    Ok(())
}

#[tokio::test]
async fn gateway_flow_gets_nonce_collects_bound_quote_then_attests() -> TestResult {
    // Given: a fake ITA upstream and a quote collector that records report_data bytes.
    let server = FakeIta::start(vec![
        FakeStep::json(
            200,
            r#"{"val":"dmVyaWZpZXItdmFsdWU=","iat":"aWF0LWJ5dGVz","signature":"dmVyaWZpZXItc2lnbmF0dXJl"}"#,
        ),
        FakeStep::json(200, r#"{"token":"gateway.jwt","request_id":"attest-1"}"#),
    ])
    .await?;
    let gateway_collector = RecordingGatewayQuoteCollector::default();
    let service = service_for_fake_ita(&server, 0, gateway_collector.clone(), None)?;

    // When: no model is requested.
    let response = service.get_ita_attestation_token(query(None)).await?;

    // Then: the service returns a gateway token and no model tokens.
    assert_eq!(response.gateway.token, "gateway.jwt");
    assert_eq!(response.gateway.ita_request_id.as_deref(), Some("attest-1"));
    assert!(response.models.is_empty());

    let ita_requests = server.requests();
    assert_eq!(ita_requests.len(), 2);
    assert_eq!(ita_requests[0].path, "/appraisal/v2/nonce");
    assert_eq!(ita_requests[1].path, "/appraisal/v2/attest");

    let attest_body: Value = serde_json::from_slice(&ita_requests[1].body)?;
    let runtime_data = STANDARD.decode(
        attest_body["tdx"]["runtime_data"]
            .as_str()
            .ok_or("missing runtime data")?,
    )?;
    let expected_report_data = expected_ita_report_data(&runtime_data);
    let calls = gateway_collector.calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].report_data, expected_report_data);
    Ok(())
}

#[tokio::test]
async fn model_flow_uses_canonical_model_and_returns_alias_metadata() -> TestResult {
    // Given: a model alias resolves to a canonical model with ITA-compatible provider evidence.
    let server = FakeIta::start(vec![
        FakeStep::json(
            200,
            r#"{"val":"dmVyaWZpZXItdmFsdWU=","iat":"aWF0LWJ5dGVz","signature":"dmVyaWZpZXItc2lnbmF0dXJl"}"#,
        ),
        FakeStep::json(200, r#"{"token":"gateway.jwt"}"#),
        FakeStep::json(200, r#"{"token":"model.jwt","request_id":"model-attest"}"#),
    ])
    .await?;
    let model_collector = RecordingModelCollector::compatible();
    let service = service_for_fake_ita(
        &server,
        0,
        RecordingGatewayQuoteCollector::default(),
        Some(model_collector.clone()),
    )?;

    // When: the request names the alias.
    let response = service
        .get_ita_attestation_token(query(Some("alias-model")))
        .await?;

    // Then: provider evidence is requested for the canonical name and alias metadata is preserved.
    assert_eq!(response.models.len(), 1);
    assert_eq!(response.models[0].model, "canonical-model");
    assert_eq!(response.models[0].attestation.token, "model.jwt");
    let alias = response
        .model_alias_resolved
        .as_ref()
        .ok_or("missing alias metadata")?;
    assert_eq!(alias.requested, "alias-model");
    assert_eq!(alias.canonical, "canonical-model");
    assert_eq!(model_collector.calls(), vec!["canonical-model"]);
    Ok(())
}

#[tokio::test]
async fn an_unlisted_model_is_unknown_to_the_public_token_flow() -> TestResult {
    // Given: the catalog holds an unlisted model, and the token is served to
    // the public, so no organization is known.
    let nonce_step = || {
        FakeStep::json(
            200,
            r#"{"val":"dmVyaWZpZXItdmFsdWU=","iat":"aWF0LWJ5dGVz","signature":"dmVyaWZpZXItc2lnbmF0dXJl"}"#,
        )
    };
    let mut errors = Vec::new();
    for model in ["unlisted-model", "no-such-model"] {
        let server = FakeIta::start(vec![nonce_step()]).await?;
        let model_collector = RecordingModelCollector::compatible();
        let service = service_for_fake_ita(
            &server,
            0,
            RecordingGatewayQuoteCollector::default(),
            Some(model_collector.clone()),
        )?;

        // When: the request names it.
        let error = service
            .get_ita_attestation_token(query(Some(model)))
            .await
            .expect_err("the model must not resolve");

        // Then: no provider evidence is collected for it.
        assert!(
            matches!(&error, AttestationError::UnknownModel(name) if name == model),
            "unexpected error for {model}: {error:?}"
        );
        assert!(model_collector.calls().is_empty());
        errors.push(error.to_string().replace(model, "<model>"));
    }

    // And: it is reported exactly like a model that does not exist.
    assert_eq!(errors[0], errors[1]);
    Ok(())
}

#[tokio::test]
async fn model_flow_fails_closed_on_incompatible_provider_evidence() -> TestResult {
    // Given: a model provider returns evidence without ITA-compatible GPU nonce binding.
    let server = FakeIta::start(vec![FakeStep::json(
        200,
        r#"{"val":"dmVyaWZpZXItdmFsdWU=","iat":"aWF0LWJ5dGVz","signature":"dmVyaWZpZXItc2lnbmF0dXJl"}"#,
    )])
    .await?;
    let model_collector = RecordingModelCollector::incompatible();
    let service = service_for_fake_ita(
        &server,
        0,
        RecordingGatewayQuoteCollector::default(),
        Some(model_collector),
    )?;

    // When: model evidence cannot be appraised.
    let error = service
        .get_ita_attestation_token(query(Some("alias-model")))
        .await
        .expect_err("incompatible evidence must fail");

    // Then: the service returns an explicit evidence/provider error and does not attest misleading tokens.
    assert!(matches!(
        error,
        AttestationError::ItaUnsupportedProviderEvidence
    ));
    assert_eq!(server.requests().len(), 1);
    Ok(())
}

#[tokio::test]
async fn ita_rate_limit_preserves_retry_after() -> TestResult {
    // Given: ITA returns a nonce, then rate-limits token appraisal.
    let server = FakeIta::start(vec![
        FakeStep::json(
            200,
            r#"{"val":"dmVyaWZpZXItdmFsdWU=","iat":"aWF0LWJ5dGVz","signature":"dmVyaWZpZXItc2lnbmF0dXJl"}"#,
        ),
        FakeStep::json(429, r#"{}"#).with_header("Retry-After", "2"),
    ])
    .await?;
    let service =
        service_for_fake_ita(&server, 0, RecordingGatewayQuoteCollector::default(), None)?;

    // When: token appraisal is rate-limited.
    let error = service
        .get_ita_attestation_token(query(None))
        .await
        .expect_err("rate limit must fail");

    // Then: Retry-After is retained for HTTP mapping.
    assert!(matches!(
        error,
        AttestationError::ItaRateLimited {
            retry_after: Some(value)
        } if value == "2"
    ));
    Ok(())
}

#[tokio::test]
async fn ita_timeout_maps_to_timeout_error() -> TestResult {
    // Given: ITA stalls on the verifier nonce request.
    let server = FakeIta::start(vec![FakeStep::Hang]).await?;
    let service = service_for_fake_ita_with_timeout(
        &server,
        0,
        25,
        RecordingGatewayQuoteCollector::default(),
        None,
    )?;

    // When: the ITA client times out.
    let error = service
        .get_ita_attestation_token(query(None))
        .await
        .expect_err("timeout must fail");

    // Then: the service exposes a typed timeout error for Task 5.
    assert!(matches!(error, AttestationError::ItaTimeout));
    Ok(())
}

fn query(model: Option<&str>) -> ItaTokenQuery {
    ItaTokenQuery {
        model: model.map(str::to_string),
        nonce: Some("00".repeat(32)),
        signing_algo: Some(ItaGatewaySigningAlg::Ed25519),
        signing_address: None,
        include_tls_fingerprint: Some(false),
        policy_ids: None,
        policy_must_match: None,
        token_signing_alg: None,
    }
}

#[tokio::test]
async fn model_flow_keeps_single_provider_evidence_with_mixed_arch_fleets() -> TestResult {
    use std::sync::Arc;

    use config::ExternalProvidersConfig;
    use inference_providers::attested::nearai::{Config, Provider};
    use wiremock::{
        matchers::{method, path},
        Mock, MockServer, Request, ResponseTemplate,
    };

    use super::ProviderPoolModelAttestationCollector;
    use crate::inference_provider_pool::InferenceProviderPool;

    let hopper = MockServer::start().await;
    let blackwell = MockServer::start().await;
    let pool = Arc::new(InferenceProviderPool::new(
        None,
        ExternalProvidersConfig::default(),
    ));
    let mut providers = Vec::new();
    for (backend, arch) in [(&hopper, "HOPPER"), (&blackwell, "BLACKWELL")] {
        Mock::given(method("GET"))
            .and(path("/v1/attestation/report"))
            .respond_with(move |request: &Request| {
                let nonce = request
                    .url
                    .query_pairs()
                    .find(|(key, _)| key == "nonce")
                    .map(|(_, value)| value.into_owned())
                    .unwrap_or_default();
                let mut report = super::service_test_support::model_evidence(&nonce, arch);
                report.insert("signing_public_key".into(), Value::String("11".repeat(32)));
                report.insert("all_attestations".into(), serde_json::json!([{}]));
                ResponseTemplate::new(200).set_body_json(report)
            })
            .mount(backend)
            .await;
        let provider: Arc<dyn inference_providers::InferenceProvider + Send + Sync> =
            Arc::new(Provider::new(Config {
                base_url: backend.uri(),
                api_key: None,
                completion_timeout_seconds: 5,
                control_timeout_seconds: 5,
            }));
        providers.push(("canonical-model".to_string(), provider));
    }
    pool.register_providers(providers).await;

    // Gateway reports still include both fleets; ITA must select one provider
    // before building its single-architecture GPU evidence request.
    let gateway_reports = pool
        .get_attestation_report("canonical-model".into(), None, None, None, false, None)
        .await?;
    assert_eq!(gateway_reports.len(), 2);
    let secondary_requests = blackwell.received_requests().await.unwrap().len();

    let server = FakeIta::start(vec![
        FakeStep::json(
            200,
            r#"{"val":"dmVyaWZpZXItdmFsdWU=","iat":"aWF0LWJ5dGVz","signature":"dmVyaWZpZXItc2lnbmF0dXJl"}"#,
        ),
        FakeStep::json(200, r#"{"token":"gateway.jwt"}"#),
        FakeStep::json(200, r#"{"token":"model.jwt"}"#),
    ])
    .await?;
    let mut service =
        service_for_fake_ita(&server, 0, RecordingGatewayQuoteCollector::default(), None)?;
    service.model_attestation_collector =
        Arc::new(ProviderPoolModelAttestationCollector::new(pool));

    let response = service
        .get_ita_attestation_token(query(Some("canonical-model")))
        .await?;
    assert_eq!(response.models.len(), 1);
    assert_eq!(response.models[0].attestation.token, "model.jwt");
    let ita_requests = server.requests();
    assert_eq!(ita_requests.len(), 3);
    let model_body: Value = serde_json::from_slice(&ita_requests[2].body)?;
    assert_eq!(model_body["nvgpu"]["arch"], "HOPPER");
    assert_eq!(
        model_body["nvgpu"]["evidence_list"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        blackwell.received_requests().await.unwrap().len(),
        secondary_requests,
        "ITA should stop after the first successful provider"
    );
    Ok(())
}

fn expected_ita_report_data(runtime_data: &[u8]) -> Vec<u8> {
    let mut hasher = Sha512::new();
    hasher.update(b"verifier-valueiat-bytes");
    hasher.update(runtime_data);
    hasher.finalize().to_vec()
}

const NONCE_BODY: &str =
    r#"{"val":"dmVyaWZpZXItdmFsdWU=","iat":"aWF0LWJ5dGVz","signature":"dmVyaWZpZXItc2lnbmF0dXJl"}"#;

async fn error_for_verifier_400(
    steps: Vec<FakeStep>,
    query: ItaTokenQuery,
) -> Result<AttestationError, Box<dyn std::error::Error>> {
    let server = FakeIta::start(steps).await?;
    let service =
        service_for_fake_ita(&server, 0, RecordingGatewayQuoteCollector::default(), None)?;
    Ok(service
        .get_ita_attestation_token(query)
        .await
        .expect_err("a verifier 400 must fail"))
}

#[tokio::test]
async fn attest_400_blames_the_caller_only_when_the_caller_sent_policy() -> TestResult {
    let attest_400 = || {
        vec![
            FakeStep::json(200, NONCE_BODY),
            FakeStep::json(400, r#"{"message":"bad request"}"#),
        ]
    };

    let without_policy = error_for_verifier_400(attest_400(), query(None)).await?;
    assert!(
        matches!(without_policy, AttestationError::ItaInvalidEvidence { .. }),
        "{without_policy:?}"
    );

    for policy in [
        ItaTokenQuery {
            policy_must_match: Some(false),
            ..query(None)
        },
        ItaTokenQuery {
            token_signing_alg: Some(config::ItaTokenSigningAlg::Rs256),
            ..query(None)
        },
    ] {
        let with_policy = error_for_verifier_400(attest_400(), policy).await?;
        assert!(
            matches!(with_policy, AttestationError::ItaRequestRejected { .. }),
            "{with_policy:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn nonce_400_is_never_blamed_on_the_caller() -> TestResult {
    let policy = ItaTokenQuery {
        policy_must_match: Some(true),
        ..query(None)
    };
    let error = error_for_verifier_400(vec![FakeStep::json(400, "{}")], policy).await?;
    assert!(
        matches!(error, AttestationError::ItaBadUpstream { .. }),
        "{error:?}"
    );
    Ok(())
}

#[test]
fn provider_errors_keep_their_kind_through_the_service_error() {
    use inference_providers::models::AttestationError as Provider;

    assert!(matches!(
        AttestationError::from(Provider::SigningAddressNotFound("0xabc".into())),
        AttestationError::SigningAddressNotFound(address) if address == "0xabc"
    ));
    assert!(matches!(
        AttestationError::from(Provider::ProviderNotFound("m".into())),
        AttestationError::NoProviderForModel(model) if model == "m"
    ));
    for other in [
        Provider::FetchError("x".into()),
        Provider::InvalidResponse("x".into()),
        Provider::Unknown("x".into()),
    ] {
        assert!(matches!(
            AttestationError::from(other),
            AttestationError::ProviderError(_)
        ));
    }
}
