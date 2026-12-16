use super::ItaVerifierNonce;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use std::{
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, SystemTime},
};

use crate::attestation::{
    compute_spki_hash, ports::AttestationServiceTrait, AttestationError, AttestationService,
};
use crate::models::ModelCaller;

use crate::attestation::ita::service_test_support::{
    ita_config, service_for_fake_ita, service_with_collectors, RecordingGatewayQuoteCollector,
    RecordingModelCollector,
};
use crate::attestation::ita::{
    client::client_test_support::{FakeIta, FakeStep},
    ItaTokenQuery,
};

type TestResult = Result<(), Box<dyn std::error::Error>>;

const CERT_A: &str = include_str!("../fixtures/tls_cert_a.pem");
const CERT_B: &str = include_str!("../fixtures/tls_cert_b.pem");
static TEMP_CERT_ID: AtomicUsize = AtomicUsize::new(0);

struct TempCert {
    path: PathBuf,
}

impl TempCert {
    fn new(label: &str) -> Result<Self, std::io::Error> {
        let id = TEMP_CERT_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("cloud-api-{label}-{}-{id}.pem", std::process::id()));
        File::create(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempCert {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn write_cert_at(path: &Path, pem: &str, modified: SystemTime) -> Result<(), std::io::Error> {
    let mut file = File::create(path)?;
    file.write_all(pem.as_bytes())?;
    file.set_modified(modified)
}

fn service_with_snapshot(
    cert_path: Option<String>,
    cache_enabled: bool,
    gateway_collector: RecordingGatewayQuoteCollector,
) -> Result<AttestationService, String> {
    let mut service = service_with_collectors(
        ita_config(false, "https://ita.example.test")?,
        None,
        gateway_collector,
        RecordingModelCollector::compatible(),
    );
    service.tls_cert_fingerprint = crate::attestation::TlsCertTracker::new(cert_path);
    service.report_cache = cache_enabled.then(|| {
        moka::future::Cache::builder()
            .max_capacity(16)
            .time_to_live(std::time::Duration::from_secs(60))
            .build()
    });
    Ok(service)
}

fn verifier_nonce() -> ItaVerifierNonce {
    ItaVerifierNonce {
        val: STANDARD.encode(b"verifier-value"),
        iat: STANDARD.encode(b"iat-bytes"),
        signature: STANDARD.encode(b"verifier-signature"),
    }
}

#[tokio::test]
async fn missing_fingerprint_preserves_existing_error_on_both_report_paths() -> TestResult {
    // Given: TLS fingerprinting is unavailable.
    let service = service_with_snapshot(None, false, RecordingGatewayQuoteCollector::default())?;
    let expected = "include_tls_fingerprint=true but TLS_CERT_PATH is not set or fingerprint could not be computed";

    // When: either report builder is asked to bind a TLS fingerprint.
    let report_error = match service
        .get_attestation_report(
            None,
            Some("ed25519".to_string()),
            Some("00".repeat(32)),
            None,
            true,
            None,
            ModelCaller::Anonymous,
        )
        .await
    {
        Ok(_) => return Err("missing fingerprint unexpectedly produced a report".into()),
        Err(error) => error,
    };
    let ita_error = service
        .collect_ita_gateway_quote(&verifier_nonce(), "ed25519", &"00".repeat(32), true, None)
        .await
        .expect_err("missing fingerprint must fail the ITA gateway quote");

    // Then: both retain the exact production error contract.
    assert!(
        matches!(report_error, AttestationError::InternalError(message) if message == expected)
    );
    assert!(matches!(ita_error, AttestationError::InternalError(message) if message == expected));
    Ok(())
}

#[tokio::test]
async fn static_fingerprint_keeps_existing_report_cache_hit() -> TestResult {
    // Given: a static TLS fingerprint and an enabled no-nonce report cache.
    let cert = TempCert::new("static-cache")?;
    write_cert_at(
        cert.path(),
        CERT_A,
        SystemTime::UNIX_EPOCH + Duration::from_secs(10),
    )?;
    let fingerprint = compute_spki_hash(
        cert.path()
            .to_str()
            .ok_or("temporary certificate path is not UTF-8")?,
    )?;
    let collector = RecordingGatewayQuoteCollector::default();
    let service = service_with_snapshot(
        Some(cert.path().to_string_lossy().into_owned()),
        true,
        collector.clone(),
    )?;

    // When: the same no-nonce report is requested twice.
    let first = service
        .get_attestation_report(
            None,
            Some("ed25519".to_string()),
            None,
            None,
            true,
            None,
            ModelCaller::Anonymous,
        )
        .await?;
    let second = service
        .get_attestation_report(
            None,
            Some("ed25519".to_string()),
            None,
            None,
            true,
            None,
            ModelCaller::Anonymous,
        )
        .await?;

    // Then: the byte-bearing report is reused and no second quote is collected.
    assert_eq!(
        first.gateway_attestation.report_data,
        second.gateway_attestation.report_data
    );
    assert_eq!(
        first.gateway_attestation.tls_cert_fingerprint,
        Some(fingerprint)
    );
    assert_eq!(collector.calls().len(), 1);
    Ok(())
}

#[tokio::test]
async fn rotated_certificate_rebuilds_cached_attestation_report() -> TestResult {
    // Given: report A is cached and the certificate file is then replaced by B.
    let cert = TempCert::new("report-rotation")?;
    let mtime_a = SystemTime::UNIX_EPOCH + Duration::from_secs(10);
    let mtime_b = SystemTime::UNIX_EPOCH + Duration::from_secs(20);
    write_cert_at(cert.path(), CERT_A, mtime_a)?;
    let fingerprint_a = compute_spki_hash(
        cert.path()
            .to_str()
            .ok_or("temporary certificate path is not UTF-8")?,
    )?;
    let collector = RecordingGatewayQuoteCollector::default();
    let service = service_with_snapshot(
        Some(cert.path().to_string_lossy().into_owned()),
        true,
        collector.clone(),
    )?;
    let first = service
        .get_attestation_report(
            None,
            Some("ed25519".to_string()),
            None,
            None,
            true,
            None,
            ModelCaller::Anonymous,
        )
        .await?;
    write_cert_at(cert.path(), CERT_B, mtime_b)?;
    let fingerprint_b = compute_spki_hash(
        cert.path()
            .to_str()
            .ok_or("temporary certificate path is not UTF-8")?,
    )?;

    // When: the same no-nonce report is requested after rotation.
    let second = service
        .get_attestation_report(
            None,
            Some("ed25519".to_string()),
            None,
            None,
            true,
            None,
            ModelCaller::Anonymous,
        )
        .await?;

    // Then: B is quoted instead of serving the cached A report.
    assert_eq!(
        first.gateway_attestation.tls_cert_fingerprint,
        Some(fingerprint_a)
    );
    assert_eq!(
        second.gateway_attestation.tls_cert_fingerprint,
        Some(fingerprint_b)
    );
    assert_eq!(collector.calls().len(), 2);
    Ok(())
}

#[tokio::test]
async fn rotated_certificate_is_bound_by_ita_without_report_request() -> TestResult {
    // Given: the tracker loaded A, then the certificate rotated without a report request.
    let cert = TempCert::new("ita-rotation")?;
    let mtime = SystemTime::UNIX_EPOCH + Duration::from_secs(10);
    write_cert_at(cert.path(), CERT_A, mtime)?;
    let server = FakeIta::start(vec![
        FakeStep::json(
            200,
            r#"{"val":"dmVyaWZpZXItdmFsdWU=","iat":"aWF0LWJ5dGVz","signature":"dmVyaWZpZXItc2lnbmF0dXJl"}"#,
        ),
        FakeStep::json(200, r#"{"token":"gateway.jwt"}"#),
    ])
    .await?;
    let collector = RecordingGatewayQuoteCollector::default();
    let mut service = service_for_fake_ita(&server, 0, collector.clone(), None)?;
    let path = cert
        .path()
        .to_str()
        .ok_or("certificate path is not UTF-8")?;
    service.tls_cert_fingerprint = crate::attestation::TlsCertTracker::new(Some(path.into()));
    let fingerprint_a = service
        .tls_cert_fingerprint
        .snapshot()
        .map(|snapshot| snapshot.fingerprint.clone());
    write_cert_at(cert.path(), CERT_B, mtime + Duration::from_secs(1))?;
    let fingerprint_b = compute_spki_hash(path)?;
    assert_ne!(fingerprint_a.as_deref(), Some(fingerprint_b.as_str()));

    // When: only the ITA token entry point is invoked.
    let response = service
        .get_ita_attestation_token(ItaTokenQuery {
            model: None,
            nonce: Some("00".repeat(32)),
            signing_algo: None,
            signing_address: None,
            include_tls_fingerprint: Some(true),
            policy_ids: None,
            policy_must_match: None,
            token_signing_alg: None,
        })
        .await?;

    // Then: ITA receives B and the collected quote binds those exact runtime bytes.
    assert_eq!(response.gateway.token, "gateway.jwt");
    let requests = server.requests();
    let body: serde_json::Value = serde_json::from_slice(&requests[1].body)?;
    let runtime_data = STANDARD.decode(
        body["tdx"]["runtime_data"]
            .as_str()
            .ok_or("missing ITA runtime data")?,
    )?;
    let binding: serde_json::Value = serde_json::from_slice(&runtime_data)?;
    assert_eq!(binding["tls_cert_fingerprint"], fingerprint_b);
    assert_eq!(
        collector.calls()[0].report_data,
        crate::attestation::ita::build_tdx_report_data(&verifier_nonce(), &runtime_data)?
    );
    Ok(())
}
