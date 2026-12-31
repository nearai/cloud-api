use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde_json::{json, Map, Value};

use super::evidence_test_support::{
    canonical_pem_chain_b64, effective_policy, gateway_quote, gpu_nonce, model_evidence,
    model_evidence_with_certificate, model_request, runtime_data, verifier_nonce, TestResult,
    POLICY_A, TEST_CERT_DER,
};
use super::tdx_tests::expected_tdx_json;
use super::*;

#[test]
fn maps_tdx_and_matching_nvgpu_to_exact_ita_json() -> TestResult {
    // Given: gateway TDX evidence and model GPU evidence bound to the ITA-derived nonce.
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let model_evidence = vec![model_evidence("HOPPER", &gpu_nonce())];

    // When: the combined request is built.
    let request = build_model_attest_request(ItaModelEvidenceInput {
        gateway: &gateway,
        model_attestations: &model_evidence,
        verifier_nonce: &verifier_nonce(),
        policy: effective_policy(POLICY_A)?,
    })?;

    // Then: the ITA request includes verifier nonce, derived GPU nonce, arch, and evidence list.
    assert_eq!(
        serde_json::to_value(request)?,
        json!({
            "policy_ids": [POLICY_A],
            "token_signing_alg": "RS256",
            "policy_must_match": true,
            "tdx": expected_tdx_json(),
            "nvgpu": {
                "verifier_nonce": {
                    "val": "dmVyaWZpZXItdmFsdWU=",
                    "iat": "aWF0LWJ5dGVz",
                    "signature": "dmVyaWZpZXItc2lnbmF0dXJl"
                },
                "gpu_nonce": gpu_nonce(),
                "arch": "HOPPER",
                "evidence_list": [{
                    "certificate": canonical_pem_chain_b64(&[TEST_CERT_DER]),
                    "evidence": "ZXZpZGVuY2U="
                }]
            }
        })
    );
    Ok(())
}

#[test]
fn gpu_nonce_uses_decoded_nonce_bytes_not_base64_text() -> TestResult {
    // Given: model GPU evidence is bound to SHA256(decoded Val || Iat).
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let model_evidence = vec![model_evidence("HOPPER", &gpu_nonce())];

    // When: the evidence mapper derives the ITA GPU nonce.
    let request = model_request(&gateway, &model_evidence)?;

    // Then: the output GPU nonce matches decoded-byte material and preserves verifier signature.
    let value = serde_json::to_value(request)?;
    assert_eq!(value["nvgpu"]["gpu_nonce"], gpu_nonce());
    assert_eq!(
        value["nvgpu"]["verifier_nonce"]["signature"],
        "dmVyaWZpZXItc2lnbmF0dXJl"
    );
    Ok(())
}

#[test]
fn fails_closed_on_a_missing_gpu_evidence_field() {
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    for (payload, missing) in [
        (
            json!({"gpu_nonce": gpu_nonce(), "arch": "HOPPER",
                   "evidence_list": [{"certificate": "Y2VydA=="}]}),
            "nvgpu.evidence_list.evidence",
        ),
        (
            json!({"gpu_nonce": gpu_nonce(),
                   "evidence_list": [{"certificate": "Y2VydA==", "evidence": "ZXZpZGVuY2U="}]}),
            "nvgpu.arch",
        ),
    ] {
        let mut evidence = Map::new();
        evidence.insert(
            "nvidia_payload".to_string(),
            Value::String(payload.to_string()),
        );

        let error = model_request(&gateway, &[evidence]).expect_err(missing);

        assert!(
            matches!(error, ItaEvidenceError::MissingField(field) if field == missing),
            "{missing}: {error:?}"
        );
    }
}

#[test]
fn fails_closed_on_inconsistent_gpu_arch() {
    // Given: model evidence entries disagree on the GPU architecture.
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let evidence = vec![
        model_evidence("HOPPER", &gpu_nonce()),
        model_evidence("BLACKWELL", &gpu_nonce()),
    ];

    // When: the model mapper combines evidence entries.
    let error = model_request(&gateway, &evidence).expect_err("mixed GPU arch must fail");

    // Then: the error preserves both architecture values for diagnosis.
    assert!(matches!(
        error,
        ItaEvidenceError::InconsistentGpuArch { .. }
    ));
}

#[test]
fn fails_closed_on_nonce_mismatch() {
    // Given: model GPU evidence bound to a nonce other than the ITA-derived nonce.
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let evidence = vec![model_evidence("HOPPER", &"00".repeat(32))];

    // When: the model mapper checks the GPU nonce binding.
    let error = model_request(&gateway, &evidence).expect_err("nonce mismatch must fail");

    // Then: the request is rejected instead of emitting gateway-only output.
    assert!(matches!(error, ItaEvidenceError::GpuNonceMismatch));
}

#[test]
fn fails_closed_on_unsupported_provider_evidence() {
    // Given: a Chutes-style report without an ITA GPU nonce binding.
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let mut evidence = Map::new();
    evidence.insert("intel_quote".to_string(), Value::String("0102".to_string()));
    evidence.insert(
        "nvidia_payload".to_string(),
        Value::String(json!({"arch":"HOPPER","evidence_list":[{"certificate":"Y2VydA==","evidence":"ZXZpZGVuY2U="}]}).to_string()),
    );

    // When: the ITA mapper cannot prove the GPU evidence used the ITA nonce.
    let error = model_request(&gateway, &[evidence]).expect_err("unsupported provider must fail");

    // Then: the model request fails closed rather than silently returning gateway-only output.
    assert!(matches!(
        error,
        ItaEvidenceError::UnsupportedProviderEvidence
    ));
}

#[test]
fn normalizes_cert_chain_with_trailing_nul_padding() -> TestResult {
    // Given: a cert chain carrying NVML fixed-size-buffer NUL padding, as prod
    // providers emit. NRAS accepts that chain; ITA rejects the whole attest
    // request with a bare 400, so the mapper must canonicalize it.
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let canonical = canonical_pem_chain_b64(&[TEST_CERT_DER]);
    let mut dirty = STANDARD.decode(&canonical)?;
    dirty.extend_from_slice(b"\n\x00\x00\x00\x00\x00");
    let evidence = vec![model_evidence_with_certificate(
        "HOPPER",
        &gpu_nonce(),
        &STANDARD.encode(dirty),
    )];

    // When: the model request is built.
    let request = model_request(&gateway, &evidence)?;

    // Then: the padding is dropped and the chain is byte-identical to canonical PEM.
    let value = serde_json::to_value(request)?;
    assert_eq!(value["nvgpu"]["evidence_list"][0]["certificate"], canonical);
    Ok(())
}

#[test]
fn rewraps_crlf_and_wide_lines_to_canonical_pem() -> TestResult {
    // Given: two certificates PEM-encoded with CRLF endings and 76-column wrapping.
    let der_one = [0x41_u8; 100];
    let der_two = [0x42_u8; 10];
    let mut pem = String::new();
    for der in [&der_one[..], &der_two[..]] {
        pem.push_str("-----BEGIN CERTIFICATE-----\r\n");
        let encoded = STANDARD.encode(der);
        for chunk_start in (0..encoded.len()).step_by(76) {
            let chunk_end = (chunk_start + 76).min(encoded.len());
            pem.push_str(encoded.get(chunk_start..chunk_end).unwrap());
            pem.push_str("\r\n");
        }
        pem.push_str("-----END CERTIFICATE-----\r\n");
    }
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let evidence = vec![model_evidence_with_certificate(
        "HOPPER",
        &gpu_nonce(),
        &STANDARD.encode(pem),
    )];

    // When: the model request is built.
    let request = model_request(&gateway, &evidence)?;

    // Then: both certificates survive, in order, re-wrapped at 64 columns with LF.
    let value = serde_json::to_value(request)?;
    assert_eq!(
        value["nvgpu"]["evidence_list"][0]["certificate"],
        canonical_pem_chain_b64(&[&der_one, &der_two])
    );
    Ok(())
}

#[test]
fn pins_canonical_pem_output_to_a_literal_expectation() -> TestResult {
    // Given: a dirty chain around a fixed DER whose canonical form is written
    // out literally, independent of the test helper that mirrors the
    // implementation's wrapping loop.
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let dirty_pem = "-----BEGIN CERTIFICATE-----\r\ncGlubmVkLWRlci1wYXlsb2FkLTAxMjM0NTY3ODktYWJjZGVmZ2hpamtsbW5vcHFy\r\ncw==\r\n-----END CERTIFICATE-----\r\n\x00\x00";
    let evidence = vec![model_evidence_with_certificate(
        "HOPPER",
        &gpu_nonce(),
        &STANDARD.encode(dirty_pem),
    )];

    // When: the model request is built.
    let request = model_request(&gateway, &evidence)?;

    // Then: the canonical output matches the literal 64-column LF form.
    let expected_pem = "-----BEGIN CERTIFICATE-----\ncGlubmVkLWRlci1wYXlsb2FkLTAxMjM0NTY3ODktYWJjZGVmZ2hpamtsbW5vcHFy\ncw==\n-----END CERTIFICATE-----\n";
    let value = serde_json::to_value(request)?;
    assert_eq!(
        value["nvgpu"]["evidence_list"][0]["certificate"],
        STANDARD.encode(expected_pem)
    );
    Ok(())
}

#[test]
fn fails_closed_on_cert_chain_without_pem_blocks() {
    // Given: a base64 certificate value that decodes to no PEM block at all.
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    let evidence = vec![model_evidence_with_certificate(
        "HOPPER",
        &gpu_nonce(),
        "Y2VydA==",
    )];

    // When: the model mapper normalizes the certificate chain.
    let error = model_request(&gateway, &evidence).expect_err("non-PEM chain must fail");

    // Then: the request fails closed instead of forwarding unverifiable bytes to ITA.
    assert!(matches!(
        error,
        ItaEvidenceError::InvalidPemChain {
            field: "nvgpu.evidence_list.certificate"
        }
    ));
}

#[test]
fn fails_closed_on_a_malformed_pem_block() {
    let runtime_data = runtime_data();
    let gateway = gateway_quote(&runtime_data);
    type IsExpected = fn(&ItaEvidenceError) -> bool;
    let rows: [(&str, &str, IsExpected); 2] = [
        (
            "unterminated block",
            "-----BEGIN CERTIFICATE-----\nAAAA\n",
            |e| matches!(e, ItaEvidenceError::InvalidPemChain { .. }),
        ),
        (
            "payload that is not base64",
            "-----BEGIN CERTIFICATE-----\n!!!!\n-----END CERTIFICATE-----\n",
            |e| {
                matches!(
                    e,
                    ItaEvidenceError::InvalidBase64 {
                        field: "nvgpu.evidence_list.certificate",
                        ..
                    }
                )
            },
        ),
    ];
    for (name, pem, is_expected) in rows {
        let evidence = vec![model_evidence_with_certificate(
            "HOPPER",
            &gpu_nonce(),
            &STANDARD.encode(pem),
        )];

        let error = model_request(&gateway, &evidence).expect_err(name);

        assert!(is_expected(&error), "{name}: {error:?}");
    }
}
