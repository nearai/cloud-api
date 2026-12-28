//! Tinfoil router policy: SEV-SNP verification of the router attestation (ATC
//! bundle), admitted through its Sigstore release attestation and bound to the
//! router's TLS key. Models are not measured here: each is accepted by the
//! registry project its catalog row names (see the provider).

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::sync::Mutex;

use base64::Engine;
use inference_providers::attested::tinfoil::verifier_port::{
    AtcBundle, PinSource, RouterTcb, TinfoilVerifier, TinfoilVerifyError, VerifiedRouter,
};
use serde::{Serialize, Serializer};
use sha2::{Digest, Sha256};
use tinfoil_provenance::Provenance;

use super::tinfoil_trust::TinfoilTrustHandle;

use super::snp::{self, SnpError, SnpEvidence, SnpPolicy, Tcb, VerifiedSnpReport};

/// The repository whose Sigstore-signed releases may vouch for a router.
const ROUTER_REPO: &str = "tinfoilsh/confidential-model-router";

/// Cap on cached Sigstore results; the cache is cleared when it grows past it.
const SIGSTORE_CACHE_MAX: usize = 64;

const SNP_FORMAT: &str = "https://tinfoil.sh/predicate/sev-snp-guest/v2";

/// Reported TCB observed on the live router (Genoa VCEK): boot 10 / tee 0 /
/// snp 23 / microcode 84. Anything older is rejected.
const MIN_TCB: Tcb = Tcb {
    bootloader: 10,
    tee: 0,
    snp: 23,
    microcode: 84,
};

/// SHA-256 of the DER SubjectPublicKeyInfo of a PEM certificate.
pub fn spki_sha256_of_pem_cert(pem: &str) -> Result<[u8; 32], TinfoilVerifyError> {
    let (_, p) = x509_parser::pem::parse_x509_pem(pem.as_bytes())
        .map_err(|_| TinfoilVerifyError::Malformed { stage: "cert_pem" })?;
    let (_, cert) = x509_parser::parse_x509_certificate(&p.contents)
        .map_err(|_| TinfoilVerifyError::Malformed { stage: "cert_x509" })?;
    Ok(Sha256::digest(cert.tbs_certificate.subject_pki.raw).into())
}

/// True when the certificate's SAN lists `name` as a dNSName (exact match).
pub fn pem_cert_has_dns_name(pem: &str, name: &str) -> Result<bool, TinfoilVerifyError> {
    use x509_parser::extensions::{GeneralName, ParsedExtension};
    let (_, p) = x509_parser::pem::parse_x509_pem(pem.as_bytes())
        .map_err(|_| TinfoilVerifyError::Malformed { stage: "cert_pem" })?;
    let (_, cert) = x509_parser::parse_x509_certificate(&p.contents)
        .map_err(|_| TinfoilVerifyError::Malformed { stage: "cert_x509" })?;
    Ok(cert.extensions().iter().any(|ext| {
        matches!(
            ext.parsed_extension(),
            ParsedExtension::SubjectAlternativeName(san)
                if san.general_names.iter().any(|g| matches!(g, GeneralName::DNSName(d) if *d == name))
        )
    }))
}

fn map_snp(e: SnpError) -> TinfoilVerifyError {
    match e {
        SnpError::Chain | SnpError::Signature => TinfoilVerifyError::BadSignature,
        SnpError::Debug | SnpError::MigrateMa => TinfoilVerifyError::DebugPolicy,
        SnpError::Tcb => TinfoilVerifyError::TcbTooLow,
        SnpError::Malformed | SnpError::UnsupportedReportVersion(_) => {
            TinfoilVerifyError::Malformed {
                stage: "snp_report",
            }
        }
        SnpError::Product => TinfoilVerifyError::Malformed {
            stage: "snp_product",
        },
    }
}

/// Verify the SNP report chain/signature/policy.
/// This does NOT check that the report is bound to the router's TLS key; use
/// [`observe_bound_router`] for that.
pub fn observe_router(bundle: &AtcBundle) -> Result<VerifiedSnpReport, TinfoilVerifyError> {
    if bundle.report.format != SNP_FORMAT {
        return Err(TinfoilVerifyError::UnsupportedRouterPlatform);
    }
    let b64 = base64::engine::general_purpose::STANDARD;
    let gz = b64
        .decode(bundle.report.body.trim())
        .map_err(|_| TinfoilVerifyError::Malformed {
            stage: "report_base64",
        })?;
    let mut report = Vec::new();
    flate2::read::GzDecoder::new(&gz[..])
        .take(64 * 1024)
        .read_to_end(&mut report)
        .map_err(|_| TinfoilVerifyError::Malformed {
            stage: "report_gzip",
        })?;
    let vcek = b64
        .decode(bundle.vcek.trim())
        .map_err(|_| TinfoilVerifyError::Malformed {
            stage: "vcek_base64",
        })?;
    snp::verify_snp_report(
        &SnpEvidence {
            report: &report,
            vcek_der: &vcek,
        },
        &SnpPolicy { min_tcb: MIN_TCB },
    )
    .map_err(map_snp)
}

/// [`observe_router`] plus the binding of the report to the router's TLS key:
/// `report_data[0..32]` must equal the SHA-256 of the enclave certificate's
/// SPKI.
pub fn observe_bound_router(
    bundle: &AtcBundle,
) -> Result<(VerifiedSnpReport, [u8; 32]), TinfoilVerifyError> {
    let report = observe_router(bundle)?;
    let spki_sha256 = spki_sha256_of_pem_cert(&bundle.enclave_cert)?;
    if report.report_data[..32] != spki_sha256 {
        return Err(TinfoilVerifyError::ReportDataMismatch);
    }
    Ok((report, spki_sha256))
}

type SigstoreCache = HashMap<(String, [u8; 32]), Result<Provenance, TinfoilVerifyError>>;

/// Serialize a JSON value with recursively sorted object keys so cache keys
/// stay invariant to input key order even when `serde_json/preserve_order` is
/// enabled elsewhere in the workspace.
struct CanonicalJson<'a>(&'a serde_json::Value);

impl Serialize for CanonicalJson<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            serde_json::Value::Array(items) => {
                serializer.collect_seq(items.iter().map(CanonicalJson))
            }
            serde_json::Value::Object(map) => {
                let sorted: BTreeMap<&str, CanonicalJson<'_>> = map
                    .iter()
                    .map(|(k, v)| (k.as_str(), CanonicalJson(v)))
                    .collect();
                sorted.serialize(serializer)
            }
            other => other.serialize(serializer),
        }
    }
}

pub struct TinfoilPolicyVerifier {
    trust: TinfoilTrustHandle,
    /// Sigstore verification results per (measurement, bundle hash). Only the
    /// verification itself is cached: the runtime switch and the binding
    /// checks run on every `verify_router`.
    sigstore_cache: Mutex<SigstoreCache>,
    router_repo: String,
    #[cfg(test)]
    sigstore_calls: std::sync::atomic::AtomicUsize,
}

impl TinfoilPolicyVerifier {
    pub fn new(trust: TinfoilTrustHandle) -> Self {
        Self {
            trust,
            sigstore_cache: Mutex::new(HashMap::new()),
            router_repo: ROUTER_REPO.to_string(),
            #[cfg(test)]
            sigstore_calls: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Verify the ATC bundle's Sigstore release attestation (cached per
    /// measurement and bundle content).
    fn sigstore_provenance(
        &self,
        bundle: &AtcBundle,
        measurement_hex: &str,
    ) -> Result<Provenance, TinfoilVerifyError> {
        let key = sigstore_cache_key(bundle, measurement_hex)?;
        // The lock is not held while the (slow) verification runs.
        if let Some(hit) = self
            .sigstore_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return hit.clone();
        }
        #[cfg(test)]
        self.sigstore_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let result = tinfoil_provenance::verify_release(&bundle.sigstore_bundle, &self.router_repo)
            .map_err(|e| {
                tracing::warn!(reason = %e, "Tinfoil router Sigstore attestation rejected");
                TinfoilVerifyError::RouterSigstoreRejected { stage: "verify" }
            });
        let mut cache = self
            .sigstore_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cache.len() >= SIGSTORE_CACHE_MAX {
            cache.clear();
        }
        cache.insert(key, result.clone());
        result
    }
}

/// The cache key for a bundle's Sigstore verification: the live measurement
/// and the hash of the bundle body.
fn sigstore_cache_key(
    bundle: &AtcBundle,
    measurement_hex: &str,
) -> Result<(String, [u8; 32]), TinfoilVerifyError> {
    let bundle_hash: [u8; 32] = Sha256::digest(
        serde_json::to_vec(&CanonicalJson(&bundle.sigstore_bundle))
            .map_err(|_| TinfoilVerifyError::RouterSigstoreRejected { stage: "verify" })?,
    )
    .into();
    Ok((measurement_hex.to_ascii_lowercase(), bundle_hash))
}

/// A verified release attestation vouches for this router only if it names the
/// live SNP measurement and is a statement about the ATC document's digest.
fn bind_router_provenance(
    prov: &Provenance,
    measurement_hex: &str,
    digest: &str,
) -> Result<(), TinfoilVerifyError> {
    if !prov.snp_measurement.eq_ignore_ascii_case(measurement_hex) {
        return Err(TinfoilVerifyError::RouterSigstoreMeasurementMismatch);
    }
    if !prov.subject_sha256.eq_ignore_ascii_case(digest) {
        return Err(TinfoilVerifyError::RouterSigstoreRejected { stage: "digest" });
    }
    Ok(())
}

impl TinfoilVerifier for TinfoilPolicyVerifier {
    /// Changes when the trust switch changes (the version only goes up).
    fn trust_generation(&self) -> u64 {
        self.trust.load().version
    }

    fn verify_router(&self, bundle: &AtcBundle) -> Result<VerifiedRouter, TinfoilVerifyError> {
        let (report, spki_sha256) = observe_bound_router(bundle)?;
        let measurement_hex = hex::encode(report.measurement);
        // The domain decides where requests go: it must be a bare tinfoil.sh
        // host that the attested certificate itself names.
        inference_providers::attested::tinfoil::verifier_port::validate_router_domain(
            &bundle.domain,
        )?;
        if !pem_cert_has_dns_name(&bundle.enclave_cert, &bundle.domain)? {
            return Err(TinfoilVerifyError::Malformed {
                stage: "domain_not_in_san",
            });
        }
        let tcb = RouterTcb {
            bootloader: report.reported_tcb.bootloader,
            tee: report.reported_tcb.tee,
            snp: report.reported_tcb.snp,
            microcode: report.reported_tcb.microcode,
        };
        // The Sigstore release attestation is the only way a router is
        // admitted: with the switch off, or no bundle served, Tinfoil is refused.
        let bundle_absent = match &bundle.sigstore_bundle {
            serde_json::Value::Null => true,
            serde_json::Value::Object(o) => o.is_empty(),
            _ => false,
        };
        if !self.trust.load().value.router_sigstore || bundle_absent {
            return Err(TinfoilVerifyError::UnknownRouterMeasurement);
        }
        let prov = self.sigstore_provenance(bundle, &measurement_hex)?;
        bind_router_provenance(&prov, &measurement_hex, &bundle.digest)?;
        Ok(VerifiedRouter {
            spki_sha256,
            measurement_hex,
            tag: prov.tag,
            source: PinSource::SigstoreAtc,
            rekor_log_index: Some(prov.rekor_log_index),
            tcb,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::tinfoil_trust::TinfoilTrust;
    use super::*;
    use crate::admin_settings::Versioned;
    use arc_swap::ArcSwap;
    use std::sync::Arc;

    fn bundle() -> AtcBundle {
        serde_json::from_str(include_str!("testdata/tinfoil/atc_bundle.json")).unwrap()
    }
    fn trust_handle(router_sigstore: bool) -> TinfoilTrustHandle {
        Arc::new(ArcSwap::from_pointee(Versioned {
            version: 0,
            value: TinfoilTrust { router_sigstore },
        }))
    }
    fn verifier(router_sigstore: bool) -> TinfoilPolicyVerifier {
        TinfoilPolicyVerifier::new(trust_handle(router_sigstore))
    }
    fn hand_built_provenance(snp: &str, digest: &str) -> Provenance {
        Provenance {
            repo: ROUTER_REPO.into(),
            tag: "v1.2.3".into(),
            predicate_type: "p".into(),
            subject_sha256: digest.into(),
            snp_measurement: snp.into(),
            rtmr1: None,
            rtmr2: None,
            rekor_log_index: 7,
            integrated_time: jiff::Timestamp::new(0, 0).unwrap(),
        }
    }

    #[test]
    fn router_tcb_comes_from_the_verified_report() {
        let v = verifier(true).verify_router(&bundle()).unwrap();
        let r = observe_router(&bundle()).unwrap();
        assert_eq!(v.tcb.bootloader, r.reported_tcb.bootloader);
        assert_eq!(v.tcb.tee, r.reported_tcb.tee);
        assert_eq!(v.tcb.snp, r.reported_tcb.snp);
        assert_eq!(v.tcb.microcode, r.reported_tcb.microcode);
        assert!(r.reported_tcb.meets(&MIN_TCB));
    }

    #[test]
    fn domain_must_be_named_by_the_cert_san() {
        let mut b = bundle();
        assert!(pem_cert_has_dns_name(&b.enclave_cert, &b.domain).unwrap());
        // Syntactically valid, but not a name the attested certificate carries.
        b.domain = "router-0.tinfoil.sh".into();
        assert_eq!(
            verifier(true).verify_router(&b).unwrap_err(),
            TinfoilVerifyError::Malformed {
                stage: "domain_not_in_san"
            }
        );
    }

    #[test]
    fn invalid_domains_are_malformed() {
        for bad in [
            "https://inference.tinfoil.sh",
            "inference.tinfoil.sh:443",
            "inference.tinfoil.sh/x",
            "u@inference.tinfoil.sh",
            "inference.example.com",
            "tinfoil.sh",
            ".tinfoil.sh",
            "Inference.tinfoil.sh",
        ] {
            let mut b = bundle();
            b.domain = bad.into();
            assert_eq!(
                verifier(true).verify_router(&b).unwrap_err(),
                TinfoilVerifyError::Malformed {
                    stage: "router_domain"
                },
                "{bad}"
            );
        }
    }

    #[test]
    fn observe_router_needs_no_pins() {
        let r = observe_router(&bundle()).unwrap();
        assert_eq!(
            hex::encode(&r.report_data[..32]),
            "2ac79995464edfb139b34e4ee6269f38d0ab63da92b1a431170dec3bdd0c7c84"
        );
    }

    #[test]
    fn non_snp_router_format_is_unsupported() {
        let mut b = bundle();
        b.report.format = "https://tinfoil.sh/predicate/tdx-guest/v2".into();
        assert_eq!(
            verifier(true).verify_router(&b).unwrap_err(),
            TinfoilVerifyError::UnsupportedRouterPlatform
        );
    }

    #[test]
    fn swapped_cert_is_report_data_mismatch() {
        use base64::Engine;
        let mut b = bundle();
        // The VCEK is a valid cert whose SPKI differs from the router's TLS key.
        let der = base64::engine::general_purpose::STANDARD
            .decode(&b.vcek)
            .unwrap();
        b.enclave_cert = format!(
            "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
            base64::engine::general_purpose::STANDARD.encode(der)
        );
        assert_eq!(
            verifier(true).verify_router(&b).unwrap_err(),
            TinfoilVerifyError::ReportDataMismatch
        );
    }

    #[test]
    fn tampered_report_is_bad_signature() {
        use base64::Engine;
        use std::io::{Read, Write};
        let mut b = bundle();
        let gz = base64::engine::general_purpose::STANDARD
            .decode(&b.report.body)
            .unwrap();
        let mut raw = Vec::new();
        flate2::read::GzDecoder::new(&gz[..])
            .read_to_end(&mut raw)
            .unwrap();
        raw[0x90] ^= 1; // flip a measurement byte
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&raw).unwrap();
        b.report.body = base64::engine::general_purpose::STANDARD.encode(enc.finish().unwrap());
        assert_eq!(
            verifier(true).verify_router(&b).unwrap_err(),
            TinfoilVerifyError::BadSignature
        );
    }

    fn with_report_body(b: &mut AtcBundle, body: String) {
        b.report.body = body;
    }

    #[test]
    fn oversized_or_garbage_report_body_is_malformed() {
        use base64::Engine;
        use std::io::Write;
        let b64 = base64::engine::general_purpose::STANDARD;
        let gzip = |raw: &[u8]| {
            let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            enc.write_all(raw).unwrap();
            enc.finish().unwrap()
        };

        // Not base64.
        let mut b = bundle();
        with_report_body(&mut b, "!!! not base64 !!!".into());
        assert_eq!(
            observe_router(&b).unwrap_err(),
            TinfoilVerifyError::Malformed {
                stage: "report_base64"
            }
        );

        // Base64 but not gzip.
        with_report_body(&mut b, b64.encode(b"plain bytes, not gzip"));
        assert_eq!(
            observe_router(&b).unwrap_err(),
            TinfoilVerifyError::Malformed {
                stage: "report_gzip"
            }
        );

        // Valid gzip that inflates past the 64 KiB cap: truncated to the cap,
        // which is not a report length, so it is rejected as malformed.
        with_report_body(&mut b, b64.encode(gzip(&vec![0u8; 1024 * 1024])));
        assert_eq!(
            observe_router(&b).unwrap_err(),
            TinfoilVerifyError::Malformed {
                stage: "snp_report"
            }
        );
    }

    #[test]
    fn malformed_error_reason_is_not_a_fetch_error() {
        assert_eq!(
            TinfoilVerifyError::Malformed { stage: "x" }.reason(),
            "malformed_evidence"
        );
    }

    #[test]
    fn map_snp_maps_every_error() {
        use TinfoilVerifyError as E;
        for (from, to) in [
            (SnpError::Tcb, E::TcbTooLow),
            (SnpError::Debug, E::DebugPolicy),
            (SnpError::MigrateMa, E::DebugPolicy),
            (SnpError::Chain, E::BadSignature),
            (SnpError::Signature, E::BadSignature),
            (
                SnpError::Malformed,
                E::Malformed {
                    stage: "snp_report",
                },
            ),
            (
                SnpError::Product,
                E::Malformed {
                    stage: "snp_product",
                },
            ),
        ] {
            assert_eq!(map_snp(from), to);
        }
    }

    // --- Sigstore router admission (Tasks 6) ---

    #[test]
    fn router_with_valid_atc_bundle_is_admitted_via_sigstore() {
        let v = verifier(true).verify_router(&bundle()).unwrap();
        assert_eq!(v.source, PinSource::SigstoreAtc);
        assert!(v.rekor_log_index.is_some());
        assert!(!v.tag.is_empty());
        assert_eq!(
            hex::encode(v.spki_sha256),
            "2ac79995464edfb139b34e4ee6269f38d0ab63da92b1a431170dec3bdd0c7c84"
        );
    }

    #[test]
    fn sigstore_bundle_for_other_release_is_rejected() {
        // The signed statement names a different SNP measurement than the live
        // report (the bundle itself verifies).
        let live = "aa".repeat(48);
        let prov = hand_built_provenance(&"bb".repeat(48), "d");
        assert_eq!(
            bind_router_provenance(&prov, &live, "d").unwrap_err(),
            TinfoilVerifyError::RouterSigstoreMeasurementMismatch
        );
        // Case differences are not a mismatch.
        let prov = hand_built_provenance(&live.to_uppercase(), "d");
        assert!(bind_router_provenance(&prov, &live, "d").is_ok());
    }

    #[test]
    fn verify_router_rejects_other_release_measurement() {
        use std::sync::atomic::Ordering;
        let v = verifier(true);
        let b = bundle();
        let (report, _) = observe_bound_router(&b).unwrap();
        let live = hex::encode(report.measurement);
        // Cached verification of a bundle whose signed statement names a
        // different release's measurement (the bundle itself verified).
        let other = "bb".repeat(48);
        assert_ne!(other, live);
        let prov = hand_built_provenance(&other, &b.digest);
        v.sigstore_cache
            .lock()
            .unwrap()
            .insert(sigstore_cache_key(&b, &live).unwrap(), Ok(prov));
        assert_eq!(
            v.verify_router(&b).unwrap_err(),
            TinfoilVerifyError::RouterSigstoreMeasurementMismatch
        );
        assert_eq!(v.sigstore_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn digest_mismatch_is_rejected() {
        let m = "aa".repeat(48);
        let prov = hand_built_provenance(&m, "d1");
        assert_eq!(
            bind_router_provenance(&prov, &m, "d2").unwrap_err(),
            TinfoilVerifyError::RouterSigstoreRejected { stage: "digest" }
        );
        // Through the verifier: a different ATC digest breaks the binding.
        let mut b = bundle();
        b.digest = "00".repeat(32);
        assert_eq!(
            verifier(true).verify_router(&b).unwrap_err(),
            TinfoilVerifyError::RouterSigstoreRejected { stage: "digest" }
        );
    }

    #[test]
    fn other_repo_bundle_is_rejected() {
        // A release signed for another repo fails the signer-identity check.
        let mut v = verifier(true);
        v.router_repo = "tinfoilsh/confidential-other".into();
        assert_eq!(
            v.verify_router(&bundle()).unwrap_err(),
            TinfoilVerifyError::RouterSigstoreRejected { stage: "verify" }
        );
    }

    #[test]
    fn missing_bundle_falls_back_to_unknown_router_measurement() {
        for missing in [serde_json::Value::Null, serde_json::json!({})] {
            let mut b = bundle();
            b.sigstore_bundle = missing;
            assert_eq!(
                verifier(true).verify_router(&b).unwrap_err(),
                TinfoilVerifyError::UnknownRouterMeasurement
            );
        }
        // A key absent from the ATC JSON deserializes to the same thing.
        let mut json: serde_json::Value =
            serde_json::from_str(include_str!("testdata/tinfoil/atc_bundle.json")).unwrap();
        json.as_object_mut().unwrap().remove("sigstoreBundle");
        let b: AtcBundle = serde_json::from_value(json).unwrap();
        assert!(b.sigstore_bundle.is_null());
    }

    #[test]
    fn router_sigstore_off_refuses_the_router() {
        assert_eq!(
            verifier(false).verify_router(&bundle()).unwrap_err(),
            TinfoilVerifyError::UnknownRouterMeasurement
        );
    }

    #[test]
    fn switch_is_read_on_every_verify_and_version_is_the_generation() {
        let trust = trust_handle(true);
        let v = TinfoilPolicyVerifier::new(trust.clone());
        assert_eq!(v.trust_generation(), 0);
        assert!(v.verify_router(&bundle()).is_ok());
        trust.store(Arc::new(Versioned {
            version: 3,
            value: TinfoilTrust {
                router_sigstore: false,
            },
        }));
        assert_eq!(v.trust_generation(), 3);
        // The cached provenance does not bypass the switch.
        assert_eq!(
            v.verify_router(&bundle()).unwrap_err(),
            TinfoilVerifyError::UnknownRouterMeasurement
        );
    }

    #[test]
    fn sigstore_result_is_cached_per_bundle() {
        use std::sync::atomic::Ordering;
        let v = verifier(true);
        v.verify_router(&bundle()).unwrap();
        v.verify_router(&bundle()).unwrap();
        assert_eq!(v.sigstore_calls.load(Ordering::SeqCst), 1);
        // A different bundle body is a different cache entry.
        let mut b = bundle();
        b.sigstore_bundle["extra"] = serde_json::json!(1);
        let _ = v.verify_router(&b);
        assert_eq!(v.sigstore_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn snp_and_san_checks_still_gate_sigstore_path() {
        use std::sync::atomic::Ordering;
        let v = verifier(true);
        // Wrong SAN.
        let mut b = bundle();
        b.domain = "router-0.tinfoil.sh".into();
        assert_eq!(
            v.verify_router(&b).unwrap_err(),
            TinfoilVerifyError::Malformed {
                stage: "domain_not_in_san"
            }
        );
        // Non-SNP platform.
        let mut b = bundle();
        b.report.format = "https://tinfoil.sh/predicate/tdx-guest/v2".into();
        assert_eq!(
            v.verify_router(&b).unwrap_err(),
            TinfoilVerifyError::UnsupportedRouterPlatform
        );
        // Swapped certificate (TLS binding).
        let mut b = bundle();
        let der = base64::engine::general_purpose::STANDARD
            .decode(&b.vcek)
            .unwrap();
        b.enclave_cert = format!(
            "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
            base64::engine::general_purpose::STANDARD.encode(der)
        );
        assert_eq!(
            v.verify_router(&b).unwrap_err(),
            TinfoilVerifyError::ReportDataMismatch
        );
        // Tampered report.
        let mut b = bundle();
        let gz = base64::engine::general_purpose::STANDARD
            .decode(&b.report.body)
            .unwrap();
        let mut raw = Vec::new();
        flate2::read::GzDecoder::new(&gz[..])
            .read_to_end(&mut raw)
            .unwrap();
        raw[0x90] ^= 1;
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut enc, &raw).unwrap();
        b.report.body = base64::engine::general_purpose::STANDARD.encode(enc.finish().unwrap());
        assert_eq!(
            v.verify_router(&b).unwrap_err(),
            TinfoilVerifyError::BadSignature
        );
        assert_eq!(
            v.sigstore_calls.load(Ordering::SeqCst),
            0,
            "Sigstore is never consulted before the SNP, TLS and SAN checks pass"
        );
    }

    #[test]
    fn pin_source_strings() {
        assert_eq!(PinSource::SigstoreAtc.as_str(), "sigstore_atc");
    }

    #[test]
    fn sigstore_cache_keys_ignore_json_object_key_order() {
        let a: serde_json::Value =
            serde_json::from_str(r#"{"b":1,"a":{"y":[2,{"d":4,"c":3}],"x":"ok"}}"#).unwrap();
        let b: serde_json::Value =
            serde_json::from_str(r#"{"a":{"x":"ok","y":[2,{"c":3,"d":4}]},"b":1}"#).unwrap();
        let mut atc_a = AtcBundle {
            domain: "router.example".into(),
            report: inference_providers::attested::tinfoil::verifier_port::AttestationDoc {
                format: String::new(),
                body: String::new(),
            },
            vcek: String::new(),
            enclave_cert: String::new(),
            digest: String::new(),
            sigstore_bundle: a,
        };
        let atc_b = AtcBundle {
            sigstore_bundle: b,
            ..atc_a.clone()
        };
        assert_eq!(
            sigstore_cache_key(&atc_a, "AB").unwrap(),
            sigstore_cache_key(&atc_b, "ab").unwrap()
        );
        atc_a.sigstore_bundle = serde_json::json!({"b": 2});
        assert_ne!(
            sigstore_cache_key(&atc_a, "AB").unwrap(),
            sigstore_cache_key(&atc_b, "ab").unwrap()
        );
    }
}
