//! Dependency-inversion seam for verifying Tinfoil evidence. The concrete
//! policy verifier lives in `services`; the provider depends on this port.

use std::collections::{BTreeMap, BTreeSet};

/// The ATC (`atc.tinfoil.sh/attestation`) bundle for the router.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct AtcBundle {
    pub domain: String,
    #[serde(rename = "enclaveAttestationReport")]
    pub report: AttestationDoc,
    pub vcek: String,
    #[serde(rename = "enclaveCert")]
    pub enclave_cert: String,
    pub digest: String,
    /// Sigstore (DSSE/Rekor) bundle over the ATC document. Intentionally an
    /// opaque pass-through in this port, so no typed bundle lives here. The
    /// runtime verifies it through `tinfoil_provenance`, the only crate allowed
    /// to depend on `sigstore-verify` (enforced by
    /// `scripts/check_dep_guards.sh`).
    #[serde(rename = "sigstoreBundle", default)]
    pub sigstore_bundle: serde_json::Value,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct AttestationDoc {
    pub format: String,
    pub body: String,
}

/// The router's model directory (`/.well-known/tinfoil-proxy`). Entries are
/// parsed one by one: an entry that does not parse (Tinfoil publishes inactive
/// models with an empty tag, a null measurement and no enclaves) lands in
/// `malformed` and closes only that model; the rest of the directory is still
/// checked against the pins. A document that is not an object of entries at
/// all is still an error.
#[derive(Debug, Clone, Default)]
pub struct ProxyDoc {
    pub models: BTreeMap<String, ProxyModelEntry>,
    /// Slugs whose entry did not parse.
    pub malformed: BTreeSet<String>,
}

impl<'de> serde::Deserialize<'de> for ProxyDoc {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // Each entry is kept as its original text (not a `Value`, which would
        // let the last of two duplicate keys win), so the typed parse below
        // still rejects duplicate fields: ambiguous evidence closes the slug.
        #[derive(serde::Deserialize)]
        struct Raw {
            models: BTreeMap<String, Box<serde_json::value::RawValue>>,
        }
        let raw = Raw::deserialize(deserializer)?;
        let mut doc = ProxyDoc::default();
        for (slug, text) in raw.models {
            match serde_json::from_str::<ProxyModelEntry>(text.get()) {
                Ok(entry) => {
                    doc.models.insert(slug, entry);
                }
                Err(_) => {
                    doc.malformed.insert(slug);
                }
            }
        }
        Ok(doc)
    }
}

/// One directory entry. Only what cloud-api uses is typed: the registry
/// `project`, the published `revision` and the `enclaves` requests go to.
/// Everything else the router publishes (repository, tag, measurement, ...)
/// is carried unchanged in `published` (reported as `published_unchecked`, size-capped) and is not checked here.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct ProxyModelEntry {
    #[serde(default)]
    pub project: Option<String>,
    /// A `revision` that is not a string reads as missing; it never refuses the model.
    #[serde(default, deserialize_with = "string_or_missing")]
    pub revision: Option<String>,
    pub enclaves: BTreeMap<String, ProxyEnclave>,
    #[serde(flatten)]
    pub published: serde_json::Map<String, serde_json::Value>,
}

fn string_or_missing<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    Ok(
        match <serde_json::Value as serde::Deserialize>::deserialize(deserializer)? {
            serde_json::Value::String(s) => Some(s),
            _ => None,
        },
    )
}

impl ProxyModelEntry {
    /// The model is served only when the entry names exactly the registry
    /// project the catalog row configured. Revision, tag, measurement and
    /// platform are not compared.
    pub fn check_project(&self, configured: Option<&str>) -> Result<(), TinfoilVerifyError> {
        let Some(configured) = configured else {
            return Err(TinfoilVerifyError::ModelProjectNotConfigured);
        };
        match self.project.as_deref() {
            Some(published) if published == configured => Ok(()),
            _ => Err(TinfoilVerifyError::ModelProjectMismatch),
        }
    }
}

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct ProxyEnclave {
    pub tls_key_fp: String,
    pub hpke_key: String,
    pub predicate: String,
}

/// Where a verified router's trust came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinSource {
    /// The ATC bundle's Sigstore release attestation verified and binds to
    /// the live measurement.
    SigstoreAtc,
}

impl PinSource {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::SigstoreAtc => "sigstore_atc",
        }
    }
}

/// A router whose Sigstore release attestation verified and whose report is
/// bound to its TLS key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedRouter {
    pub spki_sha256: [u8; 32],
    pub measurement_hex: String,
    /// The Sigstore-verified release tag.
    pub tag: String,
    pub source: PinSource,
    /// Rekor log index of the release signature (`SigstoreAtc` only).
    pub rekor_log_index: Option<u64>,
    /// Reported TCB from the verified SNP report.
    pub tcb: RouterTcb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouterTcb {
    pub bootloader: u8,
    pub tee: u8,
    pub snp: u8,
    pub microcode: u8,
}

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum TinfoilVerifyError {
    #[error("unsupported router platform")]
    UnsupportedRouterPlatform,
    #[error("unknown router measurement")]
    UnknownRouterMeasurement,
    /// The catalog row names no registry project for this model.
    #[error("model project not configured")]
    ModelProjectNotConfigured,
    /// The router's entry names a different project than the catalog row, or none.
    #[error("model project mismatch")]
    ModelProjectMismatch,
    /// The router does not publish this model.
    #[error("model not published")]
    ModelNotPublished,
    #[error("bad signature")]
    BadSignature,
    #[error("debug policy")]
    DebugPolicy,
    /// The ATC's Sigstore bundle did not verify; `stage` is a fixed tag
    /// (`verify` or `digest`) and is not part of [`Self::reason`].
    #[error("router sigstore rejected ({stage})")]
    RouterSigstoreRejected { stage: &'static str },
    /// The Sigstore bundle verified but attests a different router release
    /// than the live measurement.
    #[error("router sigstore measurement mismatch")]
    RouterSigstoreMeasurementMismatch,
    #[error("tcb too low")]
    TcbTooLow,
    #[error("report data mismatch")]
    ReportDataMismatch,
    /// `stage` names the decode step that failed (a fixed, non-sensitive
    /// tag); it is for diagnosis only and is not part of [`Self::reason`].
    #[error("malformed evidence ({stage})")]
    Malformed { stage: &'static str },
    /// Evidence or the router's model document could not be fetched or decoded.
    #[error("fetch error")]
    Fetch,
}

impl TinfoilVerifyError {
    pub const fn reason(&self) -> &'static str {
        match self {
            Self::UnsupportedRouterPlatform => "unsupported_router_platform",
            Self::UnknownRouterMeasurement => "unknown_router_measurement",
            Self::ModelProjectNotConfigured => "model_project_not_configured",
            Self::ModelProjectMismatch => "model_project_mismatch",
            Self::ModelNotPublished => "model_not_published",
            Self::RouterSigstoreRejected { .. } => "router_sigstore_rejected",
            Self::RouterSigstoreMeasurementMismatch => "router_sigstore_measurement_mismatch",
            Self::BadSignature => "bad_signature",
            Self::DebugPolicy => "debug_policy",
            Self::TcbTooLow => "tcb_too_low",
            Self::ReportDataMismatch => "report_data_mismatch",
            Self::Malformed { .. } => "malformed_evidence",
            Self::Fetch => "fetch_error",
        }
    }
}

/// A router host must be a bare lowercase ASCII `*.tinfoil.sh` hostname: no
/// scheme, port, path, userinfo, uppercase, trailing dot or IDN (`xn--` punycode
/// labels are rejected too). The ATC serves bundles for several router hosts and
/// the domain decides where requests are sent, so it is validated before it is
/// trusted. Pure: no I/O.
pub fn validate_router_domain(domain: &str) -> Result<(), TinfoilVerifyError> {
    const SUFFIX: &str = ".tinfoil.sh";
    let Some(prefix) = domain.strip_suffix(SUFFIX) else {
        return Err(TinfoilVerifyError::Malformed {
            stage: "router_domain",
        });
    };
    let label_ok = |l: &str| {
        !l.is_empty()
            && l.len() <= 63
            && !l.starts_with('-')
            && !l.ends_with('-')
            && !l.starts_with("xn--")
            && l.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    };
    if domain.len() > 253 || !prefix.split('.').all(label_ok) {
        return Err(TinfoilVerifyError::Malformed {
            stage: "router_domain",
        });
    }
    Ok(())
}

/// Verifies Tinfoil evidence. The session calls `validate_router_domain` itself
/// on the verified bundle's domain, as a deliberate seam guard (the domain picks
/// the request host, so the session never relies on the verifier alone), but
/// implementations MUST still enforce it, and MUST also check that the attested
/// certificate's SAN names that domain, inside `verify_router`.
pub trait TinfoilVerifier: Send + Sync {
    /// Version of the verifier's runtime trust input (the `tinfoil_trust`
    /// setting); the session re-verifies when it changes. Fixed-input verifiers keep 0.
    fn trust_generation(&self) -> u64 {
        0
    }
    fn verify_router(&self, bundle: &AtcBundle) -> Result<VerifiedRouter, TinfoilVerifyError>;
}

#[cfg(test)]
mod proxy_doc_tests {
    use super::*;

    fn enclaves() -> serde_json::Value {
        serde_json::json!({"h": {"tls_key_fp": "a", "hpke_key": "b", "predicate": "c"}})
    }

    #[test]
    fn only_project_revision_and_enclaves_are_read_and_the_rest_passes_through() {
        // Any measurement shape, tag or platform parses; none is interpreted.
        let doc: ProxyDoc = serde_json::from_value(serde_json::json!({"models": {
            "a": {"project": "org/a", "revision": "r1", "repo": "x", "tag": "", "enclaves": enclaves(),
                  "measurement": {"Launch": "00"}},
            "b": {"project": "org/b", "enclaves": enclaves(), "measurement": null, "extra": [1]},
            "c": {"enclaves": enclaves()},
        }}))
        .unwrap();
        assert!(doc.malformed.is_empty());
        let a = &doc.models["a"];
        assert_eq!(
            (a.project.as_deref(), a.revision.as_deref()),
            (Some("org/a"), Some("r1"))
        );
        assert_eq!(
            a.published["measurement"],
            serde_json::json!({"Launch": "00"})
        );
        assert_eq!(doc.models["b"].published["extra"], serde_json::json!([1]));
        assert_eq!(doc.models["c"].project, None);
    }

    #[test]
    fn a_malformed_entry_is_isolated() {
        let doc: ProxyDoc = serde_json::from_value(serde_json::json!({"models": {
            "good": {"project": "org/g", "enclaves": enclaves()},
            "no-enclaves": {"project": "org/n", "tag": ""},
            "wrong-project-type": {"project": 5, "enclaves": enclaves()},
            "not-an-object": 7
        }}))
        .unwrap();
        assert_eq!(doc.models.keys().collect::<Vec<_>>(), ["good"]);
        assert_eq!(
            doc.malformed.iter().map(String::as_str).collect::<Vec<_>>(),
            ["no-enclaves", "not-an-object", "wrong-project-type"]
        );
    }

    #[test]
    fn a_revision_that_is_not_a_string_reads_as_missing() {
        let doc: ProxyDoc = serde_json::from_value(serde_json::json!({"models": {
            "n": {"project": "org/n", "revision": 5, "enclaves": enclaves()},
            "o": {"project": "org/o", "revision": {"a": 1}, "enclaves": enclaves()},
            "z": {"project": "org/z", "revision": null, "enclaves": enclaves()},
            "s": {"project": "org/s", "revision": "r1", "enclaves": enclaves()},
        }}))
        .unwrap();
        assert!(doc.malformed.is_empty());
        for slug in ["n", "o", "z"] {
            assert_eq!(doc.models[slug].revision, None, "{slug}");
        }
        assert_eq!(doc.models["s"].revision.as_deref(), Some("r1"));
    }

    #[test]
    fn an_entry_with_a_duplicate_project_is_malformed() {
        let doc: ProxyDoc = serde_json::from_str(
            r#"{"models": {
                "dup": {"project": "org/a", "project": "org/b", "enclaves": {}},
                "good": {"project": "org/a", "enclaves": {}}
            }}"#,
        )
        .unwrap();
        assert_eq!(doc.models.keys().collect::<Vec<_>>(), ["good"]);
        assert!(doc.malformed.contains("dup"));
    }

    #[test]
    fn the_project_must_equal_the_configured_one() {
        let entry = |project: Option<&str>, revision: &str| ProxyModelEntry {
            project: project.map(str::to_string),
            revision: Some(revision.to_string()),
            enclaves: BTreeMap::new(),
            published: serde_json::Map::new(),
        };
        // Whatever the revision, the same project is accepted.
        for rev in ["v1", "deadbeef", ""] {
            assert!(entry(Some("org/m"), rev)
                .check_project(Some("org/m"))
                .is_ok());
        }
        assert_eq!(
            entry(Some("org/m"), "v1").check_project(Some("org/other")),
            Err(TinfoilVerifyError::ModelProjectMismatch)
        );
        assert_eq!(
            entry(Some("org/m"), "v1").check_project(Some("org/m ")),
            Err(TinfoilVerifyError::ModelProjectMismatch)
        );
        assert_eq!(
            entry(None, "v1").check_project(Some("org/m")),
            Err(TinfoilVerifyError::ModelProjectMismatch)
        );
        assert_eq!(
            entry(Some("org/m"), "v1").check_project(None),
            Err(TinfoilVerifyError::ModelProjectNotConfigured)
        );
    }

    #[test]
    fn a_document_without_models_is_still_an_error() {
        assert!(serde_json::from_value::<ProxyDoc>(serde_json::json!({"x": 1})).is_err());
        assert!(serde_json::from_value::<ProxyDoc>(serde_json::json!({"models": []})).is_err());
    }
}
