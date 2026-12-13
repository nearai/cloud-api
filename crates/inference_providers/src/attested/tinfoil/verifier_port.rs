//! Dependency-inversion seam for verifying Tinfoil evidence. The concrete
//! policy verifier lives in `services`; the provider depends on this port.

use std::collections::{BTreeMap, BTreeSet};

use crate::attested::registers::is_register_hex;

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
    /// `scripts/check_dep_guards.sh`). `tinfoil_sync` stays CI tooling and is
    /// never a dependency of `api` or `services`.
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

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct ProxyModelEntry {
    pub repo: String,
    pub tag: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub project: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    pub measurement: ProxyMeasurement,
    pub enclaves: BTreeMap<String, ProxyEnclave>,
}

impl ProxyModelEntry {
    pub(super) fn trust_key(&self, slug: &str) -> String {
        match (&self.project, &self.revision) {
            (None, None) => format!("{slug}@{}", self.tag),
            (project, revision) => format!("{slug:?}@{:?}:{project:?}:{revision:?}", self.tag),
        }
    }
}

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
#[serde(try_from = "WireMeasurement")]
pub struct ProxyMeasurement {
    #[serde(rename = "type")]
    pub kind: String,
    pub registers: Vec<String>,
}

// A measurement has exactly one wire shape. In particular, never ignore a
// conflicting named register or silently take the last duplicate field.
#[derive(serde::Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum WireMeasurement {
    Legacy {
        #[serde(rename = "type")]
        kind: String,
        registers: Vec<String>,
    },
    Snp {
        #[serde(rename = "Launch")]
        launch: String,
    },
    #[serde(rename_all = "UPPERCASE")]
    Tdx {
        mrtd: String,
        rtmr0: String,
        rtmr1: String,
        rtmr2: String,
        rtmr3: String,
    },
}

impl TryFrom<WireMeasurement> for ProxyMeasurement {
    type Error = &'static str;

    fn try_from(wire: WireMeasurement) -> Result<Self, Self::Error> {
        let (kind, registers) = match wire {
            WireMeasurement::Legacy { kind, registers } => return Ok(Self { kind, registers }),
            WireMeasurement::Snp { launch } => ("sev-snp", vec![launch]),
            WireMeasurement::Tdx {
                mrtd,
                rtmr0,
                rtmr1,
                rtmr2,
                rtmr3,
            } => ("tdx", vec![mrtd, rtmr0, rtmr1, rtmr2, rtmr3]),
        };
        if !registers.iter().all(|r| is_register_hex(r)) {
            return Err("expected a 48-byte hex register");
        }
        Ok(Self {
            kind: kind.into(),
            registers,
        })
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
    /// The measurement is in the compiled pins.
    Compiled,
    /// The measurement is not compiled, but the ATC bundle's Sigstore release
    /// attestation verified and binds to the live measurement.
    SigstoreAtc,
    /// A model pin an admin added through `tinfoil_trust`, backed by a
    /// Sigstore release bundle the verifier checked itself.
    Admin,
}

impl PinSource {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Compiled => "compiled",
            Self::SigstoreAtc => "sigstore_atc",
            Self::Admin => "admin",
        }
    }
}

/// A router whose attestation verified against pins (or its Sigstore release
/// attestation) and is bound to its TLS key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedRouter {
    pub spki_sha256: [u8; 32],
    pub measurement_hex: String,
    /// The compiled pin's tag, or the Sigstore-verified release tag.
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

/// A model whose release identity and registers matched a single pin for `slug`.
#[derive(Debug, Clone)]
pub struct PinnedModel {
    pub slug: String,
    pub entry: ProxyModelEntry,
    /// Which kind of pin admitted the model.
    pub source: PinSource,
    /// Rekor log index of the release signature (`Admin` only).
    pub rekor_log_index: Option<u64>,
}

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum TinfoilVerifyError {
    #[error("unsupported router platform")]
    UnsupportedRouterPlatform,
    #[error("unknown router measurement")]
    UnknownRouterMeasurement,
    #[error("unknown model measurement")]
    UnknownModelMeasurement,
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
            Self::UnknownModelMeasurement => "unknown_model_measurement",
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
    /// Version of the verifier's runtime trust inputs (the `tinfoil_trust`
    /// setting); the session re-verifies when it changes. Fixed-input verifiers keep 0.
    fn trust_generation(&self) -> u64 {
        0
    }
    fn verify_router(&self, bundle: &AtcBundle) -> Result<VerifiedRouter, TinfoilVerifyError>;
    /// Match the registers, repository, tag and any project and revision
    /// against a single pin for `slug`. Enclave
    /// metadata (`enclaves`) is passed through unverified. `entry` is
    /// caller-supplied, so callers must obtain it from a source whose
    /// integrity is established separately (the router's attested TLS
    /// channel); a pin match alone does not authenticate where it came from.
    fn check_model(
        &self,
        slug: &str,
        entry: &ProxyModelEntry,
    ) -> Result<PinnedModel, TinfoilVerifyError>;
}

#[cfg(test)]
mod proxy_doc_tests {
    use super::*;

    #[test]
    fn named_registers_are_ordered_and_bad_shapes_are_isolated() {
        let reg = |n: u8| format!("{n:02x}").repeat(48);
        let entry = |measurement: serde_json::Value| {
            serde_json::json!({
                "repo": "", "project": "org/model", "revision": "v2", "tag": "v1",
                "measurement": measurement, "enclaves": {}
            })
        };
        let doc: ProxyDoc = serde_json::from_value(serde_json::json!({"models": {
            "snp": entry(serde_json::json!({"Launch": reg(1)})),
            "tdx": entry(serde_json::json!({
                "RTMR3": reg(4), "RTMR1": reg(2), "MRTD": reg(0),
                "RTMR2": reg(3), "RTMR0": reg(1)
            })),
            "partial": entry(serde_json::json!({"MRTD": reg(0)})),
            "short": entry(serde_json::json!({"Launch": "00"})),
            "nonhex": entry(serde_json::json!({"Launch": "zz".repeat(48)})),
            "mixed": entry(serde_json::json!({"Launch": reg(0), "type": "t", "registers": [reg(1)]})),
        }})).unwrap();
        assert_eq!(doc.models["snp"].measurement.registers, [reg(1)]);
        assert_eq!(
            doc.models["tdx"].measurement.registers,
            [reg(0), reg(1), reg(2), reg(3), reg(4)]
        );
        assert_eq!(
            doc.malformed.iter().map(String::as_str).collect::<Vec<_>>(),
            ["mixed", "nonhex", "partial", "short"]
        );
    }

    #[test]
    fn a_malformed_entry_is_isolated() {
        let doc: ProxyDoc = serde_json::from_value(serde_json::json!({"models": {
            "good": {
                "repo": "tinfoilsh/r", "tag": "v1",
                "measurement": {"type": "t", "registers": ["aa"]},
                "enclaves": {}
            },
            "glm-5-3-flash": {
                "repo": "tinfoilsh/confidential-glm5-3-flash", "tag": "",
                "measurement": null, "enclaves": {},
                "verification": {"configured": 0, "verified": 0, "healthy": 0, "hosts": {}}
            },
            "not-an-object": 7
        }}))
        .unwrap();
        assert_eq!(doc.models.keys().collect::<Vec<_>>(), ["good"]);
        assert_eq!(
            doc.malformed.iter().map(String::as_str).collect::<Vec<_>>(),
            ["glm-5-3-flash", "not-an-object"]
        );
    }

    #[test]
    fn an_entry_with_a_duplicate_field_is_malformed() {
        // Ambiguous evidence (two `tag`s, two `measurement`s) must close the
        // slug, never let the last value win and match a pin.
        let doc: ProxyDoc = serde_json::from_str(
            r#"{"models": {
                "dup": {
                    "repo": "tinfoilsh/r", "tag": "v0", "tag": "v1",
                    "measurement": {"type": "t", "registers": ["00"]},
                    "measurement": {"type": "t", "registers": ["aa"]},
                    "enclaves": {}
                },
                "good": {
                    "repo": "tinfoilsh/r", "tag": "v1",
                    "measurement": {"type": "t", "registers": ["aa"]},
                    "enclaves": {}
                }
            }}"#,
        )
        .unwrap();
        assert_eq!(doc.models.keys().collect::<Vec<_>>(), ["good"]);
        assert!(doc.malformed.contains("dup"));
    }

    #[test]
    fn a_document_without_models_is_still_an_error() {
        assert!(serde_json::from_value::<ProxyDoc>(serde_json::json!({"x": 1})).is_err());
        assert!(serde_json::from_value::<ProxyDoc>(serde_json::json!({"models": []})).is_err());
    }
}
