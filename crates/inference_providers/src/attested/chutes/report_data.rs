//! Chutes-specific `report_data` binding verification.
//!
//! A TDX quote's 64-byte `report_data` is sealed inside the Intel-signed quote;
//! it is where the attestation binds to *this* request and *this* backend.
//! Chutes' layout differs from NEAR's, so it gets its own verifier rather than
//! reusing NEAR's [`StrictBoundReportDataVerifier`]. Both halves were confirmed
//! empirically against the live GLM-5.1-TEE fleet (2026-06-10):
//!
//! - **`report_data[0:32]`** — freshness, E2EE-key binding and, from VM image
//!   1.6.0, the workload. The layout follows the version of the matched
//!   register pin, never the presence of `workload` in the evidence.
//!   - Before 1.6.0 it is `n = SHA256(nonce ‖ e2e_pubkey)`. The inputs are the
//!     **string** forms: the caller's per-request nonce (the exact hex string
//!     used in the `/evidence` query) and the ML-KEM-768 `e2e_pubkey` (the
//!     exact base64 string from `GET /e2e/instances/{chute}`),
//!     UTF-8-concatenated. Mirrors Chutes' reference verifier
//!     `hashlib.sha256((nonce + e2e_pubkey).encode())`.
//!     **Gotcha:** decoding either input to raw bytes does *not* match.
//!   - From 1.6.0 it is `SHA256(n ‖ d ‖ c ‖ k ‖ g ‖ s)` over raw bytes (192):
//!     `d` the image digest (the hex after `sha256:`), `c` and `k` the SHA-256
//!     of `workload.chute_id` and `workload.config_id`, `g` and `s` the SHA-256
//!     of `gpu_evidence_raw` and `nvswitch_evidence_raw` exactly as received.
//!     `workload` is then required, and its `chute_id` and `config_id` must
//!     equal the chute asked about and the `config_id` `/e2e/instances` lists
//!     for the instance. On earlier pins a `workload` is refused. The GPU
//!     evidence nonce is `n` in both layouts.
//! - **`report_data[32:64]` = `SHA256(SPKI(certificate))`** — binds the
//!   instance's TLS/identity key (the self-signed attestation cert) into the
//!   quote. Chutes' own reference verifier does not check this half; we do,
//!   because it is what ties the attested key to the endpoint we talk to.
//!
//! This is a pure, fail-closed check: any malformed input or mismatched binding
//! is an error, never a soft pass. The same `SHA256(nonce ‖ e2e_pubkey)` digest
//! is also the nonce the NVIDIA GPU SPDM evidence is bound to in both layouts,
//! so it is exposed via [`freshness_digest`] for the GPU step to reuse.

use sha2::{Digest, Sha256};

use super::evidence::{InstanceEvidence, Workload};
use crate::spki_verifier::compute_spki_fingerprint_from_der;

/// ML-KEM-768 public-key length in bytes. The attested `e2e_pubkey` must be a
/// well-formed key of exactly this size; anything else is rejected before the
/// binding is checked (a degenerate/empty key must never satisfy freshness).
pub const ML_KEM_768_PUBKEY_LEN: usize = 1184;

/// Errors from verifying a Chutes quote's `report_data` bindings. Every variant
/// is fatal — the trust chain is only intact if all bindings hold.
#[derive(Debug, thiserror::Error)]
pub enum ReportDataError {
    /// The caller nonce is not 32 bytes of hex (we generate it; the freshness
    /// anchor must be a full-entropy 32-byte value).
    #[error("nonce must be 32 bytes of hex (64 hex chars): {0}")]
    NonceFormat(String),
    /// The `e2e_pubkey` is not a valid base64 ML-KEM-768 key.
    #[error("e2e_pubkey is not a valid base64 ML-KEM-768 public key: {0}")]
    E2eePubkeyFormat(String),
    /// Computing `SHA256(SPKI(..))` from the instance certificate failed.
    #[error("could not compute SPKI fingerprint from instance certificate: {0}")]
    Spki(String),
    /// `report_data[0:32] != SHA256(nonce ‖ e2e_pubkey)` — the quote is stale /
    /// replayed, or is bound to a different E2EE key than the one presented.
    #[error(
        "report_data[0:32] does not match SHA256(nonce ‖ e2e_pubkey) — stale/replayed quote or \
         wrong E2EE key (expected {expected}, got {got})"
    )]
    FreshnessMismatch { expected: String, got: String },
    /// `report_data[32:64] != SHA256(SPKI(cert))` — the quote is not bound to
    /// this instance's TLS/identity key.
    #[error(
        "report_data[32:64] does not match SHA256(SPKI(certificate)) — quote not bound to this \
         instance's key (expected {expected}, got {got})"
    )]
    TlsBindingMismatch { expected: String, got: String },
    /// The public evidence lacks `attested_body`/`signature`, or the signature
    /// does not verify under the instance certificate's key.
    #[error("signed evidence body: {0}")]
    SignedBody(String),
    /// The signed body does not carry our nonce or the presented quote.
    #[error("signed evidence body does not match the request: {0}")]
    SignedBodyMismatch(String),
    /// The workload binding of a VM image 1.6.0 quote was refused. The text
    /// names the check only, never a value.
    #[error("workload binding: {0}")]
    Workload(&'static str),
}

/// Whether the VM image `version` of a matched register pin binds a workload
/// (1.6.0 and later). `X.Y.Z` with an optional `-`/`+` suffix that is ignored;
/// anything else is an error, so an unknown format is never read as "older".
pub fn binds_workload(version: &str) -> Result<bool, ReportDataError> {
    let core = version.split(['-', '+']).next().unwrap_or_default();
    let mut parts = core.split('.').map(|p| {
        if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        p.parse::<u64>().ok()
    });
    let (Some(Some(major)), Some(Some(minor)), Some(Some(patch)), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(ReportDataError::Workload("pin version is not X.Y.Z"));
    };
    Ok((major, minor, patch) >= (1, 6, 0))
}

/// What a quote of a VM image 1.6.0 or later claims and what it is checked
/// against. Built by [`WorkloadCheck::for_pin`].
pub struct WorkloadCheck<'a> {
    workload: &'a Workload,
    gpu_evidence_raw: &'a str,
    nvswitch_evidence_raw: &'a str,
    chute_id: &'a str,
    config_id: Option<&'a str>,
}

impl<'a> WorkloadCheck<'a> {
    /// Decide the layout from the matched pin's `version`. `None`: the older
    /// layout, and the evidence carries no `workload`. `Some`: 1.6.0 or later,
    /// and `workload` and both raw evidence strings are present. Anything else
    /// is refused. `chute_id` is the chute asked about and `config_id` the one
    /// `/e2e/instances` lists for the instance.
    pub fn for_pin(
        version: &str,
        evidence: &'a InstanceEvidence,
        chute_id: &'a str,
        config_id: Option<&'a str>,
    ) -> Result<Option<Self>, ReportDataError> {
        if !binds_workload(version)? {
            return match evidence.workload {
                None => Ok(None),
                Some(_) => Err(ReportDataError::Workload(
                    "evidence carries a workload but the matched pin binds none",
                )),
            };
        }
        match (
            &evidence.workload,
            &evidence.gpu_evidence_raw,
            &evidence.nvswitch_evidence_raw,
        ) {
            (Some(workload), Some(gpu), Some(switch)) => Ok(Some(Self {
                workload,
                gpu_evidence_raw: gpu,
                nvswitch_evidence_raw: switch,
                chute_id,
                config_id,
            })),
            _ => Err(ReportDataError::Workload(
                "the matched pin binds a workload but the evidence lacks it",
            )),
        }
    }

    /// The GPU evidence the quote covers, as received.
    pub fn gpu_evidence_raw(&self) -> &str {
        self.gpu_evidence_raw
    }

    /// `workload.chute_id` is the chute asked about and `workload.config_id`
    /// is the launch config listed for the instance (missing there: refused).
    fn check_ids(&self) -> Result<(), ReportDataError> {
        if self.workload.chute_id != self.chute_id {
            return Err(ReportDataError::Workload("chute_id differs"));
        }
        let Some(listed) = self.config_id.filter(|c| !c.is_empty()) else {
            return Err(ReportDataError::Workload(
                "no config_id listed for the instance",
            ));
        };
        if self.workload.config_id != listed {
            return Err(ReportDataError::Workload("config_id differs"));
        }
        Ok(())
    }

    /// `SHA256(n ‖ d ‖ c ‖ k ‖ g ‖ s)`, the value `report_data[0:32]` must hold.
    pub fn digest(&self, n: &[u8; 32]) -> Result<[u8; 32], ReportDataError> {
        let image = self
            .workload
            .image_digest
            .strip_prefix("sha256:")
            .filter(|h| h.len() == 64)
            .and_then(|h| hex::decode(h).ok())
            .ok_or(ReportDataError::Workload(
                "image_digest is not sha256: and 64 hex characters",
            ))?;
        let sha = |s: &str| Sha256::digest(s.as_bytes());
        let mut hasher = Sha256::new();
        hasher.update(n);
        hasher.update(&image);
        hasher.update(sha(&self.workload.chute_id));
        hasher.update(sha(&self.workload.config_id));
        hasher.update(sha(self.gpu_evidence_raw));
        hasher.update(sha(self.nvswitch_evidence_raw));
        Ok(hasher.finalize().into())
    }
}

/// `SHA256(nonce ‖ e2e_pubkey)` over the **verbatim string** forms — the value
/// embedded in `report_data[0:32]` *and* the nonce the GPU SPDM evidence is
/// bound to. The caller must pass the exact strings used on the wire (the
/// `/evidence` query nonce and the `/e2e/instances` base64 key).
pub fn freshness_digest(nonce: &str, e2e_pubkey: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(nonce.as_bytes());
    hasher.update(e2e_pubkey.as_bytes());
    hasher.finalize().into()
}

/// Verifies both `report_data` bindings of a Chutes TDX quote. Fail-closed.
pub struct ChutesReportDataVerifier;

impl ChutesReportDataVerifier {
    /// Verify a Chutes quote's `report_data`:
    ///
    /// - `report_data` — the quote's 64-byte `report_data` field.
    /// - `nonce` — the exact per-request nonce string used in the `/evidence`
    ///   query (we generate it; must be 32 bytes of hex).
    /// - `e2e_pubkey` — the exact base64 ML-KEM-768 key string from
    ///   `/e2e/instances` for this instance.
    /// - `cert_der` — the instance's certificate as raw DER (already
    ///   base64-decoded from `/evidence`).
    /// - `workload` — `Some` for a VM image 1.6.0 or later pin, else `None`.
    pub fn verify(
        &self,
        report_data: &[u8; 64],
        nonce: &str,
        e2e_pubkey: &str,
        cert_der: &[u8],
        workload: Option<&WorkloadCheck<'_>>,
    ) -> Result<(), ReportDataError> {
        // 1. The nonce is *our* freshness anchor — require a **bare** 32-byte hex
        //    value (no `0x` prefix). It is hashed verbatim into the binding below,
        //    so accepting a prefixed form would let it validate yet bind
        //    differently from its bare form — reject the prefix outright.
        check_nonce(nonce)?;

        // 2. The attested key must be a well-formed ML-KEM-768 key. (Decoded
        //    only to validate; the binding hashes the verbatim base64 string.)
        let decoded = {
            use base64::Engine;
            base64::engine::general_purpose::STANDARD
                .decode(e2e_pubkey.trim())
                .map_err(|e| ReportDataError::E2eePubkeyFormat(format!("base64: {e}")))?
        };
        if decoded.len() != ML_KEM_768_PUBKEY_LEN {
            return Err(ReportDataError::E2eePubkeyFormat(format!(
                "decoded length {} != {ML_KEM_768_PUBKEY_LEN}",
                decoded.len()
            )));
        }

        // 3. Freshness + E2EE-key binding: report_data[0:32].
        let n = freshness_digest(nonce, e2e_pubkey);
        if let Some(workload) = workload {
            workload.check_ids()?;
            if report_data[..32] != workload.digest(&n)?[..] {
                return Err(ReportDataError::Workload(
                    "report_data[0:32] does not match the workload digest",
                ));
            }
        } else if report_data[..32] != n[..] {
            return Err(ReportDataError::FreshnessMismatch {
                expected: hex::encode(n),
                got: hex::encode(&report_data[..32]),
            });
        }

        // 4. TLS/identity binding: report_data[32:64] == SHA256(SPKI(cert)).
        check_cert_binding(report_data, cert_der)
    }
}

fn check_nonce(nonce: &str) -> Result<(), ReportDataError> {
    let nonce_bytes = hex::decode(nonce).map_err(|e| {
        ReportDataError::NonceFormat(format!("expected bare 32-byte hex (no 0x): {e}"))
    })?;
    if nonce_bytes.len() != 32 {
        return Err(ReportDataError::NonceFormat(format!(
            "got {} bytes, want 32",
            nonce_bytes.len()
        )));
    }
    Ok(())
}

/// `report_data[32:64] == SHA256(SPKI(cert))`: the quote vouches for this
/// instance certificate.
fn check_cert_binding(report_data: &[u8; 64], cert_der: &[u8]) -> Result<(), ReportDataError> {
    let spki_fp = compute_spki_fingerprint_from_der(cert_der).map_err(ReportDataError::Spki)?;
    let got_tail = hex::encode(&report_data[32..64]);
    if spki_fp != got_tail {
        return Err(ReportDataError::TlsBindingMismatch {
            expected: spki_fp,
            got: got_tail,
        });
    }
    Ok(())
}

/// Verifies the binding of Chutes' **public** `/evidence` response, which
/// needs no API key and carries no E2EE key. Fail-closed.
///
/// The chain: the (separately DCAP-verified) quote binds the instance
/// certificate (`report_data[32:64]`); that certificate's RSA key signs
/// `attested_body`; the body carries our nonce and the same quote as `quote`
/// (Chutes 1.5.0+) or `tdx_quote` (older images). Together these prove the
/// quote is fresh and came from the certified instance.
/// `report_data[0:32]` is `SHA256(nonce ‖ e2e_pubkey)`, which cannot be
/// recomputed without the E2EE key; the caller uses those bytes as the GPU
/// evidence nonce instead, which keeps the GPU evidence tied to this quote.
///
/// Used only by the measurement sync probe. Serving keeps
/// [`ChutesReportDataVerifier`], which also binds the E2EE key that requests
/// are encrypted to.
pub struct PublicEvidenceVerifier;

impl PublicEvidenceVerifier {
    /// - `report_data` — the verified quote's 64-byte `report_data`.
    /// - `nonce` — the exact nonce sent in the `/evidence` query.
    /// - `cert_der` — the instance certificate as raw DER.
    /// - `quote_b64`, `attested_body_b64`, `signature_b64` — the evidence
    ///   entry's `quote`, `attested_body` and `signature` fields.
    pub fn verify(
        &self,
        report_data: &[u8; 64],
        nonce: &str,
        cert_der: &[u8],
        quote_b64: &str,
        attested_body_b64: &str,
        signature_b64: &str,
    ) -> Result<(), ReportDataError> {
        use base64::Engine;
        check_nonce(nonce)?;
        check_cert_binding(report_data, cert_der)?;

        let b64 = base64::engine::general_purpose::STANDARD;
        let body = b64
            .decode(attested_body_b64)
            .map_err(|e| ReportDataError::SignedBody(format!("attested_body base64: {e}")))?;
        let signature = b64
            .decode(signature_b64)
            .map_err(|e| ReportDataError::SignedBody(format!("signature base64: {e}")))?;
        let (_, cert) = x509_parser::parse_x509_certificate(cert_der)
            .map_err(|e| ReportDataError::SignedBody(format!("certificate: {e}")))?;
        let rsa_public_key = &cert.public_key().subject_public_key.data;
        ring::signature::UnparsedPublicKey::new(
            &ring::signature::RSA_PKCS1_2048_8192_SHA256,
            rsa_public_key.as_ref(),
        )
        .verify(&body, &signature)
        .map_err(|_| {
            ReportDataError::SignedBody(
                "signature does not verify under the instance certificate".to_string(),
            )
        })?;

        #[derive(serde::Deserialize)]
        struct SignedBody {
            nonce: String,
            evidence: SignedEvidence,
        }
        #[derive(serde::Deserialize)]
        struct SignedEvidence {
            #[serde(default)]
            quote: Option<String>,
            #[serde(default)]
            tdx_quote: Option<String>,
        }
        let signed: SignedBody = serde_json::from_slice(&body)
            .map_err(|e| ReportDataError::SignedBody(format!("attested_body json: {e}")))?;
        if signed.nonce != nonce {
            return Err(ReportDataError::SignedBodyMismatch(
                "nonce differs from the one sent".to_string(),
            ));
        }
        if signed.evidence.quote.is_none() && signed.evidence.tdx_quote.is_none() {
            return Err(ReportDataError::SignedBody(
                "attested_body evidence has no quote".to_string(),
            ));
        }
        if signed
            .evidence
            .quote
            .as_deref()
            .is_some_and(|quote| quote != quote_b64)
            || signed
                .evidence
                .tdx_quote
                .as_deref()
                .is_some_and(|quote| quote != quote_b64)
        {
            return Err(ReportDataError::SignedBodyMismatch(
                "quote differs from the presented quote".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Public (keyless) evidence binding ─────────────────────────────────
    // Fixture made with openssl: a self-signed RSA-2048 instance cert, and
    // `attested_body` = {"evidence":{"tdx_quote":"BAACAIE=",...},"nonce":"abab…"}
    // signed with its key (PKCS#1 v1.5, SHA-256). OTHER_SIG is the same body
    // signed by a different key.
    const PUB_CERT_B64: &str = "MIIDHzCCAgegAwIBAgIUDB4/QG92ANm2/023qikd8uskcjgwDQYJKoZIhvcNAQELBQAwHzEdMBsGA1UEAwwUY2h1dGVzLXRlc3QtaW5zdGFuY2UwHhcNMjYxMDA3MTgyODUwWhcNMzYxMDA0MTgyODUwWjAfMR0wGwYDVQQDDBRjaHV0ZXMtdGVzdC1pbnN0YW5jZTCCASIwDQYJKoZIhvcNAQEBBQADggEPADCCAQoCggEBAL3/QO9w9OeuimrsRlj6b72qlsjLd7rpm1Y+Nho+M93l3IAjeDPAilkH7RffeCcZooE1cT/SSrQWzh1TvcfECPZOqt2gToBvNh13d3ddSu9O2SnhPuDcQRS4cHoFXsjDu3TXHgL5dOXAZwtE5oqJY3jZ9VDmrPxCwoGbItHi+lMlrmWP5yZKX2Oqaipy/BxY3Y+9BTnmRVpFXzYf9UnkBVfYpWgWHNbN/tQ2zUE7F0S1Gjd/vPW+qE6/iaRfgC6gO3HwEpdmy47uxYlFq4FyB8t+kOZKQJDvtcdijuwD+0qCFqZpmZXnVpyyl/bYg5ZYuYDgCvqI9IYAzKZdy55HdnMCAwEAAaNTMFEwHQYDVR0OBBYEFHAxXUr1bEiEXTC2vWfYJwHN3LR0MB8GA1UdIwQYMBaAFHAxXUr1bEiEXTC2vWfYJwHN3LR0MA8GA1UdEwEB/wQFMAMBAf8wDQYJKoZIhvcNAQELBQADggEBAKoi++rtmMCMZIa1HZAKSTLlY9M8CvBGYwfqufmvU0YTFj/Ft4PhJG4uUJ86JlY2xQ2u+8cfTxch31R69wKHMZHXuYPwf1gv1VceaGXirS7tYDdvUGbkkBlRpEs84EuvLNhSQLOJsQ+B3y/2qgG3F7F1WDPTvodAp+5aS7v7JURUMCD/i7HxYfsrQfj6HwY/OT+DoA1V6XhD50uJlrE/mltg7TVBvKexeDD1gnCZrBcTvkPXFSY7RjUrfvyprKOMLM7BfEtaRYbmAR7XkHLBUH8LTNIqwW3QnjyaNrZPwrbC1G+wPXt3yAmqzGgpXvAFilVH1HRJLXkuSgI67EjFRI8=";
    const PUB_SPKI_FP: &str = "db9c155349726bdd975d1f423a80621194b05d42e6040cef1358d8ccb56d2e8a";
    const PUB_BODY_B64: &str = "eyJldmlkZW5jZSI6eyJ0ZHhfcXVvdGUiOiJCQUFDQUlFPSIsIm52dHJ1c3RfZXZpZGVuY2UiOltdfSwibm9uY2UiOiJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiIn0=";
    const PUB_SIG_B64: &str = "TF+UZO+3+JgY3vxuNCBO3JJ240PQWEmOj0WBzEgLJQXMylEhHZkAalmPAdenNi8UXjfGl96FPSHAbDaYMmbGO27yNW/+L0aJQvY1VHTjronvpSb76dDajSdlbVo4I68sDSBupFNQlRkgKUZ/2QdCbQq9hPGD7A2tpWIuPay24DXB1txxAgJo5Ryje3Z/jRxaf72rSnhwQyHpvGO+HFKeAkOzvh28Ds10vXDM/OnHEuiMxTMg0CEDFaRTFbRsmrqxWkW5C8brSuaO3pEv2I1qjKiKgVxh25wQPQNDDeI+2UrMIK9Riz67y61PJQ+MM5PI/U8Pb8K2d+qmHnlBnBlP1g==";
    const PUB_OTHER_SIG_B64: &str = "SEpwyzB/uYjNnutDNa3HZxhmpCAWhH+sXR842KtM3AUZsxTlndxCr7NRrJZu23PSG8Y/x9wCwc5rUPFRoopPlF9k5EyLLXNTbCdzM2AT6uetb66Zw8N+kT/GhQB8W+xhZIclS6ZPN+R4hXw7TY4BZfZlFSNqwhBKBq94ZT6XPXNRA1jficZbwrd04ABe8e+o+vLRVH5P7ppgAXmeYP00d15t4TFI5VCHHLEyLhE73TKp7hFZHAzP+GiGhMK/TgfYuo72e78KiqeSulu4+ePrLm+dsVmghQ2Y9IIaoazmPmXNidJ/h1NfUTmWcbM4E5BZxWeD/SLjaZcW2smxe1LKtg==";
    const PUB_QUOTE_B64: &str = "BAACAIE=";

    // Fixture made with openssl: a new self-signed RSA-2048 instance cert, and
    // compact `attested_body` variants Q, BOTH, SPLIT, NONE signed with its key
    // (PKCS#1 v1.5, SHA-256). SPKI_FP is the SHA-256 of its DER public key.
    const PUB150_CERT_B64: &str = "MIIDJzCCAg+gAwIBAgIUW3X2ZP0tYwTkg0kPRDIJcTghaZYwDQYJKoZIhvcNAQELBQAwIzEhMB8GA1UEAwwYY2h1dGVzLXRlc3QtaW5zdGFuY2UtMTUwMB4XDTI2MTEwMzIzMzY1N1oXDTM2MTAzMTIzMzY1N1owIzEhMB8GA1UEAwwYY2h1dGVzLXRlc3QtaW5zdGFuY2UtMTUwMIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAx9lnJiz9fzdoFWzeXWWeQyM0sSBYM9A/2nWggb0EgjZ0tlBRyc9FKodTVdXnN5WE4HbM0qrm+Bx1yzjTyJKw1DvqGgyyL4wozP+q84+rKqeIcjIqVs3FQT9hfHve8W6b2HUOk9xwevPjge5tjOl3DouZdHmrnmK2zZXzviYSlq0AqdkFexJNNwesZw8l56vvGYyUOkP5lasXaZQt5tstF97s/jYz9GJVBj45zrPFOSBQQjKdHbHoekugjzjiRs9c8fYq+bDOIKRS4ShzZiJ/Myy4BL4xhi5c1aIksTlfN5iDxJurOzdvgjk4/MerBy1ZyZz/Trp9CHn4s+7yrDBlNQIDAQABo1MwUTAdBgNVHQ4EFgQUbbNhpIzUKb4qkh0zb8/n0HVgYDcwHwYDVR0jBBgwFoAUbbNhpIzUKb4qkh0zb8/n0HVgYDcwDwYDVR0TAQH/BAUwAwEB/zANBgkqhkiG9w0BAQsFAAOCAQEASXBC2p4TZWO21acoiD3drOCWSlbd6Futw+ObDUfNm0TpMllbOblI8s3+rpYxylE+1r4G3GW0ecz4WeRJf02+NSrMbkONzS1JAAhiDIimeYrGaJTHt29JduH/IARwILkuq1ZERPhWOYfUFQl8AwCq4DUWSr9ogjLbyGMYBeswu9aYdWH2KCslSqcZr/wcC9PIPlrVT2rnelVMU682W/K2lRVUpvW3xK4j/FyqySxtge8WklfjhQGG/2sB2Isq/mH/WDXTHY7aHbw+xfz8rlXfZhhyVS5vhZbWaLIH9OqcDehcutCZ2nc+49sN8XPh8pOwaHP0Wr08w7F3/eRFjbFJug==";
    const PUB150_SPKI_FP: &str = "d3a9bf411c84f69dec9c89cdefca89742822cb83291ddab2fa4b43c654f33976";
    const PUB150_Q_BODY_B64: &str = "eyJldmlkZW5jZSI6eyJxdW90ZSI6IkJBQUNBSUU9IiwibnZ0cnVzdF9ldmlkZW5jZSI6W119LCJub25jZSI6ImFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWIifQ==";
    const PUB150_Q_SIG_B64: &str = "Ke/+uKMivLw1EBo6Dn75DGxwOhO7kDVrteIHzgyDhOy+frqBmY8AQOpLaErJNogroa/BImQjOof+q5t0WIAlNk4FogF6WjcO5rG/ysN9jb0LEnwjhIZ1jmlqaaq2eYb1XrP6MJapy85ePTLXVmQCcvkWYjPXtTtGKee59isd3ZEBBRqS93wYWZZXFleveYx9FquQ/z1RKKgtsT4n+uNecA2223+avzTxJLG4veD+At8A0gU9O/U7EGl3qKWRbxY7M5DJseQqDHgbYInASdsUFNUKT25HWRxHY3PmAg/xo9a8InDGYkC6OaaOZ7ZcAX9gqm/hNmsbCK2/YqctVzPxVQ==";
    const PUB150_BOTH_BODY_B64: &str = "eyJldmlkZW5jZSI6eyJxdW90ZSI6IkJBQUNBSUU9IiwidGR4X3F1b3RlIjoiQkFBQ0FJRT0iLCJudnRydXN0X2V2aWRlbmNlIjpbXX0sIm5vbmNlIjoiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYiJ9";
    const PUB150_BOTH_SIG_B64: &str = "ps/8wMx2dxJwqN2o5+yuRbRqh01f+rBHpNPHRW4Hf11nvJ7dPiFqhx1Wn9n1oC+khPxWFERHoIXDurryEJxa/z0NLgohSNeuKRST8ElWORADUL09xUkdEhYzOE1VdJYjxnx09DDF/NbFQGrmfkxFmXszbuI9GB53xjSiR9KE13bB8uN1KMNMLYvGVEuS616y/ruIiF9Sk/zYf7xhfrYduYxPSby/DFp4QX3KRIYLq2n3Ntjj113oe3daN0x0yXu3djuj/SfVWKfHdVwrrsbEd/Jjpsl8GkQ3LVRmHNiE5IU3qQVmGQPia+Xyjfp+HIPPP/32CzbsuukEPQNPTKigRg==";
    const PUB150_SPLIT_BODY_B64: &str = "eyJldmlkZW5jZSI6eyJxdW90ZSI6IkJBQUNBSUU9IiwidGR4X3F1b3RlIjoiQkFBQ0FJRj0iLCJudnRydXN0X2V2aWRlbmNlIjpbXX0sIm5vbmNlIjoiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYiJ9";
    const PUB150_SPLIT_SIG_B64: &str = "IPezZk6+VHHkQ8n10xEOVPFRVrR9gWN8U9FSyLUBoccXkJ2OOUVO/2cAOfriAuQV5kopvDeUgaubrxnyi2yHBZMWCEKZ7yd4wTY3AVF48+rDwuId5BVuJ4UVEuzZ+Y1KisHn3eONwFGFrDaFHmqYHCSUDpPc8mJ+whpaD1sUk3I6I9q9DDMNUQ1A6ECraFVkZiVjiEVoT9FvHipUPpnTvYnyl8/ezzse5O5ov4HAPaup176YjjAxCImmQ+ZvQR5mYvVV8yeegwkVkh8tJ5RjJB7X9QY/KYi8DNk71I14Nb8QKyXhR/gZL7adM1lrRBssi8sYme2zCPmK/Y6UafJSPQ==";
    const PUB150_NONE_BODY_B64: &str = "eyJldmlkZW5jZSI6eyJudnRydXN0X2V2aWRlbmNlIjpbXX0sIm5vbmNlIjoiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYmFiYWJhYiJ9";
    const PUB150_NONE_SIG_B64: &str = "nKJJVOuznzpfII5uU34PWqmyrYe+nP4ecPCn+hNKR6m/tkK2oFBpwHufB7p4gpKaCSHkpOuJ1bid63CqOLfl02GhDrNbYi+fo64rbnK6/AZoxjh/q9Suznw5Y2U/moTgO3MTUSZwZpMozWJTTO6VH+nY94cZnndorTwNhRr3o25ArCypz7NpSI5ld9hVdK1vw37M0CA/izJ7Iu7vD5/f/wV1iqASD6HYHx4OxY3LZK6c0xrfvDqvUnS+KkdYDIcZHM3UQV+ymEAC/w9jx6dyQlR8YJL5AW/GyMoRcFyWEX7tsMjQUczjBMeaCyzz5HLGNKi8VR8c3eWRu4T8S5xkwQ==";

    fn pub_cert() -> Vec<u8> {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD
            .decode(PUB_CERT_B64)
            .unwrap()
    }

    fn pub_report_data() -> [u8; 64] {
        let mut rd = [0u8; 64];
        rd[32..].copy_from_slice(&hex::decode(PUB_SPKI_FP).unwrap());
        rd
    }

    fn verify_public(
        rd: &[u8; 64],
        nonce: &str,
        quote: &str,
        body: &str,
        sig: &str,
    ) -> Result<(), ReportDataError> {
        PublicEvidenceVerifier.verify(rd, nonce, &pub_cert(), quote, body, sig)
    }

    fn verify_public150(quote: &str, body: &str, sig: &str) -> Result<(), ReportDataError> {
        use base64::Engine;
        let cert = base64::engine::general_purpose::STANDARD
            .decode(PUB150_CERT_B64)
            .unwrap();
        let mut rd = [0u8; 64];
        rd[32..].copy_from_slice(&hex::decode(PUB150_SPKI_FP).unwrap());
        PublicEvidenceVerifier.verify(&rd, &"ab".repeat(32), &cert, quote, body, sig)
    }

    #[test]
    fn public_evidence_with_the_1_5_quote_key_verifies() {
        verify_public150(PUB_QUOTE_B64, PUB150_Q_BODY_B64, PUB150_Q_SIG_B64)
            .expect("1.5.0 quote key fixture must verify");
    }

    #[test]
    fn public_evidence_with_both_quote_keys_equal_verifies() {
        verify_public150(PUB_QUOTE_B64, PUB150_BOTH_BODY_B64, PUB150_BOTH_SIG_B64)
            .expect("equal quote keys fixture must verify");
    }

    #[test]
    fn public_evidence_rejects_quote_keys_that_disagree() {
        let err = verify_public150(PUB_QUOTE_B64, PUB150_SPLIT_BODY_B64, PUB150_SPLIT_SIG_B64)
            .unwrap_err();
        assert!(
            matches!(err, ReportDataError::SignedBodyMismatch(_)),
            "{err}"
        );
    }

    #[test]
    fn public_evidence_rejects_a_body_without_a_quote() {
        let err =
            verify_public150(PUB_QUOTE_B64, PUB150_NONE_BODY_B64, PUB150_NONE_SIG_B64).unwrap_err();
        assert!(matches!(err, ReportDataError::SignedBody(_)), "{err}");
    }

    #[test]
    fn public_evidence_1_5_rejects_a_quote_other_than_the_signed_one() {
        let err = verify_public150("BAACAIF=", PUB150_Q_BODY_B64, PUB150_Q_SIG_B64).unwrap_err();
        assert!(
            matches!(err, ReportDataError::SignedBodyMismatch(_)),
            "{err}"
        );
    }

    #[test]
    fn public_evidence_signed_by_the_bound_cert_verifies() {
        let nonce = "ab".repeat(32);
        verify_public(
            &pub_report_data(),
            &nonce,
            PUB_QUOTE_B64,
            PUB_BODY_B64,
            PUB_SIG_B64,
        )
        .expect("fixture must verify");
    }

    #[test]
    fn public_evidence_rejects_a_different_nonce() {
        let err = verify_public(
            &pub_report_data(),
            &"cd".repeat(32),
            PUB_QUOTE_B64,
            PUB_BODY_B64,
            PUB_SIG_B64,
        )
        .unwrap_err();
        assert!(
            matches!(err, ReportDataError::SignedBodyMismatch(_)),
            "{err}"
        );
    }

    #[test]
    fn public_evidence_rejects_a_quote_other_than_the_signed_one() {
        let err = verify_public(
            &pub_report_data(),
            &"ab".repeat(32),
            "BAACAIF=",
            PUB_BODY_B64,
            PUB_SIG_B64,
        )
        .unwrap_err();
        assert!(
            matches!(err, ReportDataError::SignedBodyMismatch(_)),
            "{err}"
        );
    }

    #[test]
    fn public_evidence_rejects_a_signature_from_another_key() {
        let err = verify_public(
            &pub_report_data(),
            &"ab".repeat(32),
            PUB_QUOTE_B64,
            PUB_BODY_B64,
            PUB_OTHER_SIG_B64,
        )
        .unwrap_err();
        assert!(matches!(err, ReportDataError::SignedBody(_)), "{err}");
    }

    #[test]
    fn public_evidence_rejects_a_tampered_body() {
        use base64::Engine;
        let mut body = base64::engine::general_purpose::STANDARD
            .decode(PUB_BODY_B64)
            .unwrap();
        *body.last_mut().unwrap() = b' ';
        let tampered = base64::engine::general_purpose::STANDARD.encode(body);
        let err = verify_public(
            &pub_report_data(),
            &"ab".repeat(32),
            PUB_QUOTE_B64,
            &tampered,
            PUB_SIG_B64,
        )
        .unwrap_err();
        assert!(matches!(err, ReportDataError::SignedBody(_)), "{err}");
    }

    #[test]
    fn public_evidence_rejects_a_cert_not_bound_in_the_quote() {
        let mut rd = pub_report_data();
        rd[40] ^= 0xff;
        let err = verify_public(
            &rd,
            &"ab".repeat(32),
            PUB_QUOTE_B64,
            PUB_BODY_B64,
            PUB_SIG_B64,
        )
        .unwrap_err();
        assert!(
            matches!(err, ReportDataError::TlsBindingMismatch { .. }),
            "{err}"
        );
    }

    #[test]
    fn public_evidence_rejects_a_non_hex_nonce() {
        let err = verify_public(
            &pub_report_data(),
            "zz",
            PUB_QUOTE_B64,
            PUB_BODY_B64,
            PUB_SIG_B64,
        )
        .unwrap_err();
        assert!(matches!(err, ReportDataError::NonceFormat(_)), "{err}");
    }
    use base64::Engine;

    // The synthetic self-signed fixture reused from the transform tests. Its SPKI
    // fingerprint is pinned (independently re-derived via openssl), so a regression
    // in `compute_spki_fingerprint_from_der` is caught here too.
    const CERT_B64: &str = include_str!("testdata/synthetic_cert.b64");
    const CERT_SPKI_FP: &str = "e7c25815d0d940fea893d56984e131788afa6e931920093c9c2896fb04dea0da";
    const NONCE: &str = "344a44ebef795bb19d3caaf4470607e48f219a01652f3603913768e4f75379af";

    fn cert_der() -> Vec<u8> {
        base64::engine::general_purpose::STANDARD
            .decode(CERT_B64.trim())
            .unwrap()
    }

    // A syntactically valid ML-KEM-768 key (right length; content irrelevant to
    // the string-form binding, but the length gate must pass).
    fn pubkey_b64() -> String {
        base64::engine::general_purpose::STANDARD.encode(vec![7u8; ML_KEM_768_PUBKEY_LEN])
    }

    // Build a report_data that satisfies both bindings for the given inputs.
    fn bound_report_data(nonce: &str, pubkey: &str, cert_der: &[u8]) -> [u8; 64] {
        let mut rd = [0u8; 64];
        rd[..32].copy_from_slice(&freshness_digest(nonce, pubkey));
        let fp = compute_spki_fingerprint_from_der(cert_der).unwrap();
        rd[32..].copy_from_slice(&hex::decode(fp).unwrap());
        rd
    }

    #[test]
    fn accepts_correct_bindings() {
        let pk = pubkey_b64();
        let der = cert_der();
        let rd = bound_report_data(NONCE, &pk, &der);
        assert!(ChutesReportDataVerifier
            .verify(&rd, NONCE, &pk, &der, None)
            .is_ok());
        // sanity: the pinned fp is what landed in [32:64].
        assert_eq!(hex::encode(&rd[32..]), CERT_SPKI_FP);
    }

    #[test]
    fn rejects_stale_nonce_replay() {
        // Quote bound to NONCE, verifier challenged with a different fresh nonce.
        let pk = pubkey_b64();
        let der = cert_der();
        let rd = bound_report_data(NONCE, &pk, &der);
        let other = "4444444444444444444444444444444444444444444444444444444444444444";
        let err = ChutesReportDataVerifier
            .verify(&rd, other, &pk, &der, None)
            .unwrap_err();
        assert!(matches!(err, ReportDataError::FreshnessMismatch { .. }));
    }

    #[test]
    fn rejects_wrong_e2e_pubkey() {
        // Bound to one key, presented with a different (well-formed) key.
        let der = cert_der();
        let rd = bound_report_data(NONCE, &pubkey_b64(), &der);
        let other_pk =
            base64::engine::general_purpose::STANDARD.encode(vec![9u8; ML_KEM_768_PUBKEY_LEN]);
        let err = ChutesReportDataVerifier
            .verify(&rd, NONCE, &other_pk, &der, None)
            .unwrap_err();
        assert!(matches!(err, ReportDataError::FreshnessMismatch { .. }));
    }

    #[test]
    fn rejects_wrong_certificate_binding() {
        // [32:64] holds a different SPKI than the presented cert's.
        let pk = pubkey_b64();
        let der = cert_der();
        let mut rd = bound_report_data(NONCE, &pk, &der);
        rd[32] ^= 0xff; // corrupt the SPKI binding
        let err = ChutesReportDataVerifier
            .verify(&rd, NONCE, &pk, &der, None)
            .unwrap_err();
        assert!(matches!(err, ReportDataError::TlsBindingMismatch { .. }));
    }

    #[test]
    fn rejects_malformed_nonce() {
        let pk = pubkey_b64();
        let der = cert_der();
        let rd = bound_report_data(NONCE, &pk, &der);
        // too short
        assert!(matches!(
            ChutesReportDataVerifier
                .verify(&rd, "abcd", &pk, &der, None)
                .unwrap_err(),
            ReportDataError::NonceFormat(_)
        ));
        // non-hex
        assert!(matches!(
            ChutesReportDataVerifier
                .verify(&rd, &"z".repeat(64), &pk, &der, None)
                .unwrap_err(),
            ReportDataError::NonceFormat(_)
        ));
        // 0x-prefixed is rejected (would bind differently from its bare form).
        assert!(matches!(
            ChutesReportDataVerifier
                .verify(&rd, &format!("0x{NONCE}"), &pk, &der, None)
                .unwrap_err(),
            ReportDataError::NonceFormat(_)
        ));
    }

    #[test]
    fn rejects_wrong_length_pubkey() {
        let der = cert_der();
        let short_pk = base64::engine::general_purpose::STANDARD.encode(vec![1u8; 32]);
        // report_data here is irrelevant; the length gate fires first.
        let rd = [0u8; 64];
        assert!(matches!(
            ChutesReportDataVerifier
                .verify(&rd, NONCE, &short_pk, &der, None)
                .unwrap_err(),
            ReportDataError::E2eePubkeyFormat(_)
        ));
    }

    #[test]
    fn rejects_invalid_certificate() {
        // [0:32] must satisfy freshness so we reach the cert (step 4) — then a
        // non-DER cert makes SPKI computation fail closed.
        let pk = pubkey_b64();
        let mut rd = [0u8; 64];
        rd[..32].copy_from_slice(&freshness_digest(NONCE, &pk));
        assert!(matches!(
            ChutesReportDataVerifier
                .verify(&rd, NONCE, &pk, b"not a der cert", None)
                .unwrap_err(),
            ReportDataError::Spki(_)
        ));
    }

    #[test]
    fn freshness_digest_uses_string_forms_not_decoded_bytes() {
        // Regression guard for the load-bearing gotcha: the preimage is the ASCII
        // concat of the hex nonce + base64 pubkey, NOT their decoded bytes.
        let pk = pubkey_b64();
        let string_form = freshness_digest(NONCE, &pk);
        let mut decoded_form = Sha256::new();
        decoded_form.update(hex::decode(NONCE).unwrap());
        decoded_form.update(
            base64::engine::general_purpose::STANDARD
                .decode(&pk)
                .unwrap(),
        );
        let decoded_form: [u8; 32] = decoded_form.finalize().into();
        assert_ne!(string_form, decoded_form);
    }

    // ── VM image 1.6.0 workload layout ────────────────────────────────────
    const CHUTE: &str = "chute-for-tests-0001";
    const CONFIG: &str = "0c1d2e3f-0000-4000-8000-000000000001";
    const GPU_RAW: &str = r#"[{"certificate":"Y2VydA==","evidence":"ZXZpZA==","arch":"HOPPER"}]"#;

    fn workload_evidence() -> InstanceEvidence {
        InstanceEvidence {
            workload: Some(Workload {
                image_digest: format!("sha256:{}", "11".repeat(32)),
                chute_id: CHUTE.into(),
                config_id: CONFIG.into(),
            }),
            gpu_evidence_raw: Some(GPU_RAW.into()),
            nvswitch_evidence_raw: Some("[]".into()),
            ..Default::default()
        }
    }

    // `SHA256(n ‖ d ‖ c ‖ k ‖ g ‖ s)` for the evidence above, with
    // n = SHA256("ab"*32 + "QUJD"*8), computed with Python's hashlib.
    const VECTOR_N: &str = "9937f28b50d6cf0fd90b8adf6dea622665eac0dac89b6e9b6a4c190e776724c5";
    const VECTOR_DIGEST: &str = "c648fe200995114915f379aba7357172139b09fe5db5eec348b914f3b6d7690c";

    fn workload_rd(check: &WorkloadCheck<'_>, pk: &str) -> [u8; 64] {
        let mut rd = bound_report_data(NONCE, pk, &cert_der());
        rd[..32].copy_from_slice(&check.digest(&freshness_digest(NONCE, pk)).unwrap());
        rd
    }

    #[test]
    fn workload_digest_matches_the_independent_vector() {
        let n: [u8; 32] = hex::decode(VECTOR_N).unwrap().try_into().unwrap();
        assert_eq!(freshness_digest(&"ab".repeat(32), &"QUJD".repeat(8)), n);
        let evidence = workload_evidence();
        let check = WorkloadCheck::for_pin("1.6.0", &evidence, CHUTE, Some(CONFIG))
            .unwrap()
            .unwrap();
        assert_eq!(hex::encode(check.digest(&n).unwrap()), VECTOR_DIGEST);
    }

    #[test]
    fn workload_layout_is_accepted() {
        let (pk, der) = (pubkey_b64(), cert_der());
        let evidence = workload_evidence();
        let check = WorkloadCheck::for_pin("1.6.0", &evidence, CHUTE, Some(CONFIG))
            .unwrap()
            .unwrap();
        let rd = workload_rd(&check, &pk);
        ChutesReportDataVerifier
            .verify(&rd, NONCE, &pk, &der, Some(&check))
            .unwrap();
    }

    #[test]
    fn pin_version_decides_whether_a_workload_is_required_or_refused() {
        let with = workload_evidence();
        let without = InstanceEvidence::default();
        for v in ["1.6.0", "1.6.0-rc1", "1.10.0"] {
            assert!(binds_workload(v).unwrap(), "{v}");
            assert!(WorkloadCheck::for_pin(v, &without, CHUTE, Some(CONFIG)).is_err());
            assert!(WorkloadCheck::for_pin(v, &with, CHUTE, Some(CONFIG)).is_ok());
        }
        let mut no_raw = workload_evidence();
        no_raw.nvswitch_evidence_raw = None;
        assert!(WorkloadCheck::for_pin("1.6.0", &no_raw, CHUTE, Some(CONFIG)).is_err());
        for v in ["1.5.0", "1.4.1"] {
            assert!(!binds_workload(v).unwrap(), "{v}");
            assert!(WorkloadCheck::for_pin(v, &with, CHUTE, Some(CONFIG)).is_err());
            assert!(WorkloadCheck::for_pin(v, &without, CHUTE, None)
                .unwrap()
                .is_none());
        }
        for v in ["garbage", "", "1.6", "1.6.0.1", "1.x.0", "+1.6.0", "-rc1"] {
            assert!(binds_workload(v).is_err(), "{v:?}");
            assert!(WorkloadCheck::for_pin(v, &without, CHUTE, None).is_err());
        }
    }

    #[test]
    fn workload_ids_must_match_what_was_asked_and_listed() {
        let (pk, der) = (pubkey_b64(), cert_der());
        let evidence = workload_evidence();
        // A digest that is valid for the evidence; only the ids asked differ.
        let rd = {
            let check = WorkloadCheck::for_pin("1.6.0", &evidence, CHUTE, Some(CONFIG))
                .unwrap()
                .unwrap();
            workload_rd(&check, &pk)
        };
        let verify = |chute, config| {
            let check = WorkloadCheck::for_pin("1.6.0", &evidence, chute, config)
                .unwrap()
                .unwrap();
            ChutesReportDataVerifier.verify(&rd, NONCE, &pk, &der, Some(&check))
        };
        verify(CHUTE, Some(CONFIG)).unwrap();
        for (chute, config, want) in [
            ("other-chute", Some(CONFIG), "chute_id differs"),
            (CHUTE, Some("other-config"), "config_id differs"),
            (CHUTE, Some(""), "no config_id listed for the instance"),
            (CHUTE, None, "no config_id listed for the instance"),
        ] {
            let err = verify(chute, config).unwrap_err();
            assert!(
                matches!(err, ReportDataError::Workload(m) if m == want),
                "{want}: {err}"
            );
        }
    }

    #[test]
    fn one_changed_byte_in_a_bound_value_is_refused() {
        let (pk, der) = (pubkey_b64(), cert_der());
        let original = workload_evidence();
        let rd = {
            let check = WorkloadCheck::for_pin("1.6.0", &original, CHUTE, Some(CONFIG))
                .unwrap()
                .unwrap();
            workload_rd(&check, &pk)
        };
        let flip = |s: &mut String| {
            let last = s.pop().unwrap();
            s.push(if last == '0' { '1' } else { '0' });
        };
        let mut cases: Vec<(&str, InstanceEvidence)> = Vec::new();
        for field in [
            "digest",
            "config_id",
            "gpu_evidence_raw",
            "nvswitch_evidence_raw",
        ] {
            let mut e = workload_evidence();
            match field {
                "digest" => flip(&mut e.workload.as_mut().unwrap().image_digest),
                "config_id" => flip(&mut e.workload.as_mut().unwrap().config_id),
                "gpu_evidence_raw" => flip(e.gpu_evidence_raw.as_mut().unwrap()),
                _ => flip(e.nvswitch_evidence_raw.as_mut().unwrap()),
            }
            cases.push((field, e));
        }
        for (field, e) in &cases {
            // The listed config follows the change, so only the digest can refuse.
            let listed = e.workload.as_ref().unwrap().config_id.clone();
            let check = WorkloadCheck::for_pin("1.6.0", e, CHUTE, Some(&listed))
                .unwrap()
                .unwrap();
            let err = ChutesReportDataVerifier
                .verify(&rd, NONCE, &pk, &der, Some(&check))
                .unwrap_err();
            assert!(
                matches!(err, ReportDataError::Workload(_)),
                "{field}: {err}"
            );
        }
    }

    #[test]
    fn image_digest_must_be_strict_sha256_hex() {
        let n = [0u8; 32];
        for bad in [
            "11".repeat(32),
            format!("sha512:{}", "11".repeat(32)),
            format!("sha256:{}", "11".repeat(31)),
            format!("sha256:{}zz", "11".repeat(31)),
            format!("SHA256:{}", "11".repeat(32)),
            format!("sha256:{}", "11".repeat(33)),
        ] {
            let mut e = workload_evidence();
            e.workload.as_mut().unwrap().image_digest = bad;
            let check = WorkloadCheck::for_pin("1.6.0", &e, CHUTE, Some(CONFIG))
                .unwrap()
                .unwrap();
            assert!(check.digest(&n).is_err());
        }
    }
}
