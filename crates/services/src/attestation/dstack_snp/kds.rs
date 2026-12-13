//! Resilient AMD KDS VCEK client for dstack SEV-SNP guests that omit `cert_chain`.
//!
//! A VCEK for a given `(product, chip_id, reported_tcb)` is immutable and is
//! re-verified against the pinned AMD root on every attestation check, so the
//! cache has a bounded capacity with no TTL (avoiding daily KDS re-fetches).
//! Responses are read through a capped stream, parsed as valid X.509 DER before
//! caching, and transport/HTTP errors are sanitized with `without_url()` and
//! surfaced as [`AttestationVerificationError::SnpKdsUnavailable`].

use std::sync::Arc;
use std::time::Duration;

use futures_util::StreamExt;

use super::decode::cert_bytes_to_der;
use super::SnpReportHeader;
use crate::attestation::snp::{self, Product};
use crate::attestation::verification::AttestationVerificationError;

pub(super) const DEFAULT_AMD_KDS_URL: &str = "https://kdsintf.amd.com/vcek/v1";
const KDS_TIMEOUT_SECS: u64 = 15;
const MAX_VCEK_RESPONSE_BYTES: usize = 1024 * 1024;
const VCEK_CACHE_CAPACITY: u64 = 256;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VcekCacheKey {
    product: Product,
    chip_id: [u8; 64],
    reported_tcb_raw: u64,
}

#[derive(Clone)]
pub(super) struct KdsClient {
    http_client: reqwest::Client,
    base_url: String,
    vcek_cache: moka::future::Cache<VcekCacheKey, Vec<u8>>,
}

impl KdsClient {
    pub(super) fn new(base_url: impl Into<String>) -> Self {
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(KDS_TIMEOUT_SECS))
            .build()
            .expect("failed to build HTTP client for AMD KDS");
        let vcek_cache = moka::future::Cache::builder()
            .max_capacity(VCEK_CACHE_CAPACITY)
            .build();
        Self {
            http_client,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            vcek_cache,
        }
    }

    pub(super) async fn fetch_vcek(
        &self,
        header: &SnpReportHeader,
    ) -> Result<Vec<u8>, AttestationVerificationError> {
        let key = VcekCacheKey {
            product: header.product,
            chip_id: header.chip_id,
            reported_tcb_raw: header.reported_tcb_raw,
        };
        let url = vcek_url(&self.base_url, header)?;
        let client = self.http_client.clone();

        self.vcek_cache
            .try_get_with(key, async move {
                let resp = client
                    .get(&url)
                    .send()
                    .await
                    .map_err(|e| format!("AMD KDS request failed: {}", e.without_url()))?;
                if !resp.status().is_success() {
                    return Err(format!("AMD KDS returned HTTP {}", resp.status()));
                }
                let raw = read_capped_body(resp, MAX_VCEK_RESPONSE_BYTES).await?;
                let der =
                    cert_bytes_to_der(&raw).map_err(|e| format!("AMD KDS invalid cert: {e}"))?;
                // Validate parseable X.509 DER before caching so a malformed HTTP 200
                // never poisons the cache.
                snp::parse_cert(&der)
                    .map_err(|_| "AMD KDS returned malformed X.509 VCEK certificate".to_string())?;
                Ok(der)
            })
            .await
            .map_err(|e: Arc<String>| {
                AttestationVerificationError::SnpKdsUnavailable(e.as_ref().clone())
            })
    }
}

async fn read_capped_body(resp: reqwest::Response, max_bytes: usize) -> Result<Vec<u8>, String> {
    if resp
        .content_length()
        .is_some_and(|len| len > max_bytes as u64)
    {
        return Err("AMD KDS VCEK response exceeds size limit".into());
    }
    let mut bytes = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("AMD KDS body read failed: {}", e.without_url()))?;
        if chunk.len() > max_bytes.saturating_sub(bytes.len()) {
            return Err("AMD KDS VCEK response exceeds size limit".into());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

pub(super) fn vcek_url(
    base_url: &str,
    header: &SnpReportHeader,
) -> Result<String, AttestationVerificationError> {
    if !base_url.starts_with("https://") && !base_url.starts_with("http://") {
        return Err(AttestationVerificationError::SnpKdsUnavailable(
            "AMD KDS URL must start with http:// or https://".into(),
        ));
    }
    let tcb = header.reported_tcb;
    let chip = match header.product {
        Product::Turin => &header.chip_id[..8],
        Product::Milan | Product::Genoa => &header.chip_id[..],
    };
    let chip_hex = hex::encode(chip);
    let mut url = format!(
        "{base_url}/{}/{chip_hex}?blSPL={}&teeSPL={}&snpSPL={}&ucodeSPL={}",
        header.product.kds_name(),
        tcb.bootloader,
        tcb.tee,
        tcb.snp,
        tcb.microcode
    );
    if let Some(fmc) = tcb.fmc {
        url.push_str(&format!("&fmcSPL={fmc}"));
    }
    Ok(url)
}
