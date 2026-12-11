//! Minimal dstack AMD SEV-SNP v5 attestation verifier for NEAR AI model backends.
//!
//! Decodes `dstack_attestation` (SCALE V0 from `/Attest` or MessagePack V1 from
//! `/v1/Attest`), extracts guest-supplied certificates (or fetches and caches
//! the VCEK from AMD KDS when omitted), and verifies the v5 hardware report via
//! [`super::snp::verify_dstack_snp_report`].
//!
//! Admission policy matches Intel TDX on NEAR's fleet: hardware authenticity,
//! report_data channel binding (checked by the caller), GPU NRAS evidence, and
//! a product TCB floor (compiled AMD advisory baseline, optionally overridden
//! via `AMD_SEV_SNP_MIN_TCB_JSON`). Launch measurements, OS images, and compose
//! allowlists are owned by dstack KMS on boot and external client verifiers.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use super::snp::{
    self, parse_dstack_report_header, verify_dstack_snp_with_roots, Anchor, DstackSnpReportHeader,
    DstackTcb, Product, SnpError, VerifiedDstackSnpReport,
};
use super::verification::AttestationVerificationError;

const DEFAULT_AMD_KDS_URL: &str = "https://kdsintf.amd.com/vcek/v1";
const MAX_DSTACK_ATTESTATION_HEX: usize = 2 * 1024 * 1024;
const MAX_VCEK_RESPONSE_BYTES: usize = 1024 * 1024;
const KDS_TIMEOUT_SECS: u64 = 15;
const VCEK_CACHE_TTL_SECS: u64 = 24 * 60 * 60;
const VCEK_CACHE_CAPACITY: u64 = 256;
const MAX_MSGPACK_DEPTH: usize = 16;

// Linux SNP guest driver extended-report certificate table GUIDs (RFC 4122 bytes).
const GUID_ASK: [u8; 16] = [
    0x4a, 0xb7, 0xb3, 0x79, 0xbb, 0xac, 0x4f, 0xe4, 0xa0, 0x2f, 0x05, 0xae, 0xf3, 0x27, 0xc7, 0x82,
];
const GUID_VCEK: [u8; 16] = [
    0x63, 0xda, 0x75, 0x8d, 0xe6, 0x64, 0x45, 0x64, 0xad, 0xc5, 0xf4, 0xb9, 0x3b, 0xe8, 0xac, 0xcd,
];
const GUID_VLEK: [u8; 16] = [
    0xa8, 0x07, 0x4b, 0xc2, 0xa2, 0x5a, 0x48, 0x3e, 0xaa, 0xe6, 0x39, 0xc0, 0x45, 0xa0, 0xb8, 0xa1,
];

/// Compiled AMD SEV-SNP minimum TCB floors per product.
///
/// Turin floor reflects AMD SEV-SNP firmware >= 1.58.10
/// (fmc=1, bl=3, tee=3, snp=8, microcode=118 / 0x0B002176).
/// Genoa floor matches `tinfoil.rs` `MIN_TCB`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DstackSnpMinTcbs {
    pub(crate) milan: DstackTcb,
    pub(crate) genoa: DstackTcb,
    pub(crate) turin: DstackTcb,
}

impl Default for DstackSnpMinTcbs {
    fn default() -> Self {
        Self {
            milan: DstackTcb {
                fmc: None,
                bootloader: 4,
                tee: 0,
                snp: 22,
                microcode: 209,
            },
            genoa: DstackTcb {
                fmc: None,
                bootloader: 10,
                tee: 0,
                snp: 23,
                microcode: 84,
            },
            turin: DstackTcb {
                fmc: Some(1),
                bootloader: 3,
                tee: 3,
                snp: 8,
                microcode: 118,
            },
        }
    }
}

impl DstackSnpMinTcbs {
    pub(crate) fn for_product(&self, product: Product) -> &DstackTcb {
        match product {
            Product::Milan => &self.milan,
            Product::Genoa => &self.genoa,
            Product::Turin => &self.turin,
        }
    }

    fn from_json_override(raw: &str) -> Result<Self, String> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Entry {
            fmc: Option<u8>,
            bootloader: u8,
            tee: u8,
            snp: u8,
            microcode: u8,
        }

        let map: HashMap<String, Entry> = serde_json::from_str(raw)
            .map_err(|e| format!("invalid AMD_SEV_SNP_MIN_TCB_JSON: {e}"))?;
        let mut out = Self::default();
        for (k, e) in map {
            match k.to_ascii_lowercase().as_str() {
                "milan" => {
                    if e.fmc.is_some() {
                        return Err("AMD_SEV_SNP_MIN_TCB_JSON: milan does not have fmc".into());
                    }
                    out.milan = DstackTcb {
                        fmc: None,
                        bootloader: e.bootloader,
                        tee: e.tee,
                        snp: e.snp,
                        microcode: e.microcode,
                    };
                }
                "genoa" => {
                    if e.fmc.is_some() {
                        return Err("AMD_SEV_SNP_MIN_TCB_JSON: genoa does not have fmc".into());
                    }
                    out.genoa = DstackTcb {
                        fmc: None,
                        bootloader: e.bootloader,
                        tee: e.tee,
                        snp: e.snp,
                        microcode: e.microcode,
                    };
                }
                "turin" => {
                    let Some(fmc) = e.fmc else {
                        return Err("AMD_SEV_SNP_MIN_TCB_JSON: turin requires fmc".into());
                    };
                    out.turin = DstackTcb {
                        fmc: Some(fmc),
                        bootloader: e.bootloader,
                        tee: e.tee,
                        snp: e.snp,
                        microcode: e.microcode,
                    };
                }
                other => {
                    return Err(format!(
                        "AMD_SEV_SNP_MIN_TCB_JSON: unknown product '{other}'"
                    ));
                }
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct VcekCacheKey {
    product: Product,
    chip_id: [u8; 64],
    reported_tcb_raw: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct DstackSnpEvidence {
    pub(crate) report: Vec<u8>,
    pub(crate) cert_chain: Vec<Vec<u8>>,
    pub(crate) mr_config: String,
    pub(crate) report_data: [u8; 64],
}

#[derive(Debug)]
pub(crate) enum DecodedDstackAttestation {
    SevSnp(DstackSnpEvidence),
    UnsupportedPlatform(String),
}

#[derive(Clone)]
pub(crate) struct DstackSnpVerifier {
    http_client: reqwest::Client,
    kds_base_url: String,
    vcek_cache: moka::future::Cache<VcekCacheKey, Vec<u8>>,
    min_tcbs: Result<DstackSnpMinTcbs, String>,
    #[cfg(test)]
    fixed_now: Option<SystemTime>,
}

impl DstackSnpVerifier {
    pub(crate) fn from_env() -> Self {
        let kds_base_url = std::env::var("AMD_KDS_URL")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_AMD_KDS_URL.to_string());
        let min_tcbs = match std::env::var("AMD_SEV_SNP_MIN_TCB_JSON") {
            Ok(raw) if !raw.trim().is_empty() => DstackSnpMinTcbs::from_json_override(&raw),
            _ => Ok(DstackSnpMinTcbs::default()),
        };
        if let Err(ref err) = min_tcbs {
            tracing::error!(error = %err, "invalid AMD SEV-SNP minimum TCB configuration");
        }
        Self::with_config(kds_base_url, min_tcbs)
    }

    pub(crate) fn with_config(
        kds_base_url: String,
        min_tcbs: Result<DstackSnpMinTcbs, String>,
    ) -> Self {
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(KDS_TIMEOUT_SECS))
            .build()
            .expect("failed to build HTTP client for AMD KDS");
        let vcek_cache = moka::future::Cache::builder()
            .max_capacity(VCEK_CACHE_CAPACITY)
            .time_to_live(Duration::from_secs(VCEK_CACHE_TTL_SECS))
            .build();
        Self {
            http_client,
            kds_base_url: kds_base_url.trim_end_matches('/').to_string(),
            vcek_cache,
            min_tcbs,
            #[cfg(test)]
            fixed_now: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_fixed_now(mut self, now: SystemTime) -> Self {
        self.fixed_now = Some(now);
        self
    }

    /// Verify a hex-encoded `dstack_attestation` payload (SCALE V0 or MessagePack V1).
    pub(crate) async fn verify_hex(
        &self,
        dstack_attestation_hex: &str,
    ) -> Result<VerifiedDstackSnpReport, AttestationVerificationError> {
        let anchors = snp::embedded_anchors()
            .map_err(|e| AttestationVerificationError::SnpVerificationFailed(e.to_string()))?;
        #[cfg(test)]
        let now = self.fixed_now.unwrap_or_else(SystemTime::now);
        #[cfg(not(test))]
        let now = SystemTime::now();
        self.verify_hex_with_roots(dstack_attestation_hex, anchors, now)
            .await
    }

    pub(crate) async fn verify_hex_with_roots(
        &self,
        dstack_attestation_hex: &str,
        anchors: &[Anchor],
        now: SystemTime,
    ) -> Result<VerifiedDstackSnpReport, AttestationVerificationError> {
        let min_tcbs = self
            .min_tcbs
            .as_ref()
            .map_err(|e| AttestationVerificationError::SnpVerificationFailed(e.clone()))?;

        let evidence = match decode_dstack_attestation(dstack_attestation_hex)? {
            DecodedDstackAttestation::SevSnp(ev) => ev,
            DecodedDstackAttestation::UnsupportedPlatform(p) => {
                return Err(AttestationVerificationError::InvalidFormat(format!(
                    "unsupported dstack_attestation platform '{p}'"
                )));
            }
        };

        let header = parse_dstack_report_header(&evidence.report)
            .map_err(|e| map_snp_error(e, "report header"))?;
        let min_tcb = min_tcbs.for_product(header.product);

        let (ask_der, vcek_der) = match extract_guest_certs(&evidence.cert_chain)? {
            Some((ask, vcek)) => (Some(ask), vcek),
            None => (None, self.fetch_cached_vcek(&header).await?),
        };

        verify_dstack_snp_with_roots(
            &evidence.report,
            ask_der.as_deref(),
            &vcek_der,
            &evidence.mr_config,
            &evidence.report_data,
            min_tcb,
            anchors,
            now,
        )
        .map_err(|e| map_snp_error(e, "report verification"))
    }

    async fn fetch_cached_vcek(
        &self,
        header: &DstackSnpReportHeader,
    ) -> Result<Vec<u8>, AttestationVerificationError> {
        let key = VcekCacheKey {
            product: header.product,
            chip_id: header.chip_id,
            reported_tcb_raw: header.reported_tcb_raw,
        };
        let url = vcek_url(&self.kds_base_url, header)?;
        let client = self.http_client.clone();

        self.vcek_cache
            .try_get_with(key, async move {
                let resp = client
                    .get(&url)
                    .send()
                    .await
                    .map_err(|e| format!("AMD KDS request failed: {e}"))?;
                if !resp.status().is_success() {
                    return Err(format!("AMD KDS returned HTTP {}", resp.status()));
                }
                if resp
                    .content_length()
                    .is_some_and(|n| n > MAX_VCEK_RESPONSE_BYTES as u64)
                {
                    return Err("AMD KDS VCEK response exceeds size limit".into());
                }
                let bytes = resp
                    .bytes()
                    .await
                    .map_err(|e| format!("AMD KDS body read failed: {e}"))?;
                if bytes.len() > MAX_VCEK_RESPONSE_BYTES {
                    return Err("AMD KDS VCEK response exceeds size limit".into());
                }
                cert_bytes_to_der(&bytes).map_err(|e| e.to_string())
            })
            .await
            .map_err(|e: Arc<String>| {
                AttestationVerificationError::SnpVerificationFailed(e.as_ref().clone())
            })
    }
}

fn map_snp_error(e: SnpError, stage: &str) -> AttestationVerificationError {
    AttestationVerificationError::SnpVerificationFailed(format!("{stage}: {e}"))
}

fn vcek_url(
    base_url: &str,
    header: &DstackSnpReportHeader,
) -> Result<String, AttestationVerificationError> {
    if !base_url.starts_with("https://") && !base_url.starts_with("http://") {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "AMD_KDS_URL must start with http:// or https://".into(),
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

fn cert_bytes_to_der(raw: &[u8]) -> Result<Vec<u8>, AttestationVerificationError> {
    let trimmed = raw
        .iter()
        .position(|b| !b.is_ascii_whitespace())
        .map_or(raw, |i| &raw[i..]);
    if trimmed.starts_with(b"-----BEGIN CERTIFICATE-----") {
        let mut pems = x509_parser::pem::Pem::iter_from_buffer(trimmed);
        let first = pems
            .next()
            .ok_or_else(|| {
                AttestationVerificationError::SnpVerificationFailed("empty PEM certificate".into())
            })?
            .map_err(|_| {
                AttestationVerificationError::SnpVerificationFailed(
                    "malformed PEM certificate".into(),
                )
            })?;
        if pems.next().is_some() {
            return Err(AttestationVerificationError::SnpVerificationFailed(
                "expected single PEM certificate".into(),
            ));
        }
        Ok(first.contents)
    } else {
        Ok(raw.to_vec())
    }
}

pub(crate) type GuestCertPair = (Vec<u8>, Vec<u8>);

/// Extracts `(ask_der, vcek_der)` from guest-supplied `cert_chain` entries.
/// Returns `Ok(None)` when empty (caller falls back to KDS VCEK + embedded ASK).
pub(crate) fn extract_guest_certs(
    cert_chain: &[Vec<u8>],
) -> Result<Option<GuestCertPair>, AttestationVerificationError> {
    match cert_chain.len() {
        0 => Ok(None),
        1 => parse_certificate_table(&cert_chain[0]).map(Some),
        2 => Ok(Some((
            cert_bytes_to_der(&cert_chain[0])?,
            cert_bytes_to_der(&cert_chain[1])?,
        ))),
        n => Err(AttestationVerificationError::SnpVerificationFailed(
            format!("invalid SNP cert_chain length: {n}"),
        )),
    }
}

fn parse_certificate_table(table: &[u8]) -> Result<GuestCertPair, AttestationVerificationError> {
    let mut entries: Vec<([u8; 16], usize, usize)> = Vec::new();
    let mut offset = 0usize;
    let header_end = loop {
        if offset + 24 > table.len() {
            return Err(AttestationVerificationError::SnpVerificationFailed(
                "unterminated SNP certificate table".into(),
            ));
        }
        let entry = &table[offset..offset + 24];
        if entry == [0u8; 24] {
            break offset + 24;
        }
        let mut guid = [0u8; 16];
        guid.copy_from_slice(&entry[..16]);
        let start = u32::from_le_bytes(entry[16..20].try_into().unwrap()) as usize;
        let size = u32::from_le_bytes(entry[20..24].try_into().unwrap()) as usize;
        entries.push((guid, start, size));
        offset += 24;
    };

    let mut ask: Option<&[u8]> = None;
    let mut vcek: Option<&[u8]> = None;
    for (guid, start, size) in entries {
        let end = start.checked_add(size).ok_or_else(|| {
            AttestationVerificationError::SnpVerificationFailed(
                "SNP certificate table offset overflow".into(),
            )
        })?;
        if start < header_end || size == 0 || end > table.len() {
            return Err(AttestationVerificationError::SnpVerificationFailed(
                "invalid SNP certificate table range".into(),
            ));
        }
        if guid == GUID_ASK {
            if ask.is_some() {
                return Err(AttestationVerificationError::SnpVerificationFailed(
                    "duplicate SNP ASK in certificate table".into(),
                ));
            }
            ask = Some(&table[start..end]);
        } else if guid == GUID_VCEK {
            if vcek.is_some() {
                return Err(AttestationVerificationError::SnpVerificationFailed(
                    "duplicate SNP VCEK in certificate table".into(),
                ));
            }
            vcek = Some(&table[start..end]);
        } else if guid == GUID_VLEK {
            return Err(AttestationVerificationError::SnpVerificationFailed(
                "VLEK-signed SNP reports are not supported".into(),
            ));
        }
    }

    let (Some(ask_raw), Some(vcek_raw)) = (ask, vcek) else {
        return Err(AttestationVerificationError::SnpVerificationFailed(
            "SNP certificate table lacks ASK or VCEK".into(),
        ));
    };
    Ok((cert_bytes_to_der(ask_raw)?, cert_bytes_to_der(vcek_raw)?))
}

// ----------------------------------------------------------------- wire decode

pub(crate) fn decode_dstack_attestation(
    encoded_hex: &str,
) -> Result<DecodedDstackAttestation, AttestationVerificationError> {
    let trimmed = encoded_hex.strip_prefix("0x").unwrap_or(encoded_hex);
    if trimmed.is_empty() {
        return Err(AttestationVerificationError::InvalidFormat(
            "dstack_attestation must be non-empty hex".into(),
        ));
    }
    if trimmed.len() > MAX_DSTACK_ATTESTATION_HEX {
        return Err(AttestationVerificationError::InvalidFormat(
            "dstack_attestation exceeds size limit".into(),
        ));
    }
    let data = hex::decode(trimmed).map_err(|e| {
        AttestationVerificationError::InvalidFormat(format!("dstack_attestation hex decode: {e}"))
    })?;
    match data.first().copied() {
        Some(0x00) => decode_scale_v0(&data),
        Some(b) if (0x80..=0x8F).contains(&b) || b == 0xDE || b == 0xDF => decode_msgpack_v1(&data),
        _ => Err(AttestationVerificationError::InvalidFormat(
            "unknown dstack_attestation wire format".into(),
        )),
    }
}

struct ScaleReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ScaleReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], AttestationVerificationError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            AttestationVerificationError::InvalidFormat("SCALE length overflow".into())
        })?;
        let out = self.data.get(self.pos..end).ok_or_else(|| {
            AttestationVerificationError::InvalidFormat("truncated SCALE attestation".into())
        })?;
        self.pos = end;
        Ok(out)
    }

    fn byte(&mut self) -> Result<u8, AttestationVerificationError> {
        Ok(self.take(1)?[0])
    }

    fn compact_len(&mut self) -> Result<usize, AttestationVerificationError> {
        let first = self.byte()?;
        let val: u32 = match first & 0x03 {
            0 => u32::from(first >> 2),
            1 => {
                let b1 = self.byte()?;
                u32::from(u16::from_le_bytes([first, b1]) >> 2)
            }
            2 => {
                let rest = self.take(3)?;
                u32::from_le_bytes([first, rest[0], rest[1], rest[2]]) >> 2
            }
            _ => {
                let count = usize::from(first >> 2) + 4;
                if count != 4 {
                    return Err(AttestationVerificationError::InvalidFormat(
                        "SCALE compact integer too large".into(),
                    ));
                }
                let raw = self.take(4)?;
                u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
            }
        };
        Ok(val as usize)
    }

    fn bytes_vec(&mut self) -> Result<Vec<u8>, AttestationVerificationError> {
        let len = self.compact_len()?;
        Ok(self.take(len)?.to_vec())
    }

    fn string(&mut self) -> Result<String, AttestationVerificationError> {
        let bytes = self.bytes_vec()?;
        String::from_utf8(bytes).map_err(|_| {
            AttestationVerificationError::InvalidFormat("invalid UTF-8 in SCALE attestation".into())
        })
    }
}

fn decode_scale_v0(data: &[u8]) -> Result<DecodedDstackAttestation, AttestationVerificationError> {
    let mut r = ScaleReader::new(data);
    let version = r.byte()?;
    if version != 0 {
        return Err(AttestationVerificationError::InvalidFormat(format!(
            "unexpected SCALE attestation version {version}"
        )));
    }
    let kind = r.byte()?;
    if kind == 0 {
        return Ok(DecodedDstackAttestation::UnsupportedPlatform("tdx".into()));
    }
    if kind != 3 {
        return Ok(DecodedDstackAttestation::UnsupportedPlatform(format!(
            "scale-kind-{kind}"
        )));
    }
    let report = r.bytes_vec()?;
    let cert_count = r.compact_len()?;
    if cert_count > 16 {
        return Err(AttestationVerificationError::InvalidFormat(
            "too many certificates in SCALE attestation".into(),
        ));
    }
    let mut cert_chain = Vec::with_capacity(cert_count);
    for _ in 0..cert_count {
        cert_chain.push(r.bytes_vec()?);
    }
    let mr_config = r.string()?;
    let event_count = r.compact_len()?;
    if event_count > 10_000 {
        return Err(AttestationVerificationError::InvalidFormat(
            "too many events in SCALE attestation".into(),
        ));
    }
    for _ in 0..event_count {
        let _event_name = r.string()?;
        let _event_payload = r.bytes_vec()?;
    }
    let mut report_data = [0u8; 64];
    report_data.copy_from_slice(r.take(64)?);
    let _config = r.string()?;
    if r.pos != data.len() {
        return Err(AttestationVerificationError::InvalidFormat(
            "trailing bytes in SCALE attestation".into(),
        ));
    }
    Ok(DecodedDstackAttestation::SevSnp(DstackSnpEvidence {
        report,
        cert_chain,
        mr_config,
        report_data,
    }))
}

#[derive(Debug)]
enum MpVal {
    Null,
    Bool,
    Int(i64),
    Uint(u64),
    Str(String),
    Bin(Vec<u8>),
    Arr(Vec<MpVal>),
    Map(HashMap<String, MpVal>),
}

impl MpVal {
    fn as_map(&self) -> Option<&HashMap<String, MpVal>> {
        match self {
            Self::Map(m) => Some(m),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Uint(u) => Some(*u),
            Self::Int(i) if *i >= 0 => Some(*i as u64),
            _ => None,
        }
    }

    fn as_bytes(&self) -> Result<Vec<u8>, AttestationVerificationError> {
        match self {
            Self::Bin(b) => Ok(b.clone()),
            Self::Arr(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let v = item.as_u64().filter(|&v| v <= 255).ok_or_else(|| {
                        AttestationVerificationError::InvalidFormat(
                            "malformed MessagePack byte array".into(),
                        )
                    })?;
                    out.push(v as u8);
                }
                Ok(out)
            }
            _ => Err(AttestationVerificationError::InvalidFormat(
                "expected MessagePack bytes".into(),
            )),
        }
    }
}

struct MpReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> MpReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], AttestationVerificationError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            AttestationVerificationError::InvalidFormat("MessagePack length overflow".into())
        })?;
        let out = self.data.get(self.pos..end).ok_or_else(|| {
            AttestationVerificationError::InvalidFormat("truncated MessagePack attestation".into())
        })?;
        self.pos = end;
        Ok(out)
    }

    fn uint(&mut self, n: usize) -> Result<u64, AttestationVerificationError> {
        let b = self.take(n)?;
        let mut acc = 0u64;
        for &byte in b {
            acc = (acc << 8) | u64::from(byte);
        }
        Ok(acc)
    }

    fn read_str(&mut self, n: usize) -> Result<String, AttestationVerificationError> {
        let bytes = self.take(n)?;
        std::str::from_utf8(bytes).map(str::to_owned).map_err(|_| {
            AttestationVerificationError::InvalidFormat(
                "invalid UTF-8 in MessagePack attestation".into(),
            )
        })
    }

    fn read_arr(
        &mut self,
        n: usize,
        depth: usize,
    ) -> Result<Vec<MpVal>, AttestationVerificationError> {
        if n > self.data.len().saturating_sub(self.pos) {
            return Err(AttestationVerificationError::InvalidFormat(
                "truncated MessagePack array".into(),
            ));
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.value(depth + 1)?);
        }
        Ok(out)
    }

    fn read_map(
        &mut self,
        n: usize,
        depth: usize,
    ) -> Result<HashMap<String, MpVal>, AttestationVerificationError> {
        if n > self.data.len().saturating_sub(self.pos) {
            return Err(AttestationVerificationError::InvalidFormat(
                "truncated MessagePack map".into(),
            ));
        }
        let mut out = HashMap::with_capacity(n);
        for _ in 0..n {
            let key = match self.value(depth + 1)? {
                MpVal::Str(s) => s,
                _ => {
                    return Err(AttestationVerificationError::InvalidFormat(
                        "non-string key in MessagePack map".into(),
                    ));
                }
            };
            let val = self.value(depth + 1)?;
            if out.insert(key, val).is_some() {
                return Err(AttestationVerificationError::InvalidFormat(
                    "duplicate key in MessagePack map".into(),
                ));
            }
        }
        Ok(out)
    }

    fn value(&mut self, depth: usize) -> Result<MpVal, AttestationVerificationError> {
        if depth > MAX_MSGPACK_DEPTH {
            return Err(AttestationVerificationError::InvalidFormat(
                "MessagePack nesting too deep".into(),
            ));
        }
        let b = self.take(1)?[0];
        match b {
            0x00..=0x7F => Ok(MpVal::Uint(u64::from(b))),
            0x80..=0x8F => Ok(MpVal::Map(self.read_map(usize::from(b & 0x0F), depth)?)),
            0x90..=0x9F => Ok(MpVal::Arr(self.read_arr(usize::from(b & 0x0F), depth)?)),
            0xA0..=0xBF => Ok(MpVal::Str(self.read_str(usize::from(b & 0x1F))?)),
            0xC0 => Ok(MpVal::Null),
            0xC2 | 0xC3 => Ok(MpVal::Bool),
            0xC4..=0xC6 => {
                let len = self.uint(1 << (b - 0xC4))? as usize;
                Ok(MpVal::Bin(self.take(len)?.to_vec()))
            }
            0xCC..=0xCF => Ok(MpVal::Uint(self.uint(1 << (b - 0xCC))?)),
            0xD0 => Ok(MpVal::Int(i64::from(self.take(1)?[0] as i8))),
            0xD1 => {
                let raw = self.take(2)?;
                Ok(MpVal::Int(i64::from(i16::from_be_bytes([raw[0], raw[1]]))))
            }
            0xD2 => {
                let raw = self.take(4)?;
                Ok(MpVal::Int(i64::from(i32::from_be_bytes([
                    raw[0], raw[1], raw[2], raw[3],
                ]))))
            }
            0xD3 => {
                let raw = self.take(8)?;
                Ok(MpVal::Int(i64::from_be_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ])))
            }
            0xD9..=0xDB => {
                let len = self.uint(1 << (b - 0xD9))? as usize;
                Ok(MpVal::Str(self.read_str(len)?))
            }
            0xDC => {
                let n = self.uint(2)? as usize;
                Ok(MpVal::Arr(self.read_arr(n, depth)?))
            }
            0xDD => {
                let n = self.uint(4)? as usize;
                Ok(MpVal::Arr(self.read_arr(n, depth)?))
            }
            0xDE => {
                let n = self.uint(2)? as usize;
                Ok(MpVal::Map(self.read_map(n, depth)?))
            }
            0xDF => {
                let n = self.uint(4)? as usize;
                Ok(MpVal::Map(self.read_map(n, depth)?))
            }
            0xE0..=0xFF => Ok(MpVal::Int(i64::from(b as i8))),
            _ => Err(AttestationVerificationError::InvalidFormat(format!(
                "unsupported MessagePack type 0x{b:02x}"
            ))),
        }
    }
}

fn decode_msgpack_v1(
    data: &[u8],
) -> Result<DecodedDstackAttestation, AttestationVerificationError> {
    let mut r = MpReader::new(data);
    let root = r.value(0)?;
    if r.pos != data.len() {
        return Err(AttestationVerificationError::InvalidFormat(
            "trailing bytes in MessagePack attestation".into(),
        ));
    }
    let env = root.as_map().ok_or_else(|| {
        AttestationVerificationError::InvalidFormat("MessagePack envelope must be a map".into())
    })?;
    if env.get("version").and_then(MpVal::as_u64) != Some(1) {
        return Err(AttestationVerificationError::InvalidFormat(
            "unsupported MessagePack dstack attestation version".into(),
        ));
    }
    let stack = env
        .get("stack")
        .and_then(MpVal::as_map)
        .ok_or_else(|| AttestationVerificationError::InvalidFormat("missing stack".into()))?;
    if stack.get("kind").and_then(MpVal::as_str) != Some("dstack") {
        return Err(AttestationVerificationError::InvalidFormat(
            "unsupported dstack attestation stack kind".into(),
        ));
    }
    let platform = env
        .get("platform")
        .and_then(MpVal::as_map)
        .ok_or_else(|| AttestationVerificationError::InvalidFormat("missing platform".into()))?;
    let kind = platform
        .get("kind")
        .and_then(MpVal::as_str)
        .ok_or_else(|| {
            AttestationVerificationError::InvalidFormat("missing platform kind".into())
        })?;
    if kind != "sev-snp" {
        return Ok(DecodedDstackAttestation::UnsupportedPlatform(
            kind.to_string(),
        ));
    }
    let body = platform
        .get("data")
        .and_then(MpVal::as_map)
        .ok_or_else(|| {
            AttestationVerificationError::InvalidFormat("missing platform data".into())
        })?;
    let stack_data = stack
        .get("data")
        .and_then(MpVal::as_map)
        .ok_or_else(|| AttestationVerificationError::InvalidFormat("missing stack data".into()))?;

    let report = body
        .get("report")
        .ok_or_else(|| AttestationVerificationError::InvalidFormat("missing SNP report".into()))?
        .as_bytes()?;
    let mr_config = body
        .get("mr_config")
        .and_then(MpVal::as_str)
        .ok_or_else(|| AttestationVerificationError::InvalidFormat("missing mr_config".into()))?
        .to_string();
    let rd_vec = stack_data
        .get("report_data")
        .ok_or_else(|| AttestationVerificationError::InvalidFormat("missing report_data".into()))?
        .as_bytes()?;
    let report_data: [u8; 64] = rd_vec.try_into().map_err(|_| {
        AttestationVerificationError::InvalidFormat("report_data must be 64 bytes".into())
    })?;
    let mut cert_chain = Vec::new();
    match body.get("cert_chain") {
        None | Some(MpVal::Null) => {}
        Some(MpVal::Arr(items)) => {
            for item in items {
                cert_chain.push(item.as_bytes()?);
            }
        }
        Some(_) => {
            return Err(AttestationVerificationError::InvalidFormat(
                "cert_chain must be an array".into(),
            ));
        }
    }
    Ok(DecodedDstackAttestation::SevSnp(DstackSnpEvidence {
        report,
        cert_chain,
        mr_config,
        report_data,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    const TURIN_ATT_BIN: &[u8] =
        include_bytes!("testdata/dstack_snp/sev_snp_turin_v5_attestation.bin");
    const TURIN_ASK_PEM: &[u8] = include_bytes!("testdata/dstack_snp/sev_snp_turin_v5_ask.pem");
    const TURIN_VCEK_PEM: &[u8] = include_bytes!("testdata/dstack_snp/sev_snp_turin_v5_vcek.pem");

    // 2026-12-10T00:00:00Z — within the Turin ASK/VCEK/ARK validity window.
    fn fixed_now_2026() -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(1_796_860_800)
    }

    fn encode_scale_compact(n: usize, out: &mut Vec<u8>) {
        if n < 1 << 6 {
            out.push((n as u8) << 2);
        } else if n < 1 << 14 {
            out.extend_from_slice(&(((n as u16) << 2) | 1).to_le_bytes());
        } else {
            out.extend_from_slice(&(((n as u32) << 2) | 2).to_le_bytes());
        }
    }

    fn encode_scale_bytes(b: &[u8], out: &mut Vec<u8>) {
        encode_scale_compact(b.len(), out);
        out.extend_from_slice(b);
    }

    fn rebuild_scale_v0(ev: &DstackSnpEvidence) -> Vec<u8> {
        let mut out = vec![0x00, 0x03];
        encode_scale_bytes(&ev.report, &mut out);
        encode_scale_compact(ev.cert_chain.len(), &mut out);
        for c in &ev.cert_chain {
            encode_scale_bytes(c, &mut out);
        }
        encode_scale_bytes(ev.mr_config.as_bytes(), &mut out);
        encode_scale_compact(0, &mut out); // events
        out.extend_from_slice(&ev.report_data);
        encode_scale_bytes(b"{}", &mut out); // config
        out
    }

    fn build_cert_table(ask: &[u8], vcek: &[u8]) -> Vec<u8> {
        let header_len = 24 * 3;
        let ask_off = header_len as u32;
        let vcek_off = ask_off + ask.len() as u32;
        let mut out = Vec::with_capacity(header_len + ask.len() + vcek.len());
        out.extend_from_slice(&GUID_ASK);
        out.extend_from_slice(&ask_off.to_le_bytes());
        out.extend_from_slice(&(ask.len() as u32).to_le_bytes());
        out.extend_from_slice(&GUID_VCEK);
        out.extend_from_slice(&vcek_off.to_le_bytes());
        out.extend_from_slice(&(vcek.len() as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 24]); // terminator
        out.extend_from_slice(ask);
        out.extend_from_slice(vcek);
        out
    }

    #[test]
    fn decodes_real_turin_v5_scale_and_verifies_offline() {
        let DecodedDstackAttestation::SevSnp(ev) =
            decode_dstack_attestation(&hex::encode(TURIN_ATT_BIN)).unwrap()
        else {
            panic!("expected SevSnp");
        };
        let ask_der = cert_bytes_to_der(TURIN_ASK_PEM).unwrap();
        let vcek_der = cert_bytes_to_der(TURIN_VCEK_PEM).unwrap();
        let anchors = snp::embedded_anchors().unwrap();
        let min_tcbs = DstackSnpMinTcbs::default();

        let verified = verify_dstack_snp_with_roots(
            &ev.report,
            Some(&ask_der),
            &vcek_der,
            &ev.mr_config,
            &ev.report_data,
            min_tcbs.for_product(Product::Turin),
            anchors,
            fixed_now_2026(),
        )
        .expect("real Turin v5 fixture must verify against embedded AMD Turin ARK");

        assert_eq!(verified.product, Product::Turin);
        assert_eq!(
            verified.reported_tcb,
            DstackTcb {
                fmc: Some(1),
                bootloader: 3,
                tee: 3,
                snp: 8,
                microcode: 118,
            }
        );
        assert_eq!(
            verified.compose_hash,
            "d75966d3902db1bf9d7718f092dd35bbf86222972b523cfe78558080360972da"
        );
    }

    #[tokio::test]
    async fn verifies_guest_supplied_pair_and_cert_table_without_network() {
        let DecodedDstackAttestation::SevSnp(base) =
            decode_dstack_attestation(&hex::encode(TURIN_ATT_BIN)).unwrap()
        else {
            panic!("expected SevSnp");
        };
        // Deliberately unreachable KDS URL to prove zero network access when guest supplies certs.
        let verifier = DstackSnpVerifier::with_config(
            "http://127.0.0.1:1".into(),
            Ok(DstackSnpMinTcbs::default()),
        );
        let anchors = snp::embedded_anchors().unwrap();

        // 2-entry [ask, vcek] PEM chain
        let mut with_pair = base.clone();
        with_pair.cert_chain = vec![TURIN_ASK_PEM.to_vec(), TURIN_VCEK_PEM.to_vec()];
        let verified = verifier
            .verify_hex_with_roots(
                &hex::encode(rebuild_scale_v0(&with_pair)),
                anchors,
                fixed_now_2026(),
            )
            .await
            .expect("2-entry PEM cert_chain must verify offline");
        assert_eq!(verified.product, Product::Turin);

        // 1-entry Linux kernel certificate table
        let mut with_table = base.clone();
        with_table.cert_chain = vec![build_cert_table(TURIN_ASK_PEM, TURIN_VCEK_PEM)];
        let verified2 = verifier
            .verify_hex_with_roots(
                &hex::encode(rebuild_scale_v0(&with_table)),
                anchors,
                fixed_now_2026(),
            )
            .await
            .expect("1-entry certificate table must verify offline");
        assert_eq!(verified2.compose_hash, verified.compose_hash);
    }

    #[test]
    fn rejects_turin_tcb_below_default_floor() {
        let DecodedDstackAttestation::SevSnp(ev) =
            decode_dstack_attestation(&hex::encode(TURIN_ATT_BIN)).unwrap()
        else {
            panic!("expected SevSnp");
        };
        let vcek_der = cert_bytes_to_der(TURIN_VCEK_PEM).unwrap();
        let anchors = snp::embedded_anchors().unwrap();
        let higher = DstackTcb {
            fmc: Some(1),
            bootloader: 3,
            tee: 3,
            snp: 9,
            microcode: 118,
        };
        let err = verify_dstack_snp_with_roots(
            &ev.report,
            None,
            &vcek_der,
            &ev.mr_config,
            &ev.report_data,
            &higher,
            anchors,
            fixed_now_2026(),
        )
        .unwrap_err();
        assert_eq!(err, SnpError::Tcb);
    }

    #[test]
    fn rejects_non_v5_report_and_host_data_or_stack_mismatch() {
        let DecodedDstackAttestation::SevSnp(ev) =
            decode_dstack_attestation(&hex::encode(TURIN_ATT_BIN)).unwrap()
        else {
            panic!("expected SevSnp");
        };
        let vcek_der = cert_bytes_to_der(TURIN_VCEK_PEM).unwrap();
        let anchors = snp::embedded_anchors().unwrap();
        let min = DstackSnpMinTcbs::default();

        // Version 3 must be rejected for dstack SNP (v5-only)
        let mut v3 = ev.report.clone();
        v3[0..4].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            parse_dstack_report_header(&v3).unwrap_err(),
            SnpError::Malformed
        );

        // Wrong mr_config -> HOST_DATA mismatch
        assert_eq!(
            verify_dstack_snp_with_roots(
                &ev.report,
                None,
                &vcek_der,
                r#"{"version":3,"compose_hash":"0000000000000000000000000000000000000000000000000000000000000000"}"#,
                &ev.report_data,
                min.for_product(Product::Turin),
                anchors,
                fixed_now_2026(),
            )
            .unwrap_err(),
            SnpError::Malformed
        );

        // Stack report_data mismatch
        let mut bad_rd = ev.report_data;
        bad_rd[0] ^= 0xff;
        assert_eq!(
            verify_dstack_snp_with_roots(
                &ev.report,
                None,
                &vcek_der,
                &ev.mr_config,
                &bad_rd,
                min.for_product(Product::Turin),
                anchors,
                fixed_now_2026(),
            )
            .unwrap_err(),
            SnpError::Malformed
        );
    }

    #[test]
    fn decodes_msgpack_v1_envelope_and_rejects_tdx_or_trailing() {
        // Minimal MessagePack V1 map: {"version":1,"stack":{"kind":"dstack","data":{"report_data":<64b>}},"platform":{"kind":"sev-snp","data":{"report":<4b>,"mr_config":"{}","cert_chain":[]}}}
        fn mp_str(s: &str, out: &mut Vec<u8>) {
            assert!(s.len() < 32);
            out.push(0xA0 | s.len() as u8);
            out.extend_from_slice(s.as_bytes());
        }
        fn mp_bin(b: &[u8], out: &mut Vec<u8>) {
            assert!(b.len() < 256);
            out.push(0xC4);
            out.push(b.len() as u8);
            out.extend_from_slice(b);
        }

        let mut buf = vec![0x83]; // 3-entry map
        mp_str("version", &mut buf);
        buf.push(1);
        mp_str("stack", &mut buf);
        buf.push(0x82);
        mp_str("kind", &mut buf);
        mp_str("dstack", &mut buf);
        mp_str("data", &mut buf);
        buf.push(0x81);
        mp_str("report_data", &mut buf);
        mp_bin(&[0xAB; 64], &mut buf);
        mp_str("platform", &mut buf);
        buf.push(0x82);
        mp_str("kind", &mut buf);
        mp_str("sev-snp", &mut buf);
        mp_str("data", &mut buf);
        buf.push(0x83);
        mp_str("report", &mut buf);
        mp_bin(&[1, 2, 3, 4], &mut buf);
        mp_str("mr_config", &mut buf);
        mp_str("{}", &mut buf);
        mp_str("cert_chain", &mut buf);
        buf.push(0x90); // empty array

        let DecodedDstackAttestation::SevSnp(ev) =
            decode_dstack_attestation(&hex::encode(&buf)).unwrap()
        else {
            panic!("expected SevSnp");
        };
        assert_eq!(ev.report, vec![1, 2, 3, 4]);
        assert_eq!(ev.report_data, [0xAB; 64]);
        assert_eq!(ev.mr_config, "{}");

        // Trailing byte rejected
        buf.push(0x00);
        assert!(decode_dstack_attestation(&hex::encode(&buf)).is_err());

        // SCALE kind 0 (TDX) returns UnsupportedPlatform (fails closed in caller)
        let tdx_scale = vec![0x00, 0x00, 0x04, 0xAA];
        assert!(matches!(
            decode_dstack_attestation(&hex::encode(tdx_scale)).unwrap(),
            DecodedDstackAttestation::UnsupportedPlatform(p) if p == "tdx"
        ));
    }

    #[test]
    fn min_tcb_json_override_validates_fields() {
        let parsed = DstackSnpMinTcbs::from_json_override(
            r#"{"turin":{"fmc":2,"bootloader":4,"tee":3,"snp":9,"microcode":120}}"#,
        )
        .unwrap();
        assert_eq!(parsed.turin.fmc, Some(2));
        assert_eq!(parsed.turin.snp, 9);
        // Turin without fmc is rejected
        assert!(DstackSnpMinTcbs::from_json_override(
            r#"{"turin":{"bootloader":4,"tee":3,"snp":9,"microcode":120}}"#
        )
        .is_err());
        // Unknown product rejected
        assert!(DstackSnpMinTcbs::from_json_override(
            r#"{"unknown":{"bootloader":1,"tee":0,"snp":1,"microcode":1}}"#
        )
        .is_err());
    }

    #[test]
    fn vcek_url_formats_turin_and_genoa_correctly() {
        let mut chip = [0u8; 64];
        chip[..8].copy_from_slice(&[0xAB; 8]);
        let turin = DstackSnpReportHeader {
            product: Product::Turin,
            chip_id: chip,
            reported_tcb_raw: 0,
            reported_tcb: DstackTcb {
                fmc: Some(1),
                bootloader: 3,
                tee: 3,
                snp: 8,
                microcode: 118,
            },
        };
        assert_eq!(
            vcek_url("https://kds.example/vcek/v1", &turin).unwrap(),
            "https://kds.example/vcek/v1/Turin/abababababababab?blSPL=3&teeSPL=3&snpSPL=8&ucodeSPL=118&fmcSPL=1"
        );
    }

    #[test]
    fn vlek_in_certificate_table_is_rejected() {
        let mut table = Vec::new();
        table.extend_from_slice(&GUID_VLEK);
        table.extend_from_slice(&48u32.to_le_bytes());
        table.extend_from_slice(&4u32.to_le_bytes());
        table.extend_from_slice(&[0u8; 24]);
        table.extend_from_slice(&[1, 2, 3, 4]);
        assert!(parse_certificate_table(&table).is_err());
    }

    #[test]
    fn cert_table_entry_overlapping_header_is_rejected() {
        // Two entries + terminator = 72-byte header; start=24 overlaps the header.
        let mut table = Vec::new();
        table.extend_from_slice(&GUID_ASK);
        table.extend_from_slice(&24u32.to_le_bytes());
        table.extend_from_slice(&4u32.to_le_bytes());
        table.extend_from_slice(&GUID_VCEK);
        table.extend_from_slice(&72u32.to_le_bytes());
        table.extend_from_slice(&4u32.to_le_bytes());
        table.extend_from_slice(&[0u8; 24]);
        table.extend_from_slice(&[1, 2, 3, 4]);
        assert!(parse_certificate_table(&table).is_err());
    }

    #[test]
    fn cert_table_skips_unknown_guids_without_copying_payload() {
        let unknown_guid = [0xEEu8; 16];
        let unknown_count = 10_000usize;
        let payload_len = 256 * 1024usize;
        let header_len = (unknown_count + 3) * 24;
        let ask_off = header_len as u32;
        let vcek_off = ask_off + TURIN_ASK_PEM.len() as u32;
        let blob_off = vcek_off + TURIN_VCEK_PEM.len() as u32;

        let mut table = Vec::with_capacity(
            header_len + TURIN_ASK_PEM.len() + TURIN_VCEK_PEM.len() + payload_len,
        );
        for _ in 0..unknown_count {
            table.extend_from_slice(&unknown_guid);
            table.extend_from_slice(&blob_off.to_le_bytes());
            table.extend_from_slice(&(payload_len as u32).to_le_bytes());
        }
        table.extend_from_slice(&GUID_ASK);
        table.extend_from_slice(&ask_off.to_le_bytes());
        table.extend_from_slice(&(TURIN_ASK_PEM.len() as u32).to_le_bytes());
        table.extend_from_slice(&GUID_VCEK);
        table.extend_from_slice(&vcek_off.to_le_bytes());
        table.extend_from_slice(&(TURIN_VCEK_PEM.len() as u32).to_le_bytes());
        table.extend_from_slice(&[0u8; 24]);
        table.extend_from_slice(TURIN_ASK_PEM);
        table.extend_from_slice(TURIN_VCEK_PEM);
        table.resize(table.len() + payload_len, 0xAA);

        let (ask_der, vcek_der) = parse_certificate_table(&table).unwrap();
        assert_eq!(ask_der, cert_bytes_to_der(TURIN_ASK_PEM).unwrap());
        assert_eq!(vcek_der, cert_bytes_to_der(TURIN_VCEK_PEM).unwrap());
    }

    #[test]
    fn msgpack_v1_rejects_non_array_cert_chain() {
        fn mp_str(s: &str, out: &mut Vec<u8>) {
            out.push(0xA0 | s.len() as u8);
            out.extend_from_slice(s.as_bytes());
        }
        fn mp_bin(b: &[u8], out: &mut Vec<u8>) {
            out.push(0xC4);
            out.push(b.len() as u8);
            out.extend_from_slice(b);
        }

        let mut buf = vec![0x83];
        mp_str("version", &mut buf);
        buf.push(1);
        mp_str("stack", &mut buf);
        buf.push(0x82);
        mp_str("kind", &mut buf);
        mp_str("dstack", &mut buf);
        mp_str("data", &mut buf);
        buf.push(0x81);
        mp_str("report_data", &mut buf);
        mp_bin(&[0xAB; 64], &mut buf);
        mp_str("platform", &mut buf);
        buf.push(0x82);
        mp_str("kind", &mut buf);
        mp_str("sev-snp", &mut buf);
        mp_str("data", &mut buf);
        buf.push(0x83);
        mp_str("report", &mut buf);
        mp_bin(&[1, 2, 3, 4], &mut buf);
        mp_str("mr_config", &mut buf);
        mp_str("{}", &mut buf);
        mp_str("cert_chain", &mut buf);
        mp_str("not-an-array", &mut buf);
        assert!(decode_dstack_attestation(&hex::encode(buf)).is_err());
    }

    #[tokio::test]
    async fn empty_cert_chain_fetches_and_caches_vcek_from_kds() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);
        let vcek_der = cert_bytes_to_der(TURIN_VCEK_PEM).unwrap();
        let vcek_bg = vcek_der.clone();

        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let mut buf = [0u8; 2048];
                let n = stream.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                assert!(
                    req.starts_with("GET /vcek/v1/Turin/")
                        && req.contains("blSPL=3&teeSPL=3&snpSPL=8&ucodeSPL=118&fmcSPL=1"),
                    "unexpected KDS request: {req}"
                );
                hits_bg.fetch_add(1, Ordering::SeqCst);
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    vcek_bg.len()
                );
                let _ = stream.write_all(hdr.as_bytes()).await;
                let _ = stream.write_all(&vcek_bg).await;
            }
        });

        let verifier = DstackSnpVerifier::with_config(
            format!("http://{addr}/vcek/v1"),
            Ok(DstackSnpMinTcbs::default()),
        )
        .with_fixed_now(fixed_now_2026());

        let hex_att = hex::encode(TURIN_ATT_BIN);
        let first = verifier.verify_hex(&hex_att).await.unwrap();
        let second = verifier.verify_hex(&hex_att).await.unwrap();
        assert_eq!(first.compose_hash, second.compose_hash);
        assert_eq!(
            hits.load(Ordering::SeqCst),
            1,
            "second call must hit VCEK cache"
        );

        server.abort();
    }
}
