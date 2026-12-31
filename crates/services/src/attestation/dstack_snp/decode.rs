//! Wire decoders for `dstack_attestation` (SCALE V0 and MessagePack V1) and
//! guest-supplied AMD SEV-SNP certificate chains / Linux kernel cert tables.

use std::collections::HashMap;

use super::super::verification::AttestationVerificationError;

const MAX_DSTACK_ATTESTATION_HEX: usize = 2 * 1024 * 1024;
const MAX_MSGPACK_DEPTH: usize = 16;
const MAX_PREALLOC: usize = 1024;

// Linux SNP guest driver extended-report certificate table GUIDs (RFC 4122 bytes).
pub(super) const GUID_ASK: [u8; 16] = [
    0x4a, 0xb7, 0xb3, 0x79, 0xbb, 0xac, 0x4f, 0xe4, 0xa0, 0x2f, 0x05, 0xae, 0xf3, 0x27, 0xc7, 0x82,
];
pub(super) const GUID_VCEK: [u8; 16] = [
    0x63, 0xda, 0x75, 0x8d, 0xe6, 0x64, 0x45, 0x64, 0xad, 0xc5, 0xf4, 0xb9, 0x3b, 0xe8, 0xac, 0xcd,
];
pub(super) const GUID_VLEK: [u8; 16] = [
    0xa8, 0x07, 0x4b, 0xc2, 0xa2, 0x5a, 0x48, 0x3e, 0xaa, 0xe6, 0x39, 0xc0, 0x45, 0xa0, 0xb8, 0xa1,
];

pub(super) type GuestCertPair = (Vec<u8>, Vec<u8>);

#[derive(Debug, Clone)]
pub(super) struct DstackSnpEvidence {
    pub(super) report: Vec<u8>,
    pub(super) cert_chain: Vec<Vec<u8>>,
    pub(super) mr_config: String,
    pub(super) report_data: [u8; 64],
}

#[derive(Debug)]
pub(super) enum DecodedDstackAttestation {
    SevSnp(DstackSnpEvidence),
    UnsupportedPlatform(String),
}

pub(super) fn cert_bytes_to_der(raw: &[u8]) -> Result<Vec<u8>, AttestationVerificationError> {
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

/// Extracts `(ask_der, vcek_der)` from guest-supplied `cert_chain` entries.
/// Returns `Ok(None)` when empty (caller falls back to KDS VCEK + embedded ASK).
pub(super) fn extract_guest_certs(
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

pub(super) fn parse_certificate_table(
    table: &[u8],
) -> Result<GuestCertPair, AttestationVerificationError> {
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
        let start = u32::from_le_bytes(
            entry[16..20]
                .try_into()
                .expect("a four byte slice converts to [u8; 4]"),
        ) as usize;
        let size = u32::from_le_bytes(
            entry[20..24]
                .try_into()
                .expect("a four byte slice converts to [u8; 4]"),
        ) as usize;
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

pub(super) fn decode_dstack_attestation(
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

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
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
        if n > self.remaining() {
            return Err(AttestationVerificationError::InvalidFormat(
                "truncated MessagePack array".into(),
            ));
        }
        let mut out = Vec::with_capacity(n.min(MAX_PREALLOC));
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
        if n.saturating_mul(2) > self.remaining() {
            return Err(AttestationVerificationError::InvalidFormat(
                "truncated MessagePack map".into(),
            ));
        }
        let mut out = HashMap::with_capacity(n.min(MAX_PREALLOC));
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
