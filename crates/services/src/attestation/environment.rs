use super::VpcInfo;

pub fn load_vpc_info() -> Option<VpcInfo> {
    let vpc_server_app_id = std::env::var("VPC_SERVER_APP_ID").ok();
    let vpc_hostname = if let Ok(path) = std::env::var("VPC_HOSTNAME_FILE") {
        std::fs::read_to_string(path)
            .map_err(|e| tracing::warn!("Failed to read VPC hostname file: {e}"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    } else {
        None
    };

    if vpc_server_app_id.is_some() || vpc_hostname.is_some() {
        Some(VpcInfo {
            vpc_server_app_id,
            vpc_hostname,
        })
    } else {
        None
    }
}

pub fn compute_spki_hash(cert_path: &str) -> Result<String, String> {
    let pem_data =
        std::fs::read(cert_path).map_err(|e| format!("failed to read cert {cert_path}: {e}"))?;
    spki_hash_from_pem(&pem_data)
}

/// SHA-256 of the SPKI of the first certificate in `pem_data`, hex-encoded.
pub(in crate::attestation) fn spki_hash_from_pem(pem_data: &[u8]) -> Result<String, String> {
    use sha2::Digest;
    let (_, pem) = x509_parser::pem::parse_x509_pem(pem_data)
        .map_err(|e| format!("failed to parse PEM: {e}"))?;
    let (_, cert) = x509_parser::parse_x509_certificate(&pem.contents)
        .map_err(|e| format!("failed to parse X.509: {e}"))?;
    let spki_der = cert.tbs_certificate.subject_pki.raw;
    let mut hasher = sha2::Sha256::new();
    hasher.update(spki_der);
    Ok(hex::encode(hasher.finalize()))
}
