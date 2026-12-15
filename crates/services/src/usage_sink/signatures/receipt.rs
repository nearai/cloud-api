//! Structural validation before persistence. Clients verify the signature
//! with the original attested key.
use crate::attestation::{ChatSignature, SignatureKind};

pub(super) fn validate(chat_id: &str, receipt: &ChatSignature) -> Result<(), &'static str> {
    if !graphic(chat_id, 255) || !graphic(&receipt.signing_address, 255) {
        return Err("malformed");
    }

    let valid = match receipt.signing_algo.as_str() {
        "ecdsa" | "ed25519" => {
            graphic(&receipt.signature, 1024)
                && valid_classical_text(receipt.signature_kind, &receipt.text)
        }
        "ml-dsa-65" | "ml-dsa-87" => valid_pq_receipt(
            receipt.signature_kind,
            chat_id,
            &receipt.signing_algo,
            &receipt.signing_address,
            &receipt.signature,
            &receipt.text,
        ),
        _ => return Err("algorithm"),
    };

    valid.then_some(()).ok_or("malformed")
}

fn graphic(value: &str, max: usize) -> bool {
    !value.is_empty() && value.len() <= max && value.bytes().all(|b| b.is_ascii_graphic())
}

fn valid_classical_text(kind: Option<SignatureKind>, text: &str) -> bool {
    let mut parts = text.rsplitn(3, ':');
    let (Some(response), Some(request)) = (parts.next(), parts.next()) else {
        return false;
    };
    lower_hex(response, 32)
        && lower_hex(request, 32)
        && parts
            .next()
            .is_none_or(|model| kind != Some(SignatureKind::Gateway) && graphic(model, 256))
}

// Only these two profiles use the compact, signed v1 receipt. Preserve the
// original bytes for verification by the client.
fn valid_pq_receipt(
    kind: Option<SignatureKind>,
    id: &str,
    algorithm: &str,
    address: &str,
    signature: &str,
    text: &str,
) -> bool {
    let signature_bytes = match algorithm {
        "ml-dsa-65" => 3309,
        "ml-dsa-87" => 4627,
        _ => return false,
    };
    if text.len() > 1024 || !lower_hex(address, 64) || !lower_hex(signature, signature_bytes) {
        return false;
    }

    if kind == Some(SignatureKind::Gateway) {
        let Ok([domain, algo, signer, receipt_id, request, response]) =
            serde_json::from_str::<[&str; 6]>(text)
        else {
            return false;
        };

        return domain == "nearai-gateway-receipt-v1"
            && algo == algorithm
            && signer == address
            && receipt_id == id
            && !id.is_empty()
            && id.len() <= 255
            && id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
            && lower_hex(request, 32)
            && lower_hex(response, 32)
            && !text.bytes().any(|b| b.is_ascii_whitespace());
    }
    if kind != Some(SignatureKind::ProviderTee) {
        return false;
    }

    // Serde decodes a struct from a JSON array in declaration order.
    // Reject objects and non-compact encodings before parsing the signed fields.
    if !text.starts_with('[') || text.bytes().any(|b| b.is_ascii_whitespace()) {
        return false;
    }
    #[derive(serde::Deserialize)]
    struct Receipt<'a> {
        domain: &'a str,
        algorithm: &'a str,
        signer: &'a str,
        bundle: &'a str,
        nonce: &'a str,
        path: &'a str,
        model: &'a str,
        stream: bool,
        status: &'a str,
        request: &'a str,
        response: &'a str,
    }

    let Ok(receipt) = serde_json::from_str::<Receipt<'_>>(text) else {
        return false;
    };
    let valid_path = match receipt.path {
        "/v1/chat/completions" | "/v1/completions" => true,
        "/v1/embeddings" | "/v1/rerank" | "/v1/score" | "/v1/images/generations" => !receipt.stream,
        _ => false,
    };

    receipt.domain == "nearai-e2ee-receipt-v1"
        && receipt.algorithm == algorithm
        && receipt.signer == address
        && lower_hex(receipt.bundle, 64)
        && lower_hex(receipt.nonce, 16)
        && valid_path
        && !receipt.model.is_empty()
        && receipt.model.len() <= 256
        && receipt
            .model
            .chars()
            .all(|c| c.is_ascii_graphic() || c.is_alphanumeric())
        && receipt.status == "success"
        && lower_hex(receipt.request, 64)
        && lower_hex(receipt.response, 64)
}

fn lower_hex(value: &str, bytes: usize) -> bool {
    value.len() == 2 * bytes
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
