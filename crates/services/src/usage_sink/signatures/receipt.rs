use cloud_platform_events::{receipt, SignatureKind as Signer};

use crate::attestation::{ChatSignature, SignatureKind};

pub(super) fn validate(chat_id: &str, receipt: &ChatSignature) -> Result<(), &'static str> {
    let signer = receipt.signature_kind.map(|kind| match kind {
        SignatureKind::Gateway => Signer::Gateway,
        SignatureKind::ProviderTee => Signer::ProviderTee,
    });

    receipt::validate(
        signer,
        chat_id,
        &receipt.signing_algo,
        &receipt.signing_address,
        &receipt.signature,
        &receipt.text,
    )
    .map_err(|reason| match reason {
        receipt::InvalidReceipt::Algorithm => "algorithm",
        receipt::InvalidReceipt::Malformed => "malformed",
    })
}
