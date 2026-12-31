//! Session affinity for client-encrypted chat.
//!
//! Privacy: the inputs are customer identifiers. The derived key is an opaque
//! HMAC output without `Debug`/`Display`/`Serialize`. Never log the key, its
//! bytes, or the raw inputs.

use hmac::{Hmac, KeyInit, Mac};
use sha2::Sha256;

use inference_providers::AffinityKey;

type HmacSha256 = Hmac<Sha256>;

/// The session hint is truncated to this many bytes before hashing.
const MAX_VALUE_BYTES: usize = 256;

/// Derive affinity from the request header using the authenticated organization
/// and canonical model. The caller supplies the routing domain's HMAC key.
/// `None` without a non-empty hint.
///
/// The key is `HMAC-SHA256(secret, org_id ‖ 0 ‖ model ‖ 0 ‖ "client" ‖ 0 ‖
/// hint)`, truncated to the leading 16 bytes.
pub(super) fn session_key(
    org_id: &str,
    model: &str,
    session_hint: Option<&str>,
    secret: &[u8; 32],
) -> Option<AffinityKey> {
    let hint = session_hint.filter(|hint| !hint.is_empty())?.as_bytes();
    // A 32-byte key is always valid for HMAC-SHA256; this never fails.
    let mut mac = HmacSha256::new_from_slice(secret).expect("32-byte HMAC key is always valid");
    mac.update(org_id.as_bytes());
    mac.update(&[0u8]);
    mac.update(model.as_bytes());
    mac.update(&[0u8]);
    mac.update(b"client");
    mac.update(&[0u8]);
    mac.update(&hint[..hint.len().min(MAX_VALUE_BYTES)]);
    let digest = mac.finalize().into_bytes();

    let mut out = [0u8; 16];
    out.copy_from_slice(&digest[..16]);
    Some(AffinityKey::from_bytes(out))
}

const LEGACY_SESSION_SECRET_INFO: &[u8] = b"nearai-e2ee-legacy-session-affinity-v1";

/// Derive a separate routing key from shared gateway key material.
pub(super) fn legacy_session_secret_from(gateway_secret: &[u8]) -> [u8; 32] {
    let hk = hkdf::Hkdf::<Sha256>::new(None, gateway_secret);
    let mut secret = [0; 32];
    hk.expand(LEGACY_SESSION_SECRET_INFO, &mut secret)
        .expect("32 bytes is a valid HKDF-SHA256 output length");
    secret
}

#[cfg(test)]
mod tests {
    use super::*;

    const SECRET: [u8; 32] = [9u8; 32];

    fn route_key(org: &str, hint: &str) -> u64 {
        session_key(org, "model-a", Some(hint), &SECRET)
            .expect("hint present")
            .legacy_route_key()
    }

    #[test]
    fn secret_is_deterministic_and_depends_on_the_key_material() {
        let secret = legacy_session_secret_from(b"router-password");
        assert_eq!(secret, legacy_session_secret_from(b"router-password"));
        assert_ne!(secret, legacy_session_secret_from(b"another-password"));
        assert_ne!(secret, [0u8; 32]);
    }

    /// Every node must map a session to the same route key, across releases.
    #[test]
    fn session_route_key_is_stable() {
        let secret = legacy_session_secret_from(b"test-key-material");
        let key =
            session_key("org-1", "model-a", Some("test-session"), &secret).expect("hint present");
        assert_eq!(key.legacy_route_key(), 0x065e_3103_5c00_5416);
    }

    #[test]
    fn no_hint_has_no_affinity() {
        assert!(session_key("org-1", "model-a", None, &SECRET).is_none());
        assert!(session_key("org-1", "model-a", Some(""), &SECRET).is_none());
    }

    #[test]
    fn different_orgs_different_keys() {
        assert_ne!(
            route_key("org-a", "same-hint"),
            route_key("org-b", "same-hint")
        );
    }

    #[test]
    fn huge_hint_truncated() {
        // Two hints that agree on the first 256 bytes but differ after must
        // derive to the same key.
        let base = "x".repeat(300);
        let key_a = route_key("org-1", &format!("{base}-tail-a"));
        let key_b = route_key("org-1", &format!("{base}-tail-b-longer"));
        assert_eq!(
            key_a, key_b,
            "hints identical in their first 256 bytes must hash identically"
        );

        // A hint that differs within the first 256 bytes must produce a
        // different key.
        let key_c = route_key("org-1", &format!("{}-tail-a", "y".repeat(300)));
        assert_ne!(key_a, key_c);
    }
}
