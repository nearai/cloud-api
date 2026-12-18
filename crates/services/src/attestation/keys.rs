use dstack_sdk::dstack_client;
use ed25519_dalek::{Signer, SigningKey, VerifyingKey};
use k256::ecdsa::{SigningKey as EcdsaSigningKey, VerifyingKey as EcdsaVerifyingKey};
#[cfg(debug_assertions)]
use k256::elliptic_curve::Generate;
#[cfg(debug_assertions)]
use rand::{rngs::SysRng, TryRng};
use sha3::{Digest, Keccak256};

use super::{AttestationError, AttestationService};

const GATEWAY_KEY_PATH_ED25519: &str = "/signing-key/ed25519";
const GATEWAY_KEY_PATH_ECDSA: &str = "/signing-key/ecdsa";

type GatewaySigningKeys = (
    SigningKey,
    VerifyingKey,
    EcdsaSigningKey,
    EcdsaVerifyingKey,
    Option<super::gateway_pq::GatewayKeys>,
);

impl AttestationService {
    #[cfg(debug_assertions)]
    pub(in crate::attestation) fn generate_ephemeral_signing_keys(
    ) -> Result<GatewaySigningKeys, AttestationError> {
        let mut seed = zeroize::Zeroizing::new([0u8; 32]);
        SysRng.try_fill_bytes(seed.as_mut()).map_err(|_| {
            AttestationError::InternalError("operating system randomness unavailable".into())
        })?;
        let ed25519_signing_key = SigningKey::from_bytes(&seed);
        let ed25519_verifying_key = ed25519_signing_key.verifying_key();
        let ed25519_address = hex::encode(ed25519_verifying_key.as_bytes());
        tracing::info!(
            "Generated ed25519 key pair for response signing (ephemeral). Public key (signing address): {}",
            ed25519_address
        );

        let ecdsa_signing_key =
            EcdsaSigningKey::try_generate_from_rng(&mut SysRng).map_err(|_| {
                AttestationError::InternalError("operating system randomness unavailable".into())
            })?;
        let ecdsa_verifying_key = *ecdsa_signing_key.verifying_key();
        let ecdsa_address_raw = Self::ecdsa_public_key_to_ethereum_address(&ecdsa_verifying_key);
        tracing::info!(
            "Generated ECDSA (secp256k1) key pair for response signing (ephemeral). Ethereum address (signing address): 0x{}",
            hex::encode(ecdsa_address_raw)
        );

        Ok((
            ed25519_signing_key,
            ed25519_verifying_key,
            ecdsa_signing_key,
            ecdsa_verifying_key,
            Some(super::gateway_pq::GatewayKeys::generate()),
        ))
    }

    pub(in crate::attestation) async fn derive_signing_keys_from_dstack(
    ) -> Result<GatewaySigningKeys, AttestationError> {
        let client = dstack_client::DstackClient::new(None);
        Self::derive_keys(&client).await
    }

    async fn derive_keys(
        client: &dstack_client::DstackClient,
    ) -> Result<GatewaySigningKeys, AttestationError> {
        let ed25519_key_resp = client
            .get_key(Some(GATEWAY_KEY_PATH_ED25519.into()), None)
            .await
            .map_err(|e| {
                AttestationError::InternalError(format!(
                    "failed to get ed25519 key from dstack: {e:?}"
                ))
            })?;
        let ed25519_key_bytes = ed25519_key_resp.decode_key().map_err(|e| {
            AttestationError::InternalError(format!("failed to decode ed25519 key hex: {e}"))
        })?;

        if ed25519_key_bytes.len() != 32 {
            return Err(AttestationError::InternalError(format!(
                "Invalid ed25519 key length: expected 32 bytes, got {} bytes",
                ed25519_key_bytes.len()
            )));
        }
        let ed25519_key_array: [u8; 32] = ed25519_key_bytes.try_into().map_err(|_| {
            AttestationError::InternalError(
                "Failed to convert ed25519 key bytes to array".to_string(),
            )
        })?;
        let ed25519_signing_key = SigningKey::from_bytes(&ed25519_key_array);
        let ed25519_verifying_key = ed25519_signing_key.verifying_key();

        let ecdsa_key_resp = client
            .get_key(Some(GATEWAY_KEY_PATH_ECDSA.into()), None)
            .await
            .map_err(|e| {
                AttestationError::InternalError(format!(
                    "failed to get ecdsa key from dstack: {e:?}"
                ))
            })?;
        let ecdsa_key_bytes = ecdsa_key_resp.decode_key().map_err(|e| {
            AttestationError::InternalError(format!("failed to decode ecdsa key hex: {e}"))
        })?;

        if ecdsa_key_bytes.len() != 32 {
            return Err(AttestationError::InternalError(format!(
                "Invalid ecdsa key length: expected 32 bytes, got {} bytes",
                ecdsa_key_bytes.len()
            )));
        }
        let ecdsa_key_array: [u8; 32] = ecdsa_key_bytes.try_into().map_err(|_| {
            AttestationError::InternalError(
                "Failed to convert ecdsa key bytes to array".to_string(),
            )
        })?;
        let ecdsa_signing_key =
            EcdsaSigningKey::from_bytes(&ecdsa_key_array.into()).map_err(|_| {
                AttestationError::InternalError("Invalid secp256k1 private key from dstack".into())
            })?;
        let ecdsa_verifying_key = *ecdsa_signing_key.verifying_key();

        let ed25519_address = hex::encode(ed25519_verifying_key.as_bytes());
        tracing::info!(
            "Loaded ed25519 key pair for response signing from dstack. Public key (signing address): {}",
            ed25519_address
        );
        let ecdsa_address_raw = Self::ecdsa_public_key_to_ethereum_address(&ecdsa_verifying_key);
        tracing::info!(
            "Loaded ECDSA (secp256k1) key pair for response signing from dstack. Ethereum address (signing address): 0x{}",
            hex::encode(ecdsa_address_raw)
        );

        Ok((
            ed25519_signing_key,
            ed25519_verifying_key,
            ecdsa_signing_key,
            ecdsa_verifying_key,
            super::gateway_pq::GatewayKeys::derive(client)
                .await
                .inspect_err(|_| tracing::warn!("Gateway ML-DSA keys unavailable"))
                .ok(),
        ))
    }

    fn ecdsa_public_key_to_ethereum_address(verifying_key: &EcdsaVerifyingKey) -> Vec<u8> {
        let encoded_point = verifying_key.to_sec1_point(false);
        let point_bytes = encoded_point.as_bytes();
        let uncompressed_pubkey = &point_bytes[1..65];
        let hash = Keccak256::digest(uncompressed_pubkey);
        hash[12..32].to_vec()
    }

    pub fn ed25519_secret_bytes(&self) -> [u8; 32] {
        self.ed25519_signing_key.to_bytes()
    }

    pub fn sign_ohttp_attestation(&self, data: &[u8]) -> (String, String) {
        let sig = self.ed25519_signing_key.sign(data);
        let signature = hex::encode(sig.to_bytes());
        let signing_key_hex = hex::encode(self.ed25519_verifying_key.as_bytes());
        (signature, signing_key_hex)
    }

    pub fn gateway_pq_available(&self) -> bool {
        self.gateway_pq.is_some()
    }

    pub(super) fn gateway_keys(&self) -> Result<&super::gateway_pq::GatewayKeys, AttestationError> {
        self.gateway_pq.as_ref().ok_or_else(|| {
            AttestationError::InternalError("Gateway ML-DSA keys unavailable".into())
        })
    }

    pub fn get_signing_address(&self, algo: &str) -> Result<Vec<u8>, AttestationError> {
        if let Some(profile) = super::GatewayProfile::parse(&algo.to_ascii_lowercase()) {
            return Ok(self.gateway_keys()?.address(profile).to_vec());
        }
        match algo.to_lowercase().as_str() {
            "ed25519" => Ok(self.ed25519_verifying_key.as_bytes().to_vec()),
            "ecdsa" => Ok(Self::ecdsa_public_key_to_ethereum_address(
                &self.ecdsa_verifying_key,
            )),
            signing_algo => Err(AttestationError::InvalidParameter(format!(
                "Unknown signing algorithm: {signing_algo}"
            ))),
        }
    }

    pub fn get_signing_address_hex(&self, algo: &str) -> Result<String, AttestationError> {
        match algo.to_lowercase().as_str() {
            "ecdsa" => {
                let addr = self.get_signing_address(algo)?;
                Ok(format!("0x{}", hex::encode(addr)))
            }
            "ed25519" | "ml-dsa-65" | "ml-dsa-87" => {
                let addr = self.get_signing_address(algo)?;
                Ok(hex::encode(addr))
            }
            signing_algo => Err(AttestationError::InvalidParameter(format!(
                "Unknown signing algorithm: {signing_algo}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ed25519_seed_and_signature_match_rfc8032_vector() {
        // RFC 8032 section 7.1, TEST 1. Pin the persisted seed/public-key and
        // wire signature bytes across the Dalek v2 -> v3 dependency upgrade.
        let seed: [u8; 32] =
            hex::decode("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
                .unwrap()
                .try_into()
                .unwrap();
        let signing_key = SigningKey::from_bytes(&seed);
        assert_eq!(signing_key.to_bytes(), seed);
        assert_eq!(
            hex::encode(signing_key.verifying_key().to_bytes()),
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        );
        let signature = signing_key.sign(b"");
        assert_eq!(
            hex::encode(signature.to_bytes()),
            concat!(
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155",
                "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
            )
        );
        signing_key
            .verifying_key()
            .verify_strict(b"", &signature)
            .unwrap();
    }
}

#[cfg(test)]
mod key_availability_tests {
    use super::*;
    use wiremock::{
        matchers::{body_partial_json, path},
        Mock, MockServer, ResponseTemplate,
    };

    #[tokio::test]
    async fn classical_keys_remain_usable_without_pq_keys() {
        let server = MockServer::start().await;
        for name in [GATEWAY_KEY_PATH_ED25519, GATEWAY_KEY_PATH_ECDSA] {
            Mock::given(path("/GetKey"))
                .and(body_partial_json(serde_json::json!({"path": name})))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "key": "01".repeat(32),
                    "signature_chain": []
                })))
                .mount(&server)
                .await;
        }
        let client = dstack_client::DstackClient::new(Some(&server.uri()));
        let (key, public, _, _, pq) = AttestationService::derive_keys(&client).await.unwrap();

        assert!(pq.is_none());
        let signature = key.sign(b"receipt");
        public.verify_strict(b"receipt", &signature).unwrap();
    }
}
