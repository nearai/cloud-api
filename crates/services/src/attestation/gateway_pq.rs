use dstack_sdk::dstack_client::DstackClient;
use hkdf::Hkdf;
use ml_dsa::{Keypair, MlDsa65, MlDsa87, MlDsaParams, Seed, SigningKey};
use rand::rngs::SysRng;
use sha2::{Digest, Sha512};
use zeroize::Zeroizing;

use super::{AttestationError, ChatSignature, SignatureKind};
use crate::common::lower_hex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GatewayProfile {
    MlDsa65,
    MlDsa87,
}

impl GatewayProfile {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "ml-dsa-65" => Some(Self::MlDsa65),
            "ml-dsa-87" => Some(Self::MlDsa87),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::MlDsa65 => "ml-dsa-65",
            Self::MlDsa87 => "ml-dsa-87",
        }
    }

    fn expand(self, secret: &[u8]) -> Result<Zeroizing<Seed>, AttestationError> {
        if secret.len() != 32 {
            return Err(invalid_key());
        }
        let mut seed = Zeroizing::new(Seed::default());
        Hkdf::<Sha512>::new(Some(b"nearai-gateway-signing-key-v1"), secret)
            .expand(self.name().as_bytes(), seed.as_mut_slice())
            .map_err(|_| invalid_key())?;
        Ok(seed)
    }

    async fn seed(self, client: &DstackClient) -> Result<Zeroizing<Seed>, AttestationError> {
        // These paths are exclusively for private derivation. Never export a
        // classical public key or a signature chain for either path.
        let path = format!("/signing-key/{}/v1", self.name());
        let response = client
            .get_key(Some(path), None)
            .await
            .map_err(|_| invalid_key())?;
        let encoded = Zeroizing::new(response.key);
        let mut secret = Zeroizing::new([0u8; 32]);
        hex::decode_to_slice(encoded.as_bytes(), secret.as_mut()).map_err(|_| invalid_key())?;
        self.expand(secret.as_ref())
    }

    pub(super) fn report_data(self, public: &[u8], nonce: &[u8], tls: Option<&[u8]>) -> Vec<u8> {
        let mut hash = Sha512::new_with_prefix(b"nearai-gateway-key-v1\0");
        hash.update(self.name());
        hash.update([0]);
        hash.update(public);
        hash.update([u8::from(tls.is_some())]);
        if let Some(fp) = tls {
            hash.update(fp);
        }
        hash.update(nonce);
        hash.finalize().to_vec()
    }
}

fn invalid_key() -> AttestationError {
    AttestationError::InternalError("Unable to derive gateway signing key".into())
}

struct GatewaySigner<P: MlDsaParams> {
    key: SigningKey<P>,
    address: [u8; 64],
}

impl<P: MlDsaParams> GatewaySigner<P> {
    fn new(key: SigningKey<P>) -> Self {
        let address = Sha512::digest(key.verifying_key().encode()).into();
        Self { key, address }
    }

    fn sign_hex(&self, text: &[u8]) -> Result<String, ml_dsa::Error> {
        let signature = self
            .key
            .expanded_key()
            .sign_randomized(text, &[], &mut SysRng)?;
        Ok(hex::encode(signature.encode()))
    }
}

pub(super) struct GatewayKeys {
    signer65: GatewaySigner<MlDsa65>,
    signer87: GatewaySigner<MlDsa87>,
}

impl GatewayKeys {
    pub(super) async fn derive(client: &DstackClient) -> Result<Self, AttestationError> {
        let seed65 = GatewayProfile::MlDsa65.seed(client).await?;
        let seed87 = GatewayProfile::MlDsa87.seed(client).await?;
        Ok(Self {
            signer65: GatewaySigner::new(SigningKey::from_seed(&seed65)),
            signer87: GatewaySigner::new(SigningKey::from_seed(&seed87)),
        })
    }

    #[cfg(any(test, debug_assertions))]
    pub(super) fn generate() -> Self {
        use ml_dsa::Generate;
        Self {
            signer65: GatewaySigner::new(SigningKey::generate()),
            signer87: GatewaySigner::new(SigningKey::generate()),
        }
    }

    pub(super) fn public(&self, profile: GatewayProfile) -> Vec<u8> {
        match profile {
            GatewayProfile::MlDsa65 => self.signer65.key.verifying_key().encode().to_vec(),
            GatewayProfile::MlDsa87 => self.signer87.key.verifying_key().encode().to_vec(),
        }
    }

    pub(super) fn address(&self, profile: GatewayProfile) -> &[u8; 64] {
        match profile {
            GatewayProfile::MlDsa65 => &self.signer65.address,
            GatewayProfile::MlDsa87 => &self.signer87.address,
        }
    }

    pub(super) fn sign(
        &self,
        profile: GatewayProfile,
        id: &str,
        request: &str,
        response: &str,
    ) -> Result<ChatSignature, AttestationError> {
        if !lower_hex(request, 32) || !lower_hex(response, 32) {
            return Err(AttestationError::InvalidParameter(
                "Gateway receipt requires lowercase hex SHA-256 digests".into(),
            ));
        }

        let address = hex::encode(self.address(profile));
        let text = serde_json::to_string(&(
            "nearai-gateway-receipt-v1",
            profile.name(),
            &address,
            id,
            request,
            response,
        ))
        .map_err(|_| invalid_key())?;

        let signature = match profile {
            GatewayProfile::MlDsa65 => self.signer65.sign_hex(text.as_bytes()),
            GatewayProfile::MlDsa87 => self.signer87.sign_hex(text.as_bytes()),
        }
        .map_err(|_| AttestationError::InternalError("Gateway signing failed".into()))?;

        Ok(ChatSignature {
            text,
            signature,
            signing_address: address,
            signing_algo: profile.name().to_owned(),
            signature_kind: Some(SignatureKind::Gateway),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_dsa::{Signature, Verifier, VerifyingKey};

    #[tokio::test]
    async fn reloading_an_app_recovers_both_keys_from_separate_paths() {
        use wiremock::{
            matchers::{body_partial_json, path},
            Mock, MockServer, ResponseTemplate,
        };

        let service = MockServer::start().await;
        for (name, byte) in [("ml-dsa-65", 1u8), ("ml-dsa-87", 2)] {
            Mock::given(path("/GetKey"))
                .and(body_partial_json(serde_json::json!({
                    "path": format!("/signing-key/{name}/v1")
                })))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "key": hex::encode([byte;32]),
                    "signature_chain": [],
                })))
                .expect(2)
                .mount(&service)
                .await;
        }

        let client = DstackClient::new(Some(&service.uri()));
        let first = GatewayKeys::derive(&client).await.unwrap();
        let second = GatewayKeys::derive(&client).await.unwrap();

        for profile in [GatewayProfile::MlDsa65, GatewayProfile::MlDsa87] {
            assert_eq!(first.public(profile), second.public(profile));
        }
    }

    #[test]
    fn rejects_malformed_digests_before_signing() {
        let keys = GatewayKeys::generate();
        let valid = "ab".repeat(32);
        let invalid = [
            String::new(),
            "a".repeat(63),
            "b".repeat(65),
            "g".repeat(64),
            valid.to_uppercase(),
        ];

        for profile in [GatewayProfile::MlDsa65, GatewayProfile::MlDsa87] {
            for bad in &invalid {
                for (request, response) in [(bad, &valid), (&valid, bad)] {
                    assert!(matches!(
                        keys.sign(profile, "id", request, response),
                        Err(AttestationError::InvalidParameter(_))
                    ));
                }
            }
        }
    }

    #[test]
    fn independent_signers_and_tls_bound_quotes() {
        let seed = |profile: GatewayProfile| profile.expand(&[42; 32]).unwrap();
        let a = GatewayProfile::MlDsa65;
        let b = GatewayProfile::MlDsa87;
        assert_ne!(&*seed(a), &*seed(b));
        assert!(a.expand(&[0; 31]).is_err());
        let keys = GatewayKeys {
            signer65: GatewaySigner::new(SigningKey::from_seed(&seed(a))),
            signer87: GatewaySigner::new(SigningKey::from_seed(&seed(b))),
        };

        for profile in [a, b] {
            let public = keys.public(profile);
            let nonce = [7; 32];
            let data = profile.report_data(&public, &nonce, None);
            assert_eq!(data.len(), 64);
            assert_ne!(data, profile.report_data(&public, &[8; 32], None));
            assert_ne!(data, profile.report_data(&public, &nonce, Some(&[0; 32])));
        }
    }

    #[test]
    fn repeated_signing_preserves_the_address_and_randomizes_the_signature() {
        fn verify<P: MlDsaParams>(public: &[u8], receipt: &ChatSignature) {
            let key = VerifyingKey::<P>::decode(public.try_into().unwrap());
            let bytes = hex::decode(&receipt.signature).unwrap();
            let signature = Signature::<P>::try_from(bytes.as_slice()).unwrap();

            key.verify(receipt.text.as_bytes(), &signature).unwrap();
            assert!(key.verify(b"changed", &signature).is_err());
        }

        let keys = GatewayKeys::generate();
        let request = "a".repeat(64);
        let response = "b".repeat(64);

        for profile in [GatewayProfile::MlDsa65, GatewayProfile::MlDsa87] {
            let public = keys.public(profile);
            let address = hex::encode(Sha512::digest(&public));

            let first = keys.sign(profile, "id", &request, &response).unwrap();
            let second = keys.sign(profile, "id", &request, &response).unwrap();

            assert_eq!(first.text, second.text);
            assert_ne!(first.signature, second.signature);

            for receipt in [first, second] {
                assert_eq!(receipt.signing_address, address);
                match profile {
                    GatewayProfile::MlDsa65 => verify::<MlDsa65>(&public, &receipt),
                    GatewayProfile::MlDsa87 => verify::<MlDsa87>(&public, &receipt),
                }
            }
        }
    }
}
