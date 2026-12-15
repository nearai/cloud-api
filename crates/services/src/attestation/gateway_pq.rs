use dstack_sdk::dstack_client::DstackClient;
use hkdf::Hkdf;
use ml_dsa::{Keypair, MlDsa65, MlDsa87, Seed, Signer, SigningKey};
use sha2::{Digest, Sha512};
use zeroize::Zeroizing;

use super::{AttestationError, ChatSignature, SignatureKind};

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

pub(super) struct GatewayKeys {
    key65: SigningKey<MlDsa65>,
    key87: SigningKey<MlDsa87>,
}

impl GatewayKeys {
    pub(super) async fn derive(client: &DstackClient) -> Result<Self, AttestationError> {
        let seed65 = GatewayProfile::MlDsa65.seed(client).await?;
        let seed87 = GatewayProfile::MlDsa87.seed(client).await?;
        Ok(Self {
            key65: SigningKey::from_seed(&seed65),
            key87: SigningKey::from_seed(&seed87),
        })
    }

    #[cfg(debug_assertions)]
    pub(super) fn generate() -> Self {
        use ml_dsa::Generate;
        Self {
            key65: SigningKey::generate(),
            key87: SigningKey::generate(),
        }
    }

    pub(super) fn public(&self, profile: GatewayProfile) -> Vec<u8> {
        match profile {
            GatewayProfile::MlDsa65 => self.key65.verifying_key().encode().to_vec(),
            GatewayProfile::MlDsa87 => self.key87.verifying_key().encode().to_vec(),
        }
    }

    pub(super) fn sign(
        &self,
        profile: GatewayProfile,
        id: &str,
        request: &str,
        response: &str,
    ) -> Result<ChatSignature, AttestationError> {
        let address = hex::encode(Sha512::digest(self.public(profile)));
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
            GatewayProfile::MlDsa65 => self
                .key65
                .try_sign(text.as_bytes())
                .map(|s| hex::encode(s.encode())),
            GatewayProfile::MlDsa87 => self
                .key87
                .try_sign(text.as_bytes())
                .map(|s| hex::encode(s.encode())),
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
    use ml_dsa::Verifier;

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
    fn independent_signers_and_tls_bound_quotes() {
        let seed = |profile: GatewayProfile| profile.expand(&[42; 32]).unwrap();
        let a = GatewayProfile::MlDsa65;
        let b = GatewayProfile::MlDsa87;
        assert_ne!(&*seed(a), &*seed(b));
        assert!(a.expand(&[0; 31]).is_err());
        let keys = GatewayKeys {
            key65: SigningKey::from_seed(&seed(a)),
            key87: SigningKey::from_seed(&seed(b)),
        };

        for profile in [a, b] {
            let public = keys.public(profile);
            let nonce = [7; 32];
            let data = profile.report_data(&public, &nonce, None);
            assert_eq!(data.len(), 64);
            assert_ne!(data, profile.report_data(&public, &[8; 32], None));
            assert_ne!(data, profile.report_data(&public, &nonce, Some(&[0; 32])));

            let receipt = keys
                .sign(profile, "id", &"a".repeat(64), &"b".repeat(64))
                .unwrap();
            let sig = hex::decode(receipt.signature).unwrap();
            let msg = receipt.text.as_bytes();
            match profile {
                GatewayProfile::MlDsa65 => keys
                    .key65
                    .verifying_key()
                    .verify(msg, &sig.as_slice().try_into().unwrap())
                    .unwrap(),
                GatewayProfile::MlDsa87 => keys
                    .key87
                    .verifying_key()
                    .verify(msg, &sig.as_slice().try_into().unwrap())
                    .unwrap(),
            }
        }
    }
}
