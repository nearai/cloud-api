// Test utilities for services crate
use crate::attestation::{
    ita::{ItaTokenQuery, ItaTokenResponse},
    models::{AttestationReport, SignatureLookupResult, SignatureOwner},
    ports::AttestationServiceTrait,
    AttestationError,
};
use async_trait::async_trait;
use inference_providers::ProviderFilter;

#[derive(Clone, Default)]
pub struct CapturedLogs(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl CapturedLogs {
    pub fn subscriber(&self) -> impl tracing::Subscriber + Send + Sync {
        let logs = self.clone();
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_ansi(false)
            .without_time()
            .with_writer(move || logs.clone())
            .finish()
    }

    pub fn contents(&self) -> String {
        String::from_utf8(self.0.lock().expect("captured logs lock").clone())
            .expect("logs are UTF-8")
    }
}

impl std::io::Write for CapturedLogs {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0
            .lock()
            .expect("captured logs lock")
            .extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

pub struct MockAttestationService;

#[async_trait]
impl AttestationServiceTrait for MockAttestationService {
    async fn get_chat_signature(
        &self,
        _chat_id: &str,
        _signing_algo: Option<String>,
    ) -> Result<SignatureLookupResult, AttestationError> {
        Err(AttestationError::InternalError(
            "Not implemented".to_string(),
        ))
    }

    async fn store_chat_signature_from_provider(
        &self,
        _owner: SignatureOwner,
        _chat_id: &str,
    ) -> Result<(), AttestationError> {
        Ok(())
    }

    async fn store_chat_signature(
        &self,
        _owner: SignatureOwner,
        _chat_id: &str,
        _request_hash: String,
        _response_hash: String,
    ) -> Result<(), AttestationError> {
        Ok(())
    }

    async fn store_response_signature(
        &self,
        _owner: SignatureOwner,
        _response_id: &str,
        _request_hash: String,
        _response_hash: String,
    ) -> Result<(), AttestationError> {
        Ok(())
    }

    async fn get_attestation_report(
        &self,
        _model: Option<String>,
        _signing_algo: Option<String>,
        _nonce: Option<String>,
        _signing_address: Option<String>,
        _include_tls_fingerprint: bool,
        _provider_filter: Option<ProviderFilter>,
        _caller: crate::models::ModelCaller,
    ) -> Result<AttestationReport, AttestationError> {
        Err(AttestationError::InternalError(
            "Not implemented".to_string(),
        ))
    }

    async fn get_ita_attestation_token(
        &self,
        _query: ItaTokenQuery,
    ) -> Result<ItaTokenResponse, AttestationError> {
        Err(AttestationError::InternalError(
            "Not implemented".to_string(),
        ))
    }
}
