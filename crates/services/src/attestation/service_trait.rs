use async_trait::async_trait;

use super::{
    chat_signatures::PROVIDER_SIGNATURE_FETCH_TIMEOUT,
    ita::{ItaTokenQuery, ItaTokenResponse},
    models::AttestationReport,
    ports, AttestationError, AttestationService, SignatureLookupResult, SignatureOwner,
};
use crate::models::ModelCaller;
use inference_providers::ProviderFilter;

#[async_trait]
impl ports::AttestationServiceTrait for AttestationService {
    async fn get_chat_signature(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<SignatureLookupResult, AttestationError> {
        self.get_chat_signature_impl(owner, chat_id, signing_algo)
            .await
    }

    async fn store_chat_signature_from_provider(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
    ) -> Result<(), AttestationError> {
        self.store_chat_signature_from_provider_impl(owner, chat_id, None)
            .await
    }

    async fn store_stream_chat_signature_from_provider(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
    ) -> Result<(), AttestationError> {
        // Start the budget before provider lookup and share it across both
        // algorithms. Non-streaming/background callers retain their existing
        // provider timeouts, without this streaming-specific deadline.
        let deadline = tokio::time::Instant::now() + PROVIDER_SIGNATURE_FETCH_TIMEOUT;
        self.store_chat_signature_from_provider_impl(owner, chat_id, Some(deadline))
            .await
    }

    async fn store_chat_signature(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        request_hash: String,
        response_hash: String,
    ) -> Result<(), AttestationError> {
        self.store_chat_signature_impl(owner, chat_id, request_hash, response_hash)
            .await
    }

    async fn store_chat_signature_and_unpin(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        request_hash: String,
        response_hash: String,
    ) -> Result<(), AttestationError> {
        self.store_chat_signature_and_unpin_impl(owner, chat_id, request_hash, response_hash)
            .await
    }

    async fn release_chat_signature_pin(&self, chat_id: &str) {
        self.release_chat_signature_pin_impl(chat_id).await
    }

    async fn store_response_signature(
        &self,
        owner: SignatureOwner,
        response_id: &str,
        request_hash: String,
        response_hash: String,
    ) -> Result<(), AttestationError> {
        self.store_response_signature_impl(owner, response_id, request_hash, response_hash)
            .await
    }

    async fn get_attestation_report(
        &self,
        model: Option<String>,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
        provider_filter: Option<ProviderFilter>,
        caller: ModelCaller,
    ) -> Result<AttestationReport, AttestationError> {
        self.get_attestation_report_impl(
            model,
            signing_algo,
            nonce,
            signing_address,
            include_tls_fingerprint,
            provider_filter,
            caller,
            false,
        )
        .await
    }

    async fn get_ephemeral_attestation_report(
        &self,
        model: String,
        signing_algo: String,
        nonce: String,
        signing_address: Option<String>,
        caller: ModelCaller,
    ) -> Result<AttestationReport, AttestationError> {
        self.get_attestation_report_impl(
            Some(model),
            Some(signing_algo),
            Some(nonce),
            signing_address,
            false,
            Some(ProviderFilter::Near),
            caller,
            true,
        )
        .await
    }

    async fn get_ita_attestation_token(
        &self,
        query: ItaTokenQuery,
    ) -> Result<ItaTokenResponse, AttestationError> {
        self.create_ita_attestation_token(query).await
    }
}
