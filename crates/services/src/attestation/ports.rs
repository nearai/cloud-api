use crate::attestation::ita::{ItaTokenQuery, ItaTokenResponse};
use crate::attestation::models::{
    AttestationError, AttestationReport, ChatSignature, SignatureLookupResult, SignatureOwner,
    SignatureRequest,
};
use crate::models::ModelCaller;
use async_trait::async_trait;
use inference_providers::ProviderFilter;

#[async_trait]
pub trait AttestationServiceTrait: Send + Sync {
    /// Get a stored chat signature by id, whichever workspace stored it, so
    /// any API key can verify it. When none is stored, the caller's own
    /// client disconnect (decided by the platform from the caller's key) is
    /// reported as `STREAM_DISCONNECTED`.
    /// signing_algo: Optional signing algorithm ("ed25519" or "ecdsa"), defaults to "ecdsa" if None.
    async fn get_chat_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<SignatureLookupResult, AttestationError>;

    /// Fetch signature from provider and store it in the database for `owner`.
    /// This should be called when a completion finishes
    async fn store_chat_signature_from_provider(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
    ) -> Result<(), AttestationError>;

    /// Fetch and store provider signatures before a stream sends `[DONE]`.
    /// Implementations may reserve part of the caller's finalization deadline
    /// to persist partial fetches; background callers use the method above.
    async fn store_stream_chat_signature_from_provider(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
    ) -> Result<(), AttestationError> {
        self.store_chat_signature_from_provider(owner, chat_id)
            .await
    }

    /// Store a chat signature directly over gateway-emitted bytes.
    /// Creates a signature with text format "request_hash:response_hash"
    /// and stores both ECDSA and ED25519 signatures for `owner`.
    async fn store_chat_signature(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        request_hash: String,
        response_hash: String,
    ) -> Result<(), AttestationError>;

    /// Store a gateway chat signature and then release the provider-pool
    /// signature-fetch routing pin for `chat_id`, mirroring the lifecycle
    /// ownership of [`Self::store_chat_signature_from_provider`]. This is for
    /// callers that own both operations, such as non-streaming response
    /// rewrites; stream lifecycle cleanup is owned by `InterceptStream`.
    async fn store_chat_signature_and_unpin(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        request_hash: String,
        response_hash: String,
    ) -> Result<(), AttestationError> {
        let result = self
            .store_chat_signature(owner, chat_id, request_hash, response_hash)
            .await;
        self.release_chat_signature_pin(chat_id).await;
        result
    }

    /// Release the provider-pool signature-fetch routing pin for `chat_id`
    /// without storing a signature — the errored-stream path, where there is
    /// nothing to sign but the pin still has to be dropped. Default no-op for
    /// implementations without a provider pool (mocks).
    async fn release_chat_signature_pin(&self, _chat_id: &str) {}

    /// Store a response signature directly (for response streams)
    /// Creates a signature with text format "request_hash:response_hash"
    /// Stores both ECDSA and ED25519 signatures for `owner`
    async fn store_response_signature(
        &self,
        owner: SignatureOwner,
        response_id: &str,
        request_hash: String,
        response_hash: String,
    ) -> Result<(), AttestationError>;

    /// Fetch a hardware attestation report.
    ///
    /// `provider_filter`: when `Some`, only the matching provider (NEAR fleet or 3P source) is queried.
    /// `None` keeps the existing behaviour (first successful provider wins).
    ///
    /// `caller`: who asks. A `model` the caller may not use is reported as
    /// `UnknownModel`, like a name that does not exist.
    #[allow(clippy::too_many_arguments)]
    async fn get_attestation_report(
        &self,
        model: Option<String>,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
        provider_filter: Option<ProviderFilter>,
        caller: ModelCaller,
    ) -> Result<AttestationReport, AttestationError>;

    async fn get_ephemeral_attestation_report(
        &self,
        model: String,
        _signing_algo: String,
        _nonce: String,
        _signing_address: Option<String>,
        _caller: ModelCaller,
    ) -> Result<AttestationReport, AttestationError> {
        Err(AttestationError::UnknownModel(model))
    }

    /// Intel Trust Authority tokens for the gateway and, when the query names
    /// one, a model. Served to the public: the model is resolved for an
    /// anonymous caller, so an unlisted model is reported as `UnknownModel`.
    async fn get_ita_attestation_token(
        &self,
        query: ItaTokenQuery,
    ) -> Result<ItaTokenResponse, AttestationError>;
}

/// Chat-signature storage. Every row is stored with its [`SignatureOwner`] in
/// the same statement, and reads match owner, id and algorithm together.
#[async_trait]
pub trait AttestationRepository: Send + Sync {
    /// Store or replace one signature for `owner`. A row with the same id and
    /// algorithm that belongs to another owner, or has no owner, is left
    /// unchanged and the call fails with [`AttestationError::OwnerConflict`].
    async fn add_chat_signature(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signature: ChatSignature,
    ) -> Result<(), AttestationError>;

    /// Store several signatures for one chat id. Backends that can write them
    /// in a single statement should override this; the default stores them
    /// one by one and stops at the first failure.
    async fn add_chat_signatures(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signatures: Vec<ChatSignature>,
    ) -> Result<(), AttestationError> {
        for signature in signatures {
            self.add_chat_signature(owner, chat_id, signature).await?;
        }
        Ok(())
    }

    /// [`Self::add_chat_signatures`] under the short deadline of a write that has a
    /// fallback (the usage message). A backend with no such deadline stores as usual.
    ///
    /// `request` names the request and attempt whose usage event bills `chat_id`, when the
    /// response is metered; a backend that keeps no such link ignores it.
    async fn add_chat_signatures_bounded(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signatures: Vec<ChatSignature>,
        _request: Option<SignatureRequest>,
    ) -> Result<(), AttestationError> {
        self.add_chat_signatures(owner, chat_id, signatures).await
    }

    /// The signature stored for `chat_id`, whatever its owner, including rows
    /// stored before owners were recorded.
    async fn get_chat_signature(
        &self,
        chat_id: &str,
        signing_algo: &str,
    ) -> Result<ChatSignature, AttestationError>;
}
