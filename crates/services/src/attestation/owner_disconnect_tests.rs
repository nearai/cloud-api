//! A missing signature is reported as `STREAM_DISCONNECTED` only when the
//! repository says the caller's own stream ended with a client disconnect
//! (`AttestationError::StreamDisconnected`; the platform decides it from the
//! caller's key). Any other miss is not found, and a repository failure is
//! returned as a failure, never as a miss.

use std::sync::Arc;

use async_trait::async_trait;
use config::ExternalProvidersConfig;
use inference_providers::mock::MockProvider;

use super::{
    chat_signature_lifecycle_tests::{lifecycle_service, owner},
    chat_signatures::{SIGNATURE_UNSUPPORTED, STREAM_DISCONNECTED},
    models::{ChatSignature, SignatureLookupResult, SignatureOwner},
    ports::{AttestationRepository, AttestationServiceTrait},
    AttestationError,
};
use crate::inference_provider_pool::InferenceProviderPool;

/// A repository with no signature that answers every read with one miss.
struct MissRepository(fn(&str) -> AttestationError);

#[async_trait]
impl AttestationRepository for MissRepository {
    async fn add_chat_signature(
        &self,
        _owner: SignatureOwner,
        _chat_id: &str,
        _signature: ChatSignature,
    ) -> Result<(), AttestationError> {
        Ok(())
    }

    async fn get_chat_signature(
        &self,
        _owner: SignatureOwner,
        chat_id: &str,
        _signing_algo: &str,
    ) -> Result<ChatSignature, AttestationError> {
        Err((self.0)(chat_id))
    }
}

fn disconnected(_: &str) -> AttestationError {
    AttestationError::StreamDisconnected
}

fn not_found(chat_id: &str) -> AttestationError {
    AttestationError::SignatureNotFound(chat_id.to_string())
}

fn failed(_: &str) -> AttestationError {
    AttestationError::InternalError("platform_unavailable".to_string())
}

fn empty_pool() -> Arc<InferenceProviderPool> {
    Arc::new(InferenceProviderPool::new(
        None,
        ExternalProvidersConfig::default(),
    ))
}

fn service(miss: fn(&str) -> AttestationError) -> super::AttestationService {
    lifecycle_service(Arc::new(MissRepository(miss)), empty_pool())
}

#[tokio::test]
async fn a_disconnected_stream_without_a_signature_is_stream_disconnected() {
    let service = service(disconnected);
    for algo in [None, Some("ecdsa".to_string()), Some("ED25519".to_string())] {
        match service
            .get_chat_signature(owner(), "chatcmpl-1", algo)
            .await
        {
            Ok(SignatureLookupResult::Unavailable { error_code, .. }) => {
                assert_eq!(error_code, STREAM_DISCONNECTED);
            }
            other => panic!("expected STREAM_DISCONNECTED, got {other:?}"),
        }
    }
}

#[tokio::test]
async fn a_miss_that_is_not_a_disconnect_is_not_found() {
    match service(not_found)
        .get_chat_signature(owner(), "chatcmpl-2", None)
        .await
    {
        Err(AttestationError::SignatureNotFound(_)) => {}
        other => panic!("expected SignatureNotFound, got {other:?}"),
    }
}

#[tokio::test]
async fn a_repository_failure_is_a_failure_not_a_miss() {
    match service(failed)
        .get_chat_signature(owner(), "chatcmpl-3", None)
        .await
    {
        Err(AttestationError::InternalError(_)) => {}
        other => panic!("expected the repository failure, got {other:?}"),
    }
}

#[tokio::test]
async fn the_owner_can_read_a_stored_signature() {
    let chat_id = "chatcmpl-signed";
    let repository =
        Arc::new(super::chat_signature_lifecycle_tests::RecordingRepository::default());
    let service = lifecycle_service(repository, empty_pool());
    service
        .store_chat_signature(owner(), chat_id, "req".to_string(), "resp".to_string())
        .await
        .expect("gateway signature stored");

    match service.get_chat_signature(owner(), chat_id, None).await {
        Ok(SignatureLookupResult::Found(signature)) => {
            assert_eq!(signature.text, "req:resp");
        }
        other => panic!("expected the stored signature, got {other:?}"),
    }
}

#[tokio::test]
async fn a_provider_without_signatures_is_unsupported_even_for_a_disconnect() {
    let chat_id = "chatcmpl-pinned-unsupported-disconnect";
    let pool = empty_pool();
    let provider = Arc::new(MockProvider::new().with_chat_signature_support(false));
    pool.store_chat_id_mapping(chat_id.to_string(), provider)
        .await;
    let service = lifecycle_service(Arc::new(MissRepository(disconnected)), pool);

    match service.get_chat_signature(owner(), chat_id, None).await {
        Ok(SignatureLookupResult::Unavailable { error_code, .. }) => {
            assert_eq!(error_code, SIGNATURE_UNSUPPORTED);
        }
        other => panic!("expected SIGNATURE_UNSUPPORTED, got {other:?}"),
    }
}
