//! Gateway receipts over the original request and final Privacy response bytes.
use super::*;

pub(super) struct PrivacyIdentity {
    pub response_id: Option<String>,
    pub inference_id: Uuid,
    /// The id minted for the queue sink; `inference_id` is then this.
    pub minted_inference_id: Option<Uuid>,
}

impl PrivacyIdentity {
    /// The identity of a response: its usage record gets a fresh inference id when a
    /// usage queue is installed.
    pub fn from_response(bytes: &[u8]) -> Self {
        Self::from_response_minted(bytes, services::usage_sink::mint())
    }

    fn from_response_minted(bytes: &[u8], minted_inference_id: Option<Uuid>) -> Self {
        #[derive(serde::Deserialize)]
        struct Identity {
            id: Option<String>,
        }
        let response_id = serde_json::from_slice::<Identity>(bytes)
            .ok()
            .and_then(|value| value.id)
            // Usage stores provider_request_id in VARCHAR(255). Do not let
            // malformed metadata break otherwise usable classification data.
            .filter(|id| !id.is_empty() && id.len() <= 255 && !id.chars().any(char::is_control));
        let inference_id = minted_inference_id.unwrap_or_else(|| {
            response_id
                .as_deref()
                .map(hash_inference_id_to_uuid)
                .unwrap_or_else(Uuid::new_v4)
        });
        Self {
            response_id,
            inference_id,
            minted_inference_id,
        }
    }
}

pub(super) struct PrivacyResponse {
    pub identity: PrivacyIdentity,
    pub request_hash: String,
    pub body: Bytes,
}

/// After inference has completed, persist usage and the receipt independently
/// of the caller's lifetime. Privacy does not pin a provider for signature
/// fetching: even a TEE classifier currently exposes no per-response signing
/// contract here, and redact signs bytes rewritten by this gateway.
pub(super) async fn finalize(
    state: AppState,
    api_key: AuthenticatedApiKey,
    model_id: Uuid,
    model_name: String,
    endpoint: PrivacyEndpoint,
    tokens: i64,
    served: PrivacyResponse,
) -> Response {
    // The finalizer runs in its own task: the receipt write needs the caller's key.
    let caller_credential = services::caller_credential::current_caller_credential();
    services::detached::spawn_tracked(
        services::caller_credential::with_optional_caller_credential(
            caller_credential,
            async move {
                // With a usage queue the receipt is stored first: it leaves in the usage message
                // of this response.
                let receipts_first = services::usage_sink::carries_signatures();
                if receipts_first {
                    store_receipt(&state, &api_key, endpoint, &served).await;
                }
                if let Err(response) = settle_privacy_usage(
                    &state,
                    &api_key,
                    model_id,
                    &model_name,
                    endpoint,
                    tokens,
                    &served.identity,
                )
                .await
                {
                    return response;
                }
                if !receipts_first {
                    store_receipt(&state, &api_key, endpoint, &served).await;
                }
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json")
                    .header(
                        HEADER_INFERENCE_ID,
                        served.identity.inference_id.to_string(),
                    )
                    .header(header::ACCESS_CONTROL_EXPOSE_HEADERS, HEADER_INFERENCE_ID)
                    .body(Body::from(served.body))
                    .unwrap_or_else(|_| finalization_error())
            },
        ),
    )
    .await
    .unwrap_or_else(|_| finalization_error())
}

async fn store_receipt(
    state: &AppState,
    api_key: &AuthenticatedApiKey,
    endpoint: PrivacyEndpoint,
    served: &PrivacyResponse,
) {
    if let Some(id) = served.identity.response_id.as_deref() {
        let stored = tokio::time::timeout(
            SIGNATURE_STORE_TIMEOUT,
            state.attestation_service.store_chat_signature(
                api_key.signature_owner(),
                id,
                served.request_hash.clone(),
                hex::encode(Sha256::digest(&served.body)),
            ),
        )
        .await;
        if !matches!(stored, Ok(Ok(()))) {
            // Never include upstream response content or error payloads.
            // A receipt failure must not trigger another inference call.
            tracing::error!(
                endpoint = endpoint.label(),
                "Privacy gateway signature storage failed or timed out"
            );
        }
    } else {
        tracing::warn!(
            endpoint = endpoint.label(),
            "Privacy response has no valid ID; gateway receipt unavailable"
        );
    }
}

fn finalization_error() -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        ResponseJson(ErrorResponse::new(
            "Failed to finalize privacy response".to_string(),
            "server_error".to_string(),
        )),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_preserves_upstream_id_and_derives_billing_id() {
        let id = "privacy-upstream-123";
        let identity =
            PrivacyIdentity::from_response(br#"{ "data":[], "id":"privacy-upstream-123" }"#);
        assert_eq!(identity.response_id.as_deref(), Some(id));
        assert_eq!(identity.inference_id, hash_inference_id_to_uuid(id));
    }

    #[test]
    fn a_usage_queue_exposes_and_records_one_minted_id() {
        let body = br#"{"data":[],"id":"privacy-upstream-123"}"#;
        // No queue installed: the id derived from the upstream id.
        let db = PrivacyIdentity::from_response(body);
        assert_eq!(db.minted_inference_id, None);
        assert_eq!(
            db.inference_id,
            hash_inference_id_to_uuid("privacy-upstream-123")
        );

        services::usage_sink::install_from_config(
            services::usage_sink::UsageSinkConfig {
                max_attempts: 1,
                queue_url: "queue-location".into(),
                credentials_url: "http://127.0.0.1:9912".into(),
                region: "us-east-1".into(),
            },
            Arc::new(services::usage_sink::MemorySink::default()),
            Arc::new(services::metrics::capturing::CapturingMetricsService::new()),
        );
        let queued = PrivacyIdentity::from_response(body);
        services::usage_sink::uninstall();
        // The header and the usage record both read this one id; the receipt key stays
        // the upstream id.
        assert_eq!(queued.minted_inference_id, Some(queued.inference_id));
        assert_ne!(
            queued.inference_id,
            hash_inference_id_to_uuid("privacy-upstream-123")
        );
        assert_eq!(queued.response_id.as_deref(), Some("privacy-upstream-123"));
    }

    #[test]
    fn invalid_ids_do_not_become_receipt_keys_or_break_billing() {
        for body in [
            b"{}".to_vec(),
            b"not json".to_vec(),
            br#"{"id":null}"#.to_vec(),
            br#"{"id":123}"#.to_vec(),
            br#"{"id":""}"#.to_vec(),
            br#"{"id":"bad\nvalue"}"#.to_vec(),
            br#"{"id":"first","id":"second"}"#.to_vec(),
            serde_json::to_vec(&serde_json::json!({"id":"x".repeat(256)})).unwrap(),
        ] {
            let identity = PrivacyIdentity::from_response(&body);
            assert!(identity.response_id.is_none());
            assert_eq!(identity.inference_id.get_version_num(), 4);
        }
    }
}
