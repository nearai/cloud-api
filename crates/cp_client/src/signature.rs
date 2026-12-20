//! Chat-signature reads, served by cloud-platform's
//! `GET /v1/internal/chat-signatures/{chat_id}` when the client is configured.
//!
//! The caller's API key scopes stored signature lookups to its organization.
//! A key from another workspace in the same organization can read the signature.
//!
//! The read is sent with the caller's own key ([`with_caller_credential`]),
//! never the service key, and fails when no caller key is in scope.
//!
//! A miss is a 200 whose `signature` is null. It maps to `SignatureNotFound`,
//! or to `StreamDisconnected` when the platform reports that the caller's own
//! stream for the id ended with a client disconnect (`client_disconnected`,
//! scoped to the key's organization and workspace by the platform). Signature
//! reads are not cached. When cloud-platform cannot answer (any client error),
//! the read fails: it is never reported as a miss, and there is no local read.
//!
//! Retry: this is the only call that retries, and only because it is an
//! idempotent read that clients fetch right after a stream ends, when a
//! transient platform blip would otherwise fail verification. A connect error,
//! a timeout or a 5xx is retried once, immediately (no sleep, no backoff), so a
//! read makes at most two calls, each under the signature read timeout
//! (`CLOUD_PLATFORM_SIGNATURE_READ_TIMEOUT_MS`, default 500 ms; the whole read is
//! bounded by twice that timeout). A miss, a 4xx answer and an
//! open breaker are final and make no second call; each attempt counts against
//! the breaker, so a retry into a breaker the first failure just opened is
//! refused. After two failures the read fails. Writes are never retried.
//!
//! Writes go to cloud-platform too (`PUT /v1/internal/chat-signatures`), with the
//! caller's own key, and never to the local database. A write with no caller key
//! in scope fails. The write is made before the response ends, so it runs under
//! its own short deadline (`CLOUD_PLATFORM_SIGNATURE_WRITE_TIMEOUT_MS`, default
//! 250 ms) inside the client call: a timeout is a `CpError::Timeout` that the
//! `SignatureWrite` breaker counts, and an open breaker fails at once. The
//! platform stores a signature once per chat id and algorithm and answers a
//! repeat with 204, so a write that lands after its deadline is harmless.
//!
//! [`with_caller_credential`]: super::client::with_caller_credential

use std::sync::Arc;

use async_trait::async_trait;
use reqwest::{Method, StatusCode};
use serde::Deserialize;
use services::attestation::models::{
    AttestationError, ChatSignature, SignatureKind, SignatureOwner, SignatureRequest,
};
use services::attestation::ports::AttestationRepository;

use super::client::{current_caller_credential, CallType, CpClient, CpError, Credential};

/// `GET /v1/internal/chat-signatures/{chat_id}` body. On a miss the platform
/// adds `client_disconnected` for the caller's own stream; any other field is
/// not read.
#[derive(Debug, Deserialize)]
struct SignatureLookupDto {
    #[serde(default)]
    signature: Option<SignatureDto>,
    /// Absent on a hit and from a platform that predates it (read as false).
    #[serde(default)]
    client_disconnected: Option<bool>,
}

impl SignatureLookupDto {
    /// Whether the caller's own stream ended with a client disconnect, as the
    /// platform's flag says; absent is false.
    fn client_disconnected(&self) -> bool {
        self.client_disconnected.unwrap_or(false)
    }
}

#[derive(Debug, Deserialize)]
struct SignatureDto {
    text: String,
    signature: String,
    signing_address: String,
    signing_algo: String,
    #[serde(default)]
    signature_kind: Option<WireKind>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
enum WireKind {
    ProviderTee,
    Gateway,
    /// A kind added in a later contract: its provenance is unknown, so it is
    /// surfaced as absent rather than guessed.
    #[serde(other)]
    Unknown,
}

impl SignatureDto {
    fn into_signature(self) -> ChatSignature {
        let signature_kind = match self.signature_kind {
            Some(WireKind::ProviderTee) => Some(SignatureKind::ProviderTee),
            Some(WireKind::Gateway) => Some(SignatureKind::Gateway),
            Some(WireKind::Unknown) | None => None,
        };
        ChatSignature {
            text: self.text,
            signature: self.signature,
            signing_address: self.signing_address,
            signing_algo: self.signing_algo,
            signature_kind,
        }
    }
}

/// The chat-signature adapter: reads and writes go to cloud-platform, and only there.
pub struct ChatSignatureReads {
    client: Arc<CpClient>,
}

impl ChatSignatureReads {
    pub fn new(client: Arc<CpClient>) -> Self {
        Self { client }
    }

    /// Stores `signatures` of `chat_id` for the caller in scope.
    ///
    /// `deadline` bounds the call; with `None` the configured write timeout does.
    async fn put(
        &self,
        chat_id: &str,
        signatures: &[ChatSignature],
        request: Option<SignatureRequest>,
        deadline: Option<std::time::Duration>,
    ) -> Result<(), CpError> {
        let token = current_caller_credential().ok_or(CpError::NoCallerCredential)?;
        let body = serde_json::Value::Array(
            signatures
                .iter()
                .map(|signature| {
                    let mut row = serde_json::json!({
                        "chat_id": chat_id,
                        "signing_algo": signature.signing_algo,
                        "text": signature.text,
                        "signature": signature.signature,
                        "signing_address": signature.signing_address,
                    });
                    // Both or neither: the ids of the usage event that bills the chat.
                    if let Some(request) = request {
                        row["request_id"] = request.request_id.to_string().into();
                        row["attempt"] = request.attempt.into();
                    }
                    if let Some(kind) = signature.signature_kind {
                        row["signature_kind"] = match kind {
                            SignatureKind::ProviderTee => "provider_tee",
                            SignatureKind::Gateway => "gateway",
                        }
                        .into();
                    }
                    row
                })
                .collect(),
        );
        let response = self
            .client
            .send_with_deadline(
                CallType::SignatureWrite,
                Method::PUT,
                &["v1", "internal", "chat-signatures"],
                &[],
                Credential::Caller(&token),
                Some(&body),
                // The deadline lives in the call, so a timeout is counted by the breaker.
                deadline,
            )
            .await?;
        if response.status.is_success() {
            Ok(())
        } else {
            Err(CpError::Status(response.status))
        }
    }

    /// The platform's answer for `chat_id`: a stored signature or a miss.
    ///
    /// A transient failure (see [`is_transient`]) is retried once, at once, with
    /// the same caller key. Only this idempotent read is retried: writes and
    /// every other call type go out once.
    async fn remote(
        &self,
        chat_id: &str,
        signing_algo: &str,
    ) -> Result<SignatureLookupDto, CpError> {
        let token = current_caller_credential().ok_or(CpError::NoCallerCredential)?;
        match self.remote_once(&token, chat_id, signing_algo).await {
            Err(error) if is_transient(&error) => {
                self.remote_once(&token, chat_id, signing_algo).await
            }
            result => result,
        }
    }

    /// One `GET` of the signature, through the call type's breaker and deadline.
    async fn remote_once(
        &self,
        token: &str,
        chat_id: &str,
        signing_algo: &str,
    ) -> Result<SignatureLookupDto, CpError> {
        let response = self
            .client
            .send_with_deadline(
                CallType::SignatureRead,
                Method::GET,
                &["v1", "internal", "chat-signatures", chat_id],
                &[("signing_algo", signing_algo)],
                Credential::Caller(token),
                None,
                Some(self.client.signature_read_timeout()),
            )
            .await?;
        if response.status != StatusCode::OK {
            return Err(CpError::Status(response.status));
        }
        response.json()
    }
}

/// Whether a failed signature read may be retried: the platform did not answer
/// (connect error, timeout) or answered 5xx. A 4xx or other non-200 answer, an
/// open breaker, a body that is too large or cannot be decoded, or a missing
/// credential is final. A miss is a 200 and never reaches here.
fn is_transient(error: &CpError) -> bool {
    match error {
        CpError::Timeout | CpError::ConnectTimeout | CpError::Transport => true,
        CpError::Status(status) => status.is_server_error(),
        _ => false,
    }
}

/// A failed write as the repository reports it. A 4xx answer is a refusal by the platform
/// and has its own kind; every other kind is the client's.
fn write_error(error: CpError) -> AttestationError {
    let kind = match &error {
        CpError::Status(status) if status.is_client_error() => "refused",
        other => other.kind(),
    };
    AttestationError::InternalError(kind.to_string())
}

/// A failed read as the repository reports it. A platform that did not answer (timeout,
/// connect error, open breaker) is `Unavailable`; every other failure is internal.
fn read_error(error: CpError) -> AttestationError {
    match error {
        CpError::Timeout | CpError::ConnectTimeout | CpError::Transport | CpError::BreakerOpen => {
            AttestationError::Unavailable(error.kind().to_string())
        }
        other => AttestationError::InternalError(other.kind().to_string()),
    }
}

fn not_found(chat_id: &str, signing_algo: &str) -> AttestationError {
    AttestationError::SignatureNotFound(format!("{chat_id}:{signing_algo}"))
}

#[async_trait]
impl AttestationRepository for ChatSignatureReads {
    async fn add_chat_signature(
        &self,
        owner: SignatureOwner,
        chat_id: &str,
        signature: ChatSignature,
    ) -> Result<(), AttestationError> {
        self.add_chat_signatures(owner, chat_id, vec![signature])
            .await
    }

    async fn add_chat_signatures(
        &self,
        _owner: SignatureOwner,
        chat_id: &str,
        signatures: Vec<ChatSignature>,
    ) -> Result<(), AttestationError> {
        // The platform takes the owner from the caller's key. A write with nothing to fall
        // back to keeps the configured write timeout.
        self.put(chat_id, &signatures, None, None)
            .await
            .map_err(write_error)
    }

    async fn add_chat_signatures_bounded(
        &self,
        _owner: SignatureOwner,
        chat_id: &str,
        signatures: Vec<ChatSignature>,
        request: Option<SignatureRequest>,
    ) -> Result<(), AttestationError> {
        // The write runs before the final byte of the response, so it gets the short
        // signature deadline. Nothing falls back to it: the caller retries once and counts
        // a failure as a dropped signature.
        self.put(
            chat_id,
            &signatures,
            request,
            Some(self.client.signature_write_timeout()),
        )
        .await
        .map_err(write_error)
    }

    async fn get_chat_signature(
        &self,
        chat_id: &str,
        signing_algo: &str,
    ) -> Result<ChatSignature, AttestationError> {
        let lookup = self
            .remote(chat_id, signing_algo)
            .await
            .map_err(read_error)?;
        if lookup.signature.is_none() && lookup.client_disconnected() {
            return Err(AttestationError::StreamDisconnected);
        }
        match lookup.signature {
            Some(signature) => Ok(signature.into_signature()),
            None => Err(not_found(chat_id, signing_algo)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::client::tests::{client, test_config};
    use super::super::client::with_caller_credential;
    use super::super::config::CpClientConfig;
    use super::*;
    use serde_json::json;
    use wiremock::matchers::{any, header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const CALLER_KEY: &str = "sk-caller";

    fn reads(server: &MockServer) -> ChatSignatureReads {
        ChatSignatureReads::new(Arc::new(client(server)))
    }

    /// A read made inside an API-key request, with the caller's key in scope.
    async fn read(
        adapter: &ChatSignatureReads,
        chat_id: &str,
        signing_algo: &str,
    ) -> Result<ChatSignature, AttestationError> {
        with_caller_credential(
            CALLER_KEY.to_string(),
            adapter.get_chat_signature(chat_id, signing_algo),
        )
        .await
    }

    fn found_body() -> serde_json::Value {
        json!({
            "signature": {
                "chat_id": "chatcmpl-1",
                "signing_algo": "ecdsa",
                "text": "a:b",
                "signature": "0xsig",
                "signing_address": "0xaddr",
                "signature_kind": "gateway"
            },
            "stop_reason": null
        })
    }

    #[tokio::test]
    async fn on_maps_a_found_row() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/internal/chat-signatures/chatcmpl-1"))
            .and(query_param("signing_algo", "ecdsa"))
            .and(header("authorization", "Bearer sk-caller"))
            .respond_with(ResponseTemplate::new(200).set_body_json(found_body()))
            .expect(1)
            .mount(&server)
            .await;
        let signature = read(&reads(&server), "chatcmpl-1", "ecdsa").await.unwrap();
        assert_eq!(signature.signature_kind, Some(SignatureKind::Gateway));
        assert_eq!(signature.signing_address, "0xaddr");
    }

    #[tokio::test]
    async fn a_null_signature_is_a_miss() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/internal/chat-signatures/chatcmpl-9"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "signature": null,
                "stop_reason": null
            })))
            .expect(1)
            .mount(&server)
            .await;
        let error = read(&reads(&server), "chatcmpl-9", "ecdsa")
            .await
            .unwrap_err();
        assert!(matches!(error, AttestationError::SignatureNotFound(_)));
    }

    /// The lookup already applied the caller's access scope. An optional
    /// `owner_scoped` field does not change how the client decodes the answer.
    #[tokio::test]
    async fn a_found_answer_is_used_whatever_its_scope_flag() {
        for owner_scoped in [None, Some(false), Some(true)] {
            let server = MockServer::start().await;
            let mut body = found_body();
            if let Some(flag) = owner_scoped {
                body["owner_scoped"] = json!(flag);
            }
            Mock::given(any())
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
                .expect(1)
                .mount(&server)
                .await;
            let signature = read(&reads(&server), "chatcmpl-1", "ecdsa").await.unwrap();
            assert_eq!(
                signature.signature, "0xsig",
                "owner_scoped = {owner_scoped:?}"
            );
        }
    }

    #[tokio::test]
    async fn without_the_caller_key_cloud_platform_is_not_asked_and_the_read_fails() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_json(found_body()))
            .expect(0)
            .mount(&server)
            .await;
        let error = reads(&server)
            .get_chat_signature("chatcmpl-1", "ecdsa")
            .await
            .unwrap_err();
        assert!(matches!(error, AttestationError::InternalError(_)));
    }

    fn owner() -> SignatureOwner {
        SignatureOwner {
            gateway_profile: None,
            organization_id: uuid::Uuid::new_v4(),
            workspace_id: uuid::Uuid::new_v4(),
        }
    }

    fn gateway_signature() -> ChatSignature {
        ChatSignature {
            text: "a:b".into(),
            signature: "0xsig".into(),
            signing_address: "0xaddr".into(),
            signing_algo: "ecdsa".into(),
            signature_kind: Some(SignatureKind::Gateway),
        }
    }

    #[tokio::test]
    async fn a_write_goes_to_the_platform_with_the_caller_key() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/v1/internal/chat-signatures"))
            .and(header("authorization", "Bearer sk-caller"))
            .respond_with(ResponseTemplate::new(204))
            .expect(1)
            .mount(&server)
            .await;
        let adapter = reads(&server);
        with_caller_credential(
            CALLER_KEY.to_string(),
            adapter.add_chat_signatures(owner(), "resp_1", vec![gateway_signature()]),
        )
        .await
        .unwrap();
        let requests = server.received_requests().await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body[0]["chat_id"], "resp_1");
        assert_eq!(body[0]["signature_kind"], "gateway");
    }

    #[tokio::test]
    async fn a_bounded_write_names_the_request_and_attempt_of_its_usage_event_or_neither() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .and(path("/v1/internal/chat-signatures"))
            .respond_with(ResponseTemplate::new(204))
            .mount(&server)
            .await;
        let adapter = reads(&server);
        let request_id = uuid::Uuid::new_v4();
        let request = SignatureRequest {
            request_id,
            attempt: 2,
        };
        for request in [Some(request), None] {
            with_caller_credential(
                CALLER_KEY.to_string(),
                adapter.add_chat_signatures_bounded(
                    owner(),
                    "resp_1",
                    vec![gateway_signature(), gateway_signature()],
                    request,
                ),
            )
            .await
            .unwrap();
        }
        let bodies: Vec<serde_json::Value> = server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .map(|r| serde_json::from_slice(&r.body).unwrap())
            .collect();
        for row in bodies[0].as_array().unwrap() {
            assert_eq!(row["request_id"], request_id.to_string());
            assert_eq!(row["attempt"], 2);
        }
        for row in bodies[1].as_array().unwrap() {
            assert!(row.get("request_id").is_none() && row.get("attempt").is_none());
        }
    }

    #[tokio::test]
    async fn a_write_without_a_caller_key_or_after_a_platform_error_fails() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .respond_with(ResponseTemplate::new(422))
            .mount(&server)
            .await;
        let adapter = reads(&server);
        assert!(adapter
            .add_chat_signatures(owner(), "resp_1", vec![gateway_signature()])
            .await
            .is_err());
        assert!(with_caller_credential(
            CALLER_KEY.to_string(),
            adapter.add_chat_signatures(owner(), "resp_1", vec![gateway_signature()]),
        )
        .await
        .is_err());
    }

    #[tokio::test]
    async fn an_unknown_kind_is_surfaced_as_absent() {
        let server = MockServer::start().await;
        let mut body = found_body();
        body["signature"]["signature_kind"] = json!("a_future_kind");
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&server)
            .await;
        let signature = read(&reads(&server), "chatcmpl-1", "ecdsa").await.unwrap();
        assert_eq!(signature.signature_kind, None);
    }

    #[tokio::test]
    async fn reads_are_not_cached() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_json(found_body()))
            .expect(2)
            .mount(&server)
            .await;
        let adapter = reads(&server);
        read(&adapter, "chatcmpl-1", "ecdsa").await.unwrap();
        read(&adapter, "chatcmpl-1", "ecdsa").await.unwrap();
    }

    fn miss_body(extra: serde_json::Value) -> serde_json::Value {
        let mut body = json!({"signature": null, "stop_reason": null});
        for (key, value) in extra.as_object().unwrap() {
            body[key] = value.clone();
        }
        body
    }

    async fn miss(body: serde_json::Value) -> AttestationError {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .expect(1)
            .mount(&server)
            .await;
        read(&reads(&server), "chatcmpl-9", "ecdsa")
            .await
            .unwrap_err()
    }

    #[tokio::test]
    async fn a_miss_with_the_disconnect_flag_is_a_stream_disconnect() {
        let error = miss(miss_body(json!({
            "stop_reason": "client_disconnect",
            "client_disconnected": true
        })))
        .await;
        assert!(matches!(error, AttestationError::StreamDisconnected));
    }

    #[tokio::test]
    async fn only_the_flag_decides_a_disconnect() {
        let error = miss(miss_body(json!({
            "stop_reason": "client_disconnect",
            "client_disconnected": false
        })))
        .await;
        assert!(matches!(error, AttestationError::SignatureNotFound(_)));
    }

    #[tokio::test]
    async fn a_miss_without_the_flag_is_not_a_disconnect() {
        let error = miss(miss_body(json!({"stop_reason": "client_disconnect"}))).await;
        assert!(matches!(error, AttestationError::SignatureNotFound(_)));
    }

    #[tokio::test]
    async fn a_hit_is_never_a_disconnect() {
        let mut body = found_body();
        body["client_disconnected"] = json!(true);
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&server)
            .await;
        let signature = read(&reads(&server), "chatcmpl-1", "ecdsa").await.unwrap();
        assert_eq!(signature.signature, "0xsig");
    }

    /// Mounts one 503 (consumed first) and then `second` for every later call.
    async fn first_503_then(server: &MockServer, second: ResponseTemplate) {
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(1)
            .expect(1)
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .respond_with(second)
            .expect(1)
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn an_unavailable_cloud_platform_is_an_error_not_a_miss_after_one_retry() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(503))
            .expect(2)
            .mount(&server)
            .await;
        let error = read(&reads(&server), "chatcmpl-1", "ecdsa")
            .await
            .unwrap_err();
        assert!(matches!(error, AttestationError::InternalError(_)));
    }

    #[tokio::test]
    async fn a_transient_5xx_is_retried_once_with_the_callers_key() {
        let server = MockServer::start().await;
        first_503_then(
            &server,
            ResponseTemplate::new(200).set_body_json(found_body()),
        )
        .await;
        let signature = read(&reads(&server), "chatcmpl-1", "ecdsa").await.unwrap();
        assert_eq!(signature.signature, "0xsig");
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 2);
        for request in &requests {
            assert_eq!(
                request.headers.get("authorization").unwrap(),
                "Bearer sk-caller"
            );
        }
    }

    #[tokio::test]
    async fn a_5xx_then_a_miss_is_a_miss_and_a_5xx_then_a_disconnect_is_a_disconnect() {
        let server = MockServer::start().await;
        first_503_then(
            &server,
            ResponseTemplate::new(200).set_body_json(miss_body(json!({}))),
        )
        .await;
        let error = read(&reads(&server), "chatcmpl-9", "ecdsa")
            .await
            .unwrap_err();
        assert!(matches!(error, AttestationError::SignatureNotFound(_)));

        let server = MockServer::start().await;
        first_503_then(
            &server,
            ResponseTemplate::new(200)
                .set_body_json(miss_body(json!({"client_disconnected": true}))),
        )
        .await;
        let error = read(&reads(&server), "chatcmpl-9", "ecdsa")
            .await
            .unwrap_err();
        assert!(matches!(error, AttestationError::StreamDisconnected));
    }

    #[tokio::test]
    async fn signature_reads_use_their_own_deadline_and_other_reads_keep_the_read_timeout() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(found_body())
                    .set_delay(std::time::Duration::from_millis(300)),
            )
            .mount(&server)
            .await;
        let config = CpClientConfig {
            read_timeout: std::time::Duration::from_millis(1500),
            signature_read_timeout: std::time::Duration::from_millis(60),
            breaker_failures: 100,
            ..test_config()
        };
        let client = Arc::new(CpClient::new(&server.uri(), None, &config, None).unwrap());
        let adapter = ChatSignatureReads::new(client.clone());

        // Two attempts at the short deadline: far below one attempt at the read timeout.
        let started = std::time::Instant::now();
        let error = read(&adapter, "chatcmpl-9", "ecdsa").await.unwrap_err();
        assert!(matches!(error, AttestationError::Unavailable(kind) if kind == "timeout"));
        assert!(started.elapsed() < std::time::Duration::from_millis(280));

        // The same slow answer is fine for another read call, which keeps the read timeout.
        let response = client
            .send(
                CallType::CatalogRead,
                Method::GET,
                &["v1", "internal", "chat-signatures", "x"],
                &[],
                Credential::Caller(CALLER_KEY),
                None,
            )
            .await
            .expect("a catalog read waits for its slower answer");
        assert_eq!(response.status, StatusCode::OK);
    }

    #[tokio::test]
    async fn a_stalled_platform_then_an_open_breaker_are_unavailable_not_internal() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(found_body())
                    .set_delay(std::time::Duration::from_millis(300)),
            )
            .mount(&server)
            .await;
        let config = CpClientConfig {
            signature_read_timeout: std::time::Duration::from_millis(40),
            breaker_failures: 2,
            breaker_open: std::time::Duration::from_secs(60),
            ..test_config()
        };
        let adapter = ChatSignatureReads::new(Arc::new(
            CpClient::new(&server.uri(), None, &config, None).unwrap(),
        ));
        // Both attempts time out and open the breaker.
        let first = read(&adapter, "chatcmpl-9", "ecdsa").await.unwrap_err();
        assert!(matches!(first, AttestationError::Unavailable(kind) if kind == "timeout"));
        // The next read is refused without a call.
        let second = read(&adapter, "chatcmpl-9", "ecdsa").await.unwrap_err();
        assert!(matches!(second, AttestationError::Unavailable(kind) if kind == "breaker_open"));
    }

    #[tokio::test]
    async fn a_platform_server_error_stays_internal() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(503))
            .mount(&server)
            .await;
        let error = read(&reads(&server), "chatcmpl-9", "ecdsa")
            .await
            .unwrap_err();
        assert!(matches!(error, AttestationError::InternalError(kind) if kind == "status"));
    }

    #[tokio::test]
    async fn a_timeout_is_retried_once() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(found_body())
                    .set_delay(std::time::Duration::from_millis(1500)),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_json(found_body()))
            .expect(1)
            .mount(&server)
            .await;
        let signature = read(&reads(&server), "chatcmpl-1", "ecdsa").await.unwrap();
        assert_eq!(signature.signature, "0xsig");
    }

    #[tokio::test]
    async fn a_miss_or_a_client_error_is_never_retried() {
        for status in [200, 400, 401, 403, 404, 422] {
            let server = MockServer::start().await;
            let template = if status == 200 {
                ResponseTemplate::new(200).set_body_json(miss_body(json!({})))
            } else {
                ResponseTemplate::new(status)
            };
            Mock::given(any())
                .respond_with(template)
                .expect(1)
                .mount(&server)
                .await;
            let error = read(&reads(&server), "chatcmpl-9", "ecdsa")
                .await
                .unwrap_err();
            if status == 200 {
                assert!(matches!(error, AttestationError::SignatureNotFound(_)));
            } else {
                assert!(
                    matches!(error, AttestationError::InternalError(_)),
                    "{status}"
                );
            }
            assert_eq!(server.received_requests().await.unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn an_open_breaker_is_not_retried() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&server)
            .await;
        let config = CpClientConfig {
            breaker_failures: 1,
            breaker_open: std::time::Duration::from_secs(60),
            ..test_config()
        };
        let adapter = ChatSignatureReads::new(Arc::new(
            CpClient::new(&server.uri(), None, &config, None).unwrap(),
        ));
        // The first failure opens the breaker, so the retry is refused: one call.
        assert!(read(&adapter, "chatcmpl-1", "ecdsa").await.is_err());
        // Already open: no call at all.
        assert!(read(&adapter, "chatcmpl-1", "ecdsa").await.is_err());
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_write_is_never_retried() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&server)
            .await;
        let adapter = reads(&server);
        assert!(with_caller_credential(
            CALLER_KEY.to_string(),
            adapter.add_chat_signatures(owner(), "resp_1", vec![gateway_signature()]),
        )
        .await
        .is_err());
    }

    #[tokio::test]
    async fn a_write_past_its_deadline_times_out_and_the_breaker_counts_it() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .respond_with(
                ResponseTemplate::new(204).set_delay(std::time::Duration::from_millis(600)),
            )
            .mount(&server)
            .await;
        let config = CpClientConfig {
            signature_write_timeout: std::time::Duration::from_millis(60),
            breaker_failures: 1,
            breaker_open: std::time::Duration::from_secs(60),
            ..test_config()
        };
        let client = Arc::new(CpClient::new(&server.uri(), None, &config, None).unwrap());
        let adapter = ChatSignatureReads::new(client.clone());
        let started = std::time::Instant::now();
        let result = with_caller_credential(
            CALLER_KEY.to_string(),
            adapter.add_chat_signatures_bounded(owner(), "resp_1", vec![gateway_signature()], None),
        )
        .await;
        assert!(matches!(result, Err(AttestationError::InternalError(kind)) if kind == "timeout"));
        // The default write timeout is 1 s: only the signature deadline ends this early.
        assert!(started.elapsed() < std::time::Duration::from_millis(400));
        // A timeout is a breaker failure, so the next write is refused without a call.
        assert_eq!(
            client.breaker_state(CallType::SignatureWrite),
            super::super::client::BreakerState::Open
        );
        let again = with_caller_credential(
            CALLER_KEY.to_string(),
            adapter.add_chat_signatures_bounded(owner(), "resp_1", vec![gateway_signature()], None),
        )
        .await;
        assert!(
            matches!(again, Err(AttestationError::InternalError(kind)) if kind == "breaker_open")
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_write_with_no_fallback_keeps_the_write_timeout_not_the_short_deadline() {
        let server = MockServer::start().await;
        Mock::given(method("PUT"))
            .respond_with(
                ResponseTemplate::new(204).set_delay(std::time::Duration::from_millis(300)),
            )
            .mount(&server)
            .await;
        // The default write timeout is 1 s, the short deadline 250 ms: the write takes 300.
        let config = test_config();
        assert!(config.signature_write_timeout < std::time::Duration::from_millis(300));
        let adapter = ChatSignatureReads::new(Arc::new(
            CpClient::new(&server.uri(), None, &config, None).unwrap(),
        ));
        with_caller_credential(
            CALLER_KEY.to_string(),
            adapter.add_chat_signatures(owner(), "resp_1", vec![gateway_signature()]),
        )
        .await
        .expect("a direct write has the write timeout");
        let bounded = with_caller_credential(
            CALLER_KEY.to_string(),
            adapter.add_chat_signatures_bounded(owner(), "resp_2", vec![gateway_signature()], None),
        )
        .await;
        assert!(matches!(bounded, Err(AttestationError::InternalError(kind)) if kind == "timeout"));
    }

    #[tokio::test]
    async fn a_refused_write_is_told_from_a_failing_platform() {
        for (status, kind) in [(401, "refused"), (422, "refused"), (503, "status")] {
            let server = MockServer::start().await;
            Mock::given(method("PUT"))
                .respond_with(ResponseTemplate::new(status))
                .mount(&server)
                .await;
            let result = with_caller_credential(
                CALLER_KEY.to_string(),
                reads(&server).add_chat_signatures_bounded(
                    owner(),
                    "resp_1",
                    vec![gateway_signature()],
                    None,
                ),
            )
            .await;
            assert!(
                matches!(&result, Err(AttestationError::InternalError(k)) if k == kind),
                "{status}: {result:?}"
            );
        }
    }

    #[test]
    fn only_a_missing_answer_or_a_5xx_is_transient() {
        assert!(is_transient(&CpError::Timeout));
        assert!(is_transient(&CpError::Transport));
        assert!(is_transient(&CpError::Status(StatusCode::BAD_GATEWAY)));
        assert!(!is_transient(&CpError::Status(StatusCode::NOT_FOUND)));
        assert!(!is_transient(&CpError::Status(StatusCode::UNAUTHORIZED)));
        for error in [
            CpError::BreakerOpen,
            CpError::Decode,
            CpError::TooLarge,
            CpError::NoCallerCredential,
            CpError::InvalidRequest,
            CpError::Overloaded,
        ] {
            assert!(!is_transient(&error), "{}", error.kind());
        }
    }

    #[tokio::test]
    async fn a_timed_out_read_is_an_error_not_a_miss() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(found_body())
                    .set_delay(std::time::Duration::from_millis(1500)),
            )
            .mount(&server)
            .await;
        let error = read(&reads(&server), "chatcmpl-1", "ecdsa")
            .await
            .unwrap_err();
        assert!(matches!(error, AttestationError::Unavailable(_)));
    }
}
