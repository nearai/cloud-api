//! Signature fetches over a new verified connection to a pinned backend index.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const CHAT: &str = "synthetic-chat";

/// Hands out clients that resolve the rotation host of index 0 to `server` and
/// mark every request with their own number, in order of creation. Calls from
/// `fail_from_call` on fail verification.
struct NumberingVerifier {
    server: std::net::SocketAddr,
    calls: AtomicUsize,
    fail_from_call: Option<usize>,
}

#[async_trait::async_trait]
impl crate::BackendVerifier for NumberingVerifier {
    async fn create_verified_client(
        &self,
        _base_url: &str,
    ) -> Result<reqwest::Client, crate::BackendVerifyError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_from_call.is_some_and(|from| call >= from) {
            return Err(crate::BackendVerifyError::Other("not verified".into()));
        }
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-client", call.to_string().parse().unwrap());
        Ok(reqwest::Client::builder()
            .resolve("glm-i0.mock.test", self.server)
            .default_headers(headers)
            .build()
            .unwrap())
    }
}

/// Answers a signature whose address is the number of the client that asked.
async fn signature_server() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/signature/{CHAT}")))
        .respond_with(|request: &wiremock::Request| {
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "text": "synthetic", "signature": "0xsig",
                "signing_address": request.headers["x-client"].to_str().unwrap(),
                "signing_algo": "ecdsa",
            }))
        })
        .mount(&server)
        .await;
    server
}

fn provider_for(
    target: std::net::SocketAddr,
    fail_from_call: Option<usize>,
    control_timeout_seconds: i64,
) -> (Provider, Arc<NumberingVerifier>) {
    let verifier = Arc::new(NumberingVerifier {
        server: target,
        calls: AtomicUsize::new(0),
        fail_from_call,
    });
    let provider = Provider::new_with_verifier(
        Config {
            base_url: format!("http://glm.mock.test:{}", target.port()),
            api_key: None,
            completion_timeout_seconds: 5,
            control_timeout_seconds,
        },
        Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap)),
        verifier.clone(),
    );
    provider.set_backend_count(2);
    provider
        .fleet
        .signature_rotation
        .lock()
        .unwrap()
        .insert(CHAT.to_string(), 0);
    (provider, verifier)
}

#[tokio::test]
async fn a_new_connection_reaches_the_pinned_index_and_leaves_the_pooled_client() {
    let server = signature_server().await;
    let (provider, verifier) = provider_for(*server.address(), None, 5);
    provider.fleet.get_or_verify_index_client(0).await.unwrap();
    assert_eq!(verifier.calls.load(Ordering::SeqCst), 1);

    let recovered = provider
        .get_signature_on_new_connection(CHAT, Some("ecdsa".into()), 0)
        .await
        .unwrap();
    assert_eq!(recovered.signing_address, "1", "answered by a new client");
    assert_eq!(verifier.calls.load(Ordering::SeqCst), 2);

    // The pooled client was not replaced by the new one.
    let pooled = provider
        .get_signature(CHAT, Some("ecdsa".into()))
        .await
        .unwrap();
    assert_eq!(pooled.signing_address, "0");
    assert_eq!(verifier.calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_new_connection_that_fails_verification_fails_the_fetch() {
    let server = signature_server().await;
    let (provider, _) = provider_for(*server.address(), Some(1), 5);
    provider.fleet.get_or_verify_index_client(0).await.unwrap();

    let result = provider
        .get_signature_on_new_connection(CHAT, Some("ecdsa".into()), 0)
        .await;
    assert!(result.is_err());
    // No fallback to the pooled client or the general one.
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn timeout_transport_and_status_failures_are_distinct_errors() {
    let fetch = |provider: Provider| async move {
        provider
            .get_signature_on_new_connection(CHAT, Some("ecdsa".into()), 0)
            .await
            .unwrap_err()
    };

    let slow = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(3)))
        .mount(&slow)
        .await;
    let (provider, _) = provider_for(*slow.address(), None, 1);
    assert!(matches!(
        fetch(provider).await,
        CompletionError::Timeout { .. }
    ));

    let failing = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&failing)
        .await;
    let (provider, _) = provider_for(*failing.address(), None, 5);
    assert!(matches!(
        fetch(provider).await,
        CompletionError::HttpError {
            status_code: 500,
            ..
        }
    ));

    // A closed port: the connection is refused.
    let closed = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let (provider, _) = provider_for(closed, None, 5);
    assert!(matches!(
        fetch(provider).await,
        CompletionError::CompletionError(_)
    ));
}
