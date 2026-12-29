//! Signature fetches over a new verified connection to a pinned backend index.

use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use wiremock::matchers::{method, path, query_param};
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

/// Answers a signature of the asked algorithm whose address is the number of
/// the client that asked.
async fn signature_server() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/signature/{CHAT}")))
        .respond_with(|request: &wiremock::Request| {
            ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "text": "synthetic", "signature": "0xsig",
                "signing_address": request.headers["x-client"].to_str().unwrap(),
                "signing_algo": request
                    .url
                    .query_pairs()
                    .find(|(key, _)| key == "signing_algo")
                    .unwrap()
                    .1,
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

const ALGOS: [&str; 2] = ["ecdsa", "ed25519"];

/// The results of one new-connection fetch of `algos`, in the order of `algos`.
async fn fetch_on_new_connection(
    provider: &Provider,
    algos: &[&'static str],
    deadline: Duration,
) -> Vec<Result<ChatSignature, CompletionError>> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    provider
        .get_signatures_on_new_connection(
            CHAT,
            algos,
            0,
            tokio::time::Instant::now() + deadline,
            tx,
        )
        .await;
    let mut delivered = Vec::new();
    while let Ok(item) = rx.try_recv() {
        delivered.push(item);
    }
    algos
        .iter()
        .map(|algo| {
            let at = delivered.iter().position(|(a, _)| a == algo).unwrap();
            delivered.swap_remove(at).1
        })
        .collect()
}

async fn fetch_both(
    provider: &Provider,
    deadline: Duration,
) -> Vec<Result<ChatSignature, CompletionError>> {
    fetch_on_new_connection(provider, &ALGOS, deadline).await
}

#[tokio::test]
async fn one_new_connection_serves_all_algorithms_and_leaves_the_pooled_client() {
    let server = signature_server().await;
    let (provider, verifier) = provider_for(*server.address(), None, 5);
    provider.fleet.get_or_verify_index_client(0).await.unwrap();
    assert_eq!(verifier.calls.load(Ordering::SeqCst), 1);

    let recovered = fetch_both(&provider, Duration::from_secs(5)).await;
    assert_eq!(recovered.len(), 2);
    for (result, algo) in recovered.into_iter().zip(ALGOS) {
        let signature = result.unwrap();
        assert_eq!(signature.signing_algo, algo);
        assert_eq!(signature.signing_address, "1", "answered by the new client");
    }
    assert_eq!(verifier.calls.load(Ordering::SeqCst), 2, "one connection");

    // The pooled client was not replaced by the new one.
    let pooled = provider
        .get_signature(CHAT, Some("ecdsa".into()))
        .await
        .unwrap();
    assert_eq!(pooled.signing_address, "0");
    assert_eq!(verifier.calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_new_connection_that_fails_verification_fails_every_fetch() {
    let server = signature_server().await;
    let (provider, _) = provider_for(*server.address(), Some(1), 5);
    provider.fleet.get_or_verify_index_client(0).await.unwrap();

    let results = fetch_both(&provider, Duration::from_secs(5)).await;
    assert!(results.len() == 2 && results.iter().all(Result::is_err));
    // No fallback to the pooled client or the general one.
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn a_new_connection_takes_no_verification_permit() {
    let server = signature_server().await;
    let (provider, verifier) = provider_for(*server.address(), None, 5);
    let semaphore = &provider.fleet.verification_semaphore;
    semaphore.forget_permits(semaphore.available_permits());

    let results = fetch_both(&provider, Duration::from_secs(5)).await;
    assert!(results.iter().all(Result::is_ok));
    assert_eq!(verifier.calls.load(Ordering::SeqCst), 1);
    assert_eq!(semaphore.available_permits(), 0);
}

#[tokio::test]
async fn a_new_connection_respects_an_active_channel_binding_backoff() {
    let server = signature_server().await;
    let (provider, verifier) = provider_for(*server.address(), None, 5);
    *provider.fleet.channel_binding_failed_at[0].lock().unwrap() =
        Some(tokio::time::Instant::now());

    let results = fetch_both(&provider, Duration::from_secs(5)).await;
    assert!(results.iter().all(Result::is_err));
    assert_eq!(verifier.calls.load(Ordering::SeqCst), 0, "no attestation");
}

#[tokio::test]
async fn a_stalled_algorithm_does_not_discard_the_other() {
    let server = signature_server().await;
    Mock::given(method("GET"))
        .and(query_param("signing_algo", "ed25519"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(3)))
        .with_priority(1)
        .mount(&server)
        .await;
    let (provider, _) = provider_for(*server.address(), None, 5);

    let mut results = fetch_both(&provider, Duration::from_millis(500))
        .await
        .into_iter();
    assert!(results.next().unwrap().is_ok());
    assert!(matches!(
        results.next().unwrap(),
        Err(CompletionError::Timeout { .. })
    ));
}

#[tokio::test]
async fn timeout_transport_and_status_failures_are_distinct_errors() {
    let fetch = |provider: Provider| async move {
        fetch_on_new_connection(&provider, &["ecdsa"], Duration::from_secs(10))
            .await
            .remove(0)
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
