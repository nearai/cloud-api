use super::e2ee::test_support::{
    instance_keypair, instance_open_request, instance_seal_response, instance_stream,
};
use super::evidence::InstanceEvidence;
use super::verifier_port::VerifiedInstanceInfo;
use super::*;
use crate::attested::nearai::encryption_headers::MODEL_PUB_KEY;
use std::sync::Mutex;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockGuard, MockServer, Request, ResponseTemplate};

#[derive(Default)]
struct RecordingVerifier {
    calls: Mutex<Vec<(String, String)>>,
    reject: bool,
    reject_after_first: bool,
    pause_first: Option<Arc<tokio::sync::Barrier>>,
    generation: std::sync::atomic::AtomicU64,
}

#[async_trait]
impl ChutesInstanceVerifier for RecordingVerifier {
    fn pins_generation(&self) -> u64 {
        self.generation.load(std::sync::atomic::Ordering::SeqCst)
    }

    async fn attest_instance(
        &self,
        evidence: &InstanceEvidence,
        boot_nonce: &str,
        e2e_pubkey: &str,
        _chute_id: &str,
        _config_id: Option<&str>,
    ) -> Result<VerifiedInstanceInfo, String> {
        assert_eq!(boot_nonce.len(), 64);
        let call_count = {
            let mut calls = self.calls.lock().unwrap();
            calls.push((evidence.instance_id.clone(), e2e_pubkey.to_string()));
            calls.len()
        };
        if call_count == 1 {
            if let Some(barrier) = &self.pause_first {
                barrier.wait().await;
                barrier.wait().await;
            }
        }
        if self.reject || (self.reject_after_first && call_count > 1) {
            return Err("test attestation rejection".to_string());
        }
        Ok(VerifiedInstanceInfo {
            instance_id: evidence.instance_id.clone(),
            e2e_pubkey: e2e_pubkey.to_string(),
            measurement_config: "test".into(),
            tcb_status: "UpToDate".into(),
            gpu_verdict: "PASS".into(),
        })
    }
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn discovery(instances: &[(&str, &str)], nonce_expires_in: u64) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "nonce_expires_in": nonce_expires_in,
        "instances": instances.iter().map(|(id, key)| json!({
            "instance_id": id, "e2e_pubkey": key, "nonces": [format!("nonce-{id}")]
        })).collect::<Vec<_>>()
    }))
}

async fn fixture(
    instances: &[(&str, &str)],
    verifier: Arc<RecordingVerifier>,
) -> (Provider, MockServer) {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "upstream", "chute_id": "chute"}]
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/e2e/instances/chute"))
        .respond_with(discovery(instances, 120))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/chutes/chute/evidence"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "evidence": instances.iter().map(|(id, _)| json!({
                "instance_id": id, "quote": "test", "certificate": "test"
            })).collect::<Vec<_>>()
        })))
        .mount(&server)
        .await;
    let provider = Provider::new(
        Config::new("synthetic-test-key".into(), "upstream".into(), 5)
            .with_canonical_id("model")
            .with_streaming(true)
            .with_hosts(server.uri(), server.uri()),
        verifier,
    )
    .unwrap();
    (provider, server)
}

async fn mount_invoke(
    server: &MockServer,
    instance_id: &'static str,
    instance_dk: ml_kem::DecapsulationKey768,
    streaming: bool,
) -> MockGuard {
    Mock::given(method("POST"))
        .and(path("/e2e/invoke"))
        .respond_with(move |request: &Request| {
            assert_eq!(request.headers["X-Instance-Id"], instance_id);
            assert_eq!(request.headers["X-Chute-Id"], "chute");
            assert_eq!(
                request.headers["X-E2E-Nonce"],
                format!("nonce-{instance_id}")
            );
            assert_eq!(request.headers["X-E2E-Stream"], streaming.to_string());
            // Successful decryption proves encapsulation used the selected key.
            let (body, response_key) = instance_open_request(&instance_dk, &request.body);
            assert_eq!(body["model"], "upstream");
            assert_eq!(body["stream"], streaming);
            assert!(body.get(MODEL_PUB_KEY).is_none());
            invoke_reply(&response_key, streaming)
        })
        .expect(1)
        .mount_as_scoped(server)
        .await
}

/// An empty completion sealed to the client's response key.
fn invoke_reply(response_key: &[u8], streaming: bool) -> ResponseTemplate {
    if streaming {
        let (init, frame) = instance_stream(response_key, b"data: [DONE]");
        ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(format!(
                "data: {}\n\ndata: {}\n\n",
                json!({"e2e_init": b64(&init)}),
                json!({"e2e": b64(&frame)})
            ))
    } else {
        ResponseTemplate::new(200).set_body_bytes(instance_seal_response(
            response_key,
            &json!({"id": "chat-test", "object": "chat.completion", "created": 0,
                    "model": "upstream", "choices": [],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}),
        ))
    }
}

async fn chat(
    provider: &Provider,
    key: Option<&str>,
    streaming: bool,
) -> Result<(), CompletionError> {
    let params: ChatCompletionParams =
        serde_json::from_value(json!({"model": "model", "messages": [], "stream": streaming}))
            .unwrap();
    send_chat(provider, params, key, streaming).await
}

async fn send_chat(
    provider: &Provider,
    mut params: ChatCompletionParams,
    key: Option<&str>,
    streaming: bool,
) -> Result<(), CompletionError> {
    if let Some(key) = key {
        params.extra.insert(MODEL_PUB_KEY.into(), json!(key));
    }
    if streaming {
        let mut stream = provider
            .chat_completion_stream(params, "test".into())
            .await?;
        let mut done = false;
        while let Some(event) = stream.next().await {
            done |= event?.is_done_marker();
        }
        assert!(done);
    } else {
        let response = provider.chat_completion(params, "test".into()).await?;
        assert_eq!(response.response.model, "model");
    }
    Ok(())
}

#[tokio::test]
async fn pinned_chat_verifies_encrypts_and_invokes_only_the_matching_key() {
    for streaming in [false, true] {
        let (dk, pk) = instance_keypair();
        let key = b64(&pk);
        let (_, other_pk) = instance_keypair();
        let verifier = Arc::new(RecordingVerifier::default());
        let (provider, server) = fixture(
            &[("other", &b64(&other_pk)), ("pinned", &format!(" {key} "))],
            verifier.clone(),
        )
        .await;
        let _invoke = mount_invoke(&server, "pinned", dk, streaming).await;
        chat(&provider, Some(&key), streaming).await.unwrap();
        assert_eq!(*verifier.calls.lock().unwrap(), [("pinned".into(), key)]);
    }
}

/// Sends what the Responses path builds (our user id, `store: true`,
/// `metadata`) plus client copies of `store` and `metadata` (and of `user`
/// when given), and returns the plaintext the instance decrypted, i.e. the
/// body before E2EE.
async fn decrypted_chat_body(streaming: bool, client_user: Option<&str>) -> Value {
    let (dk, pk) = instance_keypair();
    let key = b64(&pk);
    let verifier = Arc::new(RecordingVerifier::default());
    let (provider, server) = fixture(&[("pinned", &key)], verifier).await;
    let bodies = Arc::new(Mutex::new(Vec::new()));
    let seen = bodies.clone();
    Mock::given(method("POST"))
        .and(path("/e2e/invoke"))
        .respond_with(move |request: &Request| {
            let (body, response_key) = instance_open_request(&dk, &request.body);
            seen.lock().unwrap().push(body);
            invoke_reply(&response_key, streaming)
        })
        .expect(1)
        .mount(&server)
        .await;
    let mut params: ChatCompletionParams = serde_json::from_value(json!({
        "model": "model", "messages": [], "stream": streaming,
        "user": "00000000-0000-4000-8000-000000000001",
        "store": true, "metadata": {"ticket": "synthetic"}
    }))
    .unwrap();
    params.extra.insert("store".into(), json!(true));
    params
        .extra
        .insert("metadata".into(), json!({"client": "synthetic"}));
    if let Some(user) = client_user {
        params.extra.insert("user".into(), json!(user));
    }
    send_chat(&provider, params, Some(&key), streaming)
        .await
        .unwrap();
    let body = bodies.lock().unwrap().pop().unwrap();
    assert_eq!(body["model"], "upstream");
    body
}

#[tokio::test]
async fn chat_body_sends_no_user_store_or_metadata() {
    for streaming in [false, true] {
        let body = decrypted_chat_body(streaming, None).await;
        for field in ["user", "store", "metadata"] {
            assert!(body.get(field).is_none(), "{field} reached Chutes");
        }
    }
}

#[tokio::test]
async fn chat_body_keeps_the_clients_own_user() {
    for streaming in [false, true] {
        let body = decrypted_chat_body(streaming, Some("client-end-user")).await;
        assert_eq!(body["user"], "client-end-user");
    }
}

#[tokio::test]
async fn multiple_instances_with_the_same_key_remain_eligible() {
    let (dk, pk) = instance_keypair();
    let key = b64(&pk);
    let verifier = Arc::new(RecordingVerifier::default());
    let (provider, _server) = fixture(&[("first", &key), ("second", &key)], verifier.clone()).await;
    let body = json!({"model": "upstream", "messages": []});
    let first = provider
        .verify_and_prepare(&body, Some(&key))
        .await
        .unwrap();
    let second = provider
        .verify_and_prepare(&body, Some(&key))
        .await
        .unwrap();
    assert_ne!(first.instance_id, second.instance_id);
    for prepared in [first, second] {
        assert!(["first", "second"].contains(&prepared.instance_id.as_str()));
        let (decrypted, _) = instance_open_request(&dk, &prepared.blob);
        assert_eq!(decrypted["model"], "upstream");
    }
    let calls = verifier.calls.lock().unwrap();
    assert_eq!(calls.len(), 2);
    assert!(calls.iter().all(|(_, verified_key)| verified_key == &key));
}

#[tokio::test]
async fn unknown_or_case_changed_pin_never_verifies_or_invokes_another_key() {
    let (_, pk) = instance_keypair();
    let key = b64(&pk);
    let (_, unknown_pk) = instance_keypair();
    let changed_case = key.to_ascii_lowercase();
    assert_ne!(changed_case, key);
    for streaming in [false, true] {
        let verifier = Arc::new(RecordingVerifier::default());
        let (provider, server) = fixture(&[("other", &key)], verifier.clone()).await;
        for unknown in [b64(&unknown_pk), changed_case.clone()] {
            assert!(matches!(
                chat(&provider, Some(&unknown), streaming).await,
                Err(CompletionError::NoPubKeyProvider(_))
            ));
        }
        assert!(verifier.calls.lock().unwrap().is_empty());
        assert!(server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .all(|r| { !r.url.path().contains("evidence") && r.url.path() != "/e2e/invoke" }));
    }
}

#[tokio::test]
async fn discovery_refreshes_when_only_other_keys_have_cached_nonces() {
    for streaming in [false, true] {
        let (dk, pk) = instance_keypair();
        let key = b64(&pk);
        let (provider, server) = fixture(&[("pinned", &key)], Arc::default()).await;
        *provider.chute_cache("chute").lock().await = CachedInstances {
            instances: vec![client::E2eInstance {
                instance_id: "other".into(),
                e2e_pubkey: b64(&[42; 1184]),
                nonces: vec!["unused".into()],
                config_id: None,
            }],
            expires_at: std::time::Instant::now() + std::time::Duration::from_secs(60),
            generation: 1,
        };
        let _invoke = mount_invoke(&server, "pinned", dk, streaming).await;
        chat(&provider, Some(&key), streaming).await.unwrap();
    }
}

#[tokio::test]
async fn key_rotation_fails_closed_but_unconstrained_chat_can_use_the_new_key() {
    for streaming in [false, true] {
        let (old_dk, old_pk) = instance_keypair();
        let old_key = b64(&old_pk);
        let (new_dk, new_pk) = instance_keypair();
        let new_key = b64(&new_pk);
        let verifier = Arc::new(RecordingVerifier::default());
        let (provider, server) = fixture(&[("pinned", &old_key)], verifier.clone()).await;
        {
            let _invoke = mount_invoke(&server, "pinned", old_dk, streaming).await;
            chat(&provider, Some(&old_key), streaming).await.unwrap();
        }
        // The old key's only nonce was consumed. The next request must refresh
        // discovery, where the SAME instance id now advertises a different key.
        Mock::given(path("/e2e/instances/chute"))
            .respond_with(discovery(&[("pinned", &new_key)], 120))
            .with_priority(1)
            .mount(&server)
            .await;
        assert!(matches!(
            chat(&provider, Some(&old_key), streaming).await,
            Err(CompletionError::NoPubKeyProvider(_))
        ));
        assert_eq!(verifier.calls.lock().unwrap().len(), 1);
        let _invoke = mount_invoke(&server, "pinned", new_dk, streaming).await;
        chat(&provider, None, streaming).await.unwrap();
        assert_eq!(verifier.calls.lock().unwrap()[1].1, new_key);
    }
}

#[tokio::test]
async fn matching_key_does_not_bypass_attestation() {
    for streaming in [false, true] {
        let (_, pk) = instance_keypair();
        let key = b64(&pk);
        let verifier = Arc::new(RecordingVerifier {
            reject: true,
            ..Default::default()
        });
        let (provider, server) = fixture(
            &[("pinned", &key), ("other", &b64(&[42; 1184]))],
            verifier.clone(),
        )
        .await;
        assert!(matches!(
            chat(&provider, Some(&key), streaming).await,
            Err(CompletionError::CompletionError(_))
        ));
        assert_eq!(*verifier.calls.lock().unwrap(), [("pinned".into(), key)]);
        assert!(server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .all(|r| r.url.path() != "/e2e/invoke"));
    }
}

#[tokio::test]
async fn nonce_consumption_rechecks_key_after_concurrent_cache_rotation() {
    let (provider, _server) = fixture(&[], Arc::default()).await;
    *provider.chute_cache("chute").lock().await = CachedInstances {
        instances: vec![client::E2eInstance {
            instance_id: "same-id".into(),
            e2e_pubkey: "new-key".into(),
            nonces: vec!["new-nonce".into()],
            config_id: None,
        }],
        expires_at: std::time::Instant::now() + std::time::Duration::from_secs(60),
        generation: 1,
    };
    assert!(provider
        .take_nonce("chute", "same-id", "old-key")
        .await
        .unwrap()
        .is_none());
    assert_eq!(
        provider
            .take_nonce("chute", "same-id", "new-key")
            .await
            .unwrap()
            .map(|nonce| nonce.token)
            .as_deref(),
        Some("new-nonce")
    );
}

#[tokio::test]
async fn expired_batch_stops_candidate_verification_and_remains_retryable() {
    for streaming in [false, true] {
        let (_, pk) = instance_keypair();
        let key = b64(&pk);
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let verifier = Arc::new(RecordingVerifier {
            pause_first: Some(barrier.clone()),
            reject_after_first: true,
            ..Default::default()
        });
        // Whichever candidate is selected first verifies successfully. A later
        // rejection must not replace the retryable expired-batch error.
        let (provider, server) =
            fixture(&[("first", &key), ("second", &key)], verifier.clone()).await;
        let expire_during_verification = async {
            barrier.wait().await;
            provider.chute_cache("chute").lock().await.expires_at = std::time::Instant::now();
            barrier.wait().await;
        };
        let (result, ()) = tokio::join!(
            chat(&provider, Some(&key), streaming),
            expire_during_verification
        );
        assert!(matches!(
            result,
            Err(CompletionError::HttpError {
                status_code: 503,
                ..
            })
        ));
        assert_eq!(verifier.calls.lock().unwrap().len(), 1);
        assert!(server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .all(|r| r.url.path() != "/e2e/invoke"));

        // The next attempt refreshes rather than consuming the expired token.
        provider.discover_cached("chute", Some(&key)).await.unwrap();
        assert!(provider
            .take_nonce("chute", "first", &key)
            .await
            .unwrap()
            .is_some());
        assert_eq!(
            server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .filter(|r| r.url.path() == "/e2e/instances/chute")
                .count(),
            2
        );
    }
}

#[tokio::test]
async fn short_nonce_lifetime_can_still_serve_a_chat() {
    for streaming in [false, true] {
        let (dk, pk) = instance_keypair();
        let key = b64(&pk);
        let (provider, server) = fixture(&[("pinned", &key)], Arc::default()).await;
        Mock::given(path("/e2e/instances/chute"))
            .respond_with(discovery(&[("pinned", &key)], 3))
            .with_priority(1)
            .expect(1)
            .mount(&server)
            .await;
        let _invoke = mount_invoke(&server, "pinned", dk, streaming).await;
        chat(&provider, Some(&key), streaming).await.unwrap();
    }
}

#[tokio::test]
async fn discovery_that_exhausts_the_nonce_lifetime_skips_attestation() {
    // A one-second batch is usable for half a second.
    futures_util::future::join_all([false, true].map(|streaming| async move {
        let (_, pk) = instance_keypair();
        let key = b64(&pk);
        let verifier = Arc::new(RecordingVerifier::default());
        let (provider, server) = fixture(&[("pinned", &key)], verifier.clone()).await;
        Mock::given(path("/e2e/instances/chute"))
            .respond_with(
                discovery(&[("pinned", &key)], 1).set_delay(std::time::Duration::from_millis(600)),
            )
            .with_priority(1)
            .expect(1)
            .mount(&server)
            .await;
        assert!(matches!(
            chat(&provider, Some(&key), streaming).await,
            Err(CompletionError::HttpError {
                status_code: 503,
                ..
            })
        ));
        assert!(verifier.calls.lock().unwrap().is_empty());
        assert!(server.received_requests().await.unwrap().iter().all(|r| {
            r.url.path() != "/chutes/chute/evidence" && r.url.path() != "/e2e/invoke"
        }));
    }))
    .await;
}

#[tokio::test]
async fn rejected_nonce_discards_remaining_batch_and_reverifies_before_retry() {
    for streaming in [false, true] {
        let (dk, pk) = instance_keypair();
        let key = b64(&pk);
        let verifier = Arc::new(RecordingVerifier::default());
        let (provider, server) = fixture(&[("pinned", &key)], verifier.clone()).await;
        // Keep a second token in the rejected batch: retry must refresh
        // discovery, not simply pop another token from the same batch.
        Mock::given(path("/e2e/instances/chute"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "nonce_expires_in": 120,
                "instances": [{"instance_id": "pinned", "e2e_pubkey": key,
                               "nonces": ["stale-unused", "stale-rejected"]}]
            })))
            .with_priority(1)
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/e2e/invoke"))
            .and(header("X-E2E-Nonce", "stale-rejected"))
            .respond_with(ResponseTemplate::new(403).set_body_json(json!({
                "detail": availability::NONCE_REJECTED_DETAIL
            })))
            .expect(1)
            .mount(&server)
            .await;
        assert!(matches!(
            chat(&provider, Some(&key), streaming).await,
            Err(CompletionError::HttpError {
                status_code: 503,
                is_external: true,
                ..
            })
        ));

        let _invoke = mount_invoke(&server, "pinned", dk, streaming).await;
        chat(&provider, Some(&key), streaming).await.unwrap();
        assert_eq!(
            *verifier.calls.lock().unwrap(),
            [("pinned".into(), key.clone()), ("pinned".into(), key)]
        );
        assert_eq!(
            server
                .received_requests()
                .await
                .unwrap()
                .iter()
                .filter(|r| r.url.path() == "/e2e/instances/chute")
                .count(),
            2
        );
    }
}

#[tokio::test]
async fn late_nonce_rejection_does_not_invalidate_a_refreshed_batch() {
    let (_, pk) = instance_keypair();
    let key = b64(&pk);
    let (provider, _server) = fixture(&[("pinned", &key)], Arc::default()).await;
    let prepared = provider
        .verify_and_prepare(&json!({}), Some(&key))
        .await
        .unwrap();
    // Another request refreshes the drained pool while the first invoke is in flight.
    provider.discover_cached("chute", Some(&key)).await.unwrap();
    let error = provider
        .handle_invoke_error(
            "Chutes /e2e/invoke",
            "chute",
            "pinned",
            &prepared.nonce,
            client::ChutesClientError::Status {
                status: 403,
                body: json!({"detail": availability::NONCE_REJECTED_DETAIL}).to_string(),
            },
        )
        .await;
    assert!(matches!(
        error,
        CompletionError::HttpError {
            status_code: 503,
            ..
        }
    ));
    let nonce = provider
        .take_nonce("chute", "pinned", &key)
        .await
        .unwrap()
        .unwrap();
    assert!(nonce.generation > prepared.nonce.generation);
}

#[tokio::test]
async fn concurrent_requests_share_verification_until_expiry() {
    let (_, pk) = instance_keypair();
    let key = b64(&pk);
    let verifier = Arc::new(RecordingVerifier::default());
    let (provider, server) = fixture(&[("instance", &key)], verifier.clone()).await;
    Mock::given(method("GET")).and(path("/e2e/instances/chute"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "nonce_expires_in":120, "instances":[{"instance_id":"instance","e2e_pubkey":key,"nonces":["a","b","c"]}]
        }))).with_priority(1).mount(&server).await;
    let body = json!({});
    let (first, second) = tokio::join!(
        provider.verify_and_prepare(&body, None),
        provider.verify_and_prepare(&body, None)
    );
    assert_ne!(first.unwrap().nonce.token, second.unwrap().nonce.token);
    assert_eq!(verifier.calls.lock().unwrap().len(), 1);
    let slot = provider
        .verified
        .lock()
        .unwrap()
        .values()
        .next()
        .unwrap()
        .clone();
    if let Verification::Success(start, _, _) = &mut *slot.lock().await {
        *start -= VERIFICATION_TTL;
    } else {
        panic!("expected a successful verification");
    }
    provider.verify_and_prepare(&body, None).await.unwrap();
    assert_eq!(verifier.calls.lock().unwrap().len(), 2);
    assert_eq!(
        server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .filter(|r| r.url.path() == "/chutes/chute/evidence")
            .count(),
        2
    );
}

#[tokio::test]
async fn a_verdict_from_an_older_pins_generation_is_not_reused() {
    let (_, pk) = instance_keypair();
    let key = b64(&pk);
    let verifier = Arc::new(RecordingVerifier::default());
    let (provider, server) = fixture(&[("instance", &key)], verifier.clone()).await;
    Mock::given(method("GET")).and(path("/e2e/instances/chute"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "nonce_expires_in":120, "instances":[{"instance_id":"instance","e2e_pubkey":key,"nonces":["a","b","c"]}]
        }))).with_priority(1).mount(&server).await;
    let body = json!({});
    provider.verify_and_prepare(&body, None).await.unwrap();
    provider.verify_and_prepare(&body, None).await.unwrap();
    assert_eq!(verifier.calls.lock().unwrap().len(), 1);
    // The pins change seconds later: the young verdict must be earned again.
    verifier
        .generation
        .store(1, std::sync::atomic::Ordering::SeqCst);
    provider.verify_and_prepare(&body, None).await.unwrap();
    assert_eq!(verifier.calls.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn slow_verification_does_not_block_another_instance() {
    let first = b64(&instance_keypair().1);
    let second = b64(&instance_keypair().1);
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let verifier = Arc::new(RecordingVerifier {
        pause_first: Some(barrier.clone()),
        ..Default::default()
    });
    let (provider, _server) = fixture(&[("first", &first), ("second", &second)], verifier).await;
    let body = json!({});
    let (first_result, ()) =
        tokio::join!(provider.verify_and_prepare(&body, Some(&first)), async {
            barrier.wait().await;
            let independent = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                provider.verify_and_prepare(&body, Some(&second)),
            )
            .await;
            barrier.wait().await;
            assert_eq!(independent.unwrap().unwrap().instance_id, "second");
        });
    assert_eq!(first_result.unwrap().instance_id, "first");
}

#[tokio::test]
async fn evidence_429_is_shared_only_by_the_current_round() {
    let key = b64(&instance_keypair().1);
    let (provider, server) = fixture(&[("instance", &key)], Arc::default()).await;
    Mock::given(method("GET"))
        .and(path("/chutes/chute/evidence"))
        .respond_with(ResponseTemplate::new(429))
        .with_priority(1)
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    // Warm discovery and hold the empty slot so both calls join before the fetch.
    provider.cached_chute_id().await.unwrap();
    provider.discover_cached("chute", Some(&key)).await.unwrap();
    let slot = VerificationSlot::default();
    provider
        .verified
        .lock()
        .unwrap()
        .insert(("instance".into(), key.clone()), slot.clone());
    let gate = slot.lock().await;
    let body = json!({});
    let (a, b, ()) = tokio::join!(biased;
        provider.verify_and_prepare(&body, Some(&key)),
        provider.verify_and_prepare(&body, Some(&key)),
        async { assert_eq!(Arc::strong_count(&slot),4); drop(gate); }
    );
    for result in [a, b] {
        assert!(matches!(
            result,
            Err(CompletionError::HttpError {
                status_code: 429,
                is_external: true,
                ..
            })
        ));
    }
    provider
        .verify_and_prepare(&body, Some(&key))
        .await
        .unwrap();
    assert_eq!(
        server
            .received_requests()
            .await
            .unwrap()
            .iter()
            .filter(|r| r.url.path() == "/chutes/chute/evidence")
            .count(),
        2
    );
}
