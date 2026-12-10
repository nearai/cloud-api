use crate::{
    cp::{key, SERVICE_TOKEN},
    stack::{Stack, StackOptions},
};
use futures_util::AsyncWriteExt;
use sha2::{Digest, Sha256};
use wiremock::{
    matchers::{body_json, header, method, path},
    Mock, ResponseTemplate,
};

const CLAIMS: &str = "/v1/internal/ohttp/claims";

#[tokio::test]
async fn standard_and_chunked_require_a_successful_claim_before_loopback() {
    let stack = Stack::start_with(StackOptions {
        enable_ohttp: true,
        ..Default::default()
    })
    .await;
    let (caller, _) = stack.tenant("alice").await;
    let config = stack.server.get("/.well-known/ohttp-gateway").await;
    config.assert_status_ok();
    let mut keys = ohttp::KeyConfig::decode(config.as_bytes()).unwrap();

    for chunked in [false, true] {
        let mut inner = bhttp::Message::request(
            if chunked {
                b"GET".to_vec()
            } else {
                b"POST".to_vec()
            },
            b"https".to_vec(),
            b"example.test".to_vec(),
            if chunked {
                b"/v1/models".to_vec()
            } else {
                b"/v1/chat/completions".to_vec()
            },
        );
        if chunked {
            inner.put_header("x-api-key", caller.as_str());
        } else {
            inner.put_header("content-type", "application/json");
            inner.put_header("user-agent", crate::stack::MOCK_USER_AGENT);
            inner.write_content(
                serde_json::to_vec(&serde_json::json!({
                    "model": crate::common::E2E_QWEN_MODEL_NAME,
                    "messages": [{"role":"user","content":"hello"}]
                }))
                .unwrap(),
            );
        }
        let mut encoded = vec![];
        inner
            .write_bhttp(bhttp::Mode::KnownLength, &mut encoded)
            .unwrap();
        let client = ohttp::ClientRequest::from_config(&mut keys).unwrap();
        let (media, wire) = if chunked {
            let mut wire = vec![];
            let mut writer = client.encapsulate_stream(&mut wire).unwrap();
            writer.write_all(&encoded).await.unwrap();
            writer.close().await.unwrap();
            drop(writer);
            ("message/ohttp-chunked-req", wire)
        } else {
            ("message/ohttp-req", client.encapsulate(&encoded).unwrap().0)
        };
        if !chunked {
            let revoked = key("revoked");
            stack.cp.reject_key(&revoked).await;
            let response = stack
                .server
                .post("/ohttp")
                .add_header("content-type", media)
                .add_header("authorization", format!("Bearer {revoked}"))
                .bytes(wire.clone().into())
                .await;
            assert_eq!(response.status_code(), 401);
            assert!(stack.cp.calls("POST", CLAIMS).await.is_empty());
            assert_eq!(stack.provider.chat_completion_call_count(), 0);
        }
        let claim = serde_json::json!({
            "key_config_hash": Sha256::digest(config.as_bytes()).as_slice(),
            "encapsulation_hash": Sha256::digest(&wire[..39]).as_slice(),
        });
        let relay = || {
            let request = stack
                .server
                .post("/ohttp")
                .add_header("content-type", media)
                .bytes(wire.clone().into());
            if chunked {
                request
            } else {
                request.add_header("authorization", format!("Bearer {caller}"))
            }
        };
        for (status, expected) in [(503, 503), (201, 200), (409, 409)] {
            stack
                .cp
                .mount(
                    Mock::given(method("POST"))
                        .and(path(CLAIMS))
                        .and(header("authorization", format!("Bearer {SERVICE_TOKEN}")))
                        .and(body_json(&claim))
                        .respond_with(ResponseTemplate::new(status))
                        .up_to_n_times(1),
                )
                .await;
            assert_eq!(relay().await.status_code().as_u16(), expected);
        }
    }
    assert_eq!(stack.provider.chat_completion_call_count(), 1);
    assert_eq!(stack.cp.calls("POST", "/v1/admission/admit").await.len(), 1);
    stack.published_exactly(1).await;
    assert_eq!(stack.cp.calls("POST", CLAIMS).await.len(), 6);
}
