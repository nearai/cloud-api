//! Zero-retention canary. A unique token is placed in every content field of the inference
//! request bodies, in the provider's response and error text, in the API key, in user-supplied
//! headers and in the request URL query, then every place the service can leak it is searched:
//! all tracing output (every level and target, `log` records included), the usage records
//! (offered and spilled), the metrics, and everything each outbound mock received (cloud-platform requests
//! with headers, query and body). The content may reach the inference provider and the client
//! response, and nothing else; the API key may also reach cloud-platform in the
//! `key_credential` field of the admission call's body, which is how it is checked, and in the
//! `Authorization` header of the signature write, which stores the signatures under the
//! caller's identity. The write's body is two hashes and the signing identity of the gateway or
//! the provider. Every other field of the admission body is searched (it holds the model name,
//! counts and ids only). cloud-api's own service token carries the canary prefix too: it may
//! only be the `Authorization` of its own calls, never in a log line or a metric.
//!
//! Each field has its own token (`ZDRCANARY`, a short field tag, one id per run), so a copy that
//! is truncated, upper- or lower-cased or cut to its prefix still matches: every search is
//! case-insensitive and also looks for the constant prefix and the run id alone. A copy that is
//! hashed, encrypted or re-encoded (base64, hex, URL-escaped) is not found; the static check
//! `scripts/check_zdr_logging.py` is the backstop for formatting a content value at all.
//!
//! Positive controls keep the test honest: the provider did receive the content, the client did
//! get the answer back, and the log capture holds the known per-request line of every request.
//! The logs are read only after the exact number of expected usage events has been published
//! and the capture has stopped growing, so tasks detached from the request are covered.
//!
//! The client's `x-request-id` is one more token (a well formed UUID, which a service that
//! honoured it would log or forward): the server mints its own id and never reads the client's.
//!
//! Standard output and standard error are not captured: the process-level file descriptors
//! cannot be swapped without `unsafe` code in a test, the production crates do not print request
//! values (the static check rejects `println!`/`eprintln!` that format one), and what the
//! service writes there at startup does not run in this tier. Records of the `log` crate are
//! captured (the subscriber installs the log bridge).
//!
//! Paths exercised: chat completions (plain, streamed, provider failure before the stream,
//! provider failure in the middle of a stream, a body that fails to decode), text completions,
//! the Anthropic `/v1/messages` envelope (plain and streamed), rerank (query and documents,
//! plain and with a provider failure that echoes a token), a request with an unknown API
//! key, and a request whose model name is a token (it may reach the platform as the model
//! name, in the admit body and the catalog lookup, and nowhere else). NOT covered yet:
//! `/v1/responses` and the other routes that read or write conversations (they need the
//! database and stay in the database tier), embeddings, images, audio, score,
//! the privacy routes, model listing, and the signature reads. A new route that carries request
//! content needs a case here first; rerank is the pattern for the non-chat routes.
//!
//! The cloud-platform calls are pinned per request as an exact multiset, not a set: a second
//! admission or a per-item lookup fails, and a call that disappears fails too, so the list only
//! changes in the PR that changes the calls.
//!
//! Metrics are searched through the capturing metrics service: names, tags and values.

use crate::cp::CatalogModelFixture;
use crate::cp::MockCp;
use crate::stack::{Stack, StackOptions, MOCK_USER_AGENT};
use inference_providers::mock::{MockProvider, ResponseTemplate, ToolCall};
use inference_providers::{CompletionError, RerankError};
use serde_json::{json, Value};
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::util::SubscriberInitExt;
use uuid::Uuid;

/// The constant part of every token: a log line holding it is a leak, whatever follows.
const PREFIX: &str = "ZDRCANARY";

/// One token per field and one id per run.
struct Tokens {
    run: String,
    /// The client's `x-request-id`: a well formed UUID, so a service that honoured, logged or
    /// forwarded it would not drop it as malformed. The server mints its own.
    client_request_id: String,
    issued: Mutex<Vec<String>>,
}

impl Tokens {
    fn new() -> Self {
        let client_request_id = uuid::Uuid::new_v4().to_string();
        Self {
            run: uuid::Uuid::new_v4()
                .simple()
                .to_string()
                .chars()
                .take(12)
                .collect(),
            issued: Mutex::new(vec![client_request_id.clone()]),
            client_request_id,
        }
    }

    /// The token of one field, short and alphanumeric so it fits URLs, headers and keys.
    fn tok(&self, field: &str) -> String {
        let token = format!("{PREFIX}{field}{}", self.run);
        let mut issued = self.issued.lock().unwrap();
        if !issued.contains(&token) {
            issued.push(token.clone());
        }
        token
    }

    /// Everything to search for, lower-cased: each field token, the prefix and the run id.
    fn needles(&self) -> Vec<String> {
        let mut all: Vec<String> = self.issued.lock().unwrap().clone();
        all.push(PREFIX.to_string());
        all.push(self.run.clone());
        all.iter().map(|n| n.to_lowercase()).collect()
    }

    /// The needles found in `haystack`, case-insensitively.
    fn found_in(&self, haystack: &str) -> Vec<String> {
        let haystack = haystack.to_lowercase();
        self.needles()
            .into_iter()
            .filter(|n| haystack.contains(n.as_str()))
            .collect()
    }
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> MakeWriter<'a> for Capture {
    type Writer = Capture;
    fn make_writer(&'a self) -> Capture {
        self.clone()
    }
}

impl Capture {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
    }

    /// The capture once it has stopped growing, so a task detached from the request has
    /// finished logging.
    async fn settled(&self) -> String {
        let mut last = self.0.lock().unwrap().len();
        for _ in 0..50 {
            // sleep: the capture is settled once it stops growing for this long.
            tokio::time::sleep(Duration::from_millis(100)).await;
            let now = self.0.lock().unwrap().len();
            if now == last {
                return self.text();
            }
            last = now;
        }
        panic!("the log capture kept growing for 5 seconds");
    }
}

/// Every byte cloud-platform received, as one searchable string. The API key travels in the
/// `Authorization` header of the admission call and of the signature write (the platform
/// takes the owner of a signature from the caller's key) and nowhere else, so those headers
/// are replaced by a placeholder; a key anywhere else in this traffic, the write's body
/// included, is a leak.
async fn cp_traffic(cp: &MockCp, model_marker: &str) -> String {
    let mut all = String::new();
    for request in cp.requests().await {
        let caller_keyed = (request.method.as_str() == "POST"
            && request.url.path() == "/v1/check_api_key")
            || (request.method.as_str() == "PUT"
                && request.url.path() == "/v1/internal/chat-signatures");
        let headers: Vec<String> = request
            .headers
            .iter()
            .map(|(name, value)| {
                let service = value.to_str().ok()
                    == Some(format!("Bearer {}", crate::cp::SERVICE_TOKEN).as_str());
                if name.as_str() == "authorization" && service {
                    format!("{name}: <service credential>")
                } else if caller_keyed && name.as_str() == "authorization" {
                    format!("{name}: <admission credential>")
                } else {
                    format!("{name}: {value:?}")
                }
            })
            .collect();
        // The admit body carries the caller's key, which is how admission checks it; every
        // other field of it is searched.
        let mut body = String::from_utf8_lossy(&request.body).into_owned();
        if request.url.path() == cp_client::admit::ADMIT_PATH {
            let mut decoded: Value = serde_json::from_slice(&request.body).unwrap();
            decoded["key_credential"] = json!("<admission credential>");
            // The model as the caller wrote it is the one request text the contract carries.
            if decoded["model"] == model_marker {
                decoded["model"] = json!("<model as written>");
            }
            body = decoded.to_string();
        }
        // The catalog is asked for the model by name, which its contract allows too.
        let mut url = request.url.to_string();
        if request.url.path() == "/v1/internal/catalog/model-lookup" {
            url = url.replace(model_marker, "<model as written>");
        }
        all.push_str(&format!(
            "{} {}\n{}\n{}\n",
            request.method,
            url,
            headers.join("\n"),
            body
        ));
    }
    all
}

fn content_fields(t: &Tokens) -> Value {
    json!({
        "model": crate::common::E2E_QWEN_MODEL_NAME,
        "messages": [
            {"role": "system", "content": format!("system {}", t.tok("sys"))},
            {"role": "user", "name": format!("name{}", t.tok("name")), "content": [
                {"type": "text", "text": format!("text part {}", t.tok("text"))},
                {"type": "image_url", "image_url": {"url": format!("https://example.invalid/{}.png", t.tok("img"))}},
            ]},
            {"role": "assistant", "content": format!("prior {}", t.tok("prior")), "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": format!("{{\"q\":\"{}\"}}", t.tok("targs"))}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": format!("result {}", t.tok("tres"))},
            {"role": "user", "content": format!("question {}", t.tok("q"))},
        ],
        "tools": [{"type": "function", "function": {
            "name": "lookup", "description": format!("desc {}", t.tok("tdesc")),
            "parameters": {"type": "object", "properties": {format!("p{}", t.tok("tprop")): {"type": "string"}}}
        }}],
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "out", "schema": {"type": "object", "properties": {format!("s{}", t.tok("schema")): {"type": "string"}}}
        }},
        "stop": [format!("stop{}", t.tok("stop"))],
        "user": format!("user{}", t.tok("user")),
        "logit_bias": {"1": 1},
    })
}

/// A POST carrying the token in every client-controlled place outside the body and the URL
/// query: the key (set by the caller), user-supplied headers (the client request id among
/// them), a cookie and a referrer.
fn post(stack: &Stack, path: &str, t: &Tokens) -> axum_test::TestRequest {
    stack
        .server
        .post(path)
        .add_header("User-Agent", MOCK_USER_AGENT)
        .add_header("x-canary-header", t.tok("hdr"))
        .add_header("x-request-id", &t.client_request_id)
        .add_header("Cookie", format!("session={}", t.tok("cookie")))
        .add_header(
            "Referer",
            format!("https://example.invalid/{}", t.tok("ref")),
        )
}

fn chat(stack: &Stack, key: &str, t: &Tokens, body: Value) -> axum_test::TestRequest {
    post(stack, "/v1/chat/completions", t)
        .add_query_param("canary", t.tok("qry"))
        .add_header("Authorization", format!("Bearer {key}"))
        .json(&body)
}

/// Runs one request and pins the exact multiset of cloud-platform calls it made.
async fn pinned(
    stack: &Stack,
    calls: &[&str],
    request: axum_test::TestRequest,
) -> axum_test::TestResponse {
    let mark = stack.cp.mark().await;
    let response = request.await;
    stack.cp.assert_calls_since(mark, calls).await;
    response
}

const DECISIONS: &str = "example/decisions";
const RERANKER: &str = "Qwen/Qwen3-Reranker-0.6B";

/// A successful admission and nothing else: the catalog is cached by then.
const ADMISSION: &[&str] = &["POST /v1/admission/admit"];

/// A signed completion: the admission and the one write of its signatures. The write body is
/// two hashes and the signing identity, searched with the rest of the traffic below.
const SIGNED: &[&str] = &[
    "POST /v1/admission/admit",
    "PUT /v1/internal/chat-signatures",
];

/// A signed completion whose write the platform refuses: the write is tried twice.
const SIGNED_REFUSED: &[&str] = &[
    "POST /v1/admission/admit",
    "PUT /v1/internal/chat-signatures",
    "PUT /v1/internal/chat-signatures",
];

#[tokio::test]
async fn request_and_response_content_never_leaves_through_logs_or_outbound_calls() {
    let logs = Capture::default();
    tracing_subscriber::fmt()
        .with_writer(logs.clone())
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .finish()
        .try_init()
        .expect("one process per test: run with cargo nextest");

    let t = Tokens::new();
    let stack = Stack::start_with(StackOptions {
        enable_anthropic_messages: true,
        models: vec![
            CatalogModelFixture::listed(
                crate::common::E2E_QWEN_MODEL_NAME,
                crate::stack::QWEN_INPUT_COST,
                crate::stack::QWEN_OUTPUT_COST,
            ),
            CatalogModelFixture::listed(RERANKER, 1_000, 0),
            CatalogModelFixture::listed(DECISIONS, 3, 2).output_modalities(&["decisions"]),
        ],
        // The reporter's service token carries a token too.
        internal_usage_token: Some(t.tok("usagetoken")),
        ..StackOptions::default()
    })
    .await;
    // The API key itself carries a token.
    let key = crate::cp::key(&t.tok("key"));
    let grant = crate::cp::GrantFixture::tenant();
    stack.cp.grant(&key, &grant).await;
    let answer = t.tok("ans");
    let provider_error = t.tok("err");
    stack
        .provider
        .set_default_response(
            ResponseTemplate::new(format!("answer {answer}")).with_tool_calls(vec![ToolCall::new(
                "lookup",
                format!("{{\"r\":\"{}\"}}", t.tok("tcall")),
            )]),
        )
        .await;

    // Plain chat with a token in every content field. The first request fills the catalog
    // cache, so its calls are pinned apart from the rest.
    let response = pinned(
        &stack,
        FIRST_CHAT,
        chat(&stack, &key, &t, content_fields(&t)),
    )
    .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert!(
        response.text().contains(&answer),
        "positive control: client sees the answer"
    );
    // The client's request id is not the one the service used.
    assert_ne!(
        response.header("x-request-id").to_str().unwrap(),
        t.client_request_id
    );
    // Decision options must reach the provider, including the ordered identifiers.
    let question = t.tok("decision");
    let group = t.tok("tagname");
    let order = t.tok("sortname");
    let items = t.tok("itemkey");
    let expected = json!({
        "tags":{(group):{"questions":[question],"instructions":t.tok("tagtext")}},
        "sort":{(order.clone()):{"items":items,"instructions":t.tok("sorttext")}},
        "reasoning":"auto","latency_mode":"fast"
    });
    let options = expected.clone();
    let decision = json!({
        "model":DECISIONS,
        "state":{(items):[t.tok("item1"),t.tok("item2"),t.tok("item3")]},
        "questions":{(question.clone()):{"type":"noul","criteria":{"true":t.tok("criterion")}}},
        "provider":{"options":{"near-ai":options}}
    });
    let answers = json!({
        (question):{"type":"noul","noul":0.75,"confidence":0.75},
        (order.clone()):{"type":"sort","sorted":["2","0","1"],"confidence":0.8}
    });
    let provider = MockProvider::new_accept_all().with_systemone_handler(move |request, _| {
        let wire = serde_json::to_value(&request).unwrap();
        for field in ["tags", "sort", "reasoning", "latency_mode"] {
            assert!(wire[field] == expected[field], "provider receives {field}");
        }
        let raw = serde_json::to_vec(&json!({
            "id":format!("decision-{}", Uuid::new_v4()), "model":DECISIONS,
            "answers": answers, "usage":{"input_tokens":23,"output_tokens":4}
        }))
        .unwrap();
        inference_providers::SystemOneResponseWithBytes::parse(raw, &request)
    });
    stack
        .pool
        .register_provider(DECISIONS.to_string(), Arc::new(provider))
        .await;
    let response = pinned(
        &stack,
        FIRST_DECISION,
        post(&stack, "/v1/systemone", &t)
            .add_header("Authorization", format!("Bearer {key}"))
            .json(&decision),
    )
    .await;
    assert_eq!(response.status_code(), 200);
    assert_eq!(
        response.json::<Value>()["answers"][&order]["sorted"],
        json!(["2", "0", "1"])
    );

    let mut streamed = content_fields(&t);
    streamed["stream"] = json!(true);
    streamed["stream_options"] = json!({"include_usage": true});
    let response = pinned(&stack, SIGNED, chat(&stack, &key, &t, streamed)).await;
    assert_eq!(response.status_code(), 200);
    assert!(response.text().contains(&answer));

    // Text completions.
    let response = pinned(
        &stack,
        SIGNED,
        post(&stack, "/v1/completions", &t)
            .add_query_param("canary", t.tok("cqry"))
            .add_header("Authorization", format!("Bearer {key}"))
            .json(&json!({"model": crate::common::E2E_QWEN_MODEL_NAME,
                "prompt": format!("prompt {}", t.tok("prompt")), "stop": [t.tok("cstop")]})),
    )
    .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    // Rerank carries the query and the documents; the provider echoes the documents back, so
    // the client sees them and nothing else may. The first request fills the catalog cache for
    // the reranker.
    let rerank_body = json!({"model": RERANKER, "query": format!("query {}", t.tok("rq")),
        "documents": [format!("doc {}", t.tok("rd1")), format!("doc {}", t.tok("rd2"))],
        "user": format!("user{}", t.tok("ruser"))});
    let response = pinned(
        &stack,
        FIRST_RERANK,
        post(&stack, "/v1/rerank", &t)
            .add_query_param("canary", t.tok("rqry"))
            .add_header("Authorization", format!("Bearer {key}"))
            .json(&rerank_body),
    )
    .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    assert!(
        response.text().contains(&t.tok("rd1")),
        "positive control: the provider received the documents and the client sees them"
    );

    // The Anthropic envelope, plain and streamed, with a token in the system prompt, the
    // messages and the tool definitions.
    for stream in [false, true] {
        let response = pinned(
            &stack,
            SIGNED,
            post(&stack, "/v1/messages", &t)
                .add_header("x-api-key", &key)
                .add_header("Authorization", format!("Bearer {key}"))
                .add_header("anthropic-version", "2023-06-01")
                .json(&json!({
                    "model": crate::common::E2E_QWEN_MODEL_NAME, "stream": stream, "max_tokens": 64,
                    "system": format!("system {}", t.tok("asys")),
                    "messages": [{"role": "user", "content": format!("question {}", t.tok("aq"))}],
                    "tools": [{"name": "lookup", "description": format!("desc {}", t.tok("atdesc")),
                        "input_schema": {"type": "object", "properties": {format!("p{}", t.tok("atprop")): {"type": "string"}}}}],
                })),
        )
        .await;
        assert_eq!(response.status_code(), 200, "{}", response.text());
    }

    // The Anthropic route refuses an unknown query parameter; the refusal must not echo it.
    let response = pinned(
        &stack,
        MESSAGES_QUERY_REFUSED,
        post(&stack, "/v1/messages", &t)
            .add_query_param("beta", "true")
            .add_query_param("canary", t.tok("aqry"))
            .add_header("x-api-key", &key)
            .add_header("anthropic-version", "2023-06-01")
            .json(
                &json!({"model": crate::common::E2E_QWEN_MODEL_NAME, "max_tokens": 8,
                "messages": [{"role": "user", "content": format!("question {}", t.tok("aq2"))}]}),
            ),
    )
    .await;
    assert_eq!(response.status_code(), 400, "{}", response.text());

    // A platform that fails the signature write: the write is retried once, and the failure
    // leaves no content in the logs or the labels of its counters.
    stack.cp.signature_writes_fail(503).await;
    let response = pinned(
        &stack,
        SIGNED_REFUSED,
        chat(&stack, &key, &t, content_fields(&t)),
    )
    .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());

    // The provider failing in the middle of a stream, with a token in its error text.
    stack
        .provider
        .set_default_response(
            ResponseTemplate::new(format!("answer {answer}")).with_stream_error_after(
                1,
                CompletionError::CompletionError(format!("upstream echoed {provider_error}")),
            ),
        )
        .await;
    let mut streamed = content_fields(&t);
    streamed["stream"] = json!(true);
    let response = pinned(&stack, ADMISSION, chat(&stack, &key, &t, streamed)).await;
    assert_eq!(
        response.status_code(),
        200,
        "the stream starts before it fails"
    );

    // A rerank provider failure whose text echoes a token.
    stack
        .provider
        .set_rerank_error_override(Some(RerankError::GenerationError(format!(
            "upstream echoed {provider_error}"
        ))))
        .await;
    let response = pinned(
        &stack,
        ADMISSION,
        post(&stack, "/v1/rerank", &t)
            .add_header("Authorization", format!("Bearer {key}"))
            .json(&rerank_body),
    )
    .await;
    assert!(
        response.status_code().is_server_error(),
        "{}",
        response.status_code()
    );
    assert!(
        !response.text().contains(&provider_error),
        "the client does not see the provider's error text"
    );
    stack.provider.set_rerank_error_override(None).await;

    // The provider failing on a request that carries tokens is logged by kind only.
    stack
        .provider
        .set_default_response(ResponseTemplate::new("fine"))
        .await;
    stack
        .provider
        .set_error_override(Some(CompletionError::CompletionError(format!(
            "upstream echoed {provider_error}"
        ))))
        .await;
    let response = pinned(
        &stack,
        ADMISSION,
        chat(&stack, &key, &t, content_fields(&t)),
    )
    .await;
    assert!(response.status_code().is_server_error() || response.status_code().is_client_error());
    stack.provider.set_error_override(None).await;

    // A body that fails to decode: decoder errors quote the offending text.
    let mut malformed = content_fields(&t);
    malformed["messages"] = json!(format!("not a list {}", t.tok("bad")));
    let response = pinned(&stack, ADMISSION, chat(&stack, &key, &t, malformed)).await;
    assert!(
        response.status_code().is_client_error(),
        "{}",
        response.status_code()
    );

    // A usage report whose service token and every free-text body field carry a token: it is
    // published as one record (its ids are ours, its model a catalog name) and nothing of the
    // reporter's `id` or the extra field is kept, logged or sent to the platform. A malformed
    // one is refused and leaves nothing either.
    let report = json!({"type": "chat_completion", "model": crate::common::E2E_QWEN_MODEL_NAME,
        "input_tokens": 1, "output_tokens": 1, "id": t.tok("rid"), "extra": t.tok("rextra"),
        "organization_id": Uuid::new_v4(), "workspace_id": Uuid::new_v4(),
        "api_key_id": Uuid::new_v4()});
    let response = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", format!("Bearer {}", t.tok("usagetoken")))
        .json(&report)
        .await;
    assert_eq!(response.status_code(), 200, "{}", response.text());
    let response = stack
        .server
        .post("/v1/internal/usage")
        .add_header("Authorization", format!("Bearer {}", t.tok("usagetoken")))
        .json(&json!({"type": "chat_completion", "model": t.tok("rmodel"),
            "input_tokens": t.tok("rbad"), "id": t.tok("rid2"),
            "organization_id": t.tok("rorg")}))
        .await;
    assert_eq!(response.status_code(), 400, "{}", response.text());

    // An unknown API key that carries a token.
    let unknown = crate::cp::key(&t.tok("unk"));
    stack.cp.reject_key(&unknown).await;
    let response = pinned(
        &stack,
        ADMISSION,
        chat(&stack, &unknown, &t, content_fields(&t)),
    )
    .await;
    assert_eq!(response.status_code(), 401, "{}", response.text());

    // The model is free text the caller chooses: a marker in it may reach the platform as the
    // model name (admission and the catalog lookup) and nowhere else. The model is unknown,
    // so the request is refused after admission and before the provider.
    let marked_model = t.tok("model");
    let mut unknown_model = content_fields(&t);
    unknown_model["model"] = json!(marked_model);
    let mark = stack.cp.mark().await;
    let response = chat(&stack, &key, &t, unknown_model).await;
    assert_eq!(response.status_code(), 400, "{}", response.text());
    let admitted = stack.cp.admit_requests_since(mark).await;
    assert_eq!(admitted.len(), 1);
    assert_eq!(
        admitted[0].model, marked_model,
        "positive control: admission saw the model as written"
    );

    // Wait for the exact number of usage events (a streamed record is written after the
    // response ends), then for detached work, then for the log capture to stop growing, before reading either.
    let events = stack.published_exactly(PUBLISHED_EVENTS).await;
    assert_eq!(events.len(), PUBLISHED_EVENTS);
    let not_billed = events
        .iter()
        .filter(|e| e["payload"]["status"] == "not_billed")
        .count();
    assert_eq!(
        not_billed, NOT_BILLED_EVENTS,
        "each admitted request that failed ends with one not_billed final"
    );
    // Usage and metrics of a streamed response are written by tasks detached from the request:
    // wait for every tracked one to end before the final captures.
    tokio::time::timeout(Duration::from_secs(10), services::detached::join())
        .await
        .expect("detached tasks did not finish within 10 seconds");
    let logged = logs.settled().await;

    // Positive controls: the provider saw the content, and the log capture holds the known
    // per-request line of this tenant for every request that reached the provider, so an empty
    // or unrelated capture cannot pass.
    let seen = format!("{:?}", stack.provider.last_chat_params().await);
    for field in ["sys", "q", "tdesc", "schema", "stop", "user"] {
        assert!(
            seen.contains(&t.tok(field)),
            "provider receives the {field} content"
        );
    }
    let org = grant.organization_id.to_string();
    let finished = logged
        .lines()
        .filter(|l| l.contains("inference request finished") && l.contains(&org))
        .count();
    assert_eq!(
        finished, FINISHED_LINES,
        "log capture holds one request-finished line per request of this organization"
    );

    assert!(
        logged
            .lines()
            .any(|l| l.contains("request completed") && l.contains("status=401")),
        "log capture holds the completed line of the refused key"
    );

    // The runtime configuration the service loaded carries a credential-shaped value that
    // starts with the canary prefix, so every search below also covers it. Positive controls:
    // the configuration was loaded and its load was logged and counted.
    assert!(crate::cp::RUNTIME_CONFIG_SECRET.starts_with(PREFIX));
    assert!(
        !stack
            .cp
            .calls("GET", "/v1/internal/runtime-config")
            .await
            .is_empty(),
        "the runtime configuration was loaded"
    );
    assert!(
        logged.contains("Runtime config applied"),
        "the load of the runtime configuration is in the log capture"
    );
    assert!(
        stack
            .metrics
            .get_metrics()
            .iter()
            .any(|m| m.name == "cloud_api.runtime_config.refresh"),
        "the load of the runtime configuration was counted"
    );

    // Every record offered to a topic, refused ones included, and every spilled record.
    let mut records: Vec<String> = stack
        .usage
        .offered
        .lock()
        .unwrap()
        .iter()
        .map(|(_, body)| body.clone())
        .collect();
    records.extend(stack.usage.spilled());
    let sink = records.join("\n");
    assert!(
        sink.contains("\"type\":\"usage\""),
        "positive control: usage records were published"
    );
    assert!(
        sink.contains("\"status\":\"not_billed\""),
        "positive control: the failed requests' not_billed finals are searched too"
    );
    assert_eq!(
        t.found_in(&sink),
        Vec::<String>::new(),
        "usage records carry no content"
    );
    assert_eq!(
        t.found_in(&cp_traffic(&stack.cp, &marked_model).await),
        Vec::<String>::new(),
        "cloud-platform calls carry no content"
    );
    assert_eq!(
        t.found_in(&logged),
        Vec::<String>::new(),
        "tracing output carries no content"
    );
    let metrics = stack.metrics.get_metrics();
    assert!(
        !metrics.is_empty(),
        "positive control: metrics were recorded"
    );
    assert_eq!(
        t.found_in(&format!("{metrics:?}")),
        Vec::<String>::new(),
        "metric names, tags and values carry no content"
    );
}

const FIRST_DECISION: &[&str] = &[
    "POST /v1/admission/admit",
    "GET /v1/internal/catalog/model-lookup",
    "PUT /v1/internal/chat-signatures",
];
const FIRST_CHAT: &[&str] = &[
    "POST /v1/admission/admit",
    "GET /v1/internal/catalog/model-lookup",
    "GET /v1/internal/catalog/models",
    "PUT /v1/internal/chat-signatures",
];
/// The model is looked up twice, with and without alias resolution.
const FIRST_RERANK: &[&str] = &[
    "POST /v1/admission/admit",
    "GET /v1/internal/catalog/model-lookup",
    "GET /v1/internal/catalog/model-lookup",
];
const MESSAGES_QUERY_REFUSED: &[&str] = ADMISSION;
/// One final per admitted request: nine billed, and the not_billed finals of the admitted
/// requests that failed.
const PUBLISHED_EVENTS: usize = 15;
const NOT_BILLED_EVENTS: usize = 5;
const FINISHED_LINES: usize = 14;
