//! A mock cloud-platform: a wiremock server with one typed fixture per call cloud-api makes.
//!
//! The fixtures are the wire shapes cloud-api reads. A unit test at the bottom parses each
//! one with the production decoder, so a fixture that drifts from the contract fails here
//! instead of silently testing something else.

use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use uuid::Uuid;
use wiremock::matchers::{header, method, path, path_regex, query_param};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

use crate::admit::AdmitAnswer;
use cp_client::admit::ErrorCode;

/// The credit refusal body cloud-platform sends with a 402 on the gateways' full key check.
pub const NO_CREDITS_BODY: &str = r#"{"error":{"message":"No credits available. Please purchase credits to use the API.","type":"no_credits","param":null,"code":null}}"#;

/// Cloud-platform calls one inference request may make today. The target contract is exactly
/// one admission call before dispatch and nothing after it; shrink this list as calls go.
pub const TODAY_PER_REQUEST_CALLS: &[&str] = &[
    "POST /v1/admission/admit",
    "GET /v1/internal/catalog/model-lookup",
    "GET /v1/internal/catalog/models",
    "GET /v1/internal/catalog/model-names",
    "GET /v1/internal/catalog/model-access",
];

/// The admission call every metered request makes exactly once.
pub const ADMISSION_CALL: &str = "POST /v1/admission/admit";

/// The write of a signed response's signatures, made by the routes that sign outside chat.
pub const SIGNATURE_WRITE_CALL: &str = "PUT /v1/internal/chat-signatures";

/// The calls of a signed completion: its key check and one write of its signatures, and the
/// catalog reads of [`TODAY_PER_REQUEST_CALLS`] while the catalog is cold.
pub fn signed_completion_calls() -> Vec<&'static str> {
    let mut calls = TODAY_PER_REQUEST_CALLS.to_vec();
    calls.push(SIGNATURE_WRITE_CALL);
    calls
}

/// The runtime-configuration load and poll. It is a background call of the process, never part
/// of a request, so the per-request pins ([`MockCp::outbound_since`] and everything built on
/// it) leave it out, and a test pins it on its own with [`MockCp::calls`] (see
/// `runtime_config.rs`: one load, one conditional call per poll, none per request). It is
/// deliberately absent from [`TODAY_PER_REQUEST_CALLS`]. The mock's default document polls
/// every five minutes (the longest the service accepts).
pub const RUNTIME_CONFIG_CALL: &str = "GET /v1/internal/runtime-config";

/// A credential-shaped value the default runtime configuration carries. The zero-retention
/// canary checks that it never reaches a log line or a metric (its prefix is the canary's).
pub const RUNTIME_CONFIG_SECRET: &str = "ZDRCANARYrtcfgsecret0123456789";

/// cloud-api's own credential for the platform (the service token). It carries the canary
/// prefix, so the zero-retention canary also proves it never reaches a log line or a metric.
pub const SERVICE_TOKEN: &str = "ZDRCANARYservicetoken0123456789abcdef";

/// The most times one non-admission endpoint may be called by one request.
pub const MAX_PER_ENDPOINT: usize = 2;

/// A well formed key (`sk-` and 32 more characters) from a short label.
pub fn key(label: &str) -> String {
    format!("sk-{label:0>32}")
}

/// The answer to `POST /v1/check_api_key` for an allowed key. [`MockCp::grant`] also answers
/// the key's admit calls with an allow for the same organization and key.
#[derive(Debug, Clone, Serialize)]
pub struct GrantFixture {
    pub valid: bool,
    pub organization_id: Uuid,
    pub workspace_id: Uuid,
    pub api_key_id: Uuid,
    pub spend_limit: Option<i64>,
    pub concurrent_limit: Option<u32>,
    pub allowed_models: Option<Vec<String>>,
    pub fallback_enabled: bool,
    pub request_priority: i32,
    pub created_by_user_id: Uuid,
    pub api_key_active: bool,
    pub workspace_active: bool,
    pub organization_active: bool,
    pub long_context_disabled_models: Vec<String>,
    pub long_context_disabled_all: bool,
    pub blocked_model_names: Vec<String>,
}

impl GrantFixture {
    /// A fresh tenant: new organization, workspace and key ids, no limits.
    pub fn tenant() -> Self {
        Self {
            valid: true,
            organization_id: Uuid::new_v4(),
            workspace_id: Uuid::new_v4(),
            api_key_id: Uuid::new_v4(),
            spend_limit: None,
            concurrent_limit: None,
            allowed_models: None,
            fallback_enabled: true,
            request_priority: 0,
            created_by_user_id: Uuid::new_v4(),
            api_key_active: true,
            workspace_active: true,
            organization_active: true,
            long_context_disabled_models: vec![],
            long_context_disabled_all: false,
            blocked_model_names: vec![],
        }
    }

    pub fn allowed_models(mut self, models: &[&str]) -> Self {
        self.allowed_models = Some(models.iter().map(|m| m.to_string()).collect());
        self
    }

    pub fn concurrent_limit(mut self, limit: u32) -> Self {
        self.concurrent_limit = Some(limit);
        self
    }

    pub fn json(&self) -> Value {
        serde_json::to_value(self).unwrap()
    }

    /// The admit allow of this tenant: its organization, key, workspace, creator and priority,
    /// and the route the platform resolves for it (a second candidate only when the
    /// organization allows a fallback).
    pub fn admitted(&self) -> cp_client::admit::AdmitAllowed {
        let candidates = if self.fallback_enabled { 2 } else { 1 };
        let mut body = crate::admit::allowed_for(
            self.organization_id,
            self.api_key_id,
            crate::admit::route(candidates),
        );
        body.identity.workspace_id = cp_client::admit::Id(self.workspace_id);
        body.identity.created_by_user_id = cp_client::admit::Id(self.created_by_user_id);
        body.dispatch.request_priority = self.request_priority;
        body.dispatch.fallback_enabled = self.fallback_enabled;
        body
    }
}

/// One model of the catalog (`GET /v1/internal/catalog/models` and `.../model-lookup`).
#[derive(Debug, Clone, Serialize)]
pub struct CatalogModelFixture {
    pub id: Uuid,
    pub model_name: String,
    pub model_display_name: String,
    pub model_description: String,
    pub input_cost_per_token: i64,
    pub output_cost_per_token: i64,
    pub cost_per_image: i64,
    pub context_length: i32,
    pub verifiable: bool,
    pub aliases: Vec<String>,
    pub owned_by: String,
    pub provider_type: String,
    pub attestation_supported: bool,
    pub is_listed: bool,
    pub created_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_modalities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_modalities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_config: Option<Value>,
}

impl CatalogModelFixture {
    /// A listed vLLM model with the given nano-dollar prices.
    pub fn listed(name: &str, input_cost: i64, output_cost: i64) -> Self {
        Self {
            id: Uuid::new_v4(),
            model_name: name.to_string(),
            model_display_name: name.to_string(),
            model_description: "fixture".to_string(),
            input_cost_per_token: input_cost,
            output_cost_per_token: output_cost,
            cost_per_image: 0,
            context_length: 32_768,
            verifiable: true,
            aliases: vec![],
            owned_by: "fixture".to_string(),
            provider_type: "vllm".to_string(),
            attestation_supported: true,
            is_listed: true,
            created_at: "2026-01-01T00:00:00Z".to_string(),
            input_modalities: None,
            output_modalities: None,
            provider_config: None,
        }
    }

    /// An external model served by the native Anthropic Messages backend.
    pub fn anthropic_backend(mut self) -> Self {
        self.provider_type = "external".to_string();
        self.provider_config = Some(json!({"backend": "anthropic"}));
        self
    }

    /// The kinds of output the model produces (`text`, `decisions`, ...).
    pub fn output_modalities(mut self, modalities: &[&str]) -> Self {
        self.output_modalities = Some(modalities.iter().map(|m| m.to_string()).collect());
        self
    }

    pub fn unlisted(mut self) -> Self {
        self.is_listed = false;
        self
    }

    pub fn alias(mut self, alias: &str) -> Self {
        self.aliases.push(alias.to_string());
        self
    }

    pub fn json(&self) -> Value {
        serde_json::to_value(self).unwrap()
    }
}

/// One stored chat signature (`GET /v1/internal/chat-signatures/{chat_id}`). A hit carries no
/// stop reason and no disconnect flag.
pub fn signature_fixture(kind: &str) -> Value {
    json!({
        "stop_reason": null,
        "signature": {
            "text": "request-hash:response-hash",
            "signature": "0xabcdef",
            "signing_address": "0x0000000000000000000000000000000000000001",
            "signing_algo": "ecdsa",
            "signature_kind": kind,
        }
    })
}

/// A miss of `GET /v1/internal/chat-signatures/{chat_id}`: no signature, and whether the caller's
/// own stream for the id ended with a client disconnect.
pub fn signature_miss_fixture(client_disconnected: bool) -> Value {
    json!({
        "signature": null,
        "client_disconnected": client_disconnected,
    })
}

/// The signatures the mock platform has stored, one row per chat id and algorithm. Like the
/// platform, the first write of a pair stays and a repeat is accepted without a change.
#[derive(Clone, Default)]
pub struct SignatureStore(Arc<Mutex<HashMap<(String, String), Value>>>);

impl SignatureStore {
    /// Stores the rows of a write, keeping any row already there.
    pub fn put_rows(&self, rows: &[Value]) {
        let mut stored = self.0.lock().unwrap();
        for row in rows {
            let key = (
                row["chat_id"].as_str().unwrap_or_default().to_string(),
                row["signing_algo"].as_str().unwrap_or_default().to_string(),
            );
            stored.entry(key).or_insert_with(|| row.clone());
        }
    }

    pub fn get(&self, chat_id: &str, signing_algo: &str) -> Option<Value> {
        self.0
            .lock()
            .unwrap()
            .get(&(chat_id.to_string(), signing_algo.to_string()))
            .cloned()
    }

    pub fn len(&self) -> usize {
        self.0.lock().unwrap().len()
    }
}

/// `PUT /v1/internal/chat-signatures`: records what arrives, then answers like the platform
/// (204), after `delay` and with `status` when set. A refused write stores nothing; a slow one
/// stores at once and answers late, as a write that lands after the client gave up.
struct StoreWrites {
    store: SignatureStore,
    delay: Option<Duration>,
    refuse_with: Option<u16>,
}

impl Respond for StoreWrites {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let template = match self.refuse_with {
            Some(status) => ResponseTemplate::new(status),
            None => {
                let rows: Vec<Value> = serde_json::from_slice(&request.body).unwrap_or_default();
                self.store.put_rows(&rows);
                ResponseTemplate::new(204)
            }
        };
        match self.delay {
            Some(delay) => template.set_delay(delay),
            None => template,
        }
    }
}

/// `GET /v1/internal/chat-signatures/{chat_id}`: the stored row, or a miss.
struct ReadStore(SignatureStore);

impl Respond for ReadStore {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let chat_id = request.url.path().rsplit('/').next().unwrap_or_default();
        let algo = request
            .url
            .query_pairs()
            .find(|(name, _)| name == "signing_algo")
            .map(|(_, value)| value.into_owned())
            .unwrap_or_default();
        let body = match self.0.get(chat_id, &algo) {
            Some(row) => json!({"stop_reason": null, "signature": row}),
            None => signature_miss_fixture(false),
        };
        ResponseTemplate::new(200).set_body_json(body)
    }
}

/// The runtime-configuration document the mock serves by default: no settings (every key
/// takes its default), one poll every five minutes, and a credential-shaped value in a field this build does not
/// know (it is ignored, and never logged or published).
pub fn default_runtime_config() -> Value {
    runtime_config(1, json!({}), 300)
}

/// A runtime-configuration document. `settings` holds the entries to set; every registered
/// key must have an entry, so the others are filled with an empty one (their defaults).
pub fn runtime_config(version: u64, settings: Value, poll_secs: u64) -> Value {
    let mut section = json!({
        "attested_3p": {},
        "tinfoil_trust": {},
        "attested_3p_pins": {"chutes": {"families": []}},
    });
    for (key, value) in settings.as_object().expect("settings is an object") {
        section[key] = value.clone();
    }
    json!({
        "version": version,
        "settings": section,
        "client": {"config_poll_secs": poll_secs, "a_field_this_build_does_not_know": RUNTIME_CONFIG_SECRET},
    })
}

enum RuntimeConfigAnswer {
    Document { doc: Value, etag: String },
    Status(u16),
}

struct RuntimeConfigState {
    answer: RuntimeConfigAnswer,
    delay: Option<Duration>,
    /// Counts the documents served, so each gets its own entity tag.
    served: u64,
}

/// `GET /v1/internal/runtime-config`, as cloud-platform answers it: the document with a strong
/// `ETag` and `Cache-Control: no-store`, a `304` when the caller already holds that tag, or
/// a failure a test chose. A clone shares the state, so a test changes the answer while the
/// service polls.
#[derive(Clone)]
pub struct RuntimeConfigControl(Arc<Mutex<RuntimeConfigState>>);

impl RuntimeConfigControl {
    fn new() -> Self {
        let control = Self(Arc::new(Mutex::new(RuntimeConfigState {
            answer: RuntimeConfigAnswer::Status(503),
            delay: None,
            served: 0,
        })));
        control.serve(default_runtime_config());
        control
    }

    /// From now on the platform serves `doc`, under a new entity tag. The document must be one
    /// the production decoder reads: a fixture that does not decode is a test of nothing, so
    /// it panics here. A document that is refused on purpose goes through [`Self::serve_refused`].
    pub fn serve(&self, doc: Value) {
        if let Err(error) =
            serde_json::from_value::<cp_client::runtime_config::RuntimeConfigDoc>(doc.clone())
        {
            panic!("the mock serves a runtime configuration the production type cannot decode: {error}");
        }
        self.serve_refused(doc);
    }

    /// [`Self::serve`] for a document the service must refuse (it may not decode, or break a
    /// range or a setting's shape): served as given.
    pub fn serve_refused(&self, doc: Value) {
        let mut state = self.0.lock().unwrap();
        state.served += 1;
        let etag = format!("\"rc-{}\"", state.served);
        state.answer = RuntimeConfigAnswer::Document { doc, etag };
    }

    /// From now on the platform answers `status` (an error) with no document.
    pub fn fail(&self, status: u16) {
        self.0.lock().unwrap().answer = RuntimeConfigAnswer::Status(status);
    }

    /// Every answer arrives only after `delay`.
    pub fn slow(&self, delay: Duration) {
        self.0.lock().unwrap().delay = Some(delay);
    }

    /// Answers arrive at once again.
    pub fn fast(&self) {
        self.0.lock().unwrap().delay = None;
    }
}

impl Respond for RuntimeConfigControl {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let state = self.0.lock().unwrap();
        let template = match &state.answer {
            RuntimeConfigAnswer::Status(status) => ResponseTemplate::new(*status),
            RuntimeConfigAnswer::Document { doc, etag } => {
                let held = request
                    .headers
                    .get("if-none-match")
                    .and_then(|v| v.to_str().ok());
                let template = if held == Some(etag.as_str()) {
                    ResponseTemplate::new(304)
                } else {
                    ResponseTemplate::new(200).set_body_json(doc.clone())
                };
                template
                    .insert_header("etag", etag.as_str())
                    .insert_header("cache-control", "no-store")
            }
        };
        match state.delay {
            Some(delay) => template.set_delay(delay),
            None => template,
        }
    }
}

/// The mock cloud-platform. Mount the answers a test needs, then read back what it received.
pub struct MockCp {
    server: MockServer,
    signatures: SignatureStore,
    /// The runtime configuration the platform serves; the default document until a test
    /// changes it.
    pub runtime_config: RuntimeConfigControl,
}

impl MockCp {
    pub async fn start() -> Self {
        let server = MockServer::start().await;
        let runtime_config = RuntimeConfigControl::new();
        Mock::given(method("GET"))
            .and(path("/v1/internal/runtime-config"))
            .respond_with(runtime_config.clone())
            .mount(&server)
            .await;
        Self {
            server,
            signatures: SignatureStore::default(),
            runtime_config,
        }
    }

    /// What the platform has stored through `PUT /v1/internal/chat-signatures`.
    pub fn stored_signatures(&self) -> &SignatureStore {
        &self.signatures
    }

    pub fn uri(&self) -> String {
        self.server.uri()
    }

    fn authorized(key: &str) -> wiremock::MockBuilder {
        Mock::given(method("POST"))
            .and(path("/v1/check_api_key"))
            .and(header("authorization", format!("Bearer {key}").as_str()))
    }

    /// `key` is valid and `grant` is the platform's identity answer for it; its admit calls
    /// are allowed for the same organization and key, with a one-candidate route.
    pub async fn grant(&self, key: &str, grant: &GrantFixture) {
        self.grant_admitted(key, grant, grant.admitted()).await;
    }

    /// [`MockCp::grant`] with `admitted` as the allow the key's admit calls get (a test that
    /// changes the route or the price lists).
    pub async fn grant_admitted(
        &self,
        key: &str,
        grant: &GrantFixture,
        admitted: cp_client::admit::AdmitAllowed,
    ) {
        self.grant_answered(key, grant, AdmitAnswer::Allow(Box::new(admitted)))
            .await;
    }

    /// [`MockCp::grant`] with `answer` as the answer the key's admit calls get.
    pub async fn grant_answered(&self, key: &str, grant: &GrantFixture, answer: AdmitAnswer) {
        Self::authorized(key)
            .respond_with(ResponseTemplate::new(200).set_body_json(grant.json()))
            .mount(&self.server)
            .await;
        self.admit_for(key, answer).await;
    }

    /// [`MockCp::grant`] with `answers` as the answers the key's admit calls get, in order
    /// (the last repeats).
    pub async fn grant_sequence(&self, key: &str, grant: &GrantFixture, answers: Vec<AdmitAnswer>) {
        Self::authorized(key)
            .respond_with(ResponseTemplate::new(200).set_body_json(grant.json()))
            .mount(&self.server)
            .await;
        self.admit_sequence_for(key, answers).await;
    }

    /// `key` is valid, but the platform answers only after `delay`.
    pub async fn grant_after(&self, key: &str, grant: &GrantFixture, delay: Duration) {
        Self::authorized(key)
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(grant.json())
                    .set_delay(delay),
            )
            .mount(&self.server)
            .await;
        self.admit_for(key, AdmitAnswer::Timeout(delay)).await;
    }

    /// The key is unknown or revoked: 401 on the identity check, `invalid_key` on admit.
    pub async fn reject_key(&self, key: &str) {
        Self::authorized(key)
            .respond_with(ResponseTemplate::new(401).set_body_json(json!({"valid": false})))
            .mount(&self.server)
            .await;
        self.admit_for(key, AdmitAnswer::Deny(ErrorCode::InvalidKey))
            .await;
    }

    /// The organization is out of credit: admit denies it `budget_exhausted` (402).
    pub async fn refuse_credit(&self, key: &str) {
        self.admit_for(key, AdmitAnswer::Deny(ErrorCode::BudgetExhausted))
            .await;
    }

    /// The gateways' full key check (`POST /v1/check_api_key` without a scope, served to them
    /// unchanged through cloud-api's own route) refuses `key` for credit: 402 with the
    /// platform's refusal body.
    pub async fn refuse_credit_on_key_check(&self, key: &str) {
        Self::authorized(key)
            .respond_with(ResponseTemplate::new(402).set_body_string(NO_CREDITS_BODY))
            .mount(&self.server)
            .await;
    }

    /// The platform fails with `status` (5xx, no contract code) for the key, on both calls.
    pub async fn fail_check(&self, key: &str, status: u16) {
        Self::authorized(key)
            .respond_with(ResponseTemplate::new(status))
            .mount(&self.server)
            .await;
        self.admit_for(key, AdmitAnswer::ServerError(status)).await;
    }

    /// The identity-scope answer (`?scope=identity`) for a key that is out of credit
    /// on the full check.
    pub async fn identity_only(&self, key: &str, grant: &GrantFixture) {
        Self::authorized(key)
            .and(query_param("scope", "identity"))
            .respond_with(ResponseTemplate::new(200).set_body_json(grant.json()))
            .mount(&self.server)
            .await;
    }

    /// The catalog lists exactly `models`, and each can be looked up by name or alias.
    pub async fn catalog(&self, models: &[CatalogModelFixture]) {
        Mock::given(method("GET"))
            .and(path("/v1/internal/catalog/models"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(models.iter().map(|m| m.json()).collect::<Vec<_>>()),
            )
            .mount(&self.server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/internal/catalog/model-names"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    models
                        .iter()
                        .map(|m| m.model_name.clone())
                        .collect::<Vec<_>>(),
                ),
            )
            .mount(&self.server)
            .await;
        for model in models {
            let identifiers =
                std::iter::once(model.model_name.clone()).chain(model.aliases.iter().cloned());
            for identifier in identifiers {
                Mock::given(method("GET"))
                    .and(path("/v1/internal/catalog/model-lookup"))
                    .and(query_param("identifier", identifier.as_str()))
                    .respond_with(ResponseTemplate::new(200).set_body_json(model.json()))
                    .mount(&self.server)
                    .await;
            }
        }
        // Anything else is a miss.
        Mock::given(method("GET"))
            .and(path("/v1/internal/catalog/model-lookup"))
            .respond_with(ResponseTemplate::new(404))
            .with_priority(200)
            .mount(&self.server)
            .await;
    }

    /// The platform grants `has_access` to an unlisted model, asked with `key`.
    pub async fn model_access(&self, key: &str, has_access: bool) {
        Mock::given(method("GET"))
            .and(path("/v1/internal/catalog/model-access"))
            .and(header("authorization", format!("Bearer {key}").as_str()))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"has_access": has_access})),
            )
            .mount(&self.server)
            .await;
    }

    /// `PUT /v1/internal/chat-signatures` is accepted and stored, and
    /// `GET /v1/internal/chat-signatures/{chat_id}` answers from what is stored unless a
    /// test mounted its own answer for the id.
    pub async fn accept_signature_writes(&self) {
        self.mount_signature_writes(None, None, 100).await;
        Mock::given(method("GET"))
            .and(path_regex(r"^/v1/internal/chat-signatures/[^/]+$"))
            .respond_with(ReadStore(self.signatures.clone()))
            .with_priority(150)
            .mount(&self.server)
            .await;
    }

    /// Signature writes are stored but answered only after `delay`.
    pub async fn signature_writes_slow(&self, delay: Duration) {
        self.mount_signature_writes(Some(delay), None, 1).await;
    }

    /// Signature writes fail with `status` (5xx) and store nothing.
    pub async fn signature_writes_fail(&self, status: u16) {
        self.mount_signature_writes(None, Some(status), 1).await;
    }

    async fn mount_signature_writes(
        &self,
        delay: Option<Duration>,
        refuse_with: Option<u16>,
        priority: u8,
    ) {
        Mock::given(method("PUT"))
            .and(path("/v1/internal/chat-signatures"))
            .respond_with(StoreWrites {
                store: self.signatures.clone(),
                delay,
                refuse_with,
            })
            .with_priority(priority)
            .mount(&self.server)
            .await;
    }

    /// `GET /v1/internal/chat-signatures/{chat_id}` returns `body`.
    pub async fn signature_for(&self, chat_id: &str, body: Value) {
        Mock::given(method("GET"))
            .and(path(format!("/v1/internal/chat-signatures/{chat_id}")))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&self.server)
            .await;
    }

    /// `GET /v1/internal/chat-signatures/{chat_id}` answers a read-limited caller: a miss body
    /// with `Retry-After`, still a 200.
    pub async fn signature_read_limited(&self, chat_id: &str) {
        Mock::given(method("GET"))
            .and(path(format!("/v1/internal/chat-signatures/{chat_id}")))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("Retry-After", "2")
                    .set_body_json(signature_miss_fixture(false)),
            )
            .mount(&self.server)
            .await;
    }

    /// `GET /v1/internal/chat-signatures/{chat_id}` returns `body` to the caller holding `key`
    /// only: the platform decides a disconnect from the caller's own key.
    pub async fn signature_for_caller(&self, key: &str, chat_id: &str, body: Value) {
        Mock::given(method("GET"))
            .and(path(format!("/v1/internal/chat-signatures/{chat_id}")))
            .and(header("authorization", format!("Bearer {key}").as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&self.server)
            .await;
    }

    /// `GET /v1/internal/chat-signatures/{chat_id}` fails with `status`.
    pub async fn signature_read_fails(&self, chat_id: &str, status: u16) {
        Mock::given(method("GET"))
            .and(path(format!("/v1/internal/chat-signatures/{chat_id}")))
            .respond_with(ResponseTemplate::new(status))
            .mount(&self.server)
            .await;
    }

    /// `GET /v1/internal/chat-signatures/{chat_id}` fails once with `status` (5xx), then returns
    /// `body`: a transient platform failure.
    pub async fn signature_fails_once_then(&self, chat_id: &str, status: u16, body: Value) {
        self.signature_first_then(chat_id, ResponseTemplate::new(status), body)
            .await;
    }

    /// `GET /v1/internal/chat-signatures/{chat_id}` answers the first call after `delay` (past
    /// the client's read timeout), then returns `body` at once.
    pub async fn signature_hangs_once_then(&self, chat_id: &str, delay: Duration, body: Value) {
        let slow = ResponseTemplate::new(200)
            .set_body_json(body.clone())
            .set_delay(delay);
        self.signature_first_then(chat_id, slow, body).await;
    }

    async fn signature_first_then(&self, chat_id: &str, first: ResponseTemplate, body: Value) {
        let signature_path = format!("/v1/internal/chat-signatures/{chat_id}");
        Mock::given(method("GET"))
            .and(path(signature_path.as_str()))
            .respond_with(first)
            .up_to_n_times(1)
            .mount(&self.server)
            .await;
        Mock::given(method("GET"))
            .and(path(signature_path.as_str()))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(&self.server)
            .await;
    }

    /// Mounts an arbitrary wiremock `Mock` on this server.
    pub async fn mount(&self, mock: Mock) {
        mock.mount(&self.server).await;
    }

    /// Every request received so far.
    pub async fn requests(&self) -> Vec<Request> {
        self.server.received_requests().await.unwrap_or_default()
    }

    /// Requests to `path` with `method`, in arrival order.
    pub async fn calls(&self, http_method: &str, request_path: &str) -> Vec<Request> {
        self.requests()
            .await
            .into_iter()
            .filter(|r| r.method.as_str() == http_method && r.url.path() == request_path)
            .collect()
    }

    /// How many requests have arrived; pass it to [`Self::outbound_since`] to scope a check
    /// to one client request.
    pub async fn mark(&self) -> usize {
        self.requests().await.len()
    }

    /// The `METHOD path` of each request-driven cloud-platform call made after `mark`, in
    /// arrival order. The runtime-configuration load and poll are the process's own, not a
    /// request's, and are left out ([`RUNTIME_CONFIG_CALL`]); read them with [`Self::calls`].
    pub async fn outbound_since(&self, mark: usize) -> Vec<String> {
        self.requests()
            .await
            .iter()
            .skip(mark)
            .map(|r| format!("{} {}", r.method, r.url.path()))
            .filter(|call| call != RUNTIME_CONFIG_CALL)
            .collect()
    }

    /// Fails unless every cloud-platform call after `mark` is on `allowed`. This is the
    /// per-request egress allow-list: today's contract is [`TODAY_PER_REQUEST_CALLS`]; the
    /// target contract is a single admission call, so tightening is a one-line change.
    pub async fn assert_only_calls(&self, mark: usize, allowed: &[&str]) {
        let made = self.outbound_since(mark).await;
        let extra: Vec<_> = made
            .iter()
            .filter(|c| !allowed.contains(&c.as_str()))
            .collect();
        assert!(
            extra.is_empty(),
            "unexpected outbound calls {extra:?} (allowed {allowed:?})"
        );
    }

    /// Fails unless the calls made after `mark` are exactly `expected` (order ignored, a
    /// repeated call counted each time). The allow-list above bounds what a request may call;
    /// this pins how many times, so a second admission or a per-item lookup (N+1) fails.
    pub async fn assert_calls_since(&self, mark: usize, expected: &[&str]) {
        let mut made = self.outbound_since(mark).await;
        let mut expected: Vec<String> = expected.iter().map(|c| c.to_string()).collect();
        made.sort();
        expected.sort();
        assert_eq!(made, expected, "cloud-platform calls made since the mark");
    }

    /// Fails unless the calls made after `mark` are the per-request shape: exactly one
    /// admission call, and nothing else beyond the catalog reads of [`TODAY_PER_REQUEST_CALLS`]
    /// and the signature write of a route that signs, each at most [`MAX_PER_ENDPOINT`] times
    /// (a model is looked up with and without alias resolution). A second admission, a call
    /// to another endpoint or a per-item lookup (N+1) fails. Shrink the allowances as the
    /// calls leave the request path.
    pub async fn assert_one_admission_since(&self, mark: usize) {
        let made = self.outbound_since(mark).await;
        let admissions = made.iter().filter(|c| *c == ADMISSION_CALL).count();
        let others: Vec<&String> = made.iter().filter(|c| *c != ADMISSION_CALL).collect();
        let allowed = |call: &String| {
            TODAY_PER_REQUEST_CALLS.contains(&call.as_str()) || call == SIGNATURE_WRITE_CALL
        };
        let repeated = others
            .iter()
            .any(|call| others.iter().filter(|c| c == &call).count() > MAX_PER_ENDPOINT);
        assert!(
            admissions == 1 && others.iter().all(|c| allowed(c)) && !repeated,
            "expected one admission call and only allowed calls at most {MAX_PER_ENDPOINT} times \
             each; got {admissions} admission calls and {others:?}"
        );
    }

    /// The bearer token each matching request carried, in arrival order.
    pub async fn bearers(&self, http_method: &str, request_path: &str) -> Vec<String> {
        self.calls(http_method, request_path)
            .await
            .iter()
            .map(|r| {
                r.headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .trim_start_matches("Bearer ")
                    .to_string()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The grant fixture is exactly what the production decoder reads.
    #[test]
    fn grant_fixture_decodes_with_the_production_type() {
        let grant = GrantFixture::tenant()
            .allowed_models(&["m"])
            .concurrent_limit(3);
        let decoded: cp_client::Grant = serde_json::from_value(grant.json()).unwrap();
        assert_eq!(decoded.organization_id, grant.organization_id.to_string());
        assert_eq!(decoded.allowed_models, Some(vec!["m".to_string()]));
        assert_eq!(decoded.concurrent_limit, Some(3));
    }

    /// The runtime-configuration fixture is exactly what the production decoder reads.
    #[test]
    fn runtime_config_fixture_decodes_with_the_production_type() {
        let doc: cp_client::runtime_config::RuntimeConfigDoc =
            serde_json::from_value(default_runtime_config()).unwrap();
        assert_eq!(doc.version, 1);
        let served = runtime_config(
            2,
            json!({"attested_3p": {"disabled_sources": ["chutes"]}}),
            1,
        );
        let doc: cp_client::runtime_config::RuntimeConfigDoc =
            serde_json::from_value(served).unwrap();
        assert_eq!(doc.settings.len(), 3);
        assert!(doc.settings["attested_3p"]["disabled_sources"].is_array());
    }
}
