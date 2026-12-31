mod attestation;
mod connections;
pub mod ephemeral;
mod fleet;
mod headers_errors;
mod prefix_router;
mod send;
#[cfg(test)]
mod signature_recovery_tests;
mod signatures;
#[cfg(test)]
mod systemone_tests;
#[cfg(test)]
mod tracing_context_tests;
#[cfg(test)]
mod verbatim_tests;

use crate::spki_verifier::{FingerprintState, SharedTlsRoots};
use crate::{
    is_client_audio_input_status, models::StreamOptions, sse_parser::new_sse_parser,
    AttestationError, AudioTranscriptionError, AudioTranscriptionParams,
    AudioTranscriptionResponse, ChatCompletionParams, ChatCompletionResponse,
    ChatCompletionResponseWithBytes, ChatSignature, CompletionError, CompletionParams,
    EmbeddingError, ImageEditError, ImageEditParams, ImageEditResponseWithBytes,
    ImageGenerationError, ImageGenerationParams, ImageGenerationResponse,
    ImageGenerationResponseWithBytes, InferenceProvider, ListModelsError, ModelInfo,
    ModelsResponse, PrivacyClassifyError, RerankError, RerankParams, RerankResponse, ScoreError,
    ScoreParams, ScoreResponse, StreamingResult, SystemOneRequest, SystemOneResponseWithBytes,
};
use async_trait::async_trait;
use fleet::Fleet;
use headers_errors::{
    classify_upstream_http_error, format_error_chain, headers_are_e2ee_v4,
    insert_tracing_context_headers, is_reqwest_pre_execution_connect_error,
    map_non_chat_dispatch_error, to_embedding_error, to_image_gen_error, to_privacy_classify_error,
    to_rerank_error, to_score_error, NonChatEndpoint, PreparedChatPayload,
};
use prefix_router::PrefixRouter;
use reqwest::{header::HeaderValue, Client};
use send::TtftProbe;
use signatures::SignatureConnection;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
#[cfg(test)]
use {
    crate::SSEEvent,
    signatures::{signature_fetch_backoff, SIGNATURE_FETCH_BACKOFFS_MS},
};

/// Response header advertised by `inference-proxy` builds that hash received
/// wire bodies directly (never honoring `X-Request-Hash`) and accept
/// `X-NearAI-Include-Usage` and `X-NearAI-Cache-Salt` from trusted gateways.
pub const VERBATIM_REQUEST_HEADER: &str = "x-nearai-verbatim-request";

/// Trusted-gateway header asking a verbatim-capable `inference-proxy` to inject
/// streaming usage options (`include_usage` and `continuous_usage_stats`)
/// after hashing the wire request body.
pub const INCLUDE_USAGE_HEADER: &str = "x-nearai-include-usage";

/// Trusted-gateway header passing the organization-scoped `cache_salt` to a
/// verbatim-capable `inference-proxy` so it can inject `cache_salt` post-hash.
pub const CACHE_SALT_HEADER: &str = "x-nearai-cache-salt";

/// True when an upstream HTTP response advertises verbatim request forwarding.
pub fn response_supports_verbatim_request(response: &reqwest::Response) -> bool {
    response
        .headers()
        .get(VERBATIM_REQUEST_HEADER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == "1")
}

fn deadline_error() -> CompletionError {
    CompletionError::Timeout {
        operation: "Signature fetch on a new connection".to_string(),
        timeout_seconds: 0,
    }
}

/// Request-body keys that name the tracing ids. Cloud-api no longer puts
/// them in `extra` (the ids travel in [`crate::tracing_context`]); every
/// provider still drops them so a client body field of the same name cannot
/// reach a backend or be taken for an authenticated id.
pub(crate) mod tracing_headers {
    pub const REQUEST_ID: &str = "x_request_id";
    pub const ORG_ID: &str = "x_org_id";
    pub const WORKSPACE_ID: &str = "x_workspace_id";
}

/// Internal upstream routing headers, never taken from client input: a key of
/// either name in `params.extra` is dropped.
pub mod upstream_headers {
    /// The replica index on the target backend.
    pub const REPLICA_HINT: &str = "x-nearai-replica";
    /// The host id that goes with [`REPLICA_HINT`].
    pub const REPLICA_HINT_HOST: &str = "x-nearai-replica-host";

    /// Every header above: none may come from client input.
    pub(crate) const ALL: [&str; 2] = [REPLICA_HINT, REPLICA_HINT_HOST];
}

/// Encryption header keys used in params.extra for passing encryption information.
/// `pub(crate)` so other providers (e.g. the Chutes path) can strip/reject these
/// internal client-E2EE markers instead of hardcoding the strings.
pub(crate) mod encryption_headers {
    /// Key for signing algorithm (x-signing-algo header)
    pub const SIGNING_ALGO: &str = "x_signing_algo";
    /// Key for client public key (x-client-pub-key header)
    pub const CLIENT_PUB_KEY: &str = "x_client_pub_key";
    /// Key for model public key (x-model-pub-key header)
    /// Forward this pin only when the model must verify an ephemeral key.
    pub const MODEL_PUB_KEY: &str = "x_model_pub_key";
    /// Key for encryption version (x-encryption-version header)
    pub const ENCRYPTION_VERSION: &str = "x_encryption_version";
    pub const KEY_MODE: &str = "x_key_mode";
    /// Key for full field encryption opt-in (x-encrypt-all-fields header)
    pub const ENCRYPT_ALL_FIELDS: &str = "x_encrypt_all_fields";
}

/// Retired routing keys in `params.extra`. Nothing writes or reads these; they
/// stay on a deny-list so a client-supplied value is still stripped before any
/// upstream (this provider, Chutes, external).
pub mod placement_headers {
    /// The retired affinity-key and affinity-source extra keys.
    pub const LEGACY_DENIED_EXTRA_KEYS: [&str; 2] =
        ["x_placement_affinity", "x_placement_affinity_source"];
}

/// True when a client's raw JSON `extra` fields contain any internal header
/// marker or engine-control keys that `cloud-api` strips before sending a
/// serialized body.
pub fn contains_stripped_internal_keys(
    extra: &std::collections::HashMap<String, serde_json::Value>,
) -> bool {
    placement_headers::LEGACY_DENIED_EXTRA_KEYS
        .iter()
        .chain(upstream_headers::ALL.iter())
        .chain(
            [
                "rid",
                "request_id",
                "priority",
                "request_priority",
                tracing_headers::REQUEST_ID,
                tracing_headers::ORG_ID,
                tracing_headers::WORKSPACE_ID,
                encryption_headers::SIGNING_ALGO,
                encryption_headers::CLIENT_PUB_KEY,
                encryption_headers::MODEL_PUB_KEY,
                encryption_headers::ENCRYPTION_VERSION,
                encryption_headers::KEY_MODE,
                encryption_headers::ENCRYPT_ALL_FIELDS,
            ]
            .iter(),
        )
        .any(|key| extra.contains_key(*key))
}

/// Configuration for vLLM provider.
///
/// Two timeouts are kept independent because they have very different shapes:
/// - **Completion** (chat/text completion, audio, image, embeddings, rerank, score):
///   reasoning models routinely take several minutes per request. The timeout has
///   to be generous enough that the model can finish its CoT before we give up.
/// - **Control** (models list, attestation report, signature fetch, streaming TTFB):
///   these are metadata or first-byte ops that should return promptly. A long timeout
///   here just delays the user's error message when something is actually wrong.
///
/// Both are tunable per-deployment via env vars (see `Config::new`).
#[derive(Clone)]
pub struct Config {
    pub base_url: String,
    pub api_key: Option<String>,
    /// Total per-request timeout for completion-style operations.
    pub completion_timeout_seconds: i64,
    /// Total per-request timeout for control-plane operations and streaming TTFB.
    pub control_timeout_seconds: i64,
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Config")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field(
                "completion_timeout_seconds",
                &self.completion_timeout_seconds,
            )
            .field("control_timeout_seconds", &self.control_timeout_seconds)
            .finish()
    }
}

impl Config {
    /// Default completion timeout. Reasoning models can spend several minutes
    /// on a single non-streaming request; 600s is a comfortable ceiling that
    /// still surfaces genuinely stuck requests.
    pub const DEFAULT_COMPLETION_TIMEOUT_SECS: i64 = 600;
    /// Default control timeout. Covers TTFB on streaming requests, attestation
    /// report fetches, models-list and signature lookups. Reasoning models
    /// (GLM-5.1, Qwen3.5) can delay TTFB by minutes when the backend queues a
    /// request behind a long thinking phase, and attestation TDX-quote + GPU
    /// evidence collection can also cross 90s under load. 300s gives enough
    /// headroom for those without masking a sustained backend stall.
    pub const DEFAULT_CONTROL_TIMEOUT_SECS: i64 = 300;

    /// Construct a config. The `timeout_seconds` parameter, when supplied, sets
    /// the **completion** timeout only (control stays at its default / env value).
    /// When `None`, both timeouts are read from env vars:
    /// `VLLM_PROVIDER_COMPLETION_TIMEOUT` and `VLLM_PROVIDER_CONTROL_TIMEOUT`.
    pub fn new(base_url: String, api_key: Option<String>, timeout_seconds: Option<i64>) -> Self {
        let completion = timeout_seconds.unwrap_or_else(Self::completion_timeout_from_env);
        let control = Self::control_timeout_from_env();
        Self {
            base_url,
            api_key,
            completion_timeout_seconds: completion,
            control_timeout_seconds: control,
        }
    }

    /// Read the completion timeout from env, falling back to the default.
    pub fn completion_timeout_from_env() -> i64 {
        std::env::var("VLLM_PROVIDER_COMPLETION_TIMEOUT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Self::DEFAULT_COMPLETION_TIMEOUT_SECS)
    }

    /// Read the control timeout from env, falling back to the default.
    pub fn control_timeout_from_env() -> i64 {
        std::env::var("VLLM_PROVIDER_CONTROL_TIMEOUT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(Self::DEFAULT_CONTROL_TIMEOUT_SECS)
    }

    pub fn completion_timeout(&self) -> Duration {
        Duration::from_secs(self.completion_timeout_seconds.max(0) as u64)
    }

    pub fn control_timeout(&self) -> Duration {
        Duration::from_secs(self.control_timeout_seconds.max(0) as u64)
    }
}

fn merge_model_responses(responses: Vec<ModelsResponse>) -> ModelsResponse {
    let mut responses = responses.into_iter();
    let Some(mut merged) = responses.next() else {
        return ModelsResponse {
            object: "list".to_string(),
            data: Vec::new(),
        };
    };

    let mut by_id: HashMap<String, usize> = merged
        .data
        .iter()
        .enumerate()
        .map(|(index, model)| (model.id.clone(), index))
        .collect();

    for response in responses {
        for model in response.data {
            if let Some(index) = by_id.get(&model.id).copied() {
                merge_model_metadata(&mut merged.data[index], &model);
            } else {
                by_id.insert(model.id.clone(), merged.data.len());
                merged.data.push(model);
            }
        }
    }

    merged
}

fn merge_model_metadata(existing: &mut ModelInfo, candidate: &ModelInfo) {
    if let Some(context_length) = [
        existing.advertised_context_length(),
        candidate.advertised_context_length(),
    ]
    .into_iter()
    .flatten()
    .max()
    {
        existing.context_length = Some(context_length);
        if let Some(provider) = existing.top_provider.as_mut() {
            provider.context_length = Some(context_length);
        }
    }

    if let Some(max_output_length) = [
        existing.advertised_max_output_length(),
        candidate.advertised_max_output_length(),
    ]
    .into_iter()
    .flatten()
    .max()
    {
        existing.max_output_length = Some(max_output_length);
        if let Some(provider) = existing.top_provider.as_mut() {
            provider.max_completion_tokens = Some(max_output_length);
        }
    }
}

struct ModelsRequest {
    client: Client,
    headers: reqwest::header::HeaderMap,
    timeout: Duration,
    url: String,
}

async fn send_models_request(
    request: ModelsRequest,
) -> Result<(ModelsResponse, bool), ListModelsError> {
    let response = request
        .client
        .get(&request.url)
        .headers(request.headers)
        .timeout(request.timeout)
        .send()
        .await
        .map_err(|e| ListModelsError::FetchError(format!("{e:?}")))?;

    if !response.status().is_success() {
        return Err(ListModelsError::FetchError(format!(
            "HTTP {}: {}",
            response.status(),
            response.status().canonical_reason().unwrap_or("Unknown")
        )));
    }

    let verbatim = response_supports_verbatim_request(&response);
    let models_response = response
        .json()
        .await
        .map_err(|_| ListModelsError::InvalidResponse)?;

    Ok((models_response, verbatim))
}

/// vLLM provider implementation
///
/// Provides inference through vLLM's OpenAI-compatible API endpoints.
/// Supports both chat completions and text completions with streaming.
pub struct Provider {
    /// All NEAR-AI model-proxy state and behavior: config + clients, the TLS
    /// fingerprint pin state, the backend verifier, and the routing state
    /// (prefix affinity, rotation-index addressing, signature pins). Provider is
    /// becoming a thin trait adapter over this; methods currently still on the
    /// provider read their state via `self.fleet.*` until they move too.
    fleet: Arc<Fleet>,
}

impl Provider {
    /// Create a new vLLM provider with the given configuration.
    /// Without a `BackendVerifier`, per-index clients are pre-created eagerly
    /// (legacy behavior for tests and non-TEE environments).
    pub fn new(config: Config) -> Self {
        let fingerprint_state = Arc::new(std::sync::RwLock::new(FingerprintState::Bootstrap));
        Self::new_with_fingerprint_state(config, fingerprint_state)
    }

    /// Create a new vLLM provider sharing an existing fingerprint state.
    /// Without a `BackendVerifier`, per-index clients are pre-created eagerly.
    pub fn new_with_fingerprint_state(
        config: Config,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
    ) -> Self {
        Self::build(
            config,
            fingerprint_state,
            None,
            Self::inline_verify_concurrency_from_env(),
        )
    }

    /// Create a new vLLM provider with inline backend verification.
    /// Per-index clients are created lazily: on first use, the verifier connects
    /// to the index's backend, verifies attestation, pins the fingerprint, and
    /// returns a client whose H2 connection is pinned to that verified backend.
    pub fn new_with_verifier(
        config: Config,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
        verifier: Arc<dyn crate::BackendVerifier>,
    ) -> Self {
        Self::build(
            config,
            fingerprint_state,
            Some(verifier),
            Self::inline_verify_concurrency_from_env(),
        )
    }

    /// Test-only constructor that accepts an explicit `inline_verify_concurrency`
    /// so tests can exercise the semaphore logic without mutating env vars.
    #[cfg(test)]
    fn new_with_verifier_and_concurrency(
        config: Config,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
        verifier: Arc<dyn crate::BackendVerifier>,
        inline_verify_concurrency: usize,
    ) -> Self {
        Self::build(
            config,
            fingerprint_state,
            Some(verifier),
            inline_verify_concurrency,
        )
    }

    /// Read `INLINE_VERIFY_CONCURRENCY` from the environment, falling back to 4.
    fn inline_verify_concurrency_from_env() -> usize {
        std::env::var("INLINE_VERIFY_CONCURRENCY")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4)
            .max(1)
    }

    fn build(
        config: Config,
        fingerprint_state: Arc<std::sync::RwLock<FingerprintState>>,
        backend_verifier: Option<Arc<dyn crate::BackendVerifier>>,
        inline_verify_concurrency: usize,
    ) -> Self {
        let tls_roots = SharedTlsRoots::load();

        // reqwest's read_timeout is a per-chunk idle timeout. For non-streaming
        // chat completion the connection is silent the entire inference time
        // (server computes, then sends the body in one shot) — so read_timeout
        // must be ≥ completion_timeout or it fires first and bypasses our
        // configured per-request budget.
        let completion_timeout = config.completion_timeout();
        let control_timeout = config.control_timeout();

        // General-purpose client for non-completion requests. Like the fallback
        // and bucket clients, it does not follow redirects: every request goes
        // to a URL derived from `base_url`, and backends do not redirect.
        let client = Client::builder()
            .use_preconfigured_tls(tls_roots.build_config(fingerprint_state.clone()))
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(90))
            .read_timeout(control_timeout)
            .build()
            .expect("Failed to create HTTP client");

        // Fallback client: like the general client but with completion-timeout
        // read settings, so it can be used for long-running inference requests
        // when inline bucket verification fails.
        let fallback_client = Client::builder()
            .use_preconfigured_tls(tls_roots.build_config(fingerprint_state.clone()))
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(90))
            .read_timeout(completion_timeout)
            .build()
            .expect("Failed to create fallback HTTP client");

        let inline_verify_concurrency = inline_verify_concurrency.max(1);
        let verification_semaphore = Arc::new(Semaphore::new(inline_verify_concurrency));

        let prefix_router = Arc::new(PrefixRouter::new());

        // Per-index clients: one slot per rotation index, sized to the hard
        // fan-out cap. Lazily filled when a verifier is available (each index
        // gets a verified client pinned to backend `i` on first use), or
        // eagerly pre-created (legacy / non-TEE mode).
        let index_clients: Vec<std::sync::Mutex<Option<crate::VerifiedBackendClient>>> =
            if backend_verifier.is_some() {
                (0..crate::rotation::MAX_FANOUT)
                    .map(|_| std::sync::Mutex::new(None))
                    .collect()
            } else {
                (0..crate::rotation::MAX_FANOUT)
                    .map(|_| {
                        let builder = Client::builder()
                            .use_preconfigured_tls(
                                tls_roots.build_config(fingerprint_state.clone()),
                            )
                            .pool_max_idle_per_host(1)
                            .http2_adaptive_window(true)
                            .connect_timeout(Duration::from_secs(5))
                            .read_timeout(completion_timeout);
                        // Index clients need the H2 connection to stay sticky to a
                        // single backend across long idle gaps; see
                        // `crate::bucket_keepalive`.
                        let c = crate::bucket_keepalive::apply(builder)
                            .build()
                            .expect("Failed to create index HTTP client");
                        std::sync::Mutex::new(Some(crate::VerifiedBackendClient {
                            client: c,
                            verbatim_request: crate::VerbatimRequestSupport::Legacy,
                        }))
                    })
                    .collect()
            };

        // Pre-parse the base URL into rotation parts once. URLs that don't fit
        // the rotation scheme (one-label host, IP literal, etc.) yield `None`,
        // disabling rotation fallback for that provider — the canonical-SNI
        // attempt's error simply propagates as it did before.
        let rotation_parts = url::Url::parse(&config.base_url)
            .ok()
            .as_ref()
            .and_then(crate::rotation::split_inference_url);

        Self {
            fleet: Arc::new(Fleet::new(
                rotation_parts,
                prefix_router,
                index_clients,
                config,
                client,
                tls_roots,
                fallback_client,
                verification_semaphore,
                fingerprint_state,
                backend_verifier,
            )),
        }
    }

    /// Access the provider's configuration.
    pub fn config(&self) -> &Config {
        &self.fleet.config
    }

    /// Get a reference to the shared fingerprint state.
    pub fn fingerprint_state(&self) -> Arc<std::sync::RwLock<FingerprintState>> {
        self.fleet.fingerprint_state.clone()
    }

    /// Add a verified SPKI fingerprint. Transitions Bootstrap → Pinned,
    /// or adds to existing Pinned set. Unblocks a Blocked provider.
    pub fn add_verified_fingerprint(&self, fingerprint: String) {
        self.fleet
            .fingerprint_state
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .add_fingerprint(fingerprint);
    }

    /// Block all TLS connections (attestation verification failed).
    /// Only blocks from Bootstrap state — does not override existing Pinned fingerprints.
    pub fn block_connections(&self) {
        self.fleet.block_connections();
    }

    /// Returns the number of verified fingerprints currently pinned.
    pub fn pinned_fingerprint_count(&self) -> usize {
        self.fleet.pinned_fingerprint_count()
    }

    /// Spawn background tasks to pre-warm the live per-index clients (delegates
    /// to [`Fleet::pre_warm`]; no-op without a verifier or before any
    /// fingerprint is pinned).
    pub fn pre_warm(self: Arc<Self>) {
        self.fleet.clone().pre_warm();
    }
}

#[async_trait]
impl InferenceProvider for Fleet {
    fn signature_fetch_timeout(&self) -> Option<Duration> {
        Some(self.config.control_timeout())
    }

    fn supports_systemone(&self) -> bool {
        true
    }

    async fn systemone(
        &self,
        request: SystemOneRequest,
        request_hash: String,
        model_pub_key: Option<&str>,
    ) -> Result<SystemOneResponseWithBytes, CompletionError> {
        let mut headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        headers.insert(
            "X-Request-Hash",
            HeaderValue::from_str(&request_hash)
                .map_err(|_| CompletionError::CompletionError("Invalid request hash".into()))?,
        );
        let mut lease = self.acquire_systemone_index(&request_hash, model_pub_key);
        let route_key = lease.as_ref().map(|lease| lease.route_key());
        let indices = match &lease {
            Some(lease) => std::iter::once(lease.index())
                .chain(self.fallback_indices_for(lease.index(), model_pub_key))
                .map(Some)
                .collect::<Vec<_>>(),
            None => vec![None],
        };
        let timeout_seconds = self.config.completion_timeout_seconds.max(1) as u64;
        let mut last_error = None;
        for index in indices {
            let _lease = lease.take().or_else(|| {
                index
                    .zip(route_key)
                    .map(|(index, key)| self.reserve_index(key, index))
            });
            let attempt = async {
                let (client, url) = match index {
                    Some(index) => (
                        self.get_or_verify_index_client(index).await?.client,
                        self.rotation_url(index as u64, "/v1/systemone")
                            .expect("rotation lease requires a rotation URL"),
                    ),
                    None => (
                        self.fallback_client.clone(),
                        format!("{}/v1/systemone", self.config.base_url),
                    ),
                };
                let response = client
                    .post(url)
                    .headers(headers.clone())
                    .json(&request)
                    .timeout(Duration::from_secs(timeout_seconds))
                    .send()
                    .await
                    .map_err(|e| crate::systemone::transport_error(e, timeout_seconds))?;
                let response = crate::systemone::read_response(response, &request, false).await?;
                let decision_id = response.provider_decision_id()?;
                if let Some(index) = index {
                    self.signature_rotation
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(decision_id.to_owned(), index as u64);
                }
                Ok(response)
            }
            .await;
            match attempt {
                Ok(response) => return Ok(response),
                Err(error) => {
                    // Never replay a successful but malformed response or an
                    // ambiguous read timeout. Those may already have incurred cost.
                    let retryable = match &error {
                        CompletionError::HttpError { status_code, .. } => {
                            Self::is_rotation_retryable_status(*status_code)
                        }
                        CompletionError::CompletionError(_) => true,
                        _ => false,
                    };
                    if !retryable {
                        return Err(error);
                    }
                    if let Some(index) = index {
                        if matches!(error, CompletionError::CompletionError(_)) {
                            self.clear_index(index);
                        }
                    }
                    last_error = Some(error);
                }
            }
        }
        Err(last_error.expect("at least one System One backend was attempted"))
    }

    /// NEAR's own attested fleet. `Provider` (which wraps `Fleet`) is what the pool
    /// actually registers, but mirror the tier here too so the verifiable filter can
    /// never misclassify a `Fleet` as plaintext if one is ever pooled directly.
    fn tier(&self) -> crate::ProviderTier {
        crate::ProviderTier::Near
    }

    fn provider_source(&self) -> crate::ProviderSource {
        crate::ProviderSource::Vllm
    }

    async fn get_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<ChatSignature, CompletionError> {
        self.fetch_signature(chat_id, signing_algo, &SignatureConnection::Pooled)
            .await
    }

    fn chat_signature_backend_index(&self, chat_id: &str) -> Option<u64> {
        self.signature_rotation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat_id)
            .copied()
    }

    async fn get_signatures_on_new_connection(
        &self,
        chat_id: &str,
        signing_algos: &[&'static str],
        backend_index: u64,
        deadline: tokio::time::Instant,
        results: crate::SignatureResults,
    ) {
        // One verified connection for all algorithms, no fallback if it fails.
        let client = match tokio::time::timeout_at(
            deadline,
            self.verify_new_index_client(backend_index as usize),
        )
        .await
        {
            Ok(Ok(client)) => Ok(client),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(deadline_error()),
        };
        let client = match client {
            Ok(client) => client,
            Err(error) => {
                for algo in signing_algos {
                    let _ = results.send((algo, Err(error.clone())));
                }
                return;
            }
        };
        // After a backend count change the index may name another verified
        // backend, which ends as a 404 for this chat; accepted.
        let connection = SignatureConnection::New {
            index: backend_index,
            client,
        };
        futures_util::future::join_all(signing_algos.iter().map(|algo| async {
            let fetch = self.fetch_signature(chat_id, Some(algo.to_string()), &connection);
            let result = tokio::time::timeout_at(deadline, fetch)
                .await
                .unwrap_or_else(|_| Err(deadline_error()));
            let _ = results.send((*algo, result));
        }))
        .await;
    }

    fn pin_chat_connection(&self, request_hash: &str, chat_id: &str) {
        self.pin_chat(request_hash, chat_id);
    }

    fn unpin_chat_connection(&self, chat_id: &str) {
        self.unpin_chat(chat_id);
    }

    fn set_backend_count(&self, count: usize) {
        self.store_backend_count(count);
    }

    fn set_known_backend_keys(&self, keys: std::collections::HashSet<String>) {
        Fleet::set_known_backend_keys(self, keys);
    }

    fn count_generation(&self) -> u64 {
        self.current_count_generation()
    }

    fn apply_discovery(&self, push: crate::DiscoveryPush) -> bool {
        self.apply_discovery_push(push)
    }

    fn chat_signature_algorithms(&self, chat_id: &str) -> &'static [&'static str] {
        self.ephemeral_receipts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(chat_id)
            .map_or(&["ecdsa", "ed25519"], |algorithm| algorithm.as_slice())
    }

    async fn resolve_ephemeral_model_key(
        &self,
        model: &str,
        key: &str,
    ) -> Result<bool, CompletionError> {
        self.resolve_ephemeral_route(model, key).await
    }

    async fn get_ephemeral_attestation_reports(
        &self,
        model: String,
        signing_algo: String,
        nonce: String,
        signing_address: Option<String>,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.collect_attestation_reports(attestation::ReportQuery::ephemeral(
            model,
            signing_algo,
            nonce,
            signing_address,
        ))
        .await
    }

    async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError> {
        self.fetch_attestation_at(
            &self.client,
            &self.config.base_url,
            &attestation::ReportQuery::new(
                model,
                signing_algo,
                nonce,
                signing_address,
                include_tls_fingerprint,
            ),
        )
        .await
    }

    async fn get_attestation_reports(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.collect_attestation_reports(attestation::ReportQuery::new(
            model,
            signing_algo,
            nonce,
            signing_address,
            include_tls_fingerprint,
        ))
        .await
    }

    /// Lists all available models from the vLLM server
    async fn models(&self) -> Result<ModelsResponse, ListModelsError> {
        let canonical_url = format!("{}/v1/models", self.config.base_url);
        tracing::debug!("Listing models from vLLM server, url: {}", canonical_url);

        let headers = self.build_headers().map_err(ListModelsError::FetchError)?;
        let timeout = self.config.control_timeout();
        let client = self.client.clone();
        let rotation_count = self.rotation_count();
        let mut requests = Vec::with_capacity(rotation_count + 1);
        requests.push((
            None,
            ModelsRequest {
                client: client.clone(),
                headers: headers.clone(),
                timeout,
                url: canonical_url,
            },
        ));

        requests.extend((0..rotation_count).filter_map(|index| {
            self.rotation_url(index as u64, "/v1/models").map(|url| {
                (
                    Some(index),
                    ModelsRequest {
                        client: client.clone(),
                        headers: headers.clone(),
                        timeout,
                        url,
                    },
                )
            })
        }));

        let results = futures_util::future::join_all(requests.into_iter().map(
            |(rotation_index, request)| async move {
                (rotation_index, send_models_request(request).await)
            },
        ))
        .await;

        let mut responses = Vec::with_capacity(results.len());
        let mut first_error = None;
        for (rotation_index, result) in results {
            match result {
                Ok((response, verbatim)) => {
                    match rotation_index {
                        // Models listings may come from a front proxy: a hint.
                        Some(index) => self.observe_index_verbatim_hint(index, verbatim),
                        None => self.observe_fallback_verbatim_hint(verbatim),
                    }
                    responses.push(response);
                }
                Err(error) => {
                    let error_kind = match &error {
                        ListModelsError::FetchError(_) => "fetch",
                        ListModelsError::InvalidResponse => "invalid_response",
                        ListModelsError::Unknown => "unknown",
                    };
                    tracing::warn!(
                        is_rotation = rotation_index.is_some(),
                        error_kind,
                        "Failed to list models from backend"
                    );
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
            }
        }

        if responses.is_empty() {
            return Err(first_error.unwrap_or(ListModelsError::Unknown));
        }

        Ok(merge_model_responses(responses))
    }

    /// Performs a streaming chat completion request
    async fn chat_completion_stream(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<StreamingResult, CompletionError> {
        let mut streaming_params = params;
        let raw_body = streaming_params.raw_body.take();
        let cache_salt_header = streaming_params
            .upstream_cache_salt
            .as_ref()
            .and_then(|salt| HeaderValue::from_str(salt.as_str()).ok());
        // Ensure streaming and token usage are enabled on the legacy serialized
        // payload (used for un-upgraded backends or gateway-mutated bodies).
        // #666: self-hosted vLLM serves a verbatim copy of `ChatMessage.content`,
        // so drop Anthropic prompt-caching breakpoints before routing and
        // serialization.
        crate::strip_cache_control(&mut streaming_params.messages);
        streaming_params.set_stream_fields(Some(true));

        let mut base_headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        let request_hash_header = HeaderValue::from_str(&request_hash)
            .map_err(|e| CompletionError::CompletionError(format!("Invalid request hash: {e}")))?;

        Self::prepare_priority_header(&mut base_headers, &mut streaming_params);
        streaming_params.apply_upstream_cache_salt();
        // A client-supplied key of either name never reaches the upstream body.
        for key in upstream_headers::ALL {
            streaming_params.extra.remove(key);
        }
        // Prepare tracing headers (request_id, org_id, workspace_id)
        self.prepare_tracing_headers(&mut base_headers, &mut streaming_params.extra);
        // Prepare encryption headers
        let pinned_pub_key =
            self.prepare_encryption_headers(&mut base_headers, &mut streaming_params.extra);

        let payload = PreparedChatPayload {
            base_headers,
            request_hash_header,
            params: streaming_params,
            raw_body,
            cache_salt_header,
            is_stream: true,
        };

        if ephemeral::requested(&payload.base_headers) {
            let algorithm = ephemeral::ReceiptAlgorithm::from_headers(&payload.base_headers)?;
            let raw = payload.raw_body.clone().ok_or_else(|| {
                CompletionError::CompletionError(
                    "Ephemeral encryption requires a verbatim request".into(),
                )
            })?;
            let (headers, _) = payload.headers_and_body(true)?;
            let started = std::time::Instant::now();
            let (response, index, lease) = self
                .send_ephemeral_tracked(
                    "/v1/chat/completions",
                    headers,
                    raw,
                    ephemeral::DispatchOptions {
                        timeout: self.config.control_timeout(),
                        streaming: true,
                        messages: Some(&payload.params.messages),
                    },
                )
                .await?;
            self.pending_ephemeral_receipts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(request_hash.clone(), algorithm);
            if let Some(index) = index {
                self.pending_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(request_hash, index as u64);
            }
            let stream = crate::new_v4_sse_parser(response.bytes_stream(), true);
            return Ok(match index {
                Some(index) => Box::pin(TtftProbe::new(
                    stream,
                    self.backend_stats.clone(),
                    index,
                    payload.params.routing.prompt_tokens,
                    started,
                    lease,
                )),
                None => Box::pin(stream),
            });
        }

        let is_v4 = payload.is_e2ee_v4();
        if is_v4 {
            self.ensure_strict_v4_pin(pinned_pub_key.as_deref())?;
        }

        // Reserve a backend rotation index: deterministic prefix affinity keeps
        // initial requests cache-hot, established conversations stay on a
        // stable home, and TTFT steering excludes pathological backends.
        // `None` means rotation is unavailable (cold-start before discovery's
        // first count, or a non-rotation URL like `localhost`) - serve via the
        // canonical fallback path (no index, no per-backend measurement) so
        // those paths keep working unchanged.
        let route_lease = match self.acquire_chat_index(
            &payload.params.messages,
            pinned_pub_key.as_deref(),
            payload.params.routing.legacy_session_affinity.as_ref(),
            is_v4.then_some(request_hash.as_str()),
        ) {
            None => {
                let url = format!("{}/v1/chat/completions", self.config.base_url);
                let fallback_target = crate::VerifiedBackendClient {
                    client: self.fallback_client.clone(),
                    verbatim_request: self.fallback_verbatim_support(),
                };
                let supports_verbatim = self
                    .resolve_verbatim_for_attempt(
                        None,
                        &fallback_target,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (attempt_headers, attempt_body) =
                    payload.headers_and_body(supports_verbatim)?;
                let response = self
                    .send_streaming_chat_request(
                        &url,
                        attempt_headers,
                        attempt_body,
                        Some(&self.fallback_client),
                    )
                    .await?;
                self.observe_fallback_inference_response(&response);
                let sse_stream: StreamingResult = if is_v4 {
                    Box::pin(crate::new_v4_sse_parser(response.bytes_stream(), true))
                } else {
                    Box::pin(new_sse_parser(response.bytes_stream(), true))
                };
                return Ok(sse_stream);
            }
            Some(lease) => lease,
        };
        let index = route_lease.index();
        let route_key = route_lease.route_key();

        // The index client maintains a persistent H2 connection to a verified
        // backend (`<canonical>-i<index>.<base>`) via L4 passthrough -> prefix
        // cache hits. Index clients are lazily filled: on first use, inline
        // verification connects to the index's backend, verifies attestation,
        // and pins the client.
        let rotation_url = self.rotation_url(index as u64, "/v1/chat/completions");
        let url =
            rotation_url.unwrap_or_else(|| format!("{}/v1/chat/completions", self.config.base_url));
        let verified = self.get_or_verify_index_client(index).await?;
        let primary_verbatim = self
            .resolve_verbatim_for_attempt(
                Some(index),
                &verified,
                !is_v4 && payload.raw_body.is_some(),
            )
            .await;
        let (primary_headers, primary_body) = payload.headers_and_body(primary_verbatim)?;
        // Capture the send instant for the per-backend TTFT measurement.
        let started = std::time::Instant::now();
        let primary_send = match self
            .send_streaming_chat_request(
                &url,
                primary_headers,
                primary_body,
                Some(&verified.client),
            )
            .await
        {
            Ok(r) => {
                self.observe_index_inference_response(index, &r);
                Ok(r)
            }
            Err(orig_err)
                if if is_v4 {
                    Fleet::is_v4_pre_execution_connect_error(&orig_err)
                } else {
                    Fleet::is_connection_error(&orig_err)
                } =>
            {
                // Connection dropped or fingerprint mismatch on reconnect:
                // clear the index client and re-verify with a fresh attestation.
                self.clear_index(index);
                let fresh = self.get_or_verify_index_client(index).await?;
                let retry_verbatim = self
                    .resolve_verbatim_for_attempt(
                        Some(index),
                        &fresh,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (retry_headers, retry_body) = payload.headers_and_body(retry_verbatim)?;
                let retry_res = match self
                    .send_streaming_chat_request(
                        &url,
                        retry_headers,
                        retry_body,
                        Some(&fresh.client),
                    )
                    .await
                {
                    Err(CompletionError::E2eeReplay(_)) => Err(orig_err),
                    other => other,
                };
                if let Ok(ref r) = retry_res {
                    self.observe_index_inference_response(index, r);
                }
                retry_res
            }
            Err(e) => Err(e),
        };

        // Decision tree before exposing the stream:
        //   - HTTP-level retryable rejection (5xx/429, or 429/503 for v4): walk
        //     the other matching backend indices ordered by EMA.
        //   - HTTP 200 + first SSE chunk is a retryable error frame: walk
        //     matching siblings. A v4 first-frame `encrypted_abort` is returned
        //     directly to the caller because execution may already have started.
        //   - Otherwise: record the index, wrap the stream in a TTFT probe, and
        //     return it as the live stream.
        match primary_send {
            Ok(response) => {
                let stream: StreamingResult = if is_v4 {
                    Box::pin(crate::new_v4_sse_parser(response.bytes_stream(), true))
                } else {
                    Box::pin(new_sse_parser(response.bytes_stream(), true))
                };
                let (first_err_status, stream) =
                    Self::peek_first_payload_status_for(stream, is_v4).await;
                if let Some(status_code) = first_err_status {
                    drop(stream);
                    drop(route_lease);
                    self.try_stream_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        &request_hash,
                        CompletionError::HttpError {
                            status_code,
                            message: "Upstream stream emitted an error event".to_string(),
                            is_external: false,
                        },
                    )
                    .await
                } else {
                    self.pending_rotation
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert(request_hash, index as u64);
                    let probed: StreamingResult = Box::pin(TtftProbe::new(
                        stream,
                        self.backend_stats.clone(),
                        index,
                        payload.params.routing.prompt_tokens,
                        started,
                        Some(route_lease),
                    ));
                    Ok(probed)
                }
            }
            Err(canonical_err) => match &canonical_err {
                CompletionError::HttpError { status_code, .. }
                    if Fleet::is_rotation_retryable_status_for(*status_code, is_v4) =>
                {
                    drop(route_lease);
                    self.try_stream_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        &request_hash,
                        canonical_err,
                    )
                    .await
                }
                _ => Err(canonical_err),
            },
        }
    }

    /// Performs a chat completion request
    async fn chat_completion(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        let mut non_streaming_params = params;
        let raw_body = non_streaming_params.raw_body.take();
        let cache_salt_header = non_streaming_params
            .upstream_cache_salt
            .as_ref()
            .and_then(|salt| HeaderValue::from_str(salt.as_str()).ok());
        // #666: drop Anthropic prompt-caching breakpoints before forwarding to
        // self-hosted vLLM (see the streaming path for the rationale).
        crate::strip_cache_control(&mut non_streaming_params.messages);

        let mut base_headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        let request_hash_header = HeaderValue::from_str(&request_hash)
            .map_err(|e| CompletionError::CompletionError(format!("Invalid request hash: {e}")))?;

        Self::prepare_priority_header(&mut base_headers, &mut non_streaming_params);
        non_streaming_params.apply_upstream_cache_salt();
        // A client-supplied key of either name never reaches the upstream body.
        for key in upstream_headers::ALL {
            non_streaming_params.extra.remove(key);
        }
        // Prepare tracing headers (request_id, org_id, workspace_id)
        self.prepare_tracing_headers(&mut base_headers, &mut non_streaming_params.extra);
        // Prepare encryption headers
        let pinned_pub_key =
            self.prepare_encryption_headers(&mut base_headers, &mut non_streaming_params.extra);

        let payload = PreparedChatPayload {
            base_headers,
            request_hash_header,
            params: non_streaming_params,
            raw_body,
            cache_salt_header,
            is_stream: false,
        };

        let timeout_secs = self.config.completion_timeout_seconds.max(0) as u64;
        let timeout = Duration::from_secs(timeout_secs);

        // Distinguish timeout from other transport errors so the pool can refuse
        // to retry timeouts (a re-send hits the same model with the same prompt).
        // Connect-level timeouts are excluded: those usually indicate transient
        // network blips and are worth retrying via the index-clear path below.
        let map_send_err = |e: reqwest::Error| -> CompletionError {
            if e.is_timeout() && !e.is_connect() {
                CompletionError::Timeout {
                    operation: "chat_completion".to_string(),
                    timeout_seconds: timeout_secs,
                }
            } else {
                CompletionError::CompletionError(format_error_chain(&e))
            }
        };

        if ephemeral::requested(&payload.base_headers) {
            let algorithm = ephemeral::ReceiptAlgorithm::from_headers(&payload.base_headers)?;
            let raw = payload.raw_body.clone().ok_or_else(|| {
                CompletionError::CompletionError(
                    "Ephemeral encryption requires a verbatim request".into(),
                )
            })?;
            let (headers, _) = payload.headers_and_body(true)?;
            let (response, index, _lease) = self
                .send_ephemeral_tracked(
                    "/v1/chat/completions",
                    headers,
                    raw,
                    ephemeral::DispatchOptions {
                        timeout,
                        streaming: false,
                        messages: Some(&payload.params.messages),
                    },
                )
                .await?;
            let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();
            let response = crate::parse_v4_chat_completion_response(&raw_bytes)
                .map_err(CompletionError::InvalidResponse)?;
            self.ephemeral_receipts
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(response.id.clone(), algorithm);
            if let Some(index) = index {
                self.signature_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(response.id.clone(), index as u64);
            }
            return Ok(ChatCompletionResponseWithBytes {
                response,
                raw_bytes,
                serving: crate::ServingProvider::of(self),
            });
        }

        let is_v4 = payload.is_e2ee_v4();
        if is_v4 {
            self.ensure_strict_v4_pin(pinned_pub_key.as_deref())?;
        }

        // Reserve the backend rotation index (deterministic first-turn prefix
        // affinity, stable conversation homes, and latency steering). `None`
        // -> canonical fallback path (cold-start / non-rotation URL): one shot
        // via the non-pinned fallback client, no index recorded.
        let route_lease = match self.acquire_chat_index(
            &payload.params.messages,
            pinned_pub_key.as_deref(),
            payload.params.routing.legacy_session_affinity.as_ref(),
            is_v4.then_some(request_hash.as_str()),
        ) {
            None => {
                let url = format!("{}/v1/chat/completions", self.config.base_url);
                let fallback_target = crate::VerifiedBackendClient {
                    client: self.fallback_client.clone(),
                    verbatim_request: self.fallback_verbatim_support(),
                };
                let supports_verbatim = self
                    .resolve_verbatim_for_attempt(
                        None,
                        &fallback_target,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let (attempt_headers, attempt_body) =
                    payload.headers_and_body(supports_verbatim)?;
                let response = attempt_body
                    .apply(self.fallback_client.post(&url).headers(attempt_headers))
                    .timeout(timeout)
                    .send()
                    .await
                    .map_err(map_send_err)?;
                self.observe_fallback_inference_response(&response);
                if !response.status().is_success() {
                    let status_code = response.status().as_u16();
                    let error_text = response
                        .text()
                        .await
                        .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
                    return Err(classify_upstream_http_error(status_code, &error_text));
                }
                let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();
                let chat_completion_response: ChatCompletionResponse = if is_v4 {
                    crate::parse_v4_chat_completion_response(&raw_bytes)
                        .map_err(CompletionError::InvalidResponse)?
                } else {
                    serde_json::from_slice(&raw_bytes).map_err(|e| {
                        CompletionError::CompletionError(format!("Failed to parse response: {e}"))
                    })?
                };
                return Ok(ChatCompletionResponseWithBytes {
                    response: chat_completion_response,
                    raw_bytes,
                    serving: crate::ServingProvider::of(self),
                });
            }
            Some(lease) => lease,
        };
        let index = route_lease.index();
        let route_key = route_lease.route_key();

        // Route to the index's verified client, posting at the index's rotation
        // SNI so completion + signature land on the same backend.
        let rotation_url = self.rotation_url(index as u64, "/v1/chat/completions");
        let url =
            rotation_url.unwrap_or_else(|| format!("{}/v1/chat/completions", self.config.base_url));
        let verified = self.get_or_verify_index_client(index).await?;
        let primary_verbatim = self
            .resolve_verbatim_for_attempt(
                Some(index),
                &verified,
                !is_v4 && payload.raw_body.is_some(),
            )
            .await;

        let send = |target: &crate::VerifiedBackendClient, supports_verbatim: bool| {
            let (hdrs, body) = payload.headers_and_body(supports_verbatim)?;
            Ok::<_, CompletionError>(
                body.apply(target.client.post(&url).headers(hdrs))
                    .timeout(timeout)
                    .send(),
            )
        };

        let mut reconnect_orig_err: Option<CompletionError> = None;
        let response = match send(&verified, primary_verbatim)?.await {
            Ok(r) => {
                self.observe_index_inference_response(index, &r);
                r
            }
            // Connection dropped or fingerprint mismatch on reconnect: clear
            // the index client and re-verify with a fresh attestation. For
            // E2EE v4, restrict this retry strictly to pre-execution connect/TLS
            // failures and preserve `orig_err` if the retry collides with replay.
            Err(e)
                if if is_v4 {
                    is_reqwest_pre_execution_connect_error(&e)
                } else {
                    (!e.is_timeout() || e.is_connect())
                        && (e.is_connect()
                            || e.to_string()
                                .contains("does not match any attested fingerprint")
                            || e.to_string().contains("error sending request"))
                } =>
            {
                reconnect_orig_err = Some(map_send_err(e));
                self.clear_index(index);
                let fresh = self.get_or_verify_index_client(index).await?;
                let retry_verbatim = self
                    .resolve_verbatim_for_attempt(
                        Some(index),
                        &fresh,
                        !is_v4 && payload.raw_body.is_some(),
                    )
                    .await;
                let r = send(&fresh, retry_verbatim)?.await.map_err(map_send_err)?;
                self.observe_index_inference_response(index, &r);
                r
            }
            Err(e) => return Err(map_send_err(e)),
        };

        if !response.status().is_success() {
            let status = response.status();
            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            let canonical_err = classify_upstream_http_error(status_code, &error_text);
            if matches!(canonical_err, CompletionError::E2eeReplay(_)) {
                if let Some(orig) = reconnect_orig_err {
                    return Err(orig);
                }
            }
            if Fleet::is_rotation_retryable_status_for(status_code, is_v4) {
                drop(route_lease);
                return self
                    .try_chat_completion_fallback_indices(
                        &self.fallback_indices_for_with_policy(
                            index,
                            pinned_pub_key.as_deref(),
                            is_v4,
                        ),
                        route_key,
                        &payload,
                        timeout,
                        canonical_err,
                    )
                    .await;
            }
            return Err(canonical_err);
        }

        // Get the raw bytes first for exact hash verification
        let raw_bytes = response.bytes().await.map_err(map_send_err)?.to_vec();

        // Parse the response from the raw bytes
        let chat_completion_response: ChatCompletionResponse = if is_v4 {
            crate::parse_v4_chat_completion_response(&raw_bytes)
                .map_err(CompletionError::InvalidResponse)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(|e| {
                CompletionError::CompletionError(format!("Failed to parse response: {e}"))
            })?
        };

        // Store the effective backend index for signature fetching.
        // For non-streaming, we know the chat_id immediately.
        let chat_id = chat_completion_response.id.clone();
        self.signature_rotation
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(chat_id, index as u64);

        Ok(ChatCompletionResponseWithBytes {
            response: chat_completion_response,
            raw_bytes,
            serving: crate::ServingProvider::of(self),
        })
    }

    /// Performs a streaming text completion request
    async fn text_completion_stream(
        &self,
        params: CompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        let url = format!("{}/v1/completions", self.config.base_url);

        // Ensure streaming and token usage are enabled
        let mut streaming_params = params;
        streaming_params.stream = Some(true);
        streaming_params.stream_options = Some(StreamOptions {
            include_usage: Some(true),
            continuous_usage_stats: Some(true),
            extra: Default::default(),
        });

        let mut headers = self
            .build_headers()
            .map_err(CompletionError::CompletionError)?;
        insert_tracing_context_headers(&mut headers);
        let response = self
            .send_streaming_request(&url, headers, &streaming_params, None)
            .await?;

        // Use the SSE parser to handle the stream properly
        let sse_stream = new_sse_parser(response.bytes_stream(), false);
        Ok(Box::pin(sse_stream))
    }

    /// Performs an image generation request
    async fn image_generation(
        &self,
        mut params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        let mut headers = self.build_headers().map_err(to_image_gen_error)?;

        // Forward tracing and encryption headers from extra to HTTP headers
        self.prepare_tracing_headers(&mut headers, &mut params.extra);
        let pinned_pub_key = self.prepare_encryption_headers(&mut headers, &mut params.extra);
        let is_v4 = headers_are_e2ee_v4(&headers);
        if !is_v4 {
            headers.insert(
                "X-Request-Hash",
                HeaderValue::from_str(&request_hash).map_err(to_image_gen_error)?,
            );
        }

        let body_bytes = match params.raw_body.take() {
            Some(raw) => raw,
            None => bytes::Bytes::from(serde_json::to_vec(&params).map_err(to_image_gen_error)?),
        };
        let (response, served_index) = self
            .send_non_chat_pinned(
                NonChatEndpoint::ImageGeneration,
                &headers,
                body_bytes,
                pinned_pub_key.as_deref(),
                &request_hash,
                Duration::from_secs(180),
            )
            .await
            .map_err(|err| {
                map_non_chat_dispatch_error(
                    err,
                    |status_code, message| ImageGenerationError::HttpError {
                        status_code,
                        message,
                    },
                    ImageGenerationError::E2eeReplay,
                    ImageGenerationError::GenerationError,
                )
            })?;

        // Get raw bytes first for exact hash verification (same pattern as chat_completion)
        let raw_bytes = response.bytes().await.map_err(to_image_gen_error)?.to_vec();

        // Parse the response from the raw bytes
        let image_response: ImageGenerationResponse = if is_v4 {
            crate::models::parse_v4_image_generation_with_receipt(
                &raw_bytes,
                ephemeral::pq_requested(&headers),
            )
            .map_err(to_image_gen_error)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(to_image_gen_error)?
        };

        if ephemeral::requested(&headers) {
            self.track_ephemeral_receipt(&headers, &image_response.id, served_index)
                .map_err(to_image_gen_error)?;
        } else if let Some(index) = served_index {
            if !image_response.id.is_empty() {
                self.signature_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(image_response.id.clone(), index as u64);
            }
        }

        Ok(ImageGenerationResponseWithBytes {
            response: image_response,
            raw_bytes,
        })
    }

    async fn audio_transcription(
        &self,
        mut params: AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        let url = format!("{}/v1/audio/transcriptions", self.config.base_url);

        // Detect content type from filename
        let content_type = crate::models::detect_audio_content_type(&params.filename);

        // Build multipart form
        let file_part = reqwest::multipart::Part::bytes(params.file_bytes)
            .file_name(params.filename.clone())
            .mime_str(&content_type)
            .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?;

        let mut form = reqwest::multipart::Form::new()
            .part("file", file_part)
            .text("model", params.model.clone());

        if let Some(language) = params.language {
            form = form.text("language", language);
        }

        if let Some(response_format) = params.response_format {
            form = form.text("response_format", response_format);
        }

        if let Some(temperature) = params.temperature {
            form = form.text("temperature", temperature.to_string());
        }

        if let Some(granularities) = params.timestamp_granularities {
            for granularity in granularities {
                form = form.text("timestamp_granularities[]", granularity);
            }
        }

        // Build headers (no Content-Type - reqwest sets it automatically for multipart)
        let mut headers = self
            .build_headers()
            .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?;
        // Forward tracing and encryption headers from extra to HTTP headers
        self.prepare_tracing_headers(&mut headers, &mut params.extra);
        self.prepare_encryption_headers(&mut headers, &mut params.extra);
        // Remove Content-Type header - reqwest will set it automatically for multipart
        headers.remove("Content-Type");
        headers.insert(
            "X-Request-Hash",
            HeaderValue::from_str(&request_hash)
                .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?,
        );

        // Send request with timeout
        let response = self
            .client
            .post(&url)
            .headers(headers)
            .multipart(form)
            .timeout(self.config.completion_timeout())
            .send()
            .await
            .map_err(|e| {
                tracing::debug!(
                    error_type = %e.status().map(|s| s.as_u16()).unwrap_or(0),
                    is_timeout = e.is_timeout(),
                    is_connect = e.is_connect(),
                    "Audio transcription send failed"
                );
                AudioTranscriptionError::TranscriptionError(e.to_string())
            })?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            // Log genuine client-input 4xx (malformed/unsupported/oversized
            // audio) at warn so a burst of bad uploads does not page on-call.
            // Everything else — 401/403 (our backend creds), 404 (missing/stale
            // route), 408 (timeout), 429, and 5xx — is a real infra/transient
            // fault and stays at error so it still alerts.
            if is_client_audio_input_status(status_code) {
                tracing::warn!(
                    status_code,
                    "Audio transcription request rejected by provider (client input)"
                );
            } else {
                tracing::error!(
                    status_code,
                    "Audio transcription request failed with HTTP error"
                );
            }
            return Err(AudioTranscriptionError::HttpError {
                status_code,
                message,
            });
        }

        let transcription_response: AudioTranscriptionResponse =
            response.json().await.map_err(|e| {
                tracing::debug!(
                    error_kind = "deserialize",
                    is_decode = e.is_decode(),
                    "Audio transcription response deserialization failed"
                );
                AudioTranscriptionError::TranscriptionError(e.to_string())
            })?;

        Ok(transcription_response)
    }

    /// Performs an image edit request
    async fn image_edit(
        &self,
        params: Arc<ImageEditParams>,
        request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        let url = format!("{}/v1/images/edits", self.config.base_url);

        // Build headers without Content-Type (let reqwest set multipart boundary)
        let mut headers = reqwest::header::HeaderMap::new();

        if let Some(ref api_key) = self.config.api_key {
            let auth_value = format!("Bearer {api_key}");
            let header_value = HeaderValue::from_str(&auth_value)
                .map_err(|e| ImageEditError::EditError(format!("Invalid API key format: {e}")))?;
            headers.insert("Authorization", header_value);
        }

        headers.insert(
            "X-Request-Hash",
            HeaderValue::from_str(&request_hash)
                .map_err(|e| ImageEditError::EditError(format!("Invalid request hash: {e}")))?,
        );
        insert_tracing_context_headers(&mut headers);

        // Dereference Arc<Vec<u8>> to get &[u8] for efficient handling
        let image_data: &[u8] = &params.image;

        // Detect image MIME type based on magic bytes
        let image_mime_type = if image_data.len() >= 3 && &image_data[0..3] == b"\xFF\xD8\xFF" {
            "image/jpeg"
        } else if image_data.len() >= 4 && &image_data[0..4] == b"\x89PNG" {
            "image/png"
        } else {
            "image/jpeg" // Default to jpeg
        };

        // Build multipart form data
        let mut form = reqwest::multipart::Form::new();

        // Add text fields first (clone strings since Arc doesn't allow moving)
        form = form.text("model", params.model.clone());
        form = form.text("prompt", params.prompt.clone());

        // Add image as image[] field (vLLM expects array syntax)
        let image_part = reqwest::multipart::Part::bytes(image_data.to_vec())
            .file_name("image.bin")
            .mime_str(image_mime_type)
            .map_err(|e| ImageEditError::EditError(format!("Invalid image MIME type: {e}")))?;
        form = form.part("image[]", image_part);

        // Add optional text parameters
        if let Some(size) = params.size.as_ref() {
            form = form.text("size", size.clone());
        }
        if let Some(response_format) = params.response_format.as_ref() {
            form = form.text("response_format", response_format.clone());
        }

        let response = self
            .client
            .post(&url)
            .headers(headers)
            .multipart(form)
            .timeout(Duration::from_secs(180))
            .send()
            .await
            .map_err(|e| ImageEditError::EditError(format!("Request failed: {e}")))?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(ImageEditError::HttpError {
                status_code,
                message,
            });
        }

        // Get raw bytes first for exact hash verification (same pattern as image_generation)
        let raw_bytes = response
            .bytes()
            .await
            .map_err(|e| ImageEditError::EditError(format!("Failed to read response body: {e}")))?
            .to_vec();

        // Parse the response from the raw bytes
        let edit_response: ImageGenerationResponse = serde_json::from_slice(&raw_bytes)
            .map_err(|e| ImageEditError::EditError(format!("Failed to parse response: {e}")))?;

        Ok(ImageEditResponseWithBytes {
            response: edit_response,
            raw_bytes,
        })
    }

    /// Performs a document scoring request
    async fn score(
        &self,
        mut params: ScoreParams,
        request_hash: String,
    ) -> Result<ScoreResponse, ScoreError> {
        let mut headers = self.build_headers().map_err(to_score_error)?;
        self.prepare_tracing_headers(&mut headers, &mut params.extra);
        let pinned_pub_key = self.prepare_encryption_headers(&mut headers, &mut params.extra);
        let is_v4 = headers_are_e2ee_v4(&headers);
        if !is_v4 {
            headers.insert(
                "X-Request-Hash",
                reqwest::header::HeaderValue::from_str(&request_hash).map_err(to_score_error)?,
            );
        }
        let body_bytes = match params.raw_body.take() {
            Some(raw) => raw,
            None => bytes::Bytes::from(serde_json::to_vec(&params).map_err(to_score_error)?),
        };
        let (response, served_index) = self
            .send_non_chat_pinned(
                NonChatEndpoint::Score,
                &headers,
                body_bytes,
                pinned_pub_key.as_deref(),
                &request_hash,
                self.config.completion_timeout(),
            )
            .await
            .map_err(|err| {
                map_non_chat_dispatch_error(
                    err,
                    |status_code, message| ScoreError::HttpError {
                        status_code,
                        message,
                    },
                    ScoreError::E2eeReplay,
                    ScoreError::GenerationError,
                )
            })?;

        let raw_bytes = response.bytes().await.map_err(to_score_error)?.to_vec();
        let mut score_response: ScoreResponse = if is_v4 {
            crate::models::parse_v4_score_with_receipt(
                &raw_bytes,
                ephemeral::pq_requested(&headers),
            )
            .map_err(to_score_error)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(to_score_error)?
        };
        self.track_ephemeral_receipt(&headers, &score_response.id, served_index)
            .map_err(to_score_error)?;
        score_response.raw_bytes = Some(raw_bytes);
        Ok(score_response)
    }

    async fn rerank(&self, mut params: RerankParams) -> Result<RerankResponse, RerankError> {
        let mut headers = self.build_headers().map_err(to_rerank_error)?;
        self.prepare_tracing_headers(&mut headers, &mut params.extra);
        let pinned_pub_key = self.prepare_encryption_headers(&mut headers, &mut params.extra);
        let is_v4 = headers_are_e2ee_v4(&headers);
        let routing_seed = params
            .raw_body
            .as_ref()
            .map(|b| hex::encode(<sha2::Sha256 as sha2::Digest>::digest(b)))
            .unwrap_or_else(|| params.model.clone());
        let body_bytes = match params.raw_body.take() {
            Some(raw) => raw,
            None => bytes::Bytes::from(serde_json::to_vec(&params).map_err(to_rerank_error)?),
        };
        let (response, served_index) = self
            .send_non_chat_pinned(
                NonChatEndpoint::Rerank,
                &headers,
                body_bytes,
                pinned_pub_key.as_deref(),
                &routing_seed,
                self.config.completion_timeout(),
            )
            .await
            .map_err(|err| {
                map_non_chat_dispatch_error(
                    err,
                    |status_code, message| RerankError::HttpError {
                        status_code,
                        message,
                    },
                    RerankError::E2eeReplay,
                    RerankError::GenerationError,
                )
            })?;

        let raw_bytes = response.bytes().await.map_err(to_rerank_error)?.to_vec();
        let mut rerank_response: RerankResponse = if is_v4 {
            crate::parse_v4_rerank_response(&raw_bytes).map_err(to_rerank_error)?
        } else {
            serde_json::from_slice(&raw_bytes).map_err(to_rerank_error)?
        };
        self.track_ephemeral_receipt(&headers, &rerank_response.id, served_index)
            .map_err(to_rerank_error)?;
        rerank_response.raw_bytes = Some(raw_bytes);
        Ok(rerank_response)
    }

    async fn embeddings_raw(
        &self,
        body: bytes::Bytes,
        mut extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, EmbeddingError> {
        let mut headers = self.build_headers().map_err(to_embedding_error)?;
        self.prepare_tracing_headers(&mut headers, &mut extra);
        let pinned_pub_key = self.prepare_encryption_headers(&mut headers, &mut extra);
        let is_v4 = headers_are_e2ee_v4(&headers);
        let routing_seed = hex::encode(<sha2::Sha256 as sha2::Digest>::digest(&body));
        let (response, served_index) = self
            .send_non_chat_pinned(
                NonChatEndpoint::Embeddings,
                &headers,
                body,
                pinned_pub_key.as_deref(),
                &routing_seed,
                self.config.completion_timeout(),
            )
            .await
            .map_err(|err| {
                map_non_chat_dispatch_error(
                    err,
                    |status_code, message| EmbeddingError::HttpError {
                        status_code,
                        message,
                    },
                    EmbeddingError::E2eeReplay,
                    EmbeddingError::RequestFailed,
                )
            })?;

        let raw_bytes = response.bytes().await.map_err(to_embedding_error)?;
        if is_v4 {
            crate::validate_v4_json_envelope(&raw_bytes).map_err(to_embedding_error)?;
        }
        if ephemeral::requested(&headers) {
            let id = match crate::v4_receipt_id(&raw_bytes) {
                Ok(id) => id,
                Err(_) if ephemeral::pq_requested(&headers) => return Ok(raw_bytes),
                Err(error) => return Err(to_embedding_error(error)),
            };
            self.track_ephemeral_receipt(&headers, &id, served_index)
                .map_err(to_embedding_error)?;
        } else if let Some(index) = served_index {
            if let Some(id) = crate::extract_json_response_id(&raw_bytes) {
                self.signature_rotation
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(id, index as u64);
            }
        }
        Ok(raw_bytes)
    }

    async fn privacy_classify_raw(
        &self,
        body: bytes::Bytes,
        mut extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, PrivacyClassifyError> {
        let url = format!("{}/v1/privacy/classify", self.config.base_url);

        let mut headers = self.build_headers().map_err(to_privacy_classify_error)?;
        self.prepare_tracing_headers(&mut headers, &mut extra);
        self.prepare_encryption_headers(&mut headers, &mut extra);

        let response = self
            .client
            .post(&url)
            .headers(headers)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body)
            .timeout(self.config.completion_timeout())
            .send()
            .await
            .map_err(to_privacy_classify_error)?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned);
            if status_code == 503 {
                // An overload answer carries nothing callers use beyond the
                // status and Retry-After; skip reading the body.
                return Err(PrivacyClassifyError::from_upstream_status(
                    status_code,
                    retry_after.as_deref(),
                    String::new(),
                ));
            }
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(PrivacyClassifyError::from_upstream_status(
                status_code,
                retry_after.as_deref(),
                message,
            ));
        }

        let raw_bytes = response.bytes().await.map_err(to_privacy_classify_error)?;
        Ok(raw_bytes)
    }
}

/// Provider is a thin trait adapter: every InferenceProvider call delegates
/// to its Fleet, which holds all NEAR-AI model-proxy state and logic.
#[async_trait]
impl InferenceProvider for Provider {
    fn signature_fetch_timeout(&self) -> Option<Duration> {
        self.fleet.signature_fetch_timeout()
    }

    fn supports_systemone(&self) -> bool {
        true
    }

    async fn systemone(
        &self,
        request: SystemOneRequest,
        request_hash: String,
        model_pub_key: Option<&str>,
    ) -> Result<SystemOneResponseWithBytes, CompletionError> {
        self.fleet
            .systemone(request, request_hash, model_pub_key)
            .await
    }

    /// NEAR AI's own attested TEE fleet — the primary tier for any model NEAR
    /// serves; an attested third party (Chutes) sits behind it as fallback.
    fn tier(&self) -> crate::ProviderTier {
        crate::ProviderTier::Near
    }

    fn provider_source(&self) -> crate::ProviderSource {
        crate::ProviderSource::Vllm
    }

    async fn models(&self) -> Result<ModelsResponse, ListModelsError> {
        self.fleet.models().await
    }
    async fn chat_completion_stream(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<StreamingResult, CompletionError> {
        self.fleet
            .chat_completion_stream(params, request_hash)
            .await
    }
    async fn chat_completion(
        &self,
        params: ChatCompletionParams,
        request_hash: String,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        self.fleet.chat_completion(params, request_hash).await
    }
    async fn text_completion_stream(
        &self,
        params: CompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        self.fleet.text_completion_stream(params).await
    }
    async fn image_generation(
        &self,
        params: ImageGenerationParams,
        request_hash: String,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        self.fleet.image_generation(params, request_hash).await
    }
    async fn image_edit(
        &self,
        params: Arc<ImageEditParams>,
        request_hash: String,
    ) -> Result<ImageEditResponseWithBytes, ImageEditError> {
        self.fleet.image_edit(params, request_hash).await
    }
    async fn score(
        &self,
        params: ScoreParams,
        request_hash: String,
    ) -> Result<ScoreResponse, ScoreError> {
        self.fleet.score(params, request_hash).await
    }
    async fn rerank(&self, params: RerankParams) -> Result<RerankResponse, RerankError> {
        self.fleet.rerank(params).await
    }
    async fn embeddings_raw(
        &self,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, EmbeddingError> {
        self.fleet.embeddings_raw(body, extra).await
    }
    async fn privacy_classify_raw(
        &self,
        body: bytes::Bytes,
        extra: std::collections::HashMap<String, serde_json::Value>,
    ) -> Result<bytes::Bytes, PrivacyClassifyError> {
        self.fleet.privacy_classify_raw(body, extra).await
    }
    async fn get_signature(
        &self,
        chat_id: &str,
        signing_algo: Option<String>,
    ) -> Result<ChatSignature, CompletionError> {
        self.fleet.get_signature(chat_id, signing_algo).await
    }
    fn chat_signature_backend_index(&self, chat_id: &str) -> Option<u64> {
        self.fleet.chat_signature_backend_index(chat_id)
    }
    async fn get_signatures_on_new_connection(
        &self,
        chat_id: &str,
        signing_algos: &[&'static str],
        backend_index: u64,
        deadline: tokio::time::Instant,
        results: crate::SignatureResults,
    ) {
        self.fleet
            .get_signatures_on_new_connection(
                chat_id,
                signing_algos,
                backend_index,
                deadline,
                results,
            )
            .await
    }
    fn pin_chat_connection(&self, request_hash: &str, chat_id: &str) {
        self.fleet.pin_chat_connection(request_hash, chat_id)
    }
    fn unpin_chat_connection(&self, chat_id: &str) {
        self.fleet.unpin_chat_connection(chat_id)
    }
    fn set_backend_count(&self, count: usize) {
        self.fleet.set_backend_count(count)
    }
    fn set_backend_keys(&self, map: std::collections::HashMap<String, Vec<usize>>) {
        self.fleet.set_backend_keys(map)
    }
    fn set_known_backend_keys(&self, keys: std::collections::HashSet<String>) {
        self.fleet.set_known_backend_keys(keys)
    }
    fn count_generation(&self) -> u64 {
        self.fleet.count_generation()
    }
    fn apply_discovery(&self, push: crate::DiscoveryPush) -> bool {
        self.fleet.apply_discovery(push)
    }
    fn chat_signature_algorithms(&self, chat_id: &str) -> &'static [&'static str] {
        self.fleet.chat_signature_algorithms(chat_id)
    }

    async fn resolve_ephemeral_model_key(
        &self,
        model: &str,
        key: &str,
    ) -> Result<bool, CompletionError> {
        self.fleet.resolve_ephemeral_route(model, key).await
    }

    async fn get_ephemeral_attestation_reports(
        &self,
        model: String,
        signing_algo: String,
        nonce: String,
        signing_address: Option<String>,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.fleet
            .get_ephemeral_attestation_reports(model, signing_algo, nonce, signing_address)
            .await
    }

    async fn get_attestation_report(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<serde_json::Map<String, serde_json::Value>, AttestationError> {
        self.fleet
            .get_attestation_report(
                model,
                signing_algo,
                nonce,
                signing_address,
                include_tls_fingerprint,
            )
            .await
    }
    async fn get_attestation_reports(
        &self,
        model: String,
        signing_algo: Option<String>,
        nonce: Option<String>,
        signing_address: Option<String>,
        include_tls_fingerprint: bool,
    ) -> Result<Vec<serde_json::Map<String, serde_json::Value>>, AttestationError> {
        self.fleet
            .get_attestation_reports(
                model,
                signing_algo,
                nonce,
                signing_address,
                include_tls_fingerprint,
            )
            .await
    }
    async fn audio_transcription(
        &self,
        params: AudioTranscriptionParams,
        request_hash: String,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        self.fleet.audio_transcription(params, request_hash).await
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod cache_salt_tests;
#[cfg(test)]
mod priority_tests;
