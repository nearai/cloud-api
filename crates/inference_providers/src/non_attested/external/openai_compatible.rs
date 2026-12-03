//! OpenAI-compatible backend implementation
//!
//! This backend handles providers that use OpenAI's API format, including:
//! - OpenAI (api.openai.com)
//! - Azure OpenAI
//! - Together AI
//! - Groq
//! - Fireworks AI
//! - Anyscale
//! - Any other OpenAI-compatible provider

use super::backend::{BackendConfig, ExternalBackend};
use crate::retry_admission::RequestAdmissionExt;
use crate::{
    sse_parser::new_external_sse_parser, AudioTranscriptionError, AudioTranscriptionParams,
    AudioTranscriptionResponse, ChatCompletionParams, ChatCompletionResponse,
    ChatCompletionResponseWithBytes, CompletionError, ImageGenerationError, ImageGenerationParams,
    ImageGenerationResponse, ImageGenerationResponseWithBytes, StreamingResult,
};
use async_trait::async_trait;
use reqwest::{header::HeaderValue, Client};

/// OpenAI-compatible backend
///
/// Provides a pass-through implementation for providers that implement OpenAI's API format.
/// The main differences from vLLM are auth headers and no TEE-specific headers.
pub struct OpenAiCompatibleBackend {
    client: Client,
}

mod chat_via_responses;

pub(super) const CATALOG_MODEL_NAME_KEY: &str = "catalog_model_name";

impl OpenAiCompatibleBackend {
    pub fn new() -> Self {
        let client = Client::builder()
            .connect_timeout(std::time::Duration::from_secs(30))
            .pool_idle_timeout(std::time::Duration::from_secs(90))
            .build()
            .expect("Failed to create HTTP client");

        Self { client }
    }

    fn build_headers(&self, config: &BackendConfig) -> Result<reqwest::header::HeaderMap, String> {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("Content-Type", HeaderValue::from_static("application/json"));

        // Authorization header
        let auth_value = format!("Bearer {}", config.api_key);
        let header_value = HeaderValue::from_str(&auth_value)
            .map_err(|e| format!("Invalid API key format: {e}"))?;
        headers.insert("Authorization", header_value);

        // OpenAI organization header (if provided)
        if let Some(org_id) = config.extra.get("organization_id") {
            if let Ok(value) = HeaderValue::from_str(org_id) {
                headers.insert("OpenAI-Organization", value);
            }
        }

        Ok(headers)
    }
}

impl Default for OpenAiCompatibleBackend {
    fn default() -> Self {
        Self::new()
    }
}

/// OpenAI's `/v1/chat/completions` rejects the combination of function tools
/// and `reasoning_effort` for reasoning models (gpt-5.5, o1, o3, …) with:
///
/// > "Function tools with reasoning_effort are not supported for gpt-5.5 in
/// > /v1/chat/completions. Please use /v1/responses instead."
///
/// The proper fix is to route tools+reasoning_effort requests through OpenAI's
/// Responses API; that is a larger effort. As an interim, GPT-5.6 and GPT-6
/// Sol/Luna (every GPT-6 minor version, e.g. `gpt-6.2-sol`) must receive an
/// explicit `reasoning_effort: "none"` because their omitted default still
/// reasons and is rejected with tools. Older models continue to work when the
/// field is removed. GPT-6 Astra models are excluded because they do not
/// support `none`. We log a warn when a caller's selector is degraded.
///
/// Scoped to OpenAI proper (`api.openai.com`, `api.openai.azure.com` family)
/// because we cannot assume the same restriction applies to other
/// openai-compatible providers (Together, Groq, Fireworks, etc.).
fn normalize_reasoning_effort_for_openai_tools(
    params: &mut ChatCompletionParams,
    base_url: &str,
    model: &str,
    catalog_model: Option<&str>,
) {
    if params.tools.as_ref().is_none_or(|t| t.is_empty()) {
        return;
    }
    if !is_openai_source(base_url) {
        return;
    }
    let supports_none = |name: &str| {
        let name = name.rsplit('/').next().unwrap_or(name);
        name.starts_with("gpt-5.6") || is_gpt_6_sol_or_luna(name)
    };
    if supports_none(model) || catalog_model.is_some_and(supports_none) {
        let previous = params
            .extra
            .insert("reasoning_effort".to_string(), serde_json::json!("none"));
        if previous.as_ref().and_then(serde_json::Value::as_str) != Some("none") {
            tracing::warn!(
                model = %model,
                base_url = %base_url,
                "Forced `reasoning_effort=none` for OpenAI request with tools"
            );
        }
        return;
    }
    if params.extra.remove("reasoning_effort").is_some() {
        tracing::warn!(
            model = %model,
            base_url = %base_url,
            "Stripped `reasoning_effort` from OpenAI request: combination with `tools` is rejected by /v1/chat/completions"
        );
    }
}

/// Matches GPT-6 Sol and Luna at any minor version, with or without a dated
/// snapshot suffix: `gpt-6-sol`, `gpt-6.2-sol`, `gpt-6.1-luna-2026-10-01`.
/// Does not match Astra or names such as `gpt-60-sol` or `gpt-6-solar`.
fn is_gpt_6_sol_or_luna(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("gpt-6") else {
        return false;
    };
    let rest = match rest.strip_prefix('.') {
        Some(minor) => {
            let family = minor.trim_start_matches(|c: char| c.is_ascii_digit());
            if family.len() == minor.len() {
                return false;
            }
            family
        }
        None => rest,
    };
    ["-sol", "-luna"].iter().any(|family| {
        rest.strip_prefix(family)
            .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with('-'))
    })
}

/// Returns true for OpenAI proper (`api.openai.com`) and Azure OpenAI
/// (`*.openai.azure.com`) base URLs. Other OpenAI-*compatible* providers
/// (Together, Groq, Fireworks, OpenRouter, …) are intentionally excluded
/// because they tend to accept (or apply) the extra sampling knobs below, and
/// stripping them there would silently change behaviour.
fn is_openai_source(base_url: &str) -> bool {
    // Match on the parsed URL *host* (lower-cased), not a substring of the whole
    // URL. A substring check would both miss mixed-case hosts (`API.OPENAI.COM`)
    // and misclassify look-alikes such as `api.openai.com.evil.example` as
    // OpenAI-source, silently mutating requests bound for the wrong upstream.
    match url::Url::parse(base_url)
        .ok()
        .and_then(|u| u.host_str().map(str::to_ascii_lowercase))
    {
        Some(host) => host == "api.openai.com" || host.ends_with(".openai.azure.com"),
        None => false,
    }
}

/// Sampling knobs that OpenAI's `/v1/chat/completions` does **not** recognise
/// and hard-rejects with HTTP 400 ("Unrecognized request argument supplied:
/// …"). OpenRouter clients send these broadly, so any request carrying one and
/// routed to an OpenAI-backed model would 400 (nearai/cloud-api#697).
///
/// These are passthrough-only fields that land in `ChatCompletionParams.extra`
/// (they have no typed slot on the struct). We strip them before forwarding to
/// OpenAI-source upstreams so the request succeeds with the unsupported param
/// silently ignored — the same graceful-ignore semantics the Anthropic path
/// already has. Self-hosted (vLLM/SGLang) and Anthropic paths use different
/// backends and are unaffected; other openai-compatible providers are excluded
/// via `is_openai_source`.
const OPENAI_UNSUPPORTED_SAMPLING_PARAMS: &[&str] =
    &["top_k", "repetition_penalty", "min_p", "top_a"];

/// Strip sampling parameters that OpenAI's chat/completions API rejects, but
/// only when the upstream is OpenAI-source. See
/// `OPENAI_UNSUPPORTED_SAMPLING_PARAMS` for the rationale.
///
/// Also omits `n` when it is 1. The API layer fills in `n = 1` when the client
/// leaves it out, so it is on every request, and some OpenAI models (GPT-6.2
/// Astra and Sol) reject any `n`, even 1. Leaving it out is equivalent because
/// 1 is OpenAI's default. `n > 1` is rejected for external providers before a
/// request gets here, and is left untouched.
fn strip_unsupported_sampling_params(
    params: &mut ChatCompletionParams,
    base_url: &str,
    model: &str,
) {
    if !is_openai_source(base_url) {
        return;
    }
    if params.n == Some(1) {
        params.n = None;
    }
    // Collect into a single log line rather than one per stripped key: OpenRouter
    // clients send these params broadly, so per-key logging would multiply log
    // volume by up to 4x per request. debug! (not warn!) since this is expected,
    // graceful behaviour and prod runs at info level.
    let stripped: Vec<&str> = OPENAI_UNSUPPORTED_SAMPLING_PARAMS
        .iter()
        .copied()
        .filter(|key| params.extra.remove(*key).is_some())
        .collect();
    if !stripped.is_empty() {
        tracing::debug!(
            model = %model,
            base_url = %base_url,
            stripped = ?stripped,
            "Stripped unsupported sampling params from OpenAI request (graceful-ignore, nearai/cloud-api#697)"
        );
    }
}

#[async_trait]
impl ExternalBackend for OpenAiCompatibleBackend {
    fn backend_type(&self) -> &'static str {
        "openai_compatible"
    }

    async fn responses_raw(
        &self,
        config: &BackendConfig,
        model: &str,
        mut body: serde_json::Value,
    ) -> Result<crate::responses_raw::ResponsesRawResponse, CompletionError> {
        use futures_util::TryStreamExt;
        if !crate::responses_raw::is_stateless(&body) {
            return Err(CompletionError::CompletionError(
                "Native Responses requires stateless requests".into(),
            ));
        }
        body["model"] = serde_json::json!(model);
        let response = self
            .client
            .post(format!(
                "{}/responses",
                config.base_url.trim_end_matches('/')
            ))
            .headers(
                self.build_headers(config)
                    .map_err(CompletionError::CompletionError)?,
            )
            .timeout(std::time::Duration::from_secs(
                config.timeout_seconds as u64,
            ))
            .json(&body)
            .send_with_admission()
            .await
            .map_err(|e| CompletionError::CompletionError(e.to_string()))?;
        Ok(crate::responses_raw::ResponsesRawResponse {
            status: response.status(),
            headers: response.headers().clone(),
            body: Box::pin(
                response
                    .bytes_stream()
                    .map_err(|e| CompletionError::CompletionError(e.to_string())),
            ),
        })
    }

    async fn chat_completion_stream(
        &self,
        config: &BackendConfig,
        model: &str,
        params: ChatCompletionParams,
    ) -> Result<StreamingResult, CompletionError> {
        // GPT-6 Astra rejects function tools on /chat/completions; send those
        // requests to /responses and translate the stream back.
        if chat_via_responses::routes(&params, config, model) {
            return chat_via_responses::chat_completion_stream(self, config, model, params).await;
        }
        let url = format!("{}/chat/completions", config.base_url);

        // Ensure streaming and usage are enabled
        let mut streaming_params = params;
        // #666: drop Anthropic prompt-caching breakpoints — they ride on the API
        // model's content parts but openai_compatible upstreams (OpenAI, Azure,
        // Together, …) may 400 on an unknown `cache_control` content-part field.
        crate::strip_cache_control(&mut streaming_params.messages);
        crate::strip_reasoning_content(&mut streaming_params.messages);
        streaming_params.model = model.to_string();
        // `continuous_usage_stats` stays unset: not all providers support it.
        streaming_params.set_stream_fields(None);

        // Convert max_tokens to max_completion_tokens for newer OpenAI models
        // Some models (e.g., gpt-5.2) require max_completion_tokens instead of max_tokens
        // If max_completion_tokens is not set but max_tokens is, convert it
        // Always clear max_tokens to avoid sending unsupported parameter to newer models
        if streaming_params.max_completion_tokens.is_none() && streaming_params.max_tokens.is_some()
        {
            streaming_params.max_completion_tokens = streaming_params.max_tokens;
        }
        streaming_params.max_tokens = None;

        normalize_reasoning_effort_for_openai_tools(
            &mut streaming_params,
            &config.base_url,
            model,
            config.extra.get(CATALOG_MODEL_NAME_KEY).map(String::as_str),
        );
        strip_unsupported_sampling_params(&mut streaming_params, &config.base_url, model);

        let headers = self
            .build_headers(config)
            .map_err(CompletionError::CompletionError)?;

        let client = self.client.clone();
        let timeout = std::time::Duration::from_secs(config.timeout_seconds as u64);

        let response = client
            .post(&url)
            .headers(headers)
            .timeout(timeout)
            .json(&streaming_params)
            .send_with_admission()
            .await
            .map_err(|e| CompletionError::CompletionError(e.to_string()))?;

        if !response.status().is_success() {
            let status = response.status();
            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            return Err(CompletionError::HttpError {
                status_code,
                message: crate::extract_error_message(&error_text),
                is_external: true,
            });
        }

        // Use the SSE parser to handle the stream. External upstream → any
        // in-stream `{"error":{...}}` frame surfaces as
        // `HttpError { is_external: true }` so `map_provider_error` applies
        // the third-party taxonomy (e.g. 404 → `ProviderError 502`).
        let sse_stream = new_external_sse_parser(response.bytes_stream(), true);
        Ok(Box::pin(sse_stream))
    }

    async fn chat_completion(
        &self,
        config: &BackendConfig,
        model: &str,
        params: ChatCompletionParams,
    ) -> Result<ChatCompletionResponseWithBytes, CompletionError> {
        // GPT-6 Astra rejects function tools on /chat/completions; send those
        // requests to /responses and translate the response back.
        if chat_via_responses::routes(&params, config, model) {
            return chat_via_responses::chat_completion(self, config, model, params).await;
        }
        let url = format!("{}/chat/completions", config.base_url);

        // Ensure non-streaming
        let mut non_streaming_params = params;
        // #666: drop Anthropic prompt-caching breakpoints before forwarding (see
        // the streaming path for the rationale).
        crate::strip_cache_control(&mut non_streaming_params.messages);
        crate::strip_reasoning_content(&mut non_streaming_params.messages);
        non_streaming_params.model = model.to_string();
        non_streaming_params.stream = Some(false);

        // Convert max_tokens to max_completion_tokens for newer OpenAI models
        // Some models (e.g., gpt-5.2) require max_completion_tokens instead of max_tokens
        // If max_completion_tokens is not set but max_tokens is, convert it
        // Always clear max_tokens to avoid sending unsupported parameter to newer models
        if non_streaming_params.max_completion_tokens.is_none()
            && non_streaming_params.max_tokens.is_some()
        {
            non_streaming_params.max_completion_tokens = non_streaming_params.max_tokens;
        }
        non_streaming_params.max_tokens = None;

        normalize_reasoning_effort_for_openai_tools(
            &mut non_streaming_params,
            &config.base_url,
            model,
            config.extra.get(CATALOG_MODEL_NAME_KEY).map(String::as_str),
        );
        strip_unsupported_sampling_params(&mut non_streaming_params, &config.base_url, model);

        let headers = self
            .build_headers(config)
            .map_err(CompletionError::CompletionError)?;

        let client = self.client.clone();
        let timeout = std::time::Duration::from_secs(config.timeout_seconds as u64);

        let response = client
            .post(&url)
            .headers(headers)
            .timeout(timeout)
            .json(&non_streaming_params)
            .send_with_admission()
            .await
            .map_err(|e| CompletionError::CompletionError(e.to_string()))?;

        if !response.status().is_success() {
            let status = response.status();
            let status_code = status.as_u16();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|e| format!("Failed to read error response body: {e}"));
            return Err(CompletionError::HttpError {
                status_code,
                message: crate::extract_error_message(&error_text),
                is_external: true,
            });
        }

        let body_bytes = response
            .bytes()
            .await
            .map_err(|e| CompletionError::CompletionError(e.to_string()))?
            .to_vec();

        let parsed: ChatCompletionResponse = serde_json::from_slice(&body_bytes).map_err(|e| {
            CompletionError::CompletionError(format!("Failed to parse response: {e}"))
        })?;

        // Serialize our normalized response. We intentionally overwrite fields
        // like `usage` (and any future cost-related fields derived from it) instead of passing
        // through native payload directly, to avoid inconsistencies between what we
        // bill on and what we expose on the wire.
        let raw_bytes = serde_json::to_vec(&parsed).map_err(|e| {
            CompletionError::CompletionError(format!("Failed to serialize response: {e}"))
        })?;

        Ok(ChatCompletionResponseWithBytes {
            response: parsed,
            raw_bytes,
            serving: crate::ServingProvider::EXTERNAL,
        })
    }

    async fn image_generation(
        &self,
        config: &BackendConfig,
        model: &str,
        params: ImageGenerationParams,
    ) -> Result<ImageGenerationResponseWithBytes, ImageGenerationError> {
        let url = format!("{}/images/generations", config.base_url);

        // Override model in params
        let mut generation_params = params;
        generation_params.model = model.to_string();

        let headers = self
            .build_headers(config)
            .map_err(ImageGenerationError::GenerationError)?;

        let timeout = std::time::Duration::from_secs(config.timeout_seconds as u64);

        let response = self
            .client
            .post(&url)
            .headers(headers)
            .timeout(timeout)
            .json(&generation_params)
            .send_with_admission()
            .await
            .map_err(|e| ImageGenerationError::GenerationError(e.to_string()))?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(ImageGenerationError::HttpError {
                status_code,
                message,
            });
        }

        // Get raw bytes first for exact hash verification
        let raw_bytes = response
            .bytes()
            .await
            .map_err(|e| ImageGenerationError::GenerationError(e.to_string()))?
            .to_vec();

        // Parse the response from the raw bytes
        let image_response: ImageGenerationResponse =
            serde_json::from_slice(&raw_bytes).map_err(|e| {
                ImageGenerationError::GenerationError(format!("Failed to parse response: {e}"))
            })?;

        Ok(ImageGenerationResponseWithBytes {
            response: image_response,
            raw_bytes,
        })
    }

    async fn audio_transcription(
        &self,
        config: &BackendConfig,
        model: &str,
        params: AudioTranscriptionParams,
    ) -> Result<AudioTranscriptionResponse, AudioTranscriptionError> {
        let url = format!("{}/audio/transcriptions", config.base_url);

        // Detect content type
        let content_type = crate::models::detect_audio_content_type(&params.filename);

        let file_part = reqwest::multipart::Part::bytes(params.file_bytes)
            .file_name(params.filename.clone())
            .mime_str(&content_type)
            .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?;

        let mut form = reqwest::multipart::Form::new()
            .part("file", file_part)
            .text("model", model.to_string());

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

        let mut headers = self
            .build_headers(config)
            .map_err(AudioTranscriptionError::TranscriptionError)?;

        // Remove Content-Type header if set - reqwest will set it automatically for multipart
        headers.remove("Content-Type");

        // Add OpenAI-Organization header if provided
        if let Some(org_id) = config.extra.get("organization_id") {
            if let Ok(value) = HeaderValue::from_str(org_id) {
                headers.insert("OpenAI-Organization", value);
            }
        }

        let timeout = std::time::Duration::from_secs(config.timeout_seconds as u64);

        let response = self
            .client
            .post(&url)
            .headers(headers)
            .multipart(form)
            .timeout(timeout)
            .send_with_admission()
            .await
            .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?;

        if !response.status().is_success() {
            let status_code = response.status().as_u16();
            let message = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(AudioTranscriptionError::HttpError {
                status_code,
                message,
            });
        }

        let transcription_response: AudioTranscriptionResponse = response
            .json()
            .await
            .map_err(|e| AudioTranscriptionError::TranscriptionError(e.to_string()))?;

        Ok(transcription_response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::StreamOptions;
    use std::collections::HashMap;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    // ==================== Header Building Tests ====================

    #[test]
    fn test_build_headers_basic() {
        let backend = OpenAiCompatibleBackend::new();
        let config = BackendConfig {
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: "sk-test-key-123".to_string(),
            timeout_seconds: 30,
            extra: HashMap::new(),
            extra_request_body: HashMap::new(),
        };

        let headers = backend.build_headers(&config).unwrap();

        assert_eq!(
            headers.get("Authorization").unwrap().to_str().unwrap(),
            "Bearer sk-test-key-123"
        );
        assert_eq!(
            headers.get("Content-Type").unwrap().to_str().unwrap(),
            "application/json"
        );
    }

    #[test]
    fn test_build_headers_with_organization() {
        let backend = OpenAiCompatibleBackend::new();
        let mut extra = HashMap::new();
        extra.insert("organization_id".to_string(), "org-abc123".to_string());

        let config = BackendConfig {
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: "sk-test-key".to_string(),
            timeout_seconds: 30,
            extra,
            extra_request_body: HashMap::new(),
        };

        let headers = backend.build_headers(&config).unwrap();

        assert_eq!(
            headers
                .get("OpenAI-Organization")
                .unwrap()
                .to_str()
                .unwrap(),
            "org-abc123"
        );
    }

    #[test]
    fn test_build_headers_no_organization() {
        let backend = OpenAiCompatibleBackend::new();
        let config = BackendConfig {
            base_url: "https://api.openai.com/v1".to_string(),
            api_key: "sk-test-key".to_string(),
            timeout_seconds: 30,
            extra: HashMap::new(),
            extra_request_body: HashMap::new(),
        };

        let headers = backend.build_headers(&config).unwrap();

        assert!(headers.get("OpenAI-Organization").is_none());
    }

    fn audio_transcription_params() -> AudioTranscriptionParams {
        AudioTranscriptionParams {
            model: "openai/whisper-large-v3".to_string(),
            file_bytes: vec![1, 2, 3],
            filename: "audio.mp3".to_string(),
            language: Some("en".to_string()),
            response_format: Some("verbose_json".to_string()),
            temperature: None,
            timestamp_granularities: Some(vec!["word".to_string(), "segment".to_string()]),
            extra: Default::default(),
        }
    }

    #[tokio::test]
    async fn audio_transcription_sends_repeated_timestamp_granularity_fields() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "text": "ok",
                "duration": 1.0,
                "words": [{"word": "ok", "start": 0.0, "end": 1.0}]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let backend = OpenAiCompatibleBackend::new();
        let config = BackendConfig {
            base_url: server.uri(),
            api_key: "sk-test".to_string(),
            timeout_seconds: 5,
            extra: HashMap::new(),
            extra_request_body: HashMap::new(),
        };

        let response = backend
            .audio_transcription(
                &config,
                "openai/whisper-large-v3",
                audio_transcription_params(),
            )
            .await
            .unwrap();

        assert_eq!(response.text, "ok");
        let requests = server.received_requests().await.unwrap();
        let body = String::from_utf8_lossy(&requests[0].body);
        assert_eq!(
            body.matches("name=\"timestamp_granularities[]\"").count(),
            2
        );
        assert!(body.contains("\r\nword\r\n"), "body was: {body}");
        assert!(body.contains("\r\nsegment\r\n"), "body was: {body}");
        assert!(!body.contains("word,segment"), "body was: {body}");
    }

    /// The non-streaming relay re-serializes provider usage through `TokenUsage`
    /// (#465). The typed `completion_tokens_details` survives that round trip;
    /// provider cost fields and non-standard detail keys still do not.
    #[tokio::test]
    async fn chat_completion_keeps_standard_reasoning_details_and_drops_cost() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "id": "gen-1",
                "object": "chat.completion",
                "created": 1,
                "model": "upstream-model",
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": "ok" },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 40,
                    "total_tokens": 60,
                    "cost": 0.0001,
                    "is_byok": false,
                    "cost_details": { "upstream_inference_cost": 0.0001 },
                    "completion_tokens_details": { "reasoning_tokens": 25, "image_tokens": 0 }
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let backend = OpenAiCompatibleBackend::new();
        let config = BackendConfig {
            base_url: server.uri(),
            api_key: "sk-test".to_string(),
            timeout_seconds: 5,
            extra: HashMap::new(),
            extra_request_body: HashMap::new(),
        };
        let response = backend
            .chat_completion(&config, "upstream-model", make_chat_params(None, None))
            .await
            .unwrap();

        let body: serde_json::Value = serde_json::from_slice(&response.raw_bytes).unwrap();
        assert_eq!(
            body["usage"],
            serde_json::json!({
                "prompt_tokens": 20,
                "completion_tokens": 40,
                "total_tokens": 60,
                "completion_tokens_details": { "reasoning_tokens": 25 }
            })
        );
        assert_eq!(response.response.usage.reasoning_tokens(), Some(25));
    }

    // ==================== URL Building Tests ====================

    #[test]
    fn test_chat_completion_url() {
        let base_url = "https://api.openai.com/v1";
        let url = format!("{}/chat/completions", base_url);

        assert_eq!(url, "https://api.openai.com/v1/chat/completions");
    }

    #[test]
    fn test_chat_completion_url_different_providers() {
        let providers = vec![
            (
                "https://api.openai.com/v1",
                "https://api.openai.com/v1/chat/completions",
            ),
            (
                "https://api.together.xyz/v1",
                "https://api.together.xyz/v1/chat/completions",
            ),
            (
                "https://api.groq.com/openai/v1",
                "https://api.groq.com/openai/v1/chat/completions",
            ),
            (
                "https://api.fireworks.ai/inference/v1",
                "https://api.fireworks.ai/inference/v1/chat/completions",
            ),
        ];

        for (base_url, expected) in providers {
            let url = format!("{}/chat/completions", base_url);
            assert_eq!(url, expected);
        }
    }

    // ==================== Backend Type Tests ====================

    #[test]
    fn test_backend_type() {
        let backend = OpenAiCompatibleBackend::new();
        assert_eq!(backend.backend_type(), "openai_compatible");
    }

    // ==================== Default Implementation Tests ====================

    #[test]
    fn test_default_implementation() {
        let backend = OpenAiCompatibleBackend::default();
        assert_eq!(backend.backend_type(), "openai_compatible");
    }

    // ==================== Stream Options Tests ====================

    #[test]
    fn test_stream_options_serialization() {
        let options = StreamOptions {
            include_usage: Some(true),
            continuous_usage_stats: None,
            extra: Default::default(),
        };

        let json = serde_json::to_string(&options).unwrap();
        assert!(json.contains("\"include_usage\":true"));
    }

    #[test]
    fn test_stream_options_with_all_fields() {
        let options = StreamOptions {
            include_usage: Some(true),
            continuous_usage_stats: Some(true),
            extra: Default::default(),
        };

        let json = serde_json::to_string(&options).unwrap();
        assert!(json.contains("\"include_usage\":true"));
        assert!(json.contains("\"continuous_usage_stats\":true"));
    }

    // ==================== Image Generation URL Tests ====================

    #[test]
    fn test_image_generation_url() {
        let base_url = "https://api.openai.com/v1";
        let url = format!("{}/images/generations", base_url);

        assert_eq!(url, "https://api.openai.com/v1/images/generations");
    }

    #[test]
    fn test_image_generation_url_different_providers() {
        let providers = vec![
            (
                "https://api.openai.com/v1",
                "https://api.openai.com/v1/images/generations",
            ),
            (
                "https://api.together.xyz/v1",
                "https://api.together.xyz/v1/images/generations",
            ),
            (
                "https://api.fireworks.ai/inference/v1",
                "https://api.fireworks.ai/inference/v1/images/generations",
            ),
        ];

        for (base_url, expected) in providers {
            let url = format!("{}/images/generations", base_url);
            assert_eq!(url, expected);
        }
    }

    #[test]
    fn test_image_generation_params_serialization() {
        let params = ImageGenerationParams {
            model: "dall-e-3".to_string(),
            prompt: "A beautiful sunset".to_string(),
            n: Some(1),
            size: Some("1024x1024".to_string()),
            response_format: Some("b64_json".to_string()),
            quality: Some("hd".to_string()),
            style: Some("vivid".to_string()),
            extra: std::collections::HashMap::new(),
            raw_body: None,
        };

        let json = serde_json::to_string(&params).unwrap();
        assert!(json.contains("\"model\":\"dall-e-3\""));
        assert!(json.contains("\"prompt\":\"A beautiful sunset\""));
        assert!(json.contains("\"n\":1"));
        assert!(json.contains("\"size\":\"1024x1024\""));
        assert!(json.contains("\"quality\":\"hd\""));
        assert!(json.contains("\"style\":\"vivid\""));
    }

    // ============ reasoning_effort + tools mitigation tests ============

    fn make_chat_params(
        tools: Option<Vec<crate::models::ToolDefinition>>,
        reasoning_effort: Option<&str>,
    ) -> ChatCompletionParams {
        let mut extra: HashMap<String, serde_json::Value> = HashMap::new();
        if let Some(re) = reasoning_effort {
            extra.insert(
                "reasoning_effort".to_string(),
                serde_json::Value::String(re.to_string()),
            );
        }
        ChatCompletionParams {
            placement: Default::default(),
            request_priority: 0,
            model: "gpt-5.5".to_string(),
            messages: vec![],
            max_completion_tokens: None,
            max_tokens: None,
            temperature: None,
            top_p: None,
            n: None,
            stream: None,
            stop: None,
            frequency_penalty: None,
            presence_penalty: None,
            logit_bias: None,
            logprobs: None,
            top_logprobs: None,
            user: None,
            seed: None,
            tools,
            tool_choice: None,
            parallel_tool_calls: None,
            metadata: None,
            store: None,
            stream_options: None,
            service_tier: None,
            modalities: None,
            original_request: None,
            upstream_cache_salt: None,
            raw_body: None,
            extra,
        }
    }

    fn bash_tool() -> Vec<crate::models::ToolDefinition> {
        vec![crate::models::ToolDefinition {
            type_: "function".to_string(),
            function: crate::models::FunctionDefinition {
                strict: None,
                name: "bash".to_string(),
                description: Some("run bash".to_string()),
                parameters: serde_json::json!({"type": "object", "properties": {}}),
            },
        }]
    }

    /// Reproduces the exact failure mode: OpenAI gpt-5.5 with tools +
    /// `reasoning_effort` is rejected by `/v1/chat/completions`. The strip
    /// must drop the field so the request succeeds.
    #[test]
    fn test_strip_reasoning_effort_openai_with_tools() {
        let mut params = make_chat_params(Some(bash_tool()), Some("low"));
        normalize_reasoning_effort_for_openai_tools(
            &mut params,
            "https://api.openai.com/v1",
            "gpt-5.5",
            None,
        );
        assert!(!params.extra.contains_key("reasoning_effort"));
    }

    #[test]
    fn test_supported_openai_families_force_none_reasoning_effort_with_tools() {
        for model in [
            "gpt-5.6-sol",
            "gpt-5.6-terra",
            "gpt-5.6-luna",
            "gpt-6-sol",
            "gpt-6-sol-2026-09-22",
            "gpt-6-luna",
            "gpt-6-luna-2026-09-22",
            "gpt-6.1-sol",
            "gpt-6.2-sol",
            "gpt-6.2-sol-2026-11-12",
            "gpt-6.2-luna",
            "gpt-6.10-luna",
        ] {
            let mut params = make_chat_params(Some(bash_tool()), Some("high"));
            normalize_reasoning_effort_for_openai_tools(
                &mut params,
                "https://api.openai.com/v1",
                model,
                None,
            );
            assert_eq!(
                params.extra.get("reasoning_effort"),
                Some(&serde_json::json!("none")),
                "reasoning effort should be disabled for {model}"
            );
        }
    }

    #[test]
    fn test_supported_openai_families_disable_omitted_reasoning_effort() {
        for model in [
            "gpt-5.6-sol",
            "gpt-6-sol",
            "gpt-6-luna",
            "gpt-6.1-sol",
            "gpt-6.2-sol",
        ] {
            let mut params = make_chat_params(Some(bash_tool()), None);
            normalize_reasoning_effort_for_openai_tools(
                &mut params,
                "https://api.openai.com/v1",
                model,
                None,
            );
            assert_eq!(
                params.extra.get("reasoning_effort"),
                Some(&serde_json::json!("none")),
                "omitted reasoning effort should be disabled for {model}"
            );
        }
    }

    #[test]
    fn test_gpt_6_astra_does_not_force_unsupported_none_reasoning_effort() {
        for model in ["gpt-6-astra", "gpt-6.2-astra"] {
            let mut params = make_chat_params(Some(bash_tool()), Some("high"));
            normalize_reasoning_effort_for_openai_tools(
                &mut params,
                "https://api.openai.com/v1",
                model,
                None,
            );
            assert!(
                !params.extra.contains_key("reasoning_effort"),
                "reasoning effort should be stripped, not forced to none, for {model}"
            );
        }
    }

    #[test]
    fn test_gpt_6_sol_or_luna_name_matching() {
        for name in [
            "gpt-6-sol",
            "gpt-6-luna",
            "gpt-6-sol-2026-09-22",
            "gpt-6.1-sol",
            "gpt-6.2-sol",
            "gpt-6.2-sol-2026-11-12",
            "gpt-6.2-luna",
            "gpt-6.10-luna",
        ] {
            assert!(is_gpt_6_sol_or_luna(name), "{name} should match");
        }
        for name in [
            "gpt-6-astra",
            "gpt-6.2-astra",
            "gpt-6.-sol",
            "gpt-6x-sol",
            "gpt-60-sol",
            "gpt-6-solar",
            "gpt-6.2-lunar",
            "gpt-5.5-sol",
            "openai/gpt-6.2-sol",
        ] {
            assert!(!is_gpt_6_sol_or_luna(name), "{name} should not match");
        }
    }

    #[test]
    fn test_catalog_model_gpt_6_2_sol_forces_none_for_azure_deployment() {
        let mut params = make_chat_params(Some(bash_tool()), None);
        normalize_reasoning_effort_for_openai_tools(
            &mut params,
            "https://my-resource.openai.azure.com",
            "sol-62-prod",
            Some("openai/gpt-6.2-sol"),
        );
        assert_eq!(
            params.extra.get("reasoning_effort"),
            Some(&serde_json::json!("none"))
        );
    }

    #[test]
    fn test_azure_deployment_override_uses_catalog_model_capability() {
        let mut params = make_chat_params(Some(bash_tool()), Some("high"));
        normalize_reasoning_effort_for_openai_tools(
            &mut params,
            "https://my-resource.openai.azure.com",
            "sol-prod",
            Some("openai/gpt-6-sol"),
        );
        assert_eq!(
            params.extra.get("reasoning_effort"),
            Some(&serde_json::json!("none"))
        );
    }

    /// `reasoning_effort` on OpenAI without tools is fine — model still
    /// honors the effort selector. Don't strip.
    #[test]
    fn test_strip_reasoning_effort_openai_no_tools_keeps_field() {
        let mut params = make_chat_params(None, Some("low"));
        normalize_reasoning_effort_for_openai_tools(
            &mut params,
            "https://api.openai.com/v1",
            "gpt-5.5",
            None,
        );
        assert_eq!(
            params.extra.get("reasoning_effort"),
            Some(&serde_json::Value::String("low".to_string()))
        );
    }

    /// Empty tools array is treated as no tools — keep `reasoning_effort`.
    /// Guards against a client that always sends `tools: []`.
    #[test]
    fn test_strip_reasoning_effort_empty_tools_keeps_field() {
        let mut params = make_chat_params(Some(vec![]), Some("low"));
        normalize_reasoning_effort_for_openai_tools(
            &mut params,
            "https://api.openai.com/v1",
            "gpt-5.5",
            None,
        );
        assert_eq!(
            params.extra.get("reasoning_effort"),
            Some(&serde_json::Value::String("low".to_string()))
        );
    }

    /// Non-OpenAI providers (Together, Groq, Fireworks, Anyscale, …) may
    /// accept the combo. Scope of the workaround is OpenAI proper only.
    #[test]
    fn test_strip_reasoning_effort_non_openai_provider_keeps_field() {
        for base_url in &[
            "https://api.together.xyz/v1",
            "https://api.groq.com/openai/v1",
            "https://api.fireworks.ai/inference/v1",
            "https://api.anyscale.com/v1",
        ] {
            let mut params = make_chat_params(Some(bash_tool()), Some("low"));
            normalize_reasoning_effort_for_openai_tools(&mut params, base_url, "gpt-5.5", None);
            assert_eq!(
                params.extra.get("reasoning_effort"),
                Some(&serde_json::Value::String("low".to_string())),
                "should not strip for non-OpenAI provider {}",
                base_url
            );
        }
    }

    /// Azure OpenAI hosts the same models with the same restriction.
    #[test]
    fn test_strip_reasoning_effort_azure_openai_strips() {
        let mut params = make_chat_params(Some(bash_tool()), Some("medium"));
        normalize_reasoning_effort_for_openai_tools(
            &mut params,
            "https://my-resource.openai.azure.com",
            "gpt-5.5",
            None,
        );
        assert!(!params.extra.contains_key("reasoning_effort"));
    }

    /// No `reasoning_effort` in the request → no-op, no log noise.
    #[test]
    fn test_strip_reasoning_effort_no_field_present() {
        let mut params = make_chat_params(Some(bash_tool()), None);
        normalize_reasoning_effort_for_openai_tools(
            &mut params,
            "https://api.openai.com/v1",
            "gpt-5.5",
            None,
        );
        assert!(!params.extra.contains_key("reasoning_effort"));
    }

    /// Other extras (e.g. `verbosity`, `parallel_tool_calls`) must survive
    /// when `reasoning_effort` is stripped.
    #[test]
    fn test_strip_reasoning_effort_preserves_other_extras() {
        let mut params = make_chat_params(Some(bash_tool()), Some("low"));
        params.extra.insert(
            "verbosity".to_string(),
            serde_json::Value::String("high".to_string()),
        );
        normalize_reasoning_effort_for_openai_tools(
            &mut params,
            "https://api.openai.com/v1",
            "gpt-5.5",
            None,
        );
        assert!(!params.extra.contains_key("reasoning_effort"));
        assert_eq!(
            params.extra.get("verbosity"),
            Some(&serde_json::Value::String("high".to_string()))
        );
    }

    // ===== unsupported sampling-param stripping (nearai/cloud-api#697) =====

    /// Insert every non-OpenAI sampling knob from the issue into `extra`.
    fn with_sampling_extras() -> ChatCompletionParams {
        let mut params = make_chat_params(None, None);
        params
            .extra
            .insert("top_k".to_string(), serde_json::json!(5));
        params
            .extra
            .insert("repetition_penalty".to_string(), serde_json::json!(1.3));
        params
            .extra
            .insert("min_p".to_string(), serde_json::json!(0.5));
        params
            .extra
            .insert("top_a".to_string(), serde_json::json!(0.5));
        params
    }

    /// The exact repro from #697: OpenAI proper rejects `top_k`/`min_p`/
    /// `top_a`/`repetition_penalty`. All four must be stripped before
    /// forwarding so the request is a 200 with the knobs ignored, not a 400.
    #[test]
    fn test_strip_sampling_params_openai_strips_all() {
        let mut params = with_sampling_extras();
        strip_unsupported_sampling_params(&mut params, "https://api.openai.com/v1", "gpt-4.1");
        for key in OPENAI_UNSUPPORTED_SAMPLING_PARAMS {
            assert!(
                !params.extra.contains_key(*key),
                "{key} should be stripped for OpenAI upstream"
            );
        }
    }

    /// Azure OpenAI hosts the same models with the same rejection behaviour.
    #[test]
    fn test_strip_sampling_params_azure_strips_all() {
        let mut params = with_sampling_extras();
        strip_unsupported_sampling_params(
            &mut params,
            "https://my-resource.openai.azure.com",
            "gpt-4.1",
        );
        for key in OPENAI_UNSUPPORTED_SAMPLING_PARAMS {
            assert!(
                !params.extra.contains_key(*key),
                "{key} should be stripped for Azure OpenAI upstream"
            );
        }
    }

    /// Other openai-compatible providers (Together, Groq, Fireworks, OpenRouter)
    /// often accept/apply these knobs — never strip there.
    #[test]
    fn test_strip_sampling_params_non_openai_keeps_all() {
        for base_url in &[
            "https://api.together.xyz/v1",
            "https://api.groq.com/openai/v1",
            "https://api.fireworks.ai/inference/v1",
            "https://openrouter.ai/api/v1",
        ] {
            let mut params = with_sampling_extras();
            strip_unsupported_sampling_params(&mut params, base_url, "some-model");
            for key in OPENAI_UNSUPPORTED_SAMPLING_PARAMS {
                assert!(
                    params.extra.contains_key(*key),
                    "{key} must be preserved for non-OpenAI provider {base_url}"
                );
            }
        }
    }

    /// Stripping the unsupported knobs must not disturb legitimate OpenAI
    /// passthrough extras that also ride in `extra` (seed, logprobs,
    /// response_format, reasoning_effort, …).
    #[test]
    fn test_strip_sampling_params_preserves_supported_extras() {
        let mut params = with_sampling_extras();
        params
            .extra
            .insert("seed".to_string(), serde_json::json!(12345));
        params
            .extra
            .insert("logprobs".to_string(), serde_json::json!(true));
        params.extra.insert(
            "response_format".to_string(),
            serde_json::json!({"type": "json_object"}),
        );
        strip_unsupported_sampling_params(&mut params, "https://api.openai.com/v1", "gpt-4.1");
        assert_eq!(params.extra.get("seed"), Some(&serde_json::json!(12345)));
        assert_eq!(params.extra.get("logprobs"), Some(&serde_json::json!(true)));
        assert_eq!(
            params.extra.get("response_format"),
            Some(&serde_json::json!({"type": "json_object"}))
        );
        for key in OPENAI_UNSUPPORTED_SAMPLING_PARAMS {
            assert!(!params.extra.contains_key(*key));
        }
    }

    /// No-op when none of the unsupported knobs are present (no log noise).
    #[test]
    fn test_strip_sampling_params_no_unsupported_present() {
        let mut params = make_chat_params(None, None);
        params
            .extra
            .insert("seed".to_string(), serde_json::json!(7));
        strip_unsupported_sampling_params(&mut params, "https://api.openai.com/v1", "gpt-4.1");
        assert_eq!(params.extra.get("seed"), Some(&serde_json::json!(7)));
    }

    /// `is_openai_source` matches on the parsed host, so it is case-insensitive
    /// and must not be fooled by look-alike hosts that merely *contain* the
    /// OpenAI domain as a substring (e.g. `api.openai.com.evil.example`).
    #[test]
    fn test_is_openai_source_host_matching() {
        // genuine OpenAI / Azure OpenAI hosts (incl. mixed case)
        assert!(is_openai_source("https://api.openai.com/v1"));
        assert!(is_openai_source("https://API.OpenAI.com/v1"));
        assert!(is_openai_source(
            "https://my-resource.openai.azure.com/openai"
        ));
        // look-alikes and unrelated hosts must NOT match
        assert!(!is_openai_source("https://api.openai.com.evil.example/v1"));
        assert!(!is_openai_source("https://api.together.xyz/v1"));
        assert!(!is_openai_source(
            "https://notapi.openai.com.attacker.test/v1"
        ));
        // malformed URL → not OpenAI-source (and never panics)
        assert!(!is_openai_source("not a url"));
    }

    /// #666 NO-LEAK at the openai_compatible serialization boundary: the strip
    /// the backend applies before `.json(&params)` must leave NO `cache_control`
    /// in the bytes sent to an openai_compatible upstream (OpenAI may 400 on an
    /// unknown content-part field). Build params with a breakpoint, strip, then
    /// serialize exactly as the backend does.
    #[test]
    fn test_cache_control_stripped_before_serializing_to_openai() {
        let mut params = make_chat_params(None, None);
        params.messages = vec![crate::ChatMessage {
            reasoning_content: None,
            role: crate::MessageRole::User,
            content: Some(serde_json::json!([
                {
                    "type": "text",
                    "text": "Cached context",
                    "cache_control": {"type": "ephemeral"}
                },
                {"type": "text", "text": "Volatile"}
            ])),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];

        // The exact strip the backend runs before `.json(&streaming_params)`.
        crate::strip_cache_control(&mut params.messages);

        let wire = serde_json::to_string(&params).unwrap();
        assert!(
            !wire.contains("cache_control"),
            "cache_control must not reach an openai_compatible upstream: {wire}"
        );
        assert!(wire.contains("Cached context"));
        assert!(wire.contains("Volatile"));
    }

    /// The API layer defaults `n` to 1, and GPT-6.2 models reject any `n`.
    /// For an OpenAI upstream the default must not reach the wire.
    #[test]
    fn test_strip_sampling_params_openai_omits_default_n() {
        for base_url in &[
            "https://api.openai.com/v1",
            "https://my-resource.openai.azure.com/openai",
        ] {
            let mut params = make_chat_params(None, None);
            params.n = Some(1);
            strip_unsupported_sampling_params(&mut params, base_url, "gpt-6.2-astra");
            assert_eq!(params.n, None, "n=1 must be omitted for {base_url}");
            let wire = serde_json::to_value(&params).unwrap();
            assert!(
                wire.get("n").is_none(),
                "n must not be serialized for {base_url}: {wire}"
            );
        }
    }

    /// Only the default is omitted: any other value is left for the upstream
    /// (n > 1 is rejected earlier for external providers).
    #[test]
    fn test_strip_sampling_params_openai_keeps_non_default_n() {
        let mut params = make_chat_params(None, None);
        params.n = Some(2);
        strip_unsupported_sampling_params(&mut params, "https://api.openai.com/v1", "gpt-4.1");
        assert_eq!(params.n, Some(2));
    }

    /// Other openai-compatible providers and look-alike hosts keep `n`.
    #[test]
    fn test_strip_sampling_params_non_openai_keeps_default_n() {
        for base_url in &[
            "https://api.together.xyz/v1",
            "https://openrouter.ai/api/v1",
            "https://api.openai.com.evil.example/v1",
        ] {
            let mut params = make_chat_params(None, None);
            params.n = Some(1);
            strip_unsupported_sampling_params(&mut params, base_url, "some-model");
            assert_eq!(params.n, Some(1), "n must be preserved for {base_url}");
        }
    }

    /// A look-alike host must keep the sampling knobs (we only strip for the
    /// genuine OpenAI upstream that rejects them).
    #[test]
    fn test_strip_sampling_params_lookalike_host_keeps_all() {
        let mut params = with_sampling_extras();
        strip_unsupported_sampling_params(
            &mut params,
            "https://api.openai.com.evil.example/v1",
            "some-model",
        );
        for key in OPENAI_UNSUPPORTED_SAMPLING_PARAMS {
            assert!(
                params.extra.contains_key(*key),
                "{key} must be preserved for look-alike host"
            );
        }
    }
}

#[cfg(test)]
mod responses_raw_tests;
