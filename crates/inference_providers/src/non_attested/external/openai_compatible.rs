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
//!
//! Chat requests to OpenAI hosts (`api.openai.com`, Azure OpenAI) are sent to
//! the stateless Responses API and translated back (`chat_via_responses`);
//! other providers receive Chat Completions requests.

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
/// Passes requests through to providers that implement OpenAI's API format,
/// except chat for OpenAI hosts, which goes through the Responses API.
/// The main differences from vLLM are auth headers and no TEE-specific headers.
pub struct OpenAiCompatibleBackend {
    client: Client,
}

mod chat_via_responses;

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

/// Returns true for OpenAI proper (`api.openai.com`) and Azure OpenAI
/// (`*.openai.azure.com`) base URLs. Chat requests to these hosts go through
/// the Responses API (see `chat_via_responses`); other OpenAI-*compatible*
/// providers (Together, Groq, Fireworks, OpenRouter, …) use
/// `/chat/completions`.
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
        // OpenAI hosts serve chat through the stateless Responses API.
        if chat_via_responses::routes(config) {
            return chat_via_responses::chat_completion_stream(self, config, model, params).await;
        }
        let url = format!("{}/chat/completions", config.base_url);

        // Ensure streaming and usage are enabled
        let mut streaming_params = params;
        // #666: drop Anthropic prompt-caching breakpoints — they ride on the API
        // model's content parts but openai_compatible chat upstreams (Together,
        // …) may 400 on an unknown `cache_control` content-part field.
        crate::strip_cache_control(&mut streaming_params.messages);
        crate::strip_reasoning_content(&mut streaming_params.messages);
        streaming_params.model = model.to_string();
        // `continuous_usage_stats` stays unset: not all providers support it.
        streaming_params.set_stream_fields(None);

        // Send the output limit as `max_completion_tokens` (the current chat
        // field) and never as the deprecated `max_tokens`.
        if streaming_params.max_completion_tokens.is_none() && streaming_params.max_tokens.is_some()
        {
            streaming_params.max_completion_tokens = streaming_params.max_tokens;
        }
        streaming_params.max_tokens = None;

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
        // OpenAI hosts serve chat through the stateless Responses API.
        if chat_via_responses::routes(config) {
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

        // Send the output limit as `max_completion_tokens` (the current chat
        // field) and never as the deprecated `max_tokens`.
        if non_streaming_params.max_completion_tokens.is_none()
            && non_streaming_params.max_tokens.is_some()
        {
            non_streaming_params.max_completion_tokens = non_streaming_params.max_tokens;
        }
        non_streaming_params.max_tokens = None;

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
            .chat_completion(&config, "upstream-model", make_chat_params())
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

    // ============ chat params helper ============

    fn make_chat_params() -> ChatCompletionParams {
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
            tools: None,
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
            extra: HashMap::new(),
        }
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

    /// Non-OpenAI hosts receive the chat request as serialized params: the
    /// strip the backend applies before `.json(&params)` must leave no
    /// `cache_control` in those bytes. Build params with a breakpoint, strip,
    /// then serialize exactly as the backend does. (OpenAI hosts take the
    /// Responses path, which builds its own body.)
    #[test]
    fn test_cache_control_stripped_before_serializing_to_chat_upstream() {
        let mut params = make_chat_params();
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
            "cache_control must not reach a chat upstream: {wire}"
        );
        assert!(wire.contains("Cached context"));
        assert!(wire.contains("Volatile"));
    }
}

#[cfg(test)]
mod responses_raw_tests;
