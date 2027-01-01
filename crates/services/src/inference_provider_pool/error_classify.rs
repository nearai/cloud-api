//! Retry decisions, error sanitizing and attempt metrics.

use super::*;
use inference_providers::models::CompletionError;
use regex::Regex;

/// Replace Python object representations in provider errors while retaining the surrounding text.
pub fn scrub_python_object_reprs(message: &str) -> String {
    static OBJECT_REPR: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        // The pattern is a fixed literal exercised by the message sanitizer tests.
        Regex::new(r"<(?:[^<>]|<[^<>]*>)+\s+at\s+0x[0-9a-fA-F]+>")
            .expect("valid Python object repr pattern")
    });
    OBJECT_REPR.replace_all(message, "<object>").into_owned()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ProviderAttemptResult {
    Success,
    Failed,
    ShortCircuited,
}

pub(super) struct ProviderAttemptMetric<'a> {
    pub(super) model_id: &'a str,
    pub(super) provider_tier: inference_providers::ProviderTier,
    pub(super) provider_source: inference_providers::ProviderSource,
    pub(super) is_fallback: bool,
    pub(super) operation_name: &'a str,
    pub(super) attempt_result: ProviderAttemptResult,
    pub(super) retry_decision: &'static str,
    pub(super) retry_round: usize,
    pub(super) attempt_index: usize,
}

const fn provider_tier_metric_tag(tier: inference_providers::ProviderTier) -> &'static str {
    match tier {
        inference_providers::ProviderTier::Near => "provider_tier:near",
        inference_providers::ProviderTier::Attested3p => "provider_tier:attested_3p",
        inference_providers::ProviderTier::NonAttested => "provider_tier:non_attested",
    }
}

const fn provider_source_metric_tag(source: inference_providers::ProviderSource) -> &'static str {
    match source {
        inference_providers::ProviderSource::Vllm => "provider_type:vllm",
        inference_providers::ProviderSource::External => "provider_type:external",
        inference_providers::ProviderSource::Chutes => "provider_type:chutes",
        inference_providers::ProviderSource::Tinfoil => "provider_type:tinfoil",
    }
}

const fn fallback_metric_tag(is_fallback: bool) -> &'static str {
    if is_fallback {
        "fallback:true"
    } else {
        "fallback:false"
    }
}

const fn attempt_result_metric_tag(result: ProviderAttemptResult) -> &'static str {
    match result {
        ProviderAttemptResult::Success => "attempt_result:success",
        ProviderAttemptResult::Failed => "attempt_result:failed",
        ProviderAttemptResult::ShortCircuited => "attempt_result:short_circuited",
    }
}

pub(super) fn record_provider_attempt(
    metrics: Option<&Arc<dyn crate::metrics::MetricsServiceTrait>>,
    attempt: ProviderAttemptMetric<'_>,
) {
    if let Some(metrics) = metrics {
        let model_tag = format!("model:{}", attempt.model_id);
        let operation_tag = format!("operation:{}", attempt.operation_name);
        let retry_decision_tag = format!("retry_decision:{}", attempt.retry_decision);
        let retry_round_tag = format!("retry_round:{}", attempt.retry_round);
        let attempt_index_tag = format!("attempt_index:{}", attempt.attempt_index);
        let tag_refs = [
            model_tag.as_str(),
            provider_tier_metric_tag(attempt.provider_tier),
            provider_source_metric_tag(attempt.provider_source),
            fallback_metric_tag(attempt.is_fallback),
            operation_tag.as_str(),
            attempt_result_metric_tag(attempt.attempt_result),
            retry_decision_tag.as_str(),
            retry_round_tag.as_str(),
            attempt_index_tag.as_str(),
        ];
        metrics.record_count(
            crate::metrics::consts::METRIC_PROVIDER_ATTEMPTS,
            1,
            &tag_refs,
        );
    }
}

impl InferenceProviderPool {
    /// Sanitize a CompletionError by preserving its variant structure while sanitizing messages
    pub(super) fn sanitize_completion_error(
        error: CompletionError,
        model_id: &str,
    ) -> CompletionError {
        // Helper to sanitize message and format with model_id context
        let sanitize_and_format = |msg: &str| -> String {
            let sanitized = Self::sanitize_error_message(msg);
            format!("Provider failed for model '{}': {}", model_id, sanitized)
        };

        match error {
            CompletionError::Admission { .. } => error,
            CompletionError::HttpError {
                status_code: 409,
                ref message,
                is_external: false,
            } if message == inference_providers::attested::nearai::ephemeral::STALE_MODEL_KEY => {
                error
            }
            CompletionError::HttpError {
                status_code: 429 | 503,
                ref message,
                is_external: false,
            } if message == inference_providers::attested::nearai::ephemeral::EPHEMERAL_REPLICA_UNAVAILABLE => error,
            CompletionError::HttpError {
                status_code,
                message,
                is_external,
            } => {
                // For HttpError, sanitize the message and include model_id context
                // Preserve status_code and is_external for proper error mapping
                CompletionError::HttpError {
                    status_code,
                    message: sanitize_and_format(&message),
                    is_external,
                }
            }
            CompletionError::CompletionError(msg) => {
                CompletionError::CompletionError(sanitize_and_format(&msg))
            }
            CompletionError::InvalidResponse(msg) => {
                CompletionError::InvalidResponse(sanitize_and_format(&msg))
            }
            CompletionError::Unknown(msg) => CompletionError::Unknown(sanitize_and_format(&msg)),
            CompletionError::ClientMediaError(msg) => {
                CompletionError::ClientMediaError(sanitize_and_format(&msg))
            }
            CompletionError::NoPubKeyProvider(msg) => {
                CompletionError::NoPubKeyProvider(sanitize_and_format(&msg))
            }
            CompletionError::E2eeReplay(msg) => {
                CompletionError::E2eeReplay(sanitize_and_format(&msg))
            }
            // Timeout carries no caller-controlled string, so there's nothing to
            // sanitize. Keep the structured fields intact so the route handler can
            // surface a precise message.
            CompletionError::Timeout {
                operation,
                timeout_seconds,
            } => CompletionError::Timeout {
                operation,
                timeout_seconds,
            },
        }
    }

    /// Stable label for a CompletionError variant, for log indexing.
    /// Safe to log: contains no caller-controlled content.
    pub(super) fn classify_error_kind(error: &CompletionError) -> &'static str {
        match error {
            CompletionError::Admission { .. } => "admission",
            CompletionError::CompletionError(_) => "completion_error",
            CompletionError::HttpError { status_code, .. } => match status_code {
                500..=599 => "http_5xx",
                429 => "http_429",
                408 => "http_408",
                400..=499 => "http_4xx",
                _ => "http_other",
            },
            CompletionError::InvalidResponse(_) => "invalid_response",
            CompletionError::Unknown(_) => "unknown",
            CompletionError::ClientMediaError(_) => "client_media_error",
            CompletionError::NoPubKeyProvider(_) => "no_pubkey_provider",
            CompletionError::E2eeReplay(_) => "e2ee_replay",
            CompletionError::Timeout { .. } => "timeout",
        }
    }

    /// Inference engines (vLLM, SGLang) return HTTP 500 when they fail to
    /// fetch or decode a multimodal media URL supplied by the client. The
    /// upstream status is 5xx but the *cause* is a permanent client-input
    /// error — retrying the same payload re-runs the same fetch and produces
    /// the same failure. Treat these as non-retryable so one broken URL
    /// from a client doesn't get amplified into 4x backend work.
    fn is_client_media_fetch_error(message: &str) -> bool {
        // ASCII-only lowercase: the markers are all ASCII and this path can
        // run at high volume during a malformed-media incident.
        let lower = message.to_ascii_lowercase();
        // Pure decode-side failures: the engine fetched the bytes but could not
        // parse them. There is NO fetch HTTP status involved — these are
        // unconditionally permanent client-input faults (a corrupt/unsupported
        // payload re-decodes identically). NOTE: `loading image/video data` is
        // deliberately NOT here. It is the SGLang/vLLM *prefix* for BOTH a decode
        // failure (`... cannot identify image file`, caught here) AND a fetch
        // failure (`... NNN Client Error`, status-gated below). Treating it as
        // decode-only would mis-map a transient `loading IMAGE data ... 503
        // Client Error` to a client 400 — the exact regression the status gate
        // exists to prevent (PR #721 review).
        if lower.contains("cannot identify image file")
            || lower.contains("failed to open input buffer")
        {
            return true;
        }
        // Fetch-side failures: the engine reached out to the client-supplied URL
        // and the *remote host* answered. Only an explicit upstream 4xx is a
        // permanent client-input fault (Wikimedia's 400 for a disallowed
        // User-Agent, a 403, a 404 for a stale URL — retrying the identical URL
        // re-triggers the same rejection). A 5xx (or an indeterminate status)
        // from the remote host is a transient backend problem and MUST remain
        // retryable, so we gate every fetch-side marker on a determinable 4xx.
        // See cloud-api#606 (positive 4xx) and PR #721 review (5xx must retry).
        let has_fetch_marker = lower.contains("failed to fetch image")
            || lower.contains("failed to fetch video")
            || lower.contains("error fetching image")
            || lower.contains("error fetching video")
            || lower.contains("failed to load image")
            || lower.contains("failed to load video")
            || lower.contains("clientresponseerror")
            || lower.contains("client error:")
            // aiohttp wrapper format observed when the inference engine collapses
            // a client-fetch status into a 500: `HTTP error 500: NNN, message=...`.
            || lower.contains("http error 500:")
            // SGLang/vLLM media-load prefix that carries a fetch status in its
            // fetch-failure form (`loading IMAGE data ... NNN Client Error`); the
            // decode form (`... cannot identify image file`) has no status and is
            // already caught above, so status-gating these here is safe.
            || lower.contains("loading image data")
            || lower.contains("loading video data");
        has_fetch_marker
            && Self::extract_fetch_status(&lower).is_some_and(|s| (400..500).contains(&s))
    }

    /// Extract the *upstream fetch* HTTP status embedded in an inference-engine
    /// error message, across the phrasings vLLM/SGLang/aiohttp produce:
    ///
    /// - aiohttp wrapper: `HTTP error 500: 503, message='...', url='http...'`
    /// - aiohttp exception: `ClientResponseError, status=503, message='...'`
    /// - aiohttp `raise_for_status()` str: `400, message='Bad Request', url='...'`
    /// - requests/urllib: `503 Client Error: ... for url: http...`
    ///
    /// Returns `None` when no status is determinable (then the caller keeps the
    /// error retryable). Input is expected ASCII-lowercased.
    fn extract_fetch_status(lower: &str) -> Option<u16> {
        // Each pattern captures the *upstream fetch* status from one specific
        // phrasing. We deliberately do NOT match a bare 3-digit number: the
        // aiohttp wrapper's outer envelope is always "http error 500:", and we
        // must capture the inner status (e.g. the `400` in `HTTP error 500:
        // 400, ...`), never the outer 500. Pattern 4 (`NNN, message=`) is
        // anchored to the literal `, message=` that immediately follows the
        // status in aiohttp's `ClientResponseError.__str__`; the wrapper's outer
        // `500` is followed by `: `, not `, message=`, so it can never match it.
        static FETCH_STATUS: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        let re = FETCH_STATUS.get_or_init(|| {
            Regex::new(
                // 1. aiohttp wrapper:            `http error 500: 400, message=`
                // 2. aiohttp exception:          `clientresponseerror, status=400`
                // 3. requests/urllib:            `400 client error: ... for url`
                // 4. aiohttp raise_for_status(): `400, message='bad request', url=`
                r"http error 500:\s*(\d{3})\b|status=(\d{3})\b|\b(\d{3}) client error:|\b(\d{3}), message=",
            )
            .expect("static regex compiles")
        });
        for caps in re.captures_iter(lower) {
            let code = caps
                .get(1)
                .or_else(|| caps.get(2))
                .or_else(|| caps.get(3))
                .or_else(|| caps.get(4))
                .and_then(|m| m.as_str().parse::<u16>().ok());
            if let Some(code) = code {
                if (400..600).contains(&code) {
                    return Some(code);
                }
            }
        }
        None
    }

    /// A provider's "this model isn't served here" response — OpenAI-compatible
    /// engines (vLLM/SGLang) answer an unknown model with a 404/400 like
    /// "The model `X` does not exist." Unlike a genuine client 4xx (bad params),
    /// this is NOT the request's fault: a *different* provider for the same
    /// canonical id (e.g. a Chutes fallback) may serve the model. So the inner
    /// loop falls through to the next provider instead of fast-returning, while
    /// staying non-retryable for the round (re-hitting the same provider would
    /// just repeat the answer, and it's not a backend-health signal).
    ///
    /// Fixes nearai/cloud-api#797: a NEAR backend that didn't recognize a renamed
    /// canonical id (`z-ai/glm-5.1`) 4xx'd and the request never reached the
    /// configured Chutes fallback.
    pub(super) fn is_model_not_found_error(status_code: u16, message: &str) -> bool {
        if status_code != 400 && status_code != 404 {
            return false;
        }
        let m = message.to_ascii_lowercase();
        m.contains("model_not_found")
            || (m.contains("model") && (m.contains("does not exist") || m.contains("not found")))
    }

    /// A 400 whose body says the input exceeds THIS backend's context window
    /// (vLLM/SGLang phrasings: "maximum context length", "longer than the
    /// model's context length", "input length ... exceeds"). A sibling
    /// provider (a third-party fallback, say) may have a bigger window — so,
    /// like [`Self::is_model_not_found_error`], this escapes the 4xx
    /// fast-return and falls through to the next provider. It stays
    /// non-retryable (same provider is never re-tried, failure counter
    /// untouched — the backend is healthy, the request just doesn't fit).
    /// These bodies carry token counts, never message content. A wording
    /// miss simply restores the old fast-return behavior.
    pub(super) fn is_context_length_exceeded_error(status_code: u16, message: &str) -> bool {
        if status_code != 400 {
            return false;
        }
        let m = message.to_ascii_lowercase();
        m.contains("maximum context length")
            || (m.contains("context length") && (m.contains("exceed") || m.contains("longer than")))
            || (m.contains("input length") && m.contains("exceed"))
    }

    /// Single source of truth for the retry decision: the inner retry loop
    /// gates on `starts_with("retryable_")`, and the terminal error log emits
    /// the label directly so the rationale is visible in production logs.
    pub(super) fn classify_retry_decision(error: &CompletionError) -> &'static str {
        match error {
            CompletionError::Admission { .. } => "non_retryable_admission",
            CompletionError::CompletionError(msg) => {
                let lower = msg.to_lowercase();
                let is_inference_timeout = (lower.contains("operation timed out")
                    || lower.contains("timed out after"))
                    && !lower.contains("connect");
                if is_inference_timeout {
                    "non_retryable_inference_timeout"
                } else if lower.contains("connection")
                    || lower.contains("connect")
                    || lower.contains("reset")
                    || lower.contains("broken pipe")
                    || lower.contains("decoding response body")
                    || lower.contains("body error")
                {
                    "retryable_connection_keyword"
                } else {
                    "non_retryable_no_keyword_match"
                }
            }
            CompletionError::HttpError {
                status_code,
                message,
                ..
            } => {
                if *status_code >= 500 {
                    // Engines (vLLM, SGLang) return 500 when they fail to fetch
                    // or decode a client-supplied multimodal media URL. These
                    // are permanent client-input errors — the same payload
                    // can't succeed on retry. Don't amplify load by 4x.
                    if Self::is_client_media_fetch_error(message) {
                        "non_retryable_client_media_error"
                    } else {
                        "retryable_http_5xx"
                    }
                } else if *status_code == 429 {
                    "retryable_http_429"
                } else if *status_code == 408 {
                    // 408 escapes the inner-loop early-return for 4xx so the next
                    // provider is tried, but the outer is_retryable still returns
                    // false (only 5xx/429 retry the round). Distinct label so this
                    // shows up clearly in logs.
                    "non_retryable_http_408"
                } else {
                    "non_retryable_http"
                }
            }
            CompletionError::Timeout { .. } => "non_retryable_explicit_timeout",
            CompletionError::ClientMediaError(_) => "non_retryable_client_media_error",
            CompletionError::NoPubKeyProvider(_) => "non_retryable_no_pubkey_provider",
            CompletionError::E2eeReplay(_) => "non_retryable_e2ee_replay",
            CompletionError::InvalidResponse(_) => "non_retryable_invalid_response",
            CompletionError::Unknown(_) => "non_retryable_unknown",
        }
    }

    /// Category label for a privacy-filter error, safe to log. Drops the
    /// upstream response body (which `HttpError.message` carries verbatim)
    /// so a misbehaving filter that echoes its input doesn't route customer
    /// PII into application logs.
    pub(super) fn privacy_classify_error_category(
        err: &inference_providers::PrivacyClassifyError,
    ) -> &'static str {
        use inference_providers::PrivacyClassifyError as E;
        match err {
            E::HttpError { status_code, .. } => match status_code {
                401 | 403 => "unauthorized",
                429 => "rate_limited",
                503 => "unavailable",
                504 => "timeout",
                500..=599 => "server_error",
                400..=499 => "client_error",
                _ => "http_other",
            },
            E::Overloaded { .. } => "unavailable",
            E::RequestFailed(_) => "request_failed",
        }
    }

    /// Category label for a rerank, embeddings or score provider error,
    /// derived from its HTTP status (`None` when the request itself failed).
    pub(super) fn provider_error_category(status_code: Option<u16>) -> &'static str {
        match status_code {
            Some(401 | 403) => "unauthorized",
            Some(429) => "rate_limited",
            Some(503) => "unavailable",
            Some(500..=599) => "server_error",
            Some(400..=499) => "client_error",
            Some(_) => "http_other",
            None => "request_failed",
        }
    }

    /// Kind label for an attestation report error.
    pub(super) fn attestation_error_kind(error: &AttestationError) -> &'static str {
        match error {
            AttestationError::FetchError(_) => "fetch_error",
            AttestationError::InvalidResponse(_) => "invalid_response",
            AttestationError::SigningAddressNotFound(_) => "signing_address_not_found",
            AttestationError::ProviderNotFound(_) => "provider_not_found",
            AttestationError::NotSupported(_) => "not_supported",
            AttestationError::Unknown(_) => "unknown",
        }
    }

    /// Kind label for an attestation verification error.
    pub(super) fn verification_error_kind(
        error: &crate::attestation::AttestationVerificationError,
    ) -> &'static str {
        use crate::attestation::AttestationVerificationError as E;
        match error {
            E::MissingField(_) => "missing_field",
            E::InvalidFormat(_) => "invalid_format",
            E::TdxVerificationFailed(_) => "tdx_verification_failed",
            E::ReportDataMismatch(_) => "report_data_mismatch",
            E::RtmrMismatch(_) => "rtmr_mismatch",
            E::ImageHashMismatch(_) => "image_hash_mismatch",
            E::GpuVerificationFailed(_) => "gpu_verification_failed",
            E::SnpVerificationFailed(_) => "snp_verification_failed",
            E::SnpKdsUnavailable(_) => "snp_kds_unavailable",
        }
    }

    /// HTTP status carried by a completion error, if any.
    pub(super) fn completion_error_status(error: &CompletionError) -> Option<u16> {
        match error {
            CompletionError::HttpError { status_code, .. } => Some(*status_code),
            _ => None,
        }
    }

    /// Length of the message a completion error carries.
    pub(super) fn completion_error_message_len(error: &CompletionError) -> usize {
        match error {
            CompletionError::HttpError { message, .. }
            | CompletionError::Admission { message, .. }
            | CompletionError::CompletionError(message)
            | CompletionError::InvalidResponse(message)
            | CompletionError::Unknown(message)
            | CompletionError::ClientMediaError(message)
            | CompletionError::NoPubKeyProvider(message)
            | CompletionError::E2eeReplay(message) => message.len(),
            CompletionError::Timeout { .. } => 0,
        }
    }

    /// Sanitize error message by removing sensitive information like IP addresses, URLs, and internal details
    pub fn sanitize_error_message(error: &str) -> String {
        let mut sanitized = scrub_python_object_reprs(error);

        // Remove URLs (http://..., https://...)
        let url_regex = Regex::new(r"https?://[^\s)]+").expect("the literal pattern is valid");
        sanitized = url_regex
            .replace_all(&sanitized, "[URL_REDACTED]")
            .to_string();

        // Remove standalone IP addresses with ports (e.g., 192.168.0.1:8000)
        let ip_port_regex = Regex::new(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}:\d+\b")
            .expect("the literal pattern is valid");
        sanitized = ip_port_regex
            .replace_all(&sanitized, "[IP_REDACTED]")
            .to_string();

        // Remove standalone IP addresses (e.g., 192.168.0.1)
        let ip_regex =
            Regex::new(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b").expect("the literal pattern is valid");
        sanitized = ip_regex
            .replace_all(&sanitized, "[IP_REDACTED]")
            .to_string();

        // Remove specific error details that might leak internal structure
        sanitized = sanitized.replace(
            "error sending request for url",
            "provider connection failed",
        );

        sanitized
    }

    /// Final error for the caller: only the status code (and an overload's
    /// Retry-After) is kept; the upstream response text is dropped. The status
    /// stays an `HttpError` so callers can tell a client 4xx from an outage.
    pub(super) fn sanitize_privacy_classify_error(
        err: inference_providers::PrivacyClassifyError,
    ) -> inference_providers::PrivacyClassifyError {
        use inference_providers::PrivacyClassifyError as E;
        match err {
            E::HttpError { status_code, .. } => E::HttpError {
                status_code,
                message: format!("PII detector returned HTTP {status_code}"),
            },
            E::RequestFailed(_) => E::RequestFailed("PII detector unreachable".to_string()),
            overloaded @ E::Overloaded { .. } => overloaded,
        }
    }
}
