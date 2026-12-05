//! What the admit call needs from a metered request, read before the handler runs: the route
//! family (the `product` and the shape of a model refusal), the model as the caller wrote it,
//! the body's length and the output cap the caller asked for.
//!
//! The body was buffered by `body_hash_middleware`, which runs before the key middleware. Only
//! the model name and the output cap are read from it, with the same parsers the handlers use
//! (JSON, or the multipart form of audio and image-edit uploads); nothing else of the body is
//! read, kept or sent.

use axum::body::Body;
use axum::extract::{FromRequest, Multipart, Request};
use axum::http::StatusCode;
use cp_client::admit::Product;
use serde::Deserialize;

use crate::models::ErrorResponse;

/// The metered route a request is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteFamily {
    Chat,
    Text,
    Responses,
    Messages,
    SystemOne,
    Embeddings,
    Rerank,
    Score,
    ImageGeneration,
    ImageEdit,
    AudioTranscription,
    PrivacyClassify,
    PrivacyRedact,
}

impl RouteFamily {
    /// The family of a request path (nested or not). `None` for a path that is not metered.
    pub fn of_path(path: &str) -> Option<Self> {
        let path = path.trim_end_matches('/');
        // Longest suffixes first: `/chat/completions` also ends with `/completions`.
        const FAMILIES: [(&str, RouteFamily); 13] = [
            ("/chat/completions", RouteFamily::Chat),
            ("/completions", RouteFamily::Text),
            ("/responses", RouteFamily::Responses),
            ("/messages", RouteFamily::Messages),
            ("/systemone", RouteFamily::SystemOne),
            ("/embeddings", RouteFamily::Embeddings),
            ("/rerank", RouteFamily::Rerank),
            ("/score", RouteFamily::Score),
            ("/images/generations", RouteFamily::ImageGeneration),
            ("/images/edits", RouteFamily::ImageEdit),
            ("/audio/transcriptions", RouteFamily::AudioTranscription),
            ("/privacy/classify", RouteFamily::PrivacyClassify),
            ("/privacy/redact", RouteFamily::PrivacyRedact),
        ];
        FAMILIES
            .iter()
            .find(|(suffix, _)| path.ends_with(suffix))
            .map(|(_, family)| *family)
    }

    /// The `product` the admit request names. The events registry has no product of its own
    /// for rerank, score or the privacy routes; they are sent as the nearest kind of work.
    pub fn product(self) -> Product {
        match self {
            Self::Chat | Self::Responses | Self::Messages | Self::SystemOne => Product::Chat,
            Self::PrivacyClassify | Self::PrivacyRedact => Product::Chat,
            Self::Text => Product::Completion,
            Self::Embeddings | Self::Rerank | Self::Score => Product::Embedding,
            Self::ImageGeneration | Self::ImageEdit => Product::Image,
            Self::AudioTranscription => Product::Audio,
        }
    }

    /// The refusal this route gives today for a model the caller may not use or that does
    /// not exist (the two are not told apart, so a refusal does not reveal a hidden model).
    pub fn model_refusal(self, model: &str) -> (StatusCode, ErrorResponse) {
        let message = format!("Model '{model}' not found. It's not a valid model name or alias.");
        match self {
            // The completion service's invalid-model error, on the `model` parameter.
            Self::Chat | Self::Text | Self::Responses | Self::SystemOne | Self::Messages => (
                StatusCode::BAD_REQUEST,
                ErrorResponse::with_param(
                    message,
                    "invalid_request_error".to_string(),
                    "model".to_string(),
                ),
            ),
            Self::Embeddings
            | Self::Rerank
            | Self::Score
            | Self::ImageGeneration
            | Self::ImageEdit
            | Self::AudioTranscription
            | Self::PrivacyClassify
            | Self::PrivacyRedact => (
                StatusCode::NOT_FOUND,
                ErrorResponse::new(message, "not_found_error".to_string()),
            ),
        }
    }
}

/// The admit inputs of one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdmitInput {
    pub family: RouteFamily,
    pub model: String,
    pub input_bytes: u64,
    pub max_tokens: Option<u32>,
}

/// The fields read from a JSON body. Anything else in the body is skipped unread.
#[derive(Deserialize)]
struct ModelHead {
    model: String,
    #[serde(default)]
    max_completion_tokens: Option<serde_json::Value>,
    #[serde(default)]
    max_tokens: Option<serde_json::Value>,
    #[serde(default)]
    max_output_tokens: Option<serde_json::Value>,
}

/// A non-negative whole number that fits `u32`; anything else is left for the handler to
/// refuse and is not sent.
fn cap(value: Option<&serde_json::Value>) -> Option<u32> {
    value
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
}

/// Reads the admit inputs of a request on `family` from its buffered body. `None` when the
/// body names no model this way (malformed, or not the shape the route takes): the request
/// cannot be admitted, and the handler gives its own refusal.
pub async fn read(
    family: RouteFamily,
    content_type: Option<&str>,
    body: &bytes::Bytes,
) -> Option<AdmitInput> {
    let input_bytes = body.len() as u64;
    let is_multipart = content_type.is_some_and(|value| {
        value
            .trim_start()
            .to_ascii_lowercase()
            .starts_with("multipart/form-data")
    });
    let (model, max_tokens) = if is_multipart {
        (multipart_model(content_type?, body).await?, None)
    } else {
        let head: ModelHead = serde_json::from_slice(body).ok()?;
        let max_tokens = cap(head.max_completion_tokens.as_ref())
            .or(cap(head.max_tokens.as_ref()))
            .or(cap(head.max_output_tokens.as_ref()));
        (head.model, max_tokens)
    };
    Some(AdmitInput {
        family,
        model,
        input_bytes,
        max_tokens,
    })
}

/// The `model` field of a multipart form, read with the extractor the upload handlers use.
async fn multipart_model(content_type: &str, body: &bytes::Bytes) -> Option<String> {
    let request = Request::builder()
        .header(axum::http::header::CONTENT_TYPE, content_type)
        .body(Body::from(body.clone()))
        .ok()?;
    let mut form = Multipart::from_request(request, &()).await.ok()?;
    while let Ok(Some(field)) = form.next_field().await {
        if field.name() == Some("model") {
            return field.text().await.ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_metered_path_has_its_family_and_others_none() {
        let cases = [
            ("/v1/chat/completions", RouteFamily::Chat),
            ("/chat/completions", RouteFamily::Chat),
            ("/v1/completions", RouteFamily::Text),
            ("/v1/responses", RouteFamily::Responses),
            ("/v1/messages", RouteFamily::Messages),
            ("/v1/embeddings", RouteFamily::Embeddings),
            ("/v1/rerank", RouteFamily::Rerank),
            ("/v1/score", RouteFamily::Score),
            ("/v1/images/generations", RouteFamily::ImageGeneration),
            ("/v1/images/edits", RouteFamily::ImageEdit),
            ("/v1/audio/transcriptions", RouteFamily::AudioTranscription),
            ("/v1/systemone", RouteFamily::SystemOne),
            ("/v1/privacy/classify", RouteFamily::PrivacyClassify),
            ("/v1/privacy/redact", RouteFamily::PrivacyRedact),
        ];
        for (path, family) in cases {
            assert_eq!(RouteFamily::of_path(path), Some(family), "{path}");
        }
        assert_eq!(RouteFamily::of_path("/v1/models"), None);
        assert_eq!(RouteFamily::of_path("/v1/messages/count_tokens"), None);
    }

    #[tokio::test]
    async fn the_model_and_the_cap_are_read_from_json_and_nothing_else() {
        let body = bytes::Bytes::from(
            r#"{"messages":[{"role":"user","content":"x"}],"model":"org/m","max_tokens":64}"#,
        );
        let input = read(RouteFamily::Chat, Some("application/json"), &body)
            .await
            .unwrap();
        assert_eq!(input.model, "org/m");
        assert_eq!(input.max_tokens, Some(64));
        assert_eq!(input.input_bytes, body.len() as u64);

        let responses = bytes::Bytes::from(r#"{"model":"m","max_output_tokens":9}"#);
        let input = read(RouteFamily::Responses, None, &responses)
            .await
            .unwrap();
        assert_eq!(input.max_tokens, Some(9));

        // A cap the handler would refuse is not sent; the model still is.
        let odd = bytes::Bytes::from(r#"{"model":"m","max_tokens":-1}"#);
        assert_eq!(
            read(RouteFamily::Chat, None, &odd)
                .await
                .unwrap()
                .max_tokens,
            None
        );
        for malformed in [r#"{"messages":[]}"#, "not json", r#"{"model":7}"#] {
            let body = bytes::Bytes::from(malformed);
            assert!(
                read(RouteFamily::Chat, None, &body).await.is_none(),
                "{malformed}"
            );
        }
    }

    #[tokio::test]
    async fn the_model_of_a_multipart_upload_is_its_form_field() {
        let boundary = "XBOUNDARYX";
        let body = bytes::Bytes::from(format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\nRIFF\r\n--{boundary}\r\nContent-Disposition: form-data; \
             name=\"model\"\r\n\r\norg/whisper\r\n--{boundary}--\r\n"
        ));
        let content_type = format!("multipart/form-data; boundary={boundary}");
        let input = read(RouteFamily::AudioTranscription, Some(&content_type), &body)
            .await
            .unwrap();
        assert_eq!(input.model, "org/whisper");
        assert_eq!(input.max_tokens, None);
    }
}
