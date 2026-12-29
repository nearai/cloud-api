//! What the admit call needs from a metered request, read before the handler runs: the route
//! family (the `product` and the shape of a model refusal), the model as the caller wrote it,
//! the body's length and the output cap the caller asked for.
//!
//! The body was buffered by `body_hash_middleware`, which runs before the key middleware. Only
//! the model name and the output cap are read from it, with the same parsers the handlers use
//! (JSON, or the multipart form of audio and image-edit uploads). The rest of a JSON body is
//! only measured for the input estimate; none of it is kept or sent.

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, FromRequest, Multipart, Request};
use axum::http::StatusCode;
use cp_client::admit::Product;
use serde::de::{self, Deserializer, Error as _, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::Deserialize;
use services::inference_provider_pool::{CountedField, RemoteDocuments, RequirementCounter};
use std::fmt;
use tower::{Layer, ServiceExt};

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
            Self::Chat | Self::Text | Self::Responses | Self::SystemOne => (
                StatusCode::BAD_REQUEST,
                ErrorResponse::with_param(
                    message,
                    "invalid_request_error".to_string(),
                    "model".to_string(),
                ),
            ),
            // The messages route answers with its own fixed text.
            Self::Messages => (
                StatusCode::NOT_FOUND,
                ErrorResponse::new(
                    "The requested model was not found".to_string(),
                    "not_found_error".to_string(),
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
    /// The tokens the request needs from the context window, estimated from the body as the
    /// platform's context check estimates it (`body_requirement`). `None` for an E2EE v4 envelope.
    pub input_tokens_est: Option<u64>,
    /// Whether the body asked for a streamed response (`"stream": true`). Read only to say
    /// where a cancelled request was; it changes nothing the request does.
    pub stream: bool,
    /// Track the field even in mixed envelopes so they cannot select plaintext signing.
    pub has_encrypted_request: bool,
    /// The document parts whose source is not inline text, noted while the body is read.
    pub documents: RemoteDocuments,
}

/// The fields read from a JSON body: the model, the output cap, the stream flag and what the
/// input estimate counts (counted while the body is parsed, so no request content is kept).
/// Any other field is only measured, by its size. A repeated field the head reads is a data
/// error; a repeated key it only measures is counted at each occurrence.
struct ModelHead {
    model: String,
    max_completion_tokens: Limit,
    max_tokens: Limit,
    max_output_tokens: Limit,
    n: Limit,
    stream: bool,
    has_encrypted_request: bool,
    documents: RemoteDocuments,
    /// The estimate of the counted and the measured fields (`body_requirement`'s rules); `None`
    /// for an E2EE v4 envelope. An unrecognised field counts by the length of its raw value, so
    /// whitespace inside it counts: this equals the estimate of the parsed body for a compact
    /// body only.
    tokens: Option<u64>,
}

/// The keys of the body the head reads.
enum HeadKey {
    Model,
    MaxCompletionTokens,
    MaxTokens,
    MaxOutputTokens,
    N,
    Stream,
    Counted(CountedField),
    Other,
}

impl<'de> Deserialize<'de> for HeadKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl Visitor<'_> for KeyVisitor {
            type Value = HeadKey;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a field name")
            }

            fn visit_str<E>(self, key: &str) -> Result<HeadKey, E> {
                Ok(match key {
                    "model" => HeadKey::Model,
                    "max_completion_tokens" => HeadKey::MaxCompletionTokens,
                    "max_tokens" => HeadKey::MaxTokens,
                    "max_output_tokens" => HeadKey::MaxOutputTokens,
                    "n" => HeadKey::N,
                    "stream" => HeadKey::Stream,
                    // The scalar keys above are `HEAD_SCALAR_KEYS`, which `body_requirement`
                    // skips too.
                    other => CountedField::of(other).map_or(HeadKey::Other, HeadKey::Counted),
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

impl<'de> Deserialize<'de> for ModelHead {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HeadVisitor;
        impl<'de> Visitor<'de> for HeadVisitor {
            type Value = ModelHead;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<ModelHead, A::Error> {
                let mut model = None;
                let mut max_completion_tokens = None;
                let mut max_tokens = None;
                let mut max_output_tokens = None;
                let mut n = None;
                let mut stream = None;
                let mut has_encrypted_request = false;
                let mut counter = RequirementCounter::default();
                while let Some(key) = map.next_key::<HeadKey>()? {
                    match key {
                        HeadKey::Model => {
                            once(&mut model, "model", map.next_value::<String>()?)?;
                        }
                        HeadKey::MaxCompletionTokens => once(
                            &mut max_completion_tokens,
                            "max_completion_tokens",
                            map.next_value::<Limit>()?,
                        )?,
                        HeadKey::MaxTokens => {
                            once(&mut max_tokens, "max_tokens", map.next_value::<Limit>()?)?
                        }
                        HeadKey::MaxOutputTokens => once(
                            &mut max_output_tokens,
                            "max_output_tokens",
                            map.next_value::<Limit>()?,
                        )?,
                        HeadKey::N => once(&mut n, "n", map.next_value::<Limit>()?)?,
                        HeadKey::Stream => {
                            once(&mut stream, "stream", map.next_value::<StreamFlag>()?.0)?
                        }
                        HeadKey::Counted(field) => {
                            has_encrypted_request |=
                                matches!(field, CountedField::EncryptedRequest);
                            map.next_value_seed(counter.field_seed(field))?
                        }
                        // Read raw, so nothing is copied and a number out of range, a lone
                        // surrogate escape and deep nesting pass. Bytes that are not UTF-8 are
                        // not JSON and are refused.
                        HeadKey::Other => {
                            let raw = map.next_value::<&serde_json::value::RawValue>()?.get();
                            if raw != "null" {
                                counter.add_unrecognised(raw.len());
                            }
                        }
                    }
                }
                Ok(ModelHead {
                    model: model.ok_or_else(|| A::Error::missing_field("model"))?,
                    max_completion_tokens: max_completion_tokens.unwrap_or(Limit::Absent),
                    max_tokens: max_tokens.unwrap_or(Limit::Absent),
                    max_output_tokens: max_output_tokens.unwrap_or(Limit::Absent),
                    n: n.unwrap_or(Limit::Absent),
                    stream: stream.unwrap_or(false),
                    has_encrypted_request,
                    documents: counter.remote_documents(),
                    // Accepted gap: the gateway cannot see the plaintext size of an E2EE v4
                    // request, so it sends no input estimate and admission does not apply
                    // context-length limits to it.
                    tokens: if counter.is_encrypted_envelope() {
                        None
                    } else {
                        Some(counter.requirement())
                    },
                })
            }
        }
        deserializer.deserialize_map(HeadVisitor)
    }
}

/// Stores the value of a field read once; a second occurrence is the data error a repeated
/// key of a derived struct gives.
fn once<T, E: de::Error>(slot: &mut Option<T>, name: &'static str, value: T) -> Result<(), E> {
    if slot.is_some() {
        return Err(E::duplicate_field(name));
    }
    *slot = Some(value);
    Ok(())
}

impl ModelHead {
    /// The output the request can ask the engine for, in tokens: the cap the family's handler
    /// forwards, times the number of choices where the route has them. Admission reserves
    /// against this, so it reads what the handler reads and nothing else:
    /// - chat and text completions forward the body's `max_tokens` and `max_completion_tokens`
    ///   (the request carries both on to the engine), so the larger of the two bounds the
    ///   output;
    /// - responses forward `max_output_tokens`, messages forward `max_tokens`;
    /// - the other routes have no output cap.
    ///
    /// A cap the handler would refuse is not sent, and neither is the request's cap when any
    /// field that can set it is unusable: the answer is never the next, smaller field.
    fn output_cap(&self, family: RouteFamily) -> Option<u32> {
        let cap = match family {
            RouteFamily::Chat | RouteFamily::Text => {
                largest_usable(&[self.max_tokens, self.max_completion_tokens])?
            }
            RouteFamily::Responses => match first_set(&[self.max_output_tokens])? {
                Limit::Usable(cap) => cap,
                _ => return None,
            },
            RouteFamily::Messages => match first_set(&[self.max_tokens])? {
                Limit::Usable(cap) => cap,
                _ => return None,
            },
            // Named, so a new family has to choose its cap here.
            RouteFamily::SystemOne
            | RouteFamily::Embeddings
            | RouteFamily::Rerank
            | RouteFamily::Score
            | RouteFamily::ImageGeneration
            | RouteFamily::ImageEdit
            | RouteFamily::AudioTranscription
            | RouteFamily::PrivacyClassify
            | RouteFamily::PrivacyRedact => return None,
        };
        let choices = match (family, self.n) {
            (RouteFamily::Chat | RouteFamily::Text, Limit::Usable(n)) => n,
            _ => 1,
        };
        Some(cap.saturating_mul(choices))
    }
}

/// What one token-count field of a body says.
#[derive(Clone, Copy)]
enum Limit {
    /// Not in the body, or null: the handler treats it as unset.
    Absent,
    /// A whole number of at least 1, saturated at `u32::MAX` (the handler forwards it as is).
    Usable(u32),
    /// Anything else (a float, a string, a number past `i64::MAX`, ...); the handler or the
    /// engine refuses it.
    Unusable,
}

impl<'de> Deserialize<'de> for Limit {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct LimitVisitor;
        impl<'de> Visitor<'de> for LimitVisitor {
            type Value = Limit;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_unit<E>(self) -> Result<Limit, E> {
                Ok(Limit::Absent)
            }

            fn visit_i64<E>(self, value: i64) -> Result<Limit, E> {
                Ok(if value >= 1 {
                    Limit::Usable(u32::try_from(value).unwrap_or(u32::MAX))
                } else {
                    Limit::Unusable
                })
            }

            fn visit_u64<E: de::Error>(self, value: u64) -> Result<Limit, E> {
                // A number past `i64::MAX` is not a whole number the handler reads.
                match i64::try_from(value) {
                    Ok(value) => self.visit_i64(value),
                    Err(_) => Ok(Limit::Unusable),
                }
            }

            fn visit_f64<E>(self, _: f64) -> Result<Limit, E> {
                Ok(Limit::Unusable)
            }

            fn visit_bool<E>(self, _: bool) -> Result<Limit, E> {
                Ok(Limit::Unusable)
            }

            fn visit_str<E>(self, _: &str) -> Result<Limit, E> {
                Ok(Limit::Unusable)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Limit, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(Limit::Unusable)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Limit, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(Limit::Unusable)
            }
        }
        deserializer.deserialize_any(LimitVisitor)
    }
}

/// Whether a `stream` field is JSON `true`; any other value (null included) is not.
struct StreamFlag(bool);

impl<'de> Deserialize<'de> for StreamFlag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FlagVisitor;
        impl<'de> Visitor<'de> for FlagVisitor {
            type Value = StreamFlag;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_bool<E>(self, value: bool) -> Result<StreamFlag, E> {
                Ok(StreamFlag(value))
            }

            fn visit_unit<E>(self) -> Result<StreamFlag, E> {
                Ok(StreamFlag(false))
            }

            fn visit_i64<E>(self, _: i64) -> Result<StreamFlag, E> {
                Ok(StreamFlag(false))
            }

            fn visit_u64<E>(self, _: u64) -> Result<StreamFlag, E> {
                Ok(StreamFlag(false))
            }

            fn visit_f64<E>(self, _: f64) -> Result<StreamFlag, E> {
                Ok(StreamFlag(false))
            }

            fn visit_str<E>(self, _: &str) -> Result<StreamFlag, E> {
                Ok(StreamFlag(false))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<StreamFlag, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(StreamFlag(false))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<StreamFlag, A::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(StreamFlag(false))
            }
        }
        deserializer.deserialize_any(FlagVisitor)
    }
}

/// The larger of the usable fields, or `None` when none is set or any set field is unusable.
fn largest_usable(fields: &[Limit]) -> Option<u32> {
    let mut cap = None;
    for field in fields {
        match field {
            Limit::Absent => {}
            Limit::Usable(next) => cap = cap.max(Some(*next)),
            Limit::Unusable => return None,
        }
    }
    cap
}

/// The first field that is set, as `Option::or` over the handler's fields would pick it.
fn first_set(fields: &[Limit]) -> Option<Limit> {
    fields
        .iter()
        .copied()
        .find(|limit| !matches!(limit, Limit::Absent))
}

/// Why a metered request cannot be admitted, and the refusal it gets instead. The reason is a
/// fixed label (`no_model`, `duplicate_model`, `malformed_body`, `malformed_form`).
#[derive(Debug, Clone)]
pub struct Unreadable {
    pub reason: &'static str,
    pub status: StatusCode,
    pub body: ErrorResponse,
}

impl Unreadable {
    fn new(reason: &'static str, message: String) -> Self {
        Self {
            reason,
            status: StatusCode::BAD_REQUEST,
            body: ErrorResponse::new(message, "invalid_request_error".to_string()),
        }
    }
}

/// Reads the admit inputs of a request on `family` from its buffered body, or the 400 the
/// request gets when its body names no single model: it is refused before admission and
/// never reaches a handler, so no handler can read a model admission did not see.
pub async fn read(
    family: RouteFamily,
    content_type: Option<&str>,
    body: &bytes::Bytes,
) -> Result<AdmitInput, Unreadable> {
    let input_bytes = body.len() as u64;
    let multipart = content_type.filter(|value| {
        value
            .trim_start()
            .to_ascii_lowercase()
            .starts_with("multipart/form-data")
    });
    let (model, max_tokens, input_tokens_est, stream, has_encrypted_request, documents) =
        match multipart {
            Some(content_type) => {
                let (model, prompt) = multipart_model(content_type, body).await?;
                // The prompt of an image edit is the form's only text the estimate counts.
                let est = match prompt {
                    Some(prompt) => services::inference_provider_pool::body_requirement(
                        &serde_json::json!({ "prompt": prompt }),
                    ),
                    None => services::inference_provider_pool::body_requirement(
                        &serde_json::Value::Null,
                    ),
                };
                (
                    model,
                    None,
                    Some(est),
                    false,
                    false,
                    RemoteDocuments::default(),
                )
            }
            None => {
                // The JSON extractor's own wording, in the envelope the routes give it. A
                // duplicate `model` key is a data error here too.
                // Only an object is read: a derived struct also accepts a JSON array and would
                // fill the fields by position.
                if body.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
                    return Err(Unreadable::new(
                    "malformed_body",
                    "Failed to deserialize the JSON body into the target type: expected a JSON object"
                        .to_string(),
                ));
                }
                let head: ModelHead = serde_json::from_slice(body).map_err(|error| {
                    let message = if error.is_data() {
                        format!("Failed to deserialize the JSON body into the target type: {error}")
                    } else {
                        format!("Failed to parse the request body as JSON: {error}")
                    };
                    Unreadable::new("malformed_body", message)
                })?;
                let max_tokens = head.output_cap(family);
                (
                    head.model,
                    max_tokens,
                    head.tokens,
                    head.stream,
                    head.has_encrypted_request,
                    head.documents,
                )
            }
        };
    Ok(AdmitInput {
        family,
        model,
        input_bytes,
        max_tokens,
        input_tokens_est,
        stream,
        has_encrypted_request,
        documents,
    })
}

/// The one `model` field of a multipart form, read with the extractor the upload handlers
/// use. Every field is read: a second `model` field refuses the request, because the
/// handlers keep the last one and admission must see the model that is served.
async fn multipart_model(
    content_type: &str,
    body: &bytes::Bytes,
) -> Result<(String, Option<String>), Unreadable> {
    let malformed = || Unreadable::new("malformed_form", "Invalid multipart request".to_string());
    let request = Request::builder()
        .header(axum::http::header::CONTENT_TYPE, content_type)
        .body(Body::from(body.clone()))
        .map_err(|_| malformed())?;
    // The extractor reads a 2 MiB limit unless the request carries a body-limit setting. The
    // body was already capped to the route's own limit when it was buffered, so the parse runs
    // under a layer that lifts the extractor's limit.
    let parse =
        tower::service_fn(
            |request: Request| async move { Multipart::from_request(request, &()).await },
        );
    let mut form = DefaultBodyLimit::disable()
        .layer(parse)
        .oneshot(request)
        .await
        .map_err(|_| malformed())?;
    let mut model = None;
    let mut prompt_text = None;
    loop {
        match form.next_field().await {
            Ok(Some(field)) if field.name() == Some("model") => {
                if model.is_some() {
                    return Err(Unreadable::new(
                        "duplicate_model",
                        "Duplicate field in multipart request: model".to_string(),
                    ));
                }
                model = Some(field.text().await.map_err(|_| malformed())?);
            }
            // The prompt of an image edit is the form's only text the estimate counts.
            Ok(Some(field)) if field.name() == Some("prompt") && field.file_name().is_none() => {
                prompt_text = Some(field.text().await.map_err(|_| malformed())?);
            }
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(_) => return Err(malformed()),
        }
    }
    let model = model
        .ok_or_else(|| Unreadable::new("no_model", "Missing required field: model".to_string()))?;
    Ok((model, prompt_text))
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
        assert!(!input.stream);
        let streamed = bytes::Bytes::from(r#"{"model":"org/m","stream":true}"#);
        let input = read(RouteFamily::Chat, Some("application/json"), &streamed)
            .await
            .unwrap();
        assert!(input.stream);
        let input = read(RouteFamily::Chat, Some("application/json"), &body)
            .await
            .unwrap();
        // The estimate counts the messages, not the model or the cap.
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            input.input_tokens_est,
            Some(services::inference_provider_pool::body_requirement(
                &serde_json::json!({"messages": value["messages"]})
            ))
        );
        assert!(input.input_tokens_est.unwrap() > 0);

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
        // An array with as many elements as the head has fields is not read by position.
        let array = format!(r#"["m"{}]"#, ",null".repeat(20));
        for malformed in [
            r#"{"messages":[]}"#,
            "not json",
            r#"{"model":7}"#,
            r#"{"model":"a","model":"b"}"#,
            array.as_str(),
        ] {
            let body = bytes::Bytes::from(malformed.to_owned());
            let refused = read(RouteFamily::Chat, None, &body).await.unwrap_err();
            assert_eq!(refused.reason, "malformed_body", "{malformed}");
            assert_eq!(refused.status, StatusCode::BAD_REQUEST);
            assert_eq!(refused.body.error.r#type, "invalid_request_error");
        }
    }

    /// The cap admission reserves against is the one the family's handler forwards, times the
    /// choices it asks for. A body that sets a field the handler does not read, or one the
    /// handler refuses, cannot choose the reservation; an unusable cap is never replaced by a
    /// smaller field, and when both caps are usable the larger one counts.
    #[tokio::test]
    async fn the_admitted_cap_is_the_cap_the_family_forwards() {
        use RouteFamily::*;
        let cases: [(RouteFamily, &str, Option<u32>); 23] = [
            // Chat: the larger of `max_completion_tokens` and `max_tokens`, as the request carries
            // both to the engine; `max_output_tokens` is no cap.
            (Chat, r#"{"model":"m","max_tokens":7}"#, Some(7)),
            (
                Chat,
                r#"{"model":"m","max_completion_tokens":5,"max_tokens":9}"#,
                Some(9),
            ),
            (
                Chat,
                r#"{"model":"m","max_tokens":5,"max_completion_tokens":9}"#,
                Some(9),
            ),
            (
                Chat,
                r#"{"model":"m","max_completion_tokens":null,"max_tokens":9}"#,
                Some(9),
            ),
            (Chat, r#"{"model":"m","max_output_tokens":1}"#, None),
            // Past `u32` the handler still forwards the value: the cap saturates, it does not
            // fall through to the smaller field.
            (
                Chat,
                r#"{"model":"m","max_completion_tokens":5000000000,"max_tokens":1}"#,
                Some(u32::MAX),
            ),
            (
                Chat,
                r#"{"model":"m","max_completion_tokens":-3,"max_tokens":1}"#,
                None,
            ),
            (
                Chat,
                r#"{"model":"m","max_completion_tokens":"9","max_tokens":1}"#,
                None,
            ),
            // Choices multiply the output, saturating.
            (Chat, r#"{"model":"m","max_tokens":100,"n":10}"#, Some(1000)),
            (
                Chat,
                r#"{"model":"m","max_tokens":4294967295,"n":2}"#,
                Some(u32::MAX),
            ),
            (Chat, r#"{"model":"m","max_tokens":100,"n":0}"#, Some(100)),
            (Chat, r#"{"model":"m","n":10}"#, None),
            // Text completions: `max_tokens`; a `max_completion_tokens` reaches the engine in
            // the body, so the larger of the two is what the output can be.
            (
                Text,
                r#"{"model":"m","max_completion_tokens":1,"max_tokens":100000}"#,
                Some(100_000),
            ),
            (
                Text,
                r#"{"model":"m","max_tokens":1,"max_completion_tokens":100000}"#,
                Some(100_000),
            ),
            (
                Text,
                r#"{"model":"m","max_tokens":8,"max_completion_tokens":true}"#,
                None,
            ),
            (Text, r#"{"model":"m","max_tokens":50,"n":3}"#, Some(150)),
            // Responses: `max_output_tokens` only, no choices.
            (
                Responses,
                r#"{"model":"m","max_tokens":1,"max_output_tokens":100000}"#,
                Some(100_000),
            ),
            (
                Responses,
                r#"{"model":"m","max_completion_tokens":1,"max_tokens":2,"n":9}"#,
                None,
            ),
            (Responses, r#"{"model":"m","max_output_tokens":2.5}"#, None),
            // Messages: `max_tokens` only.
            (
                Messages,
                r#"{"model":"m","max_completion_tokens":1,"max_tokens":300}"#,
                Some(300),
            ),
            // Routes with no output cap read none, whatever the body says.
            (Embeddings, r#"{"model":"m","max_tokens":5}"#, None),
            (Rerank, r#"{"model":"m","max_output_tokens":5,"n":4}"#, None),
            (
                ImageGeneration,
                r#"{"model":"m","max_tokens":5,"n":4}"#,
                None,
            ),
        ];
        for (family, body, expected) in cases {
            let body = bytes::Bytes::from(body);
            let input = read(family, None, &body).await.unwrap();
            assert_eq!(
                input.max_tokens,
                expected,
                "{family:?} {}",
                String::from_utf8_lossy(&body)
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

    /// Keys the head does not name are measured, not kept: the head holds the counted fields
    /// and nothing else, so a large unknown key costs nothing to keep.
    #[tokio::test]
    async fn unknown_top_level_keys_are_not_retained() {
        let small = r#"{"model":"m","messages":[{"role":"user","content":"hello"}]}"#;
        let big = format!(
            r#"{{"model":"m","junk":{{"a":[{}]}},"messages":[{{"role":"user","content":"hello"}}]}}"#,
            vec!["\"xxxxxxxxxxxxxxxx\""; 200_000].join(",")
        );
        let head: ModelHead = serde_json::from_str(&big).unwrap();
        // Every field of the head, named: a catch-all field (a flattened map or struct) would
        // be one more and fail this pattern.
        let ModelHead {
            model: _,
            max_completion_tokens: _,
            max_tokens: _,
            max_output_tokens: _,
            n: _,
            stream: _,
            tokens: _,
            documents: _,
            has_encrypted_request: _,
        } = head;
        let estimate = |body: String| async move {
            read(
                RouteFamily::Chat,
                Some("application/json"),
                &bytes::Bytes::from(body),
            )
            .await
            .unwrap()
            .input_tokens_est
            .unwrap()
        };
        // The unknown key counts by its size: 200 000 strings of 18 bytes and a comma each.
        assert!(estimate(big).await > estimate(small.to_string()).await + 1_000_000);
    }

    /// A short message next to a large field that is not recognised gives a large estimate.
    #[tokio::test]
    async fn a_large_unrecognised_field_raises_the_input_estimate() {
        let short = r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#;
        let large = format!(
            r#"{{"model":"m","output_config":{{"x":"{}"}},"messages":[{{"role":"user","content":"hi"}}]}}"#,
            "y".repeat(30_000)
        );
        let est = |body: &str| {
            let body = body.to_string();
            async move {
                read_json(RouteFamily::Chat, &body)
                    .await
                    .unwrap()
                    .input_tokens_est
            }
        };
        let (short, large) = (est(short).await.unwrap(), est(&large).await.unwrap());
        assert!(large >= short + 10_000, "{short} {large}");
        // The scalar head keys add nothing.
        let scalars = r#"{"model":"m","max_tokens":5,"stream":true,"messages":[{"role":"user","content":"hi"}],"n":1}"#;
        assert_eq!(est(scalars).await.unwrap(), short);
    }

    /// Every scalar head key `body_requirement` skips is read by the head, not measured.
    #[test]
    fn the_scalar_head_keys_are_not_measured_by_the_head() {
        for key in services::inference_provider_pool::HEAD_SCALAR_KEYS {
            let body = format!(r#"{{"model":"m","{key}":{}}}"#, "1".repeat(300));
            // `model` reads a string; the others read a number.
            let body = if key == "model" {
                format!(r#"{{"model":"{}"}}"#, "x".repeat(300))
            } else {
                body
            };
            let head: ModelHead = serde_json::from_str(&body).unwrap();
            assert_eq!(head.tokens, Some(requirement_of_nothing()), "{key}");
        }
    }

    /// An unrecognised field is read as the routes that skip unknown fields read it: a number
    /// out of range, a lone surrogate escape and nesting past 128 levels are accepted, and the
    /// field counts by its length.
    #[test]
    fn an_unrecognised_field_is_accepted_whatever_it_holds() {
        let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
        for value in ["1e999".to_string(), r#""\ud800""#.to_string(), deep.clone()] {
            let body = format!(r#"{{"model":"m","extra":{value}}}"#);
            let head: ModelHead = serde_json::from_slice(body.as_bytes())
                .unwrap_or_else(|e| panic!("{value:.20}: {e}"));
            assert!(
                head.tokens.unwrap() > requirement_of_nothing(),
                "{value:.20}"
            );
        }
    }

    fn requirement_of_nothing() -> u64 {
        services::inference_provider_pool::body_requirement(&serde_json::json!({}))
    }

    /// A file part above the extractor's own 2 MiB default is read: the body was capped to
    /// the route's limit before this parse.
    #[tokio::test]
    async fn a_multipart_upload_over_two_mib_is_read() {
        let boundary = "XBOUNDARYX";
        let mut raw = format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .into_bytes();
        raw.extend(std::iter::repeat_n(b'x', 3 * 1024 * 1024));
        raw.extend(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n\
                 org/whisper\r\n--{boundary}--\r\n"
            )
            .into_bytes(),
        );
        let body = bytes::Bytes::from(raw);
        let content_type = format!("multipart/form-data; boundary={boundary}");
        let input = read(RouteFamily::AudioTranscription, Some(&content_type), &body)
            .await
            .unwrap();
        assert_eq!(input.model, "org/whisper");
        assert_eq!(input.input_bytes, body.len() as u64);
    }

    fn form(fields: &[(&str, &str)]) -> (String, bytes::Bytes) {
        let boundary = "XBOUNDARYX";
        let mut body = String::new();
        for (name, value) in fields {
            body.push_str(&format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            ));
        }
        body.push_str(&format!("--{boundary}--\r\n"));
        (
            format!("multipart/form-data; boundary={boundary}"),
            bytes::Bytes::from(body),
        )
    }

    /// The upload handlers keep the last `model` field; admission must not see another one,
    /// so a form with two is refused before admission, whichever comes first.
    #[tokio::test]
    async fn a_form_with_two_model_fields_or_none_is_refused() {
        for family in [RouteFamily::AudioTranscription, RouteFamily::ImageEdit] {
            let (content_type, body) =
                form(&[("model", "cheap"), ("prompt", "p"), ("model", "costly")]);
            let refused = read(family, Some(&content_type), &body).await.unwrap_err();
            assert_eq!(refused.reason, "duplicate_model");
            assert_eq!(refused.status, StatusCode::BAD_REQUEST);

            let (content_type, body) = form(&[("prompt", "p")]);
            let refused = read(family, Some(&content_type), &body).await.unwrap_err();
            assert_eq!(refused.reason, "no_model");

            let refused = read(family, Some("multipart/form-data; boundary=Q"), &body)
                .await
                .unwrap_err();
            assert_eq!(refused.reason, "malformed_form");
        }
    }

    async fn read_json(family: RouteFamily, body: &str) -> Result<AdmitInput, Unreadable> {
        read(
            family,
            Some("application/json"),
            &bytes::Bytes::from(body.to_string()),
        )
        .await
    }

    /// Only a whole number of at least 1 that fits `i64` is a usable cap; null and an absent
    /// field are unset; anything else makes the cap unusable (not sent), and a field that
    /// would otherwise be the next in line does not take its place.
    #[tokio::test]
    async fn a_cap_is_usable_only_as_a_whole_number_of_at_least_one() {
        let cases: [(&str, Option<u32>); 16] = [
            ("5", Some(5)),
            ("1", Some(1)),
            ("9223372036854775807", Some(u32::MAX)),
            ("4294967296", Some(u32::MAX)),
            ("0", None),
            ("-3", None),
            ("3.0", None),
            ("3.5", None),
            ("1e2", None),
            ("\"5\"", None),
            ("true", None),
            ("[5]", None),
            ("{\"a\":5}", None),
            ("9223372036854775808", None),
            ("18446744073709551615", None),
            ("null", Some(1)),
        ];
        for (value, expected) in cases {
            // `null` is unset, so `max_tokens` (1) is the cap.
            let body = format!(r#"{{"model":"m","max_completion_tokens":{value},"max_tokens":1}}"#);
            let input = read_json(RouteFamily::Chat, &body).await.unwrap();
            assert_eq!(input.max_tokens, expected, "{value}");
        }
        // Absent fields: no cap.
        let input = read_json(RouteFamily::Chat, r#"{"model":"m"}"#)
            .await
            .unwrap();
        assert_eq!(input.max_tokens, None);
        // `n` multiplies on the routes that have choices, and only when it is usable.
        for (n, expected) in [
            ("3", Some(15)),
            ("0", Some(5)),
            ("2.0", Some(5)),
            ("null", Some(5)),
        ] {
            let body = format!(r#"{{"model":"m","max_tokens":5,"n":{n}}}"#);
            let input = read_json(RouteFamily::Text, &body).await.unwrap();
            assert_eq!(input.max_tokens, expected, "n={n}");
        }
        // The larger of the two completion caps bounds a text completion; an unusable one
        // sends none.
        let input = read_json(
            RouteFamily::Text,
            r#"{"model":"m","max_tokens":4,"max_completion_tokens":9}"#,
        )
        .await
        .unwrap();
        assert_eq!(input.max_tokens, Some(9));
        let input = read_json(
            RouteFamily::Text,
            r#"{"model":"m","max_tokens":4,"max_completion_tokens":"9"}"#,
        )
        .await
        .unwrap();
        assert_eq!(input.max_tokens, None);
        let input = read_json(
            RouteFamily::Responses,
            r#"{"model":"m","max_output_tokens":2.5}"#,
        )
        .await
        .unwrap();
        assert_eq!(input.max_tokens, None);
    }

    /// `stream` is true only for the JSON value `true`.
    #[tokio::test]
    async fn stream_is_true_only_for_json_true() {
        for (value, expected) in [
            ("true", true),
            ("false", false),
            ("null", false),
            ("1", false),
            ("\"true\"", false),
            ("[true]", false),
            ("{\"a\":true}", false),
        ] {
            let body = format!(r#"{{"model":"m","stream":{value}}}"#);
            let input = read_json(RouteFamily::Chat, &body).await.unwrap();
            assert_eq!(input.stream, expected, "{value}");
        }
    }

    /// A field named twice is a data error, whether the head reads it as a value (`model`,
    /// a cap, `stream`) or as counted content, and a body with no `model` is refused.
    #[tokio::test]
    async fn a_repeated_or_missing_field_is_a_malformed_body() {
        for body in [
            r#"{"model":"a","model":"b"}"#,
            r#"{"model":"a","max_tokens":1,"max_tokens":2}"#,
            r#"{"model":"a","max_completion_tokens":null,"max_completion_tokens":2}"#,
            r#"{"model":"a","max_output_tokens":1,"max_output_tokens":1}"#,
            r#"{"model":"a","n":1,"n":1}"#,
            r#"{"model":"a","stream":true,"stream":false}"#,
            r#"{"model":"a","messages":[],"messages":[]}"#,
            r#"{"model":"a","tools":null,"tools":[]}"#,
            r#"{"max_tokens":1}"#,
            r#"{"model":5}"#,
        ] {
            let refused = read_json(RouteFamily::Chat, body).await.unwrap_err();
            assert_eq!(refused.reason, "malformed_body", "{body}");
        }
        // Repeated keys the head does not read are skipped as before.
        let input = read_json(RouteFamily::Chat, r#"{"model":"a","extra":1,"extra":2}"#)
            .await
            .unwrap();
        assert_eq!(input.model, "a");
    }

    /// The estimate of a body read through the head is the one `body_requirement` gives the
    /// same body parsed.
    #[tokio::test]
    async fn the_head_counts_the_body_as_body_requirement_does() {
        let body = serde_json::json!({
            "model": "m", "max_tokens": 5, "stream": true,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "hello"}, {"type": "image_url", "image_url": {"url": "u"}},
                {"type": "zzz", "v": [1.50, 1e3]}]}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": "auto", "system": "be brief", "encrypted_request": null,
        });
        let input = read_json(RouteFamily::Chat, &body.to_string())
            .await
            .unwrap();
        assert_eq!(
            input.input_tokens_est,
            Some(services::inference_provider_pool::body_requirement(&body))
        );
        assert!(input.input_tokens_est.unwrap() > 0);
    }

    /// An E2EE v4 envelope (an `encrypted_request` and no messages) carries no input estimate;
    /// the body size and the output cap read as they do for any body.
    #[tokio::test]
    async fn an_encrypted_v4_envelope_has_no_input_estimate() {
        let envelope = serde_json::json!({"model": "m", "encrypted_request": "ab".repeat(500)});
        let raw = envelope.to_string();
        let input = read_json(RouteFamily::Chat, &raw).await.unwrap();
        assert_eq!(input.input_tokens_est, None);
        assert_eq!(input.input_bytes, raw.len() as u64);
        assert_eq!(input.max_tokens, None);

        let plain = read_json(
            RouteFamily::Chat,
            r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await
        .unwrap();
        assert!(plain.input_tokens_est.is_some());
    }
}
