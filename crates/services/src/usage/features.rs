//! Content-free request counts, and the public error type of a refused request.
use super::{InferenceType, UsageError};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Counts computed locally where the request is already visible. They carry no content.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UsageFeatures {
    pub inference_type: InferenceType,
    pub text_bytes: u64,
    pub token_ids: u64,
    pub images: u64,
    pub audio: u64,
    pub video: u64,
    pub unknown_media: u64,
    pub batch_items: u64,
    pub choices: u64,
    pub executions: u64,
    pub requested_output_tokens: Option<u64>,
    pub model_output_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<String>,
    pub media_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_duration_seconds: Option<u64>,
    pub requested_images: u64,
    pub questions: u64,
}

impl UsageFeatures {
    /// Walk borrowed chat content so estimation does not duplicate inline media payloads.
    pub fn from_chat(
        params: &inference_providers::ChatCompletionParams,
    ) -> Result<Self, UsageError> {
        let mut features = Self::from_json(
            InferenceType::ChatCompletion,
            &serde_json::json!({
                "n": params.n, "max_tokens":params.max_tokens, "service_tier":params.service_tier,
                "max_completion_tokens":params.max_completion_tokens,
                "best_of":params.extra.get("best_of"), "max_output_tokens":params.extra.get("max_output_tokens"),
            }),
        )?;
        if params.messages.is_empty() {
            if let Some(enc_hex) = params
                .extra
                .get("encrypted_request")
                .and_then(Value::as_str)
            {
                let approx_bytes = (enc_hex.len() / 2).saturating_sub(128) as u64;
                features.text_bytes = features
                    .text_bytes
                    .checked_add(approx_bytes)
                    .ok_or_else(overflow)?;
            }
        }
        for message in &params.messages {
            if let Some(content) = &message.content {
                features.count(content, true)?;
            }
            features.count(
                &serde_json::to_value(&message.role).map_err(|_| overflow())?,
                false,
            )?;
            for text in [
                &message.name,
                &message.tool_call_id,
                &message.reasoning_content,
            ]
            .into_iter()
            .flatten()
            {
                features.text_bytes = features
                    .text_bytes
                    .checked_add(text.len() as u64)
                    .ok_or_else(overflow)?;
            }
            // Tool-call arguments are text; their protocol wrapper is small and has no media.
            if let Some(calls) = &message.tool_calls {
                features.count(&serde_json::to_value(calls).map_err(|_| overflow())?, false)?;
            }
        }
        for name in [
            "prompt",
            "input",
            "instructions",
            "system",
            "state",
            "questions",
            "assets",
        ] {
            if let Some(value) = params.extra.get(name) {
                features.count(
                    value,
                    matches!(name, "input" | "prompt" | "system" | "assets"),
                )?;
            }
        }
        if let Some(items) = params.extra.get("prompt").and_then(Value::as_array) {
            if !items.iter().all(Value::is_number) {
                features.batch_items = items.len().max(1) as u64;
            }
        }
        features.questions = match params.extra.get("questions") {
            Some(Value::Array(items)) => items.len().max(1) as u64,
            Some(Value::Object(items)) => items.len().max(1) as u64,
            _ => 1,
        };
        if let Some(tools) = &params.tools {
            features.count_schema(tools)?;
        }
        if let Some(choice) = &params.tool_choice {
            features.count_schema(choice)?;
        }
        for value in [
            params.extra.get("functions"),
            params.extra.get("response_format"),
            params.extra.get("text").and_then(|v| v.get("format")),
        ]
        .into_iter()
        .flatten()
        {
            features.count_schema(value)?;
        }
        Ok(features)
    }

    fn count_schema(&mut self, value: &impl Serialize) -> Result<(), UsageError> {
        struct Size(u64);
        impl std::io::Write for Size {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0 = self
                    .0
                    .checked_add(bytes.len() as u64)
                    .ok_or_else(|| std::io::Error::other("schema too large"))?;
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut size = Size(0);
        serde_json::to_writer(&mut size, value).map_err(|_| overflow())?;
        self.text_bytes = self.text_bytes.checked_add(size.0).ok_or_else(overflow)?;
        Ok(())
    }
    pub fn from_json(kind: InferenceType, body: &Value) -> Result<Self, UsageError> {
        let number = |name: &str, allow_zero: bool| -> Result<Option<u64>, UsageError> {
            body.get(name)
                .filter(|v| !v.is_null())
                .map(|v| {
                    v.as_u64().filter(|n| allow_zero || *n > 0).ok_or_else(|| {
                        UsageError::ValidationError(
                            "invalid generation count or output limit".into(),
                        )
                    })
                })
                .transpose()
        };
        let mut features = Self {
            inference_type: kind,
            text_bytes: 0,
            token_ids: 0,
            images: 0,
            audio: 0,
            video: 0,
            unknown_media: 0,
            batch_items: 1,
            choices: number("n", false)?
                .unwrap_or(1)
                .max(number("best_of", false)?.unwrap_or(1)),
            executions: 1,
            requested_output_tokens: number("max_completion_tokens", true)?
                .or(number("max_output_tokens", true)?)
                .or(number("max_tokens", true)?),
            model_output_tokens: None,
            service_tier: body.get("service_tier").and_then(Value::as_str).map(
                |value| match value {
                    "default" | "auto" | "priority" | "fast" | "flex" => value.to_owned(),
                    _ => "unknown".into(),
                },
            ),
            media_bytes: 0,
            audio_duration_seconds: None,
            requested_images: number("n", false)?.unwrap_or(1),
            questions: 0,
        };
        for name in [
            "messages",
            "prompt",
            "input",
            "instructions",
            "system",
            "state",
            "questions",
            "assets",
        ] {
            if let Some(value) = body.get(name) {
                features.count(
                    value,
                    matches!(name, "input" | "prompt" | "system" | "assets"),
                )?;
            }
        }
        // Schemas are part of the model input. Count their serialized keys and values;
        // the media walker intentionally skips fields such as `data`, `id`, and URLs.
        for value in [
            body.get("tools"),
            body.get("functions"),
            body.get("tool_choice"),
            body.get("response_format"),
            body.pointer("/text/format"),
        ]
        .into_iter()
        .flatten()
        {
            features.count_schema(value)?;
        }
        if let Some(items) = body.get("prompt").and_then(Value::as_array) {
            if !items.iter().all(Value::is_number) {
                features.batch_items = items.len().max(1) as u64;
            }
        }
        features.questions = match body.get("questions") {
            Some(Value::Array(items)) => items.len().max(1) as u64,
            Some(Value::Object(items)) => items.len().max(1) as u64,
            _ => 1,
        };
        Ok(features)
    }

    pub fn with_model_output(mut self, limit: Option<i32>) -> Self {
        self.model_output_tokens = limit.filter(|n| *n > 0).map(|n| n as u64);
        self
    }

    fn count(&mut self, value: &Value, content_part: bool) -> Result<(), UsageError> {
        let add = |target: &mut u64, n: u64| -> Result<(), UsageError> {
            *target = target.checked_add(n).ok_or_else(overflow)?;
            Ok(())
        };
        match value {
            Value::String(text) => add(&mut self.text_bytes, text.len() as u64)?,
            Value::Array(items) if !items.is_empty() && items.iter().all(Value::is_number) => {
                add(&mut self.token_ids, items.len() as u64)?
            }
            Value::Array(items) => {
                for item in items {
                    self.count(item, content_part)?;
                }
            }
            Value::Object(fields) => {
                let kind = fields.get("type").and_then(Value::as_str).unwrap_or("");
                let media = match if content_part { kind } else { "" } {
                    "image" | "image_url" | "input_image" => Some(&mut self.images),
                    "audio" | "input_audio" | "audio_url" => Some(&mut self.audio),
                    "video" | "video_url" | "input_video" => Some(&mut self.video),
                    "file" | "input_file" | "document" => Some(&mut self.unknown_media),
                    _ => None,
                };
                if let Some(count) = media {
                    add(count, 1)?;
                } else {
                    for (name, item) in fields {
                        if item.is_null() {
                            continue;
                        }
                        match name.as_str() {
                            "image_url" | "input_image" | "image"
                                if content_part && kind.is_empty() =>
                            {
                                add(&mut self.images, 1)?
                            }
                            "audio_url" | "input_audio" | "audio"
                                if content_part && kind.is_empty() =>
                            {
                                add(&mut self.audio, 1)?
                            }
                            "video_url" | "input_video" | "video"
                                if content_part && kind.is_empty() =>
                            {
                                add(&mut self.video, 1)?
                            }
                            "file_id" | "file_url" | "file_data" | "url" | "data" | "b64_json"
                                if content_part && kind.is_empty() =>
                            {
                                add(&mut self.unknown_media, 1)?
                            }
                            "input" | "arguments" | "citations" | "results" => {
                                // Tool payloads and citations are model input even when they contain media-shaped JSON.
                                self.count_schema(item)?;
                            }
                            "id" => {}
                            _ => self.count(item, matches!(name.as_str(), "content" | "output"))?,
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn overflow() -> UsageError {
    UsageError::CostCalculationOverflow("usage count overflow".into())
}

pub fn admission_error_type(status: u16, message: &str) -> &'static str {
    match status {
        400 => "invalid_request_error",
        402 if message.starts_with("Limit exceeded: API key spend limit exceeded.") => {
            "api_key_limit_exceeded"
        }
        402 => "insufficient_credits",
        403 => "permission_error",
        429 => "rate_limit_exceeded",
        _ => "service_overloaded",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_contract_fixtures_and_borrowed_chat_features_match() {
        let cases: Vec<Value> = serde_json::from_str(include_str!("features.json")).unwrap();
        for case in cases {
            let features =
                UsageFeatures::from_json(InferenceType::ChatCompletion, &case["body"]).unwrap();
            assert_eq!(
                serde_json::to_value(features).unwrap(),
                case["expected"],
                "{}",
                case["name"]
            );
            if case["body"].get("messages").is_some() {
                let mut body = case["body"].clone();
                body["model"] = json!("test");
                let params: inference_providers::ChatCompletionParams =
                    serde_json::from_value(body).unwrap();
                let serialized = serde_json::to_value(&params).unwrap();
                let expected =
                    UsageFeatures::from_json(InferenceType::ChatCompletion, &serialized).unwrap();
                assert_eq!(
                    serde_json::to_value(UsageFeatures::from_chat(&params).unwrap()).unwrap(),
                    serde_json::to_value(expected).unwrap()
                );
            }
        }
    }
    use serde_json::json;

    #[test]
    fn schema_keys_and_media_named_properties_count_as_model_input() {
        use serde_json::json;
        // Large keys and "data"/"id" properties used to be omitted by the media walker.
        let schema = json!({"type": "object", "properties": {
            "data": {"const": "x".repeat(120_000)},
            "id": {"enum": ["y".repeat(60_000)]},
            "z".repeat(10_000): {"type": "number"}
        }});
        for body in [
            json!({"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}),
            json!({"text": {"format": {"type": "json_schema", "schema": schema}}}),
            json!({"tools": [{"type": "function", "function": {"parameters": schema}}]}),
            json!({"tools": [{"name": "test", "input_schema": schema}]}),
            json!({"functions": [{"parameters": schema}]}),
        ] {
            let original = body.clone();
            let features = UsageFeatures::from_json(InferenceType::ChatCompletion, &body).unwrap();
            assert!(features.text_bytes >= 190_000);
            assert_eq!((features.images, features.unknown_media), (0, 0));
            assert_eq!(body, original, "estimation must not alter inference");
        }
    }
}
