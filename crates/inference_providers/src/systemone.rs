//! TypeSafe-compatible System One protocol. Capability ("decisions") is
//! independent of whether the serving provider is external or attested.
use crate::CompletionError;
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

pub const OUTPUT_MODALITY: &str = "decisions";

/// Text or structured context accepted by the System One protocol.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(untagged)]
#[cfg_attr(feature = "openapi", schema(as = SystemOneContent))]
pub enum Content {
    Text(String),
    Object(serde_json::Map<String, serde_json::Value>),
    Array(Vec<serde_json::Value>),
}

/// A choice may be identified solely by its name, with a null description.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(transparent)]
#[cfg_attr(feature = "openapi", schema(as = SystemOneChoiceCriterion))]
pub struct ChoiceCriterion(pub Option<Content>);

#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: Content,
    /// Order affects inference, including the order of options within a choice.
    pub questions: IndexMap<String, Question>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<DecisionReasoning>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_mode: Option<DecisionLatency>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<IndexMap<String, DecisionTags>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sort: Option<IndexMap<String, DecisionSort>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<DecisionProvider>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assets: Option<BTreeMap<String, ImageAsset>>,
}

impl std::fmt::Debug for SystemOneRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SystemOneRequest")
            .field("question_count", &self.questions.len())
            .finish_non_exhaustive()
    }
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum DecisionReasoning {
    Off,
    Auto,
    On,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
pub enum DecisionLatency {
    Quality,
    Fast,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct DecisionTags {
    questions: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    instructions: Option<String>,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct DecisionSort {
    /// Name of a collection in state. Omit to sort the entire state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    items: Option<String>,
    instructions: String,
}

#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct DecisionProvider {
    options: BTreeMap<String, NullableDecisionOptions>,
}

/// Transparent wrapper so `utoipa` accepts nullable `provider.options` entries,
/// matching `ChoiceCriterion`.
#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(transparent)]
pub struct NullableDecisionOptions(Option<DecisionOptions>);

#[derive(Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
pub struct DecisionOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning: Option<DecisionReasoning>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    latency_mode: Option<DecisionLatency>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tags: Option<IndexMap<String, DecisionTags>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sort: Option<IndexMap<String, DecisionSort>>,
}

/// JSON image data keyed by reference; reference resolution belongs to the provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", schema(as = SystemOneImageAsset))]
pub struct ImageAsset {
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub asset_type: Option<ImageAssetType>,
    pub format: ImageFormat,
    pub data_base64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", schema(as = SystemOneImageAssetType))]
pub enum ImageAssetType {
    Image,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", schema(as = SystemOneImageFormat))]
pub enum ImageFormat {
    Png,
    Jpg,
    Jpeg,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
#[cfg_attr(feature = "openapi", schema(as = SystemOneQuestion))]
pub enum Question {
    Noul {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instructions: Option<Content>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        criteria: Option<NoulCriteria>,
    },
    Choice {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instructions: Option<Content>,
        criteria: IndexMap<String, ChoiceCriterion>,
    },
    Score {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        instructions: Option<Content>,
        criteria: Vec<Content>,
    },
    Box {
        instructions: Content,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "openapi", schema(as = SystemOneNoulCriteria))]
pub struct NoulCriteria {
    #[serde(rename = "true", default, skip_serializing_if = "Option::is_none")]
    pub yes: Option<Content>,
    #[serde(rename = "false", default, skip_serializing_if = "Option::is_none")]
    pub no: Option<Content>,
}

impl SystemOneRequest {
    /// Resolve typed options against the canonical model after alias resolution.
    /// Never pass routing controls or arbitrary provider settings downstream.
    pub fn prepare_for_inference(&mut self) -> Result<(), &'static str> {
        fn merge<T: PartialEq>(
            target: &mut Option<T>,
            incoming: Option<T>,
        ) -> Result<(), &'static str> {
            if let Some(value) = incoming {
                if target.as_ref().is_some_and(|old| old != &value) {
                    return Err("conflicting System One options");
                }
                *target = Some(value);
            }
            Ok(())
        }
        if let Some(provider) = self.provider.take() {
            let namespace = self.model.split_once('/').map(|(owner, _)| owner);
            for (name, NullableDecisionOptions(options)) in provider.options {
                if name != "near-ai" && namespace != Some(name.as_str()) {
                    return Err("expected provider.options for near-ai or the model namespace");
                }
                let Some(options) = options else {
                    continue;
                };
                merge(&mut self.reasoning, options.reasoning)?;
                merge(&mut self.latency_mode, options.latency_mode)?;
                merge(&mut self.tags, options.tags)?;
                merge(&mut self.sort, options.sort)?;
            }
        }
        self.validate()
    }

    /// Move any normalized top-level decision options under
    /// `provider.options.<scope>` for upstreams that ignore top-level options.
    pub(crate) fn scope_options_under_provider(&mut self, scope: &str) {
        if self.reasoning.is_none()
            && self.latency_mode.is_none()
            && self.tags.is_none()
            && self.sort.is_none()
        {
            return;
        }
        let scoped = DecisionOptions {
            reasoning: self.reasoning.take(),
            latency_mode: self.latency_mode.take(),
            tags: self.tags.take(),
            sort: self.sort.take(),
        };
        let mut options = BTreeMap::new();
        options.insert(scope.to_owned(), NullableDecisionOptions(Some(scoped)));
        self.provider = Some(DecisionProvider { options });
    }

    // Some providers accept a single criterion, a larger batch, or box
    // questions. Preserve those requests and offer local guidance only after a
    // validation refusal — and only when a single local cause stands out so we
    // do not point a caller at the wrong field.
    pub fn validation_hint(&self) -> Option<&'static str> {
        let mut hint: Option<&'static str> = None;
        let mut record = |candidate: &'static str| -> bool {
            match hint {
                None => {
                    hint = Some(candidate);
                    true
                }
                Some(prev) => prev == candidate,
            }
        };
        if self.questions.len() + self.sort.as_ref().map_or(0, IndexMap::len) > 64
            && !record("Try at most 64 questions and sorts in one request")
        {
            return None;
        }
        for question in self.questions.values() {
            match question {
                Question::Choice { criteria, .. } => {
                    if criteria.len() == 1 && !record("Try at least two choice options") {
                        return None;
                    }
                    if criteria.keys().any(|key| key.trim().is_empty())
                        && !record("Choice option names must not be empty")
                    {
                        return None;
                    }
                }
                Question::Score { criteria, .. } if criteria.len() == 1 => {
                    if !record("Try at least two score levels") {
                        return None;
                    }
                }
                Question::Box { .. } => {
                    if !record("This model may not support box questions") {
                        return None;
                    }
                }
                _ => {}
            }
        }
        if let Some(sorts) = &self.sort {
            if sorts.values().any(|spec| self.sort_has_empty_item(spec))
                && !record("Sort items must not be empty")
            {
                return None;
            }
        }
        hint
    }

    fn sort_has_empty_item(&self, spec: &DecisionSort) -> bool {
        use serde_json::Value;
        let is_empty = |value: &Value| match value {
            Value::Null => true,
            Value::String(s) => s.trim().is_empty(),
            _ => false,
        };
        match (&self.state, spec.items.as_deref()) {
            (Content::Array(a), None) => a.iter().any(is_empty),
            (Content::Object(o), None) => o.values().any(is_empty),
            (Content::Object(o), Some(key)) => match o.get(key) {
                Some(Value::Array(a)) => a.iter().any(is_empty),
                Some(Value::Object(o)) => o.values().any(is_empty),
                _ => false,
            },
            _ => false,
        }
    }

    fn sort_ids(&self, spec: &DecisionSort) -> Option<HashSet<std::borrow::Cow<'_, str>>> {
        use serde_json::Value;
        use std::borrow::Cow;
        let array_ids = |len: usize| {
            (2..=120)
                .contains(&len)
                .then(|| (0..len).map(|i| Cow::Owned(i.to_string())).collect())
        };
        let object = match (&self.state, spec.items.as_deref()) {
            (Content::Array(a), None) => return array_ids(a.len()),
            (Content::Object(o), None) => o,
            (Content::Object(o), Some(key)) => match o.get(key)? {
                Value::Array(a) => return array_ids(a.len()),
                Value::Object(o) => o,
                _ => return None,
            },
            _ => return None,
        };
        (2..=120).contains(&object.len()).then(|| {
            object
                .keys()
                .map(|key| Cow::Borrowed(key.as_str()))
                .collect()
        })
    }

    fn validate_options(&self) -> Result<(), &'static str> {
        if let Some(groups) = &self.tags {
            if groups.is_empty() {
                return Err("tags must contain at least one group");
            }
            let mut seen = HashSet::new();
            for group in groups.values() {
                if group.questions.is_empty()
                    || group.questions.iter().any(|key| {
                        !matches!(self.questions.get(key), Some(Question::Noul { .. }))
                            || !seen.insert(key)
                    })
                {
                    return Err("tags must refer to distinct noul questions");
                }
            }
        }
        if let Some(sorts) = &self.sort {
            if sorts.is_empty() || self.questions.len() + sorts.len() > 64 {
                return Err(
                    "sort requires at least one entry and at most 64 questions and sorts combined",
                );
            }
            for (key, spec) in sorts {
                if self.questions.contains_key(key) || spec.instructions.trim().is_empty() {
                    return Err("each sort requires a distinct name and nonempty instructions");
                }
                if self.sort_ids(spec).is_none() {
                    return Err("sort items must select an array or object with 2 to 120 entries");
                }
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.model.trim().is_empty() {
            return Err("model must not be empty");
        }
        if self.questions.is_empty() {
            return Err("questions must contain at least one question");
        }
        // Hosted Jev requires instructions and a shorter score scale, even
        // when the request used an alias. Keep these checks before dispatch.
        let jev = self.model.starts_with("typesafe/jev-");
        if jev
            && (self.reasoning.is_some()
                || self.latency_mode.is_some()
                || self.tags.is_some()
                || self.sort.is_some())
        {
            return Err("this model does not support decision options");
        }
        self.validate_options()?;
        for question in self.questions.values() {
            match question {
                Question::Noul {
                    instructions: None, ..
                }
                | Question::Score {
                    instructions: None, ..
                }
                | Question::Choice {
                    instructions: None, ..
                } if jev => {
                    return Err("this model requires instructions for every question");
                }
                Question::Score { criteria, .. } if jev && criteria.len() > 10 => {
                    return Err("this model supports at most 10 score levels");
                }
                Question::Noul {
                    instructions: None,
                    criteria,
                } if criteria
                    .as_ref()
                    .is_none_or(|c| c.yes.is_none() && c.no.is_none()) =>
                {
                    return Err("noul requires instructions or true/false criteria");
                }
                Question::Choice { criteria, .. } if !(1..=255).contains(&criteria.len()) => {
                    return Err("choice criteria must contain between 1 and 255 options");
                }
                // The published OpenAPI accepts one level; the prose guide
                // recommends two. Preserve the wire protocol's lower bound.
                Question::Score { criteria, .. } if !(1..=26).contains(&criteria.len()) => {
                    return Err("score criteria must contain between 1 and 26 levels");
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
pub struct SystemOneResponse {
    /// Optional upstream ID. Required by our self-hosted TEE signing contract.
    /// TypeSafe's hosted API omits it; the gateway exposes X-Generation-Id instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub model: String,
    pub answers: BTreeMap<String, Answer>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[serde(tag = "type", rename_all = "lowercase")]
#[cfg_attr(feature = "openapi", schema(as = SystemOneAnswer))]
pub enum Answer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
    },
    Score {
        score: f64,
        confidence: f64,
        probabilities: BTreeMap<String, f64>,
        legend: BTreeMap<String, Content>,
    },
    Sort {
        sorted: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
    },
    Box {
        #[serde(rename = "box")]
        bounds: BoxCoordinates,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = SystemOneBoxCoordinates))]
pub struct BoxCoordinates {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[cfg_attr(feature = "openapi", schema(as = SystemOneUsage))]
pub struct Usage {
    pub input_tokens: i32,
    pub output_tokens: i32,
}

/// Always return raw_bytes to clients: reserialization would invalidate the
/// provider signature and would discard future fields in the upstream response.
#[derive(Debug, Clone)]
pub struct SystemOneResponseWithBytes {
    pub response: SystemOneResponse,
    pub raw_bytes: Vec<u8>,
    /// Upstream generation ID: response body first, then X-Generation-Id.
    /// Kept separately so a header-only ID does not change the response body.
    pub decision_id: Option<String>,
}

impl SystemOneResponseWithBytes {
    /// The self-hosted TEE contract uses the response body's ID for signature lookup.
    pub fn provider_decision_id(&self) -> Result<&str, CompletionError> {
        self.response.id.as_deref().ok_or_else(|| {
            CompletionError::InvalidResponse(
                "TEE System One response requires a body id for signature lookup".into(),
            )
        })
    }

    pub fn parse(raw_bytes: Vec<u8>, request: &SystemOneRequest) -> Result<Self, CompletionError> {
        let invalid = || CompletionError::InvalidResponse("Invalid System One response".into());
        let response: SystemOneResponse =
            serde_json::from_slice(&raw_bytes).map_err(|_| invalid())?;
        let usage = &response.usage;
        if response.model.trim().is_empty()
            || usage.input_tokens < 0
            || usage.output_tokens < 0
            || usage
                .input_tokens
                .checked_add(usage.output_tokens)
                .is_none()
            || response.answers.len()
                != request.questions.len() + request.sort.as_ref().map_or(0, IndexMap::len)
        {
            return Err(invalid());
        }
        let probability = |n: &f64| n.is_finite() && (0.0..=1.0).contains(n);
        for (key, question) in &request.questions {
            let valid = match (question, response.answers.get(key)) {
                (Question::Noul { .. }, Some(Answer::Noul { noul })) => probability(noul),
                (
                    Question::Choice { criteria, .. },
                    Some(Answer::Choice {
                        choice,
                        confidence,
                        probabilities,
                    }),
                ) => {
                    criteria.contains_key(choice)
                        && criteria.len() == probabilities.len()
                        && criteria.keys().all(|key| probabilities.contains_key(key))
                        && probability(confidence)
                        && probabilities.values().all(probability)
                }
                (
                    Question::Score { criteria, .. },
                    Some(Answer::Score {
                        score,
                        confidence,
                        probabilities,
                        legend,
                    }),
                ) => {
                    score.is_finite()
                        && *score >= 0.0
                        && *score <= criteria.len().saturating_sub(1) as f64
                        && probability(confidence)
                        && probabilities.len() == criteria.len()
                        && legend.len() == criteria.len()
                        && (0..criteria.len()).all(|i| {
                            let key = i.to_string();
                            legend.contains_key(&key)
                                && probabilities.get(&key).is_some_and(probability)
                        })
                }
                (Question::Box { .. }, Some(Answer::Box { bounds, confidence })) => {
                    // OpenRouter specifies numeric edges and optional confidence,
                    // without coordinate bounds or ordering constraints.
                    [bounds.top, bounds.bottom, bounds.left, bounds.right]
                        .into_iter()
                        .all(f64::is_finite)
                        && confidence.is_none_or(f64::is_finite)
                }
                _ => false,
            };
            if !valid {
                return Err(invalid());
            }
        }
        if let Some(sorts) = &request.sort {
            for (name, spec) in sorts {
                let Some(Answer::Sort { sorted, confidence }) = response.answers.get(name) else {
                    return Err(invalid());
                };
                let mut expected = request.sort_ids(spec).ok_or_else(invalid)?;
                if sorted.len() != expected.len()
                    || !sorted.iter().all(|id| expected.remove(id.as_str()))
                    || !confidence.as_ref().is_none_or(probability)
                {
                    return Err(invalid());
                }
            }
        }
        let decision_id = response.id.as_deref().map(parse_decision_id).transpose()?;
        Ok(Self {
            response,
            raw_bytes,
            decision_id,
        })
    }
}

/// Treat IDs as opaque strings, subject to response-header and storage limits.
fn parse_decision_id(id: &str) -> Result<String, CompletionError> {
    if id.is_empty() || id.len() > 255 || http::HeaderValue::from_str(id).is_err() {
        return Err(CompletionError::InvalidResponse(
            "Invalid System One generation id".into(),
        ));
    }
    Ok(id.to_owned())
}

/// Shared HTTP response handling for the TypeSafe and self-hosted transports.
pub(crate) async fn read_response(
    mut response: reqwest::Response,
    request: &SystemOneRequest,
    is_external: bool,
) -> Result<SystemOneResponseWithBytes, CompletionError> {
    if !response.status().is_success() {
        return Err(CompletionError::HttpError {
            status_code: response.status().as_u16(),
            // Do not retain upstream error bodies: validation errors can echo state.
            message: "System One provider rejected the request".into(),
            is_external,
        });
    }
    let generation_id = response.headers().get("x-generation-id").cloned();
    let mut raw_bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|_| {
        CompletionError::InvalidResponse("Failed to read System One response".into())
    })? {
        if raw_bytes.len() + chunk.len() > 8 * 1024 * 1024 {
            return Err(CompletionError::InvalidResponse(
                "System One response is too large".into(),
            ));
        }
        raw_bytes.extend_from_slice(&chunk);
    }
    let mut parsed = SystemOneResponseWithBytes::parse(raw_bytes, request)?;
    if parsed.decision_id.is_none() {
        if let Some(generation_id) = generation_id {
            let id = generation_id.to_str().map_err(|_| {
                CompletionError::InvalidResponse("Invalid System One generation id".into())
            })?;
            parsed.decision_id = Some(parse_decision_id(id)?);
        }
    }
    Ok(parsed)
}

pub(crate) fn transport_error(error: reqwest::Error, timeout_seconds: u64) -> CompletionError {
    if error.is_connect() {
        CompletionError::CompletionError("System One connection error".into())
    } else if error.is_timeout() {
        CompletionError::Timeout {
            operation: "systemone".into(),
            timeout_seconds,
        }
    } else {
        // Once connected, a send/read failure may follow completed inference.
        // Keep it terminal instead of retrying an ambiguous paid operation.
        CompletionError::InvalidResponse("System One transport failed after connecting".into())
    }
}

#[cfg(test)]
mod tests;
