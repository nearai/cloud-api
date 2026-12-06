//! The version 2 usage message for one usage record: every input the database write
//! prices from, and nothing else. Provider text never appears.

use cloud_platform_events as ev;
use jiff::Timestamp;
use uuid::Uuid;

use crate::usage::{
    CacheWriteBilling, InferenceType, ProviderAttribution, RecordUsageServiceRequest,
    ServedProviderTier, ServedProviderType, StopReason, TextServiceTier,
};

/// Longest upstream request id stored with a row, as in the database write.
const PROVIDER_REQUEST_ID_MAX_CHARS: usize = 255;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildError {
    Encode,
}

fn truncate_id(id: &str) -> String {
    match id.char_indices().nth(PROVIDER_REQUEST_ID_MAX_CHARS) {
        Some((end, _)) => id[..end].to_string(),
        None => id.to_string(),
    }
}

fn inference_type(kind: InferenceType) -> ev::InferenceType {
    match kind {
        InferenceType::ChatCompletion => ev::InferenceType::ChatCompletion,
        InferenceType::ChatCompletionStream => ev::InferenceType::ChatCompletionStream,
        InferenceType::ImageGeneration => ev::InferenceType::ImageGeneration,
        InferenceType::ImageEdit => ev::InferenceType::ImageEdit,
        InferenceType::AudioTranscription => ev::InferenceType::AudioTranscription,
        InferenceType::Rerank => ev::InferenceType::Rerank,
        InferenceType::Score => ev::InferenceType::Score,
        InferenceType::Embedding => ev::InferenceType::Embedding,
        InferenceType::PrivacyClassify => ev::InferenceType::PrivacyClassify,
        InferenceType::Decisions => ev::InferenceType::Decisions,
    }
}

fn attribution(value: ProviderAttribution) -> ev::ProviderAttribution {
    ev::ProviderAttribution {
        served_provider_tier: value.served_provider_tier.map(|tier| match tier {
            ServedProviderTier::Near => ev::ServedProviderTier::Near,
            ServedProviderTier::Attested3p => ev::ServedProviderTier::Attested3p,
            ServedProviderTier::NonAttested => ev::ServedProviderTier::NonAttested,
        }),
        served_provider_type: value.served_provider_type.map(|kind| match kind {
            ServedProviderType::Vllm => ev::ServedProviderType::Vllm,
            ServedProviderType::External => ev::ServedProviderType::External,
            ServedProviderType::Chutes => ev::ServedProviderType::Chutes,
            ServedProviderType::Tinfoil => ev::ServedProviderType::Tinfoil,
        }),
        served_via_fallback: value.served_via_fallback,
    }
}

fn requested_tier(tier: TextServiceTier) -> ev::RequestedServiceTier {
    match tier {
        TextServiceTier::Default => ev::RequestedServiceTier::Default,
        TextServiceTier::Flex => ev::RequestedServiceTier::Flex,
        TextServiceTier::Priority => ev::RequestedServiceTier::Priority,
    }
}

/// The tier the provider reported, reduced the way pricing reads it: `fast` is
/// `priority`, and anything unrecognised is `unknown`.
fn provider_tier(value: &str) -> ev::ProviderServiceTier {
    match value {
        "default" => ev::ProviderServiceTier::Default,
        "flex" => ev::ProviderServiceTier::Flex,
        "fast" | "priority" => ev::ProviderServiceTier::Priority,
        _ => ev::ProviderServiceTier::Unknown,
    }
}

fn stop_reason(reason: &StopReason) -> ev::StopReason {
    match reason {
        StopReason::Completed => ev::StopReason::Completed,
        StopReason::Incomplete => ev::StopReason::Incomplete,
        StopReason::Length => ev::StopReason::Length,
        StopReason::ContentFilter => ev::StopReason::ContentFilter,
        StopReason::ClientDisconnect => ev::StopReason::ClientDisconnect,
        StopReason::ProviderError => ev::StopReason::ProviderError,
        StopReason::Timeout => ev::StopReason::Timeout,
        StopReason::ToolCalls => ev::StopReason::ToolCalls,
        StopReason::Stop => ev::StopReason::Stop,
        StopReason::RateLimited => ev::StopReason::RateLimited,
        StopReason::Other(_) => ev::StopReason::Other,
    }
}

/// The message for `request`, billed against `model_name`, ready to send.
pub fn build_envelope(
    request: &RecordUsageServiceRequest,
    model_name: &str,
    inference_id: Uuid,
    emitted_at: Timestamp,
    signatures: Vec<ev::ChatSignatureV2>,
) -> Result<String, BuildError> {
    let kind = inference_type(request.inference_type);
    let model = model_name.to_string();
    let id = request.provider_request_id.as_deref().map(truncate_id);
    let provider_attribution = attribution(request.provider_attribution);
    let usage = match request.inference_type {
        InferenceType::ChatCompletion | InferenceType::ChatCompletionStream => {
            ev::RecordUsageApiRequestV2::ChatCompletion {
                model,
                input_tokens: Some(request.input_tokens),
                output_tokens: Some(request.output_tokens),
                cache_read_tokens: Some(request.cache_read_tokens),
                cache_write: request.cache_write.map(
                    |CacheWriteBilling {
                         tokens,
                         cost_per_token,
                     }| ev::CacheWrite {
                        tokens,
                        cost_per_token_nano: cost_per_token,
                    },
                ),
                profiled_cache_write_tokens: (request.profiled_cache_write_tokens > 0)
                    .then_some(request.profiled_cache_write_tokens),
                requested_service_tier: request.requested_service_tier.map(requested_tier),
                provider_service_tier: request.provider_service_tier.as_deref().map(provider_tier),
                stop_reason: request.stop_reason.as_ref().map(stop_reason),
                ttft_ms: request.ttft_ms,
                avg_itl_ms: request.avg_itl_ms,
                id,
                provider_attribution,
            }
        }
        InferenceType::ImageGeneration | InferenceType::ImageEdit => {
            ev::RecordUsageApiRequestV2::ImageGeneration {
                model,
                image_count: request.image_count.unwrap_or(0),
                id,
                provider_attribution,
            }
        }
        InferenceType::AudioTranscription => ev::RecordUsageApiRequestV2::AudioTranscription {
            model,
            duration_seconds: request.input_tokens,
            id,
            provider_attribution,
        },
        InferenceType::Embedding => ev::RecordUsageApiRequestV2::Embedding {
            model,
            input_tokens: request.input_tokens,
            id,
            provider_attribution,
        },
        InferenceType::Rerank => ev::RecordUsageApiRequestV2::Rerank {
            model,
            input_tokens: request.input_tokens,
            id,
            provider_attribution,
        },
        InferenceType::Score => ev::RecordUsageApiRequestV2::Score {
            model,
            input_tokens: request.input_tokens,
            id,
            provider_attribution,
        },
        InferenceType::PrivacyClassify => ev::RecordUsageApiRequestV2::PrivacyClassify {
            model,
            input_tokens: request.input_tokens,
            id,
            provider_attribution,
        },
        InferenceType::Decisions => ev::RecordUsageApiRequestV2::Decisions {
            model,
            input_tokens: request.input_tokens,
            output_tokens: request.output_tokens,
            stop_reason: request.stop_reason.as_ref().map(stop_reason),
            id,
            provider_attribution,
        },
    };
    ev::UsageEnvelopeV2 {
        v: ev::CURRENT_USAGE_VERSION,
        producer: ev::Producer::CloudApi,
        emitted_at,
        usage: ev::InternalUsageReportV2 {
            organization_id: request.organization_id.to_string(),
            workspace_id: request.workspace_id.to_string(),
            api_key_id: request.api_key_id.to_string(),
            inference_id: inference_id.hyphenated().to_string(),
            model_id: request.model_id.hyphenated().to_string(),
            inference_type: kind,
            discount_to_user: None,
            signatures: (!signatures.is_empty()).then_some(signatures),
            usage,
        },
        signatures_dropped: 0,
    }
    .try_to_json()
    .map_err(|_| BuildError::Encode)
}
