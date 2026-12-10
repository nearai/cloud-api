//! Usage reports from trusted infrastructure (`POST /v1/internal/usage`): each accepted report
//! becomes one usage record on the usage topic, built from the report alone. Nothing is read
//! from a database or the platform, and nothing is priced here: the ledger prices the record
//! from its catalog.

use cloud_platform_events::registry::Product;
use uuid::Uuid;

use super::installed;
use super::record::{self, ExternalReport};
use crate::usage::{
    BillingIdentity, InferenceType, RecordUsageApiRequest, RecordUsageServiceRequest,
    UsageDiscount, EXTERNAL_USAGE_ID_NAMESPACE,
};

/// Why a report was not published.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReportError {
    /// The report is malformed: the sender must not retry it. The text names a field, never a
    /// value.
    Invalid(&'static str),
    /// The report is well formed but was not published: the sender should retry.
    Unavailable,
}

/// `provider_discount_bp` of a `discount_to_user` fraction, by the rules the usage service has
/// always applied (`UsageDiscount::from_fraction`): a multiple of 0.0001 in `[0, 1)`; `None`
/// for zero. A discount above `max_discount` (the operator's `INTERNAL_USAGE_MAX_DISCOUNT`,
/// compared in whole basis points) is refused, so a misconfigured reporter cannot have usage
/// booked far below list price: the ledger applies a reported discount as sent. Anything else
/// is invalid, never adjusted.
fn discount_bp(
    discount_to_user: Option<f64>,
    max_discount: f64,
) -> Result<Option<u16>, ReportError> {
    let Some(fraction) = discount_to_user else {
        return Ok(None);
    };
    let bp = UsageDiscount::from_fraction(fraction)
        .map(|discount| discount.map(|discount| discount.basis_points()))
        .map_err(|_| {
            ReportError::Invalid(
                "discount_to_user must be a number in [0, 1) and a multiple of 0.0001",
            )
        })?;
    // Floored, with a tolerance for float representation, so a ceiling like `0.2` accepts
    // exactly 0.2 and a ceiling between two basis points never admits the one above it.
    let ceiling_bp = (max_discount * 10_000.0 + 1e-6).floor();
    if bp.is_some_and(|bp| f64::from(bp) > ceiling_bp) {
        return Err(ReportError::Invalid(
            "discount_to_user exceeds the configured maximum",
        ));
    }
    Ok(bp)
}

fn require_id(id: &str) -> Result<(), ReportError> {
    if id.trim().is_empty() {
        return Err(ReportError::Invalid("id must be a non-empty string"));
    }
    Ok(())
}

fn require_positive(value: i32, what: &'static str) -> Result<i32, ReportError> {
    if value <= 0 {
        return Err(ReportError::Invalid(what));
    }
    Ok(value)
}

/// The report's id, product, model, kind and measurements, checked the way the usage service
/// checks them.
fn measured(
    usage: &RecordUsageApiRequest,
) -> Result<
    (
        &str,
        &str,
        Product,
        InferenceType,
        RecordUsageServiceRequest,
    ),
    ReportError,
> {
    let base = |inference_type| {
        RecordUsageServiceRequest::base(
            BillingIdentity {
                organization_id: Uuid::nil(),
                workspace_id: Uuid::nil(),
                api_key_id: Uuid::nil(),
                model_id: Uuid::nil(),
            },
            inference_type,
        )
    };
    let input_only = |model, id, input_tokens, kind| -> Result<_, ReportError> {
        require_id(id)?;
        let input_tokens = require_positive(input_tokens, "input_tokens must be positive")?;
        Ok((
            id,
            model,
            Product::Embedding,
            kind,
            RecordUsageServiceRequest {
                input_tokens,
                ..base(kind)
            },
        ))
    };
    let (id, model, product, kind, request) = match usage {
        RecordUsageApiRequest::ChatCompletion {
            model,
            input_tokens,
            output_tokens,
            cache_read_tokens,
            id,
            ..
        } => {
            require_id(id)?;
            let input = input_tokens.unwrap_or(0);
            let output = output_tokens.unwrap_or(0);
            let cache_read = cache_read_tokens.unwrap_or(0);
            if input < 0 || output < 0 || cache_read < 0 {
                return Err(ReportError::Invalid("token counts must be non-negative"));
            }
            if input == 0 && output == 0 {
                return Err(ReportError::Invalid(
                    "at least one of input_tokens or output_tokens must be positive",
                ));
            }
            if cache_read > input {
                return Err(ReportError::Invalid(
                    "cache_read_tokens must be less than or equal to input_tokens",
                ));
            }
            let kind = InferenceType::ChatCompletion;
            (
                id.as_str(),
                model.as_str(),
                Product::Chat,
                kind,
                RecordUsageServiceRequest {
                    input_tokens: input,
                    output_tokens: output,
                    cache_read_tokens: cache_read,
                    ..base(kind)
                },
            )
        }
        RecordUsageApiRequest::ImageGeneration {
            model,
            image_count,
            id,
            ..
        } => {
            require_id(id)?;
            let kind = InferenceType::ImageGeneration;
            (
                id.as_str(),
                model.as_str(),
                Product::Image,
                kind,
                RecordUsageServiceRequest {
                    image_count: Some(require_positive(
                        *image_count,
                        "image_count must be positive",
                    )?),
                    ..base(kind)
                },
            )
        }
        RecordUsageApiRequest::AudioTranscription {
            model,
            duration_seconds,
            id,
            ..
        } => {
            require_id(id)?;
            let kind = InferenceType::AudioTranscription;
            (
                id.as_str(),
                model.as_str(),
                Product::Audio,
                kind,
                RecordUsageServiceRequest {
                    // The record's audio meter reads the seconds from `input_tokens`.
                    input_tokens: require_positive(
                        *duration_seconds,
                        "duration_seconds must be positive",
                    )?,
                    ..base(kind)
                },
            )
        }
        RecordUsageApiRequest::Embedding {
            model,
            input_tokens,
            id,
            ..
        } => input_only(
            model.as_str(),
            id.as_str(),
            *input_tokens,
            InferenceType::Embedding,
        )?,
        RecordUsageApiRequest::Rerank {
            model,
            input_tokens,
            id,
            ..
        } => input_only(
            model.as_str(),
            id.as_str(),
            *input_tokens,
            InferenceType::Rerank,
        )?,
        RecordUsageApiRequest::Score {
            model,
            input_tokens,
            id,
            ..
        } => input_only(
            model.as_str(),
            id.as_str(),
            *input_tokens,
            InferenceType::Score,
        )?,
        RecordUsageApiRequest::PrivacyClassify {
            model,
            input_tokens,
            id,
            ..
        } => input_only(
            model.as_str(),
            id.as_str(),
            *input_tokens,
            InferenceType::PrivacyClassify,
        )?,
    };
    if model.trim().is_empty() {
        return Err(ReportError::Invalid("model must be a non-empty string"));
    }
    Ok((id, model, product, kind, request))
}

/// Publishes the one usage record of a report and returns its `request_id`,
/// `UUIDv5(EXTERNAL_USAGE_ID_NAMESPACE, usage id)`: a report sent again carries the same
/// `(org_id, request_id, attempt)`, which the ledger books once. `Ok` once the topic (or the
/// spill queue) accepted the record. The publish runs to the end of its own budget on a
/// tracked task, whatever the caller does meanwhile.
pub async fn publish_report(
    identity: BillingIdentity,
    discount_to_user: Option<f64>,
    max_discount: f64,
    usage: &RecordUsageApiRequest,
) -> Result<Uuid, ReportError> {
    let provider_discount_bp = discount_bp(discount_to_user, max_discount)?;
    let (id, model, product, _, service_request) = measured(usage)?;
    let request_id = Uuid::new_v5(&EXTERNAL_USAGE_ID_NAMESPACE, id.as_bytes());
    let report = ExternalReport {
        org_id: identity.organization_id,
        workspace_id: identity.workspace_id,
        api_key_id: identity.api_key_id,
        request_id,
        product,
        model_id: model.to_string(),
        meters: record::meters(&service_request),
        provider_discount_bp,
    };
    let router = installed().ok_or(ReportError::Unavailable)?;
    let built = match record::external_report_record(&router.producer, report) {
        Ok(built) => built,
        // A field outside the manifest (the model name's length or characters) is the
        // report's fault; anything else is ours.
        Err(record::BuildError::Manifest(_) | record::BuildError::TooLarge) => {
            return Err(ReportError::Invalid("report is outside the usage schema"));
        }
        Err(error) => {
            tracing::error!(
                %request_id,
                organization_id = %identity.organization_id,
                error_kind = error.kind(),
                "A usage report could not be built"
            );
            return Err(ReportError::Unavailable);
        }
    };
    let task = tokio::spawn(crate::detached::track({
        let router = router.clone();
        async move { router.publish_all(std::slice::from_ref(&built)).await }
    }));
    match task.await {
        Ok(Ok(())) => Ok(request_id),
        _ => Err(ReportError::Unavailable),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_discount_above_the_ceiling_is_refused() {
        assert_eq!(discount_bp(None, 0.0), Ok(None));
        assert_eq!(discount_bp(Some(0.0), 0.0), Ok(None));
        assert!(discount_bp(Some(0.0001), 0.0).is_err());
        assert_eq!(discount_bp(Some(0.2), 0.2), Ok(Some(2000)));
        assert!(discount_bp(Some(0.2001), 0.2).is_err());
        assert_eq!(discount_bp(Some(0.5), 0.5), Ok(Some(5000)));
        assert!(discount_bp(Some(0.6), 0.5).is_err());
        assert!(discount_bp(Some(1.0), 0.9999).is_err());
    }
}
