//! Records one usage record: published to the usage queue under its minted id. Without an
//! installed queue (tests) it is written through the usage service.

use jiff::Timestamp;
use uuid::Uuid;

use super::{build_envelope, installed, METRIC_PUBLISHED, METRIC_PUBLISH_EXHAUSTED};
use crate::usage::{RecordUsageServiceRequest, UsageError, UsageServiceTrait};

/// How one record is written, fixed before its first attempt. A route that retries a
/// record executes the same plan each time, so every attempt sends identical bytes.
pub enum Plan {
    /// The usage service write, for a process with no queue installed (tests).
    Db(Box<RecordUsageServiceRequest>),
    /// One message, built once.
    Publish {
        body: String,
        inference_id: Uuid,
        organization_id: Uuid,
    },
}

/// Decides how `request` is written. `minted` is the id [`super::mint`] returned for it;
/// `model_name` is the canonical name of the model the route resolved.
/// With a queue installed the record is published under that id, and a record without one
/// fails; the usage service write exists only for a process with no queue installed
/// (tests).
pub async fn plan(
    mut request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
    model_name: &str,
) -> Result<Plan, UsageError> {
    let Some(router) = installed() else {
        if minted.is_some() {
            request.inference_id = minted;
        }
        return Ok(Plan::Db(Box::new(request)));
    };
    let Some(inference_id) = minted else {
        tracing::error!(
            organization_id = %request.organization_id,
            error_kind = "usage_not_minted",
            "Usage record has no inference id"
        );
        return Err(UsageError::InternalError(
            "Usage record has no inference id".to_string(),
        ));
    };
    request.inference_id = Some(inference_id);
    // A hold, a reporter discount or a stored response is never set on these paths; if one
    // is, the record fails rather than being written somewhere else.
    if request.budget_id.is_some() || request.discount.is_some() || request.response_id.is_some() {
        return Err(UsageError::InternalError(
            "Usage record carries unsupported state".to_string(),
        ));
    }
    // The signatures of this chat, if any are waiting, ride in the same message.
    let signatures = match request.provider_request_id.as_deref() {
        Some(chat_id) => super::wire_signatures(&router, request.organization_id, chat_id),
        None => Vec::new(),
    };
    let body = build_envelope(
        &request,
        model_name,
        inference_id,
        Timestamp::now(),
        signatures,
    )
    .map_err(|_| UsageError::InternalError("Failed to encode usage message".into()))?;
    Ok(Plan::Publish {
        body,
        inference_id,
        organization_id: request.organization_id,
    })
}

/// Carries out `plan` once. `attempts_cap` bounds the sends for routes that retry the
/// whole record themselves and so must keep their total within their existing bound.
pub async fn execute(
    usage: &dyn UsageServiceTrait,
    plan: &Plan,
    attempts_cap: Option<u32>,
) -> Result<(), UsageError> {
    match plan {
        Plan::Db(request) => usage.record_usage((**request).clone()).await.map(|_| ()),
        Plan::Publish {
            body,
            inference_id,
            organization_id,
        } => {
            let Some(router) = installed() else {
                return Err(UsageError::InternalError(
                    "Usage sink is not available".to_string(),
                ));
            };
            let inference_id = *inference_id;
            let attempts = attempts_cap.unwrap_or(u32::MAX);
            let sent = crate::detached::track({
                let router = router.clone();
                async move {
                    let result = router.publish(body, attempts).await;
                    router.outcomes.report(inference_id, result.is_ok());
                    result
                }
            })
            .await;
            match sent {
                Ok(()) => {
                    router
                        .metrics
                        .record_count(METRIC_PUBLISHED, 1, &["result:published"]);
                    Ok(())
                }
                Err(_) => {
                    router
                        .metrics
                        .record_count(METRIC_PUBLISH_EXHAUSTED, 1, &["result:exhausted"]);
                    tracing::error!(
                        %inference_id,
                        %organization_id,
                        error_kind = "usage_publish_exhausted",
                        "Usage message was not published"
                    );
                    Err(UsageError::InternalError(
                        "Failed to publish usage".to_string(),
                    ))
                }
            }
        }
    }
}

/// Records `request`: [`plan`], then [`execute`] once.
pub async fn record(
    usage: &dyn UsageServiceTrait,
    request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
    model_name: &str,
) -> Result<(), UsageError> {
    record_with_attempts(usage, request, minted, model_name, None).await
}

/// [`record`] with the publish attempts capped.
pub async fn record_with_attempts(
    usage: &dyn UsageServiceTrait,
    request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
    model_name: &str,
    attempts_cap: Option<u32>,
) -> Result<(), UsageError> {
    let plan = plan(request, minted, model_name).await?;
    execute(usage, &plan, attempts_cap).await
}
