//! Records one usage record: published to the usage queue under its minted id. Without an
//! installed queue (tests) it is written through the usage service.

use jiff::Timestamp;
use uuid::Uuid;

use super::{build_envelope, installed, METRIC_PUBLISHED, METRIC_PUBLISH_EXHAUSTED};
use crate::usage::{RecordUsageServiceRequest, UsageError, UsageServiceTrait};

/// How one record is written, fixed before its first attempt. A route that retries a
/// record executes the same plan each time, so every attempt sends identical bytes.
pub enum Plan {
    /// The database write. `minted` is the record's minted id, whose publish watchers
    /// are told the outcome of the write.
    Db {
        request: Box<RecordUsageServiceRequest>,
        minted: Option<Uuid>,
    },
    /// One message, built once.
    Publish {
        body: String,
        inference_id: Uuid,
        organization_id: Uuid,
    },
}

/// Decides how `request` is written. `minted` is the id [`super::mint_for`] returned for
/// it: `Some` means the record is published under that id, `None` means the existing
/// database write.
pub async fn plan(
    mut request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
) -> Result<Plan, UsageError> {
    let Some(inference_id) = minted else {
        return Ok(Plan::Db {
            request: Box::new(request),
            minted: None,
        });
    };
    request.inference_id = Some(inference_id);
    // A reporter discount or a stored response is never set on these paths; if one is,
    // the record fails rather than being written somewhere else.
    if request.discount.is_some() || request.response_id.is_some() {
        return Err(UsageError::InternalError(
            "Usage record carries unsupported state".to_string(),
        ));
    }
    // A record holding a monetary reservation still settles through the usage service.
    if request.budget_id.is_some() {
        return Ok(Plan::Db {
            request: Box::new(request),
            minted,
        });
    }
    let Some(router) = installed() else {
        return Ok(Plan::Db {
            request: Box::new(request),
            minted,
        });
    };
    let model_name = router.model_name(request.model_id).await?;
    let body = build_envelope(&request, &model_name, inference_id, Timestamp::now())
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
        Plan::Db { request, minted } => {
            let result = usage.record_usage((**request).clone()).await.map(|_| ());
            if let (Some(id), Some(router)) = (minted, installed()) {
                // A record minted for the queue but written to the database (its policy
                // changed in between): whoever waits on its id learns the real outcome.
                router.outcomes.report(*id, result.is_ok());
            }
            result
        }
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
) -> Result<(), UsageError> {
    record_with_attempts(usage, request, minted, None).await
}

/// [`record`] with the publish attempts capped.
pub async fn record_with_attempts(
    usage: &dyn UsageServiceTrait,
    request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
    attempts_cap: Option<u32>,
) -> Result<(), UsageError> {
    let plan = plan(request, minted).await?;
    execute(usage, &plan, attempts_cap).await
}
