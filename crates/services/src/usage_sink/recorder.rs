//! Records one usage record: published to the usage queue under its minted id. Without an
//! installed queue (tests) it is written through the usage service.

use std::future::Future;
use std::sync::{Arc, Mutex};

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
    // A signature its route is still producing is joined first; the usage is sent either way.
    let signatures = match request.provider_request_id.as_deref() {
        Some(chat_id) => {
            router
                .signatures
                .wait_ready(request.organization_id, chat_id)
                .await;
            super::wire_signatures(&router, request.organization_id, chat_id)
        }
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
        } => publish_plan(body, *inference_id, *organization_id, attempts_cap).await,
    }
}

async fn publish_plan(
    body: &str,
    inference_id: Uuid,
    organization_id: Uuid,
    attempts_cap: Option<u32>,
) -> Result<(), UsageError> {
    let Some(router) = installed() else {
        return Err(UsageError::InternalError(
            "Usage sink is not available".to_string(),
        ));
    };
    let attempts = attempts_cap.unwrap_or(u32::MAX);
    let sent = crate::detached::track({
        let router = router.clone();
        let body = body.to_string();
        async move {
            let result = router.publish(&body, attempts).await;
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
    // A route that signs its response after the service returned holds the record until
    // that signature exists: the first record under [`defer_usage`] is kept for it.
    if installed().is_some() {
        let held = Held {
            request,
            minted,
            model_name: model_name.to_string(),
            attempts_cap,
        };
        if DEFERRED.try_with(|_| ()).is_ok() {
            let rejected = DEFERRED.with(|slot| {
                let mut slot = slot.lock().unwrap_or_else(|p| p.into_inner());
                if slot.is_none() {
                    *slot = Some(held);
                    None
                } else {
                    Some(held)
                }
            });
            return match rejected {
                None => Ok(()),
                Some(held) => held.send(usage).await,
            };
        }
        return held.send(usage).await;
    }
    let plan = plan(request, minted, model_name).await?;
    execute(usage, &plan, attempts_cap).await
}

tokio::task_local! {
    static DEFERRED: Arc<Mutex<Option<Held>>>;
}

/// A record kept for its route to send once the route's signature exists.
struct Held {
    request: RecordUsageServiceRequest,
    minted: Option<Uuid>,
    model_name: String,
    attempts_cap: Option<u32>,
}

impl Held {
    async fn send(self, usage: &dyn UsageServiceTrait) -> Result<(), UsageError> {
        let plan = plan(self.request, self.minted, &self.model_name).await?;
        execute(usage, &plan, self.attempts_cap).await
    }

    /// For a record kept while a queue was installed: the plan is a publish and needs no
    /// usage service.
    async fn send_published(self) -> Result<(), UsageError> {
        match plan(self.request, self.minted, &self.model_name).await? {
            Plan::Publish {
                body,
                inference_id,
                organization_id,
            } => publish_plan(&body, inference_id, organization_id, self.attempts_cap).await,
            Plan::Db(_) => Err(UsageError::InternalError(
                "Usage sink is not available".to_string(),
            )),
        }
    }
}

/// Runs `fut`; the first usage record it makes through [`record`] is kept, not sent, and
/// handed back as a [`UsageDeferral`]. For a route that signs the response after the service
/// that recorded it has returned. Only for work awaited in the same task. In a process with
/// no usage queue the record is written inline as always.
pub async fn defer_usage<F: Future>(fut: F) -> (F::Output, UsageDeferral) {
    let slot = Arc::new(Mutex::new(None));
    let output = DEFERRED.scope(slot.clone(), fut).await;
    (output, UsageDeferral { slot })
}

/// The record kept by [`defer_usage`], if any. Dropped unsent (a route that returns early),
/// it is sent in the background so the usage is never lost.
pub struct UsageDeferral {
    slot: Arc<Mutex<Option<Held>>>,
}

impl UsageDeferral {
    fn take(&self) -> Option<Held> {
        self.slot.lock().unwrap_or_else(|p| p.into_inner()).take()
    }

    /// Sends the kept record without making the caller wait for the publish when the
    /// response signs: the record is joined with its signature and published in the
    /// background after the response (`Ok` at once; the shutdown drain covers it), whether
    /// the signature is still being produced or already written. With no signature
    /// announced it is sent now, as [`Self::send`].
    pub async fn send_unless_signing(self) -> Result<(), UsageError> {
        let signing = self
            .slot
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(|held| {
                held.request
                    .provider_request_id
                    .as_deref()
                    .map(|chat_id| (held.request.organization_id, chat_id.to_string()))
            })
            .zip(installed())
            .is_some_and(|((org, chat_id), router)| router.signatures.is_signing(org, &chat_id));
        if signing {
            // Dropping the deferral publishes it in the background, tracked by the drain.
            drop(self);
            return Ok(());
        }
        self.send().await
    }

    /// Records the kept record again, as [`record`] would have: sent now, or kept by an
    /// enclosing [`defer_usage`]. For a route that kept the record to be safe from a
    /// cancellation and then goes on as if it had just recorded it. `Ok` when none was kept.
    pub async fn release(self, usage: &dyn UsageServiceTrait) -> Result<(), UsageError> {
        match self.take() {
            // With no enclosing deferral the record is published now. That runs as its own
            // task, so a caller that is dropped during the publish does not lose it.
            Some(held) if DEFERRED.try_with(|_| ()).is_err() => {
                let sent = crate::detached::spawn_tracked(held.send_published());
                sent.await.unwrap_or_else(|_| {
                    Err(UsageError::InternalError(
                        "Failed to publish usage".to_string(),
                    ))
                })
            }
            Some(held) => {
                record_with_attempts(
                    usage,
                    held.request,
                    held.minted,
                    &held.model_name,
                    held.attempts_cap,
                )
                .await
            }
            None => Ok(()),
        }
    }

    /// Sends the kept record, with the signatures that exist now. `Ok` when none was kept.
    pub async fn send(self) -> Result<(), UsageError> {
        match self.take() {
            Some(held) => held.send_published().await,
            None => Ok(()),
        }
    }
}

impl Drop for UsageDeferral {
    fn drop(&mut self) {
        let Some(held) = self.take() else { return };
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            tracing::error!(
                error_kind = "usage_deferral_dropped",
                "A kept usage record could not be sent"
            );
            return;
        };
        handle.spawn(crate::detached::track(async move {
            if held.send_published().await.is_err() {
                tracing::error!(
                    error_kind = "usage_publish_failed",
                    "A kept usage record was not published"
                );
            }
        }));
    }
}
