//! Records one usage record: taken by its request's [`UsageTicket`] and published as version
//! 3 records. Without an installed destination (tests) it is written through the usage
//! service.

use std::future::Future;
use std::sync::{Arc, Mutex};

use uuid::Uuid;

use super::record::{self, AttemptUsage, Built};
use super::{installed, UsageTicket, METRIC_PUBLISHED};
use crate::usage::{RecordUsageServiceRequest, UsageError, UsageServiceTrait};

/// How one record is written, fixed before its first attempt. A route that retries a
/// record executes the same plan each time, so every attempt sends identical bytes.
pub enum Plan {
    /// The usage service write, for a process with no destination installed (tests).
    Db(Box<RecordUsageServiceRequest>),
    /// The records the usage ends its request with, built once. Empty when a dispatch loop
    /// reports the request's attempts: its records leave when the request ends.
    Publish {
        records: Vec<Built>,
        request_id: Uuid,
        organization_id: Uuid,
    },
}

impl Plan {
    /// Whether the plan publishes records (on a task of their own) rather than writing to the
    /// database.
    pub fn is_publish(&self) -> bool {
        matches!(self, Self::Publish { .. })
    }
}

/// Decides how `request` is written. `ticket` is the usage of the admitted request it bills,
/// taken when its work started; `model_name` is the canonical name of the model the route
/// resolved. With a destination installed the usage is recorded against its request's
/// attempt in progress, and a usage without a ticket, or for another organization, fails;
/// the usage service write exists only for a process with no destination (tests).
pub async fn plan(
    request: RecordUsageServiceRequest,
    ticket: Option<UsageTicket>,
    model_name: &str,
) -> Result<Plan, UsageError> {
    let Some(router) = installed() else {
        return Ok(Plan::Db(Box::new(request)));
    };
    let Some(ticket) = ticket else {
        tracing::error!(
            organization_id = %request.organization_id,
            error_kind = "usage_not_admitted",
            "Usage record has no admitted request"
        );
        return Err(UsageError::InternalError(
            "Usage record has no admitted request".to_string(),
        ));
    };
    // A hold, a reporter discount or a stored response is never set on these paths, and the
    // usage bills the organization its request was admitted for; otherwise the record fails
    // rather than being written somewhere else.
    if request.budget_id.is_some()
        || request.discount.is_some()
        || request.response_id.is_some()
        || request.organization_id != ticket.usage().organization_id()
    {
        return Err(UsageError::InternalError(
            "Usage record carries unsupported state".to_string(),
        ));
    }
    if let Some(chat_id) = request.provider_request_id.as_deref() {
        router.signatures.recorded(request.organization_id, chat_id);
    }
    let usage = AttemptUsage::from_request(&request, model_name, record::now());
    let served = request
        .provider_attribution
        .served_provider_type
        .map(record::served_provider_type);
    match ticket.usage().record(usage, served) {
        Ok(records) => Ok(Plan::Publish {
            records,
            request_id: ticket.request_id(),
            organization_id: request.organization_id,
        }),
        Err(error) => {
            router.count_refused(&error);
            tracing::error!(
                request_id = %ticket.request_id(),
                organization_id = %request.organization_id,
                error_kind = error.kind(),
                "Usage record was not taken"
            );
            Err(UsageError::InternalError(
                "Usage record was not taken".to_string(),
            ))
        }
    }
}

/// Carries out `plan` once. A publish always gets its whole budget (the topic retries, then
/// the spill queue), whatever the caller waits for.
pub async fn execute(usage: &dyn UsageServiceTrait, plan: &Plan) -> Result<(), UsageError> {
    match plan {
        Plan::Db(request) => usage.record_usage((**request).clone()).await.map(|_| ()),
        Plan::Publish {
            records,
            request_id,
            organization_id,
        } => publish_plan(records, *request_id, *organization_id).await,
    }
}

async fn publish_plan(
    records: &[Built],
    request_id: Uuid,
    organization_id: Uuid,
) -> Result<(), UsageError> {
    if records.is_empty() {
        return Ok(());
    }
    let Some(router) = installed() else {
        return Err(UsageError::InternalError(
            "Usage sink is not available".to_string(),
        ));
    };
    // The publish runs on a task of its own, to the end of its own budget (the topic
    // retries, then the spill queue): a route that stops waiting (its own time limit, or the
    // client went away and the handler was dropped) only stops the wait. The request is
    // already closed, so nothing else would publish its records.
    let records = records.to_vec();
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return Err(UsageError::InternalError(
            "Usage sink is not available".to_string(),
        ));
    };
    let task = runtime.spawn(crate::detached::track({
        let router = router.clone();
        async move { router.publish_all(&records).await }
    }));
    let sent = task.await.unwrap_or(Err(super::SinkError));
    match sent {
        Ok(()) => {
            router
                .metrics
                .record_count(METRIC_PUBLISHED, 1, &["result:recorded"]);
            Ok(())
        }
        Err(_) => {
            tracing::error!(
                %request_id,
                %organization_id,
                error_kind = "usage_publish_exhausted",
                "Usage was not published"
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
    ticket: Option<UsageTicket>,
    model_name: &str,
) -> Result<(), UsageError> {
    // A route that signs its response after the service returned holds the record until
    // that signature exists: the first record under [`defer_usage`] is kept for it.
    if installed().is_some() {
        let held = Held {
            request,
            ticket,
            model_name: model_name.to_string(),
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
    let plan = plan(request, ticket, model_name).await?;
    execute(usage, &plan).await
}

tokio::task_local! {
    static DEFERRED: Arc<Mutex<Option<Held>>>;
}

/// A record kept for its route to send once the route's signature exists.
struct Held {
    request: RecordUsageServiceRequest,
    ticket: Option<UsageTicket>,
    model_name: String,
}

impl Held {
    async fn send(self, usage: &dyn UsageServiceTrait) -> Result<(), UsageError> {
        let plan = plan(self.request, self.ticket, &self.model_name).await?;
        execute(usage, &plan).await
    }

    /// For a record kept while a destination was installed: the plan is a publish and needs
    /// no usage service.
    async fn send_published(self) -> Result<(), UsageError> {
        match plan(self.request, self.ticket, &self.model_name).await? {
            Plan::Publish {
                records,
                request_id,
                organization_id,
            } => publish_plan(&records, request_id, organization_id).await,
            Plan::Db(_) => Err(UsageError::InternalError(
                "Usage sink is not available".to_string(),
            )),
        }
    }
}

/// Runs `fut`; the first usage record it makes through [`record`] is kept, not sent, and
/// handed back as a [`UsageDeferral`]. For a route that signs the response after the service
/// that recorded it has returned. Only for work awaited in the same task. In a process with
/// no destination the record is written inline as always.
///
/// The deferral exists before `fut` is polled, so a caller dropped after the record was kept
/// but before `fut` returned still publishes it (from the deferral's drop).
pub async fn defer_usage<F: Future>(fut: F) -> (F::Output, UsageDeferral) {
    let deferral = UsageDeferral {
        slot: Arc::new(Mutex::new(None)),
    };
    let output = DEFERRED.scope(deferral.slot.clone(), fut).await;
    (output, deferral)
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
    /// response is still being signed: the record is then published in the background after
    /// the response (`Ok` at once; the shutdown drain covers it). With no signature being
    /// produced it is sent now, as [`Self::send`].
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
            Some(held) => record(usage, held.request, held.ticket, &held.model_name).await,
            None => Ok(()),
        }
    }

    /// Sends the kept record. `Ok` when none was kept.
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

/// Records the auto-redact classify pass of `ticket`'s request as its companion record:
/// `input_tokens` of `model_name` (the classify model), published on a task of its own even if
/// the completion later fails. It does not touch the request's own attempts or final.
pub async fn record_classify_companion(
    ticket: &UsageTicket,
    model_name: &str,
    input_tokens: u64,
) -> Result<(), UsageError> {
    let Some(router) = installed() else {
        return Err(UsageError::InternalError(
            "Usage sink is not available".to_string(),
        ));
    };
    let meters = vec![cloud_platform_events::v3::MeterLine {
        meter: cloud_platform_events::registry::Meter::InputTokens,
        qty: input_tokens,
        unit: cloud_platform_events::registry::MeterUnit::Token,
    }];
    let usage = ticket.usage();
    let built = match record::companion_record(
        &router.producer,
        usage.facts(),
        record::CompanionKind::AutoRedactClassify,
        model_name,
        meters,
    ) {
        Ok(built) => built,
        Err(error) => {
            router.count_build_failure(
                usage.facts(),
                usage.facts().first_attempt,
                "companion",
                &error,
            );
            return Err(UsageError::InternalError(
                "Companion record was not built".to_string(),
            ));
        }
    };
    let request_id = built.request_id;
    publish_plan(&[built], request_id, usage.organization_id()).await
}
