//! The end caller's API key for the current request, for the cloud-platform
//! reads that answer only for that key (model access). The API-key middleware
//! puts it in scope only when cloud-platform is configured. It stays in memory
//! for the request and is never logged.
//!
//! A task-local does not follow `tokio::spawn`: work spawned off a request
//! must capture the key first and re-enter the scope, as
//! [`spawn_with_caller_credential`] does.

use std::future::Future;

tokio::task_local! {
    static CALLER_CREDENTIAL: String;
}

/// Run `fut` with the end caller's API key in scope.
pub async fn with_caller_credential<F: Future>(token: String, fut: F) -> F::Output {
    CALLER_CREDENTIAL.scope(token, fut).await
}

/// Run `fut` with `token` in scope when there is one, and as it is otherwise. For work
/// that runs outside the request's scope (a spawned task, a response body polled by the
/// server) and took the key with [`current_caller_credential`] while it still could.
pub async fn with_optional_caller_credential<F: Future>(
    token: Option<String>,
    fut: F,
) -> F::Output {
    match token {
        Some(token) => with_caller_credential(token, fut).await,
        None => fut.await,
    }
}

/// [`with_optional_caller_credential`] and the request's id
/// ([`crate::request_id::with_optional_request_id`]) together: what work that outlives the
/// request takes with it, so the platform calls it makes are made with the caller's key and
/// under the request's id.
pub async fn with_carried<F: Future>(
    token: Option<String>,
    request_id: Option<uuid::Uuid>,
    fut: F,
) -> F::Output {
    crate::request_id::with_optional_request_id(
        request_id,
        with_optional_caller_credential(token, fut),
    )
    .await
}

/// The end caller's API key in scope, if the request carries one.
pub fn current_caller_credential() -> Option<String> {
    CALLER_CREDENTIAL.try_with(|token| token.clone()).ok()
}

/// `tokio::spawn`, carrying the caller's key (if any is in scope) into the
/// spawned task. With no key in scope this is a plain spawn.
pub fn spawn_with_caller_credential<F>(fut: F) -> tokio::task::JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    // The request id, the request's usage and the platform decision of the request travel
    // with the key. Boxed at once: the wrappers below would otherwise each hold a copy of a
    // large future on the caller's stack.
    //
    // Counted from here, outermost: the count then ends only after the usage scope has been
    // left and the request's final (published when its usage is released) is itself counted,
    // so a shutdown drain waits for the task and the final whatever the caller does.
    let fut = Box::pin(crate::detached::track(
        crate::request_id::with_optional_request_id(
            crate::request_id::current_request_id(),
            crate::usage_sink::with_request_usage(
                crate::usage_sink::current_request_usage(),
                Box::pin(fut),
            ),
        ),
    ));
    match (
        current_caller_credential(),
        crate::request_policy::current_request_policy(),
    ) {
        (Some(token), Some(policy)) => tokio::spawn(with_caller_credential(
            token,
            crate::request_policy::with_request_policy(policy, fut),
        )),
        (Some(token), None) => tokio::spawn(with_caller_credential(token, fut)),
        (None, Some(policy)) => {
            tokio::spawn(crate::request_policy::with_request_policy(policy, fut))
        }
        (None, None) => tokio::spawn(fut),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_spawned_task_sees_the_callers_key_only_when_carried() {
        let (carried, plain) = with_caller_credential("sk-caller".to_string(), async {
            (
                spawn_with_caller_credential(async { current_caller_credential() })
                    .await
                    .unwrap(),
                tokio::spawn(async { current_caller_credential() })
                    .await
                    .unwrap(),
            )
        })
        .await;
        assert_eq!(carried.as_deref(), Some("sk-caller"));
        // Why the helper exists: a plain spawn drops the task-local.
        assert_eq!(plain, None);
    }

    #[tokio::test]
    async fn a_key_taken_before_the_scope_ended_can_be_put_back() {
        let taken = with_caller_credential("sk-caller".to_string(), async {
            current_caller_credential()
        })
        .await;
        assert_eq!(current_caller_credential(), None);
        let back =
            with_optional_caller_credential(taken, async { current_caller_credential() }).await;
        assert_eq!(back.as_deref(), Some("sk-caller"));
        let none =
            with_optional_caller_credential(None, async { current_caller_credential() }).await;
        assert_eq!(none, None);
    }

    /// A task spawned this way is counted by the shutdown drain until it ends, even before it
    /// is first polled.
    #[tokio::test]
    async fn a_spawned_task_is_counted_by_the_drain_until_it_ends() {
        let (release, gate) = tokio::sync::oneshot::channel::<()>();
        let before = crate::detached::live();
        let task = spawn_with_caller_credential(async move {
            let _ = gate.await;
        });
        assert!(crate::detached::live() > before);
        release.send(()).unwrap();
        task.await.unwrap();
        crate::detached::join().await;
        assert!(crate::detached::live() <= before);
    }

    #[tokio::test]
    async fn without_a_key_in_scope_the_spawned_task_has_none() {
        let seen = spawn_with_caller_credential(async { current_caller_credential() })
            .await
            .unwrap();
        assert_eq!(seen, None);
    }

    /// The drain count of a spawned task ends only after the request's final has been
    /// published when the task held the last reference to the request's usage: no wake of a
    /// drain waiter may see the count at zero before the final is in the sink.
    #[tokio::test]
    async fn the_drain_does_not_settle_before_the_last_holder_of_the_usage_publishes() {
        use crate::usage_sink::test_support::{facts, install_sink};
        use crate::usage_sink::{request_usage, with_request_usage, Destination};
        use std::sync::{Arc, Mutex};
        use std::task::{Context, Wake, Waker};

        struct Probe {
            sink: Arc<crate::usage_sink::MemorySink>,
            seen: Mutex<Vec<(usize, usize)>>,
        }
        impl Wake for Probe {
            fn wake(self: Arc<Self>) {
                let published = self.sink.sent_to(Destination::Usage).len()
                    + self.sink.sent_to(Destination::UsagePriority).len();
                self.seen
                    .lock()
                    .unwrap()
                    .push((crate::detached::live(), published));
            }
        }

        let installed = install_sink(1);
        let usage = request_usage(facts(1, 0, cloud_platform_events::registry::Tier::Headroom))
            .expect("a destination is installed");
        // The scope's own reference ends with the scope: the spawned task is the last holder.
        let (task,) = with_request_usage(Some(usage), async {
            (spawn_with_caller_credential(async {}),)
        })
        .await;

        let probe = Arc::new(Probe {
            sink: installed.sink.clone(),
            seen: Mutex::new(Vec::new()),
        });
        let waker = Waker::from(probe.clone());
        let mut cx = Context::from_waker(&waker);
        let mut waiter = Box::pin(crate::detached::join());
        assert!(std::future::Future::poll(waiter.as_mut(), &mut cx).is_pending());

        task.await.unwrap();
        crate::detached::join().await;

        let seen = probe.seen.lock().unwrap().clone();
        assert!(!seen.is_empty(), "the drain waiter was never woken");
        // The shared count may be held by other tests; the waiter must have seen it settle.
        assert!(
            seen.iter().any(|(live, _)| *live == 0),
            "no wake saw the drain settled"
        );
        for (live, published) in seen {
            if live == 0 {
                assert_eq!(published, 1, "drain settled before the final was published");
            }
        }
    }
}
