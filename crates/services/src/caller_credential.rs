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
    let fut = Box::pin(fut);
    // Counted from here, so a shutdown drain waits for the task (and the usage final it
    // publishes) whatever the caller does.
    let fut = Box::pin(crate::detached::track(fut));
    let fut = Box::pin(crate::request_id::with_optional_request_id(
        crate::request_id::current_request_id(),
        crate::usage_sink::with_request_usage(crate::usage_sink::current_request_usage(), fut),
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
}
