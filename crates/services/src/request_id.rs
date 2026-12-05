//! The id minted for the request being served, for the cloud-platform calls it makes.
//!
//! The API layer mints one id per customer request and enters this scope around the
//! request. A task-local does not follow `tokio::spawn` and is gone once the handler
//! returns, so work that outlives the request scope (a spawned task, a response body
//! polled by the server) must capture the id with [`current_request_id`] while it still
//! can and re-enter it with [`with_optional_request_id`], next to the caller's key
//! ([`crate::caller_credential`]). Without that the call would be sent under no id, or
//! under one minted for the hop, and the request could no longer be joined across services.

use std::future::Future;
use uuid::Uuid;

tokio::task_local! {
    static REQUEST_ID: Uuid;
}

/// Run `fut` with `request_id` in scope.
pub async fn with_request_id<F: Future>(request_id: Uuid, fut: F) -> F::Output {
    REQUEST_ID.scope(request_id, fut).await
}

/// Run `fut` with `request_id` in scope when there is one, and as it is otherwise. For work
/// that runs outside the request's scope and took the id with [`current_request_id`] while
/// it still could.
pub async fn with_optional_request_id<F: Future>(request_id: Option<Uuid>, fut: F) -> F::Output {
    match request_id {
        Some(request_id) => with_request_id(request_id, fut).await,
        None => fut.await,
    }
}

/// The request id in scope, if the task is serving a request.
pub fn current_request_id() -> Option<Uuid> {
    REQUEST_ID.try_with(|id| *id).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn an_id_taken_before_the_scope_ended_can_be_put_back() {
        let id = Uuid::now_v7();
        let taken = with_request_id(id, async { current_request_id() }).await;
        assert_eq!(taken, Some(id));
        assert_eq!(current_request_id(), None);
        let back = with_optional_request_id(taken, async { current_request_id() }).await;
        assert_eq!(back, Some(id));
        let none = with_optional_request_id(None, async { current_request_id() }).await;
        assert_eq!(none, None);
    }
}
