//! Tasks that outlive the request that started them and write or publish usage. They are
//! counted so shutdown can wait for them to finish before the process exits.

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::sync::Notify;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static IDLE: Notify = Notify::const_new();

pub struct Live;

impl Drop for Live {
    fn drop(&mut self) {
        if LIVE.fetch_sub(1, Ordering::SeqCst) == 1 {
            IDLE.notify_waiters();
        }
    }
}

/// Counts `fut` from now until it finishes or is dropped. The count starts when this is
/// called, so a task that has not been polled yet is still waited for.
pub fn track<F: Future>(fut: F) -> impl Future<Output = F::Output> {
    LIVE.fetch_add(1, Ordering::SeqCst);
    let live = Live;
    async move {
        let _live = live;
        fut.await
    }
}

/// `tokio::spawn` of `fut`, counted from this call (before the task is polled) until it
/// ends: for finalization that must complete once inference has, whatever the client does.
pub fn spawn_tracked<F>(fut: F) -> tokio::task::JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    tokio::spawn(track(fut))
}

/// Counts as a running tracked task until dropped. For work handed to another thread: take it
/// before the hand-off, so a drain started in between still waits.
pub struct Hold(#[allow(dead_code)] Live);

/// Starts counting now; see [`Hold`].
pub fn hold() -> Hold {
    LIVE.fetch_add(1, Ordering::SeqCst);
    Hold(Live)
}

/// Number of tracked tasks still running.
pub fn live() -> usize {
    LIVE.load(Ordering::SeqCst)
}

/// Waits until no tracked task is running.
pub async fn join() {
    loop {
        let notified = IDLE.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if live() == 0 {
            return;
        }
        notified.await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_spawned_finalizer_is_counted_before_it_runs_and_until_it_ends() {
        let (release, wait) = tokio::sync::oneshot::channel::<()>();
        let before = live();
        let task = spawn_tracked(async move {
            let _ = wait.await;
        });
        // Counted at once, even though the task has not been polled.
        assert!(live() > before);
        let joiner = tokio::spawn(async { join().await });
        tokio::task::yield_now().await;
        assert!(!joiner.is_finished());
        release.send(()).unwrap();
        task.await.unwrap();
        joiner.await.unwrap();
        assert_eq!(live(), 0);
    }

    #[tokio::test]
    async fn join_waits_for_a_tracked_task_that_has_not_finished() {
        let (release, wait) = tokio::sync::oneshot::channel::<()>();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
        let task = tokio::spawn(track(async move {
            let _ = wait.await;
            let _ = done_tx.send(());
        }));
        assert!(live() >= 1);
        let joiner = tokio::spawn(async { join().await });
        tokio::task::yield_now().await;
        assert!(!joiner.is_finished());
        release.send(()).unwrap();
        done_rx.await.unwrap();
        task.await.unwrap();
        joiner.await.unwrap();
        assert_eq!(live(), 0);
    }
}
