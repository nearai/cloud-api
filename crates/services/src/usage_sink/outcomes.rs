//! In-process publish results, for the request that is waiting on its usage rounds.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::watch;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchError {
    /// The publish ran out of attempts.
    Failed,
    /// No result arrived before the deadline.
    TimedOut,
}

type Slots = Mutex<HashMap<Uuid, watch::Sender<Option<bool>>>>;

#[derive(Default)]
pub(super) struct PublishOutcomes {
    slots: Arc<Slots>,
}

impl PublishOutcomes {
    pub(super) fn watch(&self, id: Uuid) -> PublishWatch {
        let mut slots = self.slots.lock().unwrap_or_else(|p| p.into_inner());
        let sender = slots.entry(id).or_insert_with(|| watch::channel(None).0);
        PublishWatch {
            id,
            receiver: sender.subscribe(),
            slots: self.slots.clone(),
        }
    }

    /// Records whether the publish of `id` succeeded. Nothing is kept for an id that
    /// nobody watches.
    pub(super) fn report(&self, id: Uuid, published: bool) {
        let slots = self.slots.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(sender) = slots.get(&id) {
            sender.send_replace(Some(published));
        }
    }
}

/// Waits for the publish of one usage record. Dropping it stops the watch.
pub struct PublishWatch {
    id: Uuid,
    receiver: watch::Receiver<Option<bool>>,
    slots: Arc<Slots>,
}

impl PublishWatch {
    pub fn id(&self) -> Uuid {
        self.id
    }

    /// The result so far, without waiting.
    pub fn result(&self) -> Option<bool> {
        *self.receiver.borrow()
    }

    pub async fn wait(&mut self, deadline: Duration) -> Result<(), WatchError> {
        match tokio::time::timeout(deadline, self.receiver.wait_for(|result| result.is_some()))
            .await
        {
            Ok(Ok(result)) if *result == Some(true) => Ok(()),
            Ok(Ok(_)) => Err(WatchError::Failed),
            Ok(Err(_)) | Err(_) => Err(WatchError::TimedOut),
        }
    }
}

impl Clone for PublishWatch {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            receiver: self.receiver.clone(),
            slots: self.slots.clone(),
        }
    }
}

impl Drop for PublishWatch {
    fn drop(&mut self) {
        let mut slots = self.slots.lock().unwrap_or_else(|p| p.into_inner());
        // The last watcher of an id removes its slot.
        if slots
            .get(&self.id)
            .is_some_and(|sender| sender.receiver_count() <= 1)
        {
            slots.remove(&self.id);
        }
    }
}

impl std::fmt::Debug for PublishWatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PublishWatch")
            .field("id", &self.id)
            .finish()
    }
}
