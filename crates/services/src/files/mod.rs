pub mod encryption;
pub mod storage;

pub use storage::ObjectKeyState;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum FileServiceError {
    #[error("File not found")]
    NotFound,
    #[error("Storage error: {0}")]
    StorageError(String),
    #[error("Object changed before the conditional rewrite")]
    PreconditionFailed,
    #[error("Transient storage error: {0}")]
    TransientStorageError(String),
    #[error("Object exceeds the configured rewrap byte limit")]
    ObjectTooLarge { key_state: ObjectKeyState },
    #[error("Encryption error: {0}")]
    EncryptionError(#[from] encryption::EncryptionError),
}
