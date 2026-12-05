use async_trait::async_trait;
use bloomfilter::Bloom;
use moka::future::Cache;
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::workspace::{ApiKey, ApiKeyRepository};

pub type ApiKeyCache = Cache<String, ApiKey>;
pub type ApiKeyBloomFilter = Arc<RwLock<Bloom<String>>>;
pub type BloomFilterReady = Arc<AtomicBool>;

// Domain ID types
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct UserId(pub Uuid);

impl From<Uuid> for UserId {
    fn from(uuid: Uuid) -> Self {
        UserId(uuid)
    }
}

impl std::fmt::Display for UserId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// User agent the test harnesses send.
pub const MOCK_USER_AGENT: &str = "Mock User Agent";

// Error types
#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error("Internal error: {0}")]
    InternalError(String),

    #[error("Unauthorized")]
    Unauthorized,
}

// Service interfaces
#[async_trait]
pub trait AuthServiceTrait: Send + Sync {
    /// Validate an API key and return the associated user
    async fn validate_api_key(&self, api_key: String) -> Result<ApiKey, AuthError>;
}

pub struct AuthService {
    pub api_key_repository: Arc<dyn ApiKeyRepository>,
    pub api_key_cache: ApiKeyCache,
    pub api_key_bloom_filter: ApiKeyBloomFilter,
    pub bloom_filter_ready: BloomFilterReady,
}

/// Mock auth service that returns fake data for testing/development
/// Used when mock auth is enabled
pub struct MockAuthService {
    pub apikey_repository: Arc<dyn ApiKeyRepository>,
}

#[async_trait]
impl AuthServiceTrait for MockAuthService {
    async fn validate_api_key(&self, api_key: String) -> Result<ApiKey, AuthError> {
        self.apikey_repository
            .validate(api_key)
            .await
            .unwrap()
            .ok_or(AuthError::Unauthorized)
    }
}
