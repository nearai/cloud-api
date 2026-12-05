use async_trait::async_trait;
use bloomfilter::Bloom;
use jiff::Timestamp;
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionId(pub Uuid);

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct SessionToken(pub String);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccessTokenClaims {
    pub sub: UserId,
    pub exp: i64,
    pub iat: i64,
    /// Id of the refresh-token session this access token was minted from.
    /// Validation rejects tokens whose session has been revoked (logout), so
    /// revoking a session invalidates both credentials at once. `None` only
    /// on legacy tokens issued before session binding was introduced.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sid: Option<SessionId>,
}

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

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<Uuid> for SessionId {
    fn from(uuid: Uuid) -> Self {
        SessionId(uuid)
    }
}

impl std::fmt::Display for SessionToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

// Domain models
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct User {
    pub id: UserId,
    pub email: String,
    pub username: String,
    pub display_name: Option<String>,
    pub avatar_url: Option<String>,
    pub auth_provider: String,
    pub provider_user_id: String,
    pub role: UserRole,
    pub is_active: bool,
    pub last_login: Option<Timestamp>,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub tokens_revoked_at: Option<Timestamp>,
    /// Address the user asked to be contacted at. Set only once verified, and never
    /// written by login. `email` stays the login identity.
    pub contact_email: Option<String>,
    pub contact_email_verified_at: Option<Timestamp>,
    /// When the user agreed to be emailed at `contact_email`.
    pub email_opt_in_at: Option<Timestamp>,
}

/// A session access token that passed validation.
#[derive(Clone)]
pub struct ValidatedSessionAccess {
    pub user: User,
    /// The `sid` claim: the refresh-token session the token is bound to.
    /// `None` for legacy tokens issued before session binding.
    pub session_id: Option<SessionId>,
}

impl std::fmt::Debug for ValidatedSessionAccess {
    // Manual: `User`'s derived `Debug` prints its email and names; print ids only.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValidatedSessionAccess")
            .field("user_id", &self.user.id)
            .field("session_id", &self.session_id)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum UserRole {
    User,
    Admin,
    SuperAdmin,
}

// Error types
#[derive(Debug, thiserror::Error)]
pub enum AuthError {
    #[error("Session not found")]
    SessionNotFound,

    #[error("User not found")]
    UserNotFound,

    #[error("Internal error: {0}")]
    InternalError(String),

    #[error("Unauthorized")]
    Unauthorized,
}

// Repository traits
#[async_trait]
pub trait UserRepository: Send + Sync {
    async fn get_by_id(&self, id: UserId) -> anyhow::Result<Option<User>>;
}

/// A refresh-token session row
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: SessionId,
    pub user_id: UserId,
    pub token_hash: String, // Store hashed session token
    pub created_at: Timestamp,
    pub expires_at: Timestamp,
    pub ip_address: Option<String>,
    pub user_agent: String,
}

#[async_trait]
pub trait SessionRepository: Send + Sync {
    async fn get_by_id(&self, session_id: SessionId) -> anyhow::Result<Option<Session>>;
}

// Service interfaces
#[async_trait]
pub trait AuthServiceTrait: Send + Sync {
    /// Mint a session access token (JWT). `session_id` binds the token to a
    /// refresh-token session via the `sid` claim; pass `None` only where no
    /// server-side session exists (mock/test flows).
    fn create_session_access_token(
        &self,
        user_id: UserId,
        session_id: Option<SessionId>,
        encoding_key: String,
        expires_in_hours: i64,
    ) -> Result<String, AuthError>;

    fn validate_session_access_token(
        &self,
        access_token: String,
        encoding_key: String,
    ) -> Result<Option<AccessTokenClaims>, AuthError>;

    async fn validate_session_access(
        &self,
        access_token: String,
        encoding_key: String,
    ) -> Result<ValidatedSessionAccess, AuthError>;

    /// Get a user by their ID
    async fn get_user_by_id(&self, user_id: UserId) -> Result<User, AuthError>;

    /// Validate an API key and return the associated user
    async fn validate_api_key(&self, api_key: String) -> Result<ApiKey, AuthError>;
}

pub struct AuthService {
    pub user_repository: Arc<dyn UserRepository>,
    pub session_repository: Arc<dyn SessionRepository>,
    pub api_key_repository: Arc<dyn ApiKeyRepository>,
    pub api_key_cache: ApiKeyCache,
    pub api_key_bloom_filter: ApiKeyBloomFilter,
    pub bloom_filter_ready: BloomFilterReady,
    /// Reject access tokens without a `sid` claim (legacy tokens issued
    /// before session binding). See `AuthConfig::require_session_bound_access_tokens`.
    pub require_session_bound_access_tokens: bool,
}

// Mock constants for testing
const MOCK_USER_ID: &str = "11111111-1111-1111-1111-111111111111";
pub const MOCK_USER_AGENT: &str = "Mock User Agent";

/// Mock auth service that returns fake data for testing/development
/// Used when mock auth is enabled
pub struct MockAuthService {
    pub apikey_repository: Arc<dyn ApiKeyRepository>,
}

impl MockAuthService {
    fn create_mock_user() -> User {
        let id = UserId(
            uuid::Uuid::parse_str(crate::auth::ports::MOCK_USER_ID).expect("Invalid mock user ID"),
        );
        Self::create_mock_user_with_id(id)
    }

    fn create_mock_user_with_id(id: UserId) -> User {
        Self::create_mock_user_with_id_and_email(id, "admin@test.com".to_string())
    }

    fn create_mock_user_with_id_and_email(id: UserId, email: String) -> User {
        User {
            id,
            email,
            username: "testuser".to_string(),
            display_name: Some("Test User".to_string()),
            avatar_url: Some("https://example.com/avatar.jpg".to_string()),
            auth_provider: "mock".to_string(),
            provider_user_id: "mock-admin".to_string(),
            role: UserRole::User,
            is_active: true,
            last_login: Some(jiff::Timestamp::now()),
            created_at: jiff::Timestamp::now(),
            updated_at: jiff::Timestamp::now(),
            tokens_revoked_at: None,
            contact_email: None,
            contact_email_verified_at: None,
            email_opt_in_at: None,
        }
    }

    /// Extract user ID from a token in format "rt_{uuid}"
    /// Falls back to MOCK_USER_ID if parsing fails
    fn extract_user_id_from_token(token: &str) -> UserId {
        if let Some(uuid_str) = token.strip_prefix("rt_") {
            if let Ok(uuid) = uuid::Uuid::parse_str(uuid_str) {
                return UserId(uuid);
            }
        }
        UserId(uuid::Uuid::parse_str(MOCK_USER_ID).expect("Invalid mock user ID"))
    }
}

#[async_trait]
impl AuthServiceTrait for MockAuthService {
    fn create_session_access_token(
        &self,
        user_id: UserId,
        session_id: Option<SessionId>,
        encoding_key: String,
        expires_in_hours: i64,
    ) -> Result<String, AuthError> {
        let expiration =
            jiff::Timestamp::now() + jiff::SignedDuration::from_hours(expires_in_hours);

        let claims = AccessTokenClaims {
            sub: user_id,
            exp: crate::timestamps::unix_seconds(expiration),
            iat: jiff::Timestamp::now().as_second(),
            sid: session_id,
        };

        jsonwebtoken::encode(
            &jsonwebtoken::Header::default(),
            &claims,
            &jsonwebtoken::EncodingKey::from_secret(encoding_key.as_bytes()),
        )
        .map_err(|e| AuthError::InternalError(format!("Failed to create jwt: {e}")))
    }

    fn validate_session_access_token(
        &self,
        access_token: String,
        encoding_key: String,
    ) -> Result<Option<AccessTokenClaims>, AuthError> {
        // Allow any string, no exp checking (useful for testing)
        let mut validation = jsonwebtoken::Validation::new(jsonwebtoken::Algorithm::HS256);
        validation.validate_exp = false;

        let claims = if let Ok(claims) = jsonwebtoken::decode::<AccessTokenClaims>(
            access_token,
            &jsonwebtoken::DecodingKey::from_secret(encoding_key.as_bytes()),
            &validation,
        ) {
            claims
        } else {
            return Ok(None);
        };

        Ok(Some(claims.claims))
    }

    async fn validate_session_access(
        &self,
        access_token: String,
        encoding_key: String,
    ) -> Result<ValidatedSessionAccess, AuthError> {
        // First try to decode as JWT
        match self.validate_session_access_token(access_token.clone(), encoding_key) {
            Ok(Some(claims)) => {
                let user = Self::create_mock_user_with_id(claims.sub);
                tracing::debug!(user_id = %user.id.0, "MockAuthService returning mock user");
                Ok(ValidatedSessionAccess {
                    user,
                    session_id: claims.sid,
                })
            }
            Ok(None) => {
                // JWT decoding failed - try to extract user ID from rt_ token format
                let user_id = Self::extract_user_id_from_token(&access_token);
                let user = Self::create_mock_user_with_id(user_id);
                tracing::debug!(user_id = %user.id.0, "MockAuthService returning mock user");
                Ok(ValidatedSessionAccess {
                    user,
                    session_id: None,
                })
            }
            Err(_) => Err(AuthError::SessionNotFound),
        }
    }

    async fn get_user_by_id(&self, _user_id: UserId) -> Result<User, AuthError> {
        Ok(Self::create_mock_user())
    }

    async fn validate_api_key(&self, api_key: String) -> Result<ApiKey, AuthError> {
        self.apikey_repository
            .validate(api_key)
            .await
            .unwrap()
            .ok_or(AuthError::Unauthorized)
    }
}
