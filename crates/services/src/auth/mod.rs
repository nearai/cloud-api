pub mod ports;

pub use ports::*;
use tracing::{debug, error, info, warn};

use crate::common::{hash_api_key, is_valid_api_key_format};
use crate::workspace::ApiKey;
use crate::workspace::ApiKeyRepository;
use async_trait::async_trait;
use bloomfilter::Bloom;
use jiff::Timestamp;
use moka::future::Cache;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;

const API_KEY_CACHE_MAX_CAPACITY: u64 = 10_000;
const API_KEY_CACHE_TTL_SECS: u64 = 30;
const BLOOM_FILTER_ITEMS: usize = 10_000_000;
const BLOOM_FILTER_FP_RATE: f64 = 0.001;
const BLOOM_FILTER_SYNC_INTERVAL_SECS: u64 = 10;
const BLOOM_FILTER_FULL_REBUILD_INTERVAL_SECS: u64 = 60 * 60;

#[async_trait]
impl AuthServiceTrait for AuthService {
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
        let claims = jsonwebtoken::decode::<AccessTokenClaims>(
            access_token,
            &jsonwebtoken::DecodingKey::from_secret(encoding_key.as_bytes()),
            &jsonwebtoken::Validation::new(jsonwebtoken::Algorithm::HS256),
        )
        .map_err(|_| AuthError::SessionNotFound)?;

        if claims.claims.exp < Timestamp::now().as_second() {
            return Err(AuthError::SessionNotFound);
        }

        Ok(Some(claims.claims))
    }

    async fn validate_session_access(
        &self,
        access_token: String,
        encoding_key: String,
    ) -> Result<ValidatedSessionAccess, AuthError> {
        let claims = self
            .validate_session_access_token(access_token, encoding_key)?
            .ok_or(AuthError::SessionNotFound)?;

        debug!(
            user_id = %claims.sub.0,
            has_session_id = claims.sid.is_some(),
            "Access token claims decoded"
        );

        // Get the user
        let user = self
            .user_repository
            .get_by_id(claims.sub.clone())
            .await
            .map_err(|e| AuthError::InternalError(format!("Failed to get user: {e}")))?
            .ok_or(AuthError::UserNotFound)?;

        // Check if token was issued before tokens_revoked_at
        if let Some(revoked_at) = user.tokens_revoked_at {
            let token_issued_at =
                jiff::Timestamp::from_second(claims.iat).map_err(|_| AuthError::SessionNotFound)?;

            if token_issued_at < revoked_at {
                debug!(
                    "Token issued at {} is before revocation time {}",
                    token_issued_at, revoked_at
                );
                return Err(AuthError::SessionNotFound);
            }
        }

        // Bind the access token to its originating refresh-token session: a
        // revoked (logged-out) or expired session invalidates the token
        // immediately. This is a single primary-key lookup per request; it is
        // deliberately uncached because any cache TTL would re-open the exact
        // revocation window this check closes.
        match &claims.sid {
            Some(session_id) => {
                let session = self
                    .session_repository
                    .get_by_id(session_id.clone())
                    .await
                    .map_err(|e| AuthError::InternalError(format!("Failed to get session: {e}")))?
                    .ok_or(AuthError::SessionNotFound)?;

                if session.user_id != claims.sub || session.expires_at < Timestamp::now() {
                    debug!("Access token session is expired or bound to another user");
                    return Err(AuthError::SessionNotFound);
                }
            }
            None => {
                // Legacy access token issued before session binding. During
                // the compatibility window (flag off) these keep validating
                // and age out naturally; once the flag is on, any token that
                // cannot be tied to a live session is rejected.
                if self.require_session_bound_access_tokens {
                    debug!("Rejecting legacy access token without sid claim");
                    return Err(AuthError::SessionNotFound);
                }
            }
        }

        Ok(ValidatedSessionAccess {
            user,
            session_id: claims.sid,
        })
    }

    async fn get_user_by_id(&self, user_id: UserId) -> Result<User, AuthError> {
        self.user_repository
            .get_by_id(user_id)
            .await
            .map_err(|e| AuthError::InternalError(format!("Failed to get user: {e}")))?
            .ok_or(AuthError::UserNotFound)
    }

    async fn validate_api_key(&self, api_key: String) -> Result<ApiKey, AuthError> {
        if !is_valid_api_key_format(&api_key) {
            return Err(AuthError::Unauthorized);
        }

        let key_hash = hash_api_key(&api_key);

        if let Some(cached_key) = self.api_key_cache.get(&key_hash).await {
            return Ok(cached_key);
        }

        if self.bloom_filter_ready.load(Ordering::Acquire) {
            let bloom = self.api_key_bloom_filter.read().await;
            if !bloom.check(&key_hash) {
                return Err(AuthError::Unauthorized);
            }
        }

        let validated_key = self
            .api_key_repository
            .validate(api_key)
            .await
            .map_err(|e| AuthError::InternalError(format!("Failed to validate API key: {e}")))?
            .ok_or(AuthError::Unauthorized)?;

        self.api_key_cache
            .insert(key_hash, validated_key.clone())
            .await;

        Ok(validated_key)
    }
}

impl AuthService {
    pub fn new(
        user_repository: Arc<dyn UserRepository>,
        session_repository: Arc<dyn SessionRepository>,
        api_key_repository: Arc<dyn ApiKeyRepository>,
        auth_config: &config::AuthConfig,
        sync_api_keys: bool,
    ) -> Self {
        let api_key_cache: ApiKeyCache = Cache::builder()
            .max_capacity(API_KEY_CACHE_MAX_CAPACITY)
            .time_to_live(Duration::from_secs(API_KEY_CACHE_TTL_SECS))
            .build();

        let bloom = Bloom::new_for_fp_rate(BLOOM_FILTER_ITEMS, BLOOM_FILTER_FP_RATE)
            .expect("bloom filter creation failed");
        let api_key_bloom_filter: ApiKeyBloomFilter = Arc::new(RwLock::new(bloom));
        let bloom_filter_ready: BloomFilterReady = Arc::new(AtomicBool::new(false));

        // With the platform API authenticating API keys, nothing reads the filter.
        if sync_api_keys {
            Self::spawn_bloom_filter_sync(
                api_key_repository.clone(),
                api_key_bloom_filter.clone(),
                bloom_filter_ready.clone(),
            );
        }

        Self {
            user_repository,
            session_repository,
            api_key_repository,
            api_key_cache,
            api_key_bloom_filter,
            bloom_filter_ready,
            require_session_bound_access_tokens: auth_config.require_session_bound_access_tokens,
        }
    }

    fn spawn_bloom_filter_sync(
        api_key_repository: Arc<dyn ApiKeyRepository>,
        bloom_filter: ApiKeyBloomFilter,
        ready_flag: BloomFilterReady,
    ) {
        /// Fetch all active key hashes, clear the bloom filter, and repopulate it.
        async fn rebuild_bloom(
            repo: &dyn ApiKeyRepository,
            bloom_filter: &ApiKeyBloomFilter,
            ready_flag: &BloomFilterReady,
        ) -> Result<usize, String> {
            let hashes = repo
                .get_all_active_key_hashes()
                .await
                .map_err(|e| e.to_string())?;
            let count = hashes.len();

            let mut bloom = bloom_filter.write().await;
            bloom.clear();
            for hash in hashes {
                bloom.set(&hash);
            }
            drop(bloom);

            ready_flag.store(true, Ordering::Release);
            Ok(count)
        }

        tokio::spawn(async move {
            let mut last_sync = Timestamp::now();
            let mut last_full_rebuild = Timestamp::now()
                - jiff::SignedDuration::from_secs(BLOOM_FILTER_FULL_REBUILD_INTERVAL_SECS as i64);

            // Initial full build
            match rebuild_bloom(&*api_key_repository, &bloom_filter, &ready_flag).await {
                Ok(count) => {
                    // Keep last_sync at the pre-fetch timestamp to ensure keys created
                    // during the fetch are picked up by the next incremental sync
                    last_full_rebuild = Timestamp::now();
                    info!("Initialized bloom filter with {} keys", count);
                }
                Err(e) => {
                    error!(
                        error_message_len = e.to_string().len(),
                        "Failed to initialize bloom filter; continuing without bloom optimization"
                    );
                }
            }

            loop {
                tokio::time::sleep(Duration::from_secs(BLOOM_FILTER_SYNC_INTERVAL_SECS)).await;
                let now = Timestamp::now();

                // Periodic full rebuild to remove revoked keys.
                if now.duration_since(last_full_rebuild).as_secs()
                    >= BLOOM_FILTER_FULL_REBUILD_INTERVAL_SECS as i64
                {
                    match rebuild_bloom(&*api_key_repository, &bloom_filter, &ready_flag).await {
                        Ok(count) => {
                            last_full_rebuild = now;
                            last_sync = now;
                            info!("Rebuilt bloom filter with {} keys", count);
                        }
                        Err(e) => warn!(
                            error_message_len = e.to_string().len(),
                            "Failed to rebuild bloom filter"
                        ),
                    }
                    continue;
                }

                // Incremental sync (adds only)
                match api_key_repository
                    .get_active_key_hashes_created_after(last_sync)
                    .await
                {
                    Ok(new_hashes) => {
                        if !new_hashes.is_empty() {
                            let mut bloom = bloom_filter.write().await;
                            for hash in &new_hashes {
                                bloom.set(hash);
                            }
                            debug!("Added {} keys to bloom filter", new_hashes.len());
                        }
                        last_sync = now;
                    }
                    Err(e) => warn!(
                        error_message_len = e.to_string().len(),
                        "Failed to sync bloom filter"
                    ),
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::RepositoryError;
    use crate::workspace::{
        ApiKey, ApiKeyId, ApiKeyOrderBy, ApiKeyOrderDirection, ApiKeyRepository,
        CreateApiKeyRequest, WorkspaceId,
    };
    use bloomfilter::Bloom;
    use jiff::Timestamp;
    use std::sync::atomic::AtomicBool;
    use std::sync::Mutex;
    use tokio::sync::RwLock;
    use uuid::Uuid;

    const TEST_ENCODING_KEY: &str = "test_encoding_key";

    fn make_user(email: &str, provider: &str) -> User {
        User {
            id: UserId(Uuid::new_v4()),
            email: email.to_string(),
            username: email.split('@').next().unwrap().to_string(),
            display_name: Some("Test User".to_string()),
            avatar_url: None,
            auth_provider: provider.to_string(),
            provider_user_id: email.to_string(),
            role: UserRole::User,
            is_active: true,
            last_login: None,
            created_at: Timestamp::now(),
            updated_at: Timestamp::now(),
            tokens_revoked_at: None,
            contact_email: None,
            contact_email_verified_at: None,
            email_opt_in_at: None,
        }
    }

    struct MockUserRepo {
        user: User,
    }

    #[async_trait]
    impl UserRepository for MockUserRepo {
        async fn get_by_id(&self, id: UserId) -> anyhow::Result<Option<User>> {
            Ok((id == self.user.id).then(|| self.user.clone()))
        }
    }

    /// In-memory session repository for exercising session binding.
    struct InMemorySessionRepo {
        sessions: Mutex<std::collections::HashMap<Uuid, Session>>,
    }

    impl InMemorySessionRepo {
        fn new() -> Self {
            Self {
                sessions: Mutex::new(std::collections::HashMap::new()),
            }
        }

        fn insert_session(&self, user_id: UserId, expires_at: jiff::Timestamp) -> Session {
            let session = Session {
                id: SessionId(Uuid::new_v4()),
                user_id,
                token_hash: "test_token_hash".to_string(),
                created_at: Timestamp::now(),
                expires_at,
                ip_address: None,
                user_agent: "Test Agent".to_string(),
            };
            self.sessions
                .lock()
                .unwrap()
                .insert(session.id.0, session.clone());
            session
        }
    }

    #[async_trait]
    impl SessionRepository for InMemorySessionRepo {
        async fn get_by_id(&self, session_id: SessionId) -> anyhow::Result<Option<Session>> {
            Ok(self.sessions.lock().unwrap().get(&session_id.0).cloned())
        }
    }

    struct StubApiKeyRepo;
    #[async_trait]
    impl ApiKeyRepository for StubApiKeyRepo {
        async fn validate(&self, _: String) -> Result<Option<ApiKey>, RepositoryError> {
            unimplemented!()
        }
        async fn create(&self, _: CreateApiKeyRequest) -> Result<ApiKey, RepositoryError> {
            unimplemented!()
        }
        async fn get_by_id(&self, _: ApiKeyId) -> Result<Option<ApiKey>, RepositoryError> {
            unimplemented!()
        }
        async fn list_by_workspace_paginated(
            &self,
            _: WorkspaceId,
            _: i64,
            _: i64,
            _: Option<ApiKeyOrderBy>,
            _: Option<ApiKeyOrderDirection>,
        ) -> Result<Vec<ApiKey>, RepositoryError> {
            unimplemented!()
        }
        async fn delete(&self, _: ApiKeyId) -> Result<bool, RepositoryError> {
            unimplemented!()
        }
        async fn update_last_used(&self, _: ApiKeyId) -> Result<(), RepositoryError> {
            unimplemented!()
        }
        async fn update_spend_limit(
            &self,
            _: ApiKeyId,
            _: Option<i64>,
        ) -> Result<ApiKey, RepositoryError> {
            unimplemented!()
        }
        async fn update(
            &self,
            _: ApiKeyId,
            _: Option<String>,
            _: Option<Option<jiff::Timestamp>>,
            _: Option<Option<i64>>,
            _: Option<bool>,
        ) -> Result<ApiKey, RepositoryError> {
            unimplemented!()
        }
        async fn count_by_workspace(&self, _: WorkspaceId) -> Result<i64, RepositoryError> {
            unimplemented!()
        }
        async fn check_name_duplication(
            &self,
            _: WorkspaceId,
            _: &str,
        ) -> Result<bool, RepositoryError> {
            unimplemented!()
        }
        async fn revoke(&self, _: ApiKeyId) -> Result<bool, RepositoryError> {
            unimplemented!()
        }
        async fn get_all_active_key_hashes(&self) -> Result<Vec<String>, RepositoryError> {
            Ok(vec![])
        }
        async fn get_active_key_hashes_created_after(
            &self,
            _: jiff::Timestamp,
        ) -> Result<Vec<String>, RepositoryError> {
            Ok(vec![])
        }
    }

    fn build_auth_service(
        user: &User,
        session_repo: Arc<dyn SessionRepository>,
        require_session_bound_access_tokens: bool,
    ) -> AuthService {
        let bloom = Bloom::new_for_fp_rate(100, 0.01).expect("bloom filter creation failed");
        AuthService {
            user_repository: Arc::new(MockUserRepo { user: user.clone() }),
            session_repository: session_repo,
            api_key_repository: Arc::new(StubApiKeyRepo),
            api_key_cache: moka::future::Cache::builder().build(),
            api_key_bloom_filter: Arc::new(RwLock::new(bloom)),
            bloom_filter_ready: Arc::new(AtomicBool::new(false)),
            require_session_bound_access_tokens,
        }
    }

    #[tokio::test]
    async fn test_access_token_bound_to_live_session_validates() {
        let user = make_user("alice@example.com", "google");
        let session_repo = Arc::new(InMemorySessionRepo::new());
        let service = build_auth_service(&user, session_repo.clone(), false);
        let session = session_repo.insert_session(
            user.id.clone(),
            Timestamp::now() + jiff::SignedDuration::from_hours(24),
        );
        let access_token = service
            .create_session_access_token(
                user.id.clone(),
                Some(session.id.clone()),
                TEST_ENCODING_KEY.to_string(),
                1,
            )
            .unwrap();

        // The access token carries the sid claim of the session it was minted from.
        let claims = service
            .validate_session_access_token(access_token.clone(), TEST_ENCODING_KEY.to_string())
            .unwrap()
            .unwrap();
        assert_eq!(claims.sid.as_ref().map(|s| s.0), Some(session.id.0));

        // And it validates while the session is live, reporting that session.
        let validated = service
            .validate_session_access(access_token, TEST_ENCODING_KEY.to_string())
            .await
            .unwrap();
        assert_eq!(validated.user.id, user.id);
        assert_eq!(validated.session_id.map(|s| s.0), Some(session.id.0));
    }

    #[test]
    fn validated_session_access_debug_prints_ids_but_no_profile_fields() {
        let mut user = make_user("debug-email@example.com", "google");
        user.username = "debug-username".to_string();
        user.display_name = Some("Debug Display Name".to_string());
        user.avatar_url = Some("https://avatars.example.com/debug-avatar".to_string());
        user.contact_email = Some("debug-contact@example.net".to_string());
        let session_id = Uuid::new_v4();
        let access = ValidatedSessionAccess {
            user: user.clone(),
            session_id: Some(SessionId(session_id)),
        };

        let debug = format!("{access:?}");

        assert!(debug.contains(&user.id.0.to_string()), "{debug}");
        assert!(debug.contains(&session_id.to_string()), "{debug}");
        for profile_value in [
            "debug-email",
            "debug-username",
            "Debug Display Name",
            "debug-avatar",
            "debug-contact",
        ] {
            assert!(
                !debug.contains(profile_value),
                "Debug output contains {profile_value}: {debug}"
            );
        }
    }

    #[tokio::test]
    async fn test_access_token_rejected_when_session_expired() {
        let user = make_user("alice@example.com", "google");
        let session_repo = Arc::new(InMemorySessionRepo::new());
        let service = build_auth_service(&user, session_repo.clone(), false);

        // Session row exists but is already expired.
        let expired_session = session_repo.insert_session(
            user.id.clone(),
            Timestamp::now() - jiff::SignedDuration::from_hours(1),
        );
        let access_token = service
            .create_session_access_token(
                user.id.clone(),
                Some(expired_session.id),
                TEST_ENCODING_KEY.to_string(),
                1,
            )
            .unwrap();

        let result = service
            .validate_session_access(access_token, TEST_ENCODING_KEY.to_string())
            .await;
        assert!(matches!(result, Err(AuthError::SessionNotFound)));
    }

    #[tokio::test]
    async fn test_legacy_access_token_without_sid_follows_compat_flag() {
        let user = make_user("alice@example.com", "google");

        // Flag off (default): legacy tokens keep validating during the cutover window.
        let service = build_auth_service(&user, Arc::new(InMemorySessionRepo::new()), false);
        let legacy_token = service
            .create_session_access_token(user.id.clone(), None, TEST_ENCODING_KEY.to_string(), 1)
            .unwrap();
        let validated = service
            .validate_session_access(legacy_token.clone(), TEST_ENCODING_KEY.to_string())
            .await
            .unwrap();
        assert_eq!(validated.user.id, user.id);
        assert!(validated.session_id.is_none());

        // Flag on: tokens that cannot be tied to a live session are rejected.
        let strict_service = build_auth_service(&user, Arc::new(InMemorySessionRepo::new()), true);
        assert!(matches!(
            strict_service
                .validate_session_access(legacy_token, TEST_ENCODING_KEY.to_string())
                .await,
            Err(AuthError::SessionNotFound)
        ));
    }

    #[tokio::test]
    async fn test_access_token_rejected_when_sid_belongs_to_other_user() {
        let user = make_user("alice@example.com", "google");
        let session_repo = Arc::new(InMemorySessionRepo::new());
        let service = build_auth_service(&user, session_repo.clone(), false);

        // Session belongs to a different user than the token subject.
        let other_session = session_repo.insert_session(
            UserId(Uuid::new_v4()),
            Timestamp::now() + jiff::SignedDuration::from_hours(24),
        );
        let access_token = service
            .create_session_access_token(
                user.id.clone(),
                Some(other_session.id),
                TEST_ENCODING_KEY.to_string(),
                1,
            )
            .unwrap();

        let result = service
            .validate_session_access(access_token, TEST_ENCODING_KEY.to_string())
            .await;
        assert!(matches!(result, Err(AuthError::SessionNotFound)));
    }
}
