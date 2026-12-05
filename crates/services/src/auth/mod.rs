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
    pub fn new(api_key_repository: Arc<dyn ApiKeyRepository>, sync_api_keys: bool) -> Self {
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
            api_key_repository,
            api_key_cache,
            api_key_bloom_filter,
            bloom_filter_ready,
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
