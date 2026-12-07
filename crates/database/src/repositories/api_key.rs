use crate::bounded_timestamp::BoundedTimestamp;
use crate::models::ApiKey;
use crate::pool::DbPool;
use crate::repositories::utils::map_db_error;
use crate::retry_db;
use anyhow::{Context, Result};
use async_trait::async_trait;
use jiff::Timestamp;
use services::common::{extract_api_key_prefix, generate_api_key, hash_api_key, RepositoryError};
use services::workspace::ports::CreateApiKeyRequest;
use tokio_postgres::types::Type;
use tracing::debug;
use uuid::Uuid;

pub struct ApiKeyRepository {
    pool: DbPool,
}

impl ApiKeyRepository {
    pub fn new(pool: DbPool) -> Self {
        Self { pool }
    }

    /// Create a new API key
    pub async fn create(
        &self,
        request: CreateApiKeyRequest,
    ) -> Result<(String, ApiKey), RepositoryError> {
        let id = Uuid::new_v4();
        let key = generate_api_key();
        let key_hash = hash_api_key(&key);
        let key_prefix = extract_api_key_prefix(&key);

        let _row = retry_db!("create_api_key", {
            let now = Timestamp::now();
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            // Permissions are checked in the service layer, in a separate statement.
            // Lock the active organization here too: an unlocked EXISTS can read
            // the pre-delete version under READ COMMITTED while organization
            // deletion holds an uncommitted FOR UPDATE lock. FOR SHARE waits and
            // rechecks after the delete commits, so this cannot mint a key under a
            // deleted org. Locking only the organization preserves the deletion
            // path's organization-first lock order.
            client
                .query_opt(
                    r#"
                INSERT INTO api_keys (
                    id, key_hash, key_prefix, name, workspace_id, created_by_user_id,
                    created_at, expires_at, last_used_at, is_active, deleted_at, spend_limit
                )
                SELECT $1, $2, $3, $4, $5, $6, $7, $8, NULL, true, NULL, $9
                WHERE EXISTS (
                    SELECT 1
                    FROM workspaces w
                    JOIN organizations o ON w.organization_id = o.id
                    WHERE w.id = $5 AND w.is_active = true AND o.is_active = true
                    FOR SHARE OF o
                )
                RETURNING *
                "#,
                    &[
                        &id,
                        &key_hash,
                        &key_prefix,
                        &request.name,
                        &request.workspace_id.0,
                        &request.created_by_user_id.0,
                        &now,
                        &request.expires_at,
                        &request.spend_limit,
                    ],
                )
                .await
                .map_err(map_db_error)
        })?;

        let _row = _row.ok_or_else(|| {
            RepositoryError::NotFound("active workspace for new API key".to_string())
        })?;

        debug!(
            "Created API key: {} for workspace: {} by user: {}",
            id, request.workspace_id.0, request.created_by_user_id.0
        );

        Ok((
            key,
            ApiKey {
                id,
                key_hash,
                key_prefix,
                name: request.name,
                created_at: _row.get("created_at"),
                expires_at: request.expires_at,
                last_used_at: None,
                is_active: true,
                deleted_at: None,
                created_by_user_id: request.created_by_user_id.0,
                workspace_id: request.workspace_id.0,
                spend_limit: request.spend_limit,
                usage: 0, // New API key has no usage yet
            },
        ))
    }

    /// Get an API key by ID
    pub async fn get_by_id(&self, id: Uuid) -> Result<Option<ApiKey>, RepositoryError> {
        let row = retry_db!("get_api_key_by_id", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query_opt(
                    "SELECT * FROM api_keys WHERE id = $1 AND deleted_at IS NULL",
                    &[&id],
                )
                .await
                .map_err(map_db_error)
        })?;

        match row {
            Some(row) => Ok(Some(
                self.row_to_api_key(row)
                    .map_err(RepositoryError::DataConversionError)?,
            )),
            None => Ok(None),
        }
    }

    /// Validate an API key globally and return it if valid
    /// API keys are globally unique across all workspaces
    pub async fn validate(&self, key: &str) -> Result<Option<ApiKey>, RepositoryError> {
        let key_hash = hash_api_key(key);

        let row = retry_db!("validate_api_key", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            // One-shot typed query: one round trip, see repositories/mod.rs.
            client
                .query_typed_opt(
                    r#"
            SELECT ak.*
            FROM api_keys ak
            JOIN workspaces w ON w.id = ak.workspace_id
            JOIN organizations o ON o.id = w.organization_id
            WHERE ak.key_hash = $1
              AND ak.is_active = true
              AND ak.deleted_at IS NULL
              AND (ak.expires_at IS NULL OR ak.expires_at > NOW())
              AND w.is_active = true
              AND o.is_active = true
            "#,
                    &[(&key_hash, Type::VARCHAR)],
                )
                .await
                .map_err(map_db_error)
        })?;

        match row {
            Some(row) => {
                let api_key = self
                    .row_to_api_key(row)
                    .map_err(RepositoryError::DataConversionError)?;
                // Update last used timestamp
                let _ = self.update_last_used(api_key.id).await;
                Ok(Some(api_key))
            }
            None => Ok(None),
        }
    }

    /// Update the last used timestamp for an API key
    async fn update_last_used(&self, id: Uuid) -> Result<(), RepositoryError> {
        retry_db!("update_last_used_timestamp", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            // One-shot typed query: one round trip, see repositories/mod.rs.
            client
                .execute_typed(
                    "UPDATE api_keys SET last_used_at = NOW() WHERE id = $1",
                    &[(&id, Type::UUID)],
                )
                .await
                .map_err(map_db_error)
        })?;

        Ok(())
    }

    // Helper function to convert database row to ApiKey (without usage data)
    fn row_to_api_key(&self, row: tokio_postgres::Row) -> Result<ApiKey> {
        Ok(ApiKey {
            id: row.get("id"),
            key_hash: row.get("key_hash"),
            key_prefix: row.get("key_prefix"),
            name: row.get("name"),
            workspace_id: row.get("workspace_id"),
            created_by_user_id: row.get("created_by_user_id"),
            created_at: row.get("created_at"),
            expires_at: row
                .try_get::<_, Option<BoundedTimestamp>>("expires_at")?
                .map(|t| t.0),
            last_used_at: row.get("last_used_at"),
            is_active: row.get("is_active"),
            deleted_at: row.get("deleted_at"),
            spend_limit: row.get("spend_limit"),
            usage: 0, // Default to 0 when not fetched from JOIN
        })
    }

    // Helper function to convert database row to ApiKey (with usage data from JOIN)
    /// Get all active key hashes for Bloom Filter initialization
    pub async fn get_all_active_key_hashes(&self) -> Result<Vec<String>, RepositoryError> {
        let rows = retry_db!("get_all_active_key_hashes", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query(
                    r#"
                    SELECT key_hash FROM api_keys
                    WHERE is_active = true
                      AND deleted_at IS NULL
                      AND (expires_at IS NULL OR expires_at > NOW())
                    "#,
                    &[],
                )
                .await
                .map_err(map_db_error)
        })?;

        Ok(rows.into_iter().map(|row| row.get("key_hash")).collect())
    }

    /// Get key hashes created after a timestamp for incremental Bloom Filter updates
    pub async fn get_active_key_hashes_created_after(
        &self,
        timestamp: Timestamp,
    ) -> Result<Vec<String>, RepositoryError> {
        let rows = retry_db!("get_active_key_hashes_created_after", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query(
                    r#"
                    SELECT key_hash FROM api_keys
                    WHERE created_at > $1
                      AND is_active = true
                      AND deleted_at IS NULL
                      AND (expires_at IS NULL OR expires_at > NOW())
                    "#,
                    &[&timestamp],
                )
                .await
                .map_err(map_db_error)
        })?;

        Ok(rows.into_iter().map(|row| row.get("key_hash")).collect())
    }
}

// Implement the workspace service layer trait
#[async_trait]
impl services::workspace::ports::ApiKeyRepository for ApiKeyRepository {
    async fn validate(
        &self,
        api_key: String,
    ) -> Result<Option<services::workspace::ApiKey>, RepositoryError> {
        let maybe_api_key = self.validate(&api_key).await?;
        Ok(maybe_api_key.map(|db_api_key| db_apikey_to_workspace_service(None, db_api_key)))
    }

    async fn update_last_used(
        &self,
        id: services::workspace::ApiKeyId,
    ) -> Result<(), RepositoryError> {
        let uuid = Uuid::parse_str(&id.0)
            .context("Invalid UUID format")
            .map_err(RepositoryError::DataConversionError)?;
        self.update_last_used(uuid).await
    }

    async fn get_all_active_key_hashes(&self) -> Result<Vec<String>, RepositoryError> {
        self.get_all_active_key_hashes().await
    }

    async fn get_active_key_hashes_created_after(
        &self,
        timestamp: Timestamp,
    ) -> Result<Vec<String>, RepositoryError> {
        self.get_active_key_hashes_created_after(timestamp).await
    }
}

// Conversion function for workspace service
fn db_apikey_to_workspace_service(
    api_key: Option<String>,
    db_api_key: ApiKey,
) -> services::workspace::ApiKey {
    services::workspace::ApiKey {
        id: services::workspace::ApiKeyId(db_api_key.id.to_string()),
        key: api_key,
        key_prefix: db_api_key.key_prefix,
        name: db_api_key.name,
        workspace_id: services::workspace::WorkspaceId(db_api_key.workspace_id),
        created_by_user_id: services::auth::ports::UserId(db_api_key.created_by_user_id),
        created_at: db_api_key.created_at,
        expires_at: db_api_key.expires_at,
        last_used_at: db_api_key.last_used_at,
        is_active: db_api_key.is_active,
        deleted_at: db_api_key.deleted_at,
        spend_limit: db_api_key.spend_limit,
        usage: Some(db_api_key.usage), // Usage now comes from the database query
    }
}
