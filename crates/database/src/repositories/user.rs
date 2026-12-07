use crate::pool::DbPool;
use crate::repositories::utils::map_db_error;
use crate::{models::User, retry_db};
use anyhow::{Context, Result};
use async_trait::async_trait;
use services::common::RepositoryError;
use uuid::Uuid;

pub struct UserRepository {
    pool: DbPool,
}

impl UserRepository {
    pub fn new(pool: DbPool) -> Self {
        Self { pool }
    }

    /// Get a user by ID
    pub async fn get_by_id(&self, id: Uuid) -> Result<Option<User>> {
        let row = retry_db!("get_user_by_id", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query_opt(
                    "SELECT * FROM users WHERE id = $1 AND is_active = true",
                    &[&id],
                )
                .await
                .map_err(map_db_error)
        })?;

        match row {
            Some(row) => Ok(Some(self.row_to_user(row)?)),
            None => Ok(None),
        }
    }

    // Helper function to convert database row to User
    fn row_to_user(&self, row: tokio_postgres::Row) -> Result<User> {
        Ok(User {
            id: row.get("id"),
            email: row.get("email"),
            username: row.get("username"),
            display_name: row.get("display_name"),
            avatar_url: row.get("avatar_url"),
            created_at: row.get("created_at"),
            updated_at: row.get("updated_at"),
            last_login_at: row.get("last_login_at"),
            is_active: row.get("is_active"),
            auth_provider: row.get("auth_provider"),
            provider_user_id: row.get("provider_user_id"),
            tokens_revoked_at: row.get("tokens_revoked_at"),
            contact_email: row.get("contact_email"),
            contact_email_verified_at: row.get("contact_email_verified_at"),
            email_opt_in_at: row.get("email_opt_in_at"),
        })
    }
}

// Convert database User to service User
fn db_user_to_service_user(db_user: User) -> services::auth::User {
    services::auth::User {
        id: services::auth::UserId(db_user.id),
        email: db_user.email,
        username: db_user.username,
        display_name: db_user.display_name,
        avatar_url: db_user.avatar_url,
        auth_provider: db_user.auth_provider,
        provider_user_id: db_user.provider_user_id,
        role: services::auth::UserRole::User, // TODO: Map from db_user if roles are added
        is_active: db_user.is_active,
        last_login: db_user.last_login_at,
        created_at: db_user.created_at,
        updated_at: db_user.updated_at,
        tokens_revoked_at: db_user.tokens_revoked_at,
        contact_email: db_user.contact_email,
        contact_email_verified_at: db_user.contact_email_verified_at,
        email_opt_in_at: db_user.email_opt_in_at,
    }
}

// Implement the service trait
#[async_trait]
impl services::auth::UserRepository for UserRepository {
    async fn get_by_id(
        &self,
        id: services::auth::UserId,
    ) -> anyhow::Result<Option<services::auth::User>> {
        let maybe_user = self.get_by_id(id.0).await?;
        Ok(maybe_user.map(db_user_to_service_user))
    }
}
