use crate::models::{
    CreateOrganizationRequest as DbCreateOrganizationRequest, Organization as DbOrganization,
};
use crate::pool::DbPool;
use crate::repositories::utils::map_db_error;
use crate::retry_db;
use anyhow::{Context, Result};
use async_trait::async_trait;
use jiff::Timestamp;
use services::auth::ports::UserId;
use services::common::RepositoryError;
use services::organization::ports::*;
use tokio_postgres::types::Type;
use tracing::debug;
use uuid::Uuid;

pub struct PgOrganizationRepository {
    pool: DbPool,
}

impl PgOrganizationRepository {
    pub fn new(pool: DbPool) -> Self {
        Self { pool }
    }

    /// Get the owner of an organization by looking up the owner role in organization_members
    async fn get_organization_owner(&self, org_id: Uuid) -> Result<Option<Uuid>> {
        let row = retry_db!("get_organization_owner", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query_opt(
                    "SELECT user_id FROM organization_members WHERE organization_id = $1 AND role = 'owner'",
                    &[&org_id],
                )
                .await
                .map_err(map_db_error)
        })?;

        Ok(row.map(|r| r.get("user_id")))
    }

    /// Convert database Organization to domain Organization
    async fn db_to_domain_organization(&self, db_org: DbOrganization) -> Result<Organization> {
        let owner_id = self
            .get_organization_owner(db_org.id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Organization has no owner: {}", db_org.id))?;

        self.db_to_domain_organization_with_owner(db_org, owner_id)
    }

    fn db_to_domain_organization_with_owner(
        &self,
        db_org: DbOrganization,
        owner_id: Uuid,
    ) -> Result<Organization> {
        Ok(Organization {
            request_priority: db_org.request_priority,
            id: OrganizationId::from(db_org.id),
            name: db_org.name,
            description: db_org.description,
            owner_id: UserId::from(owner_id),
            settings: db_org.settings.unwrap_or_default(),
            is_active: db_org.is_active,
            created_at: db_org.created_at,
            updated_at: db_org.updated_at,
        })
    }

    /// Create a new organization and add creator as owner - internal method
    async fn create_internal(
        &self,
        request: DbCreateOrganizationRequest,
        creator_user_id: Uuid,
    ) -> Result<DbOrganization, RepositoryError> {
        let id = Uuid::new_v4();

        let row = retry_db!("create_organization_with_owner", {
            let now = Timestamp::now();
            let mut client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            let transaction = client
                .transaction()
                .await
                .context("Failed to start transaction")
                .map_err(RepositoryError::DatabaseError)?;

            // Create the organization
            let row = transaction
                .query_one(
                    r#"
            INSERT INTO organizations (
                id, name, description,
                created_at, updated_at, is_active
            )
            VALUES ($1, $2, $3, $4, $5, true)
            RETURNING *
            "#,
                    &[&id, &request.name, &request.description, &now, &now],
                )
                .await
                .map_err(map_db_error)?;

            // Add creator as owner
            transaction
                .execute(
                    r#"
            INSERT INTO organization_members (organization_id, user_id, role, joined_at)
            VALUES ($1, $2, 'owner', $3)
            "#,
                    &[&id, &creator_user_id, &now],
                )
                .await
                .map_err(map_db_error)?;

            transaction.commit().await.map_err(map_db_error)?;

            Ok(row)
        })?;

        debug!(
            "Created organization: {} with owner: {}",
            id, creator_user_id
        );
        self.row_to_db_organization(row)
            .map_err(RepositoryError::DataConversionError)
    }

    /// Get an organization by ID - internal method
    async fn get_by_id_internal(
        &self,
        id: Uuid,
    ) -> Result<Option<DbOrganization>, RepositoryError> {
        let row = retry_db!("get_organization_by_id", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query_opt(
                    "SELECT * FROM organizations WHERE id = $1 AND is_active = true",
                    &[&id],
                )
                .await
                .map_err(map_db_error)
        })?;

        match row {
            Some(row) => Ok(Some(
                self.row_to_db_organization(row)
                    .map_err(RepositoryError::DataConversionError)?,
            )),
            None => Ok(None),
        }
    }

    /// Get an organization by name - internal method
    async fn get_by_name_internal(
        &self,
        name: &str,
    ) -> Result<Option<DbOrganization>, RepositoryError> {
        let row = retry_db!("get_organization_by_name", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query_opt(
                    "SELECT * FROM organizations WHERE name = $1 AND is_active = true",
                    &[&name],
                )
                .await
                .map_err(map_db_error)
        })?;

        match row {
            Some(row) => Ok(Some(
                self.row_to_db_organization(row)
                    .map_err(RepositoryError::DataConversionError)?,
            )),
            None => Ok(None),
        }
    }

    // Helper function to convert database row to Organization
    fn row_to_db_organization(&self, row: tokio_postgres::Row) -> anyhow::Result<DbOrganization> {
        Ok(DbOrganization {
            request_priority: row.try_get("request_priority")?,
            id: row.try_get("id")?,
            name: row.try_get("name")?,
            description: row.try_get("description")?,
            created_at: row.try_get("created_at")?,
            updated_at: row.try_get("updated_at")?,
            is_active: row.try_get("is_active")?,
            rate_limit: row.try_get("rate_limit")?,
            settings: row.try_get("settings")?,
        })
    }

    // Helper function to convert database row to OrganizationMember
}

#[async_trait]
impl OrganizationRepository for PgOrganizationRepository {
    async fn create(
        &self,
        request: CreateOrganizationRequest,
        creator_user_id: Uuid,
    ) -> Result<Organization, RepositoryError> {
        let db_request = DbCreateOrganizationRequest {
            name: request.name.clone(),
            description: request.description,
        };

        let db_org = self.create_internal(db_request, creator_user_id).await?;
        self.db_to_domain_organization(db_org)
            .await
            .map_err(RepositoryError::DataConversionError)
    }

    async fn get_by_id(&self, id: Uuid) -> Result<Option<Organization>, RepositoryError> {
        match self.get_by_id_internal(id).await? {
            Some(db_org) => Ok(Some(
                self.db_to_domain_organization(db_org)
                    .await
                    .map_err(RepositoryError::DataConversionError)?,
            )),
            None => Ok(None),
        }
    }

    async fn get_by_name(&self, name: &str) -> Result<Option<Organization>, RepositoryError> {
        match self.get_by_name_internal(name).await? {
            Some(db_org) => Ok(Some(
                self.db_to_domain_organization(db_org)
                    .await
                    .map_err(RepositoryError::DataConversionError)?,
            )),
            None => Ok(None),
        }
    }
}

// Implementation of OrganizationConcurrentLimitRepository for completions service
#[async_trait]
impl services::completions::ports::OrganizationConcurrentLimitRepository
    for PgOrganizationRepository
{
    async fn get_concurrent_limit(&self, org_id: Uuid) -> Result<Option<u32>> {
        let row = retry_db!("get_organization_concurrent_limit", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            // One-shot typed query: one round trip, see repositories/mod.rs.
            client
                .query_typed_opt(
                    "SELECT rate_limit FROM organizations WHERE id = $1 AND is_active = true",
                    &[(&org_id, Type::UUID)],
                )
                .await
                .map_err(map_db_error)
        })?;

        // Use try_from for safe i32 -> u32 conversion
        // Negative values will become None, falling back to default limit
        Ok(row.and_then(|r| {
            r.get::<_, Option<i32>>("rate_limit")
                .and_then(|v| u32::try_from(v).ok())
        }))
    }
}
