use crate::{models::Workspace, pool::DbPool, repositories::utils::map_db_error, retry_db};
use anyhow::{Context, Result};
use async_trait::async_trait;
use services::common::RepositoryError;
use tokio_postgres::types::Type;
use uuid::Uuid;

pub struct WorkspaceRepository {
    pool: DbPool,
}

impl WorkspaceRepository {
    pub fn new(pool: DbPool) -> Self {
        Self { pool }
    }

    /// Get a workspace by ID
    pub async fn get_by_id(&self, id: Uuid) -> Result<Option<Workspace>, RepositoryError> {
        let row = retry_db!("get_workspace_by_id", {
            let client = self
                .pool
                .get()
                .await
                .context("Failed to get database connection")
                .map_err(RepositoryError::PoolError)?;

            client
                .query_opt(
                    "SELECT * FROM workspaces WHERE id = $1 AND is_active = true",
                    &[&id],
                )
                .await
                .map_err(map_db_error)
        })?;

        match row {
            Some(row) => Ok(Some(
                self.row_to_workspace(row)
                    .map_err(RepositoryError::DataConversionError)?,
            )),
            None => Ok(None),
        }
    }

    /// Helper function to convert database row to Workspace
    fn row_to_workspace(&self, row: tokio_postgres::Row) -> Result<Workspace> {
        Ok(Workspace {
            id: row.get("id"),
            name: row.get("name"),
            description: row.get("description"),
            organization_id: row.get("organization_id"),
            created_by_user_id: row.get("created_by_user_id"),
            created_at: row.get("created_at"),
            updated_at: row.get("updated_at"),
            is_active: row.get("is_active"),
            settings: row.get("settings"),
        })
    }

    /// Get workspace with organization info for API key validation
    /// This returns both workspace and organization data needed for auth
    pub async fn get_workspace_with_organization(
        &self,
        workspace_id: Uuid,
    ) -> Result<Option<(Workspace, crate::models::Organization)>, RepositoryError> {
        let row = retry_db!("get_workspace_with_organization", {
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
                SELECT
                    w.*,
                    o.id as org_id, o.name as org_name,
                    o.description as org_description, o.created_at as org_created_at,
                    o.updated_at as org_updated_at, o.is_active as org_is_active,
                    o.rate_limit as org_rate_limit, o.settings as org_settings,
                    o.request_priority as org_request_priority
                FROM workspaces w
                JOIN organizations o ON w.organization_id = o.id
                WHERE w.id = $1 AND w.is_active = true AND o.is_active = true
                "#,
                    &[(&workspace_id, Type::UUID)],
                )
                .await
                .map_err(map_db_error)
        })?;

        match row {
            Some(row) => {
                let workspace = Workspace {
                    id: row.get("id"),
                    name: row.get("name"),
                    description: row.get("description"),
                    organization_id: row.get("organization_id"),
                    created_by_user_id: row.get("created_by_user_id"),
                    created_at: row.get("created_at"),
                    updated_at: row.get("updated_at"),
                    is_active: row.get("is_active"),
                    settings: row.get("settings"),
                };

                let organization = crate::models::Organization {
                    request_priority: row.get("org_request_priority"),
                    id: row.get("org_id"),
                    name: row.get("org_name"),
                    description: row.get("org_description"),
                    created_at: row.get("org_created_at"),
                    updated_at: row.get("org_updated_at"),
                    is_active: row.get("org_is_active"),
                    rate_limit: row.get("org_rate_limit"),
                    settings: row.get("org_settings"),
                };

                Ok(Some((workspace, organization)))
            }
            None => Ok(None),
        }
    }
}

// Helper functions to convert database models to service domain models
fn db_organization_to_service_organization(
    db_organization: crate::models::Organization,
) -> services::organization::Organization {
    services::organization::Organization {
        request_priority: db_organization.request_priority,
        id: services::organization::ports::OrganizationId(db_organization.id),
        name: db_organization.name,
        description: db_organization.description,
        // NOTE: For workspace auth context, we use a placeholder owner_id
        // since the actual organization permissions are checked via membership
        // rather than direct owner checks. The real owner lookup requires
        // a database query which would make this function async.
        owner_id: services::auth::ports::UserId(uuid::Uuid::nil()),
        settings: db_organization.settings.unwrap_or_default(),
        is_active: db_organization.is_active,
        created_at: db_organization.created_at,
        updated_at: db_organization.updated_at,
    }
}

// Implement the workspace service layer trait
#[async_trait]
impl services::workspace::ports::WorkspaceRepository for WorkspaceRepository {
    async fn get_by_id(
        &self,
        workspace_id: services::workspace::WorkspaceId,
    ) -> Result<Option<services::workspace::Workspace>, RepositoryError> {
        match self.get_by_id(workspace_id.0).await? {
            Some(db_workspace) => Ok(Some(db_workspace_to_workspace_service(db_workspace))),
            None => Ok(None),
        }
    }

    async fn get_workspace_with_organization(
        &self,
        workspace_id: services::workspace::WorkspaceId,
    ) -> Result<
        Option<(
            services::workspace::Workspace,
            services::organization::Organization,
        )>,
        RepositoryError,
    > {
        match self.get_workspace_with_organization(workspace_id.0).await? {
            Some((db_workspace, db_organization)) => Ok(Some((
                db_workspace_to_workspace_service(db_workspace),
                db_organization_to_service_organization(db_organization),
            ))),
            None => Ok(None),
        }
    }
}

// Conversion function for workspace service
fn db_workspace_to_workspace_service(
    db_workspace: crate::models::Workspace,
) -> services::workspace::Workspace {
    services::workspace::Workspace {
        id: services::workspace::WorkspaceId(db_workspace.id),
        name: db_workspace.name,
        description: db_workspace.description,
        organization_id: services::organization::ports::OrganizationId(
            db_workspace.organization_id,
        ),
        created_by_user_id: services::auth::ports::UserId(db_workspace.created_by_user_id),
        created_at: db_workspace.created_at,
        updated_at: db_workspace.updated_at,
        is_active: db_workspace.is_active,
        settings: db_workspace.settings,
    }
}
