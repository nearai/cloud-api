use super::super::auth::ports::UserId;
use super::super::common::RepositoryError;
use anyhow::Result;
use async_trait::async_trait;
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct OrganizationId(pub Uuid);

impl From<Uuid> for OrganizationId {
    fn from(uuid: Uuid) -> Self {
        OrganizationId(uuid)
    }
}

impl std::fmt::Display for OrganizationId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Organization {
    /// Operator-controlled scheduler priority. Never accepted from or exposed in JSON.
    #[serde(skip)]
    pub request_priority: inference_providers::models::RequestPriority,
    pub id: OrganizationId,
    pub name: String,
    pub description: Option<String>,
    pub owner_id: UserId,
    pub settings: serde_json::Value,
    pub is_active: bool,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

impl Organization {
    /// Effective organization fallback policy. Missing or malformed legacy
    /// values preserve the platform's existing fallback-enabled behavior.
    pub fn fallback_enabled(&self) -> bool {
        self.settings
            .get("fallback_enabled")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true)
    }

    /// The models this organization's owners and admins allow it to use
    /// (`allowed_models`, canonical names). `None`: every model.
    ///
    /// The validated write path is `PATCH /v1/organizations/{org_id}/settings`.
    /// A stored value that is not a list of strings, which only a full
    /// settings `PUT` can write, allows no model: the filter fails closed.
    pub fn allowed_models(&self) -> Option<std::collections::HashSet<String>> {
        match self.settings.get(ALLOWED_MODELS_SETTING) {
            None | Some(serde_json::Value::Null) => None,
            Some(serde_json::Value::Array(entries)) => {
                let names: Option<std::collections::HashSet<String>> = entries
                    .iter()
                    .map(|entry| entry.as_str().map(str::to_string))
                    .collect();
                Some(names.unwrap_or_else(|| {
                    tracing::warn!(
                        organization_id = %self.id,
                        "allowed_models setting has entries that are not model names; allowing no model"
                    );
                    std::collections::HashSet::new()
                }))
            }
            Some(_) => {
                tracing::warn!(
                    organization_id = %self.id,
                    "allowed_models setting is not a list; allowing no model"
                );
                Some(std::collections::HashSet::new())
            }
        }
    }

    /// The models whose long-context tier this organization turned off
    /// (`long_context_disabled_models`, canonical names). Absent, `null` or
    /// an empty list: none.
    ///
    /// A stored value that is not a list of strings turns it off for every
    /// model: the setting fails closed.
    pub fn long_context_disabled_models(&self) -> LongContextDisabledModels {
        LongContextDisabledModels::from_settings(self.id.0, Some(&self.settings))
    }
}

/// The organization setting that lists the models it may use.
pub const ALLOWED_MODELS_SETTING: &str = "allowed_models";

/// The organization setting that lists the models whose long-context tier
/// it turned off.
pub const LONG_CONTEXT_DISABLED_MODELS_SETTING: &str = "long_context_disabled_models";

/// Parsed `long_context_disabled_models` setting
/// ([`Organization::long_context_disabled_models`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum LongContextDisabledModels {
    /// No model: the setting is absent, `null` or an empty list.
    #[default]
    None,
    /// These canonical model names.
    Models(std::collections::HashSet<String>),
    /// Every model: the stored value is malformed.
    All,
}

impl LongContextDisabledModels {
    /// Parse the setting from an organization's settings (`None`: no
    /// settings). See [`Organization::long_context_disabled_models`].
    pub fn from_settings(organization_id: Uuid, settings: Option<&serde_json::Value>) -> Self {
        match settings.and_then(|settings| settings.get(LONG_CONTEXT_DISABLED_MODELS_SETTING)) {
            None | Some(serde_json::Value::Null) => Self::None,
            Some(serde_json::Value::Array(entries)) => {
                let names: Option<std::collections::HashSet<String>> = entries
                    .iter()
                    .map(|entry| entry.as_str().map(str::to_string))
                    .collect();
                match names {
                    Some(names) if names.is_empty() => Self::None,
                    Some(names) => Self::Models(names),
                    None => {
                        tracing::warn!(
                            %organization_id,
                            "long_context_disabled_models setting has entries that are not model names; long context is off for every model"
                        );
                        Self::All
                    }
                }
            }
            Some(_) => {
                tracing::warn!(
                    %organization_id,
                    "long_context_disabled_models setting is not a list; long context is off for every model"
                );
                Self::All
            }
        }
    }

    /// Whether the organization turned the long-context tier of `model_name`
    /// (canonical) off.
    pub fn contains(&self, model_name: &str) -> bool {
        match self {
            Self::None => false,
            Self::Models(names) => names.contains(model_name),
            Self::All => true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrganizationMember {
    pub organization_id: OrganizationId,
    pub user_id: UserId,
    pub role: MemberRole,
    pub joined_at: Timestamp,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum MemberRole {
    Owner,
    Admin,
    Member,
}

impl MemberRole {}

impl std::fmt::Display for MemberRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemberRole::Owner => write!(f, "owner"),
            MemberRole::Admin => write!(f, "admin"),
            MemberRole::Member => write!(f, "member"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CreateOrganizationRequest {
    pub name: String,
    pub description: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AddOrganizationMemberRequest {
    pub user_id: Uuid,
    pub role: MemberRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoveOrganizationMemberResult {
    Removed,
    NotFound,
    Unauthorized,
    LastOwner,
}

#[cfg_attr(any(test, feature = "test-mocks"), mockall::automock)]
#[async_trait]
pub trait OrganizationRepository: Send + Sync {
    async fn get_by_id(&self, id: Uuid) -> Result<Option<Organization>, RepositoryError>;
}
