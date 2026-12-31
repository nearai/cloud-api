use super::super::auth::ports::UserId;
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
    pub owner_id: Option<UserId>,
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
}

/// The organization setting that lists the models it may use.
pub const ALLOWED_MODELS_SETTING: &str = "allowed_models";
