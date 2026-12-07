//! Local copies of response shapes the e2e tests assert on, and the rows that setup helpers
//! return for resources created by direct database seeding.

use jiff::Timestamp;
use serde::{Deserialize, Serialize};

/// An organization created by seeding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrganizationResponse {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub owner_id: String,
    pub settings: serde_json::Value,
    pub is_active: bool,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
}

/// A workspace read back by seeding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceResponse {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub organization_id: String,
    pub created_by_user_id: String,
    pub created_at: Timestamp,
    pub updated_at: Timestamp,
    pub is_active: bool,
    pub settings: Option<serde_json::Value>,
}

/// An API key created by seeding; `key` holds the secret returned at creation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeyResponse {
    pub id: String,
    pub name: Option<String>,
    pub key: Option<String>,
    pub key_prefix: String,
    pub workspace_id: String,
    pub created_by_user_id: String,
    pub created_at: Timestamp,
    pub last_used_at: Option<Timestamp>,
    pub expires_at: Option<Timestamp>,
    pub spend_limit: Option<api::models::DecimalPrice>,
    pub is_active: bool,
    pub deleted_at: Option<Timestamp>,
    pub usage: Option<api::models::DecimalPrice>,
}

/// Local copy of the organization limits history shape (the admin route that returned it is gone).
#[derive(Debug)]
pub struct LimitsHistoryResponse {
    pub history: Vec<LimitsHistoryEntry>,
}

#[derive(Debug)]
pub struct LimitsHistoryEntry {
    pub credit_type: String,
    pub source: Option<String>,
    pub spend_limit: LimitAmount,
    pub effective_until: Option<String>,
}

#[derive(Debug)]
pub struct LimitAmount {
    pub amount: i64,
}
