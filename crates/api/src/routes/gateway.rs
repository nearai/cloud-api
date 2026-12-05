use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

/// Response from the check_api_key endpoint.
///
/// `organization_id`, `workspace_id`, and `api_key_id` are returned so
/// downstream gateways (e.g. inference-proxy) have a server-side
/// authoritative subject identity and don't have to trust caller-supplied
/// headers when populating logs / usage records / billing reports. In
/// particular, this lets a trusted gateway report usage to cloud-api with
/// a shared service token instead of forwarding the user's `sk-…`.
#[derive(Debug, Serialize, Deserialize, ToSchema)]
pub struct CheckApiKeyResponse {
    /// Whether the API key is valid and authorized
    pub valid: bool,
    /// Organization the API key belongs to
    pub organization_id: String,
    /// Workspace the API key belongs to
    pub workspace_id: String,
    /// UUID of the API key itself. Used by trusted gateways to attribute
    /// per-key usage rows without holding the raw `sk-…` value.
    pub api_key_id: String,
}
