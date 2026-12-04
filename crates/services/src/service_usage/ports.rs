use serde::{Deserialize, Serialize};
use utoipa::ToSchema;

/// Billing unit for platform services.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ServiceUnit {
    Request,
}

impl ServiceUnit {
    pub fn as_str(&self) -> &'static str {
        match self {
            ServiceUnit::Request => "request",
        }
    }
}

impl TryFrom<&str> for ServiceUnit {
    type Error = String;
    fn try_from(s: &str) -> Result<Self, Self::Error> {
        match s {
            "request" => Ok(ServiceUnit::Request),
            _ => Err(format!("Unknown service unit: {}", s)),
        }
    }
}
