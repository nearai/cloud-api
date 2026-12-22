use crate::responses::{errors, models};
use async_trait::async_trait;
use futures::Stream;
use std::pin::Pin;

use crate::conversations::models::ConversationId;
use crate::workspace::WorkspaceId;
use crate::UserId;

#[async_trait]
pub trait ResponseRepositoryTrait: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    async fn create(
        &self,
        workspace_id: WorkspaceId,
        api_key_id: uuid::Uuid,
        request: models::CreateResponseRequest,
    ) -> anyhow::Result<models::ResponseObject>;

    async fn get_by_id(
        &self,
        id: models::ResponseId,
        workspace_id: WorkspaceId,
    ) -> anyhow::Result<Option<models::ResponseObject>>;

    async fn update(
        &self,
        id: models::ResponseId,
        workspace_id: WorkspaceId,
        output_message: Option<String>,
        status: models::ResponseStatus,
        usage: Option<serde_json::Value>,
    ) -> anyhow::Result<Option<models::ResponseObject>>;
}

#[async_trait]
pub trait ResponseItemRepositoryTrait: Send + Sync {
    async fn create(
        &self,
        response_id: models::ResponseId,
        api_key_id: uuid::Uuid,
        conversation_id: Option<ConversationId>,
        item: models::ResponseOutputItem,
    ) -> anyhow::Result<models::ResponseOutputItem>;
    /// Get a response item by ID, constrained to the given workspace.
    ///
    /// Returns `None` for unknown items and for items owned by another
    /// workspace so the two cases are indistinguishable to callers.
    async fn get_by_id(
        &self,
        id: models::ResponseItemId,
        workspace_id: WorkspaceId,
    ) -> anyhow::Result<Option<models::ResponseOutputItem>>;
    async fn list_by_response(
        &self,
        response_id: models::ResponseId,
    ) -> anyhow::Result<Vec<models::ResponseOutputItem>>;
}

#[allow(clippy::too_many_arguments)]
#[async_trait]
pub trait ResponseServiceTrait: Send + Sync {
    async fn create_response_stream(
        &self,
        request: models::CreateResponseRequest,
        user_id: UserId,
        api_key_id: String,
        request_id: uuid::Uuid,
        organization_id: uuid::Uuid,
        workspace_id: uuid::Uuid,
        request_priority: inference_providers::models::RequestPriority,
        body_hash: String,
        signing_algo: Option<String>,
        client_pub_key: Option<String>,
        model_pub_key: Option<String>,
        encryption_version: Option<String>,
    ) -> Result<
        Pin<Box<dyn Stream<Item = models::ResponseStreamEvent> + Send>>,
        errors::ResponseError,
    >;
}
