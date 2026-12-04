use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::conversations::models::ConversationId;

/// Result from a file search
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileSearchResult {
    pub file_id: String,
    pub file_name: String,
    pub content: String,
    pub relevance_score: f32,
}

#[derive(Debug, thiserror::Error)]
pub enum FileSearchError {
    #[error("File search failed: {0}")]
    FileSearchFailed(String),
}

/// File search provider trait
#[async_trait]
pub trait FileSearchProviderTrait: Send + Sync {
    /// Search files within a conversation
    async fn search_conversation_files(
        &self,
        conversation_id: ConversationId,
        query: String,
    ) -> Result<Vec<FileSearchResult>, FileSearchError>;
}
