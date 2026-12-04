use crate::responses::tools::WebSearchError;
use crate::responses::tools::{WebSearchParams, WebSearchProviderTrait};
use crate::service_usage::ports::{
    RecordServiceUsageWithPricingParams, ServiceUsageServiceTrait, SERVICE_NAME_WEB_SEARCH,
};
use crate::service_usage::ServiceUsageError;
use std::sync::Arc;
use tracing::{error, warn};
use uuid::Uuid;

pub const WEB_SEARCH_MAX_COUNT: u32 = 20;
pub const WEB_SEARCH_MAX_OFFSET: u32 = 9;

#[derive(Debug, Clone)]
pub struct WebSearchRequest {
    pub query: String,
    pub country: Option<String>,
    pub search_lang: Option<String>,
    pub ui_lang: Option<String>,
    pub count: Option<u32>,
    pub offset: Option<u32>,
    pub safesearch: Option<String>,
    pub freshness: Option<String>,
    pub text_decorations: Option<bool>,
    pub spellcheck: Option<bool>,
    pub units: Option<String>,
    pub extra_snippets: Option<bool>,
    pub summary: Option<bool>,
    pub result_filter: Option<String>,
    pub goggles: Option<String>,
    pub enable_rich_callback: Option<bool>,
    pub include_fetch_metadata: Option<bool>,
    pub operators: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct WebSearchUsageContext {
    pub organization_id: Uuid,
    pub workspace_id: Uuid,
    pub api_key_id: Uuid,
}

#[derive(Debug, Clone)]
pub struct WebSearchResultItem {
    pub title: String,
    pub url: String,
    pub description: String,
    pub published: Option<String>,
    pub site_name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct WebSearchResponse {
    pub query: String,
    pub result_count: u32,
    pub results: Vec<WebSearchResultItem>,
}

#[derive(Debug, thiserror::Error)]
pub enum WebSearchServiceError {
    #[error("Query parameter 'query' is required and cannot be empty")]
    EmptyQuery,
    #[error("Parameter 'count' must be between 1 and {WEB_SEARCH_MAX_COUNT}")]
    CountOutOfRange,
    #[error("Parameter 'offset' must be less than or equal to {WEB_SEARCH_MAX_OFFSET}")]
    OffsetOutOfRange,
    #[error("Web search is not configured")]
    NotConfigured,
    #[error("Web search request failed: {0}")]
    ProviderFailure(String),
    #[error("Failed to record service usage")]
    UsageRecordingFailed,
    #[error("Internal server error")]
    Internal,
}

#[derive(Clone)]
pub struct WebSearchService {
    provider: Arc<dyn WebSearchProviderTrait>,
    service_usage_service: Arc<dyn ServiceUsageServiceTrait + Send + Sync>,
}

impl WebSearchService {
    pub fn new(
        provider: Arc<dyn WebSearchProviderTrait>,
        service_usage_service: Arc<dyn ServiceUsageServiceTrait + Send + Sync>,
    ) -> Self {
        Self {
            provider,
            service_usage_service,
        }
    }

    pub async fn execute(
        &self,
        request: WebSearchRequest,
        usage: WebSearchUsageContext,
    ) -> Result<WebSearchResponse, WebSearchServiceError> {
        if request.query.trim().is_empty() {
            return Err(WebSearchServiceError::EmptyQuery);
        }
        if let Some(count) = request.count {
            if count == 0 || count > WEB_SEARCH_MAX_COUNT {
                return Err(WebSearchServiceError::CountOutOfRange);
            }
        }
        if let Some(offset) = request.offset {
            if offset > WEB_SEARCH_MAX_OFFSET {
                return Err(WebSearchServiceError::OffsetOutOfRange);
            }
        }

        let pricing = self
            .service_usage_service
            .get_active_service_pricing(SERVICE_NAME_WEB_SEARCH)
            .await
            .map_err(|err| {
                error!(?err, "Failed to get active web search service pricing");
                WebSearchServiceError::Internal
            })?;
        let Some((service_id, cost_per_unit)) = pricing else {
            return Err(WebSearchServiceError::NotConfigured);
        };

        let results = self
            .provider
            .search(WebSearchParams {
                query: request.query.clone(),
                country: request.country,
                search_lang: request.search_lang,
                ui_lang: request.ui_lang,
                count: request.count,
                offset: request.offset,
                safesearch: request.safesearch,
                freshness: request.freshness,
                text_decorations: request.text_decorations,
                spellcheck: request.spellcheck,
                units: request.units,
                extra_snippets: request.extra_snippets,
                summary: request.summary,
                result_filter: request.result_filter,
                goggles: request.goggles,
                enable_rich_callback: request.enable_rich_callback,
                include_fetch_metadata: request.include_fetch_metadata,
                operators: request.operators,
            })
            .await
            .map_err(|err| {
                warn!("Web search provider failure");
                let message = match err {
                    WebSearchError::WebSearchRequestFailed(message)
                    | WebSearchError::WebSearchResponseParsingFailed(message) => message,
                };
                WebSearchServiceError::ProviderFailure(message)
            })?;

        self.service_usage_service
            .record_service_usage_with_pricing(&RecordServiceUsageWithPricingParams {
                organization_id: usage.organization_id,
                workspace_id: usage.workspace_id,
                api_key_id: usage.api_key_id,
                service_id,
                cost_per_unit,
                quantity: 1,
                // One id per search: a repeated record of it is not charged twice.
                inference_id: Some(Uuid::new_v4()),
            })
            .await
            .map_err(|err| match err {
                ServiceUsageError::InternalError(_) => WebSearchServiceError::Internal,
                ServiceUsageError::ServiceNotFound(_) | ServiceUsageError::CostOverflow => {
                    WebSearchServiceError::UsageRecordingFailed
                }
            })?;

        Ok(WebSearchResponse {
            query: request.query,
            result_count: results.len() as u32,
            results: results
                .into_iter()
                .map(|result| WebSearchResultItem {
                    title: result.title,
                    url: result.url,
                    description: result.snippet,
                    published: None,
                    site_name: None,
                })
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::responses::tools::WebSearchResult;
    use std::sync::Mutex;

    struct Provider;

    #[async_trait::async_trait]
    impl WebSearchProviderTrait for Provider {
        async fn search(
            &self,
            _params: WebSearchParams,
        ) -> Result<Vec<WebSearchResult>, WebSearchError> {
            Ok(Vec::new())
        }
    }

    #[derive(Default)]
    struct Usage {
        recorded: Mutex<Vec<Option<Uuid>>>,
    }

    #[async_trait::async_trait]
    impl ServiceUsageServiceTrait for Usage {
        async fn get_active_service_pricing(
            &self,
            _service_name: &str,
        ) -> anyhow::Result<Option<(Uuid, i64)>> {
            Ok(Some((Uuid::new_v4(), 5)))
        }

        async fn record_service_usage_with_pricing(
            &self,
            params: &RecordServiceUsageWithPricingParams,
        ) -> Result<(), ServiceUsageError> {
            self.recorded.lock().unwrap().push(params.inference_id);
            Ok(())
        }
    }

    #[tokio::test]
    async fn each_search_records_usage_under_its_own_inference_id() {
        let usage = Arc::new(Usage::default());
        let service = WebSearchService::new(Arc::new(Provider), usage.clone());
        for _ in 0..2 {
            service
                .execute(
                    WebSearchRequest {
                        query: "q".to_string(),
                        country: None,
                        search_lang: None,
                        ui_lang: None,
                        count: None,
                        offset: None,
                        safesearch: None,
                        freshness: None,
                        text_decorations: None,
                        spellcheck: None,
                        units: None,
                        extra_snippets: None,
                        summary: None,
                        result_filter: None,
                        goggles: None,
                        enable_rich_callback: None,
                        include_fetch_metadata: None,
                        operators: None,
                    },
                    WebSearchUsageContext {
                        organization_id: Uuid::new_v4(),
                        workspace_id: Uuid::new_v4(),
                        api_key_id: Uuid::new_v4(),
                    },
                )
                .await
                .unwrap();
        }
        let recorded = usage.recorded.lock().unwrap();
        assert_eq!(recorded.len(), 2);
        assert!(recorded[0].is_some() && recorded[1].is_some());
        assert_ne!(recorded[0], recorded[1]);
    }
}
