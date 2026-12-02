//! Fixtures shared by tests that install the process-wide sink.

use std::sync::Arc;

use uuid::Uuid;

use super::*;
use crate::metrics::capturing::CapturingMetricsService;
use crate::usage::budget::policy::AdmissionMode;

pub(crate) struct Modes(pub Option<AdmissionMode>);
impl AdmissionModes for Modes {
    fn mode(&self, _: Uuid) -> Option<AdmissionMode> {
        self.0
    }
}

pub(crate) struct FixedModel;
#[async_trait::async_trait]
impl crate::usage::ModelRepository for FixedModel {
    async fn get_model_by_name(
        &self,
        _: &str,
    ) -> anyhow::Result<Option<crate::usage::ports::ModelPricing>> {
        Ok(None)
    }
    async fn get_model_by_id(
        &self,
        id: Uuid,
    ) -> anyhow::Result<Option<crate::usage::ports::ModelPricing>> {
        Ok(Some(crate::usage::ports::ModelPricing {
            id,
            model_name: "canonical-model".to_string(),
            input_cost_per_token: 1,
            output_cost_per_token: 1,
            cost_per_image: 0,
            cache_read_cost_per_token: None,
            text_pricing: None,
        }))
    }
}

pub struct Installed {
    pub sink: Arc<MemorySink>,
    pub metrics: Arc<CapturingMetricsService>,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Drop for Installed {
    fn drop(&mut self) {
        uninstall();
    }
}

pub(crate) fn install_sink(max_attempts: u32, mode: Option<AdmissionMode>) -> Installed {
    let guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let sink = Arc::new(MemorySink::default());
    let metrics = Arc::new(CapturingMetricsService::new());
    install_from_config(
        UsageSinkConfig {
            mode: SinkMode::Sqs,
            orgs: OrgSelection::All,
            max_attempts,
            queue_url: Some("queue-location".into()),
            credentials_url: None,
            region: None,
        },
        sink.clone(),
        Arc::new(FixedModel),
        Some(Arc::new(Modes(mode)) as Arc<dyn AdmissionModes>),
        metrics.clone(),
    )
    .unwrap();
    Installed {
        sink,
        metrics,
        _guard: guard,
    }
}
