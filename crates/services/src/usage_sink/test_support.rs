//! Fixtures shared by tests that install the process-wide sink.

use std::sync::Arc;

use super::*;
use crate::metrics::capturing::CapturingMetricsService;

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

pub(crate) fn test_config(max_attempts: u32) -> UsageSinkConfig {
    UsageSinkConfig {
        max_attempts,
        queue_url: "queue-location".into(),
        credentials_url: "http://127.0.0.1:9912".into(),
        region: "us-east-1".into(),
    }
}

pub(crate) fn install_sink(max_attempts: u32) -> Installed {
    let guard = INSTALL_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let sink = Arc::new(MemorySink::default());
    let metrics = Arc::new(CapturingMetricsService::new());
    install_from_config(test_config(max_attempts), sink.clone(), metrics.clone());
    Installed {
        sink,
        metrics,
        _guard: guard,
    }
}
