//! The app under test: the production router built with no database pool, a cloud-platform
//! client pointed at [`MockCp`], mock inference providers and an in-memory usage queue.
//!
//! The database handle is `DbPool::uninitialized()`, so any code path that still reads or
//! writes PostgreSQL fails with a closed-pool error instead of passing by accident. That
//! failure is the signal for a remaining coupling to cloud-platform.

use crate::common::{test_config, E2E_QWEN_MODEL_NAME};
use crate::cp::{key, CatalogModelFixture, GrantFixture, MockCp};
use api::cloud_platform::CloudPlatform;
use api::middleware::authorize::AuthorizeConfig;
use database::cp_client::{CpClient, CpClientConfig};
use database::{Database, DbPool};
use services::metrics::capturing::CapturingMetricsService;
use services::usage_sink::{install_from_config, MemorySink, UsageSinkConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub use crate::common::MOCK_USER_AGENT;

/// Input and output prices (nano-dollars per token) of the default test model.
pub const QWEN_INPUT_COST: i64 = 1_000_000;
pub const QWEN_OUTPUT_COST: i64 = 2_000_000;

/// How the stack is built; the defaults suit most tests.
pub struct StackOptions {
    pub client: CpClientConfig,
    pub authorize_timeout: Duration,
    pub models: Vec<CatalogModelFixture>,
    /// Serve the Anthropic `/v1/messages` route (off by default in the service).
    pub enable_anthropic_messages: bool,
    pub enable_ohttp: bool,
}

impl Default for StackOptions {
    fn default() -> Self {
        Self {
            client: CpClientConfig {
                // A loopback mock answers in microseconds; a slow answer is injected on purpose.
                read_timeout: Duration::from_millis(500),
                write_timeout: Duration::from_millis(500),
                ..CpClientConfig::default()
            },
            authorize_timeout: Duration::from_millis(500),
            enable_anthropic_messages: false,
            enable_ohttp: false,
            models: vec![CatalogModelFixture::listed(
                E2E_QWEN_MODEL_NAME,
                QWEN_INPUT_COST,
                QWEN_OUTPUT_COST,
            )],
        }
    }
}

pub struct Stack {
    pub server: axum_test::TestServer,
    pub cp: MockCp,
    pub pool: Arc<services::inference_provider_pool::InferenceProviderPool>,
    pub provider: Arc<inference_providers::mock::MockProvider>,
    pub usage: Arc<MemorySink>,
    pub metrics: Arc<CapturingMetricsService>,
}

impl Stack {
    pub async fn start() -> Self {
        Self::start_with(StackOptions::default()).await
    }

    pub async fn start_with(options: StackOptions) -> Self {
        let cp = MockCp::start().await;
        cp.catalog(&options.models).await;
        cp.accept_signature_writes().await;
        Self::build(cp, options).await
    }

    /// The stack over a [`MockCp`] the caller has already prepared.
    pub async fn build(cp: MockCp, options: StackOptions) -> Self {
        // The usage queue, the "cloud-platform configured" flag and the tracing subscriber are
        // process-wide, so a second stack in one process would silently share them.
        static BUILT: AtomicBool = AtomicBool::new(false);
        assert!(
            !BUILT.swap(true, Ordering::SeqCst),
            "a second Stack was built in this process. This tier needs one test per process: \
             run `cargo nextest run -p api --test e2e_mock_cp` (plain `cargo test` runs the \
             tests of one binary as threads of one process)"
        );
        // Attestation signs with in-process keys instead of the TEE guest agent.
        std::env::set_var("DEV", "1");
        let mut config = test_config();
        let listener = if options.enable_ohttp {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            config.server.ohttp_enabled = true;
            config.server.port = listener.local_addr().unwrap().port();
            Some(listener)
        } else {
            None
        };
        config.external_providers.enable_anthropic_messages = options.enable_anthropic_messages;
        let metrics = Arc::new(CapturingMetricsService::new());

        // The usage queue is process-wide: the tier runs under nextest, one test per process.
        let usage = Arc::new(MemorySink::default());
        install_from_config(
            UsageSinkConfig {
                max_attempts: 1,
                queue_url: "queue-location".into(),
                credentials_url: "http://127.0.0.1:9".into(),
                region: "us-east-1".into(),
            },
            usage.clone(),
            metrics.clone(),
        );

        let database = Arc::new(Database::new(DbPool::uninitialized()));
        let auth = api::init_auth_services(database.clone(), &config);
        let (pool, provider) = api::init_inference_providers_with_mocks(&config).await;

        let client = Arc::new(
            CpClient::new(
                &cp.uri(),
                Some(key("service")),
                &options.client,
                Some(metrics.clone()),
            )
            .expect("mock cloud-platform client"),
        );
        let cloud_platform = CloudPlatform {
            client,
            catalog_ttl: options.client.catalog_ttl,
            catalog_max_stale: options.client.catalog_max_stale,
            check_api_key_ttl: options.client.check_api_key_ttl,
        };
        let services = api::init_domain_services_with_cloud_platform(
            database.clone(),
            &config,
            auth.organization_service.clone(),
            pool.clone(),
            metrics.clone(),
            None,
            Some(cloud_platform),
            &AuthorizeConfig {
                timeout: options.authorize_timeout,
            },
        )
        .await;
        let router = api::build_app_with_config_and_options(
            database,
            auth,
            services,
            Arc::new(config),
            api::AppBuildOptions {
                start_database_encryption_recovery: false,
                start_usage_budget_expiry: false,
            },
        );
        if let Some(listener) = listener {
            let loopback = router.clone();
            tokio::spawn(async move { axum::serve(listener, loopback).await.unwrap() });
        }
        Self {
            server: axum_test::TestServer::new(router),
            cp,
            pool,
            provider,
            usage,
            metrics,
        }
    }

    /// A key the platform accepts, with a fresh tenant behind it.
    pub async fn tenant(&self, label: &str) -> (String, GrantFixture) {
        let api_key = key(label);
        let grant = GrantFixture::tenant();
        self.cp.grant(&api_key, &grant).await;
        (api_key, grant)
    }

    pub fn chat(&self, api_key: &str, body: serde_json::Value) -> axum_test::TestRequest {
        self.server
            .post("/v1/chat/completions")
            .add_header("Authorization", format!("Bearer {api_key}"))
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(&body)
    }

    /// The usage messages published so far, once at least `count` have arrived (a streamed
    /// record is written after the response ends).
    pub async fn published(&self, count: usize) -> Vec<serde_json::Value> {
        for _ in 0..200 {
            let sent = self.usage.sent();
            if sent.len() >= count {
                return sent
                    .iter()
                    .map(|b| serde_json::from_str(b).unwrap())
                    .collect();
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!(
            "expected {count} usage messages, got {}",
            self.usage.sent().len()
        );
    }

    /// The usage messages published, once exactly `count` have arrived and no more follow.
    /// A streamed record is written after the response ends, so this waits for it; unlike
    /// [`Self::published`] it fails on a missing event and on an extra one.
    pub async fn published_exactly(&self, count: usize) -> Vec<serde_json::Value> {
        let events = self.published(count).await;
        // A late extra event would be a record the test did not expect.
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(
            self.usage.sent().len(),
            count,
            "expected exactly {count} usage messages"
        );
        events
    }
}
