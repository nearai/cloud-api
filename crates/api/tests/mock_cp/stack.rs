//! The app under test: the production router built with no database pool, a cloud-platform
//! client pointed at [`MockCp`], mock inference providers and an in-memory usage queue.
//!
//! The server has no database: everything it reads comes from cloud-platform.

use crate::common::{test_config, E2E_QWEN_MODEL_NAME};
use crate::cp::{default_runtime_config, key, CatalogModelFixture, GrantFixture, MockCp};
use api::cloud_platform::CloudPlatform;
use api::middleware::authorize::AuthorizeConfig;
use cp_client::{CpClient, CpClientConfig};
use inference_providers::MockProvider;
use services::metrics::capturing::CapturingMetricsService;
use services::usage_sink::{install_from_config, Destination, MemorySink, UsageSinkConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub use crate::common::MOCK_USER_AGENT;

/// Input and output prices (nano-dollars per token) of the default test model.
pub const QWEN_INPUT_COST: i64 = 1_000_000;
pub const QWEN_OUTPUT_COST: i64 = 2_000_000;

/// How the stack is built; the defaults suit most tests.
pub struct StackOptions {
    pub pq_access: config::PqAccess,
    pub client: CpClientConfig,
    pub authorize_timeout: Duration,
    pub models: Vec<CatalogModelFixture>,
    /// Serve the Anthropic `/v1/messages` route (off by default in the service).
    pub enable_anthropic_messages: bool,
    /// The service token of the `/v1/internal/*` routes; they answer 503 without one.
    pub internal_usage_token: Option<String>,
    /// How the runtime configuration is first loaded and retried while nothing has loaded.
    pub runtime_config: cp_client::RuntimeConfigOptions,
    /// How long a route waits for its usage record before it responds.
    pub usage_recording_limit: Duration,
}

impl Default for StackOptions {
    fn default() -> Self {
        Self {
            pq_access: config::PqAccess {
                enabled: true,
                organizations: None,
            },
            client: CpClientConfig {
                // A loopback mock answers in microseconds; a slow answer is injected on purpose.
                read_timeout: Duration::from_millis(500),
                write_timeout: Duration::from_millis(500),
                ..CpClientConfig::default()
            },
            authorize_timeout: Duration::from_millis(500),
            enable_anthropic_messages: false,
            internal_usage_token: None,
            usage_recording_limit: api::routes::api::USAGE_RECORDING_LIMIT,
            // Quick, so a stack whose first load fails becomes ready within a test's wait.
            runtime_config: cp_client::RuntimeConfigOptions {
                request_deadline: Duration::from_secs(2),
                initial_attempts: 2,
                initial_pause: Duration::from_millis(20),
                not_ready_retry: Duration::from_millis(100),
                poll_interval_override: None,
            },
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
    router: axum::Router,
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

    /// [`Self::start`] with the short admit limits a service has by default, for a test in
    /// which the platform answers too slowly.
    pub async fn start_with_short_admit_limits() -> Self {
        let options = StackOptions::default();
        let cp = MockCp::start().await;
        let mut doc = default_runtime_config();
        doc["client"]["admit_attempt_timeout_ms"] = 100.into();
        doc["client"]["admit_total_budget_ms"] = 300.into();
        cp.runtime_config.serve(doc);
        cp.catalog(&options.models).await;
        cp.accept_signature_writes().await;
        Self::build(cp, options).await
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
        config.pq_access = options.pq_access;
        config.external_providers.enable_anthropic_messages = options.enable_anthropic_messages;
        config.internal_usage_token = options.internal_usage_token.clone();
        let metrics = Arc::new(CapturingMetricsService::new());

        // The usage destination is process-wide: the tier runs under nextest, one test per
        // process. One in-memory sink stands in for the topics and the spill queue.
        let usage = Arc::new(MemorySink::default());
        install_from_config(
            UsageSinkConfig {
                max_attempts: 1,
                topics: services::usage_sink::TopicArns {
                    usage: "usage-topic".into(),
                    usage_priority: "usage-priority-topic".into(),
                },
                spill_queue_url: "spill-location".into(),
                credentials_url: "http://127.0.0.1:9".into(),
                region: "us-east-1".into(),
                test_endpoint_url: None,
                producer: services::usage_sink::Producer::new(
                    "dev",
                    "api-mock-tier",
                    "api-mock-tier",
                    "0123456789abcdef0123456789abcdef01234567",
                )
                .and_then(|producer| producer.with_report_dp("dp1"))
                .expect("a valid producer"),
                drain: std::time::Duration::from_secs(60),
            },
            usage.clone(),
            usage.clone(),
            metrics.clone(),
        );

        let (pool, provider) = init_inference_providers_with_mocks(&config).await;

        let client = Arc::new(
            CpClient::new(
                &cp.uri(),
                Some(crate::cp::SERVICE_TOKEN.to_string()),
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
            runtime_config: options.runtime_config,
        };
        let mut services = api::init_domain_services_with_cloud_platform(
            &config,
            pool.clone(),
            metrics.clone(),
            None,
            cloud_platform,
            &AuthorizeConfig {
                timeout: options.authorize_timeout,
            },
        )
        .await;
        services.usage_recording_limit = options.usage_recording_limit;
        let router = api::build_app_with_config(services, Arc::new(config));
        Self {
            server: axum_test::TestServer::new(router.clone()),
            router,
            cp,
            pool,
            provider,
            usage,
            metrics,
        }
    }

    /// Serves the app on a loopback port, for a test that needs a real connection (a client
    /// that closes it mid-response). Returns the base URL.
    pub async fn listen(&self) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback port");
        let address = listener.local_addr().expect("a bound address");
        let router = self.router.clone();
        tokio::spawn(async move {
            axum::serve(listener, router)
                .await
                .expect("the test server runs");
        });
        format!("http://{address}")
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

    /// A `POST` to `path` with the caller's key.
    pub fn post(
        &self,
        api_key: &str,
        path: &str,
        body: serde_json::Value,
    ) -> axum_test::TestRequest {
        self.server
            .post(path)
            .add_header("Authorization", format!("Bearer {api_key}"))
            .add_header("User-Agent", MOCK_USER_AGENT)
            .json(&body)
    }

    /// Sends `request` and pins the platform calls it made to one admission call (plus cold
    /// catalog reads), so a repeated admission or a per-item lookup on any route fails.
    pub async fn admitted_once(&self, request: axum_test::TestRequest) -> axum_test::TestResponse {
        let mark = self.cp.mark().await;
        let response = request.await;
        self.cp.assert_one_admission_since(mark).await;
        response
    }

    /// [`Self::chat`], pinned by [`Self::admitted_once`].
    pub async fn chat_once(
        &self,
        api_key: &str,
        body: serde_json::Value,
    ) -> axum_test::TestResponse {
        self.admitted_once(self.chat(api_key, body)).await
    }

    /// [`Self::post`], pinned by [`Self::admitted_once`].
    pub async fn post_once(
        &self,
        api_key: &str,
        path: &str,
        body: serde_json::Value,
    ) -> axum_test::TestResponse {
        self.admitted_once(self.post(api_key, path, body)).await
    }

    /// The usage records published so far (both usage topics), once at least `count` have
    /// arrived (a streamed record is written after the response ends). Every record is checked
    /// against the JSON Schema the events crate generates and decoded by its strict decoder.
    pub async fn published(&self, count: usize) -> Vec<serde_json::Value> {
        for _ in 0..800 {
            let sent = usage_records(&self.usage.sent.lock().unwrap());
            if sent.len() >= count {
                return sent.iter().map(|b| crate::records::checked(b)).collect();
            }
            // sleep: poll interval of a bounded wait.
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!(
            "expected {count} usage records, got {}",
            usage_records(&self.usage.sent.lock().unwrap()).len()
        );
    }

    /// Waits until the usage topics have been offered at least `count` records in all,
    /// refused ones included, and returns every usage record offered.
    pub async fn offered(&self, count: usize) -> Vec<serde_json::Value> {
        for _ in 0..800 {
            let offered = usage_records(&self.usage.offered.lock().unwrap());
            if offered.len() >= count {
                return offered.iter().map(|b| crate::records::checked(b)).collect();
            }
            // sleep: poll interval of a bounded wait.
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!(
            "expected {count} usage records offered, got {}",
            usage_records(&self.usage.offered.lock().unwrap()).len()
        );
    }

    /// Waits until no tracked background task is running: the record publishes and the other
    /// finalizers that outlive a response. Bounded, so a task that never ends fails the test
    /// with a message instead of hanging it.
    pub async fn settled(&self) {
        tokio::time::timeout(Duration::from_secs(10), services::detached::join())
            .await
            .expect("tracked background tasks were still running after 10 s");
    }

    /// The usage records published, once exactly `count` have arrived and no more follow.
    /// A streamed record is written after the response ends, so this waits for it; unlike
    /// [`Self::published`] it fails on a missing record and on an extra one.
    pub async fn published_exactly(&self, count: usize) -> Vec<serde_json::Value> {
        let events = self.published(count).await;
        // A late extra record would come from a task still publishing, and every publish is
        // tracked: once none is running nothing more can arrive.
        self.settled().await;
        assert_eq!(
            usage_records(&self.usage.sent.lock().unwrap()).len(),
            count,
            "expected exactly {count} usage records"
        );
        events
    }

    /// How many usage records the topics have been offered, refused ones included.
    pub fn usage_offers(&self) -> usize {
        usage_records(&self.usage.offered.lock().unwrap()).len()
    }
}

/// The usage records among `sent`: those sent to either usage topic.
fn usage_records(sent: &[(Destination, String)]) -> Vec<String> {
    sent.iter()
        .filter(|(to, _)| matches!(to, Destination::Usage | Destination::UsagePriority))
        .map(|(_, body)| body.clone())
        .collect()
}

/// A provider pool with one accept-all [`MockProvider`] registered for the models the tests use.
async fn init_inference_providers_with_mocks(
    config: &config::ApiConfig,
) -> (
    Arc<services::inference_provider_pool::InferenceProviderPool>,
    Arc<MockProvider>,
) {
    let pool = Arc::new(
        services::inference_provider_pool::InferenceProviderPool::new(
            None,
            config.external_providers.clone(),
        ),
    );

    // Create a MockProvider that accepts all models (using new_accept_all)
    let mock_provider = Arc::new(MockProvider::new_accept_all());
    let mock_provider_trait: Arc<dyn inference_providers::InferenceProvider + Send + Sync> =
        mock_provider.clone();

    // Register providers for models commonly used in tests
    let test_models = vec![
        "Qwen/Qwen3-30B-A3B-Instruct-2507".to_string(),
        "Qwen/Qwen3-30B-A3B-Instruct-2507-e2e-cache-pricing".to_string(),
        "Qwen/Qwen3-30B-A3B-Instruct-2507-e2e-high-context-completion".to_string(),
        "Qwen/Qwen3-30B-A3B-Instruct-2507-e2e-high-context-streaming".to_string(),
        "Qwen/Qwen3-30B-A3B-Instruct-2507-e2e-aliases".to_string(),
        "Qwen/Qwen3-30B-A3B-Instruct-2507-e2e-alias-consistency".to_string(),
        "zai-org/GLM-4.6".to_string(),
        "nearai/gpt-oss-120b".to_string(),
        "nearai/gpt-oss-120b-e2e-aliases".to_string(),
        "dphn/Dolphin-Mistral-24B-Venice-Edition".to_string(),
        "deepseek-ai/DeepSeek-V3.1".to_string(),
        "Qwen/Qwen3-Omni-30B-A3B-Instruct".to_string(),
        "Qwen/Qwen-Image-2512".to_string(),
        "Qwen/Qwen3-Reranker-0.6B".to_string(),
        "Qwen/Qwen3-Embedding-0.6B".to_string(),
        "openai/privacy-filter".to_string(),
    ];

    let providers: Vec<(
        String,
        Arc<dyn inference_providers::InferenceProvider + Send + Sync>,
    )> = test_models
        .into_iter()
        .map(|model_id| (model_id, mock_provider_trait.clone()))
        .collect();

    pool.register_providers(providers).await;

    tracing::info!("Initialized inference provider pool with MockProvider for testing");

    (pool, mock_provider)
}
