//! The per-request key and credit decision, asked of the platform API with the
//! caller's own credential (`POST /v1/check_api_key`).
//!
//! Unlike [`super::check_api_key::ApiKeyVerdicts`], nothing is cached: every
//! call asks the platform API, so a spend or credit change takes effect on the
//! next request. The call has its own breaker and a deadline set by the
//! caller.
//!
//! The answer is parsed leniently: ids are required, and the fields
//! the platform API adds over time are optional and ignored when they do not
//! have the expected type, so an addition on its side never turns an allowed
//! request into an error.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use reqwest::{Method, StatusCode};
use serde::Deserialize;

use super::client::{CallType, CpClient, CpError, Credential};

const PATH: &[&str] = &["v1", "check_api_key"];

/// What the platform API granted to an allowed request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grant {
    pub organization_id: String,
    pub workspace_id: String,
    pub api_key_id: String,
    /// Concurrent request limit of the key, when the platform API reports one.
    pub concurrent_limit: Option<i64>,
    /// Models the key may use, when the platform API reports a list.
    pub allowed_models: Option<Vec<String>>,
    /// The key's spend limit in nano-dollars, when it has one.
    pub spend_limit: Option<i64>,
    /// Whether the organization lets a request fall back to another provider
    /// (`None` when the answer does not say).
    pub fallback_enabled: Option<bool>,
    pub request_priority: Option<i32>,
    /// The user that created the key, when the answer carries it.
    pub created_by_user_id: Option<String>,
    /// The organization's long-context policy, when the answer carries it.
    pub long_context: Option<LongContextPolicy>,
}

/// Which models' long-context tier the organization may not use.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LongContextPolicy {
    /// Models the organization turned the tier off for.
    pub disabled_models: Vec<String>,
    /// The tier is off for every model.
    pub disabled_all: bool,
    /// Models the platform blocked for the organization.
    pub blocked_model_names: Vec<String>,
}

/// A decision the platform API made. Anything else (a 5xx, a timeout, an
/// unreadable body, an unexpected status) is a [`CpError`], never a decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Authorization {
    Allowed(Grant),
    /// The spend or credit gate refused; the body is the refusal as sent.
    PaymentRequired(Bytes),
    /// The key is not valid.
    Unauthorized,
}

impl Authorization {
    /// The HTTP status the platform API answered with.
    pub fn status(&self) -> StatusCode {
        match self {
            Self::Allowed(_) => StatusCode::OK,
            Self::PaymentRequired(_) => StatusCode::PAYMENT_REQUIRED,
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
        }
    }
}

#[derive(Deserialize)]
struct RawGrant {
    organization_id: String,
    workspace_id: String,
    api_key_id: String,
    #[serde(default)]
    concurrent_limit: Option<serde_json::Value>,
    #[serde(default)]
    allowed_models: Option<serde_json::Value>,
    #[serde(default)]
    spend_limit: Option<serde_json::Value>,
    #[serde(default)]
    fallback_enabled: Option<serde_json::Value>,
    #[serde(default)]
    request_priority: Option<serde_json::Value>,
    #[serde(default)]
    created_by_user_id: Option<serde_json::Value>,
    #[serde(default)]
    long_context_disabled_models: Option<serde_json::Value>,
    #[serde(default)]
    long_context_disabled_all: Option<serde_json::Value>,
    #[serde(default)]
    blocked_model_names: Option<serde_json::Value>,
}

fn names(value: Option<serde_json::Value>) -> Option<Vec<String>> {
    value?
        .as_array()?
        .iter()
        .map(|m| m.as_str().map(str::to_owned))
        .collect()
}

impl RawGrant {
    fn into_grant(self) -> Grant {
        let long_context = (self.long_context_disabled_models.is_some()
            || self.long_context_disabled_all.is_some()
            || self.blocked_model_names.is_some())
        .then(|| LongContextPolicy {
            disabled_models: names(self.long_context_disabled_models).unwrap_or_default(),
            disabled_all: self
                .long_context_disabled_all
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            blocked_model_names: names(self.blocked_model_names).unwrap_or_default(),
        });
        Grant {
            organization_id: self.organization_id,
            workspace_id: self.workspace_id,
            api_key_id: self.api_key_id,
            concurrent_limit: self.concurrent_limit.and_then(|v| v.as_i64()),
            allowed_models: names(self.allowed_models),
            spend_limit: self.spend_limit.and_then(|v| v.as_i64()),
            fallback_enabled: self.fallback_enabled.and_then(|v| v.as_bool()),
            request_priority: self
                .request_priority
                .and_then(|v| v.as_i64())
                .and_then(|v| i32::try_from(v).ok()),
            created_by_user_id: self
                .created_by_user_id
                .and_then(|v| v.as_str().map(str::to_owned)),
            long_context,
        }
    }
}

pub struct Authorizer {
    client: Arc<CpClient>,
    timeout: Duration,
}

impl Authorizer {
    pub fn new(client: Arc<CpClient>, timeout: Duration) -> Self {
        Self { client, timeout }
    }

    /// Asks the platform API about `bearer`. The call is abandoned after the
    /// configured timeout.
    pub async fn authorize(&self, bearer: &str) -> Result<Authorization, CpError> {
        let call = self.client.send_with_deadline(
            CallType::Authorize,
            Method::POST,
            PATH,
            &[],
            Credential::Caller(bearer),
            None,
            Some(self.timeout),
        );
        let response = tokio::time::timeout(self.timeout, call)
            .await
            .map_err(|_| CpError::Timeout)??;
        match response.status {
            StatusCode::OK => {
                let grant: RawGrant = response.json()?;
                Ok(Authorization::Allowed(grant.into_grant()))
            }
            StatusCode::PAYMENT_REQUIRED => Ok(Authorization::PaymentRequired(response.body)),
            StatusCode::UNAUTHORIZED => Ok(Authorization::Unauthorized),
            status => Err(CpError::Status(status)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::client::tests::client;
    use super::*;
    use wiremock::matchers::{any, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn authorizer(server: &MockServer, timeout: Duration) -> Authorizer {
        Authorizer::new(Arc::new(client(server)), timeout)
    }

    #[tokio::test]
    async fn an_allowed_answer_carries_the_ids_and_ignores_unknown_fields() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/check_api_key"))
            .and(header("authorization", "Bearer sk-caller"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"{"valid":true,"organization_id":"o","workspace_id":"w","api_key_id":"k","something_new":{"a":1}}"#,
            ))
            .expect(1)
            .mount(&server)
            .await;
        let got = authorizer(&server, Duration::from_secs(1))
            .authorize("sk-caller")
            .await
            .unwrap();
        assert_eq!(
            got,
            Authorization::Allowed(Grant {
                organization_id: "o".into(),
                workspace_id: "w".into(),
                api_key_id: "k".into(),
                concurrent_limit: None,
                allowed_models: None,
                spend_limit: None,
                fallback_enabled: None,
                request_priority: None,
                created_by_user_id: None,
                long_context: None,
            })
        );
    }

    #[tokio::test]
    async fn optional_fields_are_read_when_present_and_dropped_when_malformed() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"{"valid":true,"organization_id":"o","workspace_id":"w","api_key_id":"k","concurrent_limit":4,"allowed_models":["a","b"]}"#,
            ))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"{"valid":true,"organization_id":"o","workspace_id":"w","api_key_id":"k","concurrent_limit":"many","allowed_models":[1]}"#,
            ))
            .mount(&server)
            .await;
        let authorizer = authorizer(&server, Duration::from_secs(1));
        let Authorization::Allowed(first) = authorizer.authorize("sk-a").await.unwrap() else {
            panic!("allowed");
        };
        assert_eq!(first.concurrent_limit, Some(4));
        assert_eq!(first.allowed_models, Some(vec!["a".into(), "b".into()]));
        let Authorization::Allowed(second) = authorizer.authorize("sk-a").await.unwrap() else {
            panic!("allowed");
        };
        assert_eq!(second.concurrent_limit, None);
        assert_eq!(second.allowed_models, None);
    }

    #[tokio::test]
    async fn the_full_answer_carries_settings_the_request_runs_with() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_string(
                r#"{"valid":true,"organization_id":"o","workspace_id":"w","api_key_id":"k",
                "spend_limit":500,"concurrent_limit":3,"allowed_models":["m"],
                "fallback_enabled":false,"request_priority":2,
                "created_by_user_id":"u",
                "long_context_disabled_models":["a"],"long_context_disabled_all":false,
                "blocked_model_names":["b"]}"#,
            ))
            .mount(&server)
            .await;
        let Authorization::Allowed(grant) = authorizer(&server, Duration::from_secs(1))
            .authorize("sk-a")
            .await
            .unwrap()
        else {
            panic!("allowed");
        };
        assert_eq!(grant.spend_limit, Some(500));
        assert_eq!(grant.concurrent_limit, Some(3));
        assert_eq!(grant.allowed_models, Some(vec!["m".to_string()]));
        assert_eq!(grant.fallback_enabled, Some(false));
        assert_eq!(grant.request_priority, Some(2));
        assert_eq!(grant.created_by_user_id.as_deref(), Some("u"));
        assert_eq!(
            grant.long_context,
            Some(LongContextPolicy {
                disabled_models: vec!["a".to_string()],
                disabled_all: false,
                blocked_model_names: vec!["b".to_string()],
            })
        );
    }

    #[tokio::test]
    async fn refusals_are_decisions_and_are_not_cached() {
        let server = MockServer::start().await;
        let body = r#"{"error":{"message":"m","type":"no_credits","param":null,"code":null}}"#;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(402).set_body_string(body))
            .expect(2)
            .mount(&server)
            .await;
        let authorizer = authorizer(&server, Duration::from_secs(1));
        for _ in 0..2 {
            assert_eq!(
                authorizer.authorize("sk-broke").await.unwrap(),
                Authorization::PaymentRequired(Bytes::from_static(body.as_bytes()))
            );
        }
    }

    #[tokio::test]
    async fn a_401_is_unauthorized() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(401))
            .mount(&server)
            .await;
        assert_eq!(
            authorizer(&server, Duration::from_secs(1))
                .authorize("sk-x")
                .await
                .unwrap(),
            Authorization::Unauthorized
        );
    }

    #[tokio::test]
    async fn outages_statuses_and_garbage_are_errors_not_decisions() {
        let server = MockServer::start().await;
        Mock::given(path("/v1/check_api_key"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(429))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        let authorizer = authorizer(&server, Duration::from_secs(1));
        assert!(matches!(
            authorizer.authorize("sk-x").await,
            Err(CpError::Decode)
        ));
        assert!(matches!(
            authorizer.authorize("sk-x").await,
            Err(CpError::Status(StatusCode::TOO_MANY_REQUESTS))
        ));
        assert!(matches!(
            authorizer.authorize("sk-x").await,
            Err(CpError::Status(StatusCode::INTERNAL_SERVER_ERROR))
        ));
    }

    #[tokio::test]
    async fn a_slow_answer_times_out_at_the_configured_deadline() {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(5)))
            .mount(&server)
            .await;
        let started = std::time::Instant::now();
        assert!(matches!(
            authorizer(&server, Duration::from_millis(50))
                .authorize("sk-x")
                .await,
            Err(CpError::Timeout)
        ));
        assert!(started.elapsed() < Duration::from_secs(4));
    }

    #[tokio::test]
    async fn the_deadline_is_not_capped_by_the_clients_read_timeout() {
        let server = MockServer::start().await;
        // The test client's read timeout is 300 ms.
        Mock::given(any())
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string(
                        r#"{"valid":true,"organization_id":"o","workspace_id":"w","api_key_id":"k"}"#,
                    )
                    .set_delay(Duration::from_millis(500)),
            )
            .mount(&server)
            .await;
        assert!(matches!(
            authorizer(&server, Duration::from_secs(2))
                .authorize("sk-x")
                .await,
            Ok(Authorization::Allowed(_))
        ));
    }
}
