//! The per-request key and credit decision, asked of the platform API with the
//! caller's own credential (`POST /v1/check_api_key`).
//!
//! Unlike [`super::check_api_key::ApiKeyVerdicts`], nothing is cached: every
//! call asks the platform API, so a spend or credit change takes effect on the
//! next request. The call has its own breaker and a deadline set by the
//! caller.
//!
//! The answer is parsed strictly: every field of the grant must be present with its type
//! (unknown fields are ignored, so an addition on the platform's side is harmless). An
//! answer with a field missing or mistyped is an error, never a default.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use reqwest::{Method, StatusCode};
use serde::Deserialize;

use super::client::{CallType, CpClient, CpError, Credential};

const PATH: &[&str] = &["v1", "check_api_key"];

/// What the platform API granted to an allowed request: every field of its answer.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Grant {
    pub organization_id: String,
    pub workspace_id: String,
    pub api_key_id: String,
    /// The key's spend limit in nano-dollars, when it has one.
    #[serde(deserialize_with = "present")]
    pub spend_limit: Option<i64>,
    /// The organization's concurrent request limit, when it has one.
    #[serde(deserialize_with = "present")]
    pub concurrent_limit: Option<u32>,
    /// Canonical names of the models the organization allows; `None` allows every model.
    #[serde(deserialize_with = "present")]
    pub allowed_models: Option<Vec<String>>,
    /// Whether the organization lets a request fall back to another provider.
    pub fallback_enabled: bool,
    pub request_priority: i32,
    /// The user that created the key.
    pub created_by_user_id: String,
    pub api_key_active: bool,
    pub workspace_active: bool,
    pub organization_active: bool,
    /// Models whose long-context tier the organization turned off.
    pub long_context_disabled_models: Vec<String>,
    /// The tier is off for every model.
    pub long_context_disabled_all: bool,
    /// Models the platform blocked for the organization.
    pub blocked_model_names: Vec<String>,
}

/// A field that must be present in the answer even when its value is `null`.
fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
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

/// What the platform decides about a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Scope {
    /// The identity and the credit and spend check: for metered inference routes.
    #[default]
    Full,
    /// The identity, flags and fields only, never a credit or spend refusal: for routes
    /// that are not metered.
    Identity,
}

pub struct Authorizer {
    client: Arc<CpClient>,
    timeout: Duration,
}

impl Authorizer {
    pub fn new(client: Arc<CpClient>, timeout: Duration) -> Self {
        Self { client, timeout }
    }

    /// Asks the platform API about `bearer`, with the credit and spend check. The call is
    /// abandoned after the configured timeout.
    pub async fn authorize(&self, bearer: &str) -> Result<Authorization, CpError> {
        self.authorize_scoped(bearer, Scope::Full).await
    }

    /// [`Self::authorize`] with the scope of the check.
    pub async fn authorize_scoped(
        &self,
        bearer: &str,
        scope: Scope,
    ) -> Result<Authorization, CpError> {
        let query: &[(&str, &str)] = match scope {
            Scope::Full => &[],
            Scope::Identity => &[("scope", "identity")],
        };
        let call = self.client.send_with_deadline(
            CallType::Authorize,
            Method::POST,
            PATH,
            query,
            Credential::Caller(bearer),
            None,
            Some(self.timeout),
        );
        let response = tokio::time::timeout(self.timeout, call)
            .await
            .map_err(|_| CpError::Timeout)??;
        match response.status {
            StatusCode::OK => {
                // A missing or mistyped field is an error, never a default.
                let grant: Grant = response.json()?;
                Ok(Authorization::Allowed(grant))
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

    /// A complete answer; `without` leaves one field out.
    fn answer(without: Option<&str>) -> String {
        let mut body = serde_json::json!({
            "valid": true,
            "organization_id": "o", "workspace_id": "w", "api_key_id": "k",
            "spend_limit": 500, "concurrent_limit": 3, "allowed_models": ["m"],
            "fallback_enabled": false, "request_priority": 2,
            "created_by_user_id": "u",
            "api_key_active": true, "workspace_active": true, "organization_active": true,
            "long_context_disabled_models": ["a"], "long_context_disabled_all": false,
            "blocked_model_names": ["b"],
            "something_new": {"a": 1}
        });
        if let Some(field) = without {
            body.as_object_mut().unwrap().remove(field);
        }
        body.to_string()
    }

    #[tokio::test]
    async fn the_full_answer_is_the_grant_and_unknown_fields_are_ignored() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/check_api_key"))
            .and(header("authorization", "Bearer sk-caller"))
            .respond_with(ResponseTemplate::new(200).set_body_string(answer(None)))
            .expect(1)
            .mount(&server)
            .await;
        let Authorization::Allowed(grant) = authorizer(&server, Duration::from_secs(1))
            .authorize("sk-caller")
            .await
            .unwrap()
        else {
            panic!("allowed");
        };
        assert_eq!(grant.organization_id, "o");
        assert_eq!(grant.spend_limit, Some(500));
        assert_eq!(grant.concurrent_limit, Some(3));
        assert_eq!(grant.allowed_models, Some(vec!["m".to_string()]));
        assert!(!grant.fallback_enabled);
        assert_eq!(grant.request_priority, 2);
        assert_eq!(grant.created_by_user_id, "u");
        assert!(grant.api_key_active && grant.workspace_active && grant.organization_active);
        assert_eq!(grant.long_context_disabled_models, vec!["a".to_string()]);
        assert!(!grant.long_context_disabled_all);
        assert_eq!(grant.blocked_model_names, vec!["b".to_string()]);
    }

    #[tokio::test]
    async fn null_limits_are_values_but_a_missing_field_is_an_error() {
        let server = MockServer::start().await;
        let nulls = answer(None)
            .replace("\"spend_limit\":500", "\"spend_limit\":null")
            .replace("\"concurrent_limit\":3", "\"concurrent_limit\":null")
            .replace("\"allowed_models\":[\"m\"]", "\"allowed_models\":null");
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_string(nulls))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        let Authorization::Allowed(grant) = authorizer(&server, Duration::from_secs(1))
            .authorize("sk-a")
            .await
            .unwrap()
        else {
            panic!("allowed");
        };
        assert_eq!(
            (
                grant.spend_limit,
                grant.concurrent_limit,
                grant.allowed_models
            ),
            (None, None, None)
        );

        // Every field of the grant, including each nullable one, must be present.
        for field in [
            "organization_id",
            "workspace_id",
            "api_key_id",
            "spend_limit",
            "concurrent_limit",
            "allowed_models",
            "fallback_enabled",
            "request_priority",
            "created_by_user_id",
            "api_key_active",
            "workspace_active",
            "organization_active",
            "long_context_disabled_models",
            "long_context_disabled_all",
            "blocked_model_names",
        ] {
            let server = MockServer::start().await;
            Mock::given(any())
                .respond_with(ResponseTemplate::new(200).set_body_string(answer(Some(field))))
                .mount(&server)
                .await;
            assert!(
                matches!(
                    authorizer(&server, Duration::from_secs(1))
                        .authorize("sk-a")
                        .await,
                    Err(CpError::Decode)
                ),
                "{field}"
            );
        }
        // A mistyped field is an error too.
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_string(
                answer(None).replace("\"request_priority\":2", "\"request_priority\":\"high\""),
            ))
            .mount(&server)
            .await;
        assert!(matches!(
            authorizer(&server, Duration::from_secs(1))
                .authorize("sk-a")
                .await,
            Err(CpError::Decode)
        ));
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

    /// The deadline is the caller's, enforced on a paused clock: nothing here depends on how
    /// long the machine takes.
    #[tokio::test]
    async fn an_identity_check_asks_for_the_identity_scope_only() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/check_api_key"))
            .and(wiremock::matchers::query_param("scope", "identity"))
            .respond_with(ResponseTemplate::new(200).set_body_string(answer(None)))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/check_api_key"))
            .respond_with(ResponseTemplate::new(402).set_body_string("{}"))
            .mount(&server)
            .await;
        let authorizer = authorizer(&server, Duration::from_secs(1));
        assert!(matches!(
            authorizer
                .authorize_scoped("sk-x", Scope::Identity)
                .await
                .unwrap(),
            Authorization::Allowed(_)
        ));
        assert!(matches!(
            authorizer.authorize("sk-x").await.unwrap(),
            Authorization::PaymentRequired(_)
        ));
    }

    #[tokio::test(start_paused = true)]
    async fn a_slow_answer_times_out_at_the_configured_deadline() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let server = MockServer::start().await;
        // Never answers within the deadline.
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(3600)))
            .mount(&server)
            .await;
        let finished = Arc::new(AtomicBool::new(false));
        let outcome = {
            let finished = finished.clone();
            let authorizer = authorizer(&server, Duration::from_millis(50));
            tokio::spawn(async move {
                let result = authorizer.authorize("sk-x").await;
                finished.store(true, Ordering::SeqCst);
                result
            })
        };
        // The clock advances only when every task is idle, so the call can only end by its
        // own deadline, which is reached on the paused clock.
        assert!(matches!(outcome.await.unwrap(), Err(CpError::Timeout)));
        assert!(finished.load(Ordering::SeqCst));
    }
}
