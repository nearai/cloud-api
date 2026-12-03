use super::ports::{AuthError, OAuthUserInfo};
use config::OAuthProviderConfig;
use oauth2::{
    basic::BasicClient, AsyncHttpClient, AuthUrl, AuthorizationCode, ClientId, ClientSecret,
    CsrfToken, HttpClientError, HttpRequest, HttpResponse, PkceCodeChallenge, PkceCodeVerifier,
    RedirectUrl, Scope, TokenResponse, TokenUrl,
};
use reqwest::Client;
use serde::Deserialize;
use std::{future::Future, pin::Pin};
use tracing::debug;

// Type alias for a fully configured OAuth client
type ConfiguredClient = oauth2::Client<
    oauth2::basic::BasicErrorResponse,
    oauth2::basic::BasicTokenResponse,
    oauth2::basic::BasicTokenIntrospectionResponse,
    oauth2::StandardRevocableToken,
    oauth2::basic::BasicRevocationErrorResponse,
    oauth2::EndpointSet,
    oauth2::EndpointNotSet,
    oauth2::EndpointNotSet,
    oauth2::EndpointNotSet,
    oauth2::EndpointSet,
>;

#[derive(Debug, PartialEq, Eq)]
enum TokenResponseKind {
    Json,
    Form,
    Other,
    Missing,
}

#[derive(Debug, PartialEq, Eq)]
struct TokenResponseMetadata {
    status: u16,
    kind: TokenResponseKind,
    body_bytes: usize,
}

impl TokenResponseMetadata {
    fn from_response(response: &HttpResponse) -> Self {
        let kind = match response
            .headers()
            .get(oauth2::http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.split(';').next())
            .map(str::trim)
        {
            Some(value) if value.eq_ignore_ascii_case("application/json") => {
                TokenResponseKind::Json
            }
            Some(value) if value.eq_ignore_ascii_case("application/x-www-form-urlencoded") => {
                TokenResponseKind::Form
            }
            Some(_) => TokenResponseKind::Other,
            None => TokenResponseKind::Missing,
        };
        Self {
            status: response.status().as_u16(),
            kind,
            body_bytes: response.body().len(),
        }
    }
}

struct TokenExchangeHttp<'a> {
    client: &'a Client,
    provider: &'static str,
}

impl<'a> TokenExchangeHttp<'a> {
    fn new(client: &'a Client, provider: &'static str) -> Self {
        Self { client, provider }
    }
}

impl<'c> AsyncHttpClient<'c> for TokenExchangeHttp<'_> {
    type Error = HttpClientError<reqwest::Error>;
    type Future =
        Pin<Box<dyn Future<Output = Result<HttpResponse, Self::Error>> + Send + Sync + 'c>>;

    fn call(&'c self, request: HttpRequest) -> Self::Future {
        Box::pin(async move {
            let response = self.client.call(request).await?;
            let metadata = TokenResponseMetadata::from_response(&response);
            debug!(
                provider = self.provider,
                status = metadata.status,
                response_kind = ?metadata.kind,
                body_bytes = metadata.body_bytes,
                "OAuth token endpoint answered"
            );
            Ok(response)
        })
    }
}

fn token_exchange_error<E: std::error::Error + 'static>(
    error: oauth2::RequestTokenError<E, oauth2::basic::BasicErrorResponse>,
) -> AuthError {
    let message = format!("Token exchange failed: {error}");
    match error {
        oauth2::RequestTokenError::ServerResponse(response) => match response.error() {
            oauth2::basic::BasicErrorResponseType::InvalidGrant => AuthError::OAuthError(message),
            oauth2::basic::BasicErrorResponseType::InvalidClient
            | oauth2::basic::BasicErrorResponseType::UnauthorizedClient => {
                AuthError::ConfigError(message)
            }
            _ => AuthError::InternalError(message),
        },
        oauth2::RequestTokenError::Request(_) => AuthError::NetworkError(message),
        _ => AuthError::InternalError(message),
    }
}

/// OAuth2 authentication manager
pub struct OAuthManager {
    github_client: Option<ConfiguredClient>,
    google_client: Option<ConfiguredClient>,
    http_client: Client,
    github_user_url: String,
    github_emails_url: String,
    google_user_url: String,
}

impl OAuthManager {
    pub fn new(
        github_config: Option<OAuthProviderConfig>,
        google_config: Option<OAuthProviderConfig>,
    ) -> Result<Self, AuthError> {
        let github_client = github_config.map(Self::create_github_client).transpose()?;

        let google_client = google_config.map(Self::create_google_client).transpose()?;

        Ok(Self {
            github_client,
            google_client,
            http_client: Client::new(),
            github_user_url: "https://api.github.com/user".into(),
            github_emails_url: "https://api.github.com/user/emails".into(),
            google_user_url: "https://www.googleapis.com/oauth2/v2/userinfo".into(),
        })
    }

    #[cfg(feature = "test-mocks")]
    pub fn with_test_provider_endpoints(mut self, provider: &str, base_url: &str) -> Self {
        let token_url = TokenUrl::new(format!("{base_url}/token")).unwrap();
        let auth_url = AuthUrl::new(format!("{base_url}/authorize")).unwrap();
        match provider {
            "github" => {
                self.github_client = self
                    .github_client
                    .map(|client| client.set_token_uri(token_url).set_auth_uri(auth_url));
                self.github_user_url = format!("{base_url}/user");
                self.github_emails_url = format!("{base_url}/emails");
            }
            "google" => {
                self.google_client = self
                    .google_client
                    .map(|client| client.set_token_uri(token_url).set_auth_uri(auth_url));
                self.google_user_url = format!("{base_url}/user");
            }
            _ => panic!("Unsupported test provider"),
        }
        self
    }

    fn create_github_client(config: OAuthProviderConfig) -> Result<ConfiguredClient, AuthError> {
        let auth_url = AuthUrl::new("https://github.com/login/oauth/authorize".to_string())
            .map_err(|e| AuthError::ConfigError(format!("Invalid GitHub auth URL: {e}")))?;

        let token_url = TokenUrl::new("https://github.com/login/oauth/access_token".to_string())
            .map_err(|e| AuthError::ConfigError(format!("Invalid GitHub token URL: {e}")))?;

        let client = BasicClient::new(ClientId::new(config.client_id))
            .set_client_secret(ClientSecret::new(config.client_secret))
            .set_auth_uri(auth_url)
            .set_token_uri(token_url)
            .set_redirect_uri(
                RedirectUrl::new(config.redirect_uri)
                    .map_err(|e| AuthError::ConfigError(format!("Invalid redirect URL: {e}")))?,
            );

        Ok(client)
    }

    fn create_google_client(config: OAuthProviderConfig) -> Result<ConfiguredClient, AuthError> {
        let auth_url = AuthUrl::new("https://accounts.google.com/o/oauth2/v2/auth".to_string())
            .map_err(|e| AuthError::ConfigError(format!("Invalid Google auth URL: {e}")))?;

        let token_url = TokenUrl::new("https://www.googleapis.com/oauth2/v3/token".to_string())
            .map_err(|e| AuthError::ConfigError(format!("Invalid Google token URL: {e}")))?;

        let client = BasicClient::new(ClientId::new(config.client_id))
            .set_client_secret(ClientSecret::new(config.client_secret))
            .set_auth_uri(auth_url)
            .set_token_uri(token_url)
            .set_redirect_uri(
                RedirectUrl::new(config.redirect_uri)
                    .map_err(|e| AuthError::ConfigError(format!("Invalid redirect URL: {e}")))?,
            );

        Ok(client)
    }

    /// Generate authorization URL for GitHub
    pub fn github_auth_url(&self) -> Result<(String, String), AuthError> {
        let client = self
            .github_client
            .as_ref()
            .ok_or_else(|| AuthError::ConfigError("GitHub OAuth not configured".to_string()))?;

        let (auth_url, csrf_state) = client
            .authorize_url(CsrfToken::new_random)
            .add_scope(Scope::new("user:email".to_string()))
            .url();

        Ok((auth_url.to_string(), csrf_state.secret().to_string()))
    }

    /// Generate authorization URL for Google with PKCE
    pub fn google_auth_url(&self) -> Result<(String, String, String), AuthError> {
        let client = self
            .google_client
            .as_ref()
            .ok_or_else(|| AuthError::ConfigError("Google OAuth not configured".to_string()))?;

        let (pkce_challenge, pkce_verifier) = PkceCodeChallenge::new_random_sha256();

        let (auth_url, csrf_state) = client
            .authorize_url(CsrfToken::new_random)
            .add_scope(Scope::new("email".to_string()))
            .add_scope(Scope::new("openid".to_string()))
            .add_scope(Scope::new("profile".to_string()))
            .set_pkce_challenge(pkce_challenge)
            .url();

        Ok((
            auth_url.to_string(),
            csrf_state.secret().to_string(),
            pkce_verifier.secret().to_string(),
        ))
    }

    /// Handle GitHub OAuth callback
    pub async fn handle_github_callback(
        &self,
        code: String,
        _state: String,
    ) -> Result<(OAuthUserInfo, String), AuthError> {
        let client = self
            .github_client
            .as_ref()
            .ok_or_else(|| AuthError::ConfigError("GitHub OAuth not configured".to_string()))?;

        debug!("Exchanging GitHub code for token");

        // Exchange code for token
        let http = TokenExchangeHttp::new(&self.http_client, "github");
        let token = client
            .exchange_code(AuthorizationCode::new(code))
            .request_async(&http)
            .await
            .map_err(token_exchange_error)?;

        let access_token = token.access_token().secret();

        // Get user info from GitHub
        let user_info = self.fetch_github_user(access_token).await?;

        // Accounts are created and updated from this address, so it must be one
        // GitHub reports as verified.
        let email = match user_info.email {
            Some(email) if user_info.email_verified => email,
            _ => {
                return Err(AuthError::AuthFailed(
                    "GitHub account has no verified email address".to_string(),
                ))
            }
        };

        let oauth_info = OAuthUserInfo {
            email_verified: true,
            email_authoritative: true,
            provider: "github".to_string(),
            provider_user_id: user_info.id.to_string(),
            email,
            username: user_info.login,
            display_name: user_info.name,
            avatar_url: user_info.avatar_url,
        };

        debug!(provider = "github", "OAuth user authenticated");
        Ok((oauth_info, access_token.to_string()))
    }

    /// Handle Google OAuth callback
    pub async fn handle_google_callback(
        &self,
        code: String,
        _state: String,
        pkce_verifier_str: String,
    ) -> Result<(OAuthUserInfo, String), AuthError> {
        let client = self
            .google_client
            .as_ref()
            .ok_or_else(|| AuthError::ConfigError("Google OAuth not configured".to_string()))?;

        debug!("Exchanging Google code for token");

        // Convert verifier string back to PkceCodeVerifier
        let pkce_verifier = PkceCodeVerifier::new(pkce_verifier_str);

        // Exchange code for token with PKCE
        let http = TokenExchangeHttp::new(&self.http_client, "google");
        let token = client
            .exchange_code(AuthorizationCode::new(code))
            .set_pkce_verifier(pkce_verifier)
            .request_async(&http)
            .await
            .map_err(token_exchange_error)?;

        let access_token = token.access_token().secret();

        // Get user info from Google
        let user_info = self.fetch_google_user(access_token).await?;

        let oauth_info = OAuthUserInfo {
            email_verified: user_info.email_verified,
            email_authoritative: user_info.email_is_authoritative(),
            provider: "google".to_string(),
            provider_user_id: user_info.sub.clone(),
            email: user_info.email.clone(),
            username: user_info
                .email
                .split('@')
                .next()
                .unwrap_or("user")
                .to_string(),
            display_name: user_info.name,
            avatar_url: user_info.picture,
        };

        debug!(provider = "google", "OAuth user authenticated");
        Ok((oauth_info, access_token.to_string()))
    }

    /// Fetch GitHub user information
    async fn fetch_github_user(&self, access_token: &str) -> Result<GitHubUser, AuthError> {
        let response = self
            .http_client
            .get(&self.github_user_url)
            .header("Authorization", format!("Bearer {access_token}"))
            .header("User-Agent", "cloud-api")
            .send()
            .await
            .map_err(|e| AuthError::NetworkError(format!("Failed to fetch GitHub user: {e}")))?;

        if !response.status().is_success() {
            return Err(AuthError::AuthFailed(format!(
                "GitHub API returned status: {}",
                response.status()
            )));
        }

        let mut user: GitHubUser = response
            .json()
            .await
            .map_err(|e| AuthError::AuthFailed(format!("Failed to parse GitHub user: {e}")))?;

        // The public profile has no email verification flag, so the address is
        // always looked up in /user/emails. Without that list nothing is verified.
        let emails_response = self
            .http_client
            .get(&self.github_emails_url)
            .header("Authorization", format!("Bearer {access_token}"))
            .header("User-Agent", "cloud-api")
            .send()
            .await
            .map_err(|e| AuthError::NetworkError(format!("Failed to fetch GitHub emails: {e}")))?;

        if !emails_response.status().is_success() {
            return Err(AuthError::AuthFailed(format!(
                "GitHub emails API returned status: {}",
                emails_response.status()
            )));
        }

        let emails: Vec<GitHubEmail> = emails_response
            .json()
            .await
            .map_err(|e| AuthError::AuthFailed(format!("Failed to parse GitHub emails: {e}")))?;

        // A public email keeps its own entry's verification. Without one, only a
        // verified address is a candidate, the primary first.
        let selected = if let Some(public_email) = user.email.as_ref() {
            emails.iter().find(|entry| &entry.email == public_email)
        } else {
            emails
                .iter()
                .find(|e| e.primary && e.verified)
                .or_else(|| emails.iter().find(|e| e.verified))
        };
        if let Some(selected) = selected {
            user.email = Some(selected.email.clone());
            user.email_verified = selected.verified;
        }

        Ok(user)
    }

    /// Fetch Google user information
    async fn fetch_google_user(&self, access_token: &str) -> Result<GoogleUser, AuthError> {
        debug!("Fetching Google user info with access token");

        let response = self
            .http_client
            .get(&self.google_user_url)
            .header("Authorization", format!("Bearer {access_token}"))
            .send()
            .await
            .map_err(|e| AuthError::NetworkError(format!("Failed to fetch Google user: {e}")))?;

        let status = response.status();
        debug!("Google API response status: {}", status);

        if !status.is_success() {
            let response_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unable to read response".to_string());
            return Err(AuthError::AuthFailed(format!(
                "Google API returned status: {status}, body: {response_text}"
            )));
        }

        response
            .json()
            .await
            .map_err(|e| AuthError::AuthFailed(format!("Failed to parse Google user: {e}")))
    }
}

#[derive(Deserialize)]
struct GitHubUser {
    id: i64,
    email: Option<String>,
    #[serde(skip)]
    email_verified: bool,
    #[serde(default)]
    login: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    avatar_url: Option<String>,
}

#[derive(Deserialize)]
struct GitHubEmail {
    email: String,
    primary: bool,
    #[serde(default)]
    verified: bool,
}

#[derive(Debug, Deserialize)]
struct GoogleUser {
    #[serde(alias = "sub", alias = "id")]
    sub: String,
    email: String,
    #[serde(default, alias = "verified_email")]
    email_verified: bool,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    hd: Option<String>,
    #[serde(default)]
    picture: Option<String>,
}

impl GoogleUser {
    // hd comes from the server-fetched userinfo response, never the authorization URL hint.
    // https://developers.google.com/identity/sign-in/web/backend-auth
    fn email_is_authoritative(&self) -> bool {
        self.email_verified
            && (self
                .email
                .rsplit_once('@')
                .is_some_and(|(_, domain)| domain.eq_ignore_ascii_case("gmail.com"))
                || self
                    .hd
                    .as_deref()
                    .is_some_and(|domain| !domain.trim().is_empty()))
    }
}

#[cfg(test)]
mod token_exchange_tests {
    use super::*;
    use oauth2::{
        basic::BasicErrorResponse, basic::BasicErrorResponseType, AsyncHttpClient,
        RequestTokenError,
    };
    use wiremock::{matchers::method, Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn diagnostic_client_preserves_the_token_response() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/html")
                    .set_body_bytes(b"secret-response-body"),
            )
            .mount(&server)
            .await;
        let request = oauth2::http::Request::builder()
            .method("POST")
            .uri(server.uri())
            .body(Vec::new())
            .unwrap();

        let response = TokenExchangeHttp::new(&Client::new(), "github")
            .call(request)
            .await
            .unwrap();

        assert_eq!(response.status(), 200);
        assert_eq!(response.headers()["content-type"], "text/html");
        assert_eq!(response.body(), b"secret-response-body");
    }

    #[test]
    fn token_response_metadata_is_fixed_and_omits_the_body() {
        for (content_type, expected) in [
            (Some("application/json"), TokenResponseKind::Json),
            (
                Some("application/json; charset=utf-8"),
                TokenResponseKind::Json,
            ),
            (
                Some("application/x-www-form-urlencoded"),
                TokenResponseKind::Form,
            ),
            (Some("text/html"), TokenResponseKind::Other),
            (Some("not a content type"), TokenResponseKind::Other),
            (None, TokenResponseKind::Missing),
        ] {
            let mut response = oauth2::http::Response::builder().status(200);
            if let Some(content_type) = content_type {
                response = response.header("content-type", content_type);
            }
            let response = response.body(b"secret-response-body".to_vec()).unwrap();
            let metadata = TokenResponseMetadata::from_response(&response);

            assert_eq!(metadata.status, 200);
            assert_eq!(metadata.kind, expected);
            assert_eq!(metadata.body_bytes, 20);
            assert!(!format!("{metadata:?}").contains("secret-response-body"));
        }
    }

    #[test]
    fn oauth_callback_futures_remain_send() {
        fn assert_send<T: Send>(_: T) {}

        let manager = OAuthManager::new(None, None).unwrap();
        assert_send(manager.handle_github_callback("code".into(), "state".into()));
        assert_send(manager.handle_google_callback(
            "code".into(),
            "state".into(),
            "verifier".into(),
        ));
    }

    #[test]
    fn google_email_authority_requires_verified_gmail_or_hosted_domain() {
        for (email, hd, verified, expected) in [
            ("alice@gmail.com", None, true, true),
            ("alice@GMAIL.COM", None, true, true),
            ("alice@example.test", Some("example.test"), true, true),
            ("alice@example.test", None, true, false),
            ("alice@example.test", Some(""), true, false),
            ("alice@example.test", Some("  "), true, false),
            ("alice@gmail.com.evil.test", None, true, false),
            ("alice@notgmail.com", None, true, false),
            ("alice@gmail.com", None, false, false),
            ("alice@example.test", Some("example.test"), false, false),
        ] {
            for (subject_key, verified_key) in [("sub", "email_verified"), ("id", "verified_email")]
            {
                let user: GoogleUser = serde_json::from_value(serde_json::json!({
                    subject_key: "subject", "email": email, verified_key: verified, "hd": hd,
                }))
                .unwrap();
                assert_eq!(user.sub, "subject");
                assert_eq!(user.email_verified, verified);
                assert_eq!(
                    user.email_is_authoritative(),
                    expected,
                    "{email} {hd:?} {verified_key}"
                );
            }
        }
        let missing: GoogleUser = serde_json::from_value(serde_json::json!({
            "id":"subject", "email":"alice@gmail.com", "hd":"example.test"
        }))
        .unwrap();
        assert!(!missing.email_is_authoritative());
    }

    #[test]
    fn invalid_grant_is_an_authorization_failure() {
        let error =
            RequestTokenError::<std::io::Error, _>::ServerResponse(BasicErrorResponse::new(
                BasicErrorResponseType::InvalidGrant,
                Some("expired authorization code".into()),
                None,
            ));
        assert!(matches!(
            token_exchange_error(error),
            AuthError::OAuthError(_)
        ));
    }

    #[test]
    fn configuration_and_provider_faults_are_not_authorization_failures() {
        for kind in [
            BasicErrorResponseType::InvalidClient,
            BasicErrorResponseType::UnauthorizedClient,
        ] {
            let error = RequestTokenError::<std::io::Error, _>::ServerResponse(
                BasicErrorResponse::new(kind, None, None),
            );
            assert!(matches!(
                token_exchange_error(error),
                AuthError::ConfigError(_)
            ));
        }
        let error =
            RequestTokenError::<std::io::Error, _>::ServerResponse(BasicErrorResponse::new(
                BasicErrorResponseType::Extension("server_error".into()),
                None,
                None,
            ));
        assert!(matches!(
            token_exchange_error(error),
            AuthError::InternalError(_)
        ));
        let error = RequestTokenError::<std::io::Error, BasicErrorResponse>::Other(
            "unexpected provider response".into(),
        );
        assert!(matches!(
            token_exchange_error(error),
            AuthError::InternalError(_)
        ));
    }

    #[test]
    fn transport_failure_stays_a_network_error() {
        let error = RequestTokenError::<_, BasicErrorResponse>::Request(std::io::Error::other(
            "connection failed",
        ));
        assert!(matches!(
            token_exchange_error(error),
            AuthError::NetworkError(_)
        ));
    }
}
