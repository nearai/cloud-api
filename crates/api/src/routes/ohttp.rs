use std::io::Cursor;
use std::time::Instant;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::{AsyncReadExt, AsyncWriteExt};
use http_body_util::BodyExt;
use tokio_util::compat::TokioAsyncWriteCompatExt;
use tracing::{info, warn};

use crate::models::ErrorResponse;
use crate::routes::api::AppState;

/// Simple error type local to this module — maps to HTTP status + OpenAI error envelope.
pub enum OhttpError {
    NotEnabled,
    ClaimUnavailable,
    Replayed,
    Rejected(Box<Response>),
    BadRequest(String),
    PayloadTooLarge,
    Internal(String),
}

impl IntoResponse for OhttpError {
    fn into_response(self) -> Response {
        let (status, msg, kind) = match self {
            OhttpError::Rejected(response) => return *response,
            OhttpError::ClaimUnavailable => (
                StatusCode::SERVICE_UNAVAILABLE,
                "OHTTP admission unavailable".into(),
                "service_unavailable",
            ),
            OhttpError::Replayed => (
                StatusCode::CONFLICT,
                "OHTTP encapsulation was already used".into(),
                "invalid_request_error",
            ),
            OhttpError::NotEnabled => (
                StatusCode::NOT_FOUND,
                "OHTTP not enabled".to_string(),
                "not_found_error",
            ),
            OhttpError::BadRequest(m) => (StatusCode::BAD_REQUEST, m, "invalid_request_error"),
            OhttpError::PayloadTooLarge => (
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request body exceeds the maximum allowed size".to_string(),
                "invalid_request_error",
            ),
            OhttpError::Internal(m) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                m,
                "internal_server_error",
            ),
        };
        (
            status,
            axum::response::Json(ErrorResponse::new(msg, kind.to_string())),
        )
            .into_response()
    }
}

/// `GET /.well-known/ohttp-gateway` and `GET /v1/ohttp/config`
///
/// Returns the OHTTP key configuration (HPKE public key + ciphersuites)
/// in the RFC 9458 wire format (`application/ohttp-keys`).
pub async fn ohttp_config(State(state): State<AppState>) -> Result<Response, OhttpError> {
    let gateway = state.ohttp_gateway.as_ref().ok_or(OhttpError::NotEnabled)?;

    Ok((
        StatusCode::OK,
        [("content-type", "application/ohttp-keys")],
        gateway.config_bytes().to_vec(),
    )
        .into_response())
}

/// `POST /ohttp`
///
/// Accepts OHTTP-encapsulated requests and returns encapsulated responses.
///
/// Dispatches based on Content-Type:
/// - `message/ohttp-req` → standard OHTTP (full request/response)
/// - `message/ohttp-chunked-req` → chunked OHTTP (streaming SSE)
///
/// **Authorization:** An outer `Authorization: Bearer sk-…` on the OHTTP POST
/// is injected into the inner loopback request, overriding any `Authorization`
/// inside the BHTTP payload. This lets a relay hold the API key while clients
/// only see encrypted messages. Inner `Authorization` is used when no outer
/// Bearer is present (backward-compatible).
///
/// Auth, rate-limiting, and usage accounting are applied by the normal
/// completion middleware stack on the loopback request.
pub async fn ohttp_relay(
    State(state): State<AppState>,
    request: axum::extract::Request,
) -> Result<Response, OhttpError> {
    let gateway = state.ohttp_gateway.as_ref().ok_or(OhttpError::NotEnabled)?;

    let outer_authorization = request.headers().get(header::AUTHORIZATION).cloned();

    let chunked = request
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.contains("ohttp-chunked"));

    let enc_request = read_bounded(request.into_body(), crate::OHTTP_MAX_BODY_SIZE).await?;

    if enc_request.is_empty() {
        return Err(OhttpError::BadRequest("Empty OHTTP request".to_string()));
    }

    if chunked {
        ohttp_relay_chunked(&state, gateway, &enc_request, outer_authorization).await
    } else {
        ohttp_relay_standard(&state, gateway, &enc_request, outer_authorization).await
    }
}

/// The outer body, read up to `limit` bytes. The route runs before any authentication, and the
/// route's `DefaultBodyLimit` only governs extractors, so the read itself stops at the limit.
async fn read_bounded(body: Body, limit: usize) -> Result<bytes::Bytes, OhttpError> {
    match http_body_util::Limited::new(body, limit).collect().await {
        Ok(collected) => Ok(collected.to_bytes()),
        Err(e) if e.is::<http_body_util::LengthLimitError>() => Err(OhttpError::PayloadTooLarge),
        Err(_) => Err(OhttpError::BadRequest(
            "Failed to read request body".to_string(),
        )),
    }
}

/// Standard OHTTP: decapsulate full request, forward via loopback, encapsulate full response.
async fn ohttp_relay_standard(
    state: &AppState,
    gateway: &crate::ohttp_gateway::OhttpGateway,
    enc_request: &[u8],
    outer_authorization: Option<HeaderValue>,
) -> Result<Response, OhttpError> {
    let start = Instant::now();

    let (bhttp_request, server_response) = gateway.decapsulate(enc_request).map_err(|e| {
        warn!(error = %e, "OHTTP decapsulation failed");
        OhttpError::BadRequest(format!("OHTTP decapsulation failed: {e}"))
    })?;

    let decap_ms = start.elapsed().as_millis();

    let (request_builder, log_path) =
        parse_bhttp_and_build_loopback(state, &bhttp_request, outer_authorization.as_ref())?;

    let loopback_response = send_loopback(state, gateway, enc_request, request_builder).await?;

    let response_status = loopback_response.status().as_u16();
    // reqwest status codes are always 100-599, so try_from succeeds in practice;
    // fall back to 500 (not 200) so an unmappable code is never silently treated as success.
    let bhttp_status = bhttp::StatusCode::try_from(response_status)
        .unwrap_or_else(|_| bhttp::StatusCode::try_from(500u16).unwrap());
    let mut bhttp_response = bhttp::Message::response(bhttp_status);
    copy_response_headers(&loopback_response, &mut bhttp_response);

    let response_body = loopback_response.bytes().await.map_err(|e| {
        warn!(error = %e, "Failed to read loopback response body");
        OhttpError::Internal(e.to_string())
    })?;
    bhttp_response.write_content(&response_body);

    let mut bhttp_bytes = Vec::new();
    bhttp_response
        .write_bhttp(bhttp::Mode::KnownLength, &mut bhttp_bytes)
        .map_err(|e| OhttpError::Internal(format!("Binary HTTP encoding failed: {e}")))?;

    let enc_response = server_response
        .encapsulate(&bhttp_bytes)
        .map_err(|e| OhttpError::Internal(format!("OHTTP encapsulation failed: {e}")))?;

    info!(
        decap_ms,
        total_ms = start.elapsed().as_millis(),
        inner_status = response_status,
        inner_path = log_path,
        "OHTTP standard request processed"
    );

    Ok((
        StatusCode::OK,
        [(
            HeaderName::from_static("content-type"),
            HeaderValue::from_static("message/ohttp-res"),
        )],
        enc_response,
    )
        .into_response())
}

/// Chunked OHTTP: decapsulate request, stream encrypted response chunks.
async fn ohttp_relay_chunked(
    state: &AppState,
    gateway: &crate::ohttp_gateway::OhttpGateway,
    enc_request: &[u8],
    outer_authorization: Option<HeaderValue>,
) -> Result<Response, OhttpError> {
    use futures_util::StreamExt;

    let start = Instant::now();

    let server = gateway.clone_server();
    let mut server_request = server.decapsulate_stream(enc_request);

    let mut bhttp_request = Vec::new();
    server_request
        .read_to_end(&mut bhttp_request)
        .await
        .map_err(|e| {
            warn!(error = %e, "Chunked OHTTP decapsulation failed");
            OhttpError::BadRequest(format!("Chunked OHTTP decapsulation failed: {e}"))
        })?;

    let decap_ms = start.elapsed().as_millis();

    let (request_builder, log_path) =
        parse_bhttp_and_build_loopback(state, &bhttp_request, outer_authorization.as_ref())?;

    let loopback_response = send_loopback(state, gateway, enc_request, request_builder).await?;
    let response_status = loopback_response.status().as_u16();
    let response_headers = collect_response_headers(&loopback_response);

    // Pipe: write side → OHTTP encrypt, read side → HTTP response body.
    let (read_half, write_half) = tokio::io::duplex(64 * 1024);

    let mut ohttp_writer = server_request
        .response(write_half.compat_write())
        .map_err(|e| {
            warn!(error = %e, "Failed to create chunked OHTTP response writer");
            OhttpError::Internal(format!("OHTTP stream setup failed: {e}"))
        })?;

    info!(
        decap_ms,
        inner_status = response_status,
        inner_path = log_path,
        "Chunked OHTTP request processed"
    );

    tokio::spawn(async move {
        if let Err(e) = write_indeterminate_response_header(
            &mut ohttp_writer,
            response_status,
            &response_headers,
        )
        .await
        {
            warn!(error = %e, "Failed to write BHTTP response header");
            let _ = ohttp_writer.close().await;
            return;
        }

        let mut body_chunks = loopback_response.bytes_stream();
        while let Some(chunk_result) = body_chunks.next().await {
            match chunk_result {
                Ok(chunk) if chunk.is_empty() => continue,
                Ok(chunk) => {
                    if let Err(e) = bhttp_write_vec(&mut ohttp_writer, &chunk).await {
                        warn!(
                            error = %e,
                            "Failed to write BHTTP body chunk (client may have disconnected)"
                        );
                        let _ = ohttp_writer.close().await;
                        return;
                    }
                    if let Err(e) = ohttp_writer.flush().await {
                        warn!(error = %e, "Failed to flush OHTTP stream");
                        let _ = ohttp_writer.close().await;
                        return;
                    }
                }
                Err(e) => {
                    warn!(error = %e, "Error reading backend response stream");
                    break;
                }
            }
        }

        // Body terminator + empty trailer.
        if let Err(e) = bhttp_write_varint(&mut ohttp_writer, 0).await {
            warn!(error = %e, "Failed to write BHTTP body terminator");
            let _ = ohttp_writer.close().await;
            return;
        }
        if let Err(e) = bhttp_write_varint(&mut ohttp_writer, 0).await {
            warn!(error = %e, "Failed to write BHTTP trailer terminator");
            let _ = ohttp_writer.close().await;
            return;
        }
        if let Err(e) = ohttp_writer.close().await {
            warn!(error = %e, "Failed to close OHTTP stream");
        }
    });

    let body = Body::from_stream(tokio_util::io::ReaderStream::new(read_half));

    Ok((
        StatusCode::OK,
        [(
            HeaderName::from_static("content-type"),
            HeaderValue::from_static("message/ohttp-chunked-res"),
        )],
        body,
    )
        .into_response())
}

// ── BHTTP indeterminate-length framing helpers ───────────────────────────────

async fn bhttp_write_varint<W>(w: &mut W, v: u64) -> std::io::Result<()>
where
    W: futures_util::AsyncWrite + Unpin,
{
    if v < (1 << 6) {
        w.write_all(&[v as u8]).await
    } else if v < (1 << 14) {
        let bytes = ((v as u16) | (1 << 14)).to_be_bytes();
        w.write_all(&bytes).await
    } else if v < (1 << 30) {
        let bytes = ((v as u32) | (2 << 30)).to_be_bytes();
        w.write_all(&bytes).await
    } else if v < (1u64 << 62) {
        let bytes = (v | (3u64 << 62)).to_be_bytes();
        w.write_all(&bytes).await
    } else {
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "BHTTP varint value too large",
        ))
    }
}

async fn bhttp_write_vec<W>(w: &mut W, bytes: &[u8]) -> std::io::Result<()>
where
    W: futures_util::AsyncWrite + Unpin,
{
    bhttp_write_varint(w, bytes.len() as u64).await?;
    if !bytes.is_empty() {
        w.write_all(bytes).await?;
    }
    Ok(())
}

async fn write_indeterminate_response_header<W>(
    w: &mut W,
    status: u16,
    headers: &[(Vec<u8>, Vec<u8>)],
) -> std::io::Result<()>
where
    W: futures_util::AsyncWrite + Unpin,
{
    bhttp_write_varint(w, 3).await?; // framing indicator: response, indeterminate-length
    bhttp_write_varint(w, u64::from(status)).await?;
    for (name, value) in headers {
        bhttp_write_vec(w, name).await?;
        bhttp_write_vec(w, value).await?;
    }
    bhttp_write_varint(w, 0).await?; // header section terminator
    Ok(())
}

fn collect_response_headers(response: &reqwest::Response) -> Vec<(Vec<u8>, Vec<u8>)> {
    response
        .headers()
        .iter()
        .filter_map(|(name, value)| {
            let n = name.as_str();
            if n.eq_ignore_ascii_case("transfer-encoding")
                || n.eq_ignore_ascii_case("connection")
                || n.eq_ignore_ascii_case("content-length")
            {
                None
            } else {
                Some((n.as_bytes().to_vec(), value.as_bytes().to_vec()))
            }
        })
        .collect()
}

// ── Shared helpers ───────────────────────────────────────────────────────────

/// Parse a Binary HTTP request and build a loopback reqwest request targeting
/// `http://127.0.0.1:{server_port}{inner_path}`. Also returns the route
/// template of the inner path, used for logging.
///
/// If `outer_authorization` is a Bearer token it overrides any `Authorization`
/// inside the BHTTP payload and scrubs `X-Request-Hash` (trusted-gateway semantics).
fn parse_bhttp_and_build_loopback(
    state: &AppState,
    bhttp_request: &[u8],
    outer_authorization: Option<&HeaderValue>,
) -> Result<(reqwest::RequestBuilder, &'static str), OhttpError> {
    let inner_msg = bhttp::Message::read_bhttp(&mut Cursor::new(bhttp_request)).map_err(|e| {
        warn!("Failed to parse Binary HTTP request");
        OhttpError::BadRequest(format!("Invalid Binary HTTP request: {e}"))
    })?;

    let control = inner_msg.control();
    let method_bytes = control.method().ok_or_else(|| {
        OhttpError::BadRequest("OHTTP inner message is not a request".to_string())
    })?;
    let path_bytes = control.path().unwrap_or(b"/");

    let method_str = std::str::from_utf8(method_bytes)
        .map_err(|_| OhttpError::BadRequest("Invalid method encoding".to_string()))?;
    let path_str = std::str::from_utf8(path_bytes)
        .map_err(|_| OhttpError::BadRequest("Invalid path encoding".to_string()))?;

    let method: Method = method_str
        .parse()
        .map_err(|_| OhttpError::BadRequest(format!("Unsupported HTTP method: {method_str}")))?;

    // Validate path before URL construction: must start with '/' (BHTTP origin-form,
    // RFC 9110 §7.1) and must not start with '//' (avoids protocol-relative parsing).
    // Concatenating an unvalidated path into format!("http://host{path}") allows
    // userinfo injection — e.g. path="@evil.com/x" → host=evil.com (SSRF).
    if !path_str.starts_with('/') || path_str.starts_with("//") {
        return Err(OhttpError::BadRequest(format!(
            "Invalid inner request path: must start with '/' and not '//' (got {path_str:?})"
        )));
    }

    let loopback_url = format!("http://127.0.0.1:{}{}", state.config.server.port, path_str);
    let mut request_builder = state.http_client.request(method, &loopback_url);

    // Treat outer `Authorization: Bearer …` as relay-injected — it overrides the
    // inner auth and scrubs trusted-only inner headers.
    let relay_outer_bearer =
        outer_authorization.filter(|v| v.to_str().is_ok_and(|h| h.starts_with("Bearer ")));

    for field in inner_msg.header().fields() {
        let name_bytes = field.name();
        let value_bytes = field.value();

        let skip = name_bytes.eq_ignore_ascii_case(b"host")
            || name_bytes.eq_ignore_ascii_case(b"transfer-encoding")
            || name_bytes.eq_ignore_ascii_case(b"connection")
            || (relay_outer_bearer.is_some() && name_bytes.eq_ignore_ascii_case(b"authorization"))
            || (relay_outer_bearer.is_some() && name_bytes.eq_ignore_ascii_case(b"x-request-hash"));

        if skip {
            continue;
        }

        match (
            HeaderName::from_bytes(name_bytes),
            HeaderValue::from_bytes(value_bytes),
        ) {
            (Ok(name), Ok(value)) => {
                request_builder = request_builder.header(name, value);
            }
            _ => {
                warn!(
                    name_len = name_bytes.len(),
                    "Skipping invalid inner OHTTP header"
                );
            }
        }
    }

    if let Some(auth) = relay_outer_bearer {
        request_builder = request_builder.header(header::AUTHORIZATION, auth.clone());
    }

    let inner_content = inner_msg.content().to_vec();
    if !inner_content.is_empty() {
        request_builder = request_builder.body(inner_content);
    }

    Ok((request_builder, inner_route_for_log(path_str)))
}

/// Route templates reported for inner requests. `{...}` matches one segment.
const INNER_ROUTES: &[&str] = &[
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/rerank",
    "/v1/score",
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/audio/transcriptions",
    "/v1/privacy/classify",
    "/v1/privacy/redact",
    "/v1/systemone",
    "/v1/messages",
    "/v1/messages/count_tokens",
    "/v1/models",
    "/v1/model/list",
    "/v1/responses",
    "/v1/responses/{response_id}",
    "/v1/responses/{response_id}/cancel",
    "/v1/responses/{response_id}/input_items",
    "/v1/conversations",
    "/v1/conversations/batch",
    "/v1/conversations/{conversation_id}",
    "/v1/conversations/{conversation_id}/items",
    "/v1/files",
    "/v1/files/{file_id}",
    "/v1/files/{file_id}/content",
    "/v1/signature/{chat_id}",
    "/v1/attestation/report",
    "/v1/attestation/ita-token",
    "/v1/attestation/pins",
];

/// Route template for an inner path, or `other` when none matches.
fn inner_route_for_log(path: &str) -> &'static str {
    let path = path.split(['?', '#']).next().unwrap_or_default();
    let matches = |route: &str| {
        let mut segments = path.split('/');
        let mut parts = route.split('/');
        loop {
            match (parts.next(), segments.next()) {
                (None, None) => return true,
                (Some(part), Some(segment)) if part == segment => {}
                (Some(part), Some(segment)) if part.starts_with('{') && !segment.is_empty() => {}
                _ => return false,
            }
        }
    };
    if let Some(route) = INNER_ROUTES.iter().copied().find(|route| matches(route)) {
        return route;
    }
    match path.strip_prefix("/v1/model/") {
        Some(rest) if !rest.is_empty() => "/v1/model/{model_name}",
        _ => "other",
    }
}

async fn send_loopback(
    state: &AppState,
    gateway: &crate::ohttp_gateway::OhttpGateway,
    encapsulated: &[u8],
    request_builder: reqwest::RequestBuilder,
) -> Result<reqwest::Response, OhttpError> {
    let request = request_builder
        .build()
        .map_err(|_| OhttpError::BadRequest("Invalid inner request".into()))?;
    gateway.admit(request.headers(), encapsulated).await?;
    state.http_client.execute(request).await.map_err(|e| {
        warn!(error = %e, "OHTTP loopback request failed");
        OhttpError::Internal(format!("Loopback request failed: {e}"))
    })
}

fn copy_response_headers(response: &reqwest::Response, bhttp_msg: &mut bhttp::Message) {
    for (name, value) in response.headers() {
        let n = name.as_str();
        if !n.eq_ignore_ascii_case("transfer-encoding")
            && !n.eq_ignore_ascii_case("connection")
            && !n.eq_ignore_ascii_case("content-length")
        {
            bhttp_msg.put_header(n, value.as_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    use futures_util::io::Cursor as FuturesCursor;

    async fn varint_bytes(v: u64) -> Vec<u8> {
        let mut buf = FuturesCursor::new(Vec::new());
        bhttp_write_varint(&mut buf, v).await.unwrap();
        buf.into_inner()
    }

    #[tokio::test]
    async fn a_body_past_the_limit_is_413_and_is_not_read_past_it() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let pulled = std::sync::Arc::new(AtomicUsize::new(0));
        let counter = pulled.clone();
        let chunks = futures_util::stream::iter((0..1000).map(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok::<_, std::convert::Infallible>(bytes::Bytes::from(vec![0u8; 512]))
        }));
        let refused = read_bounded(Body::from_stream(chunks), 1024).await;
        let response = refused.unwrap_err().into_response();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        assert!(pulled.load(Ordering::SeqCst) <= 4, "stopped at the limit");

        let within = read_bounded(Body::from(vec![1u8; 1024]), 1024).await;
        assert_eq!(within.ok().map(|b| b.len()), Some(1024));
    }

    #[test]
    fn inner_route_for_log_uses_route_template() {
        for (path, want) in [
            ("/v1/chat/completions?a=1", "/v1/chat/completions"),
            ("/v1/models", "/v1/models"),
            ("/v1/conversations/batch", "/v1/conversations/batch"),
            (
                "/v1/conversations/item-1/items?limit=5",
                "/v1/conversations/{conversation_id}/items",
            ),
            ("/v1/model/value-a/value-b", "/v1/model/{model_name}"),
            ("/v1/model/list", "/v1/model/list"),
            ("/v1/value-a", "other"),
            ("/v1/files/item-1/value-a", "other"),
            ("/v1/conversations//items", "other"),
            ("/", "other"),
        ] {
            assert_eq!(inner_route_for_log(path), want, "{path}");
        }
    }

    #[tokio::test]
    async fn varint_encoding_matches_quic_lengths() {
        // 1-byte form: 0..=63
        assert_eq!(varint_bytes(0).await, vec![0x00]);
        assert_eq!(varint_bytes(63).await, vec![0x3f]);
        // 2-byte form: 64..=16383
        assert_eq!(varint_bytes(64).await, vec![0x40, 0x40]);
        assert_eq!(varint_bytes(16383).await, vec![0x7f, 0xff]);
        // 4-byte form: 16384..=1073741823
        assert_eq!(varint_bytes(16384).await, vec![0x80, 0x00, 0x40, 0x00]);
        // 8-byte form: large value
        let big = varint_bytes(0x3fff_ffff_ffff_ffff).await;
        assert_eq!(big.len(), 8);
        assert_eq!(big[0], 0xff);
    }

    #[tokio::test]
    async fn varint_roundtrips_through_bhttp_reader() {
        let mut buf = FuturesCursor::new(Vec::new());
        write_indeterminate_response_header(
            &mut buf,
            200,
            &[
                (b"content-type".to_vec(), b"application/json".to_vec()),
                (b"x-test".to_vec(), b"hello".to_vec()),
            ],
        )
        .await
        .unwrap();
        bhttp_write_vec(&mut buf, b"{\"a\":").await.unwrap();
        bhttp_write_vec(&mut buf, b"1}").await.unwrap();
        bhttp_write_varint(&mut buf, 0).await.unwrap(); // body terminator
        bhttp_write_varint(&mut buf, 0).await.unwrap(); // trailer terminator

        let bytes = buf.into_inner();
        assert_eq!(bytes[0], 3); // framing indicator: response indeterminate

        let msg = bhttp::Message::read_bhttp(&mut Cursor::new(&bytes[..])).unwrap();
        assert_eq!(msg.control().status().unwrap().code(), 200);
        assert_eq!(msg.content(), b"{\"a\":1}");
        assert_eq!(
            msg.header().get(b"content-type"),
            Some(b"application/json".as_ref())
        );
        assert_eq!(msg.header().get(b"x-test"), Some(b"hello".as_ref()));
    }

    #[tokio::test]
    async fn empty_body_roundtrips() {
        let mut buf = FuturesCursor::new(Vec::new());
        write_indeterminate_response_header(&mut buf, 204, &[])
            .await
            .unwrap();
        bhttp_write_varint(&mut buf, 0).await.unwrap(); // body terminator
        bhttp_write_varint(&mut buf, 0).await.unwrap(); // trailer terminator

        let bytes = buf.into_inner();
        let msg = bhttp::Message::read_bhttp(&mut Cursor::new(&bytes[..])).unwrap();
        assert_eq!(msg.control().status().unwrap().code(), 204);
        assert!(msg.content().is_empty());
    }
}
