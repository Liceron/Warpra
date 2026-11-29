//! Streamable HTTP server: an axum [`Router`] in front of [`McpServer`].
//!
//! Behaviour (specs: <https://modelcontextprotocol.io/specification/2025-06-18/basic/transports#streamable-http>
//! and <https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http>):
//!
//! * `POST`: one JSON-RPC message per request. Replies are `application/json`; notifications and
//!   client responses get `202`.
//! * 2026-07-28 requests (`params._meta` with a protocol version) are stateless: `MCP-Protocol-Version`,
//!   `Mcp-Method`, `Mcp-Name` and `Mcp-Param-*` must agree with the body (else `400` / `-32020`), an unsupported
//!   version is `400` / `-32022`, an unknown method `404`. No session is created.
//! * Handshake revisions: `initialize` mints an `Mcp-Session-Id`; later requests need it (`400` when missing,
//!   `404` when unknown or expired). `DELETE` ends the session. `GET` with a session opens an SSE stream
//!   carrying list-changed, resource-updated and log notifications. Batches are accepted only under 2025-03-26.
//! * Every request: `Origin` must be allow-listed when present (`403`), `Authorization: Bearer` must match
//!   when a token is configured (`401`), bodies over the limit are `413`.
//! * Cancellation: handshake sessions honour `notifications/cancelled` (the request ends with an empty `202`);
//!   a disconnect there does not cancel the work (2025-06-18: disconnection SHOULD NOT be read as cancellation).
//!   For stateless 2026-07-28 requests closing the connection is the cancellation signal, so a dropped request
//!   fires the tool's token.

use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::routing::any;
use axum::Router;
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use crate::error::{McpError, McpResult};
use crate::headers::*;
use crate::jsonrpc::{self, classify, codes, Incoming, JsonRpcError};
use crate::server::{batch_allowed, McpServer, ServerInner, Session};
use crate::types::{is_handshake_version, META_PROTOCOL_VERSION};

/// Settings of the HTTP front end.
#[derive(Clone)]
pub struct HttpServerOptions {
    /// Endpoint path.
    pub path: String,
    /// Require `Authorization: Bearer <token>` (compared in constant time).
    pub bearer_token: Option<String>,
    /// Origins allowed to call (exact match). Requests without an `Origin` header are not browsers and pass.
    pub allowed_origins: Vec<String>,
    /// Largest accepted request body.
    pub max_body_bytes: usize,
    /// Most live sessions; the least recently used is evicted beyond this.
    pub max_sessions: usize,
    /// Idle time after which a session expires.
    pub session_ttl: Duration,
    /// Allow [`McpServer::serve_http`] to bind a non-loopback address.
    pub allow_non_loopback: bool,
}

impl Default for HttpServerOptions {
    fn default() -> Self {
        Self {
            path: "/mcp".into(),
            bearer_token: None,
            allowed_origins: Vec::new(),
            max_body_bytes: 4 * 1024 * 1024,
            max_sessions: 1000,
            session_ttl: Duration::from_secs(3600),
            allow_non_loopback: false,
        }
    }
}

impl std::fmt::Debug for HttpServerOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HttpServerOptions")
            .field("path", &self.path)
            .field("bearer_token", &self.bearer_token.as_ref().map(|_| "[redacted]"))
            .field("allowed_origins", &self.allowed_origins)
            .field("max_body_bytes", &self.max_body_bytes)
            .field("max_sessions", &self.max_sessions)
            .field("session_ttl", &self.session_ttl)
            .field("allow_non_loopback", &self.allow_non_loopback)
            .finish()
    }
}

struct HttpState {
    server: Arc<ServerInner>,
    opts: HttpServerOptions,
    sessions: Mutex<HashMap<String, Arc<Session>>>,
}

impl HttpState {
    fn live_session(&self, id: Option<&str>) -> Option<Arc<Session>> {
        let now = Instant::now();
        let mut map = self.sessions.lock();
        map.retain(|_, s| {
            let alive = now.duration_since(*s.last_used.lock()) <= self.opts.session_ttl;
            if !alive {
                s.closed.cancel();
            }
            alive
        });
        let s = map.get(id?)?.clone();
        *s.last_used.lock() = now;
        Some(s)
    }

    fn create_session(&self) -> (String, Arc<Session>) {
        self.live_session(None);
        let id = uuid::Uuid::new_v4().to_string();
        let session = Session::new();
        let mut map = self.sessions.lock();
        map.insert(id.clone(), session.clone());
        while map.len() > self.opts.max_sessions {
            let oldest = map.iter().min_by_key(|(_, s)| *s.last_used.lock()).map(|(k, _)| k.clone());
            match oldest {
                Some(k) if k != id => {
                    if let Some(s) = map.remove(&k) {
                        s.closed.cancel();
                    }
                }
                _ => break,
            }
        }
        (id, session)
    }
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = (a.len() ^ b.len()) as u8;
    for i in 0..a.len().max(b.len()) {
        diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

fn json_response(status: StatusCode, body: &Value, extra: &[(&str, String)]) -> Response {
    let mut r = Response::new(Body::from(serde_json::to_vec(body).unwrap_or_default()));
    *r.status_mut() = status;
    r.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    for (k, v) in extra {
        if let (Ok(k), Ok(v)) = (header::HeaderName::from_bytes(k.as_bytes()), HeaderValue::from_str(v)) {
            r.headers_mut().insert(k, v);
        }
    }
    r
}

fn empty_response(status: StatusCode, extra: &[(&'static str, &str)]) -> Response {
    let mut r = Response::new(Body::empty());
    *r.status_mut() = status;
    for (k, v) in extra {
        r.headers_mut().insert(header::HeaderName::from_static(k), HeaderValue::from_str(v).unwrap_or(HeaderValue::from_static("")));
    }
    r
}

fn rpc_error_response(status: StatusCode, id: Option<&jsonrpc::RequestId>, e: &JsonRpcError) -> Response {
    json_response(status, &jsonrpc::response_err(id, e), &[])
}

fn lower_headers(h: &HeaderMap) -> BTreeMap<String, String> {
    h.iter().filter_map(|(k, v)| v.to_str().ok().map(|v| (k.as_str().to_ascii_lowercase(), v.to_string()))).collect()
}

fn meta_version(message: &Value) -> Option<String> {
    message.get("params")?.get("_meta")?.get(META_PROTOCOL_VERSION)?.as_str().map(str::to_string)
}

fn header_mismatch(message: &Value, headers: &BTreeMap<String, String>) -> Option<String> {
    for name in ["mcp-protocol-version", "mcp-method", "mcp-name"] {
        if let Some(v) = headers.get(name) {
            if !header_safe(v) {
                return Some(format!("The {name} header contains invalid characters."));
            }
        }
    }
    let version = headers.get("mcp-protocol-version");
    if version.is_none() || version.cloned() != meta_version(message) {
        return Some(format!("The {PROTOCOL_VERSION_HEADER} header does not match the protocol version in params._meta."));
    }
    let method = message.get("method").and_then(Value::as_str).unwrap_or("");
    if headers.get("mcp-method").map(String::as_str) != Some(method) {
        return Some(format!("The {METHOD_HEADER} header does not match the request method."));
    }
    if let Some(key) = name_key(method) {
        let body_value = message.get("params").and_then(|p| p.get(key)).and_then(Value::as_str);
        let Some(raw) = headers.get("mcp-name") else {
            return Some(format!("The {NAME_HEADER} header is required for {method}."));
        };
        if decode_value(raw).as_deref() != body_value {
            return Some(format!("The {NAME_HEADER} header does not match the request's '{key}'."));
        }
    }
    None
}

fn status_for_modern(e: &JsonRpcError) -> StatusCode {
    match e.code {
        codes::METHOD_NOT_FOUND => StatusCode::NOT_FOUND,
        codes::PARSE_ERROR
        | codes::INVALID_REQUEST
        | codes::INVALID_PARAMS
        | codes::HEADER_MISMATCH
        | codes::MISSING_REQUIRED_CLIENT_CAPABILITY
        | codes::UNSUPPORTED_PROTOCOL_VERSION => StatusCode::BAD_REQUEST,
        _ => StatusCode::OK,
    }
}

async fn handle(State(st): State<Arc<HttpState>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    if let Some(origin) = parts.headers.get(header::ORIGIN) {
        let ok = origin.to_str().map(|o| st.opts.allowed_origins.iter().any(|a| a == o)).unwrap_or(false);
        if !ok {
            return rpc_error_response(StatusCode::FORBIDDEN, None, &JsonRpcError::new(codes::INVALID_REQUEST, "origin not allowed"));
        }
    }
    if let Some(token) = &st.opts.bearer_token {
        let supplied = parts.headers.get(header::AUTHORIZATION).map(|v| v.as_bytes()).unwrap_or(b"");
        if !ct_eq(supplied, format!("Bearer {token}").as_bytes()) {
            let mut r = json_response(StatusCode::UNAUTHORIZED, &json!({"error": "unauthorized"}), &[]);
            r.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            return r;
        }
    }
    let headers = lower_headers(&parts.headers);
    let handshake_ok = !st.server.config.protocol_versions.iter().all(|v| !is_handshake_version(v));
    let session_header = headers.get("mcp-session-id").cloned();
    match parts.method {
        Method::DELETE => {
            if !handshake_ok {
                return empty_response(StatusCode::METHOD_NOT_ALLOWED, &[("allow", "POST")]);
            }
            let Some(id) = session_header else { return empty_response(StatusCode::BAD_REQUEST, &[]) };
            match st.sessions.lock().remove(&id) {
                Some(s) => {
                    s.closed.cancel();
                    empty_response(StatusCode::OK, &[])
                }
                None => empty_response(StatusCode::NOT_FOUND, &[]),
            }
        }
        Method::GET => {
            let allow = if handshake_ok { "GET, POST, DELETE" } else { "POST" };
            let Some(id) = session_header.filter(|_| handshake_ok) else {
                return empty_response(StatusCode::METHOD_NOT_ALLOWED, &[("allow", allow)]);
            };
            match st.live_session(Some(&id)) {
                Some(session) => sse_stream(&st, session),
                None => empty_response(StatusCode::NOT_FOUND, &[]),
            }
        }
        Method::POST => {
            let bytes = match axum::body::to_bytes(body, st.opts.max_body_bytes).await {
                Ok(b) => b,
                Err(_) => return json_response(StatusCode::PAYLOAD_TOO_LARGE, &json!({"error": "request body too large"}), &[]),
            };
            // Dropping this future (client went away) cancels the running tool.
            let cancel = CancellationToken::new();
            let _guard = cancel.clone().drop_guard();
            post(&st, &headers, session_header, bytes, &cancel).await
        }
        _ => empty_response(StatusCode::METHOD_NOT_ALLOWED, &[("allow", "POST, DELETE")]),
    }
}

fn sse_stream(st: &Arc<HttpState>, session: Arc<Session>) -> Response {
    let mut rx = st.server.events.subscribe();
    let stream = async_stream::stream! {
        let mut tick = tokio::time::interval(Duration::from_secs(15));
        tick.tick().await;
        loop {
            tokio::select! {
                _ = session.closed.cancelled() => break,
                _ = tick.tick() => yield Ok::<Bytes, Infallible>(Bytes::from_static(b": keep-alive\n\n")),
                ev = rx.recv() => match ev {
                    Ok(ev) => if let Some(n) = session.notification_for(&ev) {
                        yield Ok(Bytes::from(format!("event: message\ndata: {n}\n\n")));
                    },
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
        }
    };
    let mut r = Response::new(Body::from_stream(stream));
    let h = r.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert("x-accel-buffering", HeaderValue::from_static("no"));
    r
}

async fn post(st: &Arc<HttpState>, headers: &BTreeMap<String, String>, session_id: Option<String>, body: Bytes, cancel: &CancellationToken) -> Response {
    let bad = |code: i64, msg: &str| rpc_error_response(StatusCode::BAD_REQUEST, None, &JsonRpcError::new(code, msg));
    let message: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return bad(codes::PARSE_ERROR, "Parse error"),
    };
    let header_version = headers.get("mcp-protocol-version").cloned();
    if let Value::Array(items) = &message {
        return post_batch(st, items, session_id, header_version, cancel).await;
    }
    let incoming = match classify(&message) {
        Ok(i) => i,
        Err(e) => return rpc_error_response(StatusCode::BAD_REQUEST, None, &e),
    };
    let modern = meta_version(&message).is_some() || header_version.as_deref().is_some_and(|v| !is_handshake_version(v));
    if modern {
        return post_modern(st, &message, incoming, headers, cancel).await;
    }
    // Handshake era.
    if let Incoming::Request { id, method, params } = &incoming {
        if method == "initialize" {
            let (new_id, session) = st.create_session();
            let reply = st.server.dispatch(&session, id, method, params.clone(), cancel).await;
            if reply.is_err() {
                st.sessions.lock().remove(&new_id);
            }
            return match reply {
                Ok(r) => json_response(StatusCode::OK, &jsonrpc::response_ok(id, r), &[("mcp-session-id", new_id)]),
                Err(e) => json_response(StatusCode::OK, &jsonrpc::response_err(Some(id), &e), &[]),
            };
        }
    }
    let Some(session) = st.live_session(session_id.as_deref()) else {
        let status = if session_id.is_some() { StatusCode::NOT_FOUND } else { StatusCode::BAD_REQUEST };
        let id = match &incoming {
            Incoming::Request { id, .. } => Some(id.clone()),
            _ => None,
        };
        return rpc_error_response(status, id.as_ref(), &JsonRpcError::new(codes::SERVER_ERROR, "Missing or unknown Mcp-Session-Id."));
    };
    if let Some(v) = &header_version {
        if !st.server.config.protocol_versions.iter().any(|s| s == v) {
            return bad(codes::INVALID_REQUEST, &format!("Unsupported MCP-Protocol-Version {v}"));
        }
    }
    match incoming {
        Incoming::Request { id, method, params } => serve_handshake_request(st, session, id, method, params).await,
        Incoming::Notification { method, params } => {
            if method == "notifications/cancelled" {
                let target = params.as_ref().and_then(|p| p.get("requestId")).and_then(jsonrpc::RequestId::from_value);
                if let Some(t) = target.and_then(|id| session.inflight.lock().get(&id).cloned()) {
                    t.cancel();
                }
            }
            empty_response(StatusCode::ACCEPTED, &[])
        }
        Incoming::Response { .. } => empty_response(StatusCode::ACCEPTED, &[]),
    }
}

/// How long a cancelled handler may keep running before it is aborted.
const CANCEL_GRACE: Duration = Duration::from_millis(500);

/// One request of a handshake-era session. Cancellation is explicit (`notifications/cancelled`): the
/// 2025-06-18 spec says a disconnect SHOULD NOT be read as cancellation, so the work runs in its own task
/// and finishes even when the client goes away. A cancelled request gets an empty `202`.
async fn serve_handshake_request(st: &Arc<HttpState>, session: Arc<Session>, id: jsonrpc::RequestId, method: String, params: Option<Value>) -> Response {
    let token = CancellationToken::new();
    session.inflight.lock().insert(id.clone(), token.clone());
    let (server, s2, id2, t2) = (st.server.clone(), session.clone(), id.clone(), token.clone());
    let mut task = tokio::spawn(async move {
        let r = server.dispatch(&s2, &id2, &method, params, &t2).await;
        s2.inflight.lock().remove(&id2);
        r
    });
    let out = tokio::select! {
        r = &mut task => Some(r.unwrap_or_else(|_| Err(JsonRpcError::internal()))),
        _ = token.cancelled() => {
            if tokio::time::timeout(CANCEL_GRACE, &mut task).await.is_err() {
                task.abort();
            }
            None
        }
    };
    session.inflight.lock().remove(&id);
    match out {
        Some(Ok(r)) => json_response(StatusCode::OK, &jsonrpc::response_ok(&id, r), &[]),
        Some(Err(e)) => json_response(StatusCode::OK, &jsonrpc::response_err(Some(&id), &e), &[]),
        None => empty_response(StatusCode::ACCEPTED, &[]),
    }
}

async fn post_batch(st: &Arc<HttpState>, items: &[Value], session_id: Option<String>, header_version: Option<String>, cancel: &CancellationToken) -> Response {
    let bad = |msg: &str| rpc_error_response(StatusCode::BAD_REQUEST, None, &JsonRpcError::new(codes::INVALID_REQUEST, msg));
    let Some(session) = st.live_session(session_id.as_deref()) else {
        return bad("A batch needs an established session (Mcp-Session-Id).");
    };
    let version = session.version.lock().clone().or(header_version);
    if items.is_empty() || !batch_allowed(version.as_deref()) {
        return bad("JSON-RPC batching is not supported by the negotiated protocol version.");
    }
    let mut out = Vec::new();
    for item in items {
        match classify(item) {
            Ok(Incoming::Request { id, method, .. }) if method == "initialize" => {
                out.push(jsonrpc::response_err(Some(&id), &JsonRpcError::new(codes::INVALID_REQUEST, "The initialize request must not be part of a batch.")));
            }
            Ok(Incoming::Request { id, method, params }) => out.push(match st.server.dispatch(&session, &id, &method, params, cancel).await {
                Ok(r) => jsonrpc::response_ok(&id, r),
                Err(e) => jsonrpc::response_err(Some(&id), &e),
            }),
            Ok(_) => {}
            Err(e) => out.push(jsonrpc::response_err(None, &e)),
        }
    }
    if out.is_empty() {
        empty_response(StatusCode::ACCEPTED, &[])
    } else {
        json_response(StatusCode::OK, &Value::Array(out), &[])
    }
}

async fn post_modern(st: &Arc<HttpState>, message: &Value, incoming: Incoming, headers: &BTreeMap<String, String>, cancel: &CancellationToken) -> Response {
    let (id, method, params) = match incoming {
        Incoming::Request { id, method, params } => (id, method, params),
        // The 2026-07-28 core defines no client notifications over HTTP; accept and drop.
        _ => return empty_response(StatusCode::ACCEPTED, &[]),
    };
    let err = |status: StatusCode, e: JsonRpcError| rpc_error_response(status, Some(&id), &e);
    let params_value = params.clone().unwrap_or(Value::Null);
    let envelope = st.server.check_envelope(&params_value);
    let mismatch = header_mismatch(message, headers);
    if let Err(e) = &envelope {
        if e.code == codes::INVALID_PARAMS {
            return err(StatusCode::BAD_REQUEST, e.clone());
        }
    }
    if let Some(m) = mismatch {
        return err(StatusCode::BAD_REQUEST, JsonRpcError::new(codes::HEADER_MISMATCH, m));
    }
    if let Err(e) = envelope {
        return err(StatusCode::BAD_REQUEST, e);
    }
    if method == "tools/call" {
        let name = params_value.get("name").and_then(Value::as_str).unwrap_or("");
        if let (Some(def), Some(args)) = (st.server.tool_definition(name), params_value.get("arguments").filter(|a| a.is_object())) {
            let paths = header_paths(&def.input_schema).unwrap_or_default();
            if let Some(reason) = check_param_headers(&paths, args, headers) {
                return err(StatusCode::BAD_REQUEST, JsonRpcError::new(codes::HEADER_MISMATCH, reason));
            }
        }
    }
    let session = Session::new(); // stateless: a throwaway session per request
    match st.server.dispatch(&session, &id, &method, params, cancel).await {
        Ok(r) => json_response(StatusCode::OK, &jsonrpc::response_ok(&id, r), &[]),
        Err(e) => {
            let status = status_for_modern(&e);
            err(status, e)
        }
    }
}

/// A running HTTP listener started by [`McpServer::serve_http`].
pub struct HttpServerHandle {
    /// The address actually bound.
    pub addr: SocketAddr,
    shutdown: CancellationToken,
    task: tokio::task::JoinHandle<()>,
}

impl HttpServerHandle {
    /// Stop accepting connections and wait for the listener to finish.
    pub async fn shutdown(self) {
        self.shutdown.cancel();
        let _ = self.task.await;
    }
}

impl McpServer {
    /// The Streamable HTTP endpoint using the options in [`crate::ServerConfig::http`].
    pub fn router(&self) -> Router {
        self.router_with(self.inner.config.http.clone())
    }

    /// The Streamable HTTP endpoint with explicit options.
    pub fn router_with(&self, opts: HttpServerOptions) -> Router {
        let path = opts.path.clone();
        let state = Arc::new(HttpState { server: self.inner.clone(), opts, sessions: Mutex::new(HashMap::new()) });
        Router::new().route(&path, any(handle)).with_state(state)
    }

    /// Bind `addr` and serve [`McpServer::router`]. Refuses a non-loopback address unless
    /// `http.allow_non_loopback` is set (the spec says local servers SHOULD bind only to localhost).
    pub async fn serve_http(&self, addr: SocketAddr) -> McpResult<HttpServerHandle> {
        let opts = self.inner.config.http.clone();
        if !addr.ip().is_loopback() && !opts.allow_non_loopback {
            return Err(McpError::Config(format!(
                "refusing to bind non-loopback address {}; set HttpServerOptions::allow_non_loopback (and a bearer token)",
                addr.ip()
            )));
        }
        let listener = TcpListener::bind(addr).await.map_err(|e| McpError::Transport(format!("bind failed: {e}")))?;
        let addr = listener.local_addr().map_err(|e| McpError::Transport(e.to_string()))?;
        let app = self.router_with(opts);
        let shutdown = CancellationToken::new();
        let token = shutdown.clone();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).with_graceful_shutdown(async move { token.cancelled().await }).await;
        });
        Ok(HttpServerHandle { addr, shutdown, task })
    }

    /// Serve on `127.0.0.1:<port>` (port 0 picks a free one).
    pub async fn serve_http_loopback(&self, port: u16) -> McpResult<HttpServerHandle> {
        self.serve_http(SocketAddr::new(IpAddr::from([127, 0, 0, 1]), port)).await
    }
}
