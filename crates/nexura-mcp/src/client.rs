//! [`McpClient`]: connect, negotiate the protocol revision, call tools, read resources and prompts.
//!
//! Negotiation prefers the stateless 2026-07-28 revision and falls back to the `initialize`
//! handshake (2025-11-25 .. 2024-11-05). The era is decided once per connection:
//!
//! 1. `server/discover` is sent with the version in `params._meta` (and, over HTTP, the metadata headers).
//! 2. A result listing a modern version we speak keeps the session modern: every later request carries the
//!    `_meta` envelope and no handshake happens.
//! 3. Error `-32022` retries once with a mutual modern version, falls back to the handshake when only
//!    handshake versions are listed, and fails with [`McpError::ProtocolVersionMismatch`] otherwise.
//! 4. Any other error (legacy `-32601`/`-32602`, HTTP 400/404/405 that is not a modern error, or on a stream
//!    transport no answer within `discover_timeout`) means a legacy server: `initialize` runs.
//!
//! Pin a revision with [`ClientConfig::protocol_version`] to skip detection.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use nexura_core::canonical::canonical_digest;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

use crate::error::{McpError, McpResult};
use crate::headers::{header_paths, HeaderPaths};
use crate::jsonrpc::{codes, JsonRpcError};
use crate::peer::{IncomingRequest, Peer, PeerHandler, PeerRole, RequestOptions};
use crate::transport::{McpTransport, TransportKind};
use crate::types::*;

/// Answers requests the server sends to the client (legacy eras) or asks for through
/// multi-round-trip `inputRequests` (2026-07-28). Override what you support and declare it in
/// [`ClientHandler::capabilities`].
#[async_trait]
pub trait ClientHandler: Send + Sync + 'static {
    /// Capabilities declared to the server. Declare `sampling` / `elicitation` / `roots` only for
    /// the hooks you implement.
    fn capabilities(&self) -> ClientCapabilities {
        ClientCapabilities::default()
    }

    /// `sampling/createMessage`: produce a model completion for the server.
    async fn create_message(&self, _params: CreateMessageParams) -> Result<CreateMessageResult, JsonRpcError> {
        Err(JsonRpcError::method_not_found("sampling/createMessage"))
    }

    /// `elicitation/create`: ask the user for input.
    async fn elicit(&self, _params: ElicitParams) -> Result<ElicitResult, JsonRpcError> {
        Err(JsonRpcError::method_not_found("elicitation/create"))
    }

    /// `roots/list`: the filesystem roots the client exposes.
    async fn list_roots(&self) -> Result<Vec<Root>, JsonRpcError> {
        Err(JsonRpcError::method_not_found("roots/list"))
    }
}

/// Which protocol family the connection speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Era {
    /// Stateless 2026-07-28: no handshake, `_meta` on every request.
    Modern,
    /// `initialize` handshake (2025-11-25 .. 2024-11-05).
    Legacy,
}

/// Client settings.
#[derive(Clone)]
pub struct ClientConfig {
    /// Identity sent to the server.
    pub client_info: Implementation,
    /// Default deadline for one request.
    pub request_timeout: Duration,
    /// How long a stream transport has to answer the `server/discover` probe before the server is
    /// treated as legacy.
    pub discover_timeout: Duration,
    /// `None` detects the era; a modern version pins it (no fallback); a handshake version runs
    /// `initialize` offering it.
    pub protocol_version: Option<String>,
    /// Hooks for server-to-client requests.
    pub handler: Option<Arc<dyn ClientHandler>>,
    /// Upper bound on multi-round-trip retries of one request.
    pub max_input_rounds: usize,
    /// A pinned tool call re-lists tools when the last listing is older than this.
    pub tool_list_max_age: Duration,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            client_info: Implementation::new("nexura-mcp", env!("CARGO_PKG_VERSION")),
            request_timeout: Duration::from_secs(60),
            discover_timeout: Duration::from_secs(10),
            protocol_version: None,
            handler: None,
            max_input_rounds: 8,
            tool_list_max_age: Duration::from_secs(30),
        }
    }
}

/// Callback for `notifications/progress`.
pub type ProgressFn = Arc<dyn Fn(Progress) + Send + Sync>;

/// Per-call options for [`McpClient::call_tool_with`] and friends.
#[derive(Clone, Default)]
pub struct CallOptions {
    /// Deadline (default: the client's `request_timeout`).
    pub timeout: Option<Duration>,
    /// Cancel the call when this fires (sends `notifications/cancelled` where the transport allows).
    pub cancel: Option<CancellationToken>,
    /// Receive progress updates (sets `_meta.progressToken`).
    pub progress: Option<ProgressFn>,
    /// Fail with [`McpError::ToolReplaced`] unless the server's current definition has this digest
    /// (see [`tool_digest`]); forces a fresh `tools/list` when the listing is stale.
    pub expected_digest: Option<String>,
}

struct Shared {
    handler: Option<Arc<dyn ClientHandler>>,
    notifications: broadcast::Sender<Notification>,
    tools_changed: AtomicBool,
    progress: Mutex<HashMap<String, ProgressFn>>,
}

impl Shared {
    /// Answer a request from the server (also used for multi-round-trip input requests).
    async fn answer(&self, method: &str, params: Value) -> Result<Value, JsonRpcError> {
        let bad = |e: serde_json::Error| JsonRpcError::invalid_params(format!("Invalid params: {e}"));
        match (method, &self.handler) {
            ("ping", _) => Ok(json!({})),
            ("sampling/createMessage", Some(h)) => {
                let r = h.create_message(serde_json::from_value(params).map_err(bad)?).await?;
                serde_json::to_value(r).map_err(|_| JsonRpcError::internal())
            }
            ("elicitation/create", Some(h)) => {
                let r = h.elicit(serde_json::from_value(params).map_err(bad)?).await?;
                serde_json::to_value(r).map_err(|_| JsonRpcError::internal())
            }
            ("roots/list", Some(h)) => Ok(json!({"roots": h.list_roots().await?})),
            _ => Err(JsonRpcError::new(codes::METHOD_NOT_FOUND, format!("Method not supported: {method}"))),
        }
    }
}

struct ClientHandlerAdapter {
    shared: Arc<Shared>,
}

#[async_trait]
impl PeerHandler for ClientHandlerAdapter {
    async fn on_request(&self, _peer: &Peer, req: IncomingRequest) -> Result<Value, JsonRpcError> {
        self.shared.answer(&req.method, req.params.unwrap_or_else(|| json!({}))).await
    }

    async fn on_notification(&self, _peer: &Peer, method: &str, params: Option<Value>) {
        match method {
            "notifications/tools/list_changed" => self.shared.tools_changed.store(true, Ordering::SeqCst),
            "notifications/progress" => {
                if let Some(p) = params.clone().and_then(|p| serde_json::from_value::<Progress>(p).ok()) {
                    let key = token_key(&p.progress_token);
                    let cb = self.shared.progress.lock().get(&key).cloned();
                    if let Some(cb) = cb {
                        cb(p);
                    }
                }
            }
            _ => {}
        }
        let _ = self.shared.notifications.send(Notification { method: method.to_string(), params });
    }
}

fn token_key(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[derive(Default)]
struct State {
    era: Option<Era>,
    server_version: Option<String>,
    info: Option<ServerInfo>,
    cache_hints: HashMap<String, CacheHint>,
    digests: HashMap<String, String>,
    tools_listed_at: Option<Instant>,
}

struct Inner {
    peer: Peer,
    config: ClientConfig,
    shared: Arc<Shared>,
    state: Mutex<State>,
    counter: AtomicU64,
}

impl Drop for Inner {
    fn drop(&mut self) {
        self.peer.shutdown_now();
    }
}

/// A connected MCP client. Cloning shares the connection.
#[derive(Clone)]
pub struct McpClient {
    inner: Arc<Inner>,
}

/// Digest of a tool's identity and input schema, used to detect tool replacement between listing
/// and calling.
pub fn tool_digest(def: &ToolDefinition) -> String {
    canonical_digest(&json!({"name": def.name, "inputSchema": def.input_schema})).unwrap_or_default()
}

fn short(d: &str) -> String {
    d.chars().take(12).collect()
}

impl McpClient {
    /// Connect over `transport` and negotiate the protocol revision.
    pub async fn connect(transport: Arc<dyn McpTransport>, config: ClientConfig) -> McpResult<McpClient> {
        if let Some(v) = &config.protocol_version {
            if !supported_versions().contains(v) {
                return Err(McpError::Config(format!("Unsupported MCP protocol version '{v}'; choose one of {:?}.", supported_versions())));
            }
        }
        let (tx, _) = broadcast::channel(256);
        let shared = Arc::new(Shared { handler: config.handler.clone(), notifications: tx, tools_changed: AtomicBool::new(false), progress: Mutex::new(HashMap::new()) });
        let peer = Peer::start(transport, PeerRole::Client, Arc::new(ClientHandlerAdapter { shared: shared.clone() }));
        let client = McpClient { inner: Arc::new(Inner { peer, config, shared, state: Mutex::new(State::default()), counter: AtomicU64::new(0) }) };
        if let Err(e) = client.negotiate().await {
            let _ = client.inner.peer.close().await;
            return Err(e);
        }
        Ok(client)
    }

    /// Era of the connection.
    pub fn era(&self) -> Option<Era> {
        self.inner.state.lock().era
    }

    /// True once the session speaks a stateless revision.
    pub fn is_modern(&self) -> bool {
        self.era() == Some(Era::Modern)
    }

    /// The negotiated protocol revision.
    pub fn protocol_version(&self) -> Option<String> {
        self.inner.state.lock().server_version.clone()
    }

    /// What the server reported during negotiation.
    pub fn server_info(&self) -> Option<ServerInfo> {
        self.inner.state.lock().info.clone()
    }

    /// Server capabilities.
    pub fn capabilities(&self) -> ServerCapabilities {
        self.inner.state.lock().info.as_ref().map(|i| i.capabilities.clone()).unwrap_or_default()
    }

    /// Latest freshness hint of a cacheable method (2026-07-28).
    pub fn cache_hint(&self, method: &str) -> Option<CacheHint> {
        self.inner.state.lock().cache_hints.get(method).cloned()
    }

    /// Subscribe to server notifications (`notifications/tools/list_changed`, `.../message`, ...).
    pub fn notifications(&self) -> broadcast::Receiver<Notification> {
        self.inner.shared.notifications.subscribe()
    }

    /// True once the server announced a tool list change since the last [`McpClient::list_tools`].
    pub fn tools_changed(&self) -> bool {
        self.inner.shared.tools_changed.load(Ordering::SeqCst)
    }

    /// The transport (e.g. to read a stdio server's stderr tail).
    pub fn transport(&self) -> &Arc<dyn McpTransport> {
        self.inner.peer.transport()
    }

    /// Close the connection.
    pub async fn close(&self) -> McpResult<()> {
        self.inner.peer.close().await
    }

    // ------------------------------------------------------------------ wire

    fn client_capabilities(&self) -> ClientCapabilities {
        self.inner.config.handler.as_ref().map(|h| h.capabilities()).unwrap_or_default()
    }

    fn envelope(&self, version: &str) -> Value {
        json!({
            META_PROTOCOL_VERSION: version,
            META_CLIENT_INFO: self.inner.config.client_info,
            META_CLIENT_CAPABILITIES: self.client_capabilities(),
        })
    }

    fn req_options(&self, timeout: Option<Duration>, cancel: Option<CancellationToken>, no_cancel_notification: bool) -> RequestOptions {
        RequestOptions { timeout: Some(timeout.unwrap_or(self.inner.config.request_timeout)), cancel, no_cancel_notification }
    }

    /// One request; `version` set means a modern request: the `_meta` envelope is merged into a copy of `params`.
    async fn exchange(&self, method: &str, params: Value, version: Option<&str>, opts: &RequestOptions, progress_token: Option<&str>) -> McpResult<Value> {
        let mut body = match params {
            Value::Object(o) => o,
            _ => Map::new(),
        };
        let mut meta = body.remove("_meta").and_then(|m| if let Value::Object(o) = m { Some(o) } else { None }).unwrap_or_default();
        if let Some(v) = version {
            if let Value::Object(env) = self.envelope(v) {
                meta.extend(env);
            }
        }
        if let Some(t) = progress_token {
            meta.insert("progressToken".into(), json!(t));
        }
        if !meta.is_empty() {
            body.insert("_meta".into(), Value::Object(meta));
        }
        self.inner.peer.request(method, Some(Value::Object(body)), opts).await
    }

    /// A request in the session's era; modern results are unwrapped and checked.
    async fn send_request(&self, method: &str, params: Value, call: &CallOptions) -> McpResult<Value> {
        let (era, version) = {
            let s = self.inner.state.lock();
            (s.era, s.server_version.clone())
        };
        let on_http = self.transport().kind() == TransportKind::Http;
        let token = call.progress.as_ref().map(|_| format!("p{}", self.inner.counter.fetch_add(1, Ordering::SeqCst)));
        if let (Some(t), Some(cb)) = (&token, &call.progress) {
            self.inner.shared.progress.lock().insert(t.clone(), cb.clone());
        }
        let out = self.send_inner(method, params, call, era, version, on_http, token.as_deref()).await;
        if let Some(t) = &token {
            self.inner.shared.progress.lock().remove(t);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_inner(
        &self,
        method: &str,
        params: Value,
        call: &CallOptions,
        era: Option<Era>,
        version: Option<String>,
        on_http: bool,
        token: Option<&str>,
    ) -> McpResult<Value> {
        let modern = era == Some(Era::Modern);
        // Stateless HTTP: closing the response stream is the cancellation signal, not a notification.
        let opts = self.req_options(call.timeout, call.cancel.clone(), modern && on_http);
        if !modern {
            return self.exchange(method, params, None, &opts, token).await;
        }
        let version = version.ok_or_else(|| McpError::InvalidResult("modern session without a version".into()))?;
        let mut result = self.exchange(method, params.clone(), Some(&version), &opts, token).await?;
        let mut rounds = 0;
        loop {
            let rt = result.get("resultType").and_then(Value::as_str).unwrap_or("complete").to_string();
            if rt == "complete" {
                break;
            }
            if rt != "input_required" || !MRTR_METHODS.contains(&method) {
                return Err(McpError::InvalidResult(format!("MCP server answered '{method}' with an invalid resultType '{rt}'.")));
            }
            rounds += 1;
            if rounds > self.inner.config.max_input_rounds {
                return Err(McpError::InvalidResult(format!(
                    "MCP server kept asking for input on '{method}' ({} rounds); giving up.",
                    self.inner.config.max_input_rounds
                )));
            }
            let retry = self.retry_params(method, &params, &result).await?;
            result = self.exchange(method, retry, Some(&version), &opts, token).await?;
        }
        if CACHEABLE_METHODS.contains(&method) {
            self.record_cache_hint(method, &result);
        }
        Ok(result)
    }

    async fn retry_params(&self, method: &str, original: &Value, interim: &Value) -> McpResult<Value> {
        let requests = interim.get("inputRequests");
        let state = interim.get("requestState");
        if requests.is_none() && state.is_none() {
            return Err(McpError::InvalidResult(format!("MCP server's input_required answer to '{method}' has neither inputRequests nor requestState.")));
        }
        let mut retry = original.as_object().cloned().unwrap_or_default();
        if let Some(reqs) = requests {
            let reqs = reqs.as_object().ok_or_else(|| McpError::InvalidResult("MCP inputRequests must be an object.".into()))?;
            if self.inner.config.handler.is_none() {
                let mut kinds: Vec<String> = reqs.values().filter_map(|r| r.get("method").and_then(Value::as_str)).map(str::to_string).collect();
                kinds.sort();
                kinds.dedup();
                return Err(McpError::InputRequired { method: method.to_string(), requested: kinds });
            }
            let mut responses = Map::new();
            for (key, req) in reqs {
                let m = req.get("method").and_then(Value::as_str).ok_or_else(|| McpError::InvalidResult("Each MCP input request must be an object with a method.".into()))?;
                let p = req.get("params").cloned().unwrap_or_else(|| json!({}));
                let answer = self.inner.shared.answer(m, p).await.map_err(McpError::JsonRpc)?;
                responses.insert(key.clone(), answer);
            }
            retry.insert("inputResponses".into(), Value::Object(responses));
        }
        if let Some(s) = state {
            let s = s.as_str().ok_or_else(|| McpError::InvalidResult("MCP requestState must be a string.".into()))?;
            retry.insert("requestState".into(), json!(s)); // echoed verbatim
        }
        Ok(Value::Object(retry))
    }

    fn record_cache_hint(&self, method: &str, result: &Value) {
        let ttl = result.get("ttlMs").and_then(Value::as_i64).filter(|t| *t > 0).unwrap_or(0) as u64;
        let scope = match result.get("cacheScope").and_then(Value::as_str) {
            Some(s @ ("public" | "private")) => s.to_string(),
            _ => "private".to_string(),
        };
        self.inner.state.lock().cache_hints.insert(method.to_string(), CacheHint { ttl_ms: ttl, scope, received_at: Instant::now() });
    }

    // ------------------------------------------------------------ negotiation

    async fn negotiate(&self) -> McpResult<()> {
        let wanted = self.inner.config.protocol_version.clone();
        if wanted.as_deref().is_none_or(is_modern_version) && self.discover(wanted.as_deref()).await? {
            return Ok(());
        }
        let offer = wanted.filter(|w| is_handshake_version(w));
        self.handshake(offer.as_deref()).await
    }

    /// Probe `server/discover`. `true` when the connection was adopted as modern; `false` for a legacy server.
    async fn discover(&self, pinned: Option<&str>) -> McpResult<bool> {
        let mut version = pinned.unwrap_or(MODERN_PROTOCOL_VERSIONS[0]).to_string();
        let cfg = &self.inner.config;
        let probe_timeout = if self.transport().kind() == TransportKind::Http { cfg.request_timeout } else { cfg.discover_timeout.min(cfg.request_timeout) };
        let opts = RequestOptions { timeout: Some(probe_timeout), cancel: None, no_cancel_notification: true };
        let supported_all = supported_versions();
        for attempt in 0..2 {
            let raw = match self.exchange("server/discover", json!({}), Some(&version), &opts, None).await {
                Ok(r) => r,
                Err(McpError::JsonRpc(e)) if e.code == codes::UNSUPPORTED_PROTOCOL_VERSION => {
                    let supported = supported_list(e.data.as_ref());
                    let mutual: Vec<&str> = MODERN_PROTOCOL_VERSIONS.iter().copied().filter(|v| supported.iter().any(|s| s == v)).collect();
                    if let (Some(m), 0, None) = (mutual.first(), attempt, pinned) {
                        version = m.to_string();
                        continue;
                    }
                    if pinned.is_none() && supported.iter().any(|v| is_handshake_version(v)) {
                        return Ok(false);
                    }
                    return Err(McpError::ProtocolVersionMismatch { received: supported.first().cloned().unwrap_or_else(|| "<none>".into()), supported: supported_all });
                }
                Err(McpError::JsonRpc(e)) if codes::MODERN_ERROR_CODES.contains(&e.code) => return Err(McpError::JsonRpc(e)),
                Err(McpError::JsonRpc(_)) => return pinned_or_legacy(pinned),
                Err(McpError::HttpStatus { status: 400 | 404 | 405 }) => return pinned_or_legacy(pinned),
                Err(McpError::Timeout { .. }) if self.transport().kind() != TransportKind::Http => return pinned_or_legacy(pinned),
                Err(e) => return Err(e),
            };
            let Some(list) = raw.get("supportedVersions").and_then(Value::as_array) else {
                if pinned.is_some() {
                    return Err(McpError::InvalidResult("MCP server answered server/discover with an invalid result.".into()));
                }
                return Ok(false); // not evidence of a modern server
            };
            let supported: Vec<String> = list.iter().map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).collect();
            let chosen = if supported.contains(&version) { Some(version.clone()) } else { MODERN_PROTOCOL_VERSIONS.iter().find(|v| supported.iter().any(|s| s == *v)).map(|v| v.to_string()) };
            match chosen {
                Some(c) if pinned.is_none_or(|p| p == c) => {
                    self.adopt(&c, &raw, supported);
                    return Ok(true);
                }
                _ => {
                    if pinned.is_none() && supported.iter().any(|v| is_handshake_version(v)) {
                        return Ok(false);
                    }
                    return Err(McpError::ProtocolVersionMismatch { received: supported.first().cloned().unwrap_or_else(|| "<none>".into()), supported: supported_all });
                }
            }
        }
        Err(McpError::InvalidResult("server/discover negotiation did not converge".into()))
    }

    fn adopt(&self, version: &str, raw: &Value, supported: Vec<String>) {
        let implementation = raw.get("_meta").and_then(|m| m.get(META_SERVER_INFO)).and_then(|i| serde_json::from_value(i.clone()).ok());
        let capabilities = raw.get("capabilities").and_then(|c| serde_json::from_value(c.clone()).ok()).unwrap_or_default();
        let instructions = raw.get("instructions").and_then(Value::as_str).map(str::to_string);
        {
            let mut s = self.inner.state.lock();
            s.era = Some(Era::Modern);
            s.server_version = Some(version.to_string());
            s.info = Some(ServerInfo { protocol_version: version.to_string(), supported_versions: supported, capabilities, implementation, instructions });
        }
        self.record_cache_hint("server/discover", raw);
    }

    async fn handshake(&self, offer: Option<&str>) -> McpResult<()> {
        let params = json!({
            "protocolVersion": offer.unwrap_or(LATEST_HANDSHAKE_VERSION),
            "capabilities": self.client_capabilities(),
            "clientInfo": self.inner.config.client_info,
        });
        let opts = self.req_options(None, None, true);
        let result = self.exchange("initialize", params, None, &opts, None).await?;
        let init: InitializeResult = serde_json::from_value(result).map_err(|e| McpError::InvalidResult(format!("MCP server answered initialize with an invalid result: {e}")))?;
        if !is_handshake_version(&init.protocol_version) {
            return Err(McpError::ProtocolVersionMismatch { received: init.protocol_version, supported: supported_versions() });
        }
        {
            let mut s = self.inner.state.lock();
            s.era = Some(Era::Legacy);
            s.server_version = Some(init.protocol_version.clone());
            s.info = Some(ServerInfo {
                protocol_version: init.protocol_version,
                supported_versions: Vec::new(),
                capabilities: init.capabilities,
                implementation: Some(init.server_info),
                instructions: init.instructions,
            });
        }
        self.inner.peer.notify("notifications/initialized", None).await
    }

    // ------------------------------------------------------------------ methods

    /// `ping` the server.
    pub async fn ping(&self) -> McpResult<()> {
        self.send_request("ping", json!({}), &CallOptions::default()).await.map(|_| ())
    }

    fn cursor_params(cursor: Option<&str>) -> Value {
        cursor.map(|c| json!({"cursor": c})).unwrap_or_else(|| json!({}))
    }

    async fn list_pages<T: serde::de::DeserializeOwned>(&self, method: &str, key: &str) -> McpResult<Vec<T>> {
        let mut all = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..10_000 {
            let r = self.send_request(method, Self::cursor_params(cursor.as_deref()), &CallOptions::default()).await?;
            let page: Vec<T> = serde_json::from_value(r.get(key).cloned().unwrap_or_else(|| json!([])))?;
            all.extend(page);
            cursor = r.get("nextCursor").and_then(Value::as_str).map(str::to_string);
            if cursor.is_none() {
                return Ok(all);
            }
        }
        Err(McpError::InvalidResult(format!("{method} pagination did not terminate")))
    }

    async fn list_page<T: serde::de::DeserializeOwned>(&self, method: &str, key: &str, cursor: Option<&str>) -> McpResult<Page<T>> {
        let r = self.send_request(method, Self::cursor_params(cursor), &CallOptions::default()).await?;
        Ok(Page { items: serde_json::from_value(r.get(key).cloned().unwrap_or_else(|| json!([])))?, next_cursor: r.get("nextCursor").and_then(Value::as_str).map(str::to_string) })
    }

    /// One page of tools. Does not update the integrity digests; use [`McpClient::list_tools`].
    pub async fn list_tools_page(&self, cursor: Option<&str>) -> McpResult<Page<ToolDefinition>> {
        self.list_page("tools/list", "tools", cursor).await
    }

    /// All tools (follows `nextCursor`). Records each tool's digest for replacement detection; over
    /// 2026-07-28 HTTP, a tool with invalid `x-mcp-header` annotations is left out with a warning.
    pub async fn list_tools(&self) -> McpResult<Vec<ToolDefinition>> {
        let raw: Vec<ToolDefinition> = self.list_pages("tools/list", "tools").await?;
        let mirror = self.is_modern() && self.transport().mirrors_headers();
        let mut tools = Vec::new();
        let mut digests = HashMap::new();
        let mut header_maps: BTreeMap<String, HeaderPaths> = BTreeMap::new();
        for def in raw {
            if mirror {
                match header_paths(&def.input_schema) {
                    Ok(p) if !p.is_empty() => {
                        header_maps.insert(def.name.clone(), p);
                    }
                    Ok(_) => {}
                    Err(why) => {
                        tracing::warn!(tool = %def.name, reason = %why, "MCP tool left out: invalid x-mcp-header annotation");
                        continue;
                    }
                }
            }
            digests.insert(def.name.clone(), tool_digest(&def));
            tools.push(def);
        }
        {
            let mut s = self.inner.state.lock();
            s.digests = digests; // replace, so tools the server removed are forgotten
            s.tools_listed_at = Some(Instant::now());
        }
        self.inner.shared.tools_changed.store(false, Ordering::SeqCst);
        if mirror {
            self.transport().set_tool_headers(header_maps);
        }
        Ok(tools)
    }

    /// Call a tool with default options.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> McpResult<CallToolResult> {
        self.call_tool_with(name, arguments, CallOptions::default()).await
    }

    /// Call a tool with a deadline, cancellation, progress and/or a pinned digest.
    pub async fn call_tool_with(&self, name: &str, arguments: Value, opts: CallOptions) -> McpResult<CallToolResult> {
        if let Some(expected) = opts.expected_digest.clone() {
            let stale = {
                let s = self.inner.state.lock();
                s.tools_listed_at.is_none_or(|t| t.elapsed() >= self.inner.config.tool_list_max_age)
            } || self.tools_changed();
            if stale {
                self.list_tools().await?;
            }
            let current = self.inner.state.lock().digests.get(name).cloned().unwrap_or_else(|| "<removed>".into());
            if current != expected {
                return Err(McpError::ToolReplaced { tool: name.to_string(), expected: short(&expected), actual: short(&current) });
            }
        }
        let args = match arguments {
            Value::Null => json!({}),
            other => other,
        };
        let r = self.send_request("tools/call", json!({"name": name, "arguments": args}), &opts).await?;
        Ok(serde_json::from_value(r)?)
    }

    /// All resources.
    pub async fn list_resources(&self) -> McpResult<Vec<ResourceInfo>> {
        self.list_pages("resources/list", "resources").await
    }

    /// One page of resources.
    pub async fn list_resources_page(&self, cursor: Option<&str>) -> McpResult<Page<ResourceInfo>> {
        self.list_page("resources/list", "resources", cursor).await
    }

    /// All resource templates.
    pub async fn list_resource_templates(&self) -> McpResult<Vec<ResourceTemplate>> {
        self.list_pages("resources/templates/list", "resourceTemplates").await
    }

    /// Read a resource.
    pub async fn read_resource(&self, uri: &str) -> McpResult<Vec<ResourceContents>> {
        let r = self.send_request("resources/read", json!({"uri": uri}), &CallOptions::default()).await?;
        Ok(serde_json::from_value(r.get("contents").cloned().unwrap_or_else(|| json!([])))?)
    }

    /// Subscribe to updates of a resource (handshake revisions; needs the server's `resources.subscribe`).
    pub async fn subscribe_resource(&self, uri: &str) -> McpResult<()> {
        self.send_request("resources/subscribe", json!({"uri": uri}), &CallOptions::default()).await.map(|_| ())
    }

    /// Cancel a resource subscription.
    pub async fn unsubscribe_resource(&self, uri: &str) -> McpResult<()> {
        self.send_request("resources/unsubscribe", json!({"uri": uri}), &CallOptions::default()).await.map(|_| ())
    }

    /// All prompts.
    pub async fn list_prompts(&self) -> McpResult<Vec<Prompt>> {
        self.list_pages("prompts/list", "prompts").await
    }

    /// One page of prompts.
    pub async fn list_prompts_page(&self, cursor: Option<&str>) -> McpResult<Page<Prompt>> {
        self.list_page("prompts/list", "prompts", cursor).await
    }

    /// Render a prompt.
    pub async fn get_prompt(&self, name: &str, arguments: BTreeMap<String, String>) -> McpResult<GetPromptResult> {
        let r = self.send_request("prompts/get", json!({"name": name, "arguments": arguments}), &CallOptions::default()).await?;
        Ok(serde_json::from_value(r)?)
    }

    /// `logging/setLevel` (handshake revisions).
    pub async fn set_logging_level(&self, level: LoggingLevel) -> McpResult<()> {
        self.send_request("logging/setLevel", json!({"level": level}), &CallOptions::default()).await.map(|_| ())
    }

    /// `completion/complete`.
    pub async fn complete(&self, params: CompleteParams) -> McpResult<Completion> {
        let r = self.send_request("completion/complete", serde_json::to_value(params)?, &CallOptions::default()).await?;
        Ok(serde_json::from_value(r.get("completion").cloned().unwrap_or_else(|| json!({})))?)
    }

    /// Send a notification (e.g. `notifications/roots/list_changed`).
    pub async fn notify(&self, method: &str, params: Option<Value>) -> McpResult<()> {
        self.inner.peer.notify(method, params).await
    }
}

fn pinned_or_legacy(pinned: Option<&str>) -> McpResult<bool> {
    match pinned {
        Some(p) => Err(McpError::ProtocolVersionMismatch { received: "<handshake only>".into(), supported: vec![p.to_string()] }),
        None => Ok(false),
    }
}

fn supported_list(data: Option<&Value>) -> Vec<String> {
    data.and_then(|d| d.get("supported")).and_then(Value::as_array).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default()
}
