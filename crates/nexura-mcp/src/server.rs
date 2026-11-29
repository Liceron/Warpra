//! [`McpServer`]: expose nexura-core tools, resources and prompts over MCP.
//!
//! One registry serves every transport: a connection transport (stdio, in-memory) through
//! [`McpServer::serve_transport`], and Streamable HTTP through [`McpServer::router`]
//! (see `server_http`). Both eras are spoken: a request whose `params._meta` carries
//! `io.modelcontextprotocol/protocolVersion` is served statelessly under 2026-07-28; `initialize`
//! selects one of 2025-11-25 .. 2024-11-05 for the connection.
//!
//! Error mapping follows <https://modelcontextprotocol.io/specification/2025-06-18/server/tools#error-handling>:
//! unknown tools and malformed arguments are JSON-RPC `-32602` errors; anything a tool does wrong
//! while running (including a `nexura_core` error or a refused approval) is an `isError` result.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine;
use futures::future::BoxFuture;
use nexura_core::{DynTool, ExecutionContext, ToolContext, ToolEffect};
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Map, Value};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

use crate::error::{McpError, McpResult};
use crate::jsonrpc::{codes, JsonRpcError, RequestId};
use crate::peer::{IncomingRequest, Peer, PeerHandler, PeerRole, RequestOptions};
use crate::server_http::HttpServerOptions;
use crate::transport::{McpTransport, StreamTransport};
use crate::types::*;

/// A source of resources (and templates). Providers are asked in registration order.
#[async_trait]
pub trait ResourceProvider: Send + Sync + 'static {
    /// Concrete resources.
    async fn list(&self) -> Vec<ResourceInfo>;
    /// URI templates for parameterized resources.
    async fn templates(&self) -> Vec<ResourceTemplate> {
        Vec::new()
    }
    /// Contents of `uri`, or `Ok(None)` when this provider does not own it.
    async fn read(&self, uri: &str) -> McpResult<Option<Vec<ResourceContents>>>;
}

/// One fixed text or binary resource.
pub struct StaticResource {
    info: ResourceInfo,
    contents: ResourceContents,
}

impl StaticResource {
    /// A text resource.
    pub fn text(uri: impl Into<String>, name: impl Into<String>, text: impl Into<String>) -> Self {
        let uri = uri.into();
        let mut info = ResourceInfo::new(uri.clone(), name);
        info.mime_type = Some("text/plain".into());
        Self { info, contents: ResourceContents::text(uri, "text/plain", text) }
    }

    /// Replace the MIME type (listing and contents).
    pub fn with_mime_type(mut self, mime: impl Into<String>) -> Self {
        let mime = mime.into();
        self.info.mime_type = Some(mime.clone());
        self.contents.mime_type = Some(mime);
        self
    }

    /// Set the description.
    pub fn with_description(mut self, d: impl Into<String>) -> Self {
        self.info.description = Some(d.into());
        self
    }
}

#[async_trait]
impl ResourceProvider for StaticResource {
    async fn list(&self) -> Vec<ResourceInfo> {
        vec![self.info.clone()]
    }

    async fn read(&self, uri: &str) -> McpResult<Option<Vec<ResourceContents>>> {
        Ok((uri == self.info.uri).then(|| vec![self.contents.clone()]))
    }
}

/// A prompt template.
#[async_trait]
pub trait PromptProvider: Send + Sync + 'static {
    /// Listing entry (name, description, arguments).
    fn definition(&self) -> Prompt;
    /// Render the prompt. Required arguments have already been checked.
    async fn get(&self, arguments: BTreeMap<String, String>) -> McpResult<GetPromptResult>;
}

type PromptFn = dyn Fn(BTreeMap<String, String>) -> BoxFuture<'static, McpResult<GetPromptResult>> + Send + Sync;

/// A prompt built from a closure.
pub struct FnPrompt {
    def: Prompt,
    f: Arc<PromptFn>,
}

impl FnPrompt {
    /// New closure prompt.
    pub fn new<F, Fut>(def: Prompt, f: F) -> Self
    where
        F: Fn(BTreeMap<String, String>) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = McpResult<GetPromptResult>> + Send + 'static,
    {
        Self { def, f: Arc::new(move |a| Box::pin(f(a))) }
    }
}

#[async_trait]
impl PromptProvider for FnPrompt {
    fn definition(&self) -> Prompt {
        self.def.clone()
    }

    async fn get(&self, arguments: BTreeMap<String, String>) -> McpResult<GetPromptResult> {
        (self.f)(arguments).await
    }
}

/// Argument completion for prompts and resource templates.
#[async_trait]
pub trait CompletionProvider: Send + Sync + 'static {
    /// Candidates for the argument being typed.
    async fn complete(&self, params: CompleteParams) -> McpResult<Completion>;
}

/// Optional extras for a registered tool.
#[derive(Debug, Clone, Default)]
pub struct ToolExtras {
    /// Display title.
    pub title: Option<String>,
    /// Schema of `structuredContent`.
    pub output_schema: Option<Value>,
    /// Extra annotations (override the hints derived from the tool's effect class).
    pub annotations: Option<Value>,
}

/// Server settings.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Server name.
    pub name: String,
    /// Server version.
    pub version: String,
    /// Guidance for the client's model (sent by `initialize` and `server/discover`).
    pub instructions: Option<String>,
    /// Revisions this server speaks (default: all, newest first).
    pub protocol_versions: Vec<String>,
    /// `ttlMs` freshness hint on 2026-07-28 list/discover results.
    pub list_ttl_ms: u64,
    /// `cacheScope` hint: `"private"` or `"public"`.
    pub cache_scope: String,
    /// Page size for list methods (`None` returns everything in one page).
    pub page_size: Option<usize>,
    /// Streamable HTTP settings used by [`McpServer::router`].
    pub http: HttpServerOptions,
}

impl ServerConfig {
    /// Defaults for `name`/`version`.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            instructions: None,
            protocol_versions: supported_versions(),
            list_ttl_ms: 0,
            cache_scope: "private".into(),
            page_size: None,
            http: HttpServerOptions::default(),
        }
    }
}

/// Something the server pushes to connections that can receive notifications.
#[derive(Debug, Clone)]
pub(crate) enum ServerEvent {
    ToolsChanged,
    ResourcesChanged,
    PromptsChanged,
    ResourceUpdated(String),
    Log { level: LoggingLevel, logger: Option<String>, data: Value },
}

/// Per-connection (or per-HTTP-session) state.
pub(crate) struct Session {
    pub(crate) version: Mutex<Option<String>>,
    pub(crate) client_info: Mutex<Option<Implementation>>,
    pub(crate) client_capabilities: Mutex<ClientCapabilities>,
    pub(crate) log_level: Mutex<Option<LoggingLevel>>,
    pub(crate) subscriptions: Mutex<HashSet<String>>,
    pub(crate) last_used: Mutex<Instant>,
    /// Fires when an HTTP session is deleted or expires (ends its GET stream).
    pub(crate) closed: CancellationToken,
    /// Cancel tokens of requests being served (HTTP handshake sessions).
    pub(crate) inflight: Mutex<std::collections::HashMap<RequestId, CancellationToken>>,
}

impl Session {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            version: Mutex::new(None),
            client_info: Mutex::new(None),
            client_capabilities: Mutex::new(ClientCapabilities::default()),
            log_level: Mutex::new(None),
            subscriptions: Mutex::new(HashSet::new()),
            last_used: Mutex::new(Instant::now()),
            closed: CancellationToken::new(),
            inflight: Mutex::new(std::collections::HashMap::new()),
        })
    }

    /// The notification this session should receive for `ev`, if any.
    pub(crate) fn notification_for(&self, ev: &ServerEvent) -> Option<Value> {
        use crate::jsonrpc::notification;
        match ev {
            ServerEvent::ToolsChanged => Some(notification("notifications/tools/list_changed", None)),
            ServerEvent::ResourcesChanged => Some(notification("notifications/resources/list_changed", None)),
            ServerEvent::PromptsChanged => Some(notification("notifications/prompts/list_changed", None)),
            ServerEvent::ResourceUpdated(uri) => {
                self.subscriptions.lock().contains(uri).then(|| notification("notifications/resources/updated", Some(json!({"uri": uri}))))
            }
            ServerEvent::Log { level, logger, data } => {
                let min = (*self.log_level.lock())?;
                if *level < min {
                    return None;
                }
                let mut p = json!({"level": level, "data": data});
                if let Some(l) = logger {
                    p["logger"] = json!(l);
                }
                Some(notification("notifications/message", Some(p)))
            }
        }
    }
}

struct RegisteredTool {
    tool: DynTool,
    def: ToolDefinition,
}

pub(crate) struct ServerInner {
    pub(crate) config: ServerConfig,
    tools: RwLock<Vec<RegisteredTool>>,
    resources: RwLock<Vec<Arc<dyn ResourceProvider>>>,
    prompts: RwLock<Vec<Arc<dyn PromptProvider>>>,
    completion: RwLock<Option<Arc<dyn CompletionProvider>>>,
    pub(crate) events: broadcast::Sender<ServerEvent>,
}

/// An MCP server. Cloning shares the registry.
#[derive(Clone)]
pub struct McpServer {
    pub(crate) inner: Arc<ServerInner>,
}

impl McpServer {
    /// New server.
    pub fn new(config: ServerConfig) -> Self {
        let (events, _) = broadcast::channel(256);
        Self {
            inner: Arc::new(ServerInner {
                config,
                tools: RwLock::new(Vec::new()),
                resources: RwLock::new(Vec::new()),
                prompts: RwLock::new(Vec::new()),
                completion: RwLock::new(None),
                events,
            }),
        }
    }

    /// Server settings.
    pub fn config(&self) -> &ServerConfig {
        &self.inner.config
    }

    /// Register a tool. Fails on a duplicate name. Connected clients get `tools/list_changed`.
    pub fn add_tool(&self, tool: DynTool) -> McpResult<()> {
        self.add_tool_with(tool, ToolExtras::default())
    }

    /// Register a tool with title / output schema / annotations.
    pub fn add_tool_with(&self, tool: DynTool, extras: ToolExtras) -> McpResult<()> {
        let spec = tool.spec();
        let mut hints = Map::new();
        let effect = tool.effect();
        hints.insert("readOnlyHint".into(), json!(effect == ToolEffect::Pure));
        hints.insert("idempotentHint".into(), json!(matches!(effect, ToolEffect::Pure | ToolEffect::Idempotent)));
        if let Some(Value::Object(extra)) = &extras.annotations {
            hints.extend(extra.clone());
        }
        let schema = match &spec.parameters {
            Value::Object(o) if !o.is_empty() => spec.parameters.clone(),
            _ => object_schema(),
        };
        let def = ToolDefinition {
            name: spec.name.clone(),
            title: extras.title,
            description: spec.description.clone(),
            input_schema: schema,
            output_schema: extras.output_schema,
            annotations: Some(Value::Object(hints)),
        };
        {
            let mut tools = self.inner.tools.write();
            if tools.iter().any(|t| t.def.name == def.name) {
                return Err(McpError::Config(format!("Two tools would both be exposed as '{}'.", def.name)));
            }
            tools.push(RegisteredTool { tool, def });
        }
        let _ = self.inner.events.send(ServerEvent::ToolsChanged);
        Ok(())
    }

    /// Register a resource provider.
    pub fn add_resource(&self, provider: Arc<dyn ResourceProvider>) {
        self.inner.resources.write().push(provider);
        let _ = self.inner.events.send(ServerEvent::ResourcesChanged);
    }

    /// Register a prompt. Fails on a duplicate name.
    pub fn add_prompt(&self, prompt: Arc<dyn PromptProvider>) -> McpResult<()> {
        let name = prompt.definition().name;
        {
            let mut prompts = self.inner.prompts.write();
            if prompts.iter().any(|p| p.definition().name == name) {
                return Err(McpError::Config(format!("Two prompts would both be exposed as '{name}'.")));
            }
            prompts.push(prompt);
        }
        let _ = self.inner.events.send(ServerEvent::PromptsChanged);
        Ok(())
    }

    /// Install the `completion/complete` provider.
    pub fn set_completion_provider(&self, provider: Arc<dyn CompletionProvider>) {
        *self.inner.completion.write() = Some(provider);
    }

    /// Tell subscribed connections that `uri` changed (`notifications/resources/updated`).
    pub fn notify_resource_updated(&self, uri: &str) {
        let _ = self.inner.events.send(ServerEvent::ResourceUpdated(uri.to_string()));
    }

    /// Send a log message to connections whose `logging/setLevel` is at or below `level`.
    pub fn log(&self, level: LoggingLevel, logger: Option<&str>, data: Value) {
        let _ = self.inner.events.send(ServerEvent::Log { level, logger: logger.map(str::to_string), data });
    }

    /// Serve one connection over `transport` (stdio-like). The returned handle can issue
    /// server-to-client requests; it ends when the transport closes.
    pub fn serve_transport(&self, transport: Arc<dyn McpTransport>) -> ServerConnection {
        let session = Session::new();
        let handler = Arc::new(ConnHandler { server: self.inner.clone(), session: session.clone() });
        let peer = Peer::start(transport, PeerRole::Server, handler);
        let (events, token) = (self.inner.events.subscribe(), peer.closed_token());
        let (p, s) = (peer.clone(), session.clone());
        tokio::spawn(forward_events(events, p, s, token));
        ServerConnection { peer, session }
    }

    /// Serve this process's stdin/stdout until the client closes the pipe. Logs must go to stderr.
    pub async fn serve_stdio(&self) -> McpResult<()> {
        let conn = self.serve_transport(Arc::new(StreamTransport::stdio()));
        conn.closed().await;
        Ok(())
    }
}

async fn forward_events(mut rx: broadcast::Receiver<ServerEvent>, peer: Peer, session: Arc<Session>, closed: CancellationToken) {
    loop {
        tokio::select! {
            _ = closed.cancelled() => break,
            ev = rx.recv() => match ev {
                Ok(ev) => {
                    if let Some(n) = session.notification_for(&ev) {
                        let method = n["method"].as_str().unwrap_or_default().to_string();
                        let _ = peer.notify(&method, n.get("params").cloned()).await;
                    }
                }
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => break,
            }
        }
    }
}

/// A live server-side connection (stdio-like transports).
pub struct ServerConnection {
    peer: Peer,
    session: Arc<Session>,
}

impl ServerConnection {
    /// Resolves when the connection ends.
    pub async fn closed(&self) {
        self.peer.closed_token().cancelled().await;
    }

    /// Close the connection.
    pub async fn close(&self) -> McpResult<()> {
        self.peer.close().await
    }

    /// Protocol revision negotiated by `initialize`, if it happened.
    pub fn protocol_version(&self) -> Option<String> {
        self.session.version.lock().clone()
    }

    /// The client's `clientInfo` from `initialize`.
    pub fn client_info(&self) -> Option<Implementation> {
        self.session.client_info.lock().clone()
    }

    /// Capabilities the client declared.
    pub fn client_capabilities(&self) -> ClientCapabilities {
        self.session.client_capabilities.lock().clone()
    }

    /// `ping` the client.
    pub async fn ping(&self) -> McpResult<()> {
        self.peer.request("ping", None, &RequestOptions::default()).await.map(|_| ())
    }

    /// Ask the client's model for a completion (`sampling/createMessage`). Needs the client's
    /// `sampling` capability.
    pub async fn create_message(&self, params: CreateMessageParams, opts: &RequestOptions) -> McpResult<CreateMessageResult> {
        if self.session.client_capabilities.lock().sampling.is_none() {
            return Err(McpError::Capability("sampling".into()));
        }
        let v = self.peer.request("sampling/createMessage", Some(serde_json::to_value(params)?), opts).await?;
        Ok(serde_json::from_value(v)?)
    }

    /// Ask the user for input (`elicitation/create`). Needs the client's `elicitation` capability.
    pub async fn elicit(&self, params: ElicitParams, opts: &RequestOptions) -> McpResult<ElicitResult> {
        if self.session.client_capabilities.lock().elicitation.is_none() {
            return Err(McpError::Capability("elicitation".into()));
        }
        let v = self.peer.request("elicitation/create", Some(serde_json::to_value(params)?), opts).await?;
        Ok(serde_json::from_value(v)?)
    }

    /// List the client's roots (`roots/list`). Needs the client's `roots` capability.
    pub async fn list_roots(&self, opts: &RequestOptions) -> McpResult<Vec<Root>> {
        if self.session.client_capabilities.lock().roots.is_none() {
            return Err(McpError::Capability("roots".into()));
        }
        let v = self.peer.request("roots/list", None, opts).await?;
        Ok(serde_json::from_value(v.get("roots").cloned().unwrap_or(json!([])))?)
    }
}

struct ConnHandler {
    server: Arc<ServerInner>,
    session: Arc<Session>,
}

#[async_trait]
impl PeerHandler for ConnHandler {
    async fn on_request(&self, _peer: &Peer, req: IncomingRequest) -> Result<Value, JsonRpcError> {
        self.server.dispatch(&self.session, &req.id, &req.method, req.params, &req.cancel).await
    }

    async fn on_notification(&self, _peer: &Peer, method: &str, _params: Option<Value>) {
        tracing::debug!(method, "MCP notification from client");
    }

    fn allow_batch(&self) -> bool {
        batch_allowed(self.session.version.lock().as_deref())
    }
}

/// Batches exist only in 2025-03-26 (<https://modelcontextprotocol.io/specification/2025-03-26/basic/transports>);
/// 2025-06-18 removed them. Before negotiation, or under 2024-11-05, plain JSON-RPC applies.
pub(crate) fn batch_allowed(version: Option<&str>) -> bool {
    matches!(version, None | Some("2025-03-26") | Some("2024-11-05"))
}

fn has_modern_meta(params: &Value) -> bool {
    params.get("_meta").and_then(|m| m.get(META_PROTOCOL_VERSION)).is_some()
}

fn strip_meta(params: &Value) -> Value {
    let mut p = params.clone();
    if let Some(o) = p.as_object_mut() {
        o.remove("_meta");
    }
    p
}

fn encode_cursor(offset: usize) -> String {
    URL_SAFE_NO_PAD.encode(format!("o:{offset}"))
}

fn decode_cursor(cursor: &str) -> Option<usize> {
    let raw = URL_SAFE_NO_PAD.decode(cursor).ok()?;
    String::from_utf8(raw).ok()?.strip_prefix("o:")?.parse().ok()
}

/// One page of `items` plus the cursor for the next (`nextCursor`), per the pagination utility.
fn paginate(items: Vec<Value>, params: &Value, page_size: Option<usize>) -> Result<(Vec<Value>, Option<String>), JsonRpcError> {
    let offset = match params.get("cursor") {
        None | Some(Value::Null) => 0,
        Some(Value::String(c)) => decode_cursor(c).ok_or_else(|| JsonRpcError::invalid_params("Invalid cursor."))?,
        Some(_) => return Err(JsonRpcError::invalid_params("Invalid params: cursor must be a string.")),
    };
    if offset > items.len() {
        return Err(JsonRpcError::invalid_params("Invalid cursor."));
    }
    let Some(size) = page_size.filter(|s| *s > 0) else {
        return Ok((items.into_iter().skip(offset).collect(), None));
    };
    let end = (offset + size).min(items.len());
    let next = (end < items.len()).then(|| encode_cursor(end));
    Ok((items[offset..end].to_vec(), next))
}

fn page_result(key: &str, items: Vec<Value>, next: Option<String>) -> Value {
    let mut r = json!({ key: items });
    if let Some(n) = next {
        r["nextCursor"] = json!(n);
    }
    r
}

impl ServerInner {
    pub(crate) fn modern_versions(&self) -> Vec<&str> {
        self.config.protocol_versions.iter().map(String::as_str).filter(|v| is_modern_version(v)).collect()
    }

    fn handshake_versions(&self) -> Vec<&str> {
        self.config.protocol_versions.iter().map(String::as_str).filter(|v| is_handshake_version(v)).collect()
    }

    /// Validate a modern request's `_meta` envelope: `(code, message, data)` on failure.
    pub(crate) fn check_envelope(&self, params: &Value) -> Result<(), JsonRpcError> {
        let Some(meta) = params.get("_meta").and_then(Value::as_object) else {
            return Err(JsonRpcError::invalid_params("Invalid params: params._meta must be an object."));
        };
        let missing: Vec<&str> =
            [META_PROTOCOL_VERSION, META_CLIENT_CAPABILITIES].into_iter().filter(|k| !meta.contains_key(*k)).collect();
        if !missing.is_empty() {
            return Err(JsonRpcError::invalid_params(format!("Invalid params: _meta is missing {}.", missing.join(", "))));
        }
        let Some(version) = meta[META_PROTOCOL_VERSION].as_str() else {
            return Err(JsonRpcError::invalid_params("Invalid params: the protocol version must be a string."));
        };
        if !meta[META_CLIENT_CAPABILITIES].is_object() {
            return Err(JsonRpcError::invalid_params("Invalid params: clientCapabilities must be an object."));
        }
        if !self.modern_versions().contains(&version) {
            return Err(JsonRpcError::new(codes::UNSUPPORTED_PROTOCOL_VERSION, "Unsupported protocol version")
                .with_data(json!({"supported": self.config.protocol_versions, "requested": version})));
        }
        Ok(())
    }

    pub(crate) fn tool_definition(&self, name: &str) -> Option<ToolDefinition> {
        self.tools.read().iter().find(|t| t.def.name == name).map(|t| t.def.clone())
    }

    /// Answer one request in whichever era it belongs to.
    pub(crate) async fn dispatch(
        &self,
        session: &Arc<Session>,
        id: &RequestId,
        method: &str,
        params: Option<Value>,
        cancel: &CancellationToken,
    ) -> Result<Value, JsonRpcError> {
        *session.last_used.lock() = Instant::now();
        let params = params.unwrap_or_else(|| json!({}));
        if has_modern_meta(&params) || method == "server/discover" {
            return self.dispatch_modern(session, id, method, params, cancel).await;
        }
        if !params.is_object() {
            return Err(JsonRpcError::invalid_params("Invalid params: expected an object."));
        }
        match method {
            "initialize" => self.initialize(session, &params),
            "resources/subscribe" | "resources/unsubscribe" => {
                let uri = params.get("uri").and_then(Value::as_str).ok_or_else(|| JsonRpcError::invalid_params("Invalid params: uri must be a string."))?;
                if method == "resources/subscribe" {
                    session.subscriptions.lock().insert(uri.to_string());
                } else {
                    session.subscriptions.lock().remove(uri);
                }
                Ok(json!({}))
            }
            "logging/setLevel" => {
                let level: LoggingLevel = serde_json::from_value(params.get("level").cloned().unwrap_or(Value::Null))
                    .map_err(|_| JsonRpcError::invalid_params("Invalid params: unknown logging level."))?;
                *session.log_level.lock() = Some(level);
                Ok(json!({}))
            }
            _ => self.dispatch_body(id, method, &params, cancel).await,
        }
    }

    fn initialize(&self, session: &Arc<Session>, params: &Value) -> Result<Value, JsonRpcError> {
        let requested = params.get("protocolVersion").and_then(Value::as_str);
        let offers = self.handshake_versions();
        if offers.is_empty() {
            return Err(JsonRpcError::new(
                codes::UNSUPPORTED_PROTOCOL_VERSION,
                format!(
                    "This server speaks only stateless MCP revisions, which have no initialize; supported versions: {}.",
                    self.config.protocol_versions.join(", ")
                ),
            )
            .with_data(json!({"supported": self.config.protocol_versions, "requested": requested})));
        }
        let version = match requested {
            Some(r) if offers.contains(&r) => r,
            _ if offers.contains(&LATEST_HANDSHAKE_VERSION) => LATEST_HANDSHAKE_VERSION,
            _ => offers[0],
        };
        *session.version.lock() = Some(version.to_string());
        *session.client_info.lock() = params.get("clientInfo").and_then(|v| serde_json::from_value(v.clone()).ok());
        *session.client_capabilities.lock() =
            params.get("capabilities").and_then(|v| serde_json::from_value(v.clone()).ok()).unwrap_or_default();
        let mut caps = json!({
            "tools": {"listChanged": true},
            "resources": {"subscribe": true, "listChanged": true},
            "prompts": {"listChanged": true},
            "logging": {},
        });
        if self.completion.read().is_some() {
            caps["completions"] = json!({});
        }
        let mut result = json!({"protocolVersion": version, "capabilities": caps, "serverInfo": self.server_info()});
        if let Some(i) = &self.config.instructions {
            result["instructions"] = json!(i);
        }
        Ok(result)
    }

    fn server_info(&self) -> Implementation {
        Implementation::new(self.config.name.clone(), self.config.version.clone())
    }

    fn discover_result(&self) -> Value {
        let mut caps = json!({"tools": {}, "resources": {}, "prompts": {}});
        if self.completion.read().is_some() {
            caps["completions"] = json!({});
        }
        let mut r = json!({"supportedVersions": self.config.protocol_versions, "capabilities": caps});
        if let Some(i) = &self.config.instructions {
            r["instructions"] = json!(i);
        }
        r
    }

    async fn dispatch_modern(
        &self,
        _session: &Arc<Session>,
        id: &RequestId,
        method: &str,
        params: Value,
        cancel: &CancellationToken,
    ) -> Result<Value, JsonRpcError> {
        self.check_envelope(&params)?;
        let mut result = match method {
            "server/discover" => self.discover_result(),
            "ping" | "tools/list" | "tools/call" | "resources/list" | "resources/read" | "resources/templates/list" | "prompts/list"
            | "prompts/get" | "completion/complete" => self.dispatch_body(id, method, &strip_meta(&params), cancel).await?,
            _ => return Err(JsonRpcError::method_not_found(method)),
        };
        let obj = result.as_object_mut().ok_or_else(JsonRpcError::internal)?;
        obj.insert("resultType".into(), json!("complete"));
        let meta = obj.entry("_meta").or_insert_with(|| json!({}));
        if let Some(m) = meta.as_object_mut() {
            m.insert(META_SERVER_INFO.into(), serde_json::to_value(self.server_info()).unwrap_or_default());
        }
        if CACHEABLE_METHODS.contains(&method) {
            let ttl = if method == "resources/read" { 0 } else { self.config.list_ttl_ms };
            obj.insert("ttlMs".into(), json!(ttl));
            obj.insert("cacheScope".into(), json!(self.config.cache_scope));
        }
        Ok(result)
    }

    /// Method bodies shared by both eras.
    async fn dispatch_body(&self, id: &RequestId, method: &str, params: &Value, cancel: &CancellationToken) -> Result<Value, JsonRpcError> {
        let page = self.config.page_size;
        match method {
            "ping" => Ok(json!({})),
            "tools/list" => {
                let defs: Vec<Value> =
                    self.tools.read().iter().map(|t| serde_json::to_value(&t.def)).collect::<Result<_, _>>().map_err(|_| JsonRpcError::internal())?;
                let (items, next) = paginate(defs, params, page)?;
                Ok(page_result("tools", items, next))
            }
            "tools/call" => self.call_tool(id, params, cancel).await,
            "resources/list" => {
                let providers: Vec<_> = self.resources.read().clone();
                let mut all = Vec::new();
                for p in providers {
                    all.extend(p.list().await);
                }
                let items = all.iter().map(serde_json::to_value).collect::<Result<Vec<_>, _>>().map_err(|_| JsonRpcError::internal())?;
                let (items, next) = paginate(items, params, page)?;
                Ok(page_result("resources", items, next))
            }
            "resources/templates/list" => {
                let providers: Vec<_> = self.resources.read().clone();
                let mut all = Vec::new();
                for p in providers {
                    all.extend(p.templates().await);
                }
                let items = all.iter().map(serde_json::to_value).collect::<Result<Vec<_>, _>>().map_err(|_| JsonRpcError::internal())?;
                let (items, next) = paginate(items, params, page)?;
                Ok(page_result("resourceTemplates", items, next))
            }
            "resources/read" => {
                let uri = params.get("uri").and_then(Value::as_str).ok_or_else(|| JsonRpcError::invalid_params("Invalid params: uri must be a string."))?;
                let providers: Vec<_> = self.resources.read().clone();
                for p in providers {
                    match p.read(uri).await {
                        Ok(Some(contents)) => return Ok(json!({"contents": contents})),
                        Ok(None) => continue,
                        Err(e) => return Err(provider_error(e)),
                    }
                }
                Err(JsonRpcError::new(codes::RESOURCE_NOT_FOUND, "Resource not found").with_data(json!({"uri": uri})))
            }
            "prompts/list" => {
                let defs: Vec<Value> = self
                    .prompts
                    .read()
                    .iter()
                    .map(|p| serde_json::to_value(p.definition()))
                    .collect::<Result<_, _>>()
                    .map_err(|_| JsonRpcError::internal())?;
                let (items, next) = paginate(defs, params, page)?;
                Ok(page_result("prompts", items, next))
            }
            "prompts/get" => {
                let name = params.get("name").and_then(Value::as_str).ok_or_else(|| JsonRpcError::invalid_params("Invalid params: name must be a string."))?;
                let args = string_arguments(params.get("arguments"))?;
                let prompt = self.prompts.read().iter().find(|p| p.definition().name == name).cloned();
                let prompt = prompt.ok_or_else(|| JsonRpcError::invalid_params(format!("Unknown prompt: {name}")))?;
                let missing: Vec<String> =
                    prompt.definition().arguments.iter().filter(|a| a.required && !args.contains_key(&a.name)).map(|a| a.name.clone()).collect();
                if !missing.is_empty() {
                    return Err(JsonRpcError::invalid_params(format!("Missing required arguments: {}", missing.join(", "))));
                }
                let mut r = prompt.get(args).await.map_err(provider_error)?;
                if r.description.is_none() {
                    r.description = prompt.definition().description;
                }
                serde_json::to_value(r).map_err(|_| JsonRpcError::internal())
            }
            "completion/complete" => {
                let provider = self.completion.read().clone().ok_or_else(|| JsonRpcError::method_not_found(method))?;
                let p: CompleteParams = serde_json::from_value(params.clone()).map_err(|e| JsonRpcError::invalid_params(format!("Invalid params: {e}")))?;
                let mut c = provider.complete(p).await.map_err(provider_error)?;
                c.values.truncate(100);
                Ok(json!({"completion": c}))
            }
            other => Err(JsonRpcError::method_not_found(other)),
        }
    }

    async fn call_tool(&self, id: &RequestId, params: &Value, cancel: &CancellationToken) -> Result<Value, JsonRpcError> {
        let name = params.get("name").and_then(Value::as_str).ok_or_else(|| JsonRpcError::invalid_params("Invalid params: name must be a string."))?;
        let arguments = match params.get("arguments") {
            None | Some(Value::Null) => json!({}),
            Some(a) if a.is_object() => a.clone(),
            Some(_) => return Err(JsonRpcError::invalid_params("Invalid params: arguments must be an object.")),
        };
        let tool = {
            let tools = self.tools.read();
            let t = tools.iter().find(|t| t.def.name == name).ok_or_else(|| JsonRpcError::invalid_params(format!("Unknown tool: {name}")))?;
            t.tool.clone()
        };
        if tool.requires_approval() {
            return Ok(error_result(format!(
                "'{name}' needs human approval, which cannot be given over MCP. Nothing was executed."
            )));
        }
        let exec = ExecutionContext {
            agent_name: Some(self.config.name.clone()),
            cancel: cancel.clone(),
            ..ExecutionContext::default()
        };
        let ctx = ToolContext { exec, tool_call_id: Some(id.to_string()), state: None, approval_granted: false };
        let outcome = tool.call(arguments, &ctx).await;
        let result = match outcome {
            Ok(out) => {
                let structured = match &out.value {
                    Some(v @ Value::Object(_)) => Some(v.clone()),
                    _ => None,
                };
                CallToolResult { content: vec![ContentBlock::text(out.content)], structured_content: structured, is_error: out.is_error }
            }
            Err(e) => CallToolResult { content: vec![ContentBlock::text(e.to_string())], structured_content: None, is_error: true },
        };
        serde_json::to_value(result).map_err(|_| JsonRpcError::internal())
    }
}

fn error_result(text: String) -> Value {
    json!({"content": [{"type": "text", "text": text}], "isError": true})
}

fn provider_error(e: McpError) -> JsonRpcError {
    match e {
        McpError::JsonRpc(e) => e,
        other => JsonRpcError::new(codes::INTERNAL_ERROR, other.to_string()),
    }
}

fn string_arguments(v: Option<&Value>) -> Result<BTreeMap<String, String>, JsonRpcError> {
    match v {
        None | Some(Value::Null) => Ok(BTreeMap::new()),
        Some(Value::Object(o)) => o
            .iter()
            .map(|(k, v)| match v {
                Value::String(s) => Ok((k.clone(), s.clone())),
                _ => Err(JsonRpcError::invalid_params(format!("Invalid params: argument '{k}' must be a string."))),
            })
            .collect(),
        Some(_) => Err(JsonRpcError::invalid_params("Invalid params: arguments must be an object.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::{FnTool, ToolOutput, ToolSpec};

    fn echo_tool() -> DynTool {
        Arc::new(FnTool::new(ToolSpec::new("echo", "Echo text", json!({"type":"object","properties":{"text":{"type":"string"}}})), |args, _ctx| async move {
            Ok(ToolOutput::text(args["text"].as_str().unwrap_or("").to_string()))
        }))
    }

    async fn call(server: &McpServer, session: &Arc<Session>, method: &str, params: Value) -> Result<Value, JsonRpcError> {
        server.inner.dispatch(session, &RequestId::Number(1), method, Some(params), &CancellationToken::new()).await
    }

    #[test]
    fn cursor_roundtrip_and_pagination() {
        assert_eq!(decode_cursor(&encode_cursor(7)), Some(7));
        assert_eq!(decode_cursor("not-base64!!"), None);
        let items: Vec<Value> = (0..5).map(|i| json!(i)).collect();
        let (p1, n1) = paginate(items.clone(), &json!({}), Some(2)).unwrap();
        assert_eq!(p1, vec![json!(0), json!(1)]);
        let (p2, n2) = paginate(items.clone(), &json!({"cursor": n1.unwrap()}), Some(2)).unwrap();
        assert_eq!(p2, vec![json!(2), json!(3)]);
        let (p3, n3) = paginate(items.clone(), &json!({"cursor": n2.unwrap()}), Some(2)).unwrap();
        assert_eq!(p3, vec![json!(4)]);
        assert!(n3.is_none());
        assert_eq!(paginate(items, &json!({"cursor": "zzz"}), Some(2)).unwrap_err().code, codes::INVALID_PARAMS);
    }

    #[tokio::test]
    async fn legacy_initialize_negotiation() {
        let server = McpServer::new(ServerConfig::new("srv", "1.2.3"));
        let s = Session::new();
        let r = call(&server, &s, "initialize", json!({"protocolVersion":"2025-06-18","capabilities":{"sampling":{}},"clientInfo":{"name":"c","version":"1"}})).await.unwrap();
        assert_eq!(r["protocolVersion"], "2025-06-18");
        assert_eq!(r["serverInfo"], json!({"name":"srv","version":"1.2.3"}));
        assert!(r["capabilities"]["tools"]["listChanged"].as_bool().unwrap());
        assert!(s.client_capabilities.lock().sampling.is_some());
        let s2 = Session::new();
        let r = call(&server, &s2, "initialize", json!({"protocolVersion":"1999-01-01"})).await.unwrap();
        assert_eq!(r["protocolVersion"], LATEST_HANDSHAKE_VERSION);
        assert_eq!(s2.version.lock().as_deref(), Some(LATEST_HANDSHAKE_VERSION));
    }

    #[tokio::test]
    async fn modern_only_server_refuses_initialize_with_32022() {
        let mut cfg = ServerConfig::new("srv", "1");
        cfg.protocol_versions = vec!["2026-07-28".into()];
        let server = McpServer::new(cfg);
        let e = call(&server, &Session::new(), "initialize", json!({"protocolVersion":"2025-11-25"})).await.unwrap_err();
        assert_eq!(e.code, codes::UNSUPPORTED_PROTOCOL_VERSION);
        assert_eq!(e.data.unwrap()["supported"], json!(["2026-07-28"]));
    }

    fn meta(version: &str) -> Value {
        json!({META_PROTOCOL_VERSION: version, META_CLIENT_INFO: {"name":"c","version":"1"}, META_CLIENT_CAPABILITIES: {}})
    }

    #[tokio::test]
    async fn modern_envelope_and_result_decoration() {
        let mut cfg = ServerConfig::new("srv", "1.0");
        cfg.list_ttl_ms = 500;
        let server = McpServer::new(cfg);
        server.add_tool(echo_tool()).unwrap();
        let s = Session::new();
        let d = call(&server, &s, "server/discover", json!({"_meta": meta("2026-07-28")})).await.unwrap();
        assert_eq!(d["supportedVersions"][0], "2026-07-28");
        assert_eq!(d["resultType"], "complete");
        assert_eq!(d["ttlMs"], 500);
        assert_eq!(d["cacheScope"], "private");
        assert_eq!(d["_meta"][META_SERVER_INFO]["name"], "srv");
        let r = call(&server, &s, "tools/call", json!({"name":"echo","arguments":{"text":"x"},"_meta": meta("2026-07-28")})).await.unwrap();
        assert_eq!(r["content"][0]["text"], "x");
        assert!(r.get("ttlMs").is_none());
        // envelope problems
        let e = call(&server, &s, "tools/list", json!({"_meta": {META_PROTOCOL_VERSION: "2026-07-28"}})).await.unwrap_err();
        assert_eq!(e.code, codes::INVALID_PARAMS);
        let e = call(&server, &s, "tools/list", json!({"_meta": meta("2030-01-01")})).await.unwrap_err();
        assert_eq!(e.code, codes::UNSUPPORTED_PROTOCOL_VERSION);
        assert_eq!(e.data.unwrap()["requested"], "2030-01-01");
        let e = call(&server, &s, "server/discover", json!({})).await.unwrap_err();
        assert_eq!(e.code, codes::INVALID_PARAMS);
        let e = call(&server, &s, "bogus/method", json!({"_meta": meta("2026-07-28")})).await.unwrap_err();
        assert_eq!(e.code, codes::METHOD_NOT_FOUND);
    }

    #[tokio::test]
    async fn tool_error_mapping() {
        let server = McpServer::new(ServerConfig::new("srv", "1"));
        server.add_tool(echo_tool()).unwrap();
        let failing: DynTool = Arc::new(FnTool::new(ToolSpec::new("boom", "fails", json!({})), |_a, _c| async move {
            Err(nexura_core::NexuraError::ToolExecution { tool: "boom".into(), message: "kaput".into() })
        }));
        server.add_tool(failing).unwrap();
        let soft: DynTool = Arc::new(FnTool::new(ToolSpec::new("soft", "soft fail", json!({})), |_a, _c| async move { Ok(ToolOutput::error("bad input")) }));
        server.add_tool(soft).unwrap();
        let gated: DynTool = Arc::new(FnTool::new(ToolSpec::new("gated", "needs approval", json!({})), |_a, _c| async move { Ok(ToolOutput::text("ran")) }).requiring_approval());
        server.add_tool(gated).unwrap();
        let s = Session::new();
        // protocol errors
        assert_eq!(call(&server, &s, "tools/call", json!({"name":"nope"})).await.unwrap_err().code, codes::INVALID_PARAMS);
        assert_eq!(call(&server, &s, "tools/call", json!({"name":5})).await.unwrap_err().code, codes::INVALID_PARAMS);
        assert_eq!(call(&server, &s, "tools/call", json!({"name":"echo","arguments":[1]})).await.unwrap_err().code, codes::INVALID_PARAMS);
        // execution errors are results
        let r = call(&server, &s, "tools/call", json!({"name":"boom"})).await.unwrap();
        assert_eq!(r["isError"], true);
        assert!(r["content"][0]["text"].as_str().unwrap().contains("kaput"));
        let r = call(&server, &s, "tools/call", json!({"name":"soft"})).await.unwrap();
        assert_eq!(r["isError"], true);
        assert_eq!(r["content"][0]["text"], "bad input");
        let r = call(&server, &s, "tools/call", json!({"name":"gated"})).await.unwrap();
        assert_eq!(r["isError"], true);
        assert!(r["content"][0]["text"].as_str().unwrap().contains("human approval"));
        let r = call(&server, &s, "tools/call", json!({"name":"echo","arguments":{"text":"ok"}})).await.unwrap();
        assert_eq!(r["isError"], false);
    }

    #[tokio::test]
    async fn structured_content_and_definitions() {
        let server = McpServer::new(ServerConfig::new("srv", "1"));
        let t: DynTool = Arc::new(
            FnTool::new(ToolSpec::new("weather", "weather", json!(null)), |_a, _c| async move { Ok(ToolOutput::json(json!({"temp": 22}))) })
                .with_effect(ToolEffect::Pure),
        );
        server
            .add_tool_with(t, ToolExtras { title: Some("Weather".into()), output_schema: Some(json!({"type":"object"})), annotations: Some(json!({"openWorldHint": true})) })
            .unwrap();
        assert!(server.add_tool(echo_tool()).is_ok());
        assert!(matches!(server.add_tool(echo_tool()), Err(McpError::Config(_))));
        let s = Session::new();
        let list = call(&server, &s, "tools/list", json!({})).await.unwrap();
        let w = &list["tools"][0];
        assert_eq!(w["inputSchema"], json!({"type":"object"}));
        assert_eq!(w["title"], "Weather");
        assert_eq!(w["annotations"]["readOnlyHint"], true);
        assert_eq!(w["annotations"]["openWorldHint"], true);
        let r = call(&server, &s, "tools/call", json!({"name":"weather"})).await.unwrap();
        assert_eq!(r["structuredContent"], json!({"temp": 22}));
        assert_eq!(r["content"][0]["text"], "{\"temp\":22}");
    }

    #[tokio::test]
    async fn resources_prompts_completion_logging() {
        let server = McpServer::new(ServerConfig::new("srv", "1"));
        server.add_resource(Arc::new(StaticResource::text("mem://a", "a", "alpha").with_description("first")));
        server
            .add_prompt(Arc::new(FnPrompt::new(
                Prompt {
                    name: "greet".into(),
                    title: None,
                    description: Some("Greets".into()),
                    arguments: vec![PromptArgument { name: "who".into(), description: None, required: true }],
                },
                |args| async move {
                    Ok(GetPromptResult { description: None, messages: vec![PromptMessage { role: "user".into(), content: ContentBlock::text(format!("hi {}", args["who"])) }] })
                },
            )))
            .unwrap();
        struct Comp;
        #[async_trait]
        impl CompletionProvider for Comp {
            async fn complete(&self, p: CompleteParams) -> McpResult<Completion> {
                Ok(Completion { values: vec![format!("{}1", p.argument.value)], total: Some(1), has_more: Some(false) })
            }
        }
        server.set_completion_provider(Arc::new(Comp));
        let s = Session::new();
        let l = call(&server, &s, "resources/list", json!({})).await.unwrap();
        assert_eq!(l["resources"][0]["uri"], "mem://a");
        assert_eq!(l["resources"][0]["description"], "first");
        let r = call(&server, &s, "resources/read", json!({"uri":"mem://a"})).await.unwrap();
        assert_eq!(r["contents"][0]["text"], "alpha");
        let e = call(&server, &s, "resources/read", json!({"uri":"mem://zzz"})).await.unwrap_err();
        assert_eq!(e.code, codes::RESOURCE_NOT_FOUND);
        assert_eq!(call(&server, &s, "resources/templates/list", json!({})).await.unwrap()["resourceTemplates"], json!([]));
        let pr = call(&server, &s, "prompts/get", json!({"name":"greet","arguments":{"who":"bob"}})).await.unwrap();
        assert_eq!(pr["messages"][0]["content"]["text"], "hi bob");
        assert_eq!(pr["description"], "Greets");
        assert_eq!(call(&server, &s, "prompts/get", json!({"name":"greet"})).await.unwrap_err().code, codes::INVALID_PARAMS);
        assert_eq!(call(&server, &s, "prompts/get", json!({"name":"nope"})).await.unwrap_err().code, codes::INVALID_PARAMS);
        let c = call(&server, &s, "completion/complete", json!({"ref":{"type":"ref/prompt","name":"greet"},"argument":{"name":"who","value":"b"}})).await.unwrap();
        assert_eq!(c["completion"]["values"], json!(["b1"]));
        assert_eq!(call(&server, &s, "logging/setLevel", json!({"level":"warning"})).await.unwrap(), json!({}));
        assert_eq!(*s.log_level.lock(), Some(LoggingLevel::Warning));
        assert_eq!(call(&server, &s, "logging/setLevel", json!({"level":"loud"})).await.unwrap_err().code, codes::INVALID_PARAMS);
        call(&server, &s, "resources/subscribe", json!({"uri":"mem://a"})).await.unwrap();
        assert!(s.notification_for(&ServerEvent::ResourceUpdated("mem://a".into())).is_some());
        assert!(s.notification_for(&ServerEvent::ResourceUpdated("mem://b".into())).is_none());
        assert!(s.notification_for(&ServerEvent::Log { level: LoggingLevel::Info, logger: None, data: json!("x") }).is_none());
        assert!(s.notification_for(&ServerEvent::Log { level: LoggingLevel::Error, logger: Some("l".into()), data: json!("x") }).is_some());
        call(&server, &s, "resources/unsubscribe", json!({"uri":"mem://a"})).await.unwrap();
        assert!(s.notification_for(&ServerEvent::ResourceUpdated("mem://a".into())).is_none());
        assert_eq!(call(&server, &s, "ping", json!({})).await.unwrap(), json!({}));
        assert_eq!(call(&server, &s, "nope", json!({})).await.unwrap_err().code, codes::METHOD_NOT_FOUND);
    }

    #[tokio::test]
    async fn list_pagination_across_pages() {
        let mut cfg = ServerConfig::new("srv", "1");
        cfg.page_size = Some(2);
        let server = McpServer::new(cfg);
        for i in 0..5 {
            let t: DynTool = Arc::new(FnTool::new(ToolSpec::new(format!("t{i}"), "", json!({})), |_a, _c| async move { Ok(ToolOutput::text("")) }));
            server.add_tool(t).unwrap();
        }
        let s = Session::new();
        let mut names = Vec::new();
        let mut cursor: Option<String> = None;
        let mut pages = 0;
        loop {
            let params = cursor.as_ref().map(|c| json!({"cursor": c})).unwrap_or(json!({}));
            let r = call(&server, &s, "tools/list", params).await.unwrap();
            pages += 1;
            names.extend(r["tools"].as_array().unwrap().iter().map(|t| t["name"].as_str().unwrap().to_string()));
            match r.get("nextCursor").and_then(Value::as_str) {
                Some(c) => cursor = Some(c.to_string()),
                None => break,
            }
        }
        assert_eq!(pages, 3);
        assert_eq!(names, vec!["t0", "t1", "t2", "t3", "t4"]);
    }

    #[test]
    fn batch_rules() {
        assert!(batch_allowed(None));
        assert!(batch_allowed(Some("2025-03-26")));
        assert!(!batch_allowed(Some("2025-06-18")));
        assert!(!batch_allowed(Some("2025-11-25")));
    }
}
