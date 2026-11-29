//! Graph registry (spec 4.1 / 10.2 / 10.3): code-registered factories and declarative ReAct agents,
//! their schemas, message wire settings and graph drawings.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::future::BoxFuture;
use indexmap::IndexMap;
use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, ModelResponse, Tool};
use warpra::{BaseStore, CheckpointSaver, GraphError, Pregel};
use nexura_llm::{ModelRegistry, ModelSettings, ProviderOptions};
use parking_lot::RwLock;
use serde_json::{json, Map, Value};
use uuid::Uuid;

use crate::config::{ConfigError, EnvLookup, FileConfig, GraphEntry, HandleToolErrorsConfig, McpServerConfig, OpenApiSourceConfig, PromptConfig, ReactAgentConfig};
use crate::error::ApiError;
use crate::model::GraphSchemaOut;
use crate::wire::WireMessages;

/// Why a graph is being built (spec 10.2 `Access`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Access {
    /// Run execution (`threads.create_run`).
    CreateRun,
    /// Get state / history (`threads.read`).
    ThreadsRead,
    /// Update state, supersteps (`threads.update`).
    ThreadsUpdate,
    /// Drawing, schemas, subgraphs (`assistants.read`).
    AssistantsRead,
}

impl Access {
    /// Wire name (`threads.create_run`, ...).
    pub fn as_str(self) -> &'static str {
        match self {
            Access::CreateRun => "threads.create_run",
            Access::ThreadsRead => "threads.read",
            Access::ThreadsUpdate => "threads.update",
            Access::AssistantsRead => "assistants.read",
        }
    }
}

/// The assistant a graph is built for.
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantView {
    /// Id.
    pub assistant_id: Uuid,
    /// Active version.
    pub version: i32,
    /// Config object.
    pub config: Value,
    /// Context object.
    pub context: Value,
    /// Metadata object.
    pub metadata: Value,
}

/// Everything a factory receives (spec 10.2).
#[derive(Clone)]
pub struct GraphContext {
    /// Graph id.
    pub graph_id: String,
    /// The assistant.
    pub assistant: AssistantView,
    /// The server's checkpointer (pass it to `CompileOpts::checkpointer`).
    pub checkpointer: Arc<dyn CheckpointSaver>,
    /// The server's store (pass it to `CompileOpts::store`).
    pub store: Arc<dyn BaseStore>,
    /// Purpose of the build.
    pub access: Access,
    /// True for run execution.
    pub is_for_execution: bool,
    /// Authenticated principal.
    pub user_id: Option<String>,
    /// Effective `configurable` (assistant <- run, server keys excluded). Addition to spec 10.2 so
    /// factories (and declarative agents' `configurable.model`) can depend on per-run values.
    pub configurable: Map<String, Value>,
}

/// Future returned by a factory.
pub type GraphFuture = BoxFuture<'static, Result<Pregel, GraphError>>;

/// Builds a compiled graph per run / state request (spec 10.2).
pub trait GraphFactory: Send + Sync + 'static {
    /// Build the graph. Factories should be cheap.
    fn build(&self, ctx: GraphContext) -> GraphFuture;
}

impl<F, Fut> GraphFactory for F
where
    F: Fn(GraphContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Pregel, GraphError>> + Send + 'static,
{
    fn build(&self, ctx: GraphContext) -> GraphFuture {
        Box::pin(self(ctx))
    }
}

/// JSON Schemas supplied at registration (spec 10.2 `.schemas(..)`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphSchemas {
    /// Input schema.
    pub input: Option<Value>,
    /// Output schema.
    pub output: Option<Value>,
    /// State schema.
    pub state: Option<Value>,
    /// Config schema.
    pub config: Option<Value>,
    /// Context schema.
    pub context: Option<Value>,
}

/// Validation of `configurable` specific to a declarative agent (spec 11.3 rule 4, 10.3).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ConfigurablePolicy {
    /// Default model spec.
    pub default_model: String,
    /// Specs selectable through `configurable.model`.
    pub allowed_models: Vec<String>,
    /// `configurable.system_prompt` allowed.
    pub allow_prompt_override: bool,
}

impl ConfigurablePolicy {
    /// 422 `model_not_allowed` / `system_prompt_not_allowed` / `system_prompt_too_large`.
    pub fn check(&self, configurable: &Map<String, Value>) -> Result<(), ApiError> {
        if let Some(m) = configurable.get("model").filter(|v| !v.is_null()) {
            let ok = m.as_str().is_some_and(|s| s == self.default_model || self.allowed_models.iter().any(|a| a == s));
            if !ok {
                return Err(ApiError::unprocessable("model_not_allowed", "configurable.model is not in the graph's allowed_models").with_param("config.configurable.model"));
            }
        }
        if let Some(p) = configurable.get("system_prompt").filter(|v| !v.is_null()) {
            if !self.allow_prompt_override {
                return Err(ApiError::unprocessable("system_prompt_not_allowed", "this graph does not allow configurable.system_prompt").with_param("config.configurable.system_prompt"));
            }
            match p.as_str() {
                Some(s) if s.len() <= 32 * 1024 => {}
                Some(_) => return Err(ApiError::unprocessable("system_prompt_too_large", "configurable.system_prompt exceeds 32 KiB").with_param("config.configurable.system_prompt")),
                None => return Err(ApiError::invalid_field("config.configurable.system_prompt", "configurable.system_prompt must be a string")),
            }
        }
        Ok(())
    }
}

/// One registered graph.
#[derive(Clone)]
pub struct GraphSpec {
    /// Factory.
    pub factory: Arc<dyn GraphFactory>,
    /// Default assistant description.
    pub description: Option<String>,
    /// Registered schemas.
    pub schemas: Option<GraphSchemas>,
    /// State keys holding message lists (spec 3.12).
    pub message_keys: Vec<String>,
    /// Wire shape of messages.
    pub wire: WireMessages,
    /// Declarative agent policy, when the graph is a declarative agent.
    pub policy: Option<ConfigurablePolicy>,
    /// Default recursion limit of runs (declarative `recursion_limit`).
    pub recursion_limit: Option<u32>,
}

impl GraphSpec {
    /// A code graph with defaults (`message_keys = ["messages"]`, LangChain wire shape).
    pub fn new(factory: Arc<dyn GraphFactory>) -> Self {
        GraphSpec { factory, description: None, schemas: None, message_keys: vec!["messages".into()], wire: WireMessages::LangChain, policy: None, recursion_limit: None }
    }
}

/// `graph_id -> GraphSpec`.
#[derive(Clone, Default)]
pub struct GraphRegistry {
    graphs: IndexMap<String, GraphSpec>,
}

impl GraphRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }
    /// Register (replacing any previous entry).
    pub fn insert(&mut self, graph_id: impl Into<String>, spec: GraphSpec) {
        self.graphs.insert(graph_id.into(), spec);
    }
    /// Look up.
    pub fn get(&self, graph_id: &str) -> Option<&GraphSpec> {
        self.graphs.get(graph_id)
    }
    /// Registered ids in registration order.
    pub fn ids(&self) -> Vec<String> {
        self.graphs.keys().cloned().collect()
    }
    /// True when registered.
    pub fn contains(&self, graph_id: &str) -> bool {
        self.graphs.contains_key(graph_id)
    }
    /// Build a graph or answer 404 `graph_not_found` / 500 for factory failures (422 for config errors).
    pub async fn build(&self, graph_id: &str, ctx: GraphContext) -> Result<Pregel, ApiError> {
        let spec = self.get(graph_id).ok_or_else(|| ApiError::not_found("graph_not_found", format!("graph '{graph_id}' is not registered")))?;
        spec.factory.build(ctx).await.map_err(|e| match e {
            GraphError::Config(m) | GraphError::Validation(m) => ApiError::unprocessable("graph_build_failed", m),
            other => ApiError::internal(format!("graph factory '{graph_id}' failed: {other}")),
        })
    }
    /// GraphSchema of a graph (spec 4.6): registered schemas, else declarative built-ins, else nulls.
    pub fn schemas(&self, graph_id: &str) -> GraphSchemaOut {
        let s = self.get(graph_id).and_then(|g| g.schemas.clone()).unwrap_or_default();
        GraphSchemaOut { graph_id: graph_id.to_string(), input_schema: s.input, output_schema: s.output, state_schema: s.state, config_schema: s.config, context_schema: s.context }
    }
}

/// Built-in schemas of declarative agents (spec 4.6 / 10.3).
pub fn react_agent_schemas(structured: bool) -> GraphSchemas {
    let message = json!({"type": "object", "properties": {
        "type": {"type": "string"}, "role": {"type": "string"}, "content": {}, "id": {"type": ["string", "null"]},
        "tool_calls": {"type": "array"}, "tool_call_id": {"type": ["string", "null"]}, "name": {"type": ["string", "null"]}
    }});
    let mut state_props = Map::new();
    state_props.insert("messages".into(), json!({"type": "array", "items": message}));
    if structured {
        state_props.insert("structured_response".into(), json!({}));
    }
    let state = json!({"title": "AgentState", "type": "object", "properties": state_props, "required": ["messages"]});
    let input = json!({"title": "AgentInput", "type": "object", "properties": {"messages": {"type": "array", "items": message}}, "required": ["messages"]});
    let config = json!({"title": "Configurable", "type": "object", "properties": {"model": {"type": "string"}, "system_prompt": {"type": "string"}}});
    GraphSchemas { input: Some(input), output: Some(state.clone()), state: Some(state), config: Some(config), context: None }
}

// ------------------------------------------------------------------------------------------------
// Declarative agents
// ------------------------------------------------------------------------------------------------

/// A chat model whose requests get fixed generation settings (`model_settings`).
struct SettingsModel {
    inner: Arc<dyn ChatModel>,
    settings: ModelSettings,
}

#[async_trait]
impl ChatModel for SettingsModel {
    fn model_id(&self) -> &str {
        self.inner.model_id()
    }
    fn capabilities(&self) -> nexura_core::ProviderCapabilities {
        self.inner.capabilities()
    }
    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> nexura_core::Result<ModelResponse> {
        self.inner.generate(nexura_llm::apply_model_settings(request, &self.settings)?, ctx).await
    }
    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> nexura_core::Result<nexura_core::BoxDeltaStream> {
        self.inner.stream(nexura_llm::apply_model_settings(request, &self.settings)?, ctx).await
    }
}

/// A connected (or reconnecting) MCP server.
pub struct McpSlot {
    /// Server name.
    pub name: String,
    /// Config.
    pub config: McpServerConfig,
    /// Live toolset (`None` while an optional server is unavailable).
    pub toolset: RwLock<Option<nexura_mcp::McpToolset>>,
}

/// Tool sources shared by every declarative agent: MCP connections and OpenAPI toolsets.
#[derive(Default)]
pub struct ToolSources {
    /// MCP servers by name.
    pub mcp: BTreeMap<String, Arc<McpSlot>>,
    /// OpenAPI toolsets by name.
    pub openapi: BTreeMap<String, Arc<nexura_tools::OpenApiToolset>>,
}

impl ToolSources {
    /// Connect every MCP server and load every OpenAPI spec (spec 10.7). Non-optional failures abort.
    pub async fn connect(file: &FileConfig, env: &EnvLookup) -> Result<Self, ConfigError> {
        let mut out = ToolSources::default();
        for (name, cfg) in &file.mcp_servers {
            let slot = Arc::new(McpSlot { name: name.clone(), config: cfg.clone(), toolset: RwLock::new(None) });
            match connect_mcp(name, cfg, &file.base_dir).await {
                Ok(ts) => *slot.toolset.write() = Some(ts),
                Err(e) if cfg.optional => tracing::warn!(server = %name, error = %e, "optional MCP server unavailable; graphs using it fail with ToolsUnavailable until it reconnects"),
                Err(e) => return Err(ConfigError(format!("mcp_servers.{name}: {e}"))),
            }
            out.mcp.insert(name.clone(), slot);
        }
        for (name, cfg) in &file.openapi_tools {
            let ts = load_openapi(name, cfg, &file.base_dir, env).map_err(|e| ConfigError(format!("openapi_tools.{name}: {e}")))?;
            out.openapi.insert(name.clone(), Arc::new(ts));
        }
        Ok(out)
    }

    /// Spawn the reconnect loop for unavailable optional MCP servers (every 30 s).
    pub fn spawn_reconnect(self: &Arc<Self>, base_dir: std::path::PathBuf, shutdown: tokio_util::sync::CancellationToken) -> Option<tokio::task::JoinHandle<()>> {
        if self.mcp.values().all(|s| !s.config.optional) {
            return None;
        }
        let me = self.clone();
        Some(tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = shutdown.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_secs(30)) => {}
                }
                for slot in me.mcp.values() {
                    if slot.toolset.read().is_some() {
                        continue;
                    }
                    match connect_mcp(&slot.name, &slot.config, &base_dir).await {
                        Ok(ts) => {
                            tracing::info!(server = %slot.name, "MCP server reconnected");
                            *slot.toolset.write() = Some(ts);
                        }
                        Err(e) => tracing::debug!(server = %slot.name, error = %e, "MCP reconnect failed"),
                    }
                }
            }
        }))
    }

    /// Close every MCP connection (shutdown).
    pub async fn close(&self) {
        for slot in self.mcp.values() {
            let ts = slot.toolset.write().take();
            if let Some(ts) = ts {
                let _ = ts.close().await;
            }
        }
    }

    async fn tools_for(&self, cfg: &ReactAgentConfig) -> Result<Vec<Arc<dyn Tool>>, GraphError> {
        let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
        for r in &cfg.tools.mcp {
            let slot = self.mcp.get(&r.server).ok_or_else(|| GraphError::Config(format!("unknown MCP server '{}'", r.server)))?;
            let ts = slot.toolset.read().clone().ok_or_else(|| GraphError::Config(format!("ToolsUnavailable: MCP server '{}' is not connected", r.server)))?;
            let mut list = ts.tools().await.map_err(|e| GraphError::Config(format!("ToolsUnavailable: MCP server '{}': {e}", r.server)))?;
            // per-agent include / exclude / prefix / truncation over the server's tool list
            list.retain(|t| {
                let n = t.spec().name;
                let remote = n.clone();
                r.include.as_ref().is_none_or(|i| i.iter().any(|x| x == &remote)) && !r.exclude.iter().any(|x| x == &remote)
            });
            if r.prefix.is_some() || r.max_result_chars.is_some() {
                list = list.into_iter().map(|t| Arc::new(RenamedTool { inner: t, prefix: r.prefix.clone(), max_chars: r.max_result_chars }) as Arc<dyn Tool>).collect();
            }
            tools.extend(list);
        }
        for r in &cfg.tools.openapi {
            let ts = self.openapi.get(&r.source).ok_or_else(|| GraphError::Config(format!("unknown OpenAPI source '{}'", r.source)))?;
            for t in ts.operation_tools() {
                if r.operations.as_ref().is_none_or(|ops| ops.iter().any(|o| o == &t.operation().operation_id)) {
                    tools.push(t.clone() as Arc<dyn Tool>);
                }
            }
        }
        Ok(tools)
    }
}

/// Per-agent view of an MCP tool: name prefix and result truncation.
struct RenamedTool {
    inner: Arc<dyn Tool>,
    prefix: Option<String>,
    max_chars: Option<usize>,
}

#[async_trait]
impl Tool for RenamedTool {
    fn spec(&self) -> nexura_core::ToolSpec {
        let mut s = self.inner.spec();
        if let Some(p) = &self.prefix {
            s.name = nexura_mcp::tool_name(&s.name, Some(p));
        }
        s
    }
    fn requires_approval(&self) -> bool {
        self.inner.requires_approval()
    }
    fn effect(&self) -> nexura_core::ToolEffect {
        self.inner.effect()
    }
    fn tags(&self) -> Vec<String> {
        self.inner.tags()
    }
    async fn call(&self, arguments: Value, ctx: &nexura_core::ToolContext) -> nexura_core::Result<nexura_core::ToolOutput> {
        let mut out = self.inner.call(arguments, ctx).await?;
        if let Some(l) = self.max_chars {
            if out.content.chars().count() > l {
                out.content = out.content.chars().take(l).collect();
            }
        }
        Ok(out)
    }
}

async fn connect_mcp(name: &str, cfg: &McpServerConfig, base_dir: &std::path::Path) -> Result<nexura_mcp::McpToolset, String> {
    let timeout = Duration::from_secs(cfg.timeout_secs.unwrap_or(30));
    let client = nexura_mcp::ClientConfig { request_timeout: timeout, ..Default::default() };
    let tcfg = nexura_mcp::ToolsetConfig { name: name.to_string(), ..Default::default() };
    match cfg.transport.as_str() {
        "stdio" => {
            let cmd = cfg.command.clone().ok_or("stdio transport needs `command`")?;
            let mut s = nexura_mcp::StdioConfig::new(cmd).args(cfg.args.clone());
            for (k, v) in &cfg.env {
                s = s.env(k, v);
            }
            if let Some(c) = &cfg.cwd {
                s = s.cwd(base_dir.join(c));
            }
            tokio::time::timeout(timeout, nexura_mcp::McpToolset::stdio(s, client, tcfg)).await.map_err(|_| "connect timed out".to_string())?.map_err(|e| e.to_string())
        }
        "http" => {
            let url = cfg.url.clone().ok_or("http transport needs `url`")?;
            let policy = nexura_tools::DestinationPolicy { allowed_hosts: cfg.allowed_private_hosts.clone(), ..Default::default() };
            policy.check_url(&url, &nexura_tools::SystemResolver).await.map_err(|e| e.to_string())?;
            let mut h = nexura_mcp::HttpClientConfig::new(url);
            h.request_timeout = timeout;
            for (k, v) in &cfg.headers {
                h = h.header(k, v);
            }
            tokio::time::timeout(timeout, nexura_mcp::McpToolset::http(h, client, tcfg)).await.map_err(|_| "connect timed out".to_string())?.map_err(|e| e.to_string())
        }
        other => Err(format!("unknown transport '{other}' (stdio or http)")),
    }
}

fn load_openapi(name: &str, cfg: &OpenApiSourceConfig, base_dir: &std::path::Path, env: &EnvLookup) -> Result<nexura_tools::OpenApiToolset, String> {
    if cfg.spec.starts_with("http://") || cfg.spec.starts_with("https://") {
        return Err("remote spec URLs are not supported; download the spec and reference the file".into());
    }
    let path = base_dir.join(&cfg.spec);
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let auth = match &cfg.auth {
        None => None,
        Some(a) => {
            let token = a.token_env.as_ref().and_then(|k| env(k)).ok_or_else(|| "auth.token_env is missing or not set".to_string())?;
            Some(match a.kind.as_str() {
                "bearer" => nexura_tools::ApiAuth::Bearer(token),
                "basic" => {
                    let (u, p) = token.split_once(':').ok_or("basic auth token must be user:password")?;
                    nexura_tools::ApiAuth::Basic { username: u.into(), password: p.into() }
                }
                "api_key" => match (&a.query, &a.header) {
                    (Some(q), _) => nexura_tools::ApiAuth::ApiKey { location: nexura_tools::ApiKeyLocation::Query, name: q.clone(), value: token },
                    (None, h) => nexura_tools::ApiAuth::ApiKey { location: nexura_tools::ApiKeyLocation::Header, name: h.clone().unwrap_or_else(|| "X-API-Key".into()), value: token },
                },
                other => return Err(format!("unknown auth type '{other}'")),
            })
        }
    };
    let opts = nexura_tools::OpenApiOptions {
        base_url: cfg.base_url.clone(),
        auth,
        include: cfg.operations.as_ref().map(|o| o.iter().cloned().collect()),
        approval: nexura_tools::ApprovalPolicy::Never,
        policy: nexura_tools::DestinationPolicy { allowed_hosts: cfg.allowed_private_hosts.clone(), ..Default::default() },
        toolset: Some(name.to_string()),
        ..Default::default()
    };
    nexura_tools::OpenApiToolset::from_json_str(&text, opts).map_err(|e| e.to_string())
}

/// Everything a declarative agent factory needs.
struct DeclarativeAgent {
    graph_id: String,
    cfg: ReactAgentConfig,
    prompt: Option<String>,
    models: Arc<ModelRegistry>,
    providers: BTreeMap<String, crate::config::ProviderConfig>,
    env: EnvLookup,
    tools: Arc<ToolSources>,
}

impl DeclarativeAgent {
    fn provider_options(&self, spec: &str) -> Result<ProviderOptions, GraphError> {
        let provider = spec.split_once(':').map(|(p, _)| p).unwrap_or(spec);
        let mut o = ProviderOptions::new();
        if let Some(p) = self.providers.get(provider) {
            if let Some(k) = &p.api_key_env {
                o.api_key = Some((self.env)(k).ok_or_else(|| GraphError::Config(format!("models.providers.{provider}.api_key_env: {k} is not set")))?);
            }
            o.base_url = p.base_url.clone();
            o.timeout = p.timeout_secs.map(Duration::from_secs);
            o.headers = p.headers.clone();
            o.extra = p.extra.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        }
        Ok(o)
    }

    fn model(&self, spec: &str) -> Result<Arc<dyn ChatModel>, GraphError> {
        let opts = self.provider_options(spec)?;
        let base = self.models.init_chat_model(spec, &opts).map_err(|e| GraphError::Config(format!("model '{spec}': {e}")))?;
        if self.cfg.model_settings.is_empty() {
            return Ok(base);
        }
        let mut settings = self.cfg.model_settings.clone();
        // accept the common `stop` alias of `stop_sequences`
        if let Some(s) = settings.remove("stop") {
            settings.entry("stop_sequences").or_insert(s);
        }
        let settings: ModelSettings = serde_json::from_value(Value::Object(settings)).map_err(|e| GraphError::Config(format!("model_settings: {e}")))?;
        Ok(Arc::new(SettingsModel { inner: base, settings }))
    }

    async fn build(self: Arc<Self>, ctx: GraphContext) -> Result<Pregel, GraphError> {
        let spec = ctx.configurable.get("model").and_then(Value::as_str).unwrap_or(&self.cfg.model).to_string();
        if spec != self.cfg.model && !self.cfg.allowed_models.contains(&spec) {
            return Err(GraphError::Config(format!("model '{spec}' is not in allowed_models of graph '{}'", self.graph_id)));
        }
        let model = self.model(&spec)?;
        let tools = self.tools.tools_for(&self.cfg).await?;
        let prompt = match ctx.configurable.get("system_prompt").and_then(Value::as_str) {
            Some(p) if self.cfg.allow_prompt_override => Some(p.to_string()),
            _ => self.prompt.clone(),
        };
        let mut opts = warpra_prebuilt::AgentOptions::new()
            .checkpointer(ctx.checkpointer.clone())
            .store(ctx.store.clone())
            .interrupt_before(self.cfg.interrupt_before.clone())
            .interrupt_after(self.cfg.interrupt_after.clone())
            .name(self.cfg.name.clone().unwrap_or_else(|| self.graph_id.clone()));
        if let Some(p) = prompt {
            opts = opts.prompt(p);
        }
        if let Some(rf) = &self.cfg.response_format {
            let mut f = warpra_prebuilt::ResponseFormat::new(rf.name.clone(), rf.schema.clone());
            if let Some(sp) = &rf.system_prompt {
                f = f.with_system_prompt(sp.clone());
            }
            opts = opts.response_format(f);
        }
        opts = opts.handle_tool_errors(match &self.cfg.handle_tool_errors {
            None => warpra_prebuilt::HandleToolErrors::Default,
            Some(HandleToolErrorsConfig::Mode(m)) if m == "all" => warpra_prebuilt::HandleToolErrors::All,
            Some(HandleToolErrorsConfig::Mode(_)) => warpra_prebuilt::HandleToolErrors::Default,
            Some(HandleToolErrorsConfig::Message { message }) => warpra_prebuilt::HandleToolErrors::Message(message.clone()),
        });
        warpra_prebuilt::create_react_agent(model, tools, opts)
    }
}

/// Build the registry from the config file plus code registrations (spec 13.1 step 3). Declarative
/// agents are validated eagerly (model spec resolvable, prompt file readable, tool sources known).
pub fn build_registry(
    file: &FileConfig,
    code: &IndexMap<String, GraphSpec>,
    models: Arc<ModelRegistry>,
    env: &EnvLookup,
    tools: Arc<ToolSources>,
) -> Result<GraphRegistry, ConfigError> {
    let mut reg = GraphRegistry::new();
    for (id, spec) in code {
        reg.insert(id.clone(), spec.clone());
    }
    for (id, entry) in &file.graphs {
        match entry {
            GraphEntry::Code { description } => {
                let spec = reg.graphs.get_mut(id).ok_or_else(|| ConfigError(format!("graphs.{id}: \"code\": true but no graph '{id}' was registered with Server::builder().graph()")))?;
                if spec.description.is_none() {
                    spec.description = description.clone();
                }
            }
            GraphEntry::ReactAgent(cfg) => {
                if reg.contains(id) {
                    return Err(ConfigError(format!("graphs.{id}: also registered in code; use {{\"code\": true}}")));
                }
                if cfg.kind != "react_agent" {
                    return Err(ConfigError(format!("graphs.{id}: unsupported type '{}'", cfg.kind)));
                }
                let prompt = match &cfg.prompt {
                    None => None,
                    Some(PromptConfig::Text(t)) => Some(t.clone()),
                    Some(PromptConfig::File { file: f }) => {
                        let p = file.base_dir.join(f);
                        Some(std::fs::read_to_string(&p).map_err(|e| ConfigError(format!("graphs.{id}.prompt: cannot read {}: {e}", p.display())))?)
                    }
                };
                for r in &cfg.tools.mcp {
                    if !tools.mcp.contains_key(&r.server) {
                        return Err(ConfigError(format!("graphs.{id}.tools.mcp: unknown server '{}'", r.server)));
                    }
                }
                for r in &cfg.tools.openapi {
                    if !tools.openapi.contains_key(&r.source) {
                        return Err(ConfigError(format!("graphs.{id}.tools.openapi: unknown source '{}'", r.source)));
                    }
                }
                if let Some(HandleToolErrorsConfig::Mode(m)) = &cfg.handle_tool_errors {
                    if m != "default" && m != "all" {
                        return Err(ConfigError(format!("graphs.{id}.handle_tool_errors: expected \"default\", \"all\" or {{\"message\": ..}}")));
                    }
                }
                let agent = Arc::new(DeclarativeAgent {
                    graph_id: id.clone(),
                    cfg: (**cfg).clone(),
                    prompt,
                    models: models.clone(),
                    providers: file.models.providers.clone(),
                    env: env.clone(),
                    tools: tools.clone(),
                });
                // fail fast: every selectable model spec must resolve now
                for spec in std::iter::once(&cfg.model).chain(cfg.allowed_models.iter()) {
                    agent.model(spec).map_err(|e| ConfigError(format!("graphs.{id}: {e}")))?;
                }
                let a2 = agent.clone();
                let factory = move |ctx: GraphContext| a2.clone().build(ctx);
                let mut spec = GraphSpec::new(Arc::new(factory));
                spec.description = cfg.description.clone();
                spec.schemas = Some(react_agent_schemas(cfg.response_format.is_some()));
                spec.wire = cfg.wire_messages;
                spec.recursion_limit = cfg.recursion_limit;
                spec.policy = Some(ConfigurablePolicy { default_model: cfg.model.clone(), allowed_models: cfg.allowed_models.clone(), allow_prompt_override: cfg.allow_prompt_override });
                reg.insert(id.clone(), spec);
            }
        }
    }
    Ok(reg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configurable_policy() {
        let p = ConfigurablePolicy { default_model: "fake:a".into(), allowed_models: vec!["fake:b".into()], allow_prompt_override: false };
        assert!(p.check(&serde_json::from_value(json!({"model": "fake:b"})).unwrap()).is_ok());
        assert_eq!(p.check(&serde_json::from_value(json!({"model": "fake:c"})).unwrap()).unwrap_err().code, "model_not_allowed");
        assert_eq!(p.check(&serde_json::from_value(json!({"system_prompt": "x"})).unwrap()).unwrap_err().code, "system_prompt_not_allowed");
        assert_eq!(Access::CreateRun.as_str(), "threads.create_run");
    }
}
