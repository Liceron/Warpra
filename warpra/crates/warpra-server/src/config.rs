//! Configuration (spec 10): `warpra.json` plus environment variables (10.8).
//!
//! Loading order: read the file, check top-level keys (unknown and Python-only keys are errors), load
//! its `env` layer (never overriding variables already set), resolve `${{ env.VAR }}` templates in every
//! string (except under `webhooks`, whose headers follow their own prefix rule, see
//! [`resolve_env_templates`]), deserialize, then read the environment into [`Settings`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use indexmap::IndexMap;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::wire::WireMessages;

/// Environment lookup (the process environment by default; injectable for tests).
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Pre-rename prefix of the server's variables (`NEXURA_LGS_*`), still read after `WARPRA_*`.
pub const LEGACY_ENV_PREFIX: &str = "NEXURA_LGS_";

/// The pre-rename name of one of our variables (`WARPRA_X` -> `NEXURA_LGS_X`).
pub fn legacy_env_name(key: &str) -> Option<String> {
    key.strip_prefix("WARPRA_").map(|rest| format!("{LEGACY_ENV_PREFIX}{rest}"))
}

/// Wrap a lookup so `WARPRA_*` falls back to its pre-rename `NEXURA_LGS_*` name.
pub fn with_legacy_names(env: EnvLookup) -> EnvLookup {
    Arc::new(move |k| env(k).or_else(|| legacy_env_name(k).and_then(|l| env(&l))))
}

/// The real process environment (with the pre-rename names as fallback).
pub fn process_env() -> EnvLookup {
    with_legacy_names(Arc::new(|k| std::env::var(k).ok()))
}

/// A fixed map as environment (tests).
pub fn env_from_map<I, K, V>(vars: I) -> EnvLookup
where
    I: IntoIterator<Item = (K, V)>,
    K: Into<String>,
    V: Into<String>,
{
    let m: BTreeMap<String, String> = vars.into_iter().map(|(k, v)| (k.into(), v.into())).collect();
    Arc::new(move |k| m.get(k).cloned())
}

/// Startup configuration error (exit code 2).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ConfigError(pub String);

fn cerr(m: impl Into<String>) -> ConfigError {
    ConfigError(m.into())
}

// ------------------------------------------------------------------------------------------------
// File sections
// ------------------------------------------------------------------------------------------------

/// `env`: inline map or path to a `KEY=VALUE` file.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum EnvSource {
    /// Inline variables.
    Map(BTreeMap<String, String>),
    /// Path (relative to the config file).
    File(String),
}

/// Thread TTL (`checkpointer.ttl`, modelled on `ThreadTTLConfig`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThreadTtlConfig {
    /// Strategy (default `delete`).
    #[serde(default)]
    pub strategy: crate::model::TtlStrategy,
    /// Default TTL of new threads in minutes.
    #[serde(default)]
    pub default_ttl: Option<f64>,
    /// Sweep interval (default 5).
    #[serde(default)]
    pub sweep_interval_minutes: Option<u64>,
    /// Threads per sweep (default 1000).
    #[serde(default)]
    pub sweep_limit: Option<u64>,
}

/// `checkpointer` (spec 10.4).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointerConfig {
    /// `postgres | sqlite | memory`.
    #[serde(default)]
    pub backend: Option<String>,
    /// Postgres URI.
    #[serde(default)]
    pub uri: Option<String>,
    /// SQLite file path.
    #[serde(default)]
    pub path: Option<String>,
    /// Thread TTL.
    #[serde(default)]
    pub ttl: Option<ThreadTtlConfig>,
}

/// `store.index`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoreIndexConfig {
    /// `provider:model` embedding spec.
    pub embed: String,
    /// Dimensions.
    pub dims: usize,
    /// Fields to embed (default `["$"]`).
    #[serde(default)]
    pub fields: Option<Vec<String>>,
}

/// `store.ttl`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoreTtlConfig {
    /// Refresh on read (default true).
    #[serde(default = "yes")]
    pub refresh_on_read: bool,
    /// Default TTL in minutes.
    #[serde(default)]
    pub default_ttl: Option<f64>,
    /// Sweep interval.
    #[serde(default)]
    pub sweep_interval_minutes: Option<u64>,
}

fn yes() -> bool {
    true
}

/// `store` (spec 10.4).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoreConfig {
    /// Vector index.
    #[serde(default)]
    pub index: Option<StoreIndexConfig>,
    /// TTL.
    #[serde(default)]
    pub ttl: Option<StoreTtlConfig>,
}

/// `http.cors` (spec 11.2).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CorsConfig {
    /// Allowed origins (`"*"` = any).
    #[serde(default)]
    pub allow_origins: Vec<String>,
    /// Origin regex.
    #[serde(default)]
    pub allow_origin_regex: Option<String>,
    /// Methods (default GET, POST, PUT, PATCH, DELETE, OPTIONS).
    #[serde(default)]
    pub allow_methods: Option<Vec<String>>,
    /// Request headers.
    #[serde(default)]
    pub allow_headers: Option<Vec<String>>,
    /// Exposed headers.
    #[serde(default)]
    pub expose_headers: Option<Vec<String>>,
    /// Credentials (default false).
    #[serde(default)]
    pub allow_credentials: bool,
    /// Preflight cache seconds (default 600).
    #[serde(default)]
    pub max_age: Option<u64>,
}

/// `http` (spec 10.5).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HttpConfig {
    /// CORS.
    #[serde(default)]
    pub cors: Option<CorsConfig>,
    /// Remove `/assistants`.
    #[serde(default)]
    pub disable_assistants: bool,
    /// Remove `/threads` (except thread-scoped run routes, which follow `disable_runs`).
    #[serde(default)]
    pub disable_threads: bool,
    /// Remove the run and cron routes.
    #[serde(default)]
    pub disable_runs: bool,
    /// Remove `/store`.
    #[serde(default)]
    pub disable_store: bool,
    /// Remove `/info`; `/ok` skips DB checks.
    #[serde(default)]
    pub disable_meta: bool,
    /// Never send webhooks.
    #[serde(default)]
    pub disable_webhooks: bool,
    /// Prefix of every route (e.g. `/api`).
    #[serde(default)]
    pub mount_prefix: Option<String>,
    /// Accepted no-op.
    #[serde(default)]
    pub disable_mcp: bool,
    /// Accepted no-op.
    #[serde(default)]
    pub disable_a2a: bool,
    /// Accepted no-op.
    #[serde(default)]
    pub disable_ui: bool,
}

/// Authentication mode (spec 11.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthMode {
    /// API keys required (default).
    #[default]
    ApiKey,
    /// No authentication.
    None,
}

/// `auth` (spec 11.1 / 11.3).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthConfig {
    /// Mode (env `WARPRA_AUTH` overrides).
    #[serde(default)]
    pub mode: Option<AuthMode>,
    /// Normalised configurable keys exempt from the credential rules of the deny-list.
    #[serde(default)]
    pub configurable_allow: Vec<String>,
}

/// `webhooks.url` (spec 7.12).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebhookUrlPolicy {
    /// Require https (default true).
    #[serde(default = "yes")]
    pub require_https: bool,
    /// Exact hosts or `*.domain` (empty = any public host).
    #[serde(default)]
    pub allowed_domains: Vec<String>,
    /// Allowed ports.
    #[serde(default)]
    pub allowed_ports: Vec<u16>,
    /// Max URL length (default 2048).
    #[serde(default = "default_url_len")]
    pub max_url_length: usize,
    /// Hosts allowed to resolve to private ranges.
    #[serde(default)]
    pub allowed_private_hosts: Vec<String>,
}

fn default_url_len() -> usize {
    2048
}

impl Default for WebhookUrlPolicy {
    fn default() -> Self {
        WebhookUrlPolicy { require_https: true, allowed_domains: Vec::new(), allowed_ports: Vec::new(), max_url_length: 2048, allowed_private_hosts: Vec::new() }
    }
}

/// `webhooks` (spec 7.12). Header values may use `${{ env.VAR }}` only for `env_prefix` variables;
/// they are resolved by the webhook sender with [`resolve_env_templates`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WebhooksConfig {
    /// Allowed env prefix for header templates (default `LG_WEBHOOK_`).
    #[serde(default = "default_webhook_prefix")]
    pub env_prefix: String,
    /// URL policy.
    #[serde(default)]
    pub url: WebhookUrlPolicy,
    /// Static headers (unresolved templates).
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// HMAC-SHA256 signing secret.
    #[serde(default)]
    pub signing_secret: Option<String>,
}

fn default_webhook_prefix() -> String {
    "LG_WEBHOOK_".into()
}

impl Default for WebhooksConfig {
    fn default() -> Self {
        WebhooksConfig { env_prefix: default_webhook_prefix(), url: WebhookUrlPolicy::default(), headers: BTreeMap::new(), signing_secret: None }
    }
}

/// `models.providers.<provider>` (spec 10.6).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderConfig {
    /// Env variable holding the API key.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Endpoint override.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Request timeout.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Extra headers.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// Provider-specific options.
    #[serde(default)]
    pub extra: Map<String, Value>,
}

/// `models` (spec 10.6).
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelsConfig {
    /// Per-provider settings.
    #[serde(default)]
    pub providers: BTreeMap<String, ProviderConfig>,
}

/// `mcp_servers.<name>` (spec 10.7).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerConfig {
    /// `stdio | http`.
    pub transport: String,
    /// stdio: executable.
    #[serde(default)]
    pub command: Option<String>,
    /// stdio: arguments.
    #[serde(default)]
    pub args: Vec<String>,
    /// stdio: extra environment.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// stdio: working directory.
    #[serde(default)]
    pub cwd: Option<String>,
    /// http: endpoint.
    #[serde(default)]
    pub url: Option<String>,
    /// http: headers.
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    /// http: hosts allowed to resolve to private ranges.
    #[serde(default)]
    pub allowed_private_hosts: Vec<String>,
    /// A failing optional server does not abort startup.
    #[serde(default)]
    pub optional: bool,
    /// Request timeout (default 30).
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

/// `openapi_tools.<name>.auth`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenApiAuthConfig {
    /// `bearer | api_key | basic`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Env variable with the token / key / `user:password`.
    #[serde(default)]
    pub token_env: Option<String>,
    /// Header name (api_key; default `X-API-Key`).
    #[serde(default)]
    pub header: Option<String>,
    /// Query parameter name (api_key, instead of a header).
    #[serde(default)]
    pub query: Option<String>,
}

/// `openapi_tools.<name>` (spec 10.7).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenApiSourceConfig {
    /// Path to the spec (relative to the config file).
    pub spec: String,
    /// Base URL override.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Credentials.
    #[serde(default)]
    pub auth: Option<OpenApiAuthConfig>,
    /// Only these operationIds.
    #[serde(default)]
    pub operations: Option<Vec<String>>,
    /// Hosts allowed to resolve to private ranges.
    #[serde(default)]
    pub allowed_private_hosts: Vec<String>,
}

/// `tools.mcp[]` of an agent.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpToolRef {
    /// `mcp_servers` key.
    pub server: String,
    /// Only these remote tools.
    #[serde(default)]
    pub include: Option<Vec<String>>,
    /// Drop these remote tools.
    #[serde(default)]
    pub exclude: Vec<String>,
    /// Tool name prefix.
    #[serde(default)]
    pub prefix: Option<String>,
    /// Result truncation.
    #[serde(default)]
    pub max_result_chars: Option<usize>,
}

/// `tools.openapi[]` of an agent.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpenApiToolRef {
    /// `openapi_tools` key.
    pub source: String,
    /// Only these operationIds.
    #[serde(default)]
    pub operations: Option<Vec<String>>,
}

/// `tools` of an agent.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentToolsConfig {
    /// MCP toolsets.
    #[serde(default)]
    pub mcp: Vec<McpToolRef>,
    /// OpenAPI toolsets.
    #[serde(default)]
    pub openapi: Vec<OpenApiToolRef>,
}

/// `prompt`: inline text or `{"file": path}`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum PromptConfig {
    /// Inline text.
    Text(String),
    /// File (relative to the config file).
    File {
        /// Path.
        file: String,
    },
}

/// `response_format`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponseFormatConfig {
    /// Name.
    pub name: String,
    /// JSON Schema.
    pub schema: Value,
    /// Prompt of the structured-output step.
    #[serde(default)]
    pub system_prompt: Option<String>,
}

/// `handle_tool_errors`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum HandleToolErrorsConfig {
    /// `"default"` or `"all"`.
    Mode(String),
    /// Fixed message.
    Message {
        /// The message.
        message: String,
    },
}

/// A declarative ReAct agent (spec 10.3).
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReactAgentConfig {
    /// Must be `react_agent`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Default assistant description.
    #[serde(default)]
    pub description: Option<String>,
    /// `provider:model`.
    pub model: String,
    /// Generation settings.
    #[serde(default)]
    pub model_settings: Map<String, Value>,
    /// Specs selectable per run via `configurable.model`.
    #[serde(default)]
    pub allowed_models: Vec<String>,
    /// System prompt.
    #[serde(default)]
    pub prompt: Option<PromptConfig>,
    /// Allow `configurable.system_prompt`.
    #[serde(default)]
    pub allow_prompt_override: bool,
    /// Tools.
    #[serde(default)]
    pub tools: AgentToolsConfig,
    /// Message wire shape.
    #[serde(default)]
    pub wire_messages: WireMessages,
    /// Static breakpoints.
    #[serde(default)]
    pub interrupt_before: Vec<String>,
    /// Static breakpoints.
    #[serde(default)]
    pub interrupt_after: Vec<String>,
    /// Structured output.
    #[serde(default)]
    pub response_format: Option<ResponseFormatConfig>,
    /// Tool error handling.
    #[serde(default)]
    pub handle_tool_errors: Option<HandleToolErrorsConfig>,
    /// Default recursion limit of runs.
    #[serde(default)]
    pub recursion_limit: Option<u32>,
    /// Agent name (default graph id).
    #[serde(default)]
    pub name: Option<String>,
}

/// A `graphs` entry (spec 10.3).
#[derive(Debug, Clone, PartialEq)]
pub enum GraphEntry {
    /// Registered in code with [`crate::ServerBuilder::graph`].
    Code {
        /// Default assistant description.
        description: Option<String>,
    },
    /// Declarative ReAct agent.
    ReactAgent(Box<ReactAgentConfig>),
}

impl GraphEntry {
    fn parse(id: &str, v: &Value) -> Result<Self, ConfigError> {
        if v.is_string() {
            return Err(cerr(format!("graphs.{id}: Python import paths are not supported; use {{\"code\": true}} or a declarative agent")));
        }
        let o = v.as_object().ok_or_else(|| cerr(format!("graphs.{id}: must be an object")))?;
        if o.get("code").and_then(Value::as_bool) == Some(true) {
            for k in o.keys() {
                if k != "code" && k != "description" {
                    return Err(cerr(format!("graphs.{id}: unknown key '{k}' for a code graph")));
                }
            }
            return Ok(GraphEntry::Code { description: o.get("description").and_then(Value::as_str).map(String::from) });
        }
        match o.get("type").and_then(Value::as_str) {
            Some("react_agent") => {
                let c: ReactAgentConfig = serde_json::from_value(v.clone()).map_err(|e| cerr(format!("graphs.{id}: {e}")))?;
                Ok(GraphEntry::ReactAgent(Box::new(c)))
            }
            Some(other) => Err(cerr(format!("graphs.{id}: unsupported type '{other}' (only 'react_agent')"))),
            None if v.is_string() => Err(cerr(format!("graphs.{id}: Python import paths are not supported; use {{\"code\": true}} or a declarative agent"))),
            None => Err(cerr(format!("graphs.{id}: needs \"code\": true or \"type\": \"react_agent\""))),
        }
    }
    /// Description of the default assistant.
    pub fn description(&self) -> Option<&str> {
        match self {
            GraphEntry::Code { description } => description.as_deref(),
            GraphEntry::ReactAgent(c) => c.description.as_deref(),
        }
    }
}

/// The whole `warpra.json` (spec 10.1).
#[derive(Debug, Clone, Default)]
pub struct FileConfig {
    /// Graphs by id.
    pub graphs: IndexMap<String, GraphEntry>,
    /// Persistence.
    pub checkpointer: CheckpointerConfig,
    /// Store.
    pub store: StoreConfig,
    /// HTTP.
    pub http: HttpConfig,
    /// Auth.
    pub auth: AuthConfig,
    /// Webhooks.
    pub webhooks: WebhooksConfig,
    /// Model providers.
    pub models: ModelsConfig,
    /// MCP servers.
    pub mcp_servers: IndexMap<String, McpServerConfig>,
    /// OpenAPI sources.
    pub openapi_tools: IndexMap<String, OpenApiSourceConfig>,
    /// Numeric overrides of the env defaults (same names as [`Settings`] fields).
    pub limits: Map<String, Value>,
    /// Variables of the `env` key.
    pub env: BTreeMap<String, String>,
    /// Directory relative paths resolve against.
    pub base_dir: PathBuf,
}

const TOP_KEYS: [&str; 13] =
    ["$schema", "graphs", "env", "checkpointer", "store", "http", "auth", "webhooks", "models", "mcp_servers", "openapi_tools", "limits", "description"];
const PYTHON_KEYS: [&str; 12] =
    ["dependencies", "python_version", "dockerfile_lines", "node_version", "base_image", "image_distro", "ui", "ui_config", "keep_pkg_tools", "source", "encryption", "priority"];
const HTTP_UNSUPPORTED: [&str; 5] = ["app", "middleware_order", "enable_custom_route_auth", "configurable_headers", "logging_headers"];

/// Parse a `KEY=VALUE` env file (`#` comments, optional `export `, optional quotes).
pub fn parse_env_file(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let l = l.strip_prefix("export ").unwrap_or(l);
        if let Some((k, v)) = l.split_once('=') {
            let v = v.trim();
            let v = v.strip_prefix('"').and_then(|x| x.strip_suffix('"')).or_else(|| v.strip_prefix('\'').and_then(|x| x.strip_suffix('\''))).unwrap_or(v);
            out.insert(k.trim().to_string(), v.to_string());
        }
    }
    out
}

/// Replace `${{ env.VAR }}` in `s`. With `allowed_prefix`, only variables with that prefix may be used.
pub fn resolve_env_templates(s: &str, env: &dyn Fn(&str) -> Option<String>, allowed_prefix: Option<&str>) -> Result<String, ConfigError> {
    let re = regex::Regex::new(r"\$\{\{\s*env\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}").expect("valid regex");
    let mut out = String::new();
    let mut last = 0;
    for c in re.captures_iter(s) {
        let m = c.get(0).expect("match");
        let var = &c[1];
        if let Some(p) = allowed_prefix {
            if !var.starts_with(p) {
                return Err(cerr(format!("template variable {var} must start with {p}")));
            }
        }
        let val = env(var).ok_or_else(|| cerr(format!("environment variable {var} referenced in the config is not set")))?;
        out.push_str(&s[last..m.start()]);
        out.push_str(&val);
        last = m.end();
    }
    out.push_str(&s[last..]);
    Ok(out)
}

fn resolve_tree(v: &mut Value, env: &dyn Fn(&str) -> Option<String>) -> Result<(), ConfigError> {
    match v {
        Value::String(s) => {
            if s.contains("${{") {
                *s = resolve_env_templates(s, env, None)?;
            }
        }
        Value::Array(a) => {
            for x in a {
                resolve_tree(x, env)?;
            }
        }
        Value::Object(o) => {
            for (_, x) in o.iter_mut() {
                resolve_tree(x, env)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn section<T: serde::de::DeserializeOwned + Default>(o: &Map<String, Value>, key: &str) -> Result<T, ConfigError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(T::default()),
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| cerr(format!("{key}: {e}"))),
    }
}

impl FileConfig {
    /// Load and validate a config file. `env` is consulted for templates (after the file's own `env` layer).
    pub fn load(path: &Path, env: &EnvLookup) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|e| cerr(format!("cannot read config {}: {e}", path.display())))?;
        let base = path.parent().map(Path::to_path_buf).unwrap_or_default();
        Self::from_str_in(&text, &base, env)
    }

    /// Parse config text; relative paths resolve against `base_dir`.
    pub fn from_str_in(text: &str, base_dir: &Path, env: &EnvLookup) -> Result<Self, ConfigError> {
        let v: Value = serde_json::from_str(text).map_err(|e| cerr(format!("config is not valid JSON: {e}")))?;
        Self::from_value(v, base_dir, env)
    }

    /// Validate a parsed config value.
    pub fn from_value(v: Value, base_dir: &Path, env: &EnvLookup) -> Result<Self, ConfigError> {
        let Value::Object(mut o) = v else { return Err(cerr("config must be a JSON object")) };
        let python: Vec<&String> = o.keys().filter(|k| PYTHON_KEYS.contains(&k.as_str()) || k.starts_with("pip_")).collect();
        if !python.is_empty() {
            return Err(cerr(format!("Python-only config keys are not supported: {}", python.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "))));
        }
        if let Some(k) = o.keys().find(|k| !TOP_KEYS.contains(&k.as_str())) {
            return Err(cerr(format!("unknown config key '{k}'")));
        }
        if let Some(Value::Object(h)) = o.get("http") {
            let bad: Vec<&String> = h.keys().filter(|k| HTTP_UNSUPPORTED.contains(&k.as_str())).collect();
            if !bad.is_empty() {
                return Err(cerr(format!("http options not supported: {}", bad.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "))));
            }
        }
        if let Some(Value::Object(c)) = o.get("checkpointer") {
            if c.contains_key("serde") {
                return Err(cerr("checkpointer.serde is not supported (Python import paths)"));
            }
        }
        if let Some(Value::Object(a)) = o.get("auth") {
            if a.contains_key("path") || a.contains_key("openapi") || a.contains_key("disable_studio_auth") {
                return Err(cerr("custom auth handlers (auth.path) are not supported; use API keys"));
            }
        }
        // env layer: loaded first, never overrides variables already set
        let file_env: BTreeMap<String, String> = match o.get("env") {
            None | Some(Value::Null) => BTreeMap::new(),
            Some(v) => match serde_json::from_value::<EnvSource>(v.clone()).map_err(|e| cerr(format!("env: {e}")))? {
                EnvSource::Map(m) => m,
                EnvSource::File(p) => {
                    let p = base_dir.join(p);
                    parse_env_file(&std::fs::read_to_string(&p).map_err(|e| cerr(format!("cannot read env file {}: {e}", p.display())))?)
                }
            },
        };
        let layered = {
            let base = env.clone();
            let fe = file_env.clone();
            move |k: &str| base(k).or_else(|| fe.get(k).cloned())
        };
        let webhooks = o.remove("webhooks");
        for (k, x) in o.iter_mut() {
            if k != "env" {
                resolve_tree(x, &layered)?;
            }
        }
        let mut graphs = IndexMap::new();
        if let Some(g) = o.get("graphs") {
            let g = g.as_object().ok_or_else(|| cerr("graphs: must be an object"))?;
            for (id, entry) in g {
                if !crate::util::is_valid_graph_id(id) {
                    return Err(cerr(format!("graph id '{id}' must match ^[A-Za-z0-9_.-]{{1,128}}$")));
                }
                graphs.insert(id.clone(), GraphEntry::parse(id, entry)?);
            }
        }
        let webhooks: WebhooksConfig = match webhooks {
            None | Some(Value::Null) => WebhooksConfig::default(),
            Some(v) => serde_json::from_value(v).map_err(|e| cerr(format!("webhooks: {e}")))?,
        };
        let limits = match o.get("limits") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => return Err(cerr("limits: must be an object")),
        };
        Ok(FileConfig {
            graphs,
            checkpointer: section(&o, "checkpointer")?,
            store: section(&o, "store")?,
            http: section(&o, "http")?,
            auth: section(&o, "auth")?,
            webhooks,
            models: section(&o, "models")?,
            mcp_servers: match o.get("mcp_servers") {
                None | Some(Value::Null) => IndexMap::new(),
                Some(v) => serde_json::from_value(v.clone()).map_err(|e| cerr(format!("mcp_servers: {e}")))?,
            },
            openapi_tools: match o.get("openapi_tools") {
                None | Some(Value::Null) => IndexMap::new(),
                Some(v) => serde_json::from_value(v.clone()).map_err(|e| cerr(format!("openapi_tools: {e}")))?,
            },
            limits,
            env: file_env,
            base_dir: base_dir.to_path_buf(),
        })
    }
}

// ------------------------------------------------------------------------------------------------
// Environment (spec 10.8)
// ------------------------------------------------------------------------------------------------

/// `WARPRA_MIGRATE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MigrateMode {
    /// Apply pending migrations at startup.
    #[default]
    Auto,
    /// Fail when migrations are pending.
    Skip,
}

/// One accepted API key: the principal and the sha256 digest (keys are never kept in clear).
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKeyEntry {
    /// Principal (`user_id`).
    pub principal: String,
    /// sha256 of the key.
    pub digest: [u8; 32],
}

impl std::fmt::Debug for ApiKeyEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ApiKeyEntry").field("principal", &self.principal).finish_non_exhaustive()
    }
}

fn sha256(s: &str) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(s.as_bytes()).into()
}

/// Parse `key` / `principal=key` entries (minimum key length 24).
pub fn parse_api_keys(entries: impl IntoIterator<Item = String>) -> Result<Vec<ApiKeyEntry>, ConfigError> {
    let mut out = Vec::new();
    for e in entries {
        let e = e.trim();
        if e.is_empty() || e.starts_with('#') {
            continue;
        }
        let (principal, key) = match e.split_once('=') {
            Some((p, k)) if !p.trim().is_empty() => (Some(p.trim().to_string()), k.trim()),
            _ => (None, e),
        };
        if key.chars().count() < 24 {
            return Err(cerr(format!("API keys must be at least 24 characters (entry for {})", principal.as_deref().unwrap_or("an unnamed key"))));
        }
        let digest = sha256(key);
        let principal = principal.unwrap_or_else(|| format!("key-{}", &hex::encode(digest)[..8]));
        out.push(ApiKeyEntry { principal, digest });
    }
    Ok(out)
}

/// Process settings (spec 10.8): defaults < `limits` in the config file < environment.
#[derive(Debug, Clone)]
pub struct Settings {
    /// Bind address.
    pub host: String,
    /// Port.
    pub port: u16,
    /// Backend URL (`DATABASE_URI` / `POSTGRES_URI` / `WARPRA_DATABASE_URL`).
    pub database_url: Option<String>,
    /// Concurrent runs per process (0 = API-only).
    pub n_jobs_per_worker: usize,
    /// Auth mode.
    pub auth_mode: AuthMode,
    /// Accepted keys.
    pub api_keys: Vec<ApiKeyEntry>,
    /// Allow `AUTH=none` on a non-loopback bind.
    pub allow_unauthenticated_network: bool,
    /// Run timeout.
    pub bg_job_timeout_secs: u64,
    /// Lease length.
    pub lease_seconds: u64,
    /// Lease renewal interval.
    pub heartbeat_seconds: u64,
    /// Recovery attempts.
    pub max_attempts: u32,
    /// Drain time on SIGTERM.
    pub shutdown_grace_seconds: u64,
    /// SSE heartbeat.
    pub sse_heartbeat_seconds: u64,
    /// Event log retention.
    pub event_retention_seconds: u64,
    /// Event log cap per run.
    pub max_events_per_run: u64,
    /// 429 above this many pending runs.
    pub max_pending_runs: u64,
    /// Stateless thread grace.
    pub stateless_grace_seconds: u64,
    /// Cron tick.
    pub cron_interval_seconds: u64,
    /// Claim poll fallback.
    pub poll_interval_ms: u64,
    /// Worker identity.
    pub replica_id: String,
    /// Migration mode.
    pub migrate: MigrateMode,
    /// `text | json`.
    pub log_format: String,
    /// Compiled-graph cache seconds (0 = none).
    pub graph_cache_seconds: u64,
    /// Max enabled crons.
    pub max_crons: u64,
    /// Config file path.
    pub config_path: PathBuf,
}

impl Settings {
    /// Read the environment (with the config's `env` layer and `limits`).
    pub fn from_env(env: &EnvLookup, file: Option<&FileConfig>) -> Result<Self, ConfigError> {
        let file_env = file.map(|f| f.env.clone()).unwrap_or_default();
        let get = |k: &str| -> Option<String> {
            env(k)
                .or_else(|| file_env.get(k).cloned())
                .or_else(|| legacy_env_name(k).and_then(|l| file_env.get(&l).cloned()))
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let limits = file.map(|f| f.limits.clone()).unwrap_or_default();
        let num = |name: &str, env_key: &str, default: u64| -> Result<u64, ConfigError> {
            if let Some(v) = get(env_key) {
                return v.parse::<u64>().map_err(|_| cerr(format!("{env_key} must be a non-negative integer")));
            }
            match limits.get(name) {
                Some(v) => v.as_u64().ok_or_else(|| cerr(format!("limits.{name} must be a non-negative integer"))),
                None => Ok(default),
            }
        };
        if let Some(k) = limits.keys().find(|k| !LIMIT_KEYS.contains(&k.as_str())) {
            return Err(cerr(format!("unknown limits key '{k}'")));
        }
        let auth_mode = match get("WARPRA_AUTH").as_deref() {
            Some("api_key") => AuthMode::ApiKey,
            Some("none") => AuthMode::None,
            Some(other) => return Err(cerr(format!("WARPRA_AUTH must be api_key or none, got {other}"))),
            None => file.and_then(|f| f.auth.mode).unwrap_or_default(),
        };
        let mut key_entries: Vec<String> = get("WARPRA_API_KEYS").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
        if let Some(p) = get("WARPRA_API_KEYS_FILE") {
            let text = std::fs::read_to_string(&p).map_err(|e| cerr(format!("cannot read WARPRA_API_KEYS_FILE {p}: {e}")))?;
            key_entries.extend(text.lines().map(String::from));
        }
        let api_keys = parse_api_keys(key_entries)?;
        let port_s = get("WARPRA_PORT").or_else(|| get("PORT"));
        let port = match port_s {
            Some(p) => p.parse::<u16>().map_err(|_| cerr("WARPRA_PORT must be a port number"))?,
            None => 8000,
        };
        let bool_env = |k: &str| -> Result<bool, ConfigError> {
            match get(k).map(|s| s.to_ascii_lowercase()) {
                None => Ok(false),
                Some(s) if s == "true" || s == "1" || s == "yes" => Ok(true),
                Some(s) if s == "false" || s == "0" || s == "no" => Ok(false),
                Some(_) => Err(cerr(format!("{k} must be true or false"))),
            }
        };
        let migrate = match get("WARPRA_MIGRATE").as_deref() {
            None | Some("auto") => MigrateMode::Auto,
            Some("skip") => MigrateMode::Skip,
            Some(o) => return Err(cerr(format!("WARPRA_MIGRATE must be auto or skip, got {o}"))),
        };
        let replica_id = get("WARPRA_REPLICA_ID").unwrap_or_else(|| {
            let host = get("HOSTNAME").unwrap_or_else(|| "host".into());
            let r: u32 = rand::random::<u32>() % 1_000_000;
            format!("{host}-{}-{r:06}", std::process::id())
        });
        let s = Settings {
            host: get("WARPRA_HOST").unwrap_or_else(|| "127.0.0.1".into()),
            port,
            database_url: get("DATABASE_URI").or_else(|| get("POSTGRES_URI")).or_else(|| get("WARPRA_DATABASE_URL")),
            n_jobs_per_worker: match get("WARPRA_N_JOBS_PER_WORKER").or_else(|| get("N_JOBS_PER_WORKER")) {
                Some(v) => v.parse().map_err(|_| cerr("WARPRA_N_JOBS_PER_WORKER must be an integer"))?,
                None => limits.get("n_jobs_per_worker").and_then(Value::as_u64).unwrap_or(10) as usize,
            },
            auth_mode,
            api_keys,
            allow_unauthenticated_network: bool_env("WARPRA_ALLOW_UNAUTHENTICATED_NETWORK")?,
            bg_job_timeout_secs: num("bg_job_timeout_secs", "WARPRA_BG_JOB_TIMEOUT_SECS", 3600)?,
            lease_seconds: num("lease_seconds", "WARPRA_LEASE_SECONDS", 30)?,
            heartbeat_seconds: num("heartbeat_seconds", "WARPRA_HEARTBEAT_SECONDS", 10)?,
            max_attempts: num("max_attempts", "WARPRA_MAX_ATTEMPTS", 3)? as u32,
            shutdown_grace_seconds: num("shutdown_grace_seconds", "WARPRA_SHUTDOWN_GRACE_SECONDS", 30)?,
            sse_heartbeat_seconds: num("sse_heartbeat_seconds", "WARPRA_SSE_HEARTBEAT_SECONDS", 15)?.max(1),
            event_retention_seconds: num("event_retention_seconds", "WARPRA_EVENT_RETENTION_SECONDS", 3600)?,
            max_events_per_run: num("max_events_per_run", "WARPRA_MAX_EVENTS_PER_RUN", 100_000)?,
            max_pending_runs: num("max_pending_runs", "WARPRA_MAX_PENDING_RUNS", 10_000)?,
            stateless_grace_seconds: num("stateless_grace_seconds", "WARPRA_STATELESS_GRACE_SECONDS", 60)?,
            cron_interval_seconds: num("cron_interval_seconds", "WARPRA_CRON_INTERVAL_SECONDS", 10)?.max(1),
            poll_interval_ms: num("poll_interval_ms", "WARPRA_POLL_INTERVAL_MS", 1000)?.max(10),
            replica_id,
            migrate,
            log_format: get("WARPRA_LOG_FORMAT").unwrap_or_else(|| "text".into()),
            graph_cache_seconds: num("graph_cache_seconds", "WARPRA_GRAPH_CACHE_SECONDS", 0)?,
            max_crons: num("max_crons", "WARPRA_MAX_CRONS", 1000)?,
            config_path: PathBuf::from(get("WARPRA_CONFIG").unwrap_or_else(|| "./warpra.json".into())),
        };
        Ok(s)
    }

    /// Startup validation of auth (spec 11.1).
    pub fn validate_auth(&self) -> Result<(), ConfigError> {
        match self.auth_mode {
            AuthMode::ApiKey if self.api_keys.is_empty() => {
                Err(cerr("auth mode api_key needs at least one key in WARPRA_API_KEYS or WARPRA_API_KEYS_FILE (or set WARPRA_AUTH=none)"))
            }
            AuthMode::None if !is_loopback_host(&self.host) && !self.allow_unauthenticated_network => {
                Err(cerr("WARPRA_AUTH=none on a non-loopback bind requires WARPRA_ALLOW_UNAUTHENTICATED_NETWORK=true"))
            }
            _ => Ok(()),
        }
    }
}

const LIMIT_KEYS: [&str; 17] = [
    "n_jobs_per_worker",
    "bg_job_timeout_secs",
    "lease_seconds",
    "heartbeat_seconds",
    "max_attempts",
    "shutdown_grace_seconds",
    "sse_heartbeat_seconds",
    "event_retention_seconds",
    "max_events_per_run",
    "max_pending_runs",
    "stateless_grace_seconds",
    "cron_interval_seconds",
    "poll_interval_ms",
    "graph_cache_seconds",
    "max_crons",
    "sweep_interval_minutes",
    "sweep_limit",
];

/// True for `127.0.0.1`, `::1`, `localhost` and other loopback addresses.
pub fn is_loopback_host(h: &str) -> bool {
    h == "localhost" || h.trim_matches(['[', ']']).parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Env variables of other graph servers that this server ignores (startup warning).
pub const IGNORED_CLI_VARS: [&str; 6] = ["REDIS_URI", "LANGSERVE_GRAPHS", "LANGGRAPH_HTTP", "LANGGRAPH_STORE", "LANGGRAPH_CHECKPOINTER", "LANGGRAPH_AUTH"];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_rename_nexura_lgs_names_still_apply_after_warpra() {
        let env = with_legacy_names(env_from_map([("NEXURA_LGS_DATABASE_URL", "sqlite:/tmp/old.db"), ("WARPRA_AUTH", "none")]));
        assert_eq!(env("WARPRA_DATABASE_URL").as_deref(), Some("sqlite:/tmp/old.db"));
        let both = with_legacy_names(env_from_map([("NEXURA_LGS_AUTH", "api_key"), ("WARPRA_AUTH", "none")]));
        assert_eq!(both("WARPRA_AUTH").as_deref(), Some("none"), "WARPRA_* wins");
        assert_eq!(legacy_env_name("PORT"), None);
    }
    use serde_json::json;

    fn env0() -> EnvLookup {
        env_from_map([("OPENAI_KEY_X", "sk-1"), ("LG_WEBHOOK_T", "tok")])
    }

    #[test]
    fn loads_graphs_and_templates() {
        let v = json!({
            "graphs": {"agent": {"type": "react_agent", "model": "fake:${{ env.OPENAI_KEY_X }}", "prompt": "hi", "description": "d"}, "code1": {"code": true}},
            "env": {"FROM_FILE": "x"},
            "http": {"mount_prefix": "/api", "disable_ui": true},
            "webhooks": {"headers": {"Authorization": "Bearer ${{ env.LG_WEBHOOK_T }}"}},
            "limits": {"bg_job_timeout_secs": 5}
        });
        let c = FileConfig::from_value(v, Path::new("."), &env0()).unwrap();
        match &c.graphs["agent"] {
            GraphEntry::ReactAgent(a) => {
                assert_eq!(a.model, "fake:sk-1");
                assert_eq!(a.description.as_deref(), Some("d"));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(c.graphs["code1"], GraphEntry::Code { .. }));
        // webhook headers stay unresolved for the sender's prefix rule
        assert_eq!(c.webhooks.headers["Authorization"], "Bearer ${{ env.LG_WEBHOOK_T }}");
        assert_eq!(c.http.mount_prefix.as_deref(), Some("/api"));
        let s = Settings::from_env(&env_from_map([("WARPRA_LIMIT_IGNORED", "1")]), Some(&c)).unwrap();
        assert_eq!(s.bg_job_timeout_secs, 5);
        let s = Settings::from_env(&env_from_map([("WARPRA_BG_JOB_TIMEOUT_SECS", "9")]), Some(&c)).unwrap();
        assert_eq!(s.bg_job_timeout_secs, 9);
    }

    #[test]
    fn rejects_bad_configs() {
        let e = |v: Value| FileConfig::from_value(v, Path::new("."), &env0()).unwrap_err().0;
        assert!(e(json!({"dependencies": ["."], "pip_config_file": "x"})).contains("dependencies"));
        assert!(e(json!({"grahps": {}})).contains("unknown config key 'grahps'"));
        assert!(e(json!({"http": {"app": "x:y"}})).contains("app"));
        assert!(e(json!({"graphs": {"a": "./graph.py:graph"}})).contains("Python import paths"));
        assert!(e(json!({"graphs": {"a": {"type": "react_agent", "model": "${{ env.MISSING_VAR }}"}}})).contains("MISSING_VAR"));
        assert!(e(json!({"graphs": {"a/b": {"code": true}}})).contains("must match"));
        assert!(e(json!({"auth": {"path": "auth.py:auth"}})).contains("custom auth"));
    }

    #[test]
    fn templates_and_env_files() {
        let env = env0();
        assert_eq!(resolve_env_templates("a ${{env.LG_WEBHOOK_T}} b", &*env, Some("LG_WEBHOOK_")).unwrap(), "a tok b");
        assert!(resolve_env_templates("${{ env.OPENAI_KEY_X }}", &*env, Some("LG_WEBHOOK_")).is_err());
        let m = parse_env_file("# c\nA=1\nexport B=\"two\"\n\nC='3'\n");
        assert_eq!(m["A"], "1");
        assert_eq!(m["B"], "two");
        assert_eq!(m["C"], "3");
    }

    #[test]
    fn api_keys_and_auth_validation() {
        let keys = parse_api_keys(["alice=0123456789abcdef01234567".to_string(), "abcdefghijklmnopqrstuvwxyz".to_string()]).unwrap();
        assert_eq!(keys[0].principal, "alice");
        assert!(keys[1].principal.starts_with("key-") && keys[1].principal.len() == 12);
        assert!(parse_api_keys(["short".to_string()]).is_err());
        let s = Settings::from_env(&env_from_map([("WARPRA_AUTH", "none"), ("WARPRA_HOST", "0.0.0.0")]), None).unwrap();
        assert!(s.validate_auth().is_err());
        let s = Settings::from_env(&env_from_map([("WARPRA_AUTH", "none"), ("WARPRA_HOST", "127.0.0.1")]), None).unwrap();
        assert!(s.validate_auth().is_ok());
        let s = Settings::from_env(&env_from_map([("WARPRA_HOST", "0.0.0.0")]), None).unwrap();
        assert!(s.validate_auth().is_err(), "api_key mode without keys");
        assert!(format!("{:?}", keys[0]).contains("alice") && !format!("{:?}", keys[0]).contains("0123456789"));
        assert_eq!(Settings::from_env(&env_from_map([("PORT", "9000")]), None).unwrap().port, 9000);
    }
}
