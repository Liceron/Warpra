//! OpenAPI 3.x toolset: one agent tool per operation.
//!
//! Port of the Python `nexura_agents.openapi` package plus auth schemes:
//!
//! * the spec is JSON (a JSON string or a [`serde_json::Value`]); **YAML is not supported**
//!   (convert it first), `swagger: "2.0"` documents are rejected;
//! * each operation becomes a tool named by `operationId` (missing ids become
//!   `<method>_<path>`), sanitised to `[A-Za-z0-9_-]{1,64}` and optionally prefixed; duplicate
//!   ids are an error;
//! * the input schema is the union of path/query/header parameters and a `body` property (JSON
//!   request bodies, `$ref`s resolved internally, external refs rejected, cycles stop
//!   expanding, a node budget stops reference bombs);
//! * credentials (operator headers, [`ApiAuth`], or per-scheme [`Credential`]s selected through
//!   the spec's `security`) are applied by the tool and are never part of the model-visible
//!   schema, results or errors;
//! * non-`GET`/`HEAD` operations (and `x-gated: true` ones) require approval under
//!   [`ApprovalPolicy::Writes`], which is the default here;
//! * every request is checked against a [`DestinationPolicy`] first and goes through the
//!   injected [`HttpTransport`]; the default transport is a
//!   [`PinnedTransport`](crate::netpolicy::PinnedTransport);
//! * results are `{"status_code", "body"}` JSON, truncated to `max_result_chars`;
//! * `OPTIONS` operations are parsed but get no tool (the transport has no such method).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use futures::StreamExt;
use nexura_core::http::{safe_error_snippet, DynTransport, HttpRequest, Method};
use nexura_core::{NexuraError, Tool, ToolContext, ToolEffect, ToolOutput, ToolSpec};
use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use serde_json::{json, Map, Value};

use crate::error::{Result, ToolsError};
use crate::netpolicy::{DestinationPolicy, PinnedTransport, Resolver, SystemResolver};

const METHODS: [&str; 7] = ["get", "post", "put", "delete", "patch", "head", "options"];
const ENCODE: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'.').remove(b'_').remove(b'~');
const MAX_REF_NODES: usize = 50_000;

static NON_ALNUM: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| regex::Regex::new("[^a-zA-Z0-9]+").expect("static regex"));
static PLACEHOLDER: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| regex::Regex::new(r"\{([^{}]+)\}").expect("static regex"));

fn oa(msg: impl Into<String>) -> ToolsError {
    ToolsError::OpenApi(msg.into())
}

fn enc(s: &str) -> String {
    utf8_percent_encode(s, ENCODE).to_string()
}

// ---------------------------------------------------------------------------------------
// $ref resolution
// ---------------------------------------------------------------------------------------

fn resolve_pointer<'a>(doc: &'a Value, reference: &str) -> Result<&'a Value> {
    let Some(path) = reference.strip_prefix("#/") else {
        return Err(oa(format!("external or non-root references are prohibited: '{reference}'")));
    };
    let mut cur = doc;
    for raw in path.split('/') {
        let decoded = percent_encoding::percent_decode_str(raw).decode_utf8_lossy().replace("~1", "/").replace("~0", "~");
        cur = cur.get(&decoded).ok_or_else(|| oa(format!("could not resolve reference '{reference}' (segment '{decoded}' missing)")))?;
    }
    if !cur.is_object() {
        return Err(oa(format!("reference '{reference}' did not resolve to an object")));
    }
    Ok(cur)
}

/// Resolve every internal `$ref` below `node`. A cycle expands to `{}` (any value); external
/// references are an error.
fn resolve_refs(doc: &Value, node: &Value, chain: &mut Vec<String>, budget: &mut usize) -> Result<Value> {
    if *budget == 0 {
        return Err(oa("schema references expand beyond the supported size"));
    }
    *budget -= 1;
    match node {
        Value::Object(m) => {
            if let Some(r) = m.get("$ref") {
                let r = r.as_str().ok_or_else(|| oa("$ref must be a string"))?;
                if !r.starts_with("#/") {
                    return Err(oa(format!("external schema references are not supported: '{r}'")));
                }
                if chain.iter().any(|c| c == r) {
                    return Ok(json!({}));
                }
                let target = resolve_pointer(doc, r)?;
                chain.push(r.to_string());
                let out = resolve_refs(doc, target, chain, budget);
                chain.pop();
                return out;
            }
            let mut out = Map::new();
            for (k, v) in m {
                out.insert(k.clone(), resolve_refs(doc, v, chain, budget)?);
            }
            Ok(Value::Object(out))
        }
        Value::Array(a) => Ok(Value::Array(a.iter().map(|v| resolve_refs(doc, v, chain, budget)).collect::<Result<_>>()?)),
        other => Ok(other.clone()),
    }
}

// ---------------------------------------------------------------------------------------
// Parsed model
// ---------------------------------------------------------------------------------------

/// A security scheme of `components.securitySchemes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SecurityScheme {
    /// `type: http, scheme: bearer` (also used for `oauth2` / `openIdConnect` tokens).
    Bearer,
    /// `type: http, scheme: basic`.
    Basic,
    /// `type: apiKey`.
    ApiKey {
        /// Where the key goes.
        location: ApiKeyLocation,
        /// Header, query parameter or cookie name.
        name: String,
    },
    /// Anything else (mutualTLS, other http schemes): never applied.
    Unsupported(String),
}

/// Placement of an API key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiKeyLocation {
    /// Request header.
    Header,
    /// Query string.
    Query,
    /// `Cookie` header.
    Cookie,
}

/// One parsed operation.
#[derive(Debug, Clone)]
pub struct OperationSpec {
    /// `operationId` or the generated `<method>_<path>`.
    pub operation_id: String,
    /// Path template, e.g. `/pets/{petId}`.
    pub path: String,
    /// Upper-case HTTP method.
    pub method: String,
    /// Summary (or `METHOD path`).
    pub summary: String,
    /// Description (or the summary).
    pub description: String,
    /// Path parameter names.
    pub path_params: Vec<String>,
    /// Query parameter names.
    pub query_params: Vec<String>,
    /// Header parameter names.
    pub header_params: Vec<String>,
    /// Resolved JSON request body schema, if the operation has one.
    pub body_schema: Option<Value>,
    /// Model-visible input schema.
    pub input_schema: Value,
    /// Output schema description (`status_code`, `body`).
    pub output_schema: Value,
    /// The method or `x-idempotent` claims idempotence (a hint only).
    pub idempotent_hint: bool,
    /// `x-gated: true`.
    pub gated: bool,
    /// Operation-level `security` alternatives (`None` = inherit the document's).
    pub security: Option<Vec<Vec<String>>>,
}

impl OperationSpec {
    /// True for every method except GET and HEAD.
    pub fn is_write(&self) -> bool {
        !matches!(self.method.as_str(), "GET" | "HEAD")
    }
}

/// A parsed OpenAPI document.
#[derive(Debug, Clone)]
pub struct OpenApiDocument {
    doc: Value,
    /// `info.title` (default `api`).
    pub title: String,
    /// Server URLs with `{variables}` replaced by their defaults.
    pub servers: Vec<String>,
}

fn parse_security(v: &Value) -> Option<Vec<Vec<String>>> {
    let arr = v.as_array()?;
    Some(arr.iter().filter_map(Value::as_object).map(|m| m.keys().cloned().collect()).collect())
}

impl OpenApiDocument {
    /// Parse a JSON document.
    pub fn from_json_str(spec: &str) -> Result<Self> {
        let trimmed = spec.trim_start();
        let v: Value = serde_json::from_str(spec).map_err(|e| {
            if !trimmed.starts_with('{') {
                oa("the spec is not JSON (YAML specs are not supported: convert to JSON first)")
            } else {
                oa(format!("malformed JSON: {e}"))
            }
        })?;
        Self::from_value(v)
    }

    /// Wrap an already parsed document.
    pub fn from_value(doc: Value) -> Result<Self> {
        let Some(obj) = doc.as_object() else {
            return Err(oa("the spec must be a JSON object"));
        };
        match obj.get("openapi").and_then(Value::as_str) {
            Some(v) if v.starts_with("3.") => {}
            Some(v) => return Err(oa(format!("unsupported OpenAPI version '{v}' (3.x required)"))),
            None => return Err(oa("missing 'openapi' version field (Swagger 2.0 is not supported)")),
        }
        let title = doc.pointer("/info/title").and_then(Value::as_str).unwrap_or("api").to_string();
        let servers = doc
            .get("servers")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|s| {
                        let mut url = s.get("url")?.as_str()?.to_string();
                        if let Some(vars) = s.get("variables").and_then(Value::as_object) {
                            for (k, v) in vars {
                                if let Some(d) = v.get("default").and_then(Value::as_str) {
                                    url = url.replace(&format!("{{{k}}}"), d);
                                }
                            }
                        }
                        Some(url)
                    })
                    .filter(|u| !u.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self { doc, title, servers })
    }

    /// The raw document.
    pub fn raw(&self) -> &Value {
        &self.doc
    }

    /// `components.securitySchemes`.
    pub fn security_schemes(&self) -> BTreeMap<String, SecurityScheme> {
        let mut out = BTreeMap::new();
        let Some(m) = self.doc.pointer("/components/securitySchemes").and_then(Value::as_object) else { return out };
        for (name, raw) in m {
            let ty = raw.get("type").and_then(Value::as_str).unwrap_or("");
            let scheme = match ty {
                "http" => match raw.get("scheme").and_then(Value::as_str).map(str::to_ascii_lowercase).as_deref() {
                    Some("bearer") => SecurityScheme::Bearer,
                    Some("basic") => SecurityScheme::Basic,
                    other => SecurityScheme::Unsupported(format!("http/{}", other.unwrap_or(""))),
                },
                "oauth2" | "openIdConnect" => SecurityScheme::Bearer,
                "apiKey" => {
                    let location = match raw.get("in").and_then(Value::as_str) {
                        Some("header") => Some(ApiKeyLocation::Header),
                        Some("query") => Some(ApiKeyLocation::Query),
                        Some("cookie") => Some(ApiKeyLocation::Cookie),
                        _ => None,
                    };
                    match (location, raw.get("name").and_then(Value::as_str)) {
                        (Some(location), Some(n)) if !n.is_empty() => SecurityScheme::ApiKey { location, name: n.to_string() },
                        _ => SecurityScheme::Unsupported("apiKey".into()),
                    }
                }
                other => SecurityScheme::Unsupported(other.to_string()),
            };
            out.insert(name.clone(), scheme);
        }
        out
    }

    /// Document-level `security` alternatives.
    pub fn default_security(&self) -> Vec<Vec<String>> {
        self.doc.get("security").and_then(parse_security).unwrap_or_default()
    }

    /// Extract and validate every operation (unique ids, resolved schemas).
    pub fn operations(&self) -> Result<Vec<OperationSpec>> {
        let doc = &self.doc;
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut ops = Vec::new();
        let Some(paths) = doc.get("paths").and_then(Value::as_object) else { return Ok(ops) };
        for (path, item) in paths {
            let Some(item) = item.as_object() else { continue };
            for method in METHODS {
                let Some(op) = item.get(method).and_then(Value::as_object) else { continue };
                let op_id = match op.get("operationId").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    Some(s) => s.to_string(),
                    None => {
                        let clean = NON_ALNUM.replace_all(path, "_").trim_matches('_').to_string();
                        format!("{method}_{clean}")
                    }
                };
                if !seen.insert(op_id.clone()) {
                    return Err(oa(format!("duplicate operationId '{op_id}' at {} {path}; operation ids must be unique", method.to_uppercase())));
                }
                let mut budget = MAX_REF_NODES; // per operation: a large spec is fine, a reference bomb is not
                let summary = op.get("summary").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| format!("{} {path}", method.to_uppercase()));
                let description = op.get("description").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| summary.clone());

                // parameters: operation-level overrides path-level by (name, in)
                let mut params: Vec<(String, String, Value)> = Vec::new();
                for list in [item.get("parameters"), op.get("parameters")].into_iter().flatten() {
                    for p in list.as_array().into_iter().flatten() {
                        let p = resolve_refs(doc, p, &mut Vec::new(), &mut budget)?;
                        let (Some(name), Some(loc)) = (p.get("name").and_then(Value::as_str), p.get("in").and_then(Value::as_str)) else { continue };
                        if loc == "header" && matches!(name.to_ascii_lowercase().as_str(), "accept" | "content-type" | "authorization") {
                            continue; // ignored per the OpenAPI specification
                        }
                        params.retain(|(n, l, _)| !(n == name && l == loc));
                        params.push((name.to_string(), loc.to_string(), p));
                    }
                }
                let mut props = Map::new();
                let mut required: BTreeSet<String> = BTreeSet::new();
                let (mut path_params, mut query_params, mut header_params) = (Vec::new(), Vec::new(), Vec::new());
                for (name, loc, p) in &params {
                    if !matches!(loc.as_str(), "path" | "query" | "header") {
                        continue; // cookies and unknown locations are not exposed
                    }
                    if name == "body" || props.contains_key(name) {
                        return Err(oa(format!("operation '{op_id}': parameter name '{name}' is ambiguous (used twice or reserved)")));
                    }
                    let mut schema = match p.get("schema") {
                        Some(s) => resolve_refs(doc, s, &mut Vec::new(), &mut budget)?,
                        None => json!({"type": "string"}),
                    };
                    if let (Some(d), Some(o)) = (p.get("description").and_then(Value::as_str), schema.as_object_mut()) {
                        o.entry("description").or_insert_with(|| Value::String(d.to_string()));
                    }
                    props.insert(name.clone(), schema);
                    let req = p.get("required").and_then(Value::as_bool).unwrap_or(false);
                    match loc.as_str() {
                        "path" => {
                            path_params.push(name.clone());
                            required.insert(name.clone());
                        }
                        "query" => {
                            query_params.push(name.clone());
                            if req {
                                required.insert(name.clone());
                            }
                        }
                        _ => {
                            header_params.push(name.clone());
                            if req {
                                required.insert(name.clone());
                            }
                        }
                    }
                }
                for placeholder in PLACEHOLDER.captures_iter(path) {
                    if !path_params.iter().any(|p| p == &placeholder[1]) {
                        return Err(oa(format!("operation '{op_id}': path placeholder '{{{}}}' has no path parameter", &placeholder[1])));
                    }
                }

                // request body (application/json only)
                let mut body_schema = None;
                if let Some(rb) = op.get("requestBody") {
                    let rb = resolve_refs(doc, rb, &mut Vec::new(), &mut budget)?;
                    let media = rb.get("content").and_then(Value::as_object).and_then(|c| {
                        c.get("application/json").or_else(|| c.iter().find(|(k, _)| k.starts_with("application/") && k.ends_with("+json")).map(|(_, v)| v))
                    });
                    if let Some(schema) = media.and_then(|m| m.get("schema")) {
                        let schema = resolve_refs(doc, schema, &mut Vec::new(), &mut budget)?;
                        if rb.get("required").and_then(Value::as_bool).unwrap_or(false) {
                            required.insert("body".into());
                        }
                        props.insert("body".into(), schema.clone());
                        body_schema = Some(schema);
                    }
                }

                let mut output_body = json!({});
                if let Some(resp) = op.get("responses").and_then(|r| r.get("200").or_else(|| r.get("201"))) {
                    let resp = resolve_refs(doc, resp, &mut Vec::new(), &mut budget)?;
                    if let Some(s) = resp.pointer("/content/application~1json/schema") {
                        output_body = s.clone();
                    }
                }
                let method_up = method.to_uppercase();
                let idempotent_hint = matches!(method_up.as_str(), "GET" | "HEAD" | "PUT" | "DELETE") || op.get("x-idempotent").and_then(Value::as_bool) == Some(true);
                ops.push(OperationSpec {
                    operation_id: op_id,
                    path: path.clone(),
                    method: method_up,
                    summary,
                    description,
                    path_params,
                    query_params,
                    header_params,
                    body_schema,
                    input_schema: json!({"type": "object", "properties": props, "required": required.into_iter().collect::<Vec<_>>()}),
                    output_schema: json!({"type":"object","properties":{"status_code":{"type":"integer"},"body":output_body}}),
                    idempotent_hint,
                    gated: op.get("x-gated").and_then(Value::as_bool) == Some(true),
                    security: op.get("security").and_then(parse_security),
                });
            }
        }
        Ok(ops)
    }
}

// ---------------------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------------------

/// Credentials applied to every request regardless of the spec's `security`.
#[derive(Clone, PartialEq, Eq)]
pub enum ApiAuth {
    /// `Authorization: Bearer <token>`.
    Bearer(String),
    /// `Authorization: Basic base64(user:password)`.
    Basic {
        /// User name.
        username: String,
        /// Password.
        password: String,
    },
    /// API key in a header, the query string or a cookie.
    ApiKey {
        /// Placement.
        location: ApiKeyLocation,
        /// Header / parameter / cookie name.
        name: String,
        /// The key.
        value: String,
    },
}

impl std::fmt::Debug for ApiAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiAuth(..redacted..)")
    }
}

/// A credential for one named security scheme of the spec.
#[derive(Clone, PartialEq, Eq)]
pub enum Credential {
    /// Bearer / OAuth2 / OpenID token.
    Token(String),
    /// Basic credentials.
    Basic {
        /// User name.
        username: String,
        /// Password.
        password: String,
    },
    /// API key value (placement comes from the scheme).
    Key(String),
}

impl std::fmt::Debug for Credential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Credential(..redacted..)")
    }
}

/// Which operations need a human approval.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ApprovalPolicy {
    /// None (except `x-gated` operations).
    Never,
    /// All operations.
    Always,
    /// Every method except GET and HEAD (the default).
    #[default]
    Writes,
    /// Exactly these `operationId`s.
    Operations(BTreeSet<String>),
}

/// Options of [`OpenApiToolset`].
#[derive(Clone)]
pub struct OpenApiOptions {
    /// Base URL (default: the spec's first server).
    pub base_url: Option<String>,
    /// Operator headers sent with every request (never shown to the model).
    pub headers: Vec<(String, String)>,
    /// Credentials for every request.
    pub auth: Option<ApiAuth>,
    /// Credentials by security scheme name, selected per operation from `security`.
    pub credentials: BTreeMap<String, Credential>,
    /// Prefix of every tool name.
    pub prefix: Option<String>,
    /// Only these operationIds (when set).
    pub include: Option<BTreeSet<String>>,
    /// Skip these operationIds.
    pub exclude: BTreeSet<String>,
    /// Approval policy.
    pub approval: ApprovalPolicy,
    /// Destination policy checked before every request.
    pub policy: DestinationPolicy,
    /// Resolver for the policy check.
    pub resolver: Arc<dyn Resolver>,
    /// Transport (default: a pinned transport built from `policy` and `resolver`).
    pub transport: Option<DynTransport>,
    /// Result truncation (characters); `None` disables it.
    pub max_result_chars: Option<usize>,
    /// Hard cap of response bytes read.
    pub max_response_bytes: usize,
    /// Per-request timeout.
    pub timeout: Option<Duration>,
    /// Name used in the `toolset:<name>` tag (default prefix, else `openapi`).
    pub toolset: Option<String>,
    /// OperationIds vouched to have no side effects (`ToolEffect::Pure`).
    pub read_only: BTreeSet<String>,
    /// OperationIds safe to repeat (`ToolEffect::Idempotent`).
    pub idempotent: BTreeSet<String>,
}

impl Default for OpenApiOptions {
    fn default() -> Self {
        Self {
            base_url: None,
            headers: Vec::new(),
            auth: None,
            credentials: BTreeMap::new(),
            prefix: None,
            include: None,
            exclude: BTreeSet::new(),
            approval: ApprovalPolicy::Writes,
            policy: DestinationPolicy::default(),
            resolver: Arc::new(SystemResolver),
            transport: None,
            max_result_chars: Some(20_000),
            max_response_bytes: 5_000_000,
            timeout: Some(Duration::from_secs(30)),
            toolset: None,
            read_only: BTreeSet::new(),
            idempotent: BTreeSet::new(),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Toolset
// ---------------------------------------------------------------------------------------

#[derive(Clone)]
enum Applied {
    Header(String, String),
    Query(String, String),
}

struct Shared {
    base_url: String,
    headers: Vec<(String, String)>,
    policy: DestinationPolicy,
    resolver: Arc<dyn Resolver>,
    transport: DynTransport,
    max_result_chars: Option<usize>,
    max_response_bytes: usize,
    timeout: Option<Duration>,
    secrets: Vec<String>,
}

/// The tools of one OpenAPI document.
pub struct OpenApiToolset {
    doc: OpenApiDocument,
    tools: Vec<Arc<OpenApiTool>>,
}

/// `tool_name`: a model-safe name `[A-Za-z0-9_-]{1,64}` with optional prefix.
pub fn tool_name(name: &str, prefix: Option<&str>) -> String {
    let re = regex::Regex::new("[^a-zA-Z0-9_-]").expect("static");
    let mut clean = re.replace_all(name, "_").trim_matches('_').to_string();
    if clean.is_empty() {
        clean = "tool".into();
    }
    if let Some(p) = prefix.filter(|p| !p.is_empty()) {
        let p = re.replace_all(p, "_").trim_matches('_').to_string();
        if !p.is_empty() {
            clean = format!("{p}_{clean}");
        }
    }
    clean.chars().take(64).collect()
}

fn auth_to_applied(a: &ApiAuth) -> Vec<Applied> {
    match a {
        ApiAuth::Bearer(t) => vec![Applied::Header("Authorization".into(), format!("Bearer {t}"))],
        ApiAuth::Basic { username, password } => vec![Applied::Header("Authorization".into(), basic_value(username, password))],
        ApiAuth::ApiKey { location, name, value } => vec![apply_key(*location, name, value)],
    }
}

fn basic_value(u: &str, p: &str) -> String {
    format!("Basic {}", base64::engine::general_purpose::STANDARD.encode(format!("{u}:{p}")))
}

fn apply_key(loc: ApiKeyLocation, name: &str, value: &str) -> Applied {
    match loc {
        ApiKeyLocation::Header => Applied::Header(name.to_string(), value.to_string()),
        ApiKeyLocation::Query => Applied::Query(name.to_string(), value.to_string()),
        ApiKeyLocation::Cookie => Applied::Header("Cookie".into(), format!("{name}={value}")),
    }
}

fn secret_strings(auth: &Option<ApiAuth>, creds: &BTreeMap<String, Credential>, headers: &[(String, String)]) -> Vec<String> {
    let mut out: Vec<String> = headers.iter().map(|(_, v)| v.clone()).collect();
    let mut add = |c: Option<&Credential>, a: Option<&ApiAuth>| {
        let mut parts: Vec<String> = Vec::new();
        if let Some(c) = c {
            match c {
                Credential::Token(t) | Credential::Key(t) => parts.push(t.clone()),
                Credential::Basic { username, password } => {
                    parts.push(password.clone());
                    parts.push(basic_value(username, password));
                    parts.push(base64::engine::general_purpose::STANDARD.encode(format!("{username}:{password}")));
                }
            }
        }
        if let Some(a) = a {
            match a {
                ApiAuth::Bearer(t) => parts.push(t.clone()),
                ApiAuth::Basic { username, password } => {
                    parts.push(password.clone());
                    parts.push(base64::engine::general_purpose::STANDARD.encode(format!("{username}:{password}")));
                }
                ApiAuth::ApiKey { value, .. } => parts.push(value.clone()),
            }
        }
        out.extend(parts);
    };
    add(None, auth.as_ref());
    for c in creds.values() {
        add(Some(c), None);
    }
    out.retain(|s| s.len() >= 4); // very short values would redact ordinary words
    let encoded: Vec<String> = out.iter().map(|s| enc(s)).filter(|e| !out.contains(e)).collect();
    out.extend(encoded); // query keys travel percent-encoded in URLs (and so in transport errors)
    out
}

impl OpenApiToolset {
    /// Build from a JSON string.
    pub fn from_json_str(spec: &str, opts: OpenApiOptions) -> Result<Self> {
        Self::new(OpenApiDocument::from_json_str(spec)?, opts)
    }

    /// Build from a parsed JSON value.
    pub fn from_value(spec: Value, opts: OpenApiOptions) -> Result<Self> {
        Self::new(OpenApiDocument::from_value(spec)?, opts)
    }

    /// Build from a parsed document.
    pub fn new(doc: OpenApiDocument, opts: OpenApiOptions) -> Result<Self> {
        let ops = doc.operations()?;
        let ids: BTreeSet<&str> = ops.iter().map(|o| o.operation_id.as_str()).collect();
        let both: Vec<&String> = opts.read_only.intersection(&opts.idempotent).collect();
        if !both.is_empty() {
            return Err(ToolsError::Invalid(format!("an operation cannot be both read_only and idempotent: {}", both.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "))));
        }
        let unknown: Vec<&String> = opts.read_only.iter().chain(opts.idempotent.iter()).chain(opts.include.iter().flatten()).chain(opts.exclude.iter()).filter(|n| !ids.contains(n.as_str())).collect();
        if !unknown.is_empty() {
            return Err(ToolsError::Invalid(format!("no operation with operationId {}", unknown.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "))));
        }
        if let ApprovalPolicy::Operations(names) = &opts.approval {
            if let Some(n) = names.iter().find(|n| !ids.contains(n.as_str())) {
                return Err(ToolsError::Invalid(format!("no operation with operationId {n}")));
            }
        }
        let base_url = match (&opts.base_url, doc.servers.first()) {
            (Some(b), _) => b.clone(),
            (None, Some(s)) => s.clone(),
            (None, None) => return Err(ToolsError::Invalid("no base_url given and the spec has no servers".into())),
        };
        let base_url = base_url.trim_end_matches('/').to_string();
        if !(base_url.starts_with("http://") || base_url.starts_with("https://")) || url::Url::parse(&base_url).is_err() {
            return Err(ToolsError::Invalid("base_url must be an absolute http(s) URL (a relative server URL needs an explicit base_url)".into()));
        }
        for (k, v) in &opts.headers {
            check_header(k, v)?;
        }
        let schemes = doc.security_schemes();
        for (name, cred) in &opts.credentials {
            let scheme = schemes.get(name).ok_or_else(|| ToolsError::Invalid(format!("the spec has no security scheme '{name}'")))?;
            let ok = matches!(
                (scheme, cred),
                (SecurityScheme::Bearer, Credential::Token(_)) | (SecurityScheme::Basic, Credential::Basic { .. }) | (SecurityScheme::ApiKey { .. }, Credential::Key(_))
            );
            if !ok {
                return Err(ToolsError::Invalid(format!("credential kind does not match security scheme '{name}'")));
            }
        }
        let default_security = doc.default_security();
        let secrets = secret_strings(&opts.auth, &opts.credentials, &opts.headers);
        let transport: DynTransport = opts.transport.clone().unwrap_or_else(|| Arc::new(PinnedTransport::new(opts.policy.clone(), opts.resolver.clone())));
        let shared = Arc::new(Shared {
            base_url,
            headers: opts.headers.clone(),
            policy: opts.policy.clone(),
            resolver: opts.resolver.clone(),
            transport,
            max_result_chars: opts.max_result_chars,
            max_response_bytes: opts.max_response_bytes,
            timeout: opts.timeout,
            secrets,
        });
        let toolset = opts.toolset.clone().or_else(|| opts.prefix.clone()).unwrap_or_else(|| "openapi".into());
        let mut tools = Vec::new();
        let mut names = BTreeSet::new();
        for op in ops {
            if opts.include.as_ref().is_some_and(|i| !i.contains(&op.operation_id)) || opts.exclude.contains(&op.operation_id) {
                continue;
            }
            if op.method == "OPTIONS" {
                continue; // the transport has no OPTIONS method; such operations get no tool
            }
            let name = tool_name(&op.operation_id, opts.prefix.as_deref());
            if !names.insert(name.clone()) {
                return Err(oa(format!("operation ids collide after sanitising to the tool name '{name}'")));
            }
            let effect = if opts.read_only.contains(&op.operation_id) {
                ToolEffect::Pure
            } else if opts.idempotent.contains(&op.operation_id) {
                ToolEffect::Idempotent
            } else {
                ToolEffect::NonIdempotent
            };
            let requires_approval = op.gated
                || match &opts.approval {
                    ApprovalPolicy::Never => false,
                    ApprovalPolicy::Always => true,
                    ApprovalPolicy::Writes => op.is_write(),
                    ApprovalPolicy::Operations(n) => n.contains(&op.operation_id),
                };
            let auth = match &opts.auth {
                Some(a) => auth_to_applied(a),
                None => select_credentials(op.security.as_ref().unwrap_or(&default_security), &schemes, &opts.credentials),
            };
            let mut tags = vec![format!("toolset:{toolset}"), format!("openapi.method:{}", op.method), format!("origin:openapi:{}:{}", op.method, op.path)];
            if op.idempotent_hint {
                tags.push("openapi.hint:idempotent=true".into());
            }
            tools.push(Arc::new(OpenApiTool { description: op.description.clone(), op, name, effect, requires_approval, tags, auth, shared: shared.clone() }));
        }
        Ok(Self { doc, tools })
    }

    /// The parsed document.
    pub fn document(&self) -> &OpenApiDocument {
        &self.doc
    }

    /// The tools as shared trait objects.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.tools.iter().map(|t| t.clone() as Arc<dyn Tool>).collect()
    }

    /// The concrete tools.
    pub fn operation_tools(&self) -> &[Arc<OpenApiTool>] {
        &self.tools
    }
}

fn select_credentials(alternatives: &[Vec<String>], schemes: &BTreeMap<String, SecurityScheme>, creds: &BTreeMap<String, Credential>) -> Vec<Applied> {
    for alt in alternatives {
        if alt.is_empty() {
            return Vec::new(); // an empty requirement means "no auth needed"
        }
        if !alt.iter().all(|s| creds.contains_key(s) && schemes.contains_key(s)) {
            continue;
        }
        let mut out = Vec::new();
        for name in alt {
            match (&schemes[name], &creds[name]) {
                (SecurityScheme::Bearer, Credential::Token(t)) => out.push(Applied::Header("Authorization".into(), format!("Bearer {t}"))),
                (SecurityScheme::Basic, Credential::Basic { username, password }) => out.push(Applied::Header("Authorization".into(), basic_value(username, password))),
                (SecurityScheme::ApiKey { location, name: key }, Credential::Key(v)) => out.push(apply_key(*location, key, v)),
                _ => {}
            }
        }
        return out;
    }
    Vec::new()
}

fn check_header(name: &str, value: &str) -> Result<()> {
    let ok_name = !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b));
    if !ok_name || value.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Err(ToolsError::Invalid(format!("invalid header '{name}'")));
    }
    if matches!(name.to_ascii_lowercase().as_str(), "host" | "content-length" | "transfer-encoding" | "connection") {
        return Err(ToolsError::Invalid(format!("header '{name}' cannot be set")));
    }
    Ok(())
}

/// One operation as an agent tool.
pub struct OpenApiTool {
    op: OperationSpec,
    name: String,
    description: String,
    effect: ToolEffect,
    requires_approval: bool,
    tags: Vec<String>,
    auth: Vec<Applied>,
    shared: Arc<Shared>,
}

fn scalar(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        Value::Bool(b) => Some(b.to_string()),
        _ => None,
    }
}

fn param_string(v: &Value) -> String {
    scalar(v).unwrap_or_else(|| v.to_string())
}

impl OpenApiTool {
    /// The parsed operation.
    pub fn operation(&self) -> &OperationSpec {
        &self.op
    }

    /// Build the outgoing request (no I/O). Exposed for tests and previews; the returned
    /// request contains credentials.
    pub fn build_request(&self, args: &Value, idempotency_key: Option<&str>) -> std::result::Result<HttpRequest, String> {
        let obj = args.as_object().ok_or("arguments must be a JSON object")?;
        let op = &self.op;
        let mut path = op.path.clone();
        for name in &op.path_params {
            let v = obj.get(name).filter(|v| !v.is_null()).ok_or_else(|| format!("missing required argument '{name}'"))?;
            let s = scalar(v).ok_or_else(|| format!("argument '{name}' must be a string, number or boolean"))?;
            if s.is_empty() || s == "." || s == ".." {
                return Err(format!("argument '{name}' must not be empty, '.' or '..'"));
            }
            path = path.replace(&format!("{{{name}}}"), &enc(&s));
        }
        let mut pairs: Vec<(String, String)> = Vec::new();
        for name in &op.query_params {
            match obj.get(name) {
                None | Some(Value::Null) => {}
                Some(Value::Array(items)) => pairs.extend(items.iter().map(|i| (name.clone(), param_string(i)))),
                Some(v) => pairs.push((name.clone(), param_string(v))),
            }
        }
        let mut headers: Vec<(String, String)> = self.shared.headers.clone();
        for a in &self.auth {
            match a {
                Applied::Header(k, v) => headers.push((k.clone(), v.clone())),
                Applied::Query(k, v) => pairs.push((k.clone(), v.clone())),
            }
        }
        for name in &op.header_params {
            let Some(v) = obj.get(name).filter(|v| !v.is_null()) else { continue };
            if headers.iter().any(|(k, _)| k.eq_ignore_ascii_case(name)) {
                continue; // operator headers and credentials always win
            }
            let value = param_string(v);
            check_header(name, &value).map_err(|_| format!("argument '{name}' is not a valid header value"))?;
            headers.push((name.clone(), value));
        }
        let mut url = format!("{}{}", self.shared.base_url, path);
        if !pairs.is_empty() {
            url.push('?');
            url.push_str(&pairs.iter().map(|(k, v)| format!("{}={}", enc(k), enc(v))).collect::<Vec<_>>().join("&"));
        }
        let body = if op.body_schema.is_some() {
            match obj.get("body").filter(|v| !v.is_null()) {
                Some(b) => Some(b.clone()),
                None => {
                    // models often flatten the body fields next to the parameters
                    let flat: Map<String, Value> = obj
                        .iter()
                        .filter(|(k, _)| {
                            !op.path_params.contains(k) && !op.query_params.contains(k) && !op.header_params.contains(k) && !matches!(k.as_str(), "body" | "idempotency_key" | "retries")
                        })
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    (!flat.is_empty()).then_some(Value::Object(flat))
                }
            }
        } else {
            None
        };
        if body.is_none() && op.input_schema["required"].as_array().is_some_and(|r| r.iter().any(|x| x == "body")) {
            return Err("missing required argument 'body'".into());
        }
        if op.is_write() {
            let key = obj.get("idempotency_key").and_then(Value::as_str).or(idempotency_key);
            if let Some(k) = key {
                check_header("Idempotency-Key", k).map_err(|_| "invalid idempotency_key".to_string())?;
                if !headers.iter().any(|(h, _)| h.eq_ignore_ascii_case("idempotency-key")) {
                    headers.push(("Idempotency-Key".into(), k.to_string()));
                }
            }
        }
        let method = match op.method.as_str() {
            "GET" => Method::Get,
            "POST" => Method::Post,
            "PUT" => Method::Put,
            "DELETE" => Method::Delete,
            "PATCH" => Method::Patch,
            "HEAD" => Method::Head,
            other => return Err(format!("method {other} is not supported by the transport")),
        };
        let mut req = HttpRequest::new(method, url).timeout(self.shared.timeout);
        if !headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("accept")) {
            req = req.header("Accept", "application/json");
        }
        for (k, v) in headers {
            req = req.header(k, v);
        }
        if let Some(b) = body {
            req = req.json(&b);
        }
        Ok(req)
    }

    fn truncate(&self, text: String) -> String {
        match self.shared.max_result_chars {
            Some(limit) if text.chars().count() > limit => {
                let total = text.chars().count();
                let mut cut: String = text.chars().take(limit).collect();
                cut.push_str(&format!("\n[truncated: {} more characters not shown]", total - limit));
                cut
            }
            _ => text,
        }
    }

    fn scrub(&self, s: &str) -> String {
        let secrets: Vec<&str> = self.shared.secrets.iter().map(String::as_str).collect();
        safe_error_snippet(s, &secrets)
    }
}

#[async_trait]
impl Tool for OpenApiTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(self.name.clone(), self.description.clone(), self.op.input_schema.clone())
    }
    fn effect(&self) -> ToolEffect {
        self.effect
    }
    fn requires_approval(&self) -> bool {
        self.requires_approval
    }
    fn tags(&self) -> Vec<String> {
        self.tags.clone()
    }

    async fn call(&self, arguments: Value, ctx: &ToolContext) -> nexura_core::Result<ToolOutput> {
        let idem = ctx.exec.metadata.get("idempotency_key").and_then(Value::as_str).map(str::to_string);
        let req = match self.build_request(&arguments, idem.as_deref()) {
            Ok(r) => r,
            Err(m) => return Err(NexuraError::ToolValidation { tool: self.name.clone(), message: m }),
        };
        if let Err(e) = self.shared.policy.check_url(&req.url, self.shared.resolver.as_ref()).await {
            return Ok(ToolOutput::error(format!("Blocked by policy: {}", self.scrub(&e.to_string()))));
        }
        let resp = match self.shared.transport.send(req).await {
            Ok(r) => r,
            Err(e) => return Ok(ToolOutput::error(format!("Request failed: {}", self.scrub(&e.to_string())))),
        };
        let status = resp.status;
        let content_type = resp.header("content-type").unwrap_or("").to_ascii_lowercase();
        let mut buf: Vec<u8> = Vec::new();
        let mut body = resp.body;
        while let Some(chunk) = body.next().await {
            match chunk {
                Ok(c) => {
                    buf.extend_from_slice(&c);
                    if buf.len() > self.shared.max_response_bytes {
                        return Ok(ToolOutput::error(format!("HTTP response exceeds the configured limit of {} bytes.", self.shared.max_response_bytes)));
                    }
                }
                Err(e) => return Ok(ToolOutput::error(format!("Request failed: {}", self.scrub(&e.to_string())))),
            }
        }
        let text = String::from_utf8_lossy(&buf).into_owned();
        let body_value = if content_type.contains("json") { serde_json::from_str::<Value>(&text).unwrap_or(Value::String(text)) } else { Value::String(text) };
        let value = json!({"status_code": status, "body": body_value});
        let content = self.truncate(serde_json::to_string(&value).map_err(|e| NexuraError::Serialization(e.to_string()))?);
        Ok(ToolOutput { content, value: Some(value), is_error: false })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::netpolicy::StaticResolver;
    use nexura_core::http::{MockResponse, MockTransport};

    pub(crate) fn petstore() -> Value {
        json!({
          "openapi": "3.0.3",
          "info": {"title": "Pet Store", "version": "1"},
          "servers": [{"url": "https://{env}.petstore.example/v1/", "variables": {"env": {"default": "api"}}}],
          "components": {
            "securitySchemes": {
              "bearerAuth": {"type": "http", "scheme": "bearer"},
              "basicAuth": {"type": "http", "scheme": "basic"},
              "keyAuth": {"type": "apiKey", "in": "query", "name": "api_key"},
              "headerKey": {"type": "apiKey", "in": "header", "name": "X-Api-Key"}
            },
            "parameters": {"Limit": {"name": "limit", "in": "query", "description": "page size", "schema": {"type": "integer", "maximum": 100}}},
            "requestBodies": {"NewPet": {"required": true, "content": {"application/json": {"schema": {"$ref": "#/components/schemas/NewPet"}}}}},
            "schemas": {
              "NewPet": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}, "tag": {"type": "string"}, "owner": {"$ref": "#/components/schemas/Owner"}}},
              "Owner": {"type": "object", "properties": {"name": {"type": "string"}, "pets": {"type": "array", "items": {"$ref": "#/components/schemas/NewPet"}}}},
              "Pet": {"allOf": [{"$ref": "#/components/schemas/NewPet"}, {"type": "object", "properties": {"id": {"type": "integer"}}}]},
              "Node": {"type": "object", "properties": {"next": {"$ref": "#/components/schemas/Node"}}}
            }
          },
          "security": [{"bearerAuth": []}],
          "paths": {
            "/pets": {
              "parameters": [{"name": "X-Trace", "in": "header", "schema": {"type": "string"}}],
              "get": {
                "operationId": "listPets", "summary": "List pets",
                "parameters": [{"$ref": "#/components/parameters/Limit"}, {"name": "tags", "in": "query", "schema": {"type": "array", "items": {"type": "string"}}}, {"name": "Authorization", "in": "header", "schema": {"type": "string"}}],
                "responses": {"200": {"description": "ok", "content": {"application/json": {"schema": {"type": "array", "items": {"$ref": "#/components/schemas/Pet"}}}}}}
              },
              "post": {"operationId": "createPet", "summary": "Create a pet", "description": "Adds a pet to the store.", "requestBody": {"$ref": "#/components/requestBodies/NewPet"}, "responses": {"201": {"description": "created"}}}
            },
            "/pets/{petId}": {
              "parameters": [{"name": "petId", "in": "path", "required": true, "schema": {"type": "string"}}],
              "get": {"operationId": "getPet", "security": [{"keyAuth": []}, {"bearerAuth": []}]},
              "delete": {"operationId": "deletePet", "security": []},
              "put": {"operationId": "replacePet", "requestBody": {"content": {"application/json": {"schema": {"type": "object", "properties": {"name": {"type": "string"}}}}}}}
            },
            "/health": {"get": {"summary": "Health"}},
            "/admin/reset": {"post": {"operationId": "resetAll", "x-gated": true}},
            "/nodes": {"post": {"operationId": "makeNode", "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Node"}}}}}}
          }
        })
    }

    pub(crate) fn opts(mock: &MockTransport) -> OpenApiOptions {
        OpenApiOptions {
            resolver: Arc::new(StaticResolver::new().with("api.petstore.example", &["93.184.216.34"]).with("internal.example", &["10.0.0.4"])),
            transport: Some(mock.clone().arc()),
            ..Default::default()
        }
    }

    fn toolset(mock: &MockTransport, f: impl FnOnce(&mut OpenApiOptions)) -> OpenApiToolset {
        let mut o = opts(mock);
        f(&mut o);
        OpenApiToolset::from_value(petstore(), o).unwrap()
    }

    fn find(ts: &OpenApiToolset, name: &str) -> Arc<dyn Tool> {
        ts.tools().into_iter().find(|t| t.name() == name).unwrap_or_else(|| panic!("no tool {name}"))
    }

    #[test]
    fn specs_and_schemas() {
        let mock = MockTransport::new();
        let ts = toolset(&mock, |_| {});
        let names: Vec<String> = ts.tools().iter().map(|t| t.name()).collect();
        assert_eq!(names, ["listPets", "createPet", "getPet", "replacePet", "deletePet", "get_health", "resetAll", "makeNode"]);
        let list = find(&ts, "listPets").spec();
        assert_eq!(list.description, "List pets");
        let p = &list.parameters;
        assert_eq!(p["type"], "object");
        assert_eq!(p["properties"]["limit"], json!({"type": "integer", "maximum": 100, "description": "page size"}));
        assert_eq!(p["properties"]["tags"]["type"], "array");
        assert!(p["properties"].get("Authorization").is_none(), "reserved header params are dropped");
        assert_eq!(p["properties"]["X-Trace"]["type"], "string", "path-level params inherited");
        assert_eq!(p["required"], json!([]));
        let create = find(&ts, "createPet").spec();
        assert_eq!(create.description, "Adds a pet to the store.");
        let body = &create.parameters["properties"]["body"];
        assert_eq!(body["required"], json!(["name"]));
        assert_eq!(body["properties"]["owner"]["properties"]["name"]["type"], "string");
        assert_eq!(body["properties"]["owner"]["properties"]["pets"]["items"], json!({}), "cycle stops with a permissive schema");
        assert_eq!(create.parameters["required"], json!(["body"]));
        assert_eq!(find(&ts, "getPet").spec().parameters["required"], json!(["petId"]));
        let node = &find(&ts, "makeNode").spec().parameters["properties"]["body"];
        assert_eq!(node["properties"]["next"], json!({}));
        let op = ts.operation_tools()[0].operation();
        assert_eq!(op.output_schema["properties"]["body"]["type"], "array");
        assert_eq!(op.output_schema["properties"]["body"]["items"]["allOf"][0]["required"], json!(["name"]));
    }

    #[test]
    fn effects_approval_tags() {
        let mock = MockTransport::new();
        let ts = toolset(&mock, |o| {
            o.read_only.insert("listPets".into());
            o.idempotent.insert("replacePet".into());
            o.prefix = Some("pets".into());
        });
        let list = find(&ts, "pets_listPets");
        assert_eq!(list.effect(), ToolEffect::Pure);
        assert!(!list.requires_approval());
        assert!(!list.side_effecting());
        let get = find(&ts, "pets_getPet");
        assert_eq!(get.effect(), ToolEffect::NonIdempotent, "the spec's method never changes the class");
        assert!(!get.requires_approval());
        assert!(find(&ts, "pets_createPet").requires_approval());
        assert!(find(&ts, "pets_deletePet").requires_approval());
        assert!(find(&ts, "pets_replacePet").requires_approval());
        assert_eq!(find(&ts, "pets_replacePet").effect(), ToolEffect::Idempotent);
        let tags = find(&ts, "pets_replacePet").tags();
        assert!(tags.contains(&"toolset:pets".to_string()));
        assert!(tags.contains(&"openapi.method:PUT".to_string()));
        assert!(tags.contains(&"openapi.hint:idempotent=true".to_string()));
        assert!(tags.contains(&"origin:openapi:PUT:/pets/{petId}".to_string()));
        assert!(!find(&ts, "pets_createPet").tags().contains(&"openapi.hint:idempotent=true".to_string()));

        let never = toolset(&mock, |o| o.approval = ApprovalPolicy::Never);
        assert!(!find(&never, "createPet").requires_approval());
        assert!(find(&never, "resetAll").requires_approval(), "x-gated always wins");
        let always = toolset(&mock, |o| o.approval = ApprovalPolicy::Always);
        assert!(find(&always, "listPets").requires_approval());
        let some = toolset(&mock, |o| o.approval = ApprovalPolicy::Operations(["getPet".to_string()].into()));
        assert!(find(&some, "getPet").requires_approval() && !find(&some, "createPet").requires_approval());
    }

    #[test]
    fn include_exclude_and_validation_errors() {
        let mock = MockTransport::new();
        let ts = toolset(&mock, |o| {
            o.include = Some(["listPets".to_string(), "getPet".to_string()].into());
            o.exclude.insert("getPet".into());
        });
        assert_eq!(ts.tools().len(), 1);
        let bad = |f: &dyn Fn(&mut OpenApiOptions)| {
            let mut o = opts(&mock);
            f(&mut o);
            OpenApiToolset::from_value(petstore(), o).err().unwrap().to_string()
        };
        assert!(bad(&|o| {
            o.read_only.insert("nope".into());
        })
        .contains("no operation with operationId nope"));
        assert!(bad(&|o| {
            o.read_only.insert("getPet".into());
            o.idempotent.insert("getPet".into());
        })
        .contains("both read_only and idempotent"));
        assert!(bad(&|o| {
            o.credentials.insert("nope".into(), Credential::Token("t".into()));
        })
        .contains("no security scheme"));
        assert!(bad(&|o| {
            o.credentials.insert("bearerAuth".into(), Credential::Key("k".into()));
        })
        .contains("does not match"));
        assert!(bad(&|o| o.headers.push(("X-A".into(), "a\r\nB: c".into()))).contains("invalid header"));
        assert!(bad(&|o| o.base_url = Some("ftp://x".into())).contains("absolute http(s)"));
    }

    #[test]
    fn parse_errors() {
        let o = || OpenApiOptions::default();
        let dup = json!({"openapi":"3.0.0","paths":{"/a":{"get":{"operationId":"x"}},"/b":{"get":{"operationId":"x"}}}});
        assert!(OpenApiToolset::from_value(dup, o()).err().unwrap().to_string().contains("duplicate operationId 'x'"));
        let ext = json!({"openapi":"3.0.0","servers":[{"url":"https://a.example"}],"paths":{"/a":{"get":{"operationId":"x","parameters":[{"name":"q","in":"query","schema":{"$ref":"https://evil.example/s.json"}}]}}}});
        assert!(OpenApiToolset::from_value(ext, o()).err().unwrap().to_string().contains("external"));
        let ext2 = json!({"openapi":"3.0.0","servers":[{"url":"https://a.example"}],"paths":{"/a":{"get":{"operationId":"x","parameters":[{"name":"q","in":"query","schema":{"$ref":"other.json#/x"}}]}}}});
        assert!(OpenApiToolset::from_value(ext2, o()).is_err());
        let missing = json!({"openapi":"3.0.0","servers":[{"url":"https://a.example"}],"paths":{"/a":{"get":{"operationId":"x","parameters":[{"name":"q","in":"query","schema":{"$ref":"#/components/schemas/Nope"}}]}}}});
        assert!(OpenApiToolset::from_value(missing, o()).err().unwrap().to_string().contains("could not resolve"));
        assert!(OpenApiDocument::from_json_str("openapi: 3.0.0\ninfo: {}").err().unwrap().to_string().contains("YAML"));
        assert!(OpenApiDocument::from_json_str("{bad json").is_err());
        assert!(OpenApiDocument::from_value(json!({"swagger":"2.0"})).is_err());
        assert!(OpenApiDocument::from_value(json!({"openapi":"4.0.0"})).is_err());
        let no_server = json!({"openapi":"3.0.0","paths":{}});
        assert!(OpenApiToolset::from_value(no_server, o()).err().unwrap().to_string().contains("base_url"));
        let rel = json!({"openapi":"3.0.0","servers":[{"url":"/v1"}],"paths":{}});
        assert!(OpenApiToolset::from_value(rel, o()).is_err());
        let placeholder = json!({"openapi":"3.0.0","servers":[{"url":"https://a.example"}],"paths":{"/a/{id}":{"get":{"operationId":"x"}}}});
        assert!(OpenApiToolset::from_value(placeholder, o()).err().unwrap().to_string().contains("no path parameter"));
        let collide = json!({"openapi":"3.0.0","servers":[{"url":"https://a.example"}],"paths":{"/a":{"get":{"operationId":"a.b"}},"/b":{"get":{"operationId":"a b"}}}});
        assert!(OpenApiToolset::from_value(collide, o()).err().unwrap().to_string().contains("collide"));
        // a reference bomb: each level references the previous one twice
        let mut schemas = Map::new();
        schemas.insert("L0".into(), json!({"type": "string"}));
        for i in 1..40 {
            schemas.insert(format!("L{i}"), json!({"type": "array", "items": {"anyOf": [{"$ref": format!("#/components/schemas/L{}", i - 1)}, {"$ref": format!("#/components/schemas/L{}", i - 1)}]}}));
        }
        let bomb = json!({"openapi":"3.0.0","servers":[{"url":"https://a.example"}],"components":{"schemas":schemas},"paths":{"/a":{"post":{"operationId":"x","requestBody":{"content":{"application/json":{"schema":{"$ref":"#/components/schemas/L39"}}}}}}}});
        assert!(OpenApiToolset::from_value(bomb, o()).err().unwrap().to_string().contains("beyond the supported size"));
    }

    #[test]
    fn tool_names_are_model_safe() {
        assert_eq!(tool_name("get /pets/{id}", None), "get__pets__id");
        assert_eq!(tool_name("a.b", Some("my api")), "my_api_a_b");
        assert_eq!(tool_name("!!!", None), "tool");
        assert_eq!(tool_name(&"x".repeat(100), None).len(), 64);
    }

    #[tokio::test]
    async fn get_request_path_query_header_and_bearer() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!([{"id": 1, "name": "Rex"}])));
        let ts = toolset(&mock, |o| {
            o.credentials.insert("bearerAuth".into(), Credential::Token("tok-SECRET-123".into()));
            o.headers.push(("X-Org".into(), "acme".into()));
        });
        let out = find(&ts, "listPets").call(json!({"limit": 5, "tags": ["a b", "c&d"], "X-Trace": "t1", "Authorization": "Bearer attacker"}), &ToolContext::default()).await.unwrap();
        assert!(!out.is_error, "{}", out.content);
        assert_eq!(out.content, r#"{"status_code":200,"body":[{"id":1,"name":"Rex"}]}"#);
        let req = mock.last_request().unwrap();
        assert_eq!(req.method, Method::Get);
        assert_eq!(req.url, "https://api.petstore.example/v1/pets?limit=5&tags=a%20b&tags=c%26d");
        assert_eq!(req.header_value("authorization"), Some("Bearer tok-SECRET-123"));
        assert_eq!(req.header_value("x-org"), Some("acme"));
        assert_eq!(req.header_value("x-trace"), Some("t1"));
        assert_eq!(req.header_value("accept"), Some("application/json"));
        assert!(req.body.is_none());
        assert_eq!(req.timeout, Some(Duration::from_secs(30)));
    }

    #[tokio::test]
    async fn path_params_are_encoded_and_alternative_security_selected() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"ok": true})));
        mock.push(MockResponse::json(200, json!({"ok": true})));
        let ts = toolset(&mock, |o| {
            o.credentials.insert("keyAuth".into(), Credential::Key("k&1".into()));
            o.credentials.insert("bearerAuth".into(), Credential::Token("btok1234".into()));
        });
        find(&ts, "getPet").call(json!({"petId": "../a b/é"}), &ToolContext::default()).await.unwrap();
        let req = mock.last_request().unwrap();
        assert_eq!(req.url, "https://api.petstore.example/v1/pets/..%2Fa%20b%2F%C3%A9?api_key=k%261");
        assert_eq!(req.header_value("authorization"), None, "first satisfiable alternative only");
        // numeric path parameter
        find(&ts, "getPet").call(json!({"petId": 42}), &ToolContext::default()).await.unwrap();
        assert!(mock.last_request().unwrap().url.contains("/pets/42?"));
        // missing path parameter
        let e = find(&ts, "getPet").call(json!({}), &ToolContext::default()).await.unwrap_err();
        assert!(e.to_string().contains("missing required argument 'petId'"));
        let e = find(&ts, "getPet").call(json!({"petId": {"a": 1}}), &ToolContext::default()).await.unwrap_err();
        assert!(e.to_string().contains("petId"));
    }

    #[tokio::test]
    async fn basic_apikey_and_empty_security() {
        let mock = MockTransport::new();
        mock.route_always(Method::Get, "petstore", MockResponse::json(200, json!({})));
        mock.route_always(Method::Delete, "petstore", MockResponse::json(204, json!(null)));
        let ts = toolset(&mock, |o| {
            o.auth = Some(ApiAuth::Basic { username: "alice".into(), password: "s3cret!".into() });
        });
        find(&ts, "getPet").call(json!({"petId": "1"}), &ToolContext::default()).await.unwrap();
        assert_eq!(mock.last_request().unwrap().header_value("authorization"), Some("Basic YWxpY2U6czNjcmV0IQ=="));

        let ts = toolset(&mock, |o| {
            o.auth = Some(ApiAuth::ApiKey { location: ApiKeyLocation::Header, name: "X-Api-Key".into(), value: "abc123".into() });
        });
        find(&ts, "listPets").call(json!({}), &ToolContext::default()).await.unwrap();
        let req = mock.last_request().unwrap();
        assert_eq!(req.header_value("x-api-key"), Some("abc123"));
        assert_eq!(req.url, "https://api.petstore.example/v1/pets");

        // cookie key + scheme with `security: []` gets no credentials
        let ts = toolset(&mock, |o| {
            o.credentials.insert("bearerAuth".into(), Credential::Token("btok1234".into()));
        });
        find(&ts, "deletePet").call(json!({"petId": "7"}), &ToolContext::default()).await.unwrap();
        let req = mock.last_request().unwrap();
        assert_eq!(req.method, Method::Delete);
        assert_eq!(req.header_value("authorization"), None);
        let ts = toolset(&mock, |o| {
            o.auth = Some(ApiAuth::ApiKey { location: ApiKeyLocation::Cookie, name: "sid".into(), value: "cookieval".into() });
        });
        find(&ts, "listPets").call(json!({}), &ToolContext::default()).await.unwrap();
        assert_eq!(mock.last_request().unwrap().header_value("cookie"), Some("sid=cookieval"));
        // credentials never appear in the model-visible spec
        let spec = serde_json::to_string(&find(&ts, "listPets").spec()).unwrap();
        assert!(!spec.contains("cookieval") && !spec.contains("sid"));
    }

    #[tokio::test]
    async fn post_body_headers_and_idempotency_key() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(201, json!({"id": 9})));
        mock.push(MockResponse::json(201, json!({"id": 10})));
        let ts = toolset(&mock, |_| {});
        let tool = find(&ts, "createPet");
        let mut ctx = ToolContext::default();
        ctx.exec.metadata.insert("idempotency_key".into(), json!("nx-abc"));
        let out = tool.call(json!({"body": {"name": "Rex", "tag": "dog"}}), &ctx).await.unwrap();
        assert_eq!(out.value.unwrap(), json!({"status_code": 201, "body": {"id": 9}}));
        let req = mock.last_request().unwrap();
        assert_eq!(req.method, Method::Post);
        assert_eq!(req.url, "https://api.petstore.example/v1/pets");
        assert_eq!(req.json_body().unwrap(), json!({"name": "Rex", "tag": "dog"}));
        assert_eq!(req.header_value("content-type"), Some("application/json"));
        assert_eq!(req.header_value("idempotency-key"), Some("nx-abc"));
        // flattened body fields + explicit argument key; internal keys are not forwarded
        tool.call(json!({"name": "Fido", "idempotency_key": "explicit-1", "retries": 3}), &ToolContext::default()).await.unwrap();
        let req = mock.last_request().unwrap();
        assert_eq!(req.json_body().unwrap(), json!({"name": "Fido"}));
        assert_eq!(req.header_value("idempotency-key"), Some("explicit-1"));
        // missing required body
        let e = tool.call(json!({}), &ToolContext::default()).await.unwrap_err();
        assert!(e.to_string().contains("'body'"));
        assert_eq!(mock.requests().len(), 2);
    }

    #[tokio::test]
    async fn response_handling_truncation_and_errors() {
        let mock = MockTransport::new();
        mock.push(MockResponse::json(404, json!({"error": "nope"})));
        mock.push(MockResponse::text(200, "plain text body").with_header("content-type", "text/plain"));
        mock.push(MockResponse::text(200, "{not json").with_header("content-type", "application/json"));
        mock.push(MockResponse::text(200, "z".repeat(100)).with_header("content-type", "text/plain"));
        mock.push(MockResponse::text(200, "z".repeat(100)).with_header("content-type", "text/plain"));
        let ts = toolset(&mock, |o| {
            o.max_result_chars = Some(60);
            o.max_response_bytes = 99;
        });
        let t = find(&ts, "listPets");
        let c = ToolContext::default();
        let out = t.call(json!({}), &c).await.unwrap();
        assert_eq!(out.value.unwrap(), json!({"status_code": 404, "body": {"error": "nope"}}));
        assert_eq!(t.call(json!({}), &c).await.unwrap().value.unwrap()["body"], "plain text body");
        assert_eq!(t.call(json!({}), &c).await.unwrap().value.unwrap()["body"], "{not json");
        // 100 bytes > 99 byte cap
        let out = t.call(json!({}), &c).await.unwrap();
        assert!(out.is_error && out.content.contains("exceeds the configured limit"));

        let mock = MockTransport::new();
        mock.push(MockResponse::text(200, "z".repeat(100)).with_header("content-type", "text/plain"));
        let ts = toolset(&mock, |o| o.max_result_chars = Some(60));
        let out = find(&ts, "listPets").call(json!({}), &c).await.unwrap();
        assert!(out.content.contains("[truncated: "), "{}", out.content);
        assert!(out.content.chars().count() < 120);
        assert_eq!(out.value.unwrap()["body"].as_str().unwrap().len(), 100, "structured value is complete");
    }

    #[tokio::test]
    async fn policy_blocks_before_sending_and_secrets_stay_out_of_errors() {
        let mock = MockTransport::new();
        let ts = OpenApiToolset::from_value(petstore(), OpenApiOptions { base_url: Some("https://internal.example/v1".into()), ..opts(&mock) }).unwrap();
        let out = find(&ts, "listPets").call(json!({}), &ToolContext::default()).await.unwrap();
        assert!(out.is_error && out.content.contains("Blocked by policy"), "{}", out.content);
        assert!(mock.requests().is_empty());
        for base in ["http://169.254.169.254/v1", "http://127.0.0.1:9/v1", "http://[::1]/v1"] {
            let ts = OpenApiToolset::from_value(petstore(), OpenApiOptions { base_url: Some(base.into()), ..opts(&mock) }).unwrap();
            assert!(find(&ts, "listPets").call(json!({}), &ToolContext::default()).await.unwrap().is_error, "{base}");
        }
        assert!(mock.requests().is_empty());
        // operator allow-list for one private host
        let mut o = opts(&mock);
        o.base_url = Some("https://internal.example/v1".into());
        o.policy.allowed_hosts.push("internal.example".into());
        mock.push(MockResponse::json(200, json!({})));
        let ts = OpenApiToolset::from_value(petstore(), o).unwrap();
        assert!(!find(&ts, "listPets").call(json!({}), &ToolContext::default()).await.unwrap().is_error);

        // a transport failure that echoes the credential is scrubbed
        struct Leaky;
        #[async_trait]
        impl nexura_core::http::HttpTransport for Leaky {
            async fn send(&self, r: HttpRequest) -> nexura_core::Result<nexura_core::http::HttpResponse> {
                Err(NexuraError::Http(format!("connect failed for {}", r.url)))
            }
        }
        let mut o = opts(&mock);
        o.transport = Some(Arc::new(Leaky));
        o.auth = Some(ApiAuth::ApiKey { location: ApiKeyLocation::Query, name: "api_key".into(), value: "SUPERSECRETKEY".into() });
        let ts = OpenApiToolset::from_value(petstore(), o).unwrap();
        let out = find(&ts, "listPets").call(json!({}), &ToolContext::default()).await.unwrap();
        assert!(out.is_error);
        assert!(!out.content.contains("SUPERSECRETKEY"), "{}", out.content);
        assert!(out.content.contains("[redacted]"));
        // a key with characters that are percent-encoded in the URL is scrubbed in both forms
        let mut o = opts(&mock);
        o.transport = Some(Arc::new(Leaky));
        o.auth = Some(ApiAuth::ApiKey { location: ApiKeyLocation::Query, name: "api_key".into(), value: "ab+cd/ef==".into() });
        let ts = OpenApiToolset::from_value(petstore(), o).unwrap();
        let out = find(&ts, "listPets").call(json!({}), &ToolContext::default()).await.unwrap();
        assert!(out.is_error);
        assert!(!out.content.contains("ab%2Bcd") && !out.content.contains("ab+cd") && !out.content.contains("%2Fef"), "{}", out.content);
        assert!(!format!("{:?}", OpenApiOptions { auth: Some(ApiAuth::Bearer("SUPERSECRETKEY".into())), ..Default::default() }.auth).contains("SUPERSECRETKEY"));
    }

    #[tokio::test]
    async fn dot_segments_options_and_large_specs() {
        let mock = MockTransport::new();
        let ts = toolset(&mock, |_| {});
        for bad in [".", ".."] {
            let e = find(&ts, "getPet").call(json!({"petId": bad}), &ToolContext::default()).await.unwrap_err();
            assert!(e.to_string().contains("petId"), "{e}");
        }
        assert!(mock.requests().is_empty());
        // OPTIONS operations are parsed but get no tool
        let spec = json!({"openapi":"3.0.0","servers":[{"url":"https://api.petstore.example"}],"paths":{"/a":{"options":{"operationId":"opts"},"get":{"operationId":"getA"}}}});
        let doc = OpenApiDocument::from_value(spec.clone()).unwrap();
        assert_eq!(doc.operations().unwrap().len(), 2);
        let ts = OpenApiToolset::from_value(spec, opts(&mock)).unwrap();
        assert_eq!(ts.tools().iter().map(|t| t.name()).collect::<Vec<_>>(), ["getA"]);
        // the reference budget is per operation: many operations sharing a schema are fine
        let mut paths = Map::new();
        for i in 0..400 {
            paths.insert(
                format!("/p{i}"),
                json!({"post": {"operationId": format!("op{i}"), "requestBody": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Big"}}}}}}),
            );
        }
        let big_props: Map<String, Value> = (0..200).map(|i| (format!("f{i}"), json!({"type": "string"}))).collect();
        let spec = json!({"openapi":"3.0.0","servers":[{"url":"https://api.petstore.example"}],"components":{"schemas":{"Big":{"type":"object","properties":big_props}}},"paths":paths});
        assert_eq!(OpenApiToolset::from_value(spec, opts(&mock)).unwrap().tools().len(), 400);
    }

    #[test]
    fn server_variables_and_trailing_slash() {
        let doc = OpenApiDocument::from_value(petstore()).unwrap();
        assert_eq!(doc.servers, ["https://api.petstore.example/v1/"]);
        assert_eq!(doc.title, "Pet Store");
        let schemes = doc.security_schemes();
        assert_eq!(schemes["bearerAuth"], SecurityScheme::Bearer);
        assert_eq!(schemes["keyAuth"], SecurityScheme::ApiKey { location: ApiKeyLocation::Query, name: "api_key".into() });
    }
}
