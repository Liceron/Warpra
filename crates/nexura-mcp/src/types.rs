//! MCP message types and protocol constants.
//!
//! Shapes follow <https://modelcontextprotocol.io/specification/2025-06-18/schema> and the
//! 2026-07-28 revision's per-request `_meta` envelope.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Stateless revisions (no `initialize`; every request carries `_meta`).
pub const MODERN_PROTOCOL_VERSIONS: [&str; 1] = ["2026-07-28"];
/// Revisions that open with the `initialize` handshake, newest first.
pub const HANDSHAKE_PROTOCOL_VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
/// Newest handshake revision.
pub const LATEST_HANDSHAKE_VERSION: &str = "2025-11-25";
/// Newest revision overall.
pub const LATEST_PROTOCOL_VERSION: &str = "2026-07-28";

/// `_meta` key: protocol version of a modern request.
pub const META_PROTOCOL_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
/// `_meta` key: client implementation.
pub const META_CLIENT_INFO: &str = "io.modelcontextprotocol/clientInfo";
/// `_meta` key: client capabilities.
pub const META_CLIENT_CAPABILITIES: &str = "io.modelcontextprotocol/clientCapabilities";
/// `_meta` key: server implementation (in results).
pub const META_SERVER_INFO: &str = "io.modelcontextprotocol/serverInfo";

/// Every revision this crate speaks, newest first.
pub fn supported_versions() -> Vec<String> {
    MODERN_PROTOCOL_VERSIONS.iter().chain(HANDSHAKE_PROTOCOL_VERSIONS.iter()).map(|s| s.to_string()).collect()
}

/// True for stateless revisions.
pub fn is_modern_version(v: &str) -> bool {
    MODERN_PROTOCOL_VERSIONS.contains(&v)
}

/// True for `initialize`-handshake revisions.
pub fn is_handshake_version(v: &str) -> bool {
    HANDSHAKE_PROTOCOL_VERSIONS.contains(&v)
}

/// Methods whose results carry `ttlMs` / `cacheScope` under 2026-07-28.
pub const CACHEABLE_METHODS: [&str; 6] =
    ["server/discover", "tools/list", "prompts/list", "resources/list", "resources/templates/list", "resources/read"];
/// Methods that may answer `input_required` (multi round-trip requests).
pub const MRTR_METHODS: [&str; 3] = ["tools/call", "resources/read", "prompts/get"];

/// Name and version of a client or server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Implementation {
    /// Programmatic name.
    pub name: String,
    /// Version string.
    #[serde(default = "default_impl_version")]
    pub version: String,
    /// Human-readable title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

fn default_impl_version() -> String {
    "1.0.0".into()
}

impl Implementation {
    /// New implementation record.
    pub fn new(name: impl Into<String>, version: impl Into<String>) -> Self {
        Self { name: name.into(), version: version.into(), title: None }
    }
}

/// Capabilities a client declares.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClientCapabilities {
    /// `roots` capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roots: Option<Value>,
    /// `sampling` capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<Value>,
    /// `elicitation` capability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elicitation: Option<Value>,
    /// Experimental features.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experimental: Option<Value>,
}

/// Capabilities a server declares. Each member is the capability object (e.g. `{"listChanged":true}`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ServerCapabilities {
    /// Tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    /// Resources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resources: Option<Value>,
    /// Prompts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompts: Option<Value>,
    /// Logging.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logging: Option<Value>,
    /// Argument completions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completions: Option<Value>,
    /// Extensions (2026-07-28).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extensions: Option<Value>,
}

/// Result of `initialize`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InitializeResult {
    /// Negotiated revision.
    pub protocol_version: String,
    /// Server capabilities.
    #[serde(default)]
    pub capabilities: ServerCapabilities,
    /// Server identity.
    pub server_info: Implementation,
    /// Usage hints for the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
}

/// What the client learned about the server during negotiation.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerInfo {
    /// Era-specific negotiated revision.
    pub protocol_version: String,
    /// Revisions the server advertised (modern discovery only).
    pub supported_versions: Vec<String>,
    /// Declared capabilities.
    pub capabilities: ServerCapabilities,
    /// Server name/version when reported.
    pub implementation: Option<Implementation>,
    /// Instructions text when reported.
    pub instructions: Option<String>,
}

/// Content annotations (audience, priority, ...), passed through untouched.
pub type Annotations = Value;

/// Text or binary contents of a resource.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResourceContents {
    /// Resource URI.
    pub uri: String,
    /// MIME type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    /// Text body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Base64 body for binary resources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blob: Option<String>,
}

impl ResourceContents {
    /// Text contents.
    pub fn text(uri: impl Into<String>, mime_type: impl Into<String>, text: impl Into<String>) -> Self {
        Self { uri: uri.into(), mime_type: Some(mime_type.into()), text: Some(text.into()), blob: None }
    }

    /// Binary contents (`blob` already base64).
    pub fn blob(uri: impl Into<String>, mime_type: impl Into<String>, blob: impl Into<String>) -> Self {
        Self { uri: uri.into(), mime_type: Some(mime_type.into()), text: None, blob: Some(blob.into()) }
    }
}

/// One block of tool/prompt/sampling content.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    /// Plain text.
    Text {
        /// The text.
        text: String,
        /// Optional annotations.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        annotations: Option<Annotations>,
    },
    /// Base64 image.
    Image {
        /// Base64 data.
        data: String,
        /// MIME type.
        #[serde(rename = "mimeType")]
        mime_type: String,
        /// Optional annotations.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        annotations: Option<Annotations>,
    },
    /// Base64 audio.
    Audio {
        /// Base64 data.
        data: String,
        /// MIME type.
        #[serde(rename = "mimeType")]
        mime_type: String,
        /// Optional annotations.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        annotations: Option<Annotations>,
    },
    /// Link to a resource the client may fetch.
    ResourceLink {
        /// Resource URI.
        uri: String,
        /// Name.
        name: String,
        /// Title.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        /// Description.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        description: Option<String>,
        /// MIME type.
        #[serde(default, rename = "mimeType", skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        /// Optional annotations.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        annotations: Option<Annotations>,
    },
    /// Embedded resource.
    Resource {
        /// The embedded contents.
        resource: ResourceContents,
        /// Optional annotations.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        annotations: Option<Annotations>,
    },
    /// A block type this crate does not know (the data is dropped).
    #[serde(other)]
    Unknown,
}

impl ContentBlock {
    /// Text block without annotations.
    pub fn text(text: impl Into<String>) -> Self {
        ContentBlock::Text { text: text.into(), annotations: None }
    }

    /// The text when this is a text block.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            ContentBlock::Text { text, .. } => Some(text),
            _ => None,
        }
    }
}

/// A tool as listed by a server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolDefinition {
    /// Unique name.
    pub name: String,
    /// Human-readable title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Description.
    #[serde(default)]
    pub description: String,
    /// JSON Schema of the arguments.
    #[serde(default = "object_schema")]
    pub input_schema: Value,
    /// JSON Schema of `structuredContent`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_schema: Option<Value>,
    /// Behaviour hints. Untrusted unless the server is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Value>,
}

/// `{"type":"object"}`.
pub fn object_schema() -> Value {
    json!({"type": "object"})
}

/// Result of `tools/call`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CallToolResult {
    /// Unstructured content.
    #[serde(default)]
    pub content: Vec<ContentBlock>,
    /// Structured JSON object result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_content: Option<Value>,
    /// True when the tool itself failed (the model should see it).
    #[serde(default)]
    pub is_error: bool,
}

impl CallToolResult {
    /// Joined text of all text blocks.
    pub fn text(&self) -> String {
        self.content.iter().filter_map(ContentBlock::as_text).collect::<Vec<_>>().join("\n")
    }
}

/// A resource as listed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResourceInfo {
    /// URI.
    pub uri: String,
    /// Name.
    pub name: String,
    /// Title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// MIME type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    /// Size in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
}

impl ResourceInfo {
    /// Minimal resource entry.
    pub fn new(uri: impl Into<String>, name: impl Into<String>) -> Self {
        Self { uri: uri.into(), name: name.into(), title: None, description: None, mime_type: None, size: None }
    }
}

/// An RFC 6570 URI template for parameterized resources.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResourceTemplate {
    /// The template.
    pub uri_template: String,
    /// Name.
    pub name: String,
    /// Title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// MIME type.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
}

/// One argument of a prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptArgument {
    /// Name.
    pub name: String,
    /// Description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Required flag (spec default: false).
    #[serde(default)]
    pub required: bool,
}

/// A prompt template as listed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Prompt {
    /// Name.
    pub name: String,
    /// Title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// Description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Arguments.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<PromptArgument>,
}

/// One message of a rendered prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptMessage {
    /// `"user"` or `"assistant"`.
    pub role: String,
    /// Message content.
    pub content: ContentBlock,
}

/// Result of `prompts/get`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GetPromptResult {
    /// Description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// The messages.
    #[serde(default)]
    pub messages: Vec<PromptMessage>,
}

/// One page of a paginated list.
#[derive(Debug, Clone, PartialEq)]
pub struct Page<T> {
    /// Items on this page.
    pub items: Vec<T>,
    /// Cursor for the next page; `None` on the last page.
    pub next_cursor: Option<String>,
}

/// Log severity (RFC 5424), ascending.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoggingLevel {
    /// Debug.
    Debug,
    /// Info.
    Info,
    /// Notice.
    Notice,
    /// Warning.
    Warning,
    /// Error.
    Error,
    /// Critical.
    Critical,
    /// Alert.
    Alert,
    /// Emergency.
    Emergency,
}

/// Argument being completed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompletionArgument {
    /// Argument name.
    pub name: String,
    /// Partial value typed so far.
    pub value: String,
}

/// Parameters of `completion/complete`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompleteParams {
    /// `{"type":"ref/prompt","name":..}` or `{"type":"ref/resource","uri":..}`.
    #[serde(rename = "ref")]
    pub reference: Value,
    /// The argument.
    pub argument: CompletionArgument,
    /// Already-resolved arguments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<Value>,
}

/// Completion candidates.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Completion {
    /// Up to 100 candidates.
    #[serde(default)]
    pub values: Vec<String>,
    /// Total available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    /// More available than returned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub has_more: Option<bool>,
}

/// One message in a sampling request/result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingMessage {
    /// `"user"` or `"assistant"`.
    pub role: String,
    /// Content (text, image or audio).
    pub content: ContentBlock,
}

/// Parameters of `sampling/createMessage` (server to client).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateMessageParams {
    /// Conversation.
    pub messages: Vec<SamplingMessage>,
    /// Model preferences (hints and priorities).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_preferences: Option<Value>,
    /// System prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Context inclusion request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_context: Option<String>,
    /// Temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Token cap.
    #[serde(default)]
    pub max_tokens: u64,
    /// Stop sequences.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    /// Provider metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

/// Result of `sampling/createMessage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CreateMessageResult {
    /// `"assistant"` normally.
    pub role: String,
    /// The generated content.
    pub content: ContentBlock,
    /// Model that produced it.
    pub model: String,
    /// Why generation stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
}

/// Parameters of `elicitation/create`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ElicitParams {
    /// What to ask the user.
    pub message: String,
    /// Flat JSON schema of the requested object.
    #[serde(default = "object_schema")]
    pub requested_schema: Value,
}

/// The user's decision on an elicitation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ElicitAction {
    /// Submitted the form.
    Accept,
    /// Explicitly refused.
    Decline,
    /// Dismissed.
    Cancel,
}

/// Result of `elicitation/create`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElicitResult {
    /// Decision.
    pub action: ElicitAction,
    /// Submitted values when accepted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
}

/// A filesystem root the client exposes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Root {
    /// `file://` URI.
    pub uri: String,
    /// Display name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// A notification received from the peer.
#[derive(Debug, Clone, PartialEq)]
pub struct Notification {
    /// Method, e.g. `notifications/tools/list_changed`.
    pub method: String,
    /// Params.
    pub params: Option<Value>,
}

/// Progress update (`notifications/progress`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    /// Token from the request's `_meta.progressToken`.
    pub progress_token: Value,
    /// Work done so far (increases).
    pub progress: f64,
    /// Total work when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total: Option<f64>,
    /// Human-readable status.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

/// 2026-07-28 freshness hint recorded from `ttlMs` / `cacheScope`.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheHint {
    /// How long the result is fresh (0 = immediately stale).
    pub ttl_ms: u64,
    /// `"public"` or `"private"`.
    pub scope: String,
    /// When it was received.
    pub received_at: std::time::Instant,
}

/// Group helper for tests and handlers: build a string map from pairs.
pub fn string_map<const N: usize>(pairs: [(&str, &str); N]) -> BTreeMap<String, String> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_blocks_roundtrip_all_kinds() {
        let blocks = json!([
            {"type":"text","text":"hi"},
            {"type":"image","data":"AAA=","mimeType":"image/png"},
            {"type":"audio","data":"AAA=","mimeType":"audio/wav"},
            {"type":"resource_link","uri":"file:///a","name":"a","mimeType":"text/plain"},
            {"type":"resource","resource":{"uri":"file:///a","mimeType":"text/plain","text":"x"}},
            {"type":"hologram","foo":1}
        ]);
        let parsed: Vec<ContentBlock> = serde_json::from_value(blocks.clone()).unwrap();
        assert_eq!(parsed.len(), 6);
        assert!(matches!(parsed[2], ContentBlock::Audio { .. }));
        assert!(matches!(parsed[3], ContentBlock::ResourceLink { .. }));
        assert!(matches!(parsed[5], ContentBlock::Unknown));
        let back = serde_json::to_value(&parsed[..5]).unwrap();
        assert_eq!(back, Value::Array(blocks.as_array().unwrap()[..5].to_vec()));
    }

    #[test]
    fn call_result_camel_case() {
        let r: CallToolResult = serde_json::from_value(json!({
            "content":[{"type":"text","text":"a"},{"type":"text","text":"b"}],
            "structuredContent":{"x":1},
            "isError":true
        }))
        .unwrap();
        assert!(r.is_error);
        assert_eq!(r.text(), "a\nb");
        assert_eq!(serde_json::to_value(&r).unwrap()["structuredContent"], json!({"x":1}));
    }

    #[test]
    fn tool_definition_defaults() {
        let t: ToolDefinition = serde_json::from_value(json!({"name":"t"})).unwrap();
        assert_eq!(t.input_schema, json!({"type":"object"}));
        assert_eq!(t.description, "");
    }

    #[test]
    fn version_helpers() {
        assert!(is_modern_version("2026-07-28"));
        assert!(is_handshake_version("2024-11-05"));
        assert_eq!(supported_versions()[0], LATEST_PROTOCOL_VERSION);
        assert_eq!(supported_versions().len(), 5);
    }

    #[test]
    fn logging_levels_order() {
        assert!(LoggingLevel::Error > LoggingLevel::Info);
        assert_eq!(serde_json::to_value(LoggingLevel::Warning).unwrap(), json!("warning"));
    }
}
