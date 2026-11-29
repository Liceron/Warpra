//! Provider-neutral conversation types.
//!
//! These mirror the Python SDK (`nexura_agents.types`) so that transcripts, sessions and
//! interruptions serialize to the same JSON shapes.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Message author role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

/// A tool call requested by a model.
///
/// `arguments` is always a JSON object once validated. `raw_arguments` keeps the exact string
/// the provider sent (needed for faithful replay and OpenAI wire round-trips).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    #[serde(default = "empty_object")]
    pub arguments: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_arguments: Option<String>,
}

fn empty_object() -> Value {
    Value::Object(Map::new())
}

impl ToolCall {
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self { id: id.into(), name: name.into(), arguments, raw_arguments: None }
    }

    /// The arguments string to send back to OpenAI-style APIs.
    pub fn arguments_string(&self) -> String {
        self.raw_arguments.clone().unwrap_or_else(|| {
            serde_json::to_string(&self.arguments).unwrap_or_else(|_| "{}".to_string())
        })
    }
}

/// Outcome of executing a tool call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub tool_call_id: String,
    pub name: String,
    pub content: String,
    #[serde(default)]
    pub is_error: bool,
}

/// Where attachment bytes live.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AttachmentSource {
    /// Base64-encoded inline data.
    Base64 { data: String },
    /// A remote URL the provider may fetch (e.g. `https://`, `gs://`).
    Url { url: String },
    /// A provider-side file id (OpenAI/Anthropic/Gemini file APIs).
    FileId { file_id: String },
}

/// An image, document or audio clip sent with a user message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Attachment {
    pub mime_type: String,
    pub source: AttachmentSource,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Attachment {
    pub fn kind(&self) -> &'static str {
        if self.mime_type.starts_with("image/") {
            "image"
        } else if self.mime_type.starts_with("audio/") {
            "audio"
        } else if self.mime_type.starts_with("video/") {
            "video"
        } else {
            "document"
        }
    }

    pub fn base64(mime_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self { mime_type: mime_type.into(), source: AttachmentSource::Base64 { data: data.into() }, name: None }
    }

    pub fn url(mime_type: impl Into<String>, url: impl Into<String>) -> Self {
        Self { mime_type: mime_type.into(), source: AttachmentSource::Url { url: url.into() }, name: None }
    }
}

/// A conversation message.
///
/// * `content` is the text (None for pure tool-call assistant messages).
/// * `provider_data` holds opaque provider state that must be sent back to the same provider on
///   later calls (Anthropic thinking blocks with signatures, Gemini thought signatures, OpenAI
///   Responses reasoning items). Other providers ignore it.
/// * `id` is an optional stable message id (used by graph `add_messages` reducers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_data: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// For tool messages: whether the tool failed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_error: bool,
}

impl Message {
    fn base(role: Role, content: Option<String>) -> Self {
        Self {
            role,
            content,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            attachments: Vec::new(),
            provider_data: None,
            id: None,
            is_error: false,
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::base(Role::System, Some(content.into()))
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::base(Role::User, Some(content.into()))
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::base(Role::Assistant, Some(content.into()))
    }

    /// Assistant message requesting tool calls (optionally with text).
    pub fn assistant_tool_calls(content: Option<String>, tool_calls: Vec<ToolCall>) -> Self {
        let mut m = Self::base(Role::Assistant, content);
        m.tool_calls = tool_calls;
        m
    }

    /// Tool result message.
    pub fn tool(result: &ToolResult) -> Self {
        let mut m = Self::base(Role::Tool, Some(result.content.clone()));
        m.tool_call_id = Some(result.tool_call_id.clone());
        m.name = Some(result.name.clone());
        m.is_error = result.is_error;
        m
    }

    pub fn with_attachment(mut self, a: Attachment) -> Self {
        self.attachments.push(a);
        self
    }

    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Text content or empty string.
    pub fn text(&self) -> &str {
        self.content.as_deref().unwrap_or("")
    }

    pub fn has_tool_calls(&self) -> bool {
        !self.tool_calls.is_empty()
    }

    /// OpenAI chat-completions style dict, matching Python `Message.to_dict()`.
    pub fn to_openai_dict(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("role".into(), Value::String(self.role.as_str().into()));
        if let Some(c) = &self.content {
            obj.insert("content".into(), Value::String(c.clone()));
        }
        if !self.tool_calls.is_empty() {
            let calls: Vec<Value> = self
                .tool_calls
                .iter()
                .map(|tc| {
                    serde_json::json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments_string()},
                    })
                })
                .collect();
            obj.insert("tool_calls".into(), Value::Array(calls));
        }
        if let Some(id) = &self.tool_call_id {
            obj.insert("tool_call_id".into(), Value::String(id.clone()));
        }
        if let Some(n) = &self.name {
            obj.insert("name".into(), Value::String(n.clone()));
        }
        Value::Object(obj)
    }
}

/// Token usage reported by a provider. `None` means "not reported"; zeros are never fabricated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub completion_tokens: Option<u64>,
    #[serde(default)]
    pub total_tokens: Option<u64>,
    /// False when any accumulated turn lacked complete metrics.
    #[serde(default = "yes")]
    pub is_complete: bool,
    #[serde(default)]
    pub cached_prompt_tokens: Option<u64>,
    #[serde(default)]
    pub cache_creation_input_tokens: Option<u64>,
    #[serde(default)]
    pub cache_read_input_tokens: Option<u64>,
    /// Hidden reasoning tokens (already included in `completion_tokens`).
    #[serde(default)]
    pub reasoning_tokens: Option<u64>,
}

fn yes() -> bool {
    true
}

impl Default for Usage {
    fn default() -> Self {
        Self {
            prompt_tokens: None,
            completion_tokens: None,
            total_tokens: None,
            is_complete: true,
            cached_prompt_tokens: None,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
            reasoning_tokens: None,
        }
    }
}

fn sum_opt(a: Option<u64>, b: Option<u64>) -> Option<u64> {
    match (a, b) {
        (None, None) => None,
        (x, y) => Some(x.unwrap_or(0) + y.unwrap_or(0)),
    }
}

impl Usage {
    pub fn new(prompt: u64, completion: u64) -> Self {
        Self {
            prompt_tokens: Some(prompt),
            completion_tokens: Some(completion),
            total_tokens: Some(prompt + completion),
            ..Default::default()
        }
    }

    /// True if at least one metric was reported.
    pub fn is_reported(&self) -> bool {
        self.prompt_tokens.is_some()
            || self.completion_tokens.is_some()
            || self.total_tokens.is_some()
            || self.cached_prompt_tokens.is_some()
            || self.cache_creation_input_tokens.is_some()
            || self.cache_read_input_tokens.is_some()
    }

    /// Accumulate across turns without fabricating zeros (Python `Usage.add`).
    pub fn add(&self, other: Option<&Usage>) -> Usage {
        let Some(o) = other else {
            let mut u = self.clone();
            u.is_complete = false;
            return u;
        };
        let other_all = o.prompt_tokens.is_some() && o.completion_tokens.is_some() && o.total_tokens.is_some();
        Usage {
            prompt_tokens: sum_opt(self.prompt_tokens, o.prompt_tokens),
            completion_tokens: sum_opt(self.completion_tokens, o.completion_tokens),
            total_tokens: sum_opt(self.total_tokens, o.total_tokens),
            is_complete: self.is_complete && o.is_complete && other_all,
            cached_prompt_tokens: sum_opt(self.cached_prompt_tokens, o.cached_prompt_tokens),
            cache_creation_input_tokens: sum_opt(self.cache_creation_input_tokens, o.cache_creation_input_tokens),
            cache_read_input_tokens: sum_opt(self.cache_read_input_tokens, o.cache_read_input_tokens),
            reasoning_tokens: sum_opt(self.reasoning_tokens, o.reasoning_tokens),
        }
    }
}

/// A complete (non-streamed or assembled) model response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelResponse {
    pub message: Message,
    #[serde(default)]
    pub usage: Option<Usage>,
    #[serde(default)]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub response_id: Option<String>,
    /// The model that actually answered (may differ from the requested one).
    #[serde(default)]
    pub response_model: Option<String>,
}

impl ModelResponse {
    pub fn text(message: impl Into<String>) -> Self {
        Self {
            message: Message::assistant(message),
            usage: None,
            finish_reason: Some("stop".into()),
            response_id: None,
            response_model: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_add_never_fabricates() {
        let a = Usage::default();
        let b = Usage { prompt_tokens: Some(5), ..Default::default() };
        let c = a.add(Some(&b));
        assert_eq!(c.prompt_tokens, Some(5));
        assert_eq!(c.completion_tokens, None);
        assert!(!c.is_complete);
        let d = Usage::new(1, 2).add(None);
        assert!(!d.is_complete);
        let e = Usage::new(1, 2).add(Some(&Usage::new(3, 4)));
        assert_eq!(e.total_tokens, Some(10));
        assert!(e.is_complete);
    }

    #[test]
    fn openai_dict_matches_python_shape() {
        let m = Message::assistant_tool_calls(
            None,
            vec![ToolCall::new("c1", "f", serde_json::json!({"a": 1}))],
        );
        let d = m.to_openai_dict();
        assert_eq!(d["tool_calls"][0]["function"]["arguments"], "{\"a\":1}");
        assert!(d.get("content").is_none());
    }

    #[test]
    fn message_roundtrip() {
        let m = Message::user("hi").with_id("m1");
        let s = serde_json::to_string(&m).unwrap();
        let back: Message = serde_json::from_str(&s).unwrap();
        assert_eq!(m, back);
    }
}
