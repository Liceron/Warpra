//! Model traits, generation requests and streaming primitives.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::context::ExecutionContext;
use crate::error::{NexuraError, Result};
use crate::message::{Message, ModelResponse, Role, ToolCall, Usage};
use crate::tool::ToolSpec;

/// Explicit capability declarations; final-only providers set `can_stream = false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCapabilities {
    pub can_generate: bool,
    pub can_stream: bool,
    pub can_embed: bool,
    pub can_tools: bool,
    pub can_structured_output: bool,
    pub can_multimodal: bool,
    pub reports_usage: bool,
}

impl Default for ProviderCapabilities {
    fn default() -> Self {
        Self {
            can_generate: true,
            can_stream: false,
            can_embed: false,
            can_tools: false,
            can_structured_output: false,
            can_multimodal: false,
            reports_usage: false,
        }
    }
}

impl ProviderCapabilities {
    /// Everything a modern chat API supports (no embeddings).
    pub fn full_chat() -> Self {
        Self {
            can_generate: true,
            can_stream: true,
            can_embed: false,
            can_tools: true,
            can_structured_output: true,
            can_multimodal: true,
            reports_usage: true,
        }
    }
}

/// How the model may choose tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    Required,
    None,
    /// Force a specific tool by name.
    Tool(String),
}

impl ToolChoice {
    /// Parse the Python SDK's string form ("auto" | "required" | "none" | tool name).
    pub fn parse(s: &str) -> Self {
        match s {
            "auto" => ToolChoice::Auto,
            "required" | "any" => ToolChoice::Required,
            "none" => ToolChoice::None,
            other => ToolChoice::Tool(other.to_string()),
        }
    }
}

/// Prompt-cache hint for providers with explicit caching (Anthropic cache_control, Gemini
/// cachedContents). Providers with automatic caching ignore it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CachePolicy {
    /// Cache the system prompt + tool definitions.
    #[serde(default)]
    pub cache_system: bool,
    /// Indices of messages after which a cache breakpoint is placed.
    #[serde(default)]
    pub breakpoints: Vec<usize>,
    /// Requested TTL (e.g. "5m", "1h").
    #[serde(default)]
    pub ttl: Option<String>,
}

/// A provider-neutral generation request.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolSpec>,
    /// JSON schema for structured output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<Value>,
    /// Name for the structured output schema (OpenAI json_schema.name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "opt_secs")]
    pub timeout: Option<Duration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    /// "minimal" | "low" | "medium" | "high" (OpenAI/Gemini reasoning).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Anthropic/Gemini extended-thinking budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<CachePolicy>,
    /// End-user identifier forwarded to providers that accept one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Extra provider-specific body fields, merged shallowly into the request JSON last.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Map<String, Value>>,
    /// Extra HTTP headers for this request.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_headers: BTreeMap<String, String>,
}

mod opt_secs {
    use serde::{Deserialize, Deserializer, Serializer};
    use std::time::Duration;
    pub fn serialize<S: Serializer>(d: &Option<Duration>, s: S) -> Result<S::Ok, S::Error> {
        match d {
            Some(d) => s.serialize_some(&d.as_secs_f64()),
            None => s.serialize_none(),
        }
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Duration>, D::Error> {
        Ok(Option::<f64>::deserialize(d)?.map(Duration::from_secs_f64))
    }
}

impl GenerationRequest {
    pub fn new(messages: Vec<Message>) -> Self {
        Self { messages, ..Default::default() }
    }

    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }

    pub fn with_schema(mut self, name: impl Into<String>, schema: Value) -> Self {
        self.schema_name = Some(name.into());
        self.schema = Some(schema);
        self
    }

    /// Validate against declared capabilities (Python `BaseProvider._validate_capabilities`).
    pub fn validate_for(&self, provider: &str, caps: &ProviderCapabilities) -> Result<()> {
        if !self.tools.is_empty() && !caps.can_tools {
            return Err(NexuraError::Capability { provider: provider.into(), capability: "tools".into() });
        }
        if self.schema.is_some() && !caps.can_structured_output {
            return Err(NexuraError::Capability {
                provider: provider.into(),
                capability: "structured_output".into(),
            });
        }
        if !caps.can_multimodal && self.messages.iter().any(|m| !m.attachments.is_empty()) {
            return Err(NexuraError::Capability { provider: provider.into(), capability: "multimodal".into() });
        }
        Ok(())
    }

    /// Conservative token estimate used for budget admission (bytes/1 + max_tokens).
    pub fn estimate_tokens(&self) -> u64 {
        let mut chars: u64 = 0;
        for m in &self.messages {
            chars += m.content.as_deref().map(|c| c.len() as u64).unwrap_or(0);
            for tc in &m.tool_calls {
                chars += tc.arguments_string().len() as u64;
            }
            chars += m.attachments.len() as u64 * 1500;
        }
        chars += serde_json::to_string(&self.tools).map(|s| s.len() as u64).unwrap_or(0);
        chars += self.schema.as_ref().map(|s| s.to_string().len() as u64).unwrap_or(0);
        (chars + self.max_tokens.unwrap_or(4096) as u64).max(256)
    }

    /// System messages joined, and the rest (for providers with a separate system field).
    pub fn split_system(&self) -> (Option<String>, Vec<&Message>) {
        let mut sys = Vec::new();
        let mut rest = Vec::new();
        for m in &self.messages {
            if m.role == Role::System {
                if let Some(c) = &m.content {
                    sys.push(c.as_str());
                }
            } else {
                rest.push(m);
            }
        }
        let s = if sys.is_empty() { None } else { Some(sys.join("\n\n")) };
        (s, rest)
    }
}

/// Incremental streaming event from a provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StreamDelta {
    /// Visible text.
    TextDelta { text: String },
    /// Reasoning/thinking text (and signature when the provider sends one).
    ThinkingDelta {
        text: String,
        #[serde(default)]
        signature: Option<String>,
    },
    /// A fragment of a tool call. `index` groups fragments; id/name typically arrive first.
    ToolCallDelta {
        index: usize,
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        name: Option<String>,
        #[serde(default)]
        arguments_delta: Option<String>,
    },
    /// Opaque provider state to be stored on the final message's `provider_data`
    /// (merged as `provider_data[key] = value`).
    ProviderData { key: String, value: Value },
    /// Usage report (may arrive mid-stream or at the end; the latest wins).
    Usage { usage: Usage },
    /// Stream finished.
    Finish {
        #[serde(default)]
        reason: Option<String>,
        #[serde(default)]
        response_id: Option<String>,
        #[serde(default)]
        response_model: Option<String>,
    },
}

/// Boxed stream of deltas.
pub type BoxDeltaStream = Pin<Box<dyn Stream<Item = Result<StreamDelta>> + Send>>;

#[derive(Debug, Default, Clone)]
struct Acc {
    id: Option<String>,
    name: Option<String>,
    buf: String,
}

/// Assembles fragmented, interleaved streaming tool-call chunks into validated calls.
///
/// Guarantees (from the Python SDK): ids retained across fragments, arguments JSON validated
/// before dispatch, bounded buffers, malformed arguments raise and never execute.
#[derive(Debug)]
pub struct ToolCallAssembler {
    max_argument_bytes: usize,
    calls: BTreeMap<usize, Acc>,
    total: usize,
}

impl Default for ToolCallAssembler {
    fn default() -> Self {
        Self::new(1_000_000)
    }
}

impl ToolCallAssembler {
    pub fn new(max_argument_bytes: usize) -> Self {
        Self { max_argument_bytes, calls: BTreeMap::new(), total: 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }

    pub fn feed(&mut self, delta: &StreamDelta) -> Result<()> {
        let StreamDelta::ToolCallDelta { index, id, name, arguments_delta } = delta else {
            return Ok(());
        };
        let acc = self.calls.entry(*index).or_default();
        if let Some(id) = id.as_ref().filter(|s| !s.is_empty()) {
            acc.id = Some(id.clone());
        }
        if let Some(n) = name.as_ref().filter(|s| !s.is_empty()) {
            acc.name = Some(n.clone());
        }
        if let Some(d) = arguments_delta {
            self.total += d.len();
            if self.total > self.max_argument_bytes {
                return Err(NexuraError::MalformedToolCallArguments {
                    tool: acc.name.clone().unwrap_or_default(),
                    message: format!("arguments exceed {} bytes", self.max_argument_bytes),
                });
            }
            acc.buf.push_str(d);
        }
        Ok(())
    }

    /// Finish: validate every call's JSON arguments. Missing ids are synthesized
    /// (`call_<index>`), as Gemini does not issue ids.
    pub fn finish(self) -> Result<Vec<ToolCall>> {
        let mut out = Vec::with_capacity(self.calls.len());
        for (idx, acc) in self.calls {
            let name = acc.name.clone().ok_or_else(|| NexuraError::MalformedToolCallArguments {
                tool: String::new(),
                message: format!("tool call at index {idx} has no name"),
            })?;
            let raw = if acc.buf.trim().is_empty() { "{}".to_string() } else { acc.buf.clone() };
            let args: Value = serde_json::from_str(&raw).map_err(|e| NexuraError::MalformedToolCallArguments {
                tool: name.clone(),
                message: e.to_string(),
            })?;
            if !args.is_object() {
                return Err(NexuraError::MalformedToolCallArguments {
                    tool: name,
                    message: "arguments must be a JSON object".into(),
                });
            }
            out.push(ToolCall {
                id: acc.id.unwrap_or_else(|| format!("call_{idx}")),
                name,
                arguments: args,
                raw_arguments: Some(raw),
            });
        }
        Ok(out)
    }
}

/// Fold a delta stream into a complete [`ModelResponse`].
pub async fn collect_stream(mut stream: BoxDeltaStream) -> Result<ModelResponse> {
    let mut text = String::new();
    let mut thinking = String::new();
    let mut thinking_sig: Option<String> = None;
    let mut asm = ToolCallAssembler::default();
    let mut usage: Option<Usage> = None;
    let mut finish = None;
    let mut rid = None;
    let mut rmodel = None;
    let mut pdata = Map::new();
    while let Some(d) = stream.next().await {
        let d = d?;
        match &d {
            StreamDelta::TextDelta { text: t } => text.push_str(t),
            StreamDelta::ThinkingDelta { text: t, signature } => {
                thinking.push_str(t);
                if signature.is_some() {
                    thinking_sig = signature.clone();
                }
            }
            StreamDelta::ToolCallDelta { .. } => asm.feed(&d)?,
            StreamDelta::ProviderData { key, value } => {
                pdata.insert(key.clone(), value.clone());
            }
            StreamDelta::Usage { usage: u } => usage = Some(u.clone()),
            StreamDelta::Finish { reason, response_id, response_model } => {
                finish = reason.clone();
                rid = response_id.clone();
                rmodel = response_model.clone();
            }
        }
    }
    let calls = asm.finish()?;
    let mut msg = Message::assistant_tool_calls(if text.is_empty() { None } else { Some(text) }, calls);
    if !thinking.is_empty() && !pdata.contains_key("thinking") {
        pdata.insert(
            "thinking".into(),
            serde_json::json!([{ "type": "thinking", "thinking": thinking, "signature": thinking_sig }]),
        );
    }
    if !pdata.is_empty() {
        msg.provider_data = Some(Value::Object(pdata));
    }
    Ok(ModelResponse { message: msg, usage, finish_reason: finish, response_id: rid, response_model: rmodel })
}

/// A chat/completion model.
///
/// Implementations perform *only* the provider call; budgets, retries, fallbacks and rate
/// limits are layered on as wrappers (see `nexura-llm`).
#[async_trait]
pub trait ChatModel: Send + Sync {
    /// Provider/model identifier, e.g. `openai:gpt-5.2` or `anthropic:claude-sonnet-5-5`.
    fn model_id(&self) -> &str;

    fn capabilities(&self) -> ProviderCapabilities;

    /// Generate a complete response.
    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse>;

    /// Stream deltas. Default: capability error (final-only providers).
    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        let _ = (request, ctx);
        Err(NexuraError::Capability { provider: self.model_id().to_string(), capability: "stream".into() })
    }
}

#[async_trait]
impl<T: ChatModel + ?Sized> ChatModel for Arc<T> {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    fn capabilities(&self) -> ProviderCapabilities {
        (**self).capabilities()
    }
    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        (**self).generate(request, ctx).await
    }
    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        (**self).stream(request, ctx).await
    }
}

/// Result of an embedding call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingResult {
    pub vectors: Vec<Vec<f32>>,
    #[serde(default)]
    pub usage: Option<Usage>,
    #[serde(default)]
    pub model: Option<String>,
}

/// Purpose hint for embedding (some providers embed queries and documents differently).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EmbedPurpose {
    #[default]
    Document,
    Query,
}

/// A text embedding model.
#[async_trait]
pub trait EmbeddingModel: Send + Sync {
    fn model_id(&self) -> &str;

    /// Output dimensionality when known up front.
    fn dimensions(&self) -> Option<usize> {
        None
    }

    async fn embed(&self, texts: &[String], purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult>;

    /// Convenience: embed one query string.
    async fn embed_query(&self, text: &str, ctx: &ExecutionContext) -> Result<Vec<f32>> {
        let r = self.embed(&[text.to_string()], EmbedPurpose::Query, ctx).await?;
        r.vectors.into_iter().next().ok_or_else(|| NexuraError::ProviderResponse {
            provider: self.model_id().to_string(),
            message: "no embedding returned".into(),
        })
    }
}

#[async_trait]
impl<T: EmbeddingModel + ?Sized> EmbeddingModel for Arc<T> {
    fn model_id(&self) -> &str {
        (**self).model_id()
    }
    fn dimensions(&self) -> Option<usize> {
        (**self).dimensions()
    }
    async fn embed(&self, texts: &[String], purpose: EmbedPurpose, ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        (**self).embed(texts, purpose, ctx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assembler_interleaved_fragments() {
        let mut a = ToolCallAssembler::default();
        let d = |i, id: Option<&str>, n: Option<&str>, args: Option<&str>| StreamDelta::ToolCallDelta {
            index: i,
            id: id.map(Into::into),
            name: n.map(Into::into),
            arguments_delta: args.map(Into::into),
        };
        a.feed(&d(0, Some("a"), Some("f"), Some("{\"x\":"))).unwrap();
        a.feed(&d(1, Some("b"), Some("g"), Some("{}"))).unwrap();
        a.feed(&d(0, Some(""), None, Some("1}"))).unwrap();
        let calls = a.finish().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "a");
        assert_eq!(calls[0].arguments["x"], 1);
        assert_eq!(calls[1].name, "g");
    }

    #[test]
    fn assembler_rejects_malformed() {
        let mut a = ToolCallAssembler::default();
        a.feed(&StreamDelta::ToolCallDelta {
            index: 0,
            id: None,
            name: Some("f".into()),
            arguments_delta: Some("{bad".into()),
        })
        .unwrap();
        assert!(matches!(a.finish(), Err(NexuraError::MalformedToolCallArguments { .. })));
    }

    #[test]
    fn assembler_bounded() {
        let mut a = ToolCallAssembler::new(4);
        let r = a.feed(&StreamDelta::ToolCallDelta {
            index: 0,
            id: None,
            name: Some("f".into()),
            arguments_delta: Some("{\"aaaa\":1}".into()),
        });
        assert!(r.is_err());
    }

    #[tokio::test]
    async fn collect_stream_assembles() {
        let deltas = vec![
            Ok(StreamDelta::TextDelta { text: "he".into() }),
            Ok(StreamDelta::TextDelta { text: "llo".into() }),
            Ok(StreamDelta::Usage { usage: Usage::new(1, 2) }),
            Ok(StreamDelta::Finish { reason: Some("stop".into()), response_id: None, response_model: None }),
        ];
        let s: BoxDeltaStream = Box::pin(futures::stream::iter(deltas));
        let r = collect_stream(s).await.unwrap();
        assert_eq!(r.message.content.as_deref(), Some("hello"));
        assert_eq!(r.usage.unwrap().total_tokens, Some(3));
    }

    #[test]
    fn capability_validation() {
        let req = GenerationRequest::new(vec![Message::user("x")])
            .with_tools(vec![ToolSpec::new("t", "d", serde_json::json!({"type":"object"}))]);
        assert!(req.validate_for("p", &ProviderCapabilities::default()).is_err());
        assert!(req.validate_for("p", &ProviderCapabilities::full_chat()).is_ok());
    }
}
