//! [`CohereChat`]: [`ChatModel`] over `POST {base}/v2/chat`.
//!
//! Docs: <https://docs.cohere.com/reference/chat> (request/response) and
//! <https://docs.cohere.com/reference/chat-stream> (SSE events).

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{sse_stream, SseEvent};
use nexura_core::message::{AttachmentSource, Message, ModelResponse, Role, ToolCall, Usage};
use nexura_core::model::{BoxDeltaStream, ChatModel, GenerationRequest, ProviderCapabilities, StreamDelta, ToolChoice};
use serde_json::{json, Map, Value};

use crate::config::CohereConfig;
use crate::error::PROVIDER;

/// `Message::provider_data` key holding the model's reasoning text (replayed as a `thinking` block).
pub const THINKING_KEY: &str = "cohere_thinking";

/// Cohere v2 chat model.
#[derive(Debug, Clone)]
pub struct CohereChat {
    cfg: CohereConfig,
    model_id: String,
}

impl CohereChat {
    /// Create a model from a finished configuration.
    pub fn new(cfg: CohereConfig) -> Self {
        let model_id = format!("cohere:{}", cfg.model);
        Self { cfg, model_id }
    }

    /// Default config for `model`, key from `COHERE_API_KEY` (or `CO_API_KEY`).
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::new(CohereConfig::builder(model).build()?))
    }

    /// The configuration in use.
    pub fn config(&self) -> &CohereConfig {
        &self.cfg
    }
}

fn bad(msg: impl Into<String>) -> NexuraError {
    NexuraError::Validation(format!("cohere: {}", msg.into()))
}

fn user_content(m: &Message) -> Result<Value> {
    if m.attachments.is_empty() {
        return Ok(Value::String(m.text().to_string()));
    }
    let mut blocks = Vec::new();
    if !m.text().is_empty() {
        blocks.push(json!({"type": "text", "text": m.text()}));
    }
    for a in &m.attachments {
        if a.kind() != "image" {
            return Err(bad(format!("unsupported attachment type '{}' (only images)", a.mime_type)));
        }
        let url = match &a.source {
            AttachmentSource::Base64 { data } => format!("data:{};base64,{}", a.mime_type, data),
            AttachmentSource::Url { url } => url.clone(),
            AttachmentSource::FileId { .. } => return Err(bad("file-id attachments are not supported")),
        };
        blocks.push(json!({"type": "image_url", "image_url": {"url": url}}));
    }
    Ok(Value::Array(blocks))
}

fn assistant_message(m: &Message) -> Value {
    let mut obj = Map::new();
    obj.insert("role".into(), "assistant".into());
    let thinking = m.provider_data.as_ref().and_then(|p| p.get(THINKING_KEY)).and_then(Value::as_str).filter(|s| !s.is_empty());
    let has_calls = !m.tool_calls.is_empty();
    // With tool calls the visible text is the tool plan; otherwise it is answer content.
    let text = m.content.as_deref().filter(|s| !s.is_empty());
    if let Some(t) = thinking {
        let mut blocks = vec![json!({"type": "thinking", "thinking": t})];
        if let (Some(text), false) = (text, has_calls) {
            blocks.push(json!({"type": "text", "text": text}));
        }
        obj.insert("content".into(), Value::Array(blocks));
    } else if !has_calls {
        obj.insert("content".into(), Value::String(text.unwrap_or("").to_string()));
    }
    if has_calls {
        if let Some(plan) = text {
            obj.insert("tool_plan".into(), Value::String(plan.to_string()));
        }
        let calls: Vec<Value> = m
            .tool_calls
            .iter()
            .map(|tc| json!({"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_string()}}))
            .collect();
        obj.insert("tool_calls".into(), Value::Array(calls));
    }
    Value::Object(obj)
}

fn map_message(m: &Message) -> Result<Value> {
    Ok(match m.role {
        Role::System => json!({"role": "system", "content": m.text()}),
        Role::User => json!({"role": "user", "content": user_content(m)?}),
        Role::Assistant => assistant_message(m),
        Role::Tool => {
            let id = m.tool_call_id.as_deref().ok_or_else(|| bad("tool message without tool_call_id"))?;
            json!({"role": "tool", "tool_call_id": id, "content": [{"type": "text", "text": m.text()}]})
        }
    })
}

/// Build the `/v2/chat` JSON body.
pub(crate) fn build_body(model: &str, req: &GenerationRequest, stream: bool) -> Result<Value> {
    let mut body = Map::new();
    body.insert("model".into(), model.into());
    body.insert("stream".into(), stream.into());
    let msgs: Result<Vec<Value>> = req.messages.iter().map(map_message).collect();
    body.insert("messages".into(), Value::Array(msgs?));

    let mut tools: Vec<&nexura_core::tool::ToolSpec> = req.tools.iter().collect();
    let mut choice: Option<&str> = None;
    match &req.tool_choice {
        Some(ToolChoice::Required) => choice = Some("REQUIRED"),
        Some(ToolChoice::None) => choice = Some("NONE"),
        Some(ToolChoice::Tool(name)) => {
            // Cohere cannot force a named tool: restrict the tool list to it and require a call.
            tools.retain(|t| &t.name == name);
            if tools.is_empty() {
                return Err(bad(format!("tool_choice names unknown tool '{name}'")));
            }
            choice = Some("REQUIRED");
        }
        Some(ToolChoice::Auto) | None => {}
    }
    if !tools.is_empty() {
        body.insert("tools".into(), Value::Array(tools.iter().map(|t| t.to_openai()).collect()));
        if tools.iter().any(|t| t.strict == Some(true)) {
            body.insert("strict_tools".into(), true.into());
        }
        if let Some(c) = choice {
            body.insert("tool_choice".into(), c.into());
        }
    } else if choice == Some("REQUIRED") {
        return Err(bad("tool_choice REQUIRED needs tools"));
    }
    if let Some(schema) = &req.schema {
        if !tools.is_empty() {
            return Err(bad("response_format cannot be combined with tools"));
        }
        body.insert("response_format".into(), json!({"type": "json_object", "json_schema": schema}));
    }
    if let Some(v) = req.max_tokens {
        body.insert("max_tokens".into(), v.into());
    }
    if let Some(v) = req.temperature {
        body.insert("temperature".into(), json!(v));
    }
    if let Some(v) = req.top_p {
        body.insert("p".into(), json!(v));
    }
    if let Some(v) = req.top_k {
        body.insert("k".into(), v.into());
    }
    if let Some(v) = req.seed {
        body.insert("seed".into(), v.into());
    }
    if !req.stop_sequences.is_empty() {
        if req.stop_sequences.len() > 5 {
            return Err(bad("at most 5 stop_sequences are supported"));
        }
        body.insert("stop_sequences".into(), json!(req.stop_sequences));
    }
    if let Some(v) = req.frequency_penalty {
        body.insert("frequency_penalty".into(), json!(v));
    }
    if let Some(v) = req.presence_penalty {
        body.insert("presence_penalty".into(), json!(v));
    }
    if let Some(b) = req.thinking_budget_tokens {
        body.insert("thinking".into(), json!({"type": "enabled", "token_budget": b}));
    }
    if let Some(extra) = &req.extra {
        for (k, v) in extra {
            body.insert(k.clone(), v.clone());
        }
    }
    Ok(Value::Object(body))
}

/// Map Cohere `finish_reason` to the neutral vocabulary.
pub fn map_finish_reason(r: &str) -> String {
    match r {
        "COMPLETE" | "STOP_SEQUENCE" => "stop",
        "MAX_TOKENS" => "length",
        "TOOL_CALL" => "tool_calls",
        "ERROR" => "error",
        "TIMEOUT" => "timeout",
        other => return other.to_lowercase(),
    }
    .to_string()
}

/// Parse the `usage` object: `tokens` are preferred, `billed_units` fill gaps.
pub fn parse_usage(u: &Value) -> Option<Usage> {
    let pick = |group: &str, key: &str| u.get(group).and_then(|g| g.get(key)).and_then(Value::as_u64);
    let input = pick("tokens", "input_tokens").or_else(|| pick("billed_units", "input_tokens"));
    let output = pick("tokens", "output_tokens").or_else(|| pick("billed_units", "output_tokens"));
    let cached = u.get("cached_tokens").and_then(Value::as_u64);
    if input.is_none() && output.is_none() {
        return None;
    }
    let mut usage = Usage {
        prompt_tokens: input,
        completion_tokens: output,
        total_tokens: match (input, output) {
            (Some(i), Some(o)) => Some(i + o),
            _ => None,
        },
        cached_prompt_tokens: cached,
        ..Default::default()
    };
    usage.is_complete = input.is_some() && output.is_some();
    Some(usage)
}

fn malformed(tool: &str, msg: impl Into<String>) -> NexuraError {
    NexuraError::MalformedToolCallArguments { tool: tool.into(), message: msg.into() }
}

fn parse_tool_call(tc: &Value) -> Result<ToolCall> {
    let f = tc.get("function").ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "tool call without function".into() })?;
    let name = f.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
    let raw = f.get("arguments").and_then(Value::as_str).unwrap_or("{}");
    let raw = if raw.trim().is_empty() { "{}" } else { raw };
    let args: Value = serde_json::from_str(raw).map_err(|e| malformed(&name, e.to_string()))?;
    if !args.is_object() {
        return Err(malformed(&name, "arguments must be a JSON object"));
    }
    let id = tc.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
    Ok(ToolCall { id, name, arguments: args, raw_arguments: Some(raw.to_string()) })
}

/// Parse a non-streaming `/v2/chat` response.
pub(crate) fn parse_response(data: &Value) -> Result<ModelResponse> {
    let msg = data.get("message").ok_or_else(|| NexuraError::ProviderResponse {
        provider: PROVIDER.into(),
        message: "response has no `message`".into(),
    })?;
    let mut text = String::new();
    let mut thinking = String::new();
    for block in msg.get("content").and_then(Value::as_array).into_iter().flatten() {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => text.push_str(block.get("text").and_then(Value::as_str).unwrap_or("")),
            Some("thinking") => thinking.push_str(block.get("thinking").and_then(Value::as_str).unwrap_or("")),
            _ => {}
        }
    }
    if text.is_empty() {
        if let Some(plan) = msg.get("tool_plan").and_then(Value::as_str) {
            text = plan.to_string();
        }
    }
    let calls: Result<Vec<ToolCall>> = msg.get("tool_calls").and_then(Value::as_array).into_iter().flatten().map(parse_tool_call).collect();
    let mut message = Message::assistant_tool_calls(if text.is_empty() { None } else { Some(text) }, calls?);
    if !thinking.is_empty() {
        message.provider_data = Some(json!({ THINKING_KEY: thinking }));
    }
    Ok(ModelResponse {
        message,
        usage: data.get("usage").and_then(parse_usage),
        finish_reason: data.get("finish_reason").and_then(Value::as_str).map(map_finish_reason),
        response_id: data.get("id").and_then(Value::as_str).map(String::from),
        response_model: None,
    })
}

/// Incremental SSE state for `/v2/chat` streaming.
#[derive(Default)]
pub(crate) struct StreamState {
    id: Option<String>,
    thinking: String,
    finished: bool,
}

impl StreamState {
    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    pub(crate) fn handle(&mut self, ev: &Value) -> Result<Vec<StreamDelta>> {
        let mut out = Vec::new();
        let index = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
        let content = ev.pointer("/delta/message/content");
        match ev.get("type").and_then(Value::as_str).unwrap_or_default() {
            "message-start" => self.id = ev.get("id").and_then(Value::as_str).map(String::from),
            "content-start" | "content-delta" => {
                if let Some(t) = content.and_then(|c| c.get("text")).and_then(Value::as_str).filter(|t| !t.is_empty()) {
                    out.push(StreamDelta::TextDelta { text: t.to_string() });
                }
                if let Some(t) = content.and_then(|c| c.get("thinking")).and_then(Value::as_str).filter(|t| !t.is_empty()) {
                    self.thinking.push_str(t);
                    out.push(StreamDelta::ThinkingDelta { text: t.to_string(), signature: None });
                }
            }
            "tool-plan-delta" => {
                if let Some(t) = ev.pointer("/delta/message/tool_plan").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                    out.push(StreamDelta::TextDelta { text: t.to_string() });
                }
            }
            "tool-call-start" => {
                let tc = ev.pointer("/delta/message/tool_calls");
                out.push(StreamDelta::ToolCallDelta {
                    index,
                    id: tc.and_then(|t| t.get("id")).and_then(Value::as_str).map(String::from),
                    name: tc.and_then(|t| t.pointer("/function/name")).and_then(Value::as_str).map(String::from),
                    arguments_delta: tc
                        .and_then(|t| t.pointer("/function/arguments"))
                        .and_then(Value::as_str)
                        .filter(|a| !a.is_empty())
                        .map(String::from),
                });
            }
            "tool-call-delta" => {
                let args = ev.pointer("/delta/message/tool_calls/function/arguments").and_then(Value::as_str);
                if let Some(a) = args.filter(|a| !a.is_empty()) {
                    out.push(StreamDelta::ToolCallDelta { index, id: None, name: None, arguments_delta: Some(a.to_string()) });
                }
            }
            "message-end" => {
                if let Some(err) = ev.pointer("/delta/error").filter(|e| !e.is_null()) {
                    return Err(NexuraError::ProviderResponse { provider: PROVIDER.into(), message: format!("stream error: {err}") });
                }
                if !self.thinking.is_empty() {
                    out.push(StreamDelta::ProviderData { key: THINKING_KEY.into(), value: Value::String(self.thinking.clone()) });
                }
                if let Some(u) = ev.pointer("/delta/usage").and_then(parse_usage) {
                    out.push(StreamDelta::Usage { usage: u });
                }
                out.push(StreamDelta::Finish {
                    reason: ev.pointer("/delta/finish_reason").and_then(Value::as_str).map(map_finish_reason),
                    response_id: self.id.clone().or_else(|| ev.get("id").and_then(Value::as_str).map(String::from)),
                    response_model: None,
                });
                self.finished = true;
            }
            _ => {} // content-end, tool-call-end, citation-*, debug, unknown
        }
        Ok(out)
    }
}

#[async_trait]
impl ChatModel for CohereChat {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities { can_multimodal: true, ..ProviderCapabilities::full_chat() }
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        ctx.check_cancelled()?;
        let body = build_body(&self.cfg.model, &request, false)?;
        let resp = self.cfg.post("/v2/chat", &body, &request.extra_headers, request.timeout, false, Some(ctx)).await?;
        let data = resp.json().await.map_err(|e| NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: format!("failed to read Cohere JSON response: {e}"),
        })?;
        parse_response(&data)
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        ctx.check_cancelled()?;
        let body = build_body(&self.cfg.model, &request, true)?;
        let resp = self.cfg.post("/v2/chat", &body, &request.extra_headers, request.timeout, true, Some(ctx)).await?;
        let cancel = ctx.cancel.clone();
        Ok(Box::pin(async_stream::try_stream! {
            let mut events = sse_stream(resp.body);
            let mut state = StreamState::default();
            loop {
                let next: Option<Result<SseEvent>> = tokio::select! {
                    biased;
                    () = cancel.cancelled() => Some(Err(NexuraError::StreamCancelled("cancelled by caller".into()))),
                    e = events.next() => e,
                };
                let Some(event) = next else { break };
                let event = event?;
                let data = event.data.trim();
                if data.is_empty() || data == "[DONE]" {
                    continue;
                }
                let Ok(value) = serde_json::from_str::<Value>(data) else { continue };
                for d in state.handle(&value)? {
                    yield d;
                }
                if state.is_finished() {
                    break;
                }
            }
            if !state.is_finished() {
                Err(NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "stream ended before message-end".into() })?;
            }
        }))
    }
}
