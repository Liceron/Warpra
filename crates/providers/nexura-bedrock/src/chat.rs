//! [`BedrockChat`]: [`ChatModel`] over Bedrock Runtime `Converse` and `ConverseStream`.
//!
//! * Converse: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html>
//!   (`POST /model/{modelId}/converse`)
//! * ConverseStream: <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html>
//!   (`POST /model/{modelId}/converse-stream`, AWS event-stream framing, see [`crate::eventstream`])
//! * Structured output: `outputConfig.textFormat` (`type: json_schema`,
//!   `structure.jsonSchema.{schema,name,description}`) per
//!   <https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_OutputFormat.html>.

use std::collections::BTreeMap;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::message::{Attachment, AttachmentSource, Message, ModelResponse, Role, ToolCall, Usage};
use nexura_core::model::{BoxDeltaStream, ChatModel, GenerationRequest, ProviderCapabilities, StreamDelta, ToolChoice};
use serde_json::{json, Map, Value};

use crate::config::BedrockConfig;
use crate::error::{from_stream_exception, PROVIDER};
use crate::eventstream::{EventMessage, EventStreamDecoder};

/// `Message::provider_data` key holding the raw `reasoningContent` blocks (signed reasoning text or
/// redacted content), replayed first in the assistant turn on later requests.
pub const REASONING_KEY: &str = "bedrock_reasoning";

/// Bedrock Converse chat model.
#[derive(Debug, Clone)]
pub struct BedrockChat {
    cfg: BedrockConfig,
    model_id: String,
}

impl BedrockChat {
    /// Create a model from a finished configuration.
    pub fn new(cfg: BedrockConfig) -> Self {
        let model_id = format!("bedrock:{}", cfg.model);
        Self { cfg, model_id }
    }

    /// Default config for `model` from `AWS_*` environment variables.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::new(BedrockConfig::builder(model).build()?))
    }

    /// The configuration in use.
    pub fn config(&self) -> &BedrockConfig {
        &self.cfg
    }
}

fn bad(msg: impl Into<String>) -> NexuraError {
    NexuraError::Validation(format!("bedrock: {}", msg.into()))
}

fn image_format(mime: &str) -> Option<&'static str> {
    Some(match mime {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpeg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => return None,
    })
}

fn document_format(mime: &str) -> Option<&'static str> {
    Some(match mime {
        "application/pdf" => "pdf",
        "text/csv" => "csv",
        "application/msword" => "doc",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/vnd.ms-excel" => "xls",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "text/html" => "html",
        "text/plain" => "txt",
        "text/markdown" => "md",
        _ => return None,
    })
}

/// Document names allow only alphanumerics, single spaces, hyphens, parentheses and square brackets.
fn sanitize_document_name(name: &str) -> String {
    let replaced: String = name
        .chars()
        .map(|c| if c.is_alphanumeric() || matches!(c, ' ' | '-' | '(' | ')' | '[' | ']') { c } else { '-' })
        .collect();
    replaced.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn source_of(a: &Attachment) -> Result<Value> {
    match &a.source {
        AttachmentSource::Base64 { data } => Ok(json!({"bytes": data})),
        AttachmentSource::Url { url } if url.starts_with("s3://") => Ok(json!({"s3Location": {"uri": url}})),
        AttachmentSource::Url { .. } => Err(bad("URL attachments must be s3:// URIs (Converse cannot fetch http URLs); send base64 instead")),
        AttachmentSource::FileId { .. } => Err(bad("file-id attachments are not supported")),
    }
}

fn attachment_block(a: &Attachment, doc_no: &mut usize) -> Result<Value> {
    if a.kind() == "image" {
        let fmt = image_format(&a.mime_type).ok_or_else(|| bad(format!("unsupported image type '{}'", a.mime_type)))?;
        return Ok(json!({"image": {"format": fmt, "source": source_of(a)?}}));
    }
    let fmt = document_format(&a.mime_type).ok_or_else(|| bad(format!("unsupported attachment type '{}'", a.mime_type)))?;
    *doc_no += 1;
    let name = a.name.as_deref().map(sanitize_document_name).filter(|n| !n.is_empty()).unwrap_or_else(|| format!("document {doc_no}"));
    Ok(json!({"document": {"format": fmt, "name": name, "source": source_of(a)?}}))
}

fn cache_point(ttl: Option<&str>) -> Value {
    match ttl {
        Some(t) => json!({"cachePoint": {"type": "default", "ttl": t}}),
        None => json!({"cachePoint": {"type": "default"}}),
    }
}

fn assistant_blocks(m: &Message) -> Vec<Value> {
    let mut blocks = Vec::new();
    for r in m.provider_data.as_ref().and_then(|p| p.get(REASONING_KEY)).and_then(Value::as_array).into_iter().flatten() {
        blocks.push(json!({"reasoningContent": r}));
    }
    if let Some(t) = m.content.as_deref().filter(|t| !t.trim().is_empty()) {
        blocks.push(json!({"text": t}));
    }
    for tc in &m.tool_calls {
        blocks.push(json!({"toolUse": {"toolUseId": tc.id, "name": tc.name, "input": tc.arguments}}));
    }
    blocks
}

fn merge_turns(turns: Vec<(&'static str, Vec<Value>)>) -> Vec<Value> {
    let mut merged: Vec<(&'static str, Vec<Value>)> = Vec::new();
    for (role, blocks) in turns {
        if blocks.is_empty() {
            continue;
        }
        match merged.last_mut() {
            Some((r, b)) if *r == role => b.extend(blocks),
            _ => merged.push((role, blocks)),
        }
    }
    merged.into_iter().map(|(role, content)| json!({"role": role, "content": content})).collect()
}

/// Build the `/converse` and `/converse-stream` JSON body.
pub(crate) fn build_body(cfg: &BedrockConfig, req: &GenerationRequest) -> Result<Value> {
    let cache = req.cache.as_ref();
    let ttl = cache.and_then(|c| c.ttl.as_deref());
    let mut body = Map::new();

    let mut system: Vec<Value> = req
        .messages
        .iter()
        .filter(|m| m.role == Role::System)
        .filter_map(|m| m.content.as_deref().filter(|t| !t.is_empty()))
        .map(|t| json!({"text": t}))
        .collect();
    if !system.is_empty() {
        if cache.is_some_and(|c| c.cache_system) {
            system.push(cache_point(ttl));
        }
        body.insert("system".into(), Value::Array(system));
    }

    let mut turns: Vec<(&'static str, Vec<Value>)> = Vec::new();
    let mut doc_no = 0usize;
    let mut history_has_tools = false;
    for (i, m) in req.messages.iter().enumerate() {
        let (role, mut blocks) = match m.role {
            Role::System => continue,
            Role::User => {
                let mut b = Vec::new();
                if let Some(t) = m.content.as_deref().filter(|t| !t.is_empty()) {
                    b.push(json!({"text": t}));
                }
                for a in &m.attachments {
                    b.push(attachment_block(a, &mut doc_no)?);
                }
                ("user", b)
            }
            Role::Assistant => {
                history_has_tools |= m.has_tool_calls();
                ("assistant", assistant_blocks(m))
            }
            Role::Tool => {
                history_has_tools = true;
                let id = m.tool_call_id.as_deref().ok_or_else(|| bad("tool message without tool_call_id"))?;
                let mut tr = json!({"toolUseId": id, "content": [{"text": m.text()}]});
                if m.is_error {
                    tr["status"] = "error".into();
                }
                ("user", vec![json!({"toolResult": tr})])
            }
        };
        if cache.is_some_and(|c| c.breakpoints.contains(&i)) && !blocks.is_empty() {
            blocks.push(cache_point(ttl));
        }
        turns.push((role, blocks));
    }
    body.insert("messages".into(), Value::Array(merge_turns(turns)));

    // Tools. Bedrock has no "none" choice: tools are dropped unless the history needs toolConfig.
    let drop_tools = matches!(req.tool_choice, Some(ToolChoice::None)) && !history_has_tools;
    if !req.tools.is_empty() && !drop_tools {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t| {
                let mut spec = json!({"name": t.name, "inputSchema": {"json": t.parameters}});
                if !t.description.is_empty() {
                    spec["description"] = t.description.clone().into();
                }
                json!({"toolSpec": spec})
            })
            .collect();
        let mut tc = json!({"tools": tools});
        match &req.tool_choice {
            Some(ToolChoice::Auto) => tc["toolChoice"] = json!({"auto": {}}),
            Some(ToolChoice::Required) => tc["toolChoice"] = json!({"any": {}}),
            Some(ToolChoice::Tool(n)) => {
                if !req.tools.iter().any(|t| &t.name == n) {
                    return Err(bad(format!("tool_choice names unknown tool '{n}'")));
                }
                tc["toolChoice"] = json!({"tool": {"name": n}});
            }
            Some(ToolChoice::None) | None => {}
        }
        body.insert("toolConfig".into(), tc);
    }

    let mut inf = Map::new();
    if let Some(v) = req.max_tokens {
        inf.insert("maxTokens".into(), v.into());
    }
    if let Some(v) = req.temperature {
        inf.insert("temperature".into(), json!(v));
    }
    if let Some(v) = req.top_p {
        inf.insert("topP".into(), json!(v));
    }
    if !req.stop_sequences.is_empty() {
        inf.insert("stopSequences".into(), json!(req.stop_sequences));
    }
    if !inf.is_empty() {
        body.insert("inferenceConfig".into(), Value::Object(inf));
    }

    let mut extra_fields = cfg.additional_model_request_fields.clone();
    if let Some(b) = req.thinking_budget_tokens {
        if b < 1024 {
            return Err(bad("thinking_budget_tokens must be at least 1024"));
        }
        extra_fields.insert("thinking".into(), json!({"type": "enabled", "budget_tokens": b}));
    }
    if let Some(k) = req.top_k {
        let m = cfg.model.as_str();
        if m.contains("amazon.nova") {
            let inf = extra_fields.entry("inferenceConfig").or_insert_with(|| json!({}));
            if let Some(o) = inf.as_object_mut() {
                o.insert("topK".into(), k.into());
            }
        } else if m.contains("cohere.") {
            extra_fields.insert("k".into(), k.into());
        } else {
            extra_fields.insert("top_k".into(), k.into());
        }
    }
    if !extra_fields.is_empty() {
        body.insert("additionalModelRequestFields".into(), Value::Object(extra_fields));
    }

    if let Some(schema) = &req.schema {
        let mut js = json!({"schema": schema.to_string()});
        if let Some(n) = &req.schema_name {
            js["name"] = n.clone().into();
        }
        body.insert("outputConfig".into(), json!({"textFormat": {"type": "json_schema", "structure": {"jsonSchema": js}}}));
    }

    if let Some(extra) = &req.extra {
        for (k, v) in extra {
            body.insert(k.clone(), v.clone());
        }
    }
    Ok(Value::Object(body))
}

/// Map Bedrock `stopReason` to the neutral vocabulary.
pub fn map_stop_reason(r: &str) -> String {
    match r {
        "end_turn" | "stop_sequence" => "stop",
        "tool_use" => "tool_calls",
        "max_tokens" | "model_context_window_exceeded" => "length",
        "guardrail_intervened" | "content_filtered" => "content_filter",
        "malformed_model_output" | "malformed_tool_use" => "error",
        other => return other.to_string(),
    }
    .to_string()
}

/// Parse a Bedrock `usage` object. `prompt_tokens` includes cache reads and writes.
pub fn parse_usage(u: &Value) -> Option<Usage> {
    let g = |k: &str| u.get(k).and_then(Value::as_u64);
    let (input, output) = (g("inputTokens"), g("outputTokens"));
    let (read, write) = (g("cacheReadInputTokens"), g("cacheWriteInputTokens"));
    if input.is_none() && output.is_none() {
        return None;
    }
    let prompt = input.map(|i| i + read.unwrap_or(0) + write.unwrap_or(0));
    Some(Usage {
        prompt_tokens: prompt,
        completion_tokens: output,
        total_tokens: g("totalTokens").or_else(|| prompt.zip(output).map(|(a, b)| a + b)),
        is_complete: input.is_some() && output.is_some(),
        cached_prompt_tokens: read,
        cache_creation_input_tokens: write,
        cache_read_input_tokens: read,
        reasoning_tokens: None,
    })
}

fn parse_tool_use(tu: &Value) -> Result<ToolCall> {
    let name = tu.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
    let input = tu.get("input").cloned().unwrap_or_else(|| json!({}));
    if !input.is_object() {
        return Err(NexuraError::MalformedToolCallArguments { tool: name, message: "toolUse.input must be a JSON object".into() });
    }
    let raw = serde_json::to_string(&input).unwrap_or_else(|_| "{}".into());
    Ok(ToolCall { id: tu.get("toolUseId").and_then(Value::as_str).unwrap_or_default().to_string(), name, arguments: input, raw_arguments: Some(raw) })
}

/// Parse a non-streaming `/converse` response.
pub(crate) fn parse_response(data: &Value) -> Result<ModelResponse> {
    let content = data
        .pointer("/output/message/content")
        .and_then(Value::as_array)
        .ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "response has no output.message.content".into() })?;
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut reasoning = Vec::new();
    for b in content {
        if let Some(t) = b.get("text").and_then(Value::as_str) {
            text.push_str(t);
        } else if let Some(tu) = b.get("toolUse") {
            calls.push(parse_tool_use(tu)?);
        } else if let Some(r) = b.get("reasoningContent") {
            reasoning.push(r.clone());
        }
    }
    let mut message = Message::assistant_tool_calls(if text.is_empty() { None } else { Some(text) }, calls);
    if !reasoning.is_empty() {
        message.provider_data = Some(json!({ REASONING_KEY: reasoning }));
    }
    Ok(ModelResponse {
        message,
        usage: data.get("usage").and_then(parse_usage),
        finish_reason: data.get("stopReason").and_then(Value::as_str).map(map_stop_reason),
        response_id: None,
        response_model: None,
    })
}

#[derive(Default)]
struct ReasoningAcc {
    text: String,
    signature: Option<String>,
    redacted: Option<String>,
}

/// Event-stream to [`StreamDelta`] translation state.
pub(crate) struct StreamState {
    secrets: Vec<String>,
    tool_index: BTreeMap<u64, usize>,
    reasoning: BTreeMap<u64, ReasoningAcc>,
    stop_reason: Option<String>,
    saw_stop: bool,
}

impl StreamState {
    pub(crate) fn new(secrets: Vec<String>) -> Self {
        Self { secrets, tool_index: BTreeMap::new(), reasoning: BTreeMap::new(), stop_reason: None, saw_stop: false }
    }

    pub(crate) fn handle(&mut self, msg: &EventMessage) -> Result<Vec<StreamDelta>> {
        match msg.message_type().unwrap_or("event") {
            "exception" => {
                let refs: Vec<&str> = self.secrets.iter().map(String::as_str).collect();
                return Err(from_stream_exception(msg.exception_type().unwrap_or("UnknownException"), &msg.payload, &refs));
            }
            "error" => {
                return Err(NexuraError::ProviderResponse {
                    provider: PROVIDER.into(),
                    message: format!("stream error {}", msg.error_code().unwrap_or("unknown")),
                });
            }
            _ => {}
        }
        let ev: Value = serde_json::from_slice(&msg.payload).map_err(|e| NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: format!("invalid event payload: {e}"),
        })?;
        let idx = ev.get("contentBlockIndex").and_then(Value::as_u64).unwrap_or(0);
        let mut out = Vec::new();
        match msg.event_type().unwrap_or_default() {
            "contentBlockStart" => {
                if let Some(tu) = ev.pointer("/start/toolUse") {
                    let t = self.tool_index.len();
                    self.tool_index.insert(idx, t);
                    out.push(StreamDelta::ToolCallDelta {
                        index: t,
                        id: tu.get("toolUseId").and_then(Value::as_str).map(String::from),
                        name: tu.get("name").and_then(Value::as_str).map(String::from),
                        arguments_delta: None,
                    });
                }
            }
            "contentBlockDelta" => {
                let d = ev.get("delta").cloned().unwrap_or(Value::Null);
                if let Some(t) = d.get("text").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                    out.push(StreamDelta::TextDelta { text: t.to_string() });
                }
                if let Some(input) = d.pointer("/toolUse/input").and_then(Value::as_str) {
                    let next = self.tool_index.len();
                    let t = *self.tool_index.entry(idx).or_insert(next);
                    out.push(StreamDelta::ToolCallDelta { index: t, id: None, name: None, arguments_delta: Some(input.to_string()) });
                }
                if let Some(r) = d.get("reasoningContent") {
                    let acc = self.reasoning.entry(idx).or_default();
                    let text = r.get("text").and_then(Value::as_str).unwrap_or("");
                    let sig = r.get("signature").and_then(Value::as_str).map(String::from);
                    if let Some(red) = r.get("redactedContent").and_then(Value::as_str) {
                        acc.redacted = Some(red.to_string());
                    }
                    acc.text.push_str(text);
                    if sig.is_some() {
                        acc.signature = sig.clone();
                    }
                    if !text.is_empty() || sig.is_some() {
                        out.push(StreamDelta::ThinkingDelta { text: text.to_string(), signature: sig });
                    }
                }
            }
            "messageStop" => {
                self.saw_stop = true;
                self.stop_reason = ev.get("stopReason").and_then(Value::as_str).map(map_stop_reason);
            }
            "metadata" => {
                if let Some(u) = ev.get("usage").and_then(parse_usage) {
                    out.push(StreamDelta::Usage { usage: u });
                }
            }
            _ => {} // messageStart, contentBlockStop, unknown
        }
        Ok(out)
    }

    /// Called at end of stream: emits accumulated reasoning blocks and the final `Finish`.
    pub(crate) fn finish(&mut self) -> Result<Vec<StreamDelta>> {
        if !self.saw_stop {
            return Err(NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "stream ended before messageStop".into() });
        }
        let mut out = Vec::new();
        let blocks: Vec<Value> = self
            .reasoning
            .values()
            .map(|a| match &a.redacted {
                Some(r) => json!({"redactedContent": r}),
                None => {
                    let mut t = json!({"text": a.text});
                    if let Some(s) = &a.signature {
                        t["signature"] = s.clone().into();
                    }
                    json!({"reasoningText": t})
                }
            })
            .collect();
        if !blocks.is_empty() {
            out.push(StreamDelta::ProviderData { key: REASONING_KEY.into(), value: Value::Array(blocks) });
        }
        out.push(StreamDelta::Finish { reason: self.stop_reason.clone(), response_id: None, response_model: None });
        Ok(out)
    }
}

#[async_trait]
impl ChatModel for BedrockChat {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::full_chat()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        ctx.check_cancelled()?;
        let body = build_body(&self.cfg, &request)?;
        let resp = self.cfg.post("converse", &body, &request.extra_headers, request.timeout, Some(ctx)).await?;
        let data = resp.json().await.map_err(|e| NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: format!("failed to read Converse response: {e}"),
        })?;
        parse_response(&data)
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        ctx.check_cancelled()?;
        let body = build_body(&self.cfg, &request)?;
        let resp = self.cfg.post("converse-stream", &body, &request.extra_headers, request.timeout, Some(ctx)).await?;
        let cancel = ctx.cancel.clone();
        let secrets = self.cfg.auth.secrets();
        Ok(Box::pin(async_stream::try_stream! {
            let mut chunks = resp.body;
            let mut dec = EventStreamDecoder::new();
            let mut state = StreamState::new(secrets);
            loop {
                let next = tokio::select! {
                    biased;
                    () = cancel.cancelled() => Some(Err(NexuraError::StreamCancelled("cancelled by caller".into()))),
                    c = chunks.next() => c,
                };
                let Some(chunk) = next else { break };
                let chunk = chunk?;
                for msg in dec.feed(&chunk)? {
                    for d in state.handle(&msg)? {
                        yield d;
                    }
                }
            }
            if dec.pending() > 0 {
                Err(NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "stream ended mid-message".into() })?;
            }
            for d in state.finish()? {
                yield d;
            }
        }))
    }
}
