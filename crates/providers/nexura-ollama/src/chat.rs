//! [`OllamaChat`]: [`ChatModel`] over `POST {base}/api/chat` with NDJSON streaming.
//!
//! Docs: <https://github.com/ollama/ollama/blob/main/docs/api.md#generate-a-chat-completion>.
//! Ollama has no tool-call ids: the model's calls are given synthesized ids, and tool results are
//! sent back with `tool_name` (resolved from the originating assistant tool call).

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{ndjson_stream, Method};
use nexura_core::message::{AttachmentSource, Message, ModelResponse, Role, ToolCall, Usage};
use nexura_core::model::{BoxDeltaStream, ChatModel, GenerationRequest, ProviderCapabilities, StreamDelta, ToolChoice};
use serde_json::{json, Map, Value};

use crate::config::{OllamaConfig, OllamaModelInfo};
use crate::error::{is_context_length_message, PROVIDER};

/// `Message::provider_data` key holding reasoning text (replayed as the `thinking` field).
pub const THINKING_KEY: &str = "ollama_thinking";

/// Ollama native chat model.
#[derive(Debug, Clone)]
pub struct OllamaChat {
    cfg: OllamaConfig,
    model_id: String,
}

impl OllamaChat {
    /// Create a model from a finished configuration.
    pub fn new(cfg: OllamaConfig) -> Self {
        let model_id = format!("ollama:{}", cfg.model);
        Self { cfg, model_id }
    }

    /// Default config for `model`; `OLLAMA_HOST` and `OLLAMA_API_KEY` are honoured.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::new(OllamaConfig::builder(model).build()?))
    }

    /// The configuration in use.
    pub fn config(&self) -> &OllamaConfig {
        &self.cfg
    }

    /// List locally available models (`GET /api/tags`).
    pub async fn list_models(&self) -> Result<Vec<OllamaModelInfo>> {
        self.cfg.list_models().await
    }
}

fn bad(msg: impl Into<String>) -> NexuraError {
    NexuraError::Validation(format!("ollama: {}", msg.into()))
}

fn map_message(m: &Message, all: &[Message]) -> Result<Value> {
    let mut o = Map::new();
    o.insert("role".into(), m.role.as_str().into());
    o.insert("content".into(), m.text().into());
    match m.role {
        Role::User => {
            let mut images = Vec::new();
            for a in &m.attachments {
                match (&a.source, a.kind()) {
                    (AttachmentSource::Base64 { data }, "image") => images.push(Value::String(data.clone())),
                    (_, "image") => return Err(bad("image attachments must be base64 (Ollama does not fetch URLs or file ids)")),
                    _ => return Err(bad(format!("unsupported attachment type '{}' (only images)", a.mime_type))),
                }
            }
            if !images.is_empty() {
                o.insert("images".into(), Value::Array(images));
            }
        }
        Role::Assistant => {
            if let Some(t) = m.provider_data.as_ref().and_then(|p| p.get(THINKING_KEY)).and_then(Value::as_str).filter(|t| !t.is_empty()) {
                o.insert("thinking".into(), t.into());
            }
            if !m.tool_calls.is_empty() {
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|tc| json!({"function": {"name": tc.name, "arguments": tc.arguments}}))
                    .collect();
                o.insert("tool_calls".into(), Value::Array(calls));
            }
        }
        Role::Tool => {
            let name = m.name.clone().or_else(|| {
                let id = m.tool_call_id.as_deref()?;
                all.iter().flat_map(|x| x.tool_calls.iter()).find(|tc| tc.id == id).map(|tc| tc.name.clone())
            });
            if let Some(n) = name {
                o.insert("tool_name".into(), n.into());
            }
        }
        Role::System => {}
    }
    Ok(Value::Object(o))
}

/// Build the `/api/chat` JSON body.
pub(crate) fn build_body(cfg: &OllamaConfig, req: &GenerationRequest, stream: bool) -> Result<Value> {
    let mut body = Map::new();
    body.insert("model".into(), cfg.model.clone().into());
    let msgs: Result<Vec<Value>> = req.messages.iter().map(|m| map_message(m, &req.messages)).collect();
    body.insert("messages".into(), Value::Array(msgs?));
    body.insert("stream".into(), stream.into());
    match &req.tool_choice {
        Some(ToolChoice::Required) | Some(ToolChoice::Tool(_)) if !req.tools.is_empty() => {
            return Err(NexuraError::Capability { provider: PROVIDER.into(), capability: "tool_choice".into() });
        }
        Some(ToolChoice::None) => {}
        _ => {
            if !req.tools.is_empty() {
                body.insert("tools".into(), Value::Array(req.tools.iter().map(|t| t.to_openai()).collect()));
            }
        }
    }
    if let Some(schema) = &req.schema {
        body.insert("format".into(), schema.clone());
    }
    let mut opts = cfg.default_options.clone();
    if let Some(v) = req.temperature {
        opts.insert("temperature".into(), json!(v));
    }
    if let Some(v) = req.top_p {
        opts.insert("top_p".into(), json!(v));
    }
    if let Some(v) = req.top_k {
        opts.insert("top_k".into(), v.into());
    }
    if let Some(v) = req.seed {
        opts.insert("seed".into(), v.into());
    }
    if let Some(v) = req.max_tokens {
        opts.insert("num_predict".into(), v.into());
    }
    if !req.stop_sequences.is_empty() {
        opts.insert("stop".into(), json!(req.stop_sequences));
    }
    if let Some(v) = req.presence_penalty {
        opts.insert("presence_penalty".into(), json!(v));
    }
    if let Some(v) = req.frequency_penalty {
        opts.insert("frequency_penalty".into(), json!(v));
    }
    if !opts.is_empty() {
        body.insert("options".into(), Value::Object(opts));
    }
    // `think`: effort levels pass through for models that take them; budgets enable thinking.
    match req.reasoning_effort.as_deref() {
        Some("none") | Some("off") => {
            body.insert("think".into(), false.into());
        }
        Some("minimal") => {
            body.insert("think".into(), "low".into());
        }
        Some(l @ ("low" | "medium" | "high" | "max")) => {
            body.insert("think".into(), l.into());
        }
        _ => {
            if req.thinking_budget_tokens.is_some() {
                body.insert("think".into(), true.into());
            }
        }
    }
    if let Some(k) = &cfg.keep_alive {
        body.insert("keep_alive".into(), k.clone());
    }
    if let Some(extra) = &req.extra {
        for (k, v) in extra {
            body.insert(k.clone(), v.clone());
        }
    }
    Ok(Value::Object(body))
}

fn synth_id() -> String {
    format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..12])
}

fn parse_tool_call(tc: &Value) -> Result<ToolCall> {
    let f = tc.get("function").ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "tool call without function".into() })?;
    let name = f.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
    let args = match f.get("arguments") {
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).map_err(|e| NexuraError::MalformedToolCallArguments { tool: name.clone(), message: e.to_string() })?,
        Some(v) if !v.is_null() => v.clone(),
        _ => json!({}),
    };
    if !args.is_object() {
        return Err(NexuraError::MalformedToolCallArguments { tool: name, message: "arguments must be a JSON object".into() });
    }
    let id = tc.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()).map(String::from).unwrap_or_else(synth_id);
    let raw = serde_json::to_string(&args).unwrap_or_else(|_| "{}".into());
    Ok(ToolCall { id, name, arguments: args, raw_arguments: Some(raw) })
}

fn finish_reason(done_reason: Option<&str>, has_calls: bool) -> Option<String> {
    match (done_reason, has_calls) {
        (_, true) => Some("tool_calls".into()),
        (Some(r), false) => Some(r.to_string()),
        (None, false) => Some("stop".into()),
    }
}

fn parse_usage(v: &Value) -> Option<Usage> {
    let p = v.get("prompt_eval_count").and_then(Value::as_u64);
    let c = v.get("eval_count").and_then(Value::as_u64);
    if p.is_none() && c.is_none() {
        return None;
    }
    Some(Usage {
        prompt_tokens: p,
        completion_tokens: c,
        total_tokens: p.zip(c).map(|(a, b)| a + b),
        is_complete: p.is_some() && c.is_some(),
        ..Default::default()
    })
}

fn stream_error(v: &Value) -> Option<NexuraError> {
    let e = v.get("error")?.as_str()?;
    let message = nexura_core::http::safe_error_snippet(e, &[]);
    Some(if is_context_length_message(&message) {
        NexuraError::ProviderContextLength { provider: PROVIDER.into(), message }
    } else {
        NexuraError::ProviderResponse { provider: PROVIDER.into(), message: format!("stream error: {message}") }
    })
}

/// Parse a non-streaming `/api/chat` response.
pub(crate) fn parse_response(data: &Value) -> Result<ModelResponse> {
    if let Some(e) = stream_error(data) {
        return Err(e);
    }
    let msg = data.get("message").ok_or_else(|| NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "response has no `message`".into() })?;
    let text = msg.get("content").and_then(Value::as_str).unwrap_or("");
    let calls: Result<Vec<ToolCall>> = msg.get("tool_calls").and_then(Value::as_array).into_iter().flatten().map(parse_tool_call).collect();
    let calls = calls?;
    let has_calls = !calls.is_empty();
    let mut message = Message::assistant_tool_calls(if text.is_empty() { None } else { Some(text.to_string()) }, calls);
    if let Some(t) = msg.get("thinking").and_then(Value::as_str).filter(|t| !t.is_empty()) {
        message.provider_data = Some(json!({ THINKING_KEY: t }));
    }
    Ok(ModelResponse {
        message,
        usage: parse_usage(data),
        finish_reason: finish_reason(data.get("done_reason").and_then(Value::as_str), has_calls),
        response_id: None,
        response_model: data.get("model").and_then(Value::as_str).map(String::from),
    })
}

/// Incremental NDJSON state.
#[derive(Default)]
pub(crate) struct StreamState {
    thinking: String,
    next_call: usize,
    saw_calls: bool,
    finished: bool,
}

impl StreamState {
    pub(crate) fn is_finished(&self) -> bool {
        self.finished
    }

    pub(crate) fn handle(&mut self, v: &Value) -> Result<Vec<StreamDelta>> {
        if let Some(e) = stream_error(v) {
            return Err(e);
        }
        let mut out = Vec::new();
        if let Some(msg) = v.get("message") {
            if let Some(t) = msg.get("thinking").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                self.thinking.push_str(t);
                out.push(StreamDelta::ThinkingDelta { text: t.to_string(), signature: None });
            }
            if let Some(t) = msg.get("content").and_then(Value::as_str).filter(|t| !t.is_empty()) {
                out.push(StreamDelta::TextDelta { text: t.to_string() });
            }
            for tc in msg.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                let call = parse_tool_call(tc)?;
                out.push(StreamDelta::ToolCallDelta {
                    index: self.next_call,
                    id: Some(call.id),
                    name: Some(call.name),
                    arguments_delta: call.raw_arguments,
                });
                self.next_call += 1;
                self.saw_calls = true;
            }
        }
        if v.get("done").and_then(Value::as_bool) == Some(true) {
            if !self.thinking.is_empty() {
                out.push(StreamDelta::ProviderData { key: THINKING_KEY.into(), value: Value::String(self.thinking.clone()) });
            }
            if let Some(u) = parse_usage(v) {
                out.push(StreamDelta::Usage { usage: u });
            }
            out.push(StreamDelta::Finish {
                reason: finish_reason(v.get("done_reason").and_then(Value::as_str), self.saw_calls),
                response_id: None,
                response_model: v.get("model").and_then(Value::as_str).map(String::from),
            });
            self.finished = true;
        }
        Ok(out)
    }
}

#[async_trait]
impl ChatModel for OllamaChat {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities { can_stream: true, can_tools: true, can_structured_output: true, can_multimodal: true, reports_usage: true, ..Default::default() }
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        ctx.check_cancelled()?;
        let body = build_body(&self.cfg, &request, false)?;
        let resp = self.cfg.send(Method::Post, "/api/chat", Some(&body), &request.extra_headers, request.timeout, Some(ctx)).await?;
        let data = resp.json().await.map_err(|e| NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: format!("failed to read Ollama JSON response: {e}"),
        })?;
        parse_response(&data)
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        ctx.check_cancelled()?;
        let body = build_body(&self.cfg, &request, true)?;
        let resp = self.cfg.send(Method::Post, "/api/chat", Some(&body), &request.extra_headers, request.timeout, Some(ctx)).await?;
        let cancel = ctx.cancel.clone();
        Ok(Box::pin(async_stream::try_stream! {
            let mut lines = ndjson_stream(resp.body);
            let mut state = StreamState::default();
            loop {
                let next: Option<Result<Value>> = tokio::select! {
                    biased;
                    () = cancel.cancelled() => Some(Err(NexuraError::StreamCancelled("cancelled by caller".into()))),
                    l = lines.next() => l,
                };
                let Some(line) = next else { break };
                let line = line?;
                for d in state.handle(&line)? {
                    yield d;
                }
                if state.is_finished() {
                    break;
                }
            }
            if !state.is_finished() {
                Err(NexuraError::ProviderResponse { provider: PROVIDER.into(), message: "stream ended before a done:true line".into() })?;
            }
        }))
    }
}
