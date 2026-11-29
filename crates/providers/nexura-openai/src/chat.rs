//! Chat Completions (`POST {base}/chat/completions`).

use std::collections::HashSet;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::http::{sse_stream, DynTransport};
use nexura_core::{
    BoxDeltaStream, ChatModel, ExecutionContext, GenerationRequest, Message, ModelResponse, NexuraError, ProviderCapabilities, Result,
    Role, StreamDelta, ToolCall, ToolChoice,
};
use serde_json::{json, Map, Value};

use crate::client::{merge_extra, Client};
use crate::config::OpenAIConfig;
use crate::error::error_from_payload;
use crate::pipeline;
use crate::spec::{ProviderSpec, STANDARD_PARAMS};
use crate::spec_config::SpecOptions;
use crate::wire::{chat_content_parts, chat_usage, strict_compatible};

/// A [`ChatModel`] over the Chat Completions API of OpenAI or any compatible server.
#[derive(Clone)]
pub struct OpenAIChat {
    client: Client,
    model: String,
    id: String,
}

impl OpenAIChat {
    /// Create a chat model using the shared `reqwest` transport.
    pub fn new(config: OpenAIConfig, model: impl Into<String>) -> Self {
        let model = model.into();
        let id = format!("{}:{}", config.provider, model);
        Self { client: Client::new(config), model, id }
    }

    /// Create a chat model for a catalogue [`ProviderSpec`]. `model` is the bare model name (the
    /// `slug/` prefix already stripped). Credentials and the base URL are resolved through
    /// `lookup_env` with LiteLLM's precedence, see [`OpenAIConfig::from_provider_spec`].
    pub fn from_spec(spec: &ProviderSpec, model: &str, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Self::from_spec_with(spec, model, SpecOptions::default(), lookup_env)
    }

    /// Like [`from_spec`](Self::from_spec) with an explicit key, base, API version or `drop_params`.
    pub fn from_spec_with(spec: &ProviderSpec, model: &str, opts: SpecOptions, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Ok(Self::new(OpenAIConfig::from_provider_spec_with(spec, model, opts, lookup_env)?, model))
    }

    /// With a spec attached: drop unsupported parameters instead of failing (LiteLLM `drop_params`).
    pub fn with_drop_params(mut self, drop: bool) -> Self {
        self.client.config.drop_params = drop;
        self
    }

    /// Replace the HTTP transport (tests inject `MockTransport`).
    pub fn with_transport(mut self, transport: DynTransport) -> Self {
        self.client.transport = transport;
        self
    }

    /// Override declared capabilities.
    pub fn with_capabilities(mut self, caps: ProviderCapabilities) -> Self {
        self.client.config.capabilities = caps;
        self
    }

    /// The connection configuration.
    pub fn config(&self) -> &OpenAIConfig {
        &self.client.config
    }

    /// The model name sent on the wire.
    pub fn model(&self) -> &str {
        &self.model
    }

    fn provider(&self) -> &str {
        &self.client.config.provider
    }

    /// Build the exact JSON request body for `req` (public so callers can log or inspect it).
    pub fn build_body(&self, req: &GenerationRequest, stream: bool) -> Result<Value> {
        let cfg = &self.client.config;
        let mut body = Map::new();
        if cfg.azure.is_none() {
            body.insert("model".into(), json!(self.model));
        }
        let mut messages = req.messages.iter().map(|m| message_json(self.provider(), m)).collect::<Result<Vec<_>>>()?;
        if let Some(spec) = &cfg.spec {
            pipeline::transform_messages(spec, &self.model, &mut messages);
        }
        body.insert("messages".into(), Value::Array(messages));
        if stream {
            body.insert("stream".into(), json!(true));
            body.insert("stream_options".into(), json!({"include_usage": true}));
        }
        if !req.tools.is_empty() {
            body.insert("tools".into(), Value::Array(req.tools.iter().map(|t| t.to_openai()).collect()));
            if let Some(tc) = &req.tool_choice {
                body.insert("tool_choice".into(), tool_choice_json(tc));
            }
            if let Some(p) = req.parallel_tool_calls {
                body.insert("parallel_tool_calls".into(), json!(p));
            }
        }
        if let Some(schema) = &req.schema {
            body.insert(
                "response_format".into(),
                json!({"type": "json_schema", "json_schema": {
                    "name": req.schema_name.as_deref().unwrap_or("output_schema"),
                    "schema": schema,
                    "strict": strict_compatible(schema),
                }}),
            );
        }
        if let Some(n) = req.max_tokens {
            body.insert(cfg.max_tokens_key().into(), json!(n));
        }
        if let Some(t) = req.temperature {
            body.insert("temperature".into(), json!(t));
        }
        if let Some(t) = req.top_p {
            body.insert("top_p".into(), json!(t));
        }
        if let Some(s) = req.seed {
            body.insert("seed".into(), json!(s));
        }
        if !req.stop_sequences.is_empty() {
            body.insert("stop".into(), json!(req.stop_sequences));
        }
        if let Some(p) = req.presence_penalty {
            body.insert("presence_penalty".into(), json!(p));
        }
        if let Some(p) = req.frequency_penalty {
            body.insert("frequency_penalty".into(), json!(p));
        }
        if let Some(e) = &req.reasoning_effort {
            body.insert("reasoning_effort".into(), json!(e));
        }
        if let Some(u) = &req.user {
            body.insert("user".into(), json!(u));
        }
        if req.top_k.is_some() || req.thinking_budget_tokens.is_some() {
            tracing::debug!("top_k / thinking_budget_tokens are not supported by chat completions and were ignored");
        }
        for key in &cfg.dropped_params {
            body.remove(key);
        }
        if let Some(spec) = &cfg.spec {
            return self.spec_body(spec, body, req);
        }
        merge_extra(&mut body, &req.extra);
        Ok(Value::Object(body))
    }

    /// Spec pipeline (spec section 2.2, steps 3 to 5): every OpenAI parameter of the body and of
    /// `extra` goes through the supported/accepted gates, renames and constraints; other `extra`
    /// keys are merged unchanged afterwards.
    fn spec_body(&self, spec: &ProviderSpec, mut body: Map<String, Value>, req: &GenerationRequest) -> Result<Value> {
        let cfg = &self.client.config;
        let mut params = Map::new();
        for key in body.keys().filter(|k| *k != "model" && *k != "messages").cloned().collect::<Vec<_>>() {
            if let Some(v) = body.remove(&key) {
                params.insert(key, v);
            }
        }
        let mut raw_extra = Map::new();
        for (k, v) in req.extra.iter().flatten() {
            if STANDARD_PARAMS.contains(&k.as_str()) {
                params.insert(k.clone(), v.clone());
            } else {
                raw_extra.insert(k.clone(), v.clone());
            }
        }
        for (k, v) in pipeline::apply_params(spec, &self.model, params, cfg.drop_params, &cfg.reasoning_effort_levels)? {
            body.insert(k, v);
        }
        merge_extra(&mut body, &Some(raw_extra));
        Ok(Value::Object(body))
    }

    fn check(&self, req: &GenerationRequest) -> Result<()> {
        req.validate_for(self.provider(), &self.client.config.capabilities)
    }

    fn http_request(&self, req: &GenerationRequest, body: &Value, stream: bool) -> nexura_core::http::HttpRequest {
        let url = self.client.config.url("chat/completions", &self.model);
        self.client.post(url, body, stream, &req.extra_headers, req.timeout)
    }
}

fn tool_choice_json(tc: &ToolChoice) -> Value {
    match tc {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::Required => json!("required"),
        ToolChoice::None => json!("none"),
        ToolChoice::Tool(name) => json!({"type": "function", "function": {"name": name}}),
    }
}

fn message_json(provider: &str, m: &Message) -> Result<Value> {
    let mut o = Map::new();
    o.insert("role".into(), json!(m.role.as_str()));
    match m.role {
        Role::System => {
            o.insert("content".into(), json!(m.text()));
        }
        Role::User => {
            if m.attachments.is_empty() {
                o.insert("content".into(), json!(m.text()));
            } else {
                o.insert("content".into(), Value::Array(chat_content_parts(provider, m.content.as_deref(), &m.attachments)?));
            }
        }
        Role::Assistant => {
            match &m.content {
                Some(c) => {
                    o.insert("content".into(), json!(c));
                }
                None if m.tool_calls.is_empty() => {
                    o.insert("content".into(), json!(""));
                }
                None => {}
            }
            if !m.tool_calls.is_empty() {
                let calls: Vec<Value> = m
                    .tool_calls
                    .iter()
                    .map(|tc| json!({"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_string()}}))
                    .collect();
                o.insert("tool_calls".into(), Value::Array(calls));
            }
        }
        Role::Tool => {
            let id = m.tool_call_id.as_ref().ok_or_else(|| NexuraError::Validation("tool message requires tool_call_id".into()))?;
            o.insert("tool_call_id".into(), json!(id));
            o.insert("content".into(), json!(m.text()));
        }
    }
    if let Some(n) = &m.name {
        o.insert("name".into(), json!(n));
    }
    Ok(Value::Object(o))
}

fn bad(provider: &str, msg: impl Into<String>) -> NexuraError {
    NexuraError::ProviderResponse { provider: provider.into(), message: msg.into() }
}

/// Parse a non-streaming Chat Completions response.
pub(crate) fn parse_chat_response(provider: &str, v: &Value) -> Result<ModelResponse> {
    let choice = v
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .ok_or_else(|| bad(provider, "response requires a nonempty choices list"))?;
    let msg = choice.get("message").filter(|m| m.is_object()).ok_or_else(|| bad(provider, "choice requires a message object"))?;
    let mut content = msg.get("content").and_then(Value::as_str).map(str::to_string);
    let refusal = msg.get("refusal").and_then(Value::as_str).filter(|s| !s.is_empty());
    let mut finish = choice.get("finish_reason").and_then(Value::as_str).map(str::to_string);
    let raw_calls = msg.get("tool_calls").and_then(Value::as_array).filter(|a| !a.is_empty());

    if let Some(r) = refusal {
        content = Some(format!("Model Refusal: {r}"));
        finish = Some("refusal".into());
    }
    if content.is_none() && raw_calls.is_none() {
        if finish.as_deref() == Some("content_filter") {
            return Err(NexuraError::ProviderContentFilter {
                provider: provider.into(),
                message: "the content filter withheld the answer (finish_reason: content_filter)".into(),
            });
        }
        return Err(bad(provider, "message has neither content nor tool calls"));
    }

    let mut calls = Vec::new();
    if let Some(raw) = raw_calls {
        let mut seen = HashSet::new();
        for (i, tc) in raw.iter().enumerate() {
            let f = tc.get("function").filter(|f| f.is_object()).ok_or_else(|| bad(provider, "malformed tool_call item"))?;
            let name = f.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).ok_or_else(|| bad(provider, "tool call has no function name"))?;
            let id = tc.get("id").and_then(Value::as_str).filter(|s| !s.trim().is_empty()).map(str::to_string).unwrap_or_else(|| format!("call_{i}"));
            if !seen.insert(id.clone()) {
                return Err(bad(provider, "tool call ids must be unique"));
            }
            let (arguments, raw_arguments) = match f.get("arguments") {
                Some(Value::String(s)) if s.trim().is_empty() => (json!({}), "{}".to_string()),
                Some(Value::String(s)) => (serde_json::from_str::<Value>(s).map_err(|_| bad(provider, format!("malformed JSON arguments for tool '{name}'")))?, s.clone()),
                Some(other) => (other.clone(), other.to_string()),
                None => (json!({}), "{}".to_string()),
            };
            if !arguments.is_object() {
                return Err(bad(provider, format!("arguments for tool '{name}' must be a JSON object")));
            }
            calls.push(ToolCall { id, name: name.to_string(), arguments, raw_arguments: Some(raw_arguments) });
        }
        if finish.as_deref() == Some("stop") || finish.is_none() {
            finish = Some("tool_calls".into());
        }
    }

    let mut message = Message::assistant_tool_calls(content, calls);
    let reasoning = msg.get("reasoning_content").or_else(|| msg.get("reasoning")).and_then(Value::as_str).filter(|s| !s.is_empty());
    if let Some(r) = reasoning {
        message.provider_data = Some(json!({"thinking": [{"type": "thinking", "thinking": r, "signature": null}]}));
    }
    Ok(ModelResponse {
        message,
        usage: v.get("usage").filter(|u| u.is_object()).map(chat_usage),
        finish_reason: finish,
        response_id: v.get("id").and_then(Value::as_str).map(str::to_string),
        response_model: v.get("model").and_then(Value::as_str).map(str::to_string),
    })
}

#[derive(Default)]
struct ChatStreamState {
    finish_reason: Option<String>,
    id: Option<String>,
    model: Option<String>,
    refusal_started: bool,
    done: bool,
}

impl ChatStreamState {
    fn on_data(&mut self, provider: &str, secrets: &[&str], data: &str) -> Result<Vec<StreamDelta>> {
        let data = data.trim();
        if data.is_empty() {
            return Ok(Vec::new());
        }
        if data == "[DONE]" {
            self.done = true;
            return Ok(Vec::new());
        }
        let chunk: Value = serde_json::from_str(data).map_err(|_| bad(provider, "malformed SSE JSON chunk"))?;
        if !chunk.is_object() {
            return Err(bad(provider, "malformed stream chunk (expected a JSON object)"));
        }
        if let Some(err) = chunk.get("error").filter(|e| !e.is_null()) {
            return Err(error_from_payload(provider, err, secrets));
        }
        if let Some(id) = chunk.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            self.id.get_or_insert_with(|| id.to_string());
        }
        if let Some(m) = chunk.get("model").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            self.model.get_or_insert_with(|| m.to_string());
        }
        let mut out = Vec::new();
        if let Some(choices) = chunk.get("choices") {
            let choices = choices.as_array().ok_or_else(|| bad(provider, "stream chunk choices must be a list"))?;
            for choice in choices {
                if choice.get("index").and_then(Value::as_u64).unwrap_or(0) != 0 {
                    continue; // only the first candidate is surfaced
                }
                if let Some(delta) = choice.get("delta").filter(|d| d.is_object()) {
                    if let Some(r) = delta.get("reasoning_content").or_else(|| delta.get("reasoning")).and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        out.push(StreamDelta::ThinkingDelta { text: r.to_string(), signature: None });
                    }
                    if let Some(t) = delta.get("content").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        out.push(StreamDelta::TextDelta { text: t.to_string() });
                    }
                    if let Some(r) = delta.get("refusal").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                        let text = if self.refusal_started { r.to_string() } else { format!("Model Refusal: {r}") };
                        self.refusal_started = true;
                        out.push(StreamDelta::TextDelta { text });
                        self.finish_reason = Some("refusal".into());
                    }
                    if let Some(calls) = delta.get("tool_calls") {
                        let calls = calls.as_array().ok_or_else(|| bad(provider, "tool_calls must be a list"))?;
                        for (pos, tc) in calls.iter().enumerate() {
                            let f = tc.get("function");
                            out.push(StreamDelta::ToolCallDelta {
                                index: tc.get("index").and_then(Value::as_u64).map(|i| i as usize).unwrap_or(pos),
                                id: tc.get("id").and_then(Value::as_str).map(str::to_string),
                                name: f.and_then(|f| f.get("name")).and_then(Value::as_str).map(str::to_string),
                                arguments_delta: f.and_then(|f| f.get("arguments")).and_then(Value::as_str).map(str::to_string),
                            });
                        }
                    }
                }
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    if self.finish_reason.as_deref() != Some("refusal") {
                        self.finish_reason = Some(fr.to_string());
                    }
                }
            }
        }
        if let Some(u) = chunk.get("usage").filter(|u| u.is_object()) {
            out.push(StreamDelta::Usage { usage: chat_usage(u) });
        }
        Ok(out)
    }

    fn finish(self, provider: &str) -> Result<StreamDelta> {
        if !self.done && self.finish_reason.is_none() {
            return Err(bad(provider, "stream ended before completion"));
        }
        Ok(StreamDelta::Finish { reason: self.finish_reason, response_id: self.id, response_model: self.model })
    }
}

#[async_trait]
impl ChatModel for OpenAIChat {
    fn model_id(&self) -> &str {
        &self.id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.client.config.capabilities
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        self.check(&request)?;
        let body = self.build_body(&request, false)?;
        let resp = self.client.send(self.http_request(&request, &body, false), ctx).await?;
        let bytes = resp.bytes().await?;
        let v: Value = serde_json::from_slice(&bytes).map_err(|_| bad(self.provider(), "response is not valid JSON"))?;
        parse_chat_response(self.provider(), &v)
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        self.check(&request)?;
        let body = self.build_body(&request, true)?;
        let resp = self.client.send(self.http_request(&request, &body, true), ctx).await?;
        let provider = self.provider().to_string();
        let secrets = self.client.redact_list();
        let cancel = ctx.cancel.clone();
        let mut events = sse_stream(resp.body);
        Ok(Box::pin(async_stream::try_stream! {
            let mut state = ChatStreamState::default();
            loop {
                let next = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => None,
                    ev = events.next() => Some(ev),
                };
                let Some(next) = next else {
                    Err::<(), NexuraError>(NexuraError::StreamCancelled("execution cancelled".into()))?;
                    break;
                };
                let Some(ev) = next else { break };
                let ev = ev?;
                let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
                for d in state.on_data(&provider, &refs, &ev.data)? {
                    yield d;
                }
                if state.done {
                    break;
                }
            }
            yield state.finish(&provider)?;
        }))
    }
}

#[cfg(test)]
mod tests;
