//! OpenAI Responses API (`POST {base}/responses`).
//!
//! Stateless by default (`store: false`): every call sends the whole conversation as input
//! items. Reasoning items returned next to function calls are kept in
//! `Message::provider_data["openai_output_items"]` and replayed ahead of the matching
//! `function_call` items, as the function-calling guide requires. When `store` is off and a
//! `reasoning_effort` is requested, `include: ["reasoning.encrypted_content"]` is added so the
//! reasoning items can be replayed without server-side storage.

use std::collections::{HashMap, HashSet};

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
use crate::wire::{responses_content_parts, responses_usage, strict_compatible};

/// `Message::provider_data` key holding the raw output items (reasoning + function calls) of the
/// response that produced the message.
pub const OPENAI_OUTPUT_ITEMS_KEY: &str = "openai_output_items";

/// A [`ChatModel`] over the Responses API.
#[derive(Clone)]
pub struct OpenAIResponses {
    client: Client,
    model: String,
    id: String,
    store: bool,
}

impl OpenAIResponses {
    /// Create a Responses model using the shared `reqwest` transport.
    pub fn new(config: OpenAIConfig, model: impl Into<String>) -> Self {
        let model = model.into();
        let id = format!("{}:{}", config.provider, model);
        Self { client: Client::new(config), model, id, store: false }
    }

    /// Replace the HTTP transport (tests inject `MockTransport`).
    pub fn with_transport(mut self, transport: DynTransport) -> Self {
        self.client.transport = transport;
        self
    }

    /// Let OpenAI store responses (`store: true`). The full history is still sent every turn.
    pub fn with_store(mut self, store: bool) -> Self {
        self.store = store;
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

    fn provider(&self) -> &str {
        &self.client.config.provider
    }

    /// Build the exact JSON request body for `req`.
    pub fn build_body(&self, req: &GenerationRequest, stream: bool) -> Result<Value> {
        let provider = self.provider();
        let mut instructions: Vec<&str> = Vec::new();
        let mut items: Vec<Value> = Vec::new();
        for m in &req.messages {
            match m.role {
                Role::System => {
                    if let Some(c) = m.content.as_deref().filter(|c| !c.is_empty()) {
                        instructions.push(c);
                    }
                }
                Role::User => {
                    let content = if m.attachments.is_empty() {
                        json!(m.text())
                    } else {
                        Value::Array(responses_content_parts(provider, m.content.as_deref(), &m.attachments)?)
                    };
                    items.push(json!({"type": "message", "role": "user", "content": content}));
                }
                Role::Assistant => items.extend(assistant_items(m)),
                Role::Tool => {
                    let id = m.tool_call_id.as_ref().ok_or_else(|| NexuraError::Validation("tool message requires tool_call_id".into()))?;
                    items.push(json!({"type": "function_call_output", "call_id": id, "output": m.text()}));
                }
            }
        }
        let mut body = Map::new();
        // Providers whose spec sets `force_store_false` never store, whatever `with_store` says.
        let store = self.store && !self.client.config.spec.as_ref().is_some_and(|s| s.special_handling_for(&self.model).force_store_false);
        body.insert("model".into(), json!(self.model));
        body.insert("input".into(), Value::Array(items));
        body.insert("store".into(), json!(store));
        if !instructions.is_empty() {
            body.insert("instructions".into(), json!(instructions.join("\n\n")));
        }
        if stream {
            body.insert("stream".into(), json!(true));
        }
        if !req.tools.is_empty() {
            let tools: Vec<Value> = req
                .tools
                .iter()
                .map(|t| {
                    let mut o = json!({"type": "function", "name": t.name, "parameters": t.parameters, "strict": t.strict.unwrap_or(false)});
                    if !t.description.is_empty() {
                        o["description"] = json!(t.description);
                    }
                    o
                })
                .collect();
            body.insert("tools".into(), Value::Array(tools));
            if let Some(tc) = &req.tool_choice {
                body.insert(
                    "tool_choice".into(),
                    match tc {
                        ToolChoice::Auto => json!("auto"),
                        ToolChoice::Required => json!("required"),
                        ToolChoice::None => json!("none"),
                        ToolChoice::Tool(n) => json!({"type": "function", "name": n}),
                    },
                );
            }
            if let Some(p) = req.parallel_tool_calls {
                body.insert("parallel_tool_calls".into(), json!(p));
            }
        }
        if let Some(schema) = &req.schema {
            body.insert(
                "text".into(),
                json!({"format": {
                    "type": "json_schema",
                    "name": req.schema_name.as_deref().unwrap_or("output_schema"),
                    "schema": schema,
                    "strict": strict_compatible(schema),
                }}),
            );
        }
        if let Some(n) = req.max_tokens {
            body.insert("max_output_tokens".into(), json!(n));
        }
        if let Some(t) = req.temperature {
            body.insert("temperature".into(), json!(t));
        }
        if let Some(t) = req.top_p {
            body.insert("top_p".into(), json!(t));
        }
        if let Some(e) = &req.reasoning_effort {
            body.insert("reasoning".into(), json!({"effort": e}));
            if !store {
                body.insert("include".into(), json!(["reasoning.encrypted_content"]));
            }
        }
        if let Some(u) = &req.user {
            body.insert("user".into(), json!(u));
        }
        if !req.stop_sequences.is_empty()
            || req.seed.is_some()
            || req.presence_penalty.is_some()
            || req.frequency_penalty.is_some()
            || req.thinking_budget_tokens.is_some()
            || req.top_k.is_some()
        {
            tracing::debug!("stop/seed/penalties/top_k/thinking budget are not supported by the Responses API and were ignored");
        }
        for key in &self.client.config.dropped_params {
            body.remove(key);
        }
        merge_extra(&mut body, &req.extra);
        Ok(Value::Object(body))
    }

    fn http_request(&self, req: &GenerationRequest, body: &Value, stream: bool) -> nexura_core::http::HttpRequest {
        self.client.post(self.client.config.responses_url(), body, stream, &req.extra_headers, req.timeout)
    }

    fn check(&self, req: &GenerationRequest) -> Result<()> {
        req.validate_for(self.provider(), &self.client.config.capabilities)
    }
}

fn assistant_text_item(text: &str) -> Value {
    json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]})
}

fn as_input_item(item: &Value) -> Value {
    let mut out = item.clone();
    if out.get("type").and_then(Value::as_str) == Some("reasoning") {
        if let Some(o) = out.as_object_mut() {
            o.remove("status");
        }
    }
    out
}

fn assistant_items(m: &Message) -> Vec<Value> {
    let text = m.content.as_deref().filter(|c| !c.is_empty());
    let call_ids: HashSet<&str> = m.tool_calls.iter().map(|t| t.id.as_str()).collect();
    if let Some(stored) = m.provider_data.as_ref().and_then(|d| d.get(OPENAI_OUTPUT_ITEMS_KEY)).and_then(Value::as_array) {
        let stored_calls: Vec<&Value> = stored.iter().filter(|i| i.get("type").and_then(Value::as_str) == Some("function_call")).collect();
        let stored_ids: HashSet<&str> = stored_calls.iter().filter_map(|i| i.get("call_id").and_then(Value::as_str)).collect();
        if !stored.is_empty() && stored_ids == call_ids {
            let mut out: Vec<Value> =
                stored.iter().filter(|i| i.get("type").and_then(Value::as_str) == Some("reasoning")).map(as_input_item).collect();
            if let Some(t) = text {
                out.push(assistant_text_item(t));
            }
            out.extend(stored_calls.into_iter().map(as_input_item));
            return out;
        }
    }
    let mut out = Vec::new();
    if let Some(t) = text {
        out.push(assistant_text_item(t));
    }
    for tc in &m.tool_calls {
        out.push(json!({"type": "function_call", "call_id": tc.id, "name": tc.name, "arguments": tc.arguments_string()}));
    }
    out
}

fn bad(provider: &str, msg: impl Into<String>) -> NexuraError {
    NexuraError::ProviderResponse { provider: provider.into(), message: msg.into() }
}

fn finish_reason(status: Option<&str>, reason: Option<&str>, has_calls: bool) -> String {
    if status == Some("incomplete") {
        return match reason {
            Some("max_output_tokens") => "length".into(),
            Some("content_filter") => "content_filter".into(),
            Some(other) => other.to_string(),
            None => "incomplete".into(),
        };
    }
    if has_calls { "tool_calls".into() } else { "stop".into() }
}

fn kept_items(output: &[Value]) -> Vec<Value> {
    output
        .iter()
        .filter(|i| matches!(i.get("type").and_then(Value::as_str), Some("reasoning" | "function_call")))
        .cloned()
        .collect()
}

/// Parse a non-streaming Responses reply.
pub(crate) fn parse_responses(provider: &str, secrets: &[&str], v: &Value) -> Result<ModelResponse> {
    let status = v.get("status").and_then(Value::as_str);
    if status == Some("failed") {
        let err = v.get("error").cloned().unwrap_or(Value::Null);
        return Err(failed_error(provider, secrets, &err));
    }
    let output = v.get("output").and_then(Value::as_array).ok_or_else(|| bad(provider, "reply has no output list"))?;
    let mut texts: Vec<&str> = Vec::new();
    let mut refusals: Vec<&str> = Vec::new();
    let mut calls: Vec<ToolCall> = Vec::new();
    let mut seen = HashSet::new();
    for item in output {
        match item.get("type").and_then(Value::as_str) {
            Some("message") => {
                for part in item.get("content").and_then(Value::as_array).into_iter().flatten() {
                    match part.get("type").and_then(Value::as_str) {
                        Some("output_text") => texts.push(part.get("text").and_then(Value::as_str).unwrap_or("")),
                        Some("refusal") => refusals.push(part.get("refusal").and_then(Value::as_str).unwrap_or("")),
                        _ => {}
                    }
                }
            }
            Some("function_call") => {
                let id = item.get("call_id").and_then(Value::as_str).filter(|s| !s.is_empty()).ok_or_else(|| bad(provider, "function call ids must be nonempty"))?;
                if !seen.insert(id.to_string()) {
                    return Err(bad(provider, "function call ids must be unique"));
                }
                let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                let (arguments, raw) = match item.get("arguments") {
                    Some(Value::String(s)) if !s.trim().is_empty() => {
                        (serde_json::from_str::<Value>(s).map_err(|_| bad(provider, "malformed function call arguments"))?, s.clone())
                    }
                    Some(o @ Value::Object(_)) => (o.clone(), o.to_string()),
                    _ => (json!({}), "{}".to_string()),
                };
                if !arguments.is_object() {
                    return Err(bad(provider, "function call arguments must be a JSON object"));
                }
                calls.push(ToolCall { id: id.to_string(), name: name.to_string(), arguments, raw_arguments: Some(raw) });
            }
            _ => {}
        }
    }
    let reason = v.get("incomplete_details").and_then(|d| d.get("reason")).and_then(Value::as_str);
    let mut finish = finish_reason(status, reason, !calls.is_empty());
    let mut content = if texts.is_empty() { None } else { Some(texts.concat()) };
    if !refusals.is_empty() {
        content = Some(format!("Model Refusal: {}", refusals.concat()));
        finish = "refusal".into();
    }
    if content.is_none() && calls.is_empty() {
        if reason == Some("content_filter") {
            return Err(NexuraError::ProviderContentFilter {
                provider: provider.into(),
                message: "the content filter withheld the answer (incomplete_details.reason: content_filter)".into(),
            });
        }
        if status != Some("incomplete") {
            return Err(bad(provider, "reply has neither text nor calls"));
        }
    }
    let keep = kept_items(output);
    let has_calls = !calls.is_empty();
    let mut message = Message::assistant_tool_calls(content, calls);
    if has_calls && !keep.is_empty() {
        message.provider_data = Some(json!({ OPENAI_OUTPUT_ITEMS_KEY: keep }));
    }
    Ok(ModelResponse {
        message,
        usage: v.get("usage").filter(|u| u.is_object()).map(responses_usage),
        finish_reason: Some(finish),
        response_id: v.get("id").and_then(Value::as_str).map(str::to_string),
        response_model: v.get("model").and_then(Value::as_str).map(str::to_string),
    })
}

fn failed_error(provider: &str, secrets: &[&str], err: &Value) -> NexuraError {
    let msg = err.get("message").and_then(Value::as_str).unwrap_or("no message");
    let wrapped = json!({"code": err.get("code").cloned().unwrap_or(Value::Null), "message": format!("response failed: {msg}")});
    error_from_payload(provider, &wrapped, secrets)
}

#[derive(Default)]
struct ResponsesStreamState {
    index_of_item: HashMap<String, usize>,
    args_seen: HashSet<usize>,
    refusal: String,
    terminal: bool,
}

impl ResponsesStreamState {
    fn on_event(&mut self, provider: &str, secrets: &[&str], sse_name: Option<&str>, data: &str) -> Result<Vec<StreamDelta>> {
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(Vec::new());
        }
        let ev: Value = serde_json::from_str(data).map_err(|_| bad(provider, "malformed SSE JSON event"))?;
        if !ev.is_object() {
            return Err(bad(provider, "malformed stream event"));
        }
        let kind = ev.get("type").and_then(Value::as_str).or(sse_name).unwrap_or("");
        let str_field = |k: &str| ev.get(k).and_then(Value::as_str).unwrap_or("");
        let out_index = ev.get("output_index").and_then(Value::as_u64).map(|i| i as usize);
        let mut out = Vec::new();
        match kind {
            "error" => {
                let wrapped = json!({"code": ev.get("code").cloned().unwrap_or(Value::Null), "message": ev.get("message").cloned().unwrap_or(Value::Null)});
                return Err(error_from_payload(provider, &wrapped, secrets));
            }
            "response.output_text.delta" => out.push(StreamDelta::TextDelta { text: str_field("delta").to_string() }),
            "response.refusal.delta" => self.refusal.push_str(str_field("delta")),
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                let t = str_field("delta");
                if !t.is_empty() {
                    out.push(StreamDelta::ThinkingDelta { text: t.to_string(), signature: None });
                }
            }
            "response.output_item.added" => {
                let item = ev.get("item").cloned().unwrap_or(Value::Null);
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    let index = out_index.unwrap_or(0);
                    if let Some(id) = item.get("id").and_then(Value::as_str) {
                        self.index_of_item.insert(id.to_string(), index);
                    }
                    let args = item.get("arguments").and_then(Value::as_str).filter(|s| !s.is_empty());
                    if args.is_some() {
                        self.args_seen.insert(index);
                    }
                    out.push(StreamDelta::ToolCallDelta {
                        index,
                        id: item.get("call_id").and_then(Value::as_str).map(str::to_string),
                        name: item.get("name").and_then(Value::as_str).map(str::to_string),
                        arguments_delta: args.map(str::to_string),
                    });
                }
            }
            "response.function_call_arguments.delta" => {
                let index = out_index.or_else(|| self.index_of_item.get(str_field("item_id")).copied()).unwrap_or(0);
                self.args_seen.insert(index);
                out.push(StreamDelta::ToolCallDelta { index, id: None, name: None, arguments_delta: Some(str_field("delta").to_string()) });
            }
            "response.output_item.done" => {
                let item = ev.get("item").cloned().unwrap_or(Value::Null);
                let index = out_index.unwrap_or(0);
                if item.get("type").and_then(Value::as_str) == Some("function_call") && !self.args_seen.contains(&index) {
                    // A server that only sends the arguments on the final item.
                    self.args_seen.insert(index);
                    let args = item.get("arguments").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or("{}");
                    out.push(StreamDelta::ToolCallDelta {
                        index,
                        id: item.get("call_id").and_then(Value::as_str).map(str::to_string),
                        name: item.get("name").and_then(Value::as_str).map(str::to_string),
                        arguments_delta: Some(args.to_string()),
                    });
                }
            }
            "response.completed" | "response.incomplete" => {
                self.terminal = true;
                let body = ev.get("response").cloned().unwrap_or(Value::Null);
                let output: Vec<Value> = body.get("output").and_then(Value::as_array).cloned().unwrap_or_default();
                let has_calls = output.iter().any(|i| i.get("type").and_then(Value::as_str) == Some("function_call"));
                if has_calls {
                    out.push(StreamDelta::ProviderData { key: OPENAI_OUTPUT_ITEMS_KEY.into(), value: Value::Array(kept_items(&output)) });
                }
                let reason = body.get("incomplete_details").and_then(|d| d.get("reason")).and_then(Value::as_str);
                let mut finish = finish_reason(body.get("status").and_then(Value::as_str), reason, has_calls);
                if !self.refusal.is_empty() {
                    out.push(StreamDelta::TextDelta { text: format!("Model Refusal: {}", self.refusal) });
                    finish = "refusal".into();
                }
                if let Some(u) = body.get("usage").filter(|u| u.is_object()) {
                    out.push(StreamDelta::Usage { usage: responses_usage(u) });
                }
                out.push(StreamDelta::Finish {
                    reason: Some(finish),
                    response_id: body.get("id").and_then(Value::as_str).map(str::to_string),
                    response_model: body.get("model").and_then(Value::as_str).map(str::to_string),
                });
            }
            "response.failed" => {
                let body = ev.get("response").cloned().unwrap_or(Value::Null);
                let err = body.get("error").cloned().unwrap_or(Value::Null);
                return Err(failed_error(provider, secrets, &err));
            }
            _ => {}
        }
        Ok(out)
    }
}

#[async_trait]
impl ChatModel for OpenAIResponses {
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
        if !v.is_object() {
            return Err(bad(self.provider(), "reply must be a JSON object"));
        }
        let secrets = self.client.redact_list();
        let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        parse_responses(self.provider(), &refs, &v)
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
            let mut state = ResponsesStreamState::default();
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
                for d in state.on_event(&provider, &refs, ev.event.as_deref(), &ev.data)? {
                    yield d;
                }
                if state.terminal {
                    break;
                }
            }
            if !state.terminal {
                Err(bad(&provider, "stream ended before completion"))?;
            }
        }))
    }
}

#[cfg(test)]
mod tests;
