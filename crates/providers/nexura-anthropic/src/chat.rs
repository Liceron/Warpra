//! [`AnthropicChat`]: the [`ChatModel`] implementation over `POST {base}/v1/messages`.

use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{sse_stream, HttpRequest, HttpResponse, SseEvent};
use nexura_core::message::ModelResponse;
use nexura_core::model::{BoxDeltaStream, ChatModel, GenerationRequest, ProviderCapabilities, StreamDelta};
use serde_json::Value;

use crate::config::{AnthropicConfig, ANTHROPIC_VERSION};
use crate::error::{from_http_error, PROVIDER};
use crate::request::{self, BuiltRequest, SchemaMode, THINKING_KEY};
use crate::response::{parse_response, unwrap_output_text};
use crate::vertex::{VertexConfig, VERTEX_ANTHROPIC_VERSION};
use crate::stream::StreamState;

/// Anthropic Messages API chat model.
///
/// Endpoint: `POST {base_url}/v1/messages` with headers `x-api-key`, `anthropic-version:
/// 2023-06-01` and an optional `anthropic-beta` list
/// (<https://docs.anthropic.com/en/api/messages>).
#[derive(Debug, Clone)]
pub struct AnthropicChat {
    cfg: AnthropicConfig,
    model_id: String,
    vertex: Option<VertexConfig>,
}

impl AnthropicChat {
    /// Create a model from a finished configuration.
    pub fn new(cfg: AnthropicConfig) -> Self {
        let model_id = format!("anthropic:{}", cfg.model);
        Self { cfg, model_id, vertex: None }
    }

    /// Claude on Vertex AI: `rawPredict` / `streamRawPredict` under
    /// `publishers/anthropic/models/{model}`, `anthropic_version: "vertex-2023-10-16"` in the body
    /// (no `model` field), `Authorization: Bearer` from `vertex.tokens`. `cfg.api_key` and
    /// `cfg.base_url` are ignored; model, betas, headers, timeout, max tokens and transport apply.
    /// Model ids may carry an `@version` suffix (`claude-sonnet-4-5@20250929`).
    pub fn new_vertex(cfg: AnthropicConfig, vertex: VertexConfig) -> Self {
        let model_id = format!("vertex_anthropic:{}", cfg.model);
        Self { cfg, model_id, vertex: Some(vertex) }
    }

    /// The Vertex target when built with [`new_vertex`](Self::new_vertex).
    pub fn vertex_config(&self) -> Option<&VertexConfig> {
        self.vertex.as_ref()
    }

    /// Shortcut: default config for `model`, key from `ANTHROPIC_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::new(AnthropicConfig::builder(model).build()?))
    }

    /// The configuration in use.
    pub fn config(&self) -> &AnthropicConfig {
        &self.cfg
    }

    fn url(&self, stream: bool) -> String {
        match &self.vertex {
            Some(v) => v.model_url(&self.cfg.model, stream),
            None => format!("{}/v1/messages", self.cfg.base_url),
        }
    }

    fn headers(&self, built: &BuiltRequest, req: &GenerationRequest, stream: bool, bearer: Option<&str>) -> Vec<(String, String)> {
        let mut headers: Vec<(String, String)> = Vec::new();
        if let Some(t) = bearer {
            headers.push(("authorization".into(), format!("Bearer {t}")));
        } else {
            if let Some(k) = &self.cfg.api_key {
                headers.push(("x-api-key".into(), k.clone()));
            }
            headers.push(("anthropic-version".into(), ANTHROPIC_VERSION.into()));
        }
        if stream {
            headers.push(("accept".into(), "text/event-stream".into()));
        }
        let mut betas: Vec<String> = Vec::new();
        for b in self.cfg.betas.iter().chain(built.required_betas.iter()) {
            if !betas.contains(b) {
                betas.push(b.clone());
            }
        }
        if !betas.is_empty() {
            headers.push(("anthropic-beta".into(), betas.join(",")));
        }
        // Config headers, then per-request headers, override earlier values of the same name.
        for (k, v) in self.cfg.extra_headers.iter().chain(req.extra_headers.iter()) {
            headers.retain(|(n, _)| !n.eq_ignore_ascii_case(k));
            headers.push((k.clone(), v.clone()));
        }
        headers
    }

    /// Returns the response and the credential to redact from streamed errors.
    async fn post(&self, built: &BuiltRequest, req: &GenerationRequest, ctx: &ExecutionContext, stream: bool) -> Result<(HttpResponse, Option<String>)> {
        let timeout: Duration = req.timeout.unwrap_or(self.cfg.timeout);
        let (bearer, body) = match &self.vertex {
            Some(v) => {
                let token = v.tokens.token().await?;
                let mut body = built.body.clone();
                if let Some(o) = body.as_object_mut() {
                    o.remove("model");
                    o.insert("anthropic_version".into(), Value::String(VERTEX_ANTHROPIC_VERSION.into()));
                }
                (Some(token), body)
            }
            None => (None, built.body.clone()),
        };
        let secret = bearer.clone().or_else(|| self.cfg.api_key.clone());
        let mut http = HttpRequest::post(self.url(stream)).json(&body).timeout(Some(timeout));
        for (k, v) in self.headers(built, req, stream, bearer.as_deref()) {
            http = http.header(k, v);
        }
        let resp = tokio::select! {
            biased;
            () = ctx.cancel.cancelled() => return Err(NexuraError::Cancelled),
            r = self.cfg.transport.send(http) => r?,
        };
        if resp.is_success() {
            return Ok((resp, secret));
        }
        let status = resp.status;
        let retry_after = resp.retry_after();
        // The status alone still yields a typed error when the body cannot be read.
        let body = resp.text().await.unwrap_or_default();
        Err(from_http_error(status, retry_after, &body, secret.as_deref()))
    }
}

/// Wrapped native structured output holds text until the end and sends the unwrapped JSON.
fn post_process(held: &mut Option<String>, d: StreamDelta, out: &mut Vec<StreamDelta>) {
    let Some(buf) = held.as_mut() else {
        out.push(d);
        return;
    };
    match d {
        StreamDelta::TextDelta { text } => buf.push_str(&text),
        StreamDelta::Finish { .. } => {
            let text = unwrap_output_text(&std::mem::take(buf));
            *held = None;
            if !text.is_empty() {
                out.push(StreamDelta::TextDelta { text });
            }
            out.push(d);
        }
        other => out.push(other),
    }
}

fn flush_held(held: &mut Option<String>, out: &mut Vec<StreamDelta>) {
    if let Some(buf) = held.take() {
        let text = unwrap_output_text(&buf);
        if !text.is_empty() {
            out.push(StreamDelta::TextDelta { text });
        }
    }
}

fn deltas_from_response(resp: ModelResponse) -> Vec<StreamDelta> {
    let mut out = Vec::new();
    if let Some(t) = resp.message.content.as_deref().filter(|t| !t.is_empty()) {
        out.push(StreamDelta::TextDelta { text: t.to_string() });
    }
    if let Some(thinking) = resp.message.provider_data.as_ref().and_then(|pd| pd.get(THINKING_KEY)) {
        out.push(StreamDelta::ProviderData { key: THINKING_KEY.into(), value: thinking.clone() });
    }
    for (index, call) in resp.message.tool_calls.iter().enumerate() {
        out.push(StreamDelta::ToolCallDelta {
            index,
            id: Some(call.id.clone()),
            name: Some(call.name.clone()),
            arguments_delta: Some(call.arguments_string()),
        });
    }
    if let Some(usage) = resp.usage {
        out.push(StreamDelta::Usage { usage });
    }
    out.push(StreamDelta::Finish {
        reason: resp.finish_reason,
        response_id: resp.response_id,
        response_model: resp.response_model,
    });
    out
}

#[async_trait]
impl ChatModel for AnthropicChat {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities::full_chat()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        ctx.check_cancelled()?;
        let built = request::build(&self.cfg, &request, false)?;
        let (resp, _) = self.post(&built, &request, ctx, false).await?;
        let data: Value = resp.json().await.map_err(|e| NexuraError::ProviderResponse {
            provider: PROVIDER.into(),
            message: format!("failed to read Anthropic JSON response: {e}"),
        })?;
        parse_response(&data, built.plan.as_ref())
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        ctx.check_cancelled()?;
        let plan = request::resolve_schema_plan(&self.cfg, &request)?;
        if plan.as_ref().is_some_and(|p| p.mode == SchemaMode::Tool) {
            // A forced tool call cannot be streamed as answer text: send one whole response.
            let whole = self.generate(request, ctx).await?;
            let deltas: Vec<Result<StreamDelta>> = deltas_from_response(whole).into_iter().map(Ok).collect();
            return Ok(Box::pin(futures::stream::iter(deltas)));
        }
        let built = request::build(&self.cfg, &request, true)?;
        let (resp, secret) = self.post(&built, &request, ctx, true).await?;
        let wrapped_native = plan.as_ref().is_some_and(|p| p.mode == SchemaMode::Native && p.wrapped);
        let api_key = secret;
        let cancel = ctx.cancel.clone();

        Ok(Box::pin(async_stream::try_stream! {
            let mut events = sse_stream(resp.body);
            let mut state = StreamState::new(api_key);
            let mut held: Option<String> = if wrapped_native { Some(String::new()) } else { None };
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
                let mut out = Vec::new();
                for d in state.handle(event.event.as_deref(), &value)? {
                    post_process(&mut held, d, &mut out);
                }
                for d in out {
                    yield d;
                }
                if state.is_finished() {
                    break;
                }
            }
            let mut out = Vec::new();
            for d in state.finish_at_eof()? {
                post_process(&mut held, d, &mut out);
            }
            flush_held(&mut held, &mut out);
            for d in out {
                yield d;
            }
        }))
    }
}
