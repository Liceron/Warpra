//! [`SageMakerCompletion`] (`sagemaker`): Hugging Face TGI style `inputs` / `parameters` payloads.
//!
//! Request: `{"inputs": "<prompt>", "parameters": {"temperature","top_p","top_k","max_new_tokens","stop","seed"}, "stream": true?}`.
//! Response: an object or list whose first element has `generation` or `generated_text`. Streaming
//! (`/invocations-response-stream`) yields TGI token records `{"token":{"text","special"},"details":...}`.
//! A zero temperature is raised to 0.01 (TGI rejects 0) and `max_new_tokens` is at least 1, as LiteLLM does.
//!
//! The messages are turned into one prompt string by a pluggable [`PromptFormatter`]. Hugging Face
//! `chat_template` rendering (Jinja) is not available in Rust; supply a formatter matching the
//! model, or use [`chatml_prompt`] / [`plain_prompt`].

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::message::{Message, ModelResponse, Role, Usage};
use nexura_core::model::{BoxDeltaStream, ChatModel, GenerationRequest, ProviderCapabilities, StreamDelta};
use serde_json::{json, Map, Value};

use super::config::SageMakerConfig;
use super::wire::{classify, payload_stream, record_error, RecordBuffer, PROVIDER};

/// Turns chat messages into the single prompt string sent as `inputs`.
pub type PromptFormatter = Arc<dyn Fn(&[Message]) -> String + Send + Sync>;

/// Role-tagged plain text: `System: ...\nUser: ...\nAssistant:` (default).
pub fn plain_prompt(messages: &[Message]) -> String {
    let mut out = String::new();
    for m in messages {
        let tag = match m.role {
            Role::System => "System",
            Role::User => "User",
            Role::Assistant => "Assistant",
            Role::Tool => "Tool",
        };
        out.push_str(tag);
        out.push_str(": ");
        out.push_str(m.text());
        out.push('\n');
    }
    out.push_str("Assistant:");
    out
}

/// ChatML (`<|im_start|>role\n...<|im_end|>`), ending with an open assistant turn.
pub fn chatml_prompt(messages: &[Message]) -> String {
    let mut out = String::new();
    for m in messages {
        out.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role.as_str(), m.text()));
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

/// TGI-style SageMaker chat model.
#[derive(Clone)]
pub struct SageMakerCompletion {
    cfg: SageMakerConfig,
    model_id: String,
    formatter: PromptFormatter,
}

impl std::fmt::Debug for SageMakerCompletion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SageMakerCompletion").field("model_id", &self.model_id).finish_non_exhaustive()
    }
}

impl SageMakerCompletion {
    /// Model for the endpoint in `cfg` using [`plain_prompt`].
    pub fn new(cfg: SageMakerConfig) -> Self {
        Self { model_id: format!("sagemaker:{}", cfg.endpoint_name), cfg, formatter: Arc::new(plain_prompt) }
    }

    /// Replace the prompt formatter.
    pub fn with_prompt_formatter(mut self, f: impl Fn(&[Message]) -> String + Send + Sync + 'static) -> Self {
        self.formatter = Arc::new(f);
        self
    }

    /// Exact request body for `req` (public for inspection).
    pub fn build_body(&self, req: &GenerationRequest, stream: bool) -> Value {
        let mut p = Map::new();
        if let Some(t) = req.temperature {
            p.insert("temperature".into(), json!(if t == 0.0 { 0.01 } else { t }));
        }
        if let Some(v) = req.top_p {
            p.insert("top_p".into(), json!(v));
        }
        if let Some(v) = req.top_k {
            p.insert("top_k".into(), json!(v));
        }
        if let Some(n) = req.max_tokens {
            p.insert("max_new_tokens".into(), json!(n.max(1)));
        }
        if !req.stop_sequences.is_empty() {
            p.insert("stop".into(), json!(req.stop_sequences));
        }
        if let Some(s) = req.seed {
            p.insert("seed".into(), json!(s));
        }
        let mut body = json!({"inputs": (self.formatter)(&req.messages), "parameters": Value::Object(p)});
        if stream {
            body["stream"] = json!(true);
        }
        body
    }

    fn bad(msg: impl Into<String>) -> NexuraError {
        NexuraError::ProviderResponse { provider: PROVIDER.into(), message: msg.into() }
    }
}

fn map_finish(reason: Option<&str>) -> String {
    match reason {
        Some("length") => "length".into(),
        Some("eos_token") | Some("stop_sequence") | Some("stop") | None => "stop".into(),
        Some(other) => other.into(),
    }
}

#[async_trait]
impl ChatModel for SageMakerCompletion {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities { can_generate: true, can_stream: true, can_embed: false, can_tools: false, can_structured_output: false, can_multimodal: false, reports_usage: false }
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        ctx.check_cancelled()?;
        let body = self.build_body(&request, false);
        let prompt = body["inputs"].as_str().unwrap_or_default().to_string();
        let extra: Vec<(String, String)> = request.extra_headers.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let resp = self.cfg.invoke(false, serde_json::to_vec(&body)?, &extra, request.timeout, Some(ctx)).await?;
        let data = resp.json().await.map_err(|e| Self::bad(format!("failed to read response: {e}")))?;
        let first = data.as_array().and_then(|a| a.first()).unwrap_or(&data);
        if first.get("error").is_some() {
            return Err(record_error(PROVIDER, first));
        }
        let mut text = first
            .get("generation")
            .or_else(|| first.get("generated_text"))
            .and_then(Value::as_str)
            .ok_or_else(|| Self::bad("response has neither `generation` nor `generated_text`"))?
            .to_string();
        if text.starts_with(&prompt) && prompt.contains("<s>") {
            text = text[prompt.len()..].to_string();
        }
        let usage = first.pointer("/details/generated_tokens").and_then(Value::as_u64).map(|n| Usage { completion_tokens: Some(n), ..Default::default() });
        let finish = first.pointer("/details/finish_reason").and_then(Value::as_str);
        Ok(ModelResponse { message: Message::assistant(text), usage, finish_reason: Some(map_finish(finish)), response_id: None, response_model: None })
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        ctx.check_cancelled()?;
        let body = self.build_body(&request, true);
        let extra: Vec<(String, String)> = request.extra_headers.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let resp = self.cfg.invoke(true, serde_json::to_vec(&body)?, &extra, request.timeout, Some(ctx)).await?;
        let cancel = ctx.cancel.clone();
        Ok(Box::pin(async_stream::try_stream! {
            let mut parts = Box::pin(payload_stream(resp.body, PROVIDER));
            let mut records = RecordBuffer::new();
            let mut finish: Option<String> = None;
            let mut generated: Option<u64> = None;
            loop {
                let next = tokio::select! {
                    biased;
                    () = cancel.cancelled() => Some(Err(NexuraError::StreamCancelled("cancelled by caller".into()))),
                    c = parts.next() => c,
                };
                let Some(chunk) = next else { break };
                for rec in records.feed(&chunk?) {
                    if rec.get("error").is_some() || rec.get("object").and_then(Value::as_str) == Some("error") || rec.pointer("/token/error_msg").is_some_and(|v| !v.is_null()) {
                        Err(record_error(PROVIDER, &rec))?;
                    }
                    if rec.pointer("/details/finish_reason").and_then(Value::as_str) == Some("error") {
                        Err(classify(PROVIDER, None, 500, "SageMaker endpoint finished with finish_reason=error", None))?;
                    }
                    let tok = rec.get("token");
                    let text = tok.and_then(|t| t.get("text")).and_then(Value::as_str).unwrap_or("");
                    let special = tok.and_then(|t| t.get("special")).and_then(Value::as_bool).unwrap_or(false);
                    if text == "<|endoftext|>" {
                        finish.get_or_insert_with(|| "stop".into());
                    } else if !text.is_empty() && !special {
                        yield StreamDelta::TextDelta { text: text.to_string() };
                    }
                    if let Some(r) = rec.pointer("/details/finish_reason").and_then(Value::as_str) {
                        finish = Some(map_finish(Some(r)));
                    }
                    if let Some(n) = rec.pointer("/details/generated_tokens").and_then(Value::as_u64) {
                        generated = Some(n);
                    }
                }
            }
            records.finish()?;
            if let Some(n) = generated {
                yield StreamDelta::Usage { usage: Usage { completion_tokens: Some(n), ..Default::default() } };
            }
            yield StreamDelta::Finish { reason: Some(finish.unwrap_or_else(|| "stop".into())), response_id: None, response_model: None };
        }))
    }
}
