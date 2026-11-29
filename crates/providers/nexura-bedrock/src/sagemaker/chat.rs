//! [`SageMakerChat`] (`sagemaker_chat`): OpenAI-compatible / Messages-API containers (HF TGI
//! `/v1/chat/completions` payloads, vLLM, LMI) behind `InvokeEndpoint`.
//!
//! The OpenAI chat body and response/stream parsing come from [`nexura_openai::OpenAIChat`]; this module
//! plugs in a transport that rewrites the call to the signed SageMaker invocation
//! (`/endpoints/{name}/invocations` or `.../invocations-response-stream`) and decodes the AWS event
//! stream back into SSE. `model` is dropped from the body unless an `hf_model_name` is set (then it
//! is sent as `model`), matching LiteLLM. Container error bodies, event-stream exceptions and in-band
//! `{"error":...}` records are mapped with the provider label `sagemaker_chat`/`sagemaker`.

use async_trait::async_trait;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{HttpRequest, HttpResponse, HttpTransport};
use nexura_core::message::ModelResponse;
use nexura_core::model::{BoxDeltaStream, ChatModel, GenerationRequest, ProviderCapabilities};
use nexura_openai::{MaxTokensField, OpenAIChat, OpenAIConfig};
use serde_json::Value;
use std::sync::Arc;

use super::config::SageMakerConfig;
use super::wire::{payload_stream, sse_reframe};

/// Provider label (model ids and errors).
pub const CHAT_PROVIDER: &str = "sagemaker_chat";

struct SageMakerTransport {
    cfg: SageMakerConfig,
    hf_model_name: Option<String>,
}

#[async_trait]
impl HttpTransport for SageMakerTransport {
    async fn send(&self, req: HttpRequest) -> Result<HttpResponse> {
        let stream = req.header_value("accept").is_some_and(|a| a.contains("event-stream"));
        let mut body: Value = req.json_body().ok_or_else(|| NexuraError::Serialization("sagemaker_chat: request body is not JSON".into()))?;
        if let Some(o) = body.as_object_mut() {
            match &self.hf_model_name {
                Some(m) => o.insert("model".into(), Value::String(m.clone())),
                None => o.remove("model"),
            };
        }
        // Per-request extra headers (anything that is not transport framing or auth) are forwarded.
        let extra: Vec<(String, String)> = req
            .headers
            .iter()
            .filter(|(k, _)| !matches!(k.to_ascii_lowercase().as_str(), "accept" | "content-type" | "authorization" | "content-length" | "host"))
            .cloned()
            .collect();
        let resp = self.cfg.invoke(stream, serde_json::to_vec(&body)?, &extra, req.timeout, None).await?;
        if !stream {
            return Ok(resp);
        }
        let body = sse_reframe(payload_stream(resp.body, super::wire::PROVIDER));
        let mut headers = resp.headers;
        headers.retain(|(k, _)| !k.eq_ignore_ascii_case("content-type"));
        headers.push(("content-type".into(), "text/event-stream".into()));
        Ok(HttpResponse { status: resp.status, headers, body })
    }
}

/// OpenAI-compatible SageMaker chat model.
#[derive(Clone)]
pub struct SageMakerChat {
    inner: OpenAIChat,
    model_id: String,
}

impl std::fmt::Debug for SageMakerChat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SageMakerChat").field("model_id", &self.model_id).finish_non_exhaustive()
    }
}

impl SageMakerChat {
    /// Chat model for the endpoint in `cfg`. `hf_model_name`, when given, is sent as `model`.
    pub fn new(cfg: SageMakerConfig, hf_model_name: Option<String>) -> Self {
        let model_id = format!("{CHAT_PROVIDER}:{}", cfg.endpoint_name);
        let mut oc = OpenAIConfig::generic(cfg.endpoint_url()).with_max_tokens_field(MaxTokensField::MaxTokens);
        oc.provider = CHAT_PROVIDER.into();
        let name = hf_model_name.clone().unwrap_or_default();
        let transport = Arc::new(SageMakerTransport { cfg, hf_model_name });
        Self { inner: OpenAIChat::new(oc, name).with_transport(transport), model_id }
    }

    /// The exact OpenAI body that is built before SageMaker rewriting (`model` still present).
    pub fn build_body(&self, req: &GenerationRequest, stream: bool) -> Result<Value> {
        self.inner.build_body(req, stream)
    }
}

#[async_trait]
impl ChatModel for SageMakerChat {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        self.inner.generate(request, ctx).await
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        self.inner.stream(request, ctx).await
    }
}
