//! Vertex AI Model-as-a-Service chat over the OpenAI-compatible endpoint.
//!
//! Llama, DeepSeek, Qwen, gpt-oss, MiniMax, Kimi, GLM and Gemma partner/open models are served at
//! `POST https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi/chat/completions`
//! with the OpenAI chat body (`model` = `publisher/model-maas`, e.g. `meta/llama-3.3-70b-instruct-maas`),
//! `Authorization: Bearer <access token>` and OpenAI SSE streaming. Docs:
//! <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/maas/call-open-model-apis>.
//!
//! The wire format is delegated to [`nexura_openai::OpenAIChat`] (a workspace crate that depends only
//! on `nexura-core`, so no cycle); a fresh access token is fetched for every call so refreshes work.

use async_trait::async_trait;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::DynTransport;
use nexura_core::message::ModelResponse;
use nexura_core::model::{BoxDeltaStream, ChatModel, GenerationRequest, ProviderCapabilities};
use nexura_openai::{MaxTokensField, OpenAIChat, OpenAIConfig};

use crate::config::GeminiConfig;

/// Provider label used in errors and model ids.
pub const MAAS_PROVIDER: &str = "vertex_maas";

/// Model-id prefixes LiteLLM routes to the OpenAI-compatible MaaS endpoint.
const MAAS_PREFIXES: &[&str] = &["meta/", "deepseek-ai/", "qwen/", "openai/gpt-oss-", "minimaxai/", "moonshotai/", "zai-org/", "google/gemma-"];

/// True when `model` (without a `vertex_ai/` prefix) is served by the OpenAI-compatible MaaS endpoint.
pub fn is_openapi_maas_model(model: &str) -> bool {
    let m = model.strip_prefix("vertex_ai/").unwrap_or(model);
    MAAS_PREFIXES.iter().any(|p| m.starts_with(p))
}

/// Scheme+host for `location`: `global` -> `aiplatform.googleapis.com`; `us`/`eu` ->
/// `aiplatform.{geo}.rep.googleapis.com`; else `{location}-aiplatform.googleapis.com`.
pub fn vertex_host_url(location: &str) -> String {
    match location {
        "global" => "https://aiplatform.googleapis.com".into(),
        "us" | "eu" => format!("https://aiplatform.{location}.rep.googleapis.com"),
        l => format!("https://{l}-aiplatform.googleapis.com"),
    }
}

/// [`ChatModel`] for Vertex AI MaaS models over the OpenAI-compatible endpoint.
#[derive(Clone)]
pub struct VertexMaasChat {
    model: String,
    model_id: String,
    config: GeminiConfig,
    transport: DynTransport,
    base: String,
}

impl std::fmt::Debug for VertexMaasChat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VertexMaasChat").field("model_id", &self.model_id).field("base", &self.base).finish_non_exhaustive()
    }
}

impl VertexMaasChat {
    /// `model` is the full MaaS id (`meta/llama-3.3-70b-instruct-maas`); `config` must be a Vertex
    /// config ([`GeminiConfig::vertex`]); AI Studio configs are rejected.
    pub fn new(model: impl Into<String>, config: GeminiConfig, transport: DynTransport) -> Result<Self> {
        let model = model.into();
        let model = model.strip_prefix("vertex_ai/").unwrap_or(&model).to_string();
        if model.trim().is_empty() {
            return Err(NexuraError::Config("vertex_maas: model name is empty".into()));
        }
        let Some(target) = config.vertex.as_ref() else {
            return Err(NexuraError::Config("vertex_maas requires a Vertex AI config (GeminiConfig::vertex)".into()));
        };
        let base = format!("{}/v1/projects/{}/locations/{}/endpoints/openapi", vertex_host_url(&target.location), target.project, target.location);
        Ok(Self { model_id: format!("{MAAS_PROVIDER}:{model}"), model, config, transport, base })
    }

    /// Override the endpoint base (everything before `/chat/completions`), for private endpoints.
    pub fn with_base_url(mut self, base: impl Into<String>) -> Self {
        self.base = base.into().trim_end_matches('/').to_string();
        self
    }

    /// The `.../endpoints/openapi` base URL in use.
    pub fn base_url(&self) -> &str {
        &self.base
    }

    async fn inner(&self) -> Result<OpenAIChat> {
        let provider = self
            .config
            .token_provider()
            .ok_or_else(|| NexuraError::Config("vertex_maas requires a Vertex AI config".into()))?;
        let token = provider.token().await?;
        let mut cfg = OpenAIConfig::generic(&self.base).with_api_key(token).with_max_tokens_field(MaxTokensField::MaxTokens);
        cfg.provider = MAAS_PROVIDER.into();
        cfg = cfg.with_timeout(Some(self.config.timeout));
        if let Some(q) = &self.config.quota_project {
            cfg = cfg.with_header("x-goog-user-project", q.clone());
        }
        for (k, v) in &self.config.extra_headers {
            cfg = cfg.with_header(k.clone(), v.clone());
        }
        Ok(OpenAIChat::new(cfg, self.model.clone()).with_transport(self.transport.clone()))
    }
}

#[async_trait]
impl ChatModel for VertexMaasChat {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn capabilities(&self) -> ProviderCapabilities {
        OpenAIChat::new(OpenAIConfig::generic(&self.base), self.model.clone()).capabilities()
    }

    async fn generate(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<ModelResponse> {
        ctx.check_cancelled()?;
        self.inner().await?.generate(request, ctx).await
    }

    async fn stream(&self, request: GenerationRequest, ctx: &ExecutionContext) -> Result<BoxDeltaStream> {
        ctx.check_cancelled()?;
        self.inner().await?.stream(request, ctx).await
    }
}
