//! Connection configuration and provider presets.
//!
//! [`OpenAIConfig`] describes *where* and *how* to talk to an OpenAI-compatible endpoint
//! (base URL, auth style, extra headers, Azure routing, capabilities). Presets
//! ([`Preset`] and the named constructors such as [`OpenAIConfig::groq`]) fill in the
//! conventional base URL, auth header and honest capability set for each vendor.
//!
//! Endpoint facts come from each vendor's public OpenAI-compatibility documentation; see the
//! doc comment on every constructor. Nothing here performs I/O; API keys are only read from
//! the environment through [`OpenAIConfig::from_env`] / [`OpenAIConfig::from_env_with`].

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use nexura_core::{NexuraError, ProviderCapabilities, Result};

use crate::spec::ProviderSpec;

/// How the API key is attached to a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthStyle {
    /// `Authorization: Bearer <key>` (OpenAI and most compatible servers).
    Bearer,
    /// A custom header carrying the raw key, e.g. Sarvam's `api-subscription-key`.
    ApiKeyHeader(String),
    /// Azure OpenAI's `api-key: <key>` header.
    AzureApiKey,
    /// `Authorization: Token <key>` (oobabooga).
    Token,
}

/// Azure OpenAI routing: `{endpoint}/openai/deployments/{deployment}/...?api-version=...`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AzureConfig {
    /// Deployment name. When empty the model name given to the client is used.
    pub deployment: String,
    /// The `api-version` query value, e.g. `2024-10-21`.
    pub api_version: String,
}

/// Which request field carries the output-token limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MaxTokensField {
    /// `max_completion_tokens` for OpenAI and Azure, `max_tokens` for every other server.
    #[default]
    Auto,
    /// Always `max_tokens`.
    MaxTokens,
    /// Always `max_completion_tokens`.
    MaxCompletionTokens,
}

/// Known providers with preset defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Preset {
    /// api.openai.com.
    OpenAI,
    /// Azure OpenAI (needs an endpoint).
    AzureOpenAI,
    /// Groq.
    Groq,
    /// Mistral La Plateforme.
    Mistral,
    /// DeepSeek.
    DeepSeek,
    /// xAI (Grok).
    Xai,
    /// Together AI.
    Together,
    /// Fireworks AI.
    Fireworks,
    /// OpenRouter.
    OpenRouter,
    /// Perplexity.
    Perplexity,
    /// Cerebras.
    Cerebras,
    /// NVIDIA NIM (hosted catalog or self-hosted).
    NvidiaNim,
    /// Hugging Face Inference Providers router.
    HuggingFaceRouter,
    /// Sarvam AI.
    Sarvam,
    /// LM Studio local server.
    LmStudio,
    /// vLLM OpenAI-compatible server.
    Vllm,
    /// Ollama's `/v1` compatibility layer.
    OllamaOpenAICompat,
    /// LiteLLM proxy.
    LitellmProxy,
    /// Any other OpenAI-compatible server (base URL required).
    Generic,
}

struct PresetInfo {
    name: &'static str,
    base_url: &'static str,
    key_envs: &'static [&'static str],
    base_url_env: Option<&'static str>,
    key_required: bool,
}

impl Preset {
    /// Every preset, for iteration in tooling and tests.
    pub const ALL: [Preset; 19] = [
        Preset::OpenAI,
        Preset::AzureOpenAI,
        Preset::Groq,
        Preset::Mistral,
        Preset::DeepSeek,
        Preset::Xai,
        Preset::Together,
        Preset::Fireworks,
        Preset::OpenRouter,
        Preset::Perplexity,
        Preset::Cerebras,
        Preset::NvidiaNim,
        Preset::HuggingFaceRouter,
        Preset::Sarvam,
        Preset::LmStudio,
        Preset::Vllm,
        Preset::OllamaOpenAICompat,
        Preset::LitellmProxy,
        Preset::Generic,
    ];

    fn info(self) -> PresetInfo {
        let i = |name, base_url, key_envs, base_url_env, key_required| PresetInfo { name, base_url, key_envs, base_url_env, key_required };
        match self {
            Preset::OpenAI => i("openai", "https://api.openai.com/v1", &["OPENAI_API_KEY"], Some("OPENAI_BASE_URL"), true),
            Preset::AzureOpenAI => i("azure_openai", "", &["AZURE_OPENAI_API_KEY"], Some("AZURE_OPENAI_ENDPOINT"), true),
            Preset::Groq => i("groq", "https://api.groq.com/openai/v1", &["GROQ_API_KEY"], None, true),
            Preset::Mistral => i("mistral", "https://api.mistral.ai/v1", &["MISTRAL_API_KEY"], None, true),
            Preset::DeepSeek => i("deepseek", "https://api.deepseek.com/v1", &["DEEPSEEK_API_KEY"], None, true),
            Preset::Xai => i("xai", "https://api.x.ai/v1", &["XAI_API_KEY"], None, true),
            Preset::Together => i("together", "https://api.together.ai/v1", &["TOGETHER_API_KEY"], None, true),
            Preset::Fireworks => i("fireworks", "https://api.fireworks.ai/inference/v1", &["FIREWORKS_API_KEY"], None, true),
            Preset::OpenRouter => i("openrouter", "https://openrouter.ai/api/v1", &["OPENROUTER_API_KEY"], None, true),
            Preset::Perplexity => i("perplexity", "https://api.perplexity.ai", &["PERPLEXITY_API_KEY", "PPLX_API_KEY"], None, true),
            Preset::Cerebras => i("cerebras", "https://api.cerebras.ai/v1", &["CEREBRAS_API_KEY"], None, true),
            Preset::NvidiaNim => i("nvidia_nim", "https://integrate.api.nvidia.com/v1", &["NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY"], Some("NVIDIA_BASE_URL"), true),
            Preset::HuggingFaceRouter => i("huggingface", "https://router.huggingface.co/v1", &["HF_TOKEN", "HUGGINGFACE_API_KEY"], None, true),
            Preset::Sarvam => i("sarvam", "https://api.sarvam.ai/v1", &["SARVAM_API_KEY"], None, true),
            Preset::LmStudio => i("lm_studio", "http://localhost:1234/v1", &["LM_STUDIO_API_KEY"], Some("LM_STUDIO_BASE_URL"), false),
            Preset::Vllm => i("vllm", "http://localhost:8000/v1", &["VLLM_API_KEY"], Some("VLLM_BASE_URL"), false),
            Preset::OllamaOpenAICompat => i("ollama", "http://localhost:11434/v1", &[], Some("OLLAMA_OPENAI_BASE_URL"), false),
            Preset::LitellmProxy => i("litellm", "http://localhost:4000/v1", &["LITELLM_API_KEY", "LITELLM_MASTER_KEY"], Some("LITELLM_BASE_URL"), false),
            Preset::Generic => i("openai_compatible", "", &["OPENAI_API_KEY"], Some("OPENAI_BASE_URL"), false),
        }
    }

    /// Short provider name used in model ids and error messages (`groq`, `azure_openai`, ...).
    pub fn name(self) -> &'static str {
        self.info().name
    }

    /// Environment variables consulted (in order) for the API key.
    pub fn key_env_vars(self) -> &'static [&'static str] {
        self.info().key_envs
    }

    /// Default base URL (empty when the caller must supply one: Azure, generic).
    pub fn default_base_url(self) -> &'static str {
        self.info().base_url
    }

    /// Honest per-provider capabilities. Multimodal/tool support is model dependent on many
    /// servers; flags are set to what the provider documents for its OpenAI-compatible API.
    pub fn capabilities(self) -> ProviderCapabilities {
        let full = ProviderCapabilities::full_chat();
        let embed = |mut c: ProviderCapabilities| {
            c.can_embed = true;
            c
        };
        match self {
            Preset::OpenAI | Preset::AzureOpenAI => embed(full),
            Preset::Groq | Preset::Xai | Preset::Cerebras => ProviderCapabilities { can_multimodal: self != Preset::Cerebras, ..full },
            Preset::Mistral | Preset::Together | Preset::Fireworks | Preset::NvidiaNim | Preset::OpenRouter => embed(full),
            Preset::DeepSeek => ProviderCapabilities { can_multimodal: false, ..full },
            Preset::Perplexity => ProviderCapabilities { can_tools: false, can_multimodal: false, ..full },
            Preset::HuggingFaceRouter => full,
            Preset::Sarvam => ProviderCapabilities {
                can_generate: true,
                can_stream: true,
                can_embed: false,
                can_tools: false,
                can_structured_output: false,
                can_multimodal: false,
                reports_usage: true,
            },
            Preset::LmStudio | Preset::Vllm | Preset::OllamaOpenAICompat | Preset::LitellmProxy => embed(full),
            Preset::Generic => full,
        }
    }

    fn auth(self) -> AuthStyle {
        match self {
            Preset::AzureOpenAI => AuthStyle::AzureApiKey,
            Preset::Sarvam => AuthStyle::ApiKeyHeader("api-subscription-key".into()),
            _ => AuthStyle::Bearer,
        }
    }
}

/// Connection settings shared by [`OpenAIChat`](crate::OpenAIChat),
/// [`OpenAIResponses`](crate::OpenAIResponses) and [`OpenAIEmbeddings`](crate::OpenAIEmbeddings).
///
/// `Debug` never prints the API key.
#[derive(Clone)]
pub struct OpenAIConfig {
    /// Provider name for model ids and errors (`openai`, `groq`, ...).
    pub provider: String,
    /// Base URL without a trailing slash, e.g. `https://api.openai.com/v1`.
    pub base_url: String,
    /// API key; `None` for local servers.
    pub api_key: Option<String>,
    /// `OpenAI-Organization` header.
    pub organization: Option<String>,
    /// `OpenAI-Project` header.
    pub project: Option<String>,
    /// How the key is sent.
    pub auth: AuthStyle,
    /// Azure routing, when set the URL shape becomes `/openai/deployments/{d}/...?api-version=`.
    pub azure: Option<AzureConfig>,
    /// Headers added to every request (before per-request `extra_headers`).
    pub default_headers: BTreeMap<String, String>,
    /// Default request timeout (per request override: `GenerationRequest::timeout`).
    pub timeout: Option<Duration>,
    /// Declared capabilities.
    pub capabilities: ProviderCapabilities,
    /// Output-token limit field selection.
    pub max_tokens_field: MaxTokensField,
    /// Request-body keys this server rejects; they are removed before `extra` is merged.
    pub dropped_params: Vec<String>,
    /// The provider description this config was built from
    /// ([`OpenAIConfig::from_provider_spec`]); enables the spec request pipeline.
    pub spec: Option<Arc<ProviderSpec>>,
    /// With a spec attached: drop unsupported parameters instead of failing the request.
    pub drop_params: bool,
    /// Declared `reasoning_effort` levels (for specs that round the effort to declared levels).
    pub reasoning_effort_levels: Vec<String>,
    /// `api-version` query value (Azure AI Foundry URLs).
    pub api_version: Option<String>,
}

impl fmt::Debug for OpenAIConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAIConfig")
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("organization", &self.organization)
            .field("project", &self.project)
            .field("auth", &self.auth)
            .field("azure", &self.azure)
            .field("default_headers", &self.default_headers.keys().collect::<Vec<_>>())
            .field("timeout", &self.timeout)
            .field("capabilities", &self.capabilities)
            .field("spec", &self.spec.as_ref().map(|s| s.slug.as_str()))
            .field("drop_params", &self.drop_params)
            .finish()
    }
}

fn trim_base(s: &str) -> String {
    s.trim_end_matches('/').to_string()
}

impl OpenAIConfig {
    /// Config for `preset` with an explicit key (`None` for keyless local servers) and the
    /// preset's default base URL. Azure and Generic presets have no default URL; use
    /// [`OpenAIConfig::azure_openai`] / [`OpenAIConfig::generic`] or [`with_base_url`](Self::with_base_url).
    pub fn for_preset(preset: Preset, api_key: Option<String>) -> Self {
        let info = preset.info();
        let mut cfg = Self {
            provider: info.name.to_string(),
            base_url: trim_base(info.base_url),
            api_key: api_key.filter(|k| !k.is_empty()),
            organization: None,
            project: None,
            auth: preset.auth(),
            azure: None,
            default_headers: BTreeMap::new(),
            timeout: Some(Duration::from_secs(120)),
            capabilities: preset.capabilities(),
            max_tokens_field: MaxTokensField::Auto,
            dropped_params: Vec::new(),
            spec: None,
            drop_params: false,
            reasoning_effort_levels: Vec::new(),
            api_version: None,
        };
        if preset == Preset::Sarvam {
            cfg.dropped_params = ["top_p", "seed", "presence_penalty", "frequency_penalty", "reasoning_effort", "user", "parallel_tool_calls"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        }
        cfg
    }

    /// Read the key (and base-URL override) for `preset` from the process environment.
    ///
    /// Errors with [`NexuraError::Config`] naming the missing variable (never a value) when a
    /// required key or endpoint is absent.
    pub fn from_env(preset: Preset) -> Result<Self> {
        Self::from_env_with(preset, |k| std::env::var(k).ok())
    }

    /// Like [`from_env`](Self::from_env) with an injectable lookup (used by tests).
    pub fn from_env_with(preset: Preset, lookup: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let info = preset.info();
        let get = |k: &str| lookup(k).filter(|v| !v.trim().is_empty());
        let key = info.key_envs.iter().find_map(|k| get(k));
        if key.is_none() && info.key_required {
            return Err(NexuraError::Config(format!(
                "{}: API key not set; export {}",
                info.name,
                info.key_envs.join(" or ")
            )));
        }
        let env_base = info.base_url_env.and_then(&get);
        let mut cfg = match preset {
            Preset::AzureOpenAI => {
                let endpoint = env_base.ok_or_else(|| NexuraError::Config("azure_openai: AZURE_OPENAI_ENDPOINT not set".into()))?;
                let mut c = Self::azure_openai(
                    endpoint,
                    get("AZURE_OPENAI_DEPLOYMENT").unwrap_or_default(),
                    get("AZURE_OPENAI_API_VERSION").unwrap_or_else(|| DEFAULT_AZURE_API_VERSION.to_string()),
                    key.clone().unwrap_or_default(),
                );
                c.api_key = key;
                return Ok(c);
            }
            Preset::Generic => {
                let base = env_base.ok_or_else(|| NexuraError::Config("generic: OPENAI_BASE_URL not set".into()))?;
                Self::for_preset(preset, key).with_base_url(base)
            }
            Preset::OllamaOpenAICompat => {
                let mut c = Self::for_preset(preset, key);
                if let Some(b) = env_base {
                    c.base_url = trim_base(&b);
                } else if let Some(host) = get("OLLAMA_HOST") {
                    let host = if host.contains("://") { host } else { format!("http://{host}") };
                    c.base_url = format!("{}/v1", host.trim_end_matches('/'));
                }
                c
            }
            _ => {
                let mut c = Self::for_preset(preset, key);
                if let Some(b) = env_base {
                    c.base_url = trim_base(&b);
                }
                c
            }
        };
        if preset == Preset::OpenAI {
            cfg.organization = get("OPENAI_ORG_ID").or_else(|| get("OPENAI_ORGANIZATION"));
            cfg.project = get("OPENAI_PROJECT_ID");
        }
        Ok(cfg)
    }

    /// OpenAI (`https://api.openai.com/v1`, Bearer). Docs: <https://platform.openai.com/docs/api-reference>.
    pub fn openai(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::OpenAI, Some(api_key.into()))
    }

    /// Azure OpenAI. `endpoint` is the resource URL (`https://<res>.openai.azure.com`). Requests
    /// go to `{endpoint}/openai/deployments/{deployment}/<op>?api-version={api_version}` with an
    /// `api-key` header. Docs: <https://learn.microsoft.com/azure/ai-services/openai/reference>.
    pub fn azure_openai(
        endpoint: impl Into<String>,
        deployment: impl Into<String>,
        api_version: impl Into<String>,
        api_key: impl Into<String>,
    ) -> Self {
        let mut c = Self::for_preset(Preset::AzureOpenAI, Some(api_key.into()));
        c.base_url = trim_base(&endpoint.into());
        c.azure = Some(AzureConfig { deployment: deployment.into(), api_version: api_version.into() });
        c
    }

    /// Groq (`https://api.groq.com/openai/v1`). Docs: <https://console.groq.com/docs/openai>. No embeddings.
    pub fn groq(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::Groq, Some(api_key.into()))
    }

    /// Mistral (`https://api.mistral.ai/v1`). Docs: <https://docs.mistral.ai/api/>.
    pub fn mistral(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::Mistral, Some(api_key.into()))
    }

    /// DeepSeek (`https://api.deepseek.com/v1`). Docs: <https://api-docs.deepseek.com/>. Chat only.
    pub fn deepseek(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::DeepSeek, Some(api_key.into()))
    }

    /// xAI Grok (`https://api.x.ai/v1`). Docs: <https://docs.x.ai/docs>. Chat only.
    pub fn xai(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::Xai, Some(api_key.into()))
    }

    /// Together AI (`https://api.together.ai/v1`). Docs: <https://docs.together.ai/docs/openai-api-compatibility>.
    pub fn together(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::Together, Some(api_key.into()))
    }

    /// Fireworks AI (`https://api.fireworks.ai/inference/v1`). Docs: <https://docs.fireworks.ai/tools-sdks/openai-compatibility>.
    pub fn fireworks(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::Fireworks, Some(api_key.into()))
    }

    /// OpenRouter (`https://openrouter.ai/api/v1`). Use
    /// [`with_openrouter_attribution`](Self::with_openrouter_attribution) for the optional
    /// `HTTP-Referer` / `X-Title` headers. Docs: <https://openrouter.ai/docs/api-reference/overview>.
    pub fn openrouter(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::OpenRouter, Some(api_key.into()))
    }

    /// Perplexity (`https://api.perplexity.ai`, `/chat/completions`). Docs: <https://docs.perplexity.ai/>.
    /// Tool calling is not offered on Sonar chat models, so `can_tools` is false.
    pub fn perplexity(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::Perplexity, Some(api_key.into()))
    }

    /// Cerebras (`https://api.cerebras.ai/v1`). Docs: <https://inference-docs.cerebras.ai/resources/openai>. Chat only.
    pub fn cerebras(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::Cerebras, Some(api_key.into()))
    }

    /// NVIDIA NIM hosted catalog (`https://integrate.api.nvidia.com/v1`); point `base_url` at a
    /// self-hosted NIM with [`with_base_url`](Self::with_base_url). Docs: <https://docs.api.nvidia.com/>.
    pub fn nvidia_nim(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::NvidiaNim, Some(api_key.into()))
    }

    /// Hugging Face Inference Providers router (`https://router.huggingface.co/v1`, HF token).
    /// Docs: <https://huggingface.co/docs/inference-providers>. No embeddings on this router.
    pub fn huggingface_router(hf_token: impl Into<String>) -> Self {
        Self::for_preset(Preset::HuggingFaceRouter, Some(hf_token.into()))
    }

    /// Sarvam AI (`https://api.sarvam.ai/v1`, `api-subscription-key` header). Capabilities:
    /// chat + streaming + usage only; no tools, structured output, multimodal or embeddings.
    /// Sampling fields Sarvam does not accept are dropped from the request body.
    pub fn sarvam(api_key: impl Into<String>) -> Self {
        Self::for_preset(Preset::Sarvam, Some(api_key.into()))
    }

    /// LM Studio local server (`http://localhost:1234/v1`, no key). Tool/vision support depends on the loaded model.
    pub fn lm_studio() -> Self {
        Self::for_preset(Preset::LmStudio, None)
    }

    /// vLLM OpenAI-compatible server at `base_url` (e.g. `http://localhost:8000/v1`). Tool calling
    /// needs the server flag `--enable-auto-tool-choice`. Add a key with [`with_api_key`](Self::with_api_key).
    pub fn vllm(base_url: impl Into<String>) -> Self {
        Self::for_preset(Preset::Vllm, None).with_base_url(base_url)
    }

    /// Ollama's OpenAI compatibility layer (`http://localhost:11434/v1`, no key).
    pub fn ollama_openai_compat() -> Self {
        Self::for_preset(Preset::OllamaOpenAICompat, None)
    }

    /// LiteLLM proxy at `base_url` with an optional master/virtual key.
    pub fn litellm_proxy(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        Self::for_preset(Preset::LitellmProxy, api_key).with_base_url(base_url)
    }

    /// Any OpenAI-compatible server (no key, full chat capabilities).
    pub fn generic(base_url: impl Into<String>) -> Self {
        Self::for_preset(Preset::Generic, None).with_base_url(base_url)
    }

    /// Replace the base URL.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = trim_base(&base_url.into());
        self
    }

    /// Set the API key.
    pub fn with_api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set `OpenAI-Organization`.
    pub fn with_organization(mut self, org: impl Into<String>) -> Self {
        self.organization = Some(org.into());
        self
    }

    /// Set `OpenAI-Project`.
    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    /// Set the auth style.
    pub fn with_auth(mut self, auth: AuthStyle) -> Self {
        self.auth = auth;
        self
    }

    /// Add a default header.
    pub fn with_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.default_headers.insert(name.into(), value.into());
        self
    }

    /// OpenRouter app attribution headers (`HTTP-Referer`, `X-Title`); each is optional.
    pub fn with_openrouter_attribution(mut self, referer: Option<&str>, title: Option<&str>) -> Self {
        if let Some(r) = referer {
            self.default_headers.insert("HTTP-Referer".into(), r.into());
        }
        if let Some(t) = title {
            self.default_headers.insert("X-Title".into(), t.into());
        }
        self
    }

    /// Set the default timeout (`None` = transport default).
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// Override declared capabilities.
    pub fn with_capabilities(mut self, caps: ProviderCapabilities) -> Self {
        self.capabilities = caps;
        self
    }

    /// Choose the output-token limit field.
    pub fn with_max_tokens_field(mut self, f: MaxTokensField) -> Self {
        self.max_tokens_field = f;
        self
    }

    /// Resolved output-token field name for this config.
    pub fn max_tokens_key(&self) -> &'static str {
        match self.max_tokens_field {
            MaxTokensField::MaxTokens => "max_tokens",
            MaxTokensField::MaxCompletionTokens => "max_completion_tokens",
            MaxTokensField::Auto => {
                if self.azure.is_some() || is_official_openai(&self.base_url) {
                    "max_completion_tokens"
                } else {
                    "max_tokens"
                }
            }
        }
    }

    /// Full URL for an operation path such as `chat/completions`.
    ///
    /// Azure: `{endpoint}/openai/deployments/{deployment}/{op}?api-version={v}`, where the
    /// deployment falls back to `model` when unset. Others: `{base}/{op}`.
    pub fn url(&self, op: &str, model: &str) -> String {
        if let Some(spec) = &self.spec {
            return self.spec_url(spec, op, model);
        }
        match &self.azure {
            Some(az) => {
                let dep = if az.deployment.is_empty() { model } else { az.deployment.as_str() };
                format!("{}/openai/deployments/{}/{}?api-version={}", self.base_url, dep, op, az.api_version)
            }
            None => format!("{}/{}", self.base_url, op),
        }
    }

    /// URL for the Responses API. Azure uses `{endpoint}/openai/responses?api-version=` (the
    /// deployment is the `model` field in the body).
    pub fn responses_url(&self) -> String {
        match &self.azure {
            Some(az) => format!("{}/openai/responses?api-version={}", self.base_url, az.api_version),
            None => format!("{}/responses", self.base_url),
        }
    }
}

/// Default Azure `api-version` used by [`OpenAIConfig::from_env`].
pub const DEFAULT_AZURE_API_VERSION: &str = "2024-10-21";

fn is_official_openai(base_url: &str) -> bool {
    let rest = base_url.split("://").nth(1).unwrap_or(base_url);
    let host = rest.split(['/', ':']).next().unwrap_or("");
    host == "api.openai.com" || host.ends_with(".api.openai.com")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    #[test]
    fn presets_have_expected_urls_and_auth() {
        assert_eq!(OpenAIConfig::openai("k").base_url, "https://api.openai.com/v1");
        assert_eq!(OpenAIConfig::groq("k").base_url, "https://api.groq.com/openai/v1");
        assert_eq!(OpenAIConfig::sarvam("k").auth, AuthStyle::ApiKeyHeader("api-subscription-key".into()));
        assert_eq!(OpenAIConfig::azure_openai("https://r.openai.azure.com/", "d", "v", "k").auth, AuthStyle::AzureApiKey);
        assert_eq!(OpenAIConfig::lm_studio().api_key, None);
        assert_eq!(OpenAIConfig::generic("http://x/v1/").base_url, "http://x/v1");
        assert_eq!(OpenAIConfig::vllm("http://v:8000/v1").provider, "vllm");
    }

    #[test]
    fn capabilities_are_honest() {
        let s = OpenAIConfig::sarvam("k").capabilities;
        assert!(!s.can_tools && !s.can_embed && !s.can_structured_output && s.can_stream);
        assert!(OpenAIConfig::openai("k").capabilities.can_embed);
        assert!(!OpenAIConfig::groq("k").capabilities.can_embed);
        assert!(!OpenAIConfig::deepseek("k").capabilities.can_embed);
        assert!(!OpenAIConfig::perplexity("k").capabilities.can_tools);
        assert!(OpenAIConfig::mistral("k").capabilities.can_embed);
    }

    #[test]
    fn from_env_reads_conventional_variables() {
        for (preset, var) in [
            (Preset::OpenAI, "OPENAI_API_KEY"),
            (Preset::Groq, "GROQ_API_KEY"),
            (Preset::Mistral, "MISTRAL_API_KEY"),
            (Preset::DeepSeek, "DEEPSEEK_API_KEY"),
            (Preset::Xai, "XAI_API_KEY"),
            (Preset::Together, "TOGETHER_API_KEY"),
            (Preset::Fireworks, "FIREWORKS_API_KEY"),
            (Preset::OpenRouter, "OPENROUTER_API_KEY"),
            (Preset::Perplexity, "PERPLEXITY_API_KEY"),
            (Preset::Cerebras, "CEREBRAS_API_KEY"),
            (Preset::NvidiaNim, "NVIDIA_API_KEY"),
            (Preset::HuggingFaceRouter, "HF_TOKEN"),
            (Preset::Sarvam, "SARVAM_API_KEY"),
        ] {
            let c = OpenAIConfig::from_env_with(preset, env(&[(var, "secret-value")])).unwrap();
            assert_eq!(c.api_key.as_deref(), Some("secret-value"), "{preset:?}");
            let err = OpenAIConfig::from_env_with(preset, env(&[])).unwrap_err();
            assert_eq!(err.code(), "CONFIG_ERROR");
            assert!(err.to_string().contains(var), "{err}");
        }
    }

    #[test]
    fn from_env_local_servers_do_not_require_keys() {
        let c = OpenAIConfig::from_env_with(Preset::LmStudio, env(&[("LM_STUDIO_BASE_URL", "http://h:9/v1/")])).unwrap();
        assert_eq!(c.base_url, "http://h:9/v1");
        assert!(c.api_key.is_none());
        let o = OpenAIConfig::from_env_with(Preset::OllamaOpenAICompat, env(&[("OLLAMA_HOST", "box:11434")])).unwrap();
        assert_eq!(o.base_url, "http://box:11434/v1");
        assert!(OpenAIConfig::from_env_with(Preset::Generic, env(&[])).is_err());
        let g = OpenAIConfig::from_env_with(Preset::Generic, env(&[("OPENAI_BASE_URL", "http://g/v1")])).unwrap();
        assert_eq!(g.base_url, "http://g/v1");
        let l = OpenAIConfig::from_env_with(Preset::LitellmProxy, env(&[("LITELLM_MASTER_KEY", "m")])).unwrap();
        assert_eq!(l.api_key.as_deref(), Some("m"));
    }

    #[test]
    fn from_env_azure() {
        let c = OpenAIConfig::from_env_with(
            Preset::AzureOpenAI,
            env(&[("AZURE_OPENAI_API_KEY", "k"), ("AZURE_OPENAI_ENDPOINT", "https://r.openai.azure.com"), ("AZURE_OPENAI_DEPLOYMENT", "gpt4")]),
        )
        .unwrap();
        let az = c.azure.clone().unwrap();
        assert_eq!(az.deployment, "gpt4");
        assert_eq!(az.api_version, DEFAULT_AZURE_API_VERSION);
        assert_eq!(c.url("chat/completions", "m"), format!("https://r.openai.azure.com/openai/deployments/gpt4/chat/completions?api-version={DEFAULT_AZURE_API_VERSION}"));
        assert!(OpenAIConfig::from_env_with(Preset::AzureOpenAI, env(&[("AZURE_OPENAI_API_KEY", "k")])).is_err());
    }

    #[test]
    fn debug_redacts_key() {
        let c = OpenAIConfig::openai("sk-super-secret-key-1234567890");
        assert!(!format!("{c:?}").contains("super-secret"));
    }

    #[test]
    fn max_tokens_key_selection() {
        assert_eq!(OpenAIConfig::openai("k").max_tokens_key(), "max_completion_tokens");
        assert_eq!(OpenAIConfig::groq("k").max_tokens_key(), "max_tokens");
        assert_eq!(OpenAIConfig::azure_openai("https://r", "d", "v", "k").max_tokens_key(), "max_completion_tokens");
        assert_eq!(OpenAIConfig::openai("k").with_max_tokens_field(MaxTokensField::MaxTokens).max_tokens_key(), "max_tokens");
        assert_eq!(OpenAIConfig::generic("http://api.openai.com.evil.test/v1").max_tokens_key(), "max_tokens");
    }

    #[test]
    fn openrouter_attribution_headers() {
        let c = OpenAIConfig::openrouter("k").with_openrouter_attribution(Some("https://app"), Some("App"));
        assert_eq!(c.default_headers["HTTP-Referer"], "https://app");
        assert_eq!(c.default_headers["X-Title"], "App");
    }

    #[test]
    fn all_presets_construct() {
        for p in Preset::ALL {
            let c = OpenAIConfig::for_preset(p, None);
            assert_eq!(c.provider, p.name());
        }
    }
}
