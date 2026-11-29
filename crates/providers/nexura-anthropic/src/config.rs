//! [`AnthropicConfig`] and its builder.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{DynTransport, ReqwestTransport};

/// Default API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
/// `anthropic-version` header value.
pub const ANTHROPIC_VERSION: &str = "2023-06-01";
/// Default `max_tokens` (the API requires one).
pub const DEFAULT_MAX_TOKENS: u32 = 4096;

/// How structured output (`GenerationRequest::schema`) is requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StructuredOutputMode {
    /// Native `output_config.format` on models that support it (Claude 4.5+), else forced tool.
    #[default]
    Auto,
    /// Always `output_config.format` (JSON outputs).
    Native,
    /// Always a forced synthetic tool named after the schema (cannot combine with other tools).
    Tool,
}

/// Configuration of an [`AnthropicChat`](crate::AnthropicChat).
#[derive(Clone)]
pub struct AnthropicConfig {
    /// API base URL without trailing slash.
    pub base_url: String,
    /// API key (never printed by `Debug`).
    pub api_key: Option<String>,
    /// Model name, e.g. `claude-sonnet-4-5`.
    pub model: String,
    /// `max_tokens` used when the request sets none.
    pub default_max_tokens: u32,
    /// Values for the `anthropic-beta` header (comma-joined).
    pub betas: Vec<String>,
    /// Default request timeout.
    pub timeout: Duration,
    /// Extra headers on every request.
    pub extra_headers: BTreeMap<String, String>,
    /// Structured-output strategy.
    pub structured_output: StructuredOutputMode,
    /// HTTP transport (inject a `MockTransport` in tests).
    pub transport: DynTransport,
}

impl fmt::Debug for AnthropicConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnthropicConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("model", &self.model)
            .field("default_max_tokens", &self.default_max_tokens)
            .field("betas", &self.betas)
            .field("timeout", &self.timeout)
            .field("structured_output", &self.structured_output)
            .finish()
    }
}

impl AnthropicConfig {
    /// Start a builder for `model`.
    pub fn builder(model: impl Into<String>) -> AnthropicConfigBuilder {
        AnthropicConfigBuilder::new(model)
    }
}

/// Builder for [`AnthropicConfig`].
pub struct AnthropicConfigBuilder {
    base_url: String,
    api_key: Option<String>,
    model: String,
    default_max_tokens: u32,
    betas: Vec<String>,
    timeout: Duration,
    extra_headers: BTreeMap<String, String>,
    structured_output: StructuredOutputMode,
    transport: Option<DynTransport>,
    read_env: bool,
    vertex: bool,
}

impl AnthropicConfigBuilder {
    fn new(model: impl Into<String>) -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_string(),
            api_key: None,
            model: model.into(),
            default_max_tokens: DEFAULT_MAX_TOKENS,
            betas: Vec::new(),
            timeout: Duration::from_secs(600),
            extra_headers: BTreeMap::new(),
            structured_output: StructuredOutputMode::Auto,
            transport: None,
            read_env: true,
            vertex: false,
        }
    }

    /// Override the base URL (gateways, proxies, test servers).
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Set the API key explicitly (otherwise `ANTHROPIC_API_KEY` is read at `build`).
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Configure for [`AnthropicChat::new_vertex`](crate::AnthropicChat::new_vertex): no Anthropic
    /// API key is required or read from the environment.
    pub fn for_vertex(mut self) -> Self {
        self.vertex = true;
        self.read_env = false;
        self
    }

    /// Do not fall back to the `ANTHROPIC_API_KEY` environment variable.
    pub fn no_env(mut self) -> Self {
        self.read_env = false;
        self
    }

    /// Override the model name.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Default `max_tokens` when a request sets none.
    pub fn default_max_tokens(mut self, n: u32) -> Self {
        self.default_max_tokens = n;
        self
    }

    /// Add one `anthropic-beta` value.
    pub fn beta(mut self, beta: impl Into<String>) -> Self {
        self.betas.push(beta.into());
        self
    }

    /// Replace the beta list.
    pub fn betas<I, S>(mut self, betas: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.betas = betas.into_iter().map(Into::into).collect();
        self
    }

    /// Default request timeout.
    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = t;
        self
    }

    /// Add a header sent on every request.
    pub fn extra_header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.extra_headers.insert(k.into(), v.into());
        self
    }

    /// Choose the structured-output strategy.
    pub fn structured_output(mut self, mode: StructuredOutputMode) -> Self {
        self.structured_output = mode;
        self
    }

    /// Inject an HTTP transport.
    pub fn transport(mut self, t: DynTransport) -> Self {
        self.transport = Some(t);
        self
    }

    /// Finish. Fails when talking to the default Anthropic host without any API key.
    pub fn build(self) -> Result<AnthropicConfig> {
        if self.model.trim().is_empty() {
            return Err(NexuraError::Config("anthropic: model must not be empty".into()));
        }
        if self.default_max_tokens == 0 {
            return Err(NexuraError::Config("anthropic: default_max_tokens must be positive".into()));
        }
        let mut api_key = self.api_key.filter(|k| !k.is_empty());
        if api_key.is_none() && self.read_env {
            api_key = std::env::var("ANTHROPIC_API_KEY").ok().filter(|k| !k.is_empty());
        }
        let base_url = self.base_url.trim_end_matches('/').to_string();
        if api_key.is_none() && base_url == DEFAULT_BASE_URL && !self.vertex {
            return Err(NexuraError::Config(
                "anthropic: no API key (set ANTHROPIC_API_KEY or call .api_key(..))".into(),
            ));
        }
        Ok(AnthropicConfig {
            base_url,
            api_key,
            model: self.model,
            default_max_tokens: self.default_max_tokens,
            betas: self.betas,
            timeout: self.timeout,
            extra_headers: self.extra_headers,
            structured_output: self.structured_output,
            transport: self.transport.unwrap_or_else(ReqwestTransport::shared),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_trailing_slash() {
        let c = AnthropicConfig::builder("claude-sonnet-4-5")
            .api_key("k")
            .base_url("http://gw.local/")
            .betas(["a", "b"])
            .build()
            .unwrap();
        assert_eq!(c.base_url, "http://gw.local");
        assert_eq!(c.default_max_tokens, 4096);
        assert_eq!(c.betas, vec!["a", "b"]);
        assert!(!format!("{c:?}").contains("\"k\""));
    }

    #[test]
    fn missing_key_on_default_host_errors() {
        let r = AnthropicConfig::builder("m").no_env().build();
        assert!(matches!(r, Err(NexuraError::Config(_))));
        // A custom gateway may not need a key.
        assert!(AnthropicConfig::builder("m").no_env().base_url("http://x").build().is_ok());
    }

    #[test]
    fn rejects_bad_values() {
        assert!(AnthropicConfig::builder(" ").api_key("k").build().is_err());
        assert!(AnthropicConfig::builder("m").api_key("k").default_max_tokens(0).build().is_err());
    }
}
