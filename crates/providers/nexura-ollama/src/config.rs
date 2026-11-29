//! [`OllamaConfig`], its builder and the shared HTTP helper.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{DynTransport, HttpRequest, HttpResponse, Method, ReqwestTransport};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::from_http_error;

/// Default local server (<https://github.com/ollama/ollama/blob/main/docs/api.md>).
pub const DEFAULT_BASE_URL: &str = "http://localhost:11434";
/// Ollama cloud host (bearer authentication with an API key).
pub const CLOUD_BASE_URL: &str = "https://ollama.com";

/// Normalise an `OLLAMA_HOST`-style value (`host`, `host:port`, `http(s)://host[:port]`) into a
/// base URL. A bare host gets `http://` and port 11434; `0.0.0.0` becomes `127.0.0.1`.
pub fn normalize_host(host: &str) -> String {
    let h = host.trim().trim_end_matches('/');
    let (scheme, rest) = match h.split_once("://") {
        Some((s, r)) => (s.to_string(), r.to_string()),
        None => ("http".to_string(), h.to_string()),
    };
    let rest = rest.replace("0.0.0.0", "127.0.0.1");
    let has_port = rest.rsplit_once(':').is_some_and(|(_, p)| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()));
    let rest = if has_port || scheme == "https" { rest } else { format!("{rest}:11434") };
    format!("{scheme}://{rest}")
}

/// Configuration of Ollama clients. `model` names the chat or embedding model.
#[derive(Clone)]
pub struct OllamaConfig {
    /// Base URL without trailing slash.
    pub base_url: String,
    /// Optional bearer token (Ollama cloud); never printed by `Debug`.
    pub api_key: Option<String>,
    /// Model name, e.g. `llama3.2` or `qwen3:8b`.
    pub model: String,
    /// `keep_alive` sent with every request (`"5m"` string or seconds number).
    pub keep_alive: Option<Value>,
    /// Options merged into every chat request's `options` (e.g. `num_ctx`); request values win.
    pub default_options: Map<String, Value>,
    /// Default request timeout.
    pub timeout: Duration,
    /// Extra headers on every request.
    pub extra_headers: BTreeMap<String, String>,
    /// HTTP transport (inject a `MockTransport` in tests).
    pub transport: DynTransport,
}

impl fmt::Debug for OllamaConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OllamaConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("model", &self.model)
            .field("keep_alive", &self.keep_alive)
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// One locally available model from `GET /api/tags`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OllamaModelInfo {
    /// Model name with tag, e.g. `llama3.2:latest`.
    pub name: String,
    /// Size on disk in bytes.
    #[serde(default)]
    pub size: Option<u64>,
    /// Content digest.
    #[serde(default)]
    pub digest: Option<String>,
    /// Last modification timestamp (RFC 3339 string as sent by the server).
    #[serde(default)]
    pub modified_at: Option<String>,
    /// Raw `details` object (family, parameter_size, quantization_level, ...).
    #[serde(default)]
    pub details: Option<Value>,
}

impl OllamaConfig {
    /// Start a builder for `model`.
    pub fn builder(model: impl Into<String>) -> OllamaConfigBuilder {
        OllamaConfigBuilder::new(model)
    }

    /// Send a request to `{base}{path}`; non-2xx responses become typed errors.
    pub(crate) async fn send(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
        extra: &BTreeMap<String, String>,
        timeout: Option<Duration>,
        ctx: Option<&ExecutionContext>,
    ) -> Result<HttpResponse> {
        let mut http = HttpRequest::new(method, format!("{}{}", self.base_url, path)).timeout(Some(timeout.unwrap_or(self.timeout)));
        if let Some(b) = body {
            http = http.json(b);
        }
        if let Some(k) = &self.api_key {
            http = http.bearer(k);
        }
        for (k, v) in self.extra_headers.iter().chain(extra.iter()) {
            http.headers.retain(|(n, _)| !n.eq_ignore_ascii_case(k));
            http = http.header(k.clone(), v.clone());
        }
        let resp = match ctx {
            Some(ctx) => tokio::select! {
                biased;
                () = ctx.cancel.cancelled() => return Err(NexuraError::Cancelled),
                r = self.transport.send(http) => r?,
            },
            None => self.transport.send(http).await?,
        };
        if resp.is_success() {
            return Ok(resp);
        }
        let status = resp.status;
        let retry_after = resp.retry_after();
        let text = resp.text().await.unwrap_or_default();
        Err(from_http_error(status, retry_after, &text, self.api_key.as_deref()))
    }

    /// List locally available models (`GET /api/tags`).
    pub async fn list_models(&self) -> Result<Vec<OllamaModelInfo>> {
        let resp = self.send(Method::Get, "/api/tags", None, &BTreeMap::new(), None, None).await?;
        let data = resp.json().await?;
        let models = data.get("models").cloned().unwrap_or(Value::Array(Vec::new()));
        serde_json::from_value(models).map_err(|e| NexuraError::ProviderResponse {
            provider: crate::error::PROVIDER.into(),
            message: format!("invalid /api/tags response: {e}"),
        })
    }
}

/// Builder for [`OllamaConfig`].
pub struct OllamaConfigBuilder {
    base_url: Option<String>,
    api_key: Option<String>,
    model: String,
    keep_alive: Option<Value>,
    default_options: Map<String, Value>,
    timeout: Duration,
    extra_headers: BTreeMap<String, String>,
    transport: Option<DynTransport>,
    read_env: bool,
}

impl OllamaConfigBuilder {
    fn new(model: impl Into<String>) -> Self {
        Self {
            base_url: None,
            api_key: None,
            model: model.into(),
            keep_alive: None,
            default_options: Map::new(),
            timeout: Duration::from_secs(600),
            extra_headers: BTreeMap::new(),
            transport: None,
            read_env: true,
        }
    }

    /// Set the base URL explicitly (otherwise `OLLAMA_HOST`, then `http://localhost:11434`).
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Target Ollama cloud (`https://ollama.com`); pair with [`api_key`](Self::api_key).
    pub fn cloud(mut self) -> Self {
        self.base_url = Some(CLOUD_BASE_URL.into());
        self
    }

    /// Bearer token (otherwise `OLLAMA_API_KEY` is read when env lookup is enabled).
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Ignore `OLLAMA_HOST` / `OLLAMA_API_KEY`.
    pub fn no_env(mut self) -> Self {
        self.read_env = false;
        self
    }

    /// Override the model name.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// `keep_alive` as a duration string such as `"10m"`.
    pub fn keep_alive(mut self, v: impl Into<String>) -> Self {
        self.keep_alive = Some(Value::String(v.into()));
        self
    }

    /// `keep_alive` in seconds (`0` unloads right away, `-1` keeps the model loaded).
    pub fn keep_alive_secs(mut self, secs: i64) -> Self {
        self.keep_alive = Some(Value::from(secs));
        self
    }

    /// Default model option (e.g. `num_ctx`) merged into each chat request.
    pub fn option(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.default_options.insert(key.into(), value.into());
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

    /// Inject an HTTP transport.
    pub fn transport(mut self, t: DynTransport) -> Self {
        self.transport = Some(t);
        self
    }

    /// Finish.
    pub fn build(self) -> Result<OllamaConfig> {
        if self.model.trim().is_empty() {
            return Err(NexuraError::Config("ollama: model must not be empty".into()));
        }
        let env_host = if self.read_env { std::env::var("OLLAMA_HOST").ok().filter(|h| !h.trim().is_empty()) } else { None };
        let base_url = match (self.base_url, env_host) {
            (Some(u), _) => u.trim_end_matches('/').to_string(),
            (None, Some(h)) => normalize_host(&h),
            (None, None) => DEFAULT_BASE_URL.to_string(),
        };
        let mut api_key = self.api_key.filter(|k| !k.is_empty());
        if api_key.is_none() && self.read_env {
            api_key = std::env::var("OLLAMA_API_KEY").ok().filter(|k| !k.is_empty());
        }
        Ok(OllamaConfig {
            base_url,
            api_key,
            model: self.model,
            keep_alive: self.keep_alive,
            default_options: self.default_options,
            timeout: self.timeout,
            extra_headers: self.extra_headers,
            transport: self.transport.unwrap_or_else(ReqwestTransport::shared),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_normalisation() {
        assert_eq!(normalize_host("localhost"), "http://localhost:11434");
        assert_eq!(normalize_host("192.168.1.5:8080"), "http://192.168.1.5:8080");
        assert_eq!(normalize_host("0.0.0.0:11434"), "http://127.0.0.1:11434");
        assert_eq!(normalize_host("https://ollama.example.com/"), "https://ollama.example.com");
        assert_eq!(normalize_host("http://box"), "http://box:11434");
    }

    #[test]
    fn defaults_no_env() {
        let c = OllamaConfig::builder("llama3.2").no_env().build().unwrap();
        assert_eq!(c.base_url, DEFAULT_BASE_URL);
        assert!(c.api_key.is_none());
        let c = OllamaConfig::builder("m").no_env().cloud().api_key("tok-secret").build().unwrap();
        assert_eq!(c.base_url, CLOUD_BASE_URL);
        assert!(!format!("{c:?}").contains("tok-secret"));
        assert!(OllamaConfig::builder(" ").build().is_err());
    }
}
