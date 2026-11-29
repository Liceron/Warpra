//! [`CohereConfig`], its builder and the shared HTTP helper.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{DynTransport, HttpRequest, HttpResponse, ReqwestTransport};
use serde_json::Value;

use crate::error::from_http_error;

/// Default API base URL (<https://docs.cohere.com/reference/chat>).
pub const DEFAULT_BASE_URL: &str = "https://api.cohere.com";

/// Configuration shared by [`CohereChat`](crate::CohereChat), [`CohereEmbeddings`](crate::CohereEmbeddings)
/// and [`CohereRerank`](crate::CohereRerank). `model` names the chat, embed or rerank model.
#[derive(Clone)]
pub struct CohereConfig {
    /// API base URL without trailing slash.
    pub base_url: String,
    /// API key (never printed by `Debug`).
    pub api_key: Option<String>,
    /// Model name, e.g. `command-a-03-2025`, `embed-v4.0`, `rerank-v3.5`.
    pub model: String,
    /// Default request timeout.
    pub timeout: Duration,
    /// Extra headers on every request.
    pub extra_headers: BTreeMap<String, String>,
    /// HTTP transport (inject a `MockTransport` in tests).
    pub transport: DynTransport,
}

impl fmt::Debug for CohereConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CohereConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &self.api_key.as_ref().map(|_| "***"))
            .field("model", &self.model)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl CohereConfig {
    /// Start a builder for `model`.
    pub fn builder(model: impl Into<String>) -> CohereConfigBuilder {
        CohereConfigBuilder::new(model)
    }

    /// POST `body` to `{base}{path}` with auth headers; non-2xx responses become typed errors.
    pub(crate) async fn post(
        &self,
        path: &str,
        body: &Value,
        extra: &BTreeMap<String, String>,
        timeout: Option<Duration>,
        stream: bool,
        ctx: Option<&ExecutionContext>,
    ) -> Result<HttpResponse> {
        let mut http = HttpRequest::post(format!("{}{}", self.base_url, path))
            .json(body)
            .timeout(Some(timeout.unwrap_or(self.timeout)));
        if let Some(k) = &self.api_key {
            http = http.bearer(k);
        }
        http = http.header("x-client-name", "nexura");
        if stream {
            http = http.header("accept", "text/event-stream");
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
}

/// Builder for [`CohereConfig`].
pub struct CohereConfigBuilder {
    base_url: String,
    api_key: Option<String>,
    model: String,
    timeout: Duration,
    extra_headers: BTreeMap<String, String>,
    transport: Option<DynTransport>,
    read_env: bool,
}

impl CohereConfigBuilder {
    fn new(model: impl Into<String>) -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.to_string(),
            api_key: None,
            model: model.into(),
            timeout: Duration::from_secs(600),
            extra_headers: BTreeMap::new(),
            transport: None,
            read_env: true,
        }
    }

    /// Override the base URL (gateways, private deployments, test servers).
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Set the API key explicitly (otherwise `COHERE_API_KEY`, then `CO_API_KEY`, is read).
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Do not fall back to environment variables.
    pub fn no_env(mut self) -> Self {
        self.read_env = false;
        self
    }

    /// Override the model name.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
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

    /// Finish. Fails when talking to the default Cohere host without any API key.
    pub fn build(self) -> Result<CohereConfig> {
        if self.model.trim().is_empty() {
            return Err(NexuraError::Config("cohere: model must not be empty".into()));
        }
        let mut api_key = self.api_key.filter(|k| !k.is_empty());
        if api_key.is_none() && self.read_env {
            api_key = ["COHERE_API_KEY", "CO_API_KEY"]
                .iter()
                .find_map(|n| std::env::var(n).ok().filter(|k| !k.is_empty()));
        }
        let base_url = self.base_url.trim_end_matches('/').to_string();
        if api_key.is_none() && base_url == DEFAULT_BASE_URL {
            return Err(NexuraError::Config("cohere: no API key (set COHERE_API_KEY or call .api_key(..))".into()));
        }
        Ok(CohereConfig {
            base_url,
            api_key,
            model: self.model,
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
    fn defaults_and_masking() {
        let c = CohereConfig::builder("command-a").api_key("sekret-key").base_url("http://gw/").build().unwrap();
        assert_eq!(c.base_url, "http://gw");
        assert!(!format!("{c:?}").contains("sekret"));
    }

    #[test]
    fn missing_key_errors_on_default_host() {
        assert!(matches!(CohereConfig::builder("m").no_env().build(), Err(NexuraError::Config(_))));
        assert!(CohereConfig::builder("m").no_env().base_url("http://x").build().is_ok());
        assert!(CohereConfig::builder(" ").api_key("k").build().is_err());
    }
}
