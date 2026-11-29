//! Endpoint configuration and the shared HTTP client for Gemini (AI Studio) and Vertex AI.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{DynTransport, HttpRequest, HttpResponse};
use serde_json::Value;

use crate::auth::{ServiceAccountKey, ServiceAccountTokenProvider, TokenProvider};
use crate::errors::{ErrorContext, map_http_error, provider_name};

/// Default Gemini Developer API base URL (<https://ai.google.dev/api>).
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Base URL of Vertex AI's Google publisher models for `project` / `location`.
/// Location `global` uses the host `aiplatform.googleapis.com` without a region prefix.
/// See <https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference>.
pub fn vertex_base_url(project: &str, location: &str) -> String {
    format!("{}/publishers/google", vertex_root_url(project, location))
}

fn vertex_root_url(project: &str, location: &str) -> String {
    let host = if location == "global" { "aiplatform.googleapis.com".to_string() } else { format!("{location}-aiplatform.googleapis.com") };
    format!("https://{host}/v1/projects/{project}/locations/{location}")
}

/// How requests authenticate.
#[derive(Clone)]
pub enum Auth {
    /// `x-goog-api-key` header (AI Studio).
    ApiKey(String),
    /// `Authorization: Bearer <token>` (Vertex AI).
    Bearer(Arc<dyn TokenProvider>),
}

/// Vertex-specific target.
#[derive(Debug, Clone)]
pub struct VertexTarget {
    /// Google Cloud project id.
    pub project: String,
    /// `global` or a region such as `us-central1`.
    pub location: String,
}

/// Connection settings shared by [`GeminiChat`](crate::GeminiChat) and
/// [`GeminiEmbeddings`](crate::GeminiEmbeddings).
#[derive(Clone)]
pub struct GeminiConfig {
    pub(crate) base_url: String,
    pub(crate) root_url: String,
    pub(crate) auth: Auth,
    pub(crate) vertex: Option<VertexTarget>,
    pub(crate) quota_project: Option<String>,
    pub(crate) extra_headers: BTreeMap<String, String>,
    pub(crate) timeout: Duration,
}

impl std::fmt::Debug for GeminiConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeminiConfig")
            .field("base_url", &self.base_url)
            .field("vertex", &self.vertex)
            .field("quota_project", &self.quota_project)
            .finish_non_exhaustive()
    }
}

fn nonempty(v: Option<String>) -> Option<String> {
    v.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

impl GeminiConfig {
    /// AI Studio with an explicit API key.
    pub fn api_key(key: impl Into<String>) -> Self {
        Self {
            base_url: DEFAULT_BASE_URL.into(),
            root_url: DEFAULT_BASE_URL.into(),
            auth: Auth::ApiKey(key.into()),
            vertex: None,
            quota_project: None,
            extra_headers: BTreeMap::new(),
            timeout: Duration::from_secs(120),
        }
    }

    /// AI Studio using `GEMINI_API_KEY`, falling back to `GOOGLE_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::from_env_with(|k| std::env::var(k).ok())
    }

    /// Like [`from_env`](Self::from_env) with an injectable environment lookup.
    pub fn from_env_with(get: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let key = nonempty(get("GEMINI_API_KEY"))
            .or_else(|| nonempty(get("GOOGLE_API_KEY")))
            .ok_or_else(|| NexuraError::Config("set GEMINI_API_KEY (or GOOGLE_API_KEY) or pass an API key".into()))?;
        Ok(Self::api_key(key))
    }

    /// Vertex AI with an explicit project, location and token provider.
    pub fn vertex(project: impl Into<String>, location: impl Into<String>, tokens: Arc<dyn TokenProvider>) -> Self {
        let (project, location) = (project.into(), location.into());
        Self {
            base_url: vertex_base_url(&project, &location),
            root_url: vertex_root_url(&project, &location),
            auth: Auth::Bearer(tokens),
            vertex: Some(VertexTarget { project, location }),
            quota_project: None,
            extra_headers: BTreeMap::new(),
            timeout: Duration::from_secs(120),
        }
    }

    /// Vertex AI from the environment: `GOOGLE_APPLICATION_CREDENTIALS` (service-account JSON
    /// key file, exchanged through `transport`), `GOOGLE_CLOUD_PROJECT` (falls back to the
    /// key's `project_id`), `GOOGLE_CLOUD_LOCATION` (default `global`) and optional
    /// `GOOGLE_CLOUD_QUOTA_PROJECT` (sent as `x-goog-user-project`).
    pub fn vertex_from_env(transport: DynTransport) -> Result<Self> {
        Self::vertex_from_env_with(|k| std::env::var(k).ok(), transport)
    }

    /// Like [`vertex_from_env`](Self::vertex_from_env) with an injectable environment lookup.
    pub fn vertex_from_env_with(get: impl Fn(&str) -> Option<String>, transport: DynTransport) -> Result<Self> {
        let path = nonempty(get("GOOGLE_APPLICATION_CREDENTIALS")).ok_or_else(|| {
            NexuraError::Config("set GOOGLE_APPLICATION_CREDENTIALS to a service-account key file, or pass a TokenProvider".into())
        })?;
        let key = ServiceAccountKey::from_file(&path)?;
        let project = nonempty(get("GOOGLE_CLOUD_PROJECT"))
            .or_else(|| key.project_id.clone())
            .ok_or_else(|| NexuraError::Config("set GOOGLE_CLOUD_PROJECT (the key file has no project_id)".into()))?;
        let location = nonempty(get("GOOGLE_CLOUD_LOCATION")).unwrap_or_else(|| "global".into());
        let provider = ServiceAccountTokenProvider::new(key, transport)?;
        let mut cfg = Self::vertex(project, location, Arc::new(provider));
        cfg.quota_project = nonempty(get("GOOGLE_CLOUD_QUOTA_PROJECT"));
        Ok(cfg)
    }

    /// Override the base URL (proxies, private endpoints, tests).
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        let u = url.into().trim_end_matches('/').to_string();
        if self.vertex.is_none() {
            self.root_url = u.clone();
        }
        self.base_url = u;
        self
    }

    /// Default request timeout (a request's own `timeout` wins).
    pub fn with_timeout(mut self, t: Duration) -> Self {
        self.timeout = t;
        self
    }

    /// Add a header sent on every request.
    pub fn with_header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.extra_headers.insert(k.into(), v.into());
        self
    }

    /// Quota/billing project for user credentials (`x-goog-user-project`).
    pub fn with_quota_project(mut self, p: impl Into<String>) -> Self {
        self.quota_project = Some(p.into());
        self
    }

    /// The Vertex bearer-token provider (`None` for AI Studio API-key configs).
    pub fn token_provider(&self) -> Option<Arc<dyn TokenProvider>> {
        match &self.auth {
            Auth::Bearer(p) => Some(p.clone()),
            Auth::ApiKey(_) => None,
        }
    }

    /// The Vertex project and location (`None` for AI Studio configs).
    pub fn vertex_target(&self) -> Option<&VertexTarget> {
        self.vertex.as_ref()
    }

    /// True for Vertex AI.
    pub fn is_vertex(&self) -> bool {
        self.vertex.is_some()
    }

    /// The base URL requests are built from.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub(crate) fn provider(&self) -> &'static str {
        provider_name(self.is_vertex())
    }

    /// `{base}/models/{model}:{method}`; ids with a `/` (e.g. `tunedModels/x`) hang off the
    /// resource root instead.
    pub(crate) fn model_url(&self, model: &str, method: &str) -> String {
        let m = model.strip_prefix("models/").unwrap_or(model);
        if m.contains('/') {
            format!("{}/{m}:{method}", self.root_url)
        } else {
            format!("{}/models/{m}:{method}", self.base_url)
        }
    }

    /// Resource name for `requests[].model` in batchEmbedContents.
    pub(crate) fn model_resource(model: &str) -> String {
        if model.contains('/') { model.to_string() } else { format!("models/{model}") }
    }
}

/// Shared authenticated HTTP client.
#[derive(Clone)]
pub(crate) struct GeminiClient {
    pub config: GeminiConfig,
    pub transport: DynTransport,
}

impl GeminiClient {
    pub fn new(config: GeminiConfig, transport: DynTransport) -> Self {
        Self { config, transport }
    }

    /// POST JSON; returns the (successful) response or the mapped error.
    pub async fn post_json(
        &self,
        url: String,
        body: &Value,
        extra_headers: &BTreeMap<String, String>,
        timeout: Option<Duration>,
        sse: bool,
        ctx: &ExecutionContext,
    ) -> Result<HttpResponse> {
        ctx.check_cancelled()?;
        let mut secrets = Vec::new();
        let mut req = HttpRequest::post(url).json(body);
        match &self.config.auth {
            Auth::ApiKey(k) => {
                secrets.push(k.clone());
                req = req.header("x-goog-api-key", k.clone());
            }
            Auth::Bearer(p) => {
                let token = p.token().await?;
                secrets.push(token.clone());
                req = req.bearer(&token);
            }
        }
        if let Some(q) = &self.config.quota_project {
            req = req.header("x-goog-user-project", q.clone());
        }
        if sse {
            req = req.header("accept", "text/event-stream");
        }
        for (k, v) in self.config.extra_headers.iter().chain(extra_headers.iter()) {
            req = req.header(k.clone(), v.clone());
        }
        req = req.timeout(Some(timeout.unwrap_or(self.config.timeout)));

        let resp = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(NexuraError::Cancelled),
            r = self.transport.send(req) => r?,
        };
        if resp.is_success() {
            return Ok(resp);
        }
        let status = resp.status;
        let retry_after = resp.retry_after();
        let text = resp.text().await.unwrap_or_default();
        let ectx = ErrorContext { vertex_project: self.config.vertex.as_ref().map(|v| v.project.clone()), secrets };
        Err(map_http_error(self.config.provider(), status, retry_after, &text, &ectx))
    }

    pub fn error_context(&self) -> ErrorContext {
        ErrorContext { vertex_project: self.config.vertex.as_ref().map(|v| v.project.clone()), secrets: vec![] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::StaticTokenProvider;

    #[test]
    fn vertex_urls() {
        assert_eq!(
            vertex_base_url("p1", "us-central1"),
            "https://us-central1-aiplatform.googleapis.com/v1/projects/p1/locations/us-central1/publishers/google"
        );
        assert_eq!(
            vertex_base_url("p1", "global"),
            "https://aiplatform.googleapis.com/v1/projects/p1/locations/global/publishers/google"
        );
    }

    #[test]
    fn model_urls() {
        let c = GeminiConfig::api_key("k");
        assert_eq!(c.model_url("gemini-2.5-flash", "generateContent"), format!("{DEFAULT_BASE_URL}/models/gemini-2.5-flash:generateContent"));
        assert_eq!(c.model_url("models/gemini-2.5-flash", "x"), format!("{DEFAULT_BASE_URL}/models/gemini-2.5-flash:x"));
        assert_eq!(c.model_url("tunedModels/abc", "x"), format!("{DEFAULT_BASE_URL}/tunedModels/abc:x"));
        let v = GeminiConfig::vertex("p", "global", Arc::new(StaticTokenProvider::new("t")));
        assert_eq!(
            v.model_url("gemini-2.5-flash", "streamGenerateContent"),
            "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google/models/gemini-2.5-flash:streamGenerateContent"
        );
    }

    #[test]
    fn env_resolution() {
        let env = |pairs: &'static [(&'static str, &'static str)]| move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string());
        let c = GeminiConfig::from_env_with(env(&[("GOOGLE_API_KEY", "g")])).unwrap();
        assert!(matches!(c.auth, Auth::ApiKey(ref k) if k == "g"));
        let c = GeminiConfig::from_env_with(env(&[("GOOGLE_API_KEY", "g"), ("GEMINI_API_KEY", "m")])).unwrap();
        assert!(matches!(c.auth, Auth::ApiKey(ref k) if k == "m"), "GEMINI_API_KEY wins");
        assert!(GeminiConfig::from_env_with(env(&[("GEMINI_API_KEY", "  ")])).is_err());
    }
}
