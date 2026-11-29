//! Claude on Google Vertex AI: URL building, the pluggable [`TokenSource`] and [`VertexConfig`].
//!
//! Endpoint (<https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/use-claude>):
//! `POST https://{region}-aiplatform.googleapis.com/v1/projects/{project}/locations/{region}/publishers/anthropic/models/{model}:rawPredict`
//! (`:streamRawPredict` for SSE). The model lives in the path, the body is the Messages body without
//! `model` plus `"anthropic_version": "vertex-2023-10-16"`, and authentication is
//! `Authorization: Bearer <OAuth2 access token>`.

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::error::{NexuraError, Result};

/// The `anthropic_version` value Vertex requires in the request body.
pub const VERTEX_ANTHROPIC_VERSION: &str = "vertex-2023-10-16";

/// Boxed future returned by closure-style token sources.
pub type TokenFuture = Pin<Box<dyn Future<Output = Result<String>> + Send>>;

/// Source of OAuth2 bearer tokens for Vertex AI. Implementations cache and refresh as needed; the
/// chat model calls [`token`](Self::token) once per request.
///
/// Any `Fn() -> TokenFuture` closure is a `TokenSource`, which lets other crates (for example
/// `nexura-gemini`'s service-account provider) plug in without a dependency on this crate.
#[async_trait]
pub trait TokenSource: Send + Sync {
    /// A currently valid access token.
    async fn token(&self) -> Result<String>;
}

#[async_trait]
impl<F> TokenSource for F
where
    F: Fn() -> TokenFuture + Send + Sync,
{
    async fn token(&self) -> Result<String> {
        (self)().await
    }
}

/// A fixed access token (tests, short-lived scripts).
#[derive(Clone)]
pub struct StaticToken(String);

impl StaticToken {
    /// Wrap `token`.
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }
}

impl fmt::Debug for StaticToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StaticToken(<redacted>)")
    }
}

#[async_trait]
impl TokenSource for StaticToken {
    async fn token(&self) -> Result<String> {
        if self.0.is_empty() {
            return Err(NexuraError::ProviderAuth { provider: crate::error::PROVIDER.into(), message: "empty Vertex access token".into() });
        }
        Ok(self.0.clone())
    }
}

/// Vertex AI target and credentials for [`AnthropicChat::new_vertex`](crate::AnthropicChat::new_vertex).
#[derive(Clone)]
pub struct VertexConfig {
    /// Google Cloud project id.
    pub project: String,
    /// `global`, a multi-region (`us`, `eu`) or a region such as `us-east5`.
    pub location: String,
    /// Bearer-token source.
    pub tokens: Arc<dyn TokenSource>,
    /// Override the scheme+host (private endpoints, tests). Default: derived from `location`.
    pub base_url: Option<String>,
}

impl fmt::Debug for VertexConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VertexConfig").field("project", &self.project).field("location", &self.location).field("base_url", &self.base_url).finish_non_exhaustive()
    }
}

impl VertexConfig {
    /// Target `project`/`location` with `tokens`.
    pub fn new(project: impl Into<String>, location: impl Into<String>, tokens: Arc<dyn TokenSource>) -> Self {
        Self { project: project.into(), location: location.into(), tokens, base_url: None }
    }

    /// Override the scheme and host.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into().trim_end_matches('/').to_string());
        self
    }

    /// Scheme+host: `global` -> `aiplatform.googleapis.com`, `us`/`eu` ->
    /// `aiplatform.{geo}.rep.googleapis.com`, otherwise `{location}-aiplatform.googleapis.com`.
    pub fn host_url(&self) -> String {
        if let Some(b) = &self.base_url {
            return b.clone();
        }
        match self.location.as_str() {
            "global" => "https://aiplatform.googleapis.com".to_string(),
            "us" | "eu" => format!("https://aiplatform.{}.rep.googleapis.com", self.location),
            l => format!("https://{l}-aiplatform.googleapis.com"),
        }
    }

    /// Full URL for `model` (`rawPredict` or `streamRawPredict`).
    pub fn model_url(&self, model: &str, stream: bool) -> String {
        format!(
            "{}/v1/projects/{}/locations/{}/publishers/anthropic/models/{}:{}",
            self.host_url(),
            self.project,
            self.location,
            model,
            if stream { "streamRawPredict" } else { "rawPredict" }
        )
    }
}
