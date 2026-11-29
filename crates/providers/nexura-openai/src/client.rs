//! Shared request plumbing: headers, auth, cancellation and error mapping.

use std::collections::BTreeMap;
use std::time::Duration;

use nexura_core::http::{DynTransport, HttpRequest, HttpResponse, ReqwestTransport};
use nexura_core::Multipart;
use nexura_core::{ExecutionContext, NexuraError, Result};
use serde_json::{Map, Value};

use crate::config::{AuthStyle, OpenAIConfig};
use crate::error::error_from_response;

#[derive(Clone)]
pub(crate) struct Client {
    pub config: OpenAIConfig,
    pub transport: DynTransport,
}

impl Client {
    pub fn new(config: OpenAIConfig) -> Self {
        Self { config, transport: ReqwestTransport::shared() }
    }

    fn secrets(&self) -> Vec<&str> {
        self.config.api_key.as_deref().into_iter().collect()
    }

    /// Auth, organisation and default headers (later entries win over earlier ones with the same
    /// case-insensitive name).
    fn base_headers(&self, accept: &str, extra_headers: &BTreeMap<String, String>) -> Vec<(String, String)> {
        let mut headers: Vec<(String, String)> = Vec::new();
        headers.push(("accept".into(), accept.into()));
        if let Some(key) = &self.config.api_key {
            match &self.config.auth {
                AuthStyle::Bearer => headers.push(("authorization".into(), format!("Bearer {key}"))),
                AuthStyle::ApiKeyHeader(name) => headers.push((name.clone(), key.clone())),
                AuthStyle::AzureApiKey => headers.push(("api-key".into(), key.clone())),
                AuthStyle::Token => headers.push(("authorization".into(), format!("Token {key}"))),
            }
        }
        if let Some(o) = &self.config.organization {
            headers.push(("openai-organization".into(), o.clone()));
        }
        if let Some(p) = &self.config.project {
            headers.push(("openai-project".into(), p.clone()));
        }
        for (k, v) in self.config.default_headers.iter().chain(extra_headers.iter()) {
            headers.push((k.clone(), v.clone()));
        }
        let mut deduped: Vec<(String, String)> = Vec::with_capacity(headers.len());
        for (k, v) in headers {
            deduped.retain(|(ek, _)| !ek.eq_ignore_ascii_case(&k));
            deduped.push((k, v));
        }
        deduped
    }

    /// Build a POST request for `url` with auth, default and per-request headers.
    pub fn post(&self, url: String, body: &Value, stream: bool, extra_headers: &BTreeMap<String, String>, timeout: Option<Duration>) -> HttpRequest {
        let accept = if stream { "text/event-stream" } else { "application/json" };
        self.post_accept(url, body, accept, extra_headers, timeout)
    }

    /// Like [`post`](Self::post) with an explicit `accept` header (binary responses).
    pub fn post_accept(&self, url: String, body: &Value, accept: &str, extra_headers: &BTreeMap<String, String>, timeout: Option<Duration>) -> HttpRequest {
        let mut req = HttpRequest::post(url).timeout(timeout.or(self.config.timeout));
        req.headers = self.base_headers(accept, extra_headers);
        req.json(body)
    }

    /// Build a `multipart/form-data` POST request; the boundary travels in `content-type`.
    pub fn post_multipart(&self, url: String, form: Multipart, accept: &str) -> HttpRequest {
        let mut req = HttpRequest::post(url).timeout(self.config.timeout);
        req.headers = self.base_headers(accept, &BTreeMap::new());
        form.apply(req)
    }

    /// Send, honouring cancellation; non-2xx responses become typed errors.
    pub async fn send(&self, req: HttpRequest, ctx: &ExecutionContext) -> Result<HttpResponse> {
        ctx.check_cancelled()?;
        let fut = self.transport.send(req);
        let resp = tokio::select! {
            biased;
            _ = ctx.cancel.cancelled() => return Err(NexuraError::Cancelled),
            r = fut => r?,
        };
        if resp.is_success() {
            Ok(resp)
        } else {
            Err(error_from_response(&self.config.provider, resp, &self.secrets()).await)
        }
    }

    /// Redaction list for in-band errors.
    pub fn redact_list(&self) -> Vec<String> {
        self.config.api_key.iter().cloned().collect()
    }
}

/// Merge `extra` into `body` shallowly (extra wins).
pub(crate) fn merge_extra(body: &mut Map<String, Value>, extra: &Option<Map<String, Value>>) {
    if let Some(e) = extra {
        for (k, v) in e {
            body.insert(k.clone(), v.clone());
        }
    }
}
