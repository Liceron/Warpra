//! Webhooks (spec 7.12): URL validation with an SSRF destination policy, delivery through
//! `nexura_tools::netpolicy::PinnedTransport` (the connection is pinned to the vetted addresses, no
//! redirects), an HMAC-SHA256 signature and 3 retries. [`redact_url`] is shared by the API
//! (`kwargs.webhook`) and the sender's logs.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hmac::{Hmac, Mac};
use nexura_core::http::{HttpRequest, HttpTransport};
use nexura_tools::netpolicy::{DestinationPolicy, PinnedTransport, Resolver, SystemResolver};
use serde_json::Value;
use sha2::Sha256;

use crate::config::{resolve_env_templates, ConfigError, EnvLookup, WebhookUrlPolicy, WebhooksConfig};
use crate::db::RunRow;
use crate::error::ApiError;

/// Validates and delivers webhooks.
#[async_trait]
pub trait WebhookSender: Send + Sync {
    /// Creation-time validation (422 `webhook_rejected` with the reason).
    async fn validate(&self, url: &str) -> Result<(), ApiError>;
    /// Deliver once for a terminal run (retries and logging inside; never fails the caller).
    async fn send(&self, run: &RunRow, values: Option<Value>, error: Option<Value>);
}

/// `scheme://host[:port]/path` without user info, query or fragment; `None` for unparsable URLs.
pub fn redact_url(url: &str) -> Option<String> {
    let u = url::Url::parse(url).ok()?;
    let host = u.host_str()?;
    let port = u.port().map(|p| format!(":{p}")).unwrap_or_default();
    Some(format!("{}://{host}{port}{}", u.scheme(), u.path()))
}

/// `sha256=<hex hmac-sha256(secret, body)>` (header `X-Nexura-Signature`).
pub fn signature(secret: &str, body: &[u8]) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("HMAC accepts any key length");
    mac.update(body);
    format!("sha256={}", hex::encode(mac.finalize().into_bytes()))
}

fn domain_allowed(host: &str, allowed: &[String]) -> bool {
    if allowed.is_empty() {
        return true;
    }
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    allowed.iter().any(|a| {
        let a = a.trim().to_ascii_lowercase();
        match a.strip_prefix("*.") {
            Some(suffix) => h.len() > suffix.len() + 1 && h.ends_with(&format!(".{suffix}")),
            None => h == a,
        }
    })
}

/// The webhook sender of the server.
pub struct HttpWebhookSender {
    policy: WebhookUrlPolicy,
    headers: Vec<(String, String)>,
    secret: Option<String>,
    disabled: bool,
    resolver: Arc<dyn Resolver>,
    transport: Arc<dyn HttpTransport>,
    /// Delays before the retries (spec: 1 s, 4 s, 16 s).
    pub backoff: Vec<Duration>,
    /// Per-attempt timeout (10 s).
    pub timeout: Duration,
}

impl HttpWebhookSender {
    /// From the `webhooks` config: header templates are resolved now (only `env_prefix` variables;
    /// a missing variable is a startup error).
    pub fn from_config(cfg: &WebhooksConfig, disabled: bool, env: &EnvLookup) -> Result<Self, ConfigError> {
        let mut headers = Vec::new();
        for (k, v) in &cfg.headers {
            let e = env.clone();
            headers.push((k.clone(), resolve_env_templates(v, &move |name: &str| e(name), Some(&cfg.env_prefix))?));
        }
        let resolver: Arc<dyn Resolver> = Arc::new(SystemResolver);
        let policy = Self::destination(&cfg.url);
        Ok(HttpWebhookSender {
            policy: cfg.url.clone(),
            headers,
            secret: cfg.signing_secret.clone().filter(|s| !s.is_empty()),
            disabled,
            transport: Arc::new(PinnedTransport::new(policy, resolver.clone())),
            resolver,
            backoff: vec![Duration::from_secs(1), Duration::from_secs(4), Duration::from_secs(16)],
            timeout: Duration::from_secs(10),
        })
    }

    /// Replace the transport and resolver (tests).
    pub fn with_transport(mut self, transport: Arc<dyn HttpTransport>, resolver: Arc<dyn Resolver>) -> Self {
        self.transport = transport;
        self.resolver = resolver;
        self
    }

    /// The SSRF policy of a URL policy: no loopback, no private ranges, except `allowed_private_hosts`;
    /// metadata / link-local addresses never.
    pub fn destination(p: &WebhookUrlPolicy) -> DestinationPolicy {
        DestinationPolicy {
            allow_loopback: false,
            allow_private_ranges: false,
            allowed_hosts: p.allowed_private_hosts.clone(),
            allowed_schemes: if p.require_https { vec!["https".into()] } else { vec!["http".into(), "https".into()] },
        }
    }

    /// Full validation of a webhook URL (spec 7.12): `Err(reason)` when rejected.
    pub async fn check(&self, url: &str) -> Result<url::Url, String> {
        if url.len() > self.policy.max_url_length {
            return Err(format!("the URL is longer than {} characters", self.policy.max_url_length));
        }
        let u = url::Url::parse(url).map_err(|_| "the webhook must be an absolute http(s) URL".to_string())?;
        match u.scheme() {
            "https" => {}
            "http" if !self.policy.require_https => {}
            "http" => return Err("webhooks must use https (webhooks.url.require_https)".into()),
            other => return Err(format!("scheme '{other}' is not allowed")),
        }
        if !u.username().is_empty() || u.password().is_some() {
            return Err("URLs with user info are not allowed".into());
        }
        let host = u.host_str().ok_or_else(|| "the URL has no host".to_string())?.to_string();
        if !domain_allowed(&host, &self.policy.allowed_domains) {
            return Err(format!("host '{host}' is not in webhooks.url.allowed_domains"));
        }
        let port = u.port_or_known_default().unwrap_or(443);
        if !self.policy.allowed_ports.is_empty() && !self.policy.allowed_ports.contains(&port) {
            return Err(format!("port {port} is not in webhooks.url.allowed_ports"));
        }
        Self::destination(&self.policy).check_url(url, self.resolver.as_ref()).await.map_err(|e| e.to_string())?;
        Ok(u)
    }

    /// The JSON body of a delivery (spec 7.12).
    pub fn body(run: &RunRow, values: Option<Value>, error: Option<Value>) -> Value {
        let mut v = serde_json::to_value(run.to_wire()).unwrap_or(Value::Null);
        if let Some(o) = v.as_object_mut() {
            o.insert("values".into(), values.unwrap_or(Value::Null));
            o.insert("error".into(), error.unwrap_or(Value::Null));
            o.insert("webhook_sent_at".into(), Value::String(crate::util::fmt_ts(&crate::util::now())));
        }
        v
    }

    /// Deliver with retries; returns the final HTTP status (or `None` on a connection failure / rejection).
    pub async fn deliver(&self, url: &str, body: &Value) -> Option<u16> {
        let redacted = redact_url(url).unwrap_or_else(|| "<invalid url>".into());
        if let Err(reason) = self.check(url).await {
            tracing::warn!(url = %redacted, reason = %reason, "webhook rejected at delivery");
            return None;
        }
        let bytes = serde_json::to_vec(body).unwrap_or_default();
        let mut attempt = 0usize;
        loop {
            let mut req = HttpRequest::post(url).body(bytes.clone()).timeout(Some(self.timeout));
            req = req.header("content-type", "application/json").header("user-agent", format!("warpra-server/{}", env!("CARGO_PKG_VERSION")));
            for (k, v) in &self.headers {
                req = req.header(k.clone(), v.clone());
            }
            if let Some(s) = &self.secret {
                req = req.header("x-nexura-signature", signature(s, &bytes));
            }
            let status = match self.transport.send(req).await {
                Ok(resp) => {
                    let s = resp.status;
                    let _ = resp.bytes().await;
                    Some(s)
                }
                Err(e) => {
                    tracing::debug!(url = %redacted, error = %nexura_core::http::safe_error_snippet(&e.to_string(), &[]), "webhook attempt failed");
                    None
                }
            };
            let retry = match status {
                None => true,
                Some(s) => s == 429 || s >= 500,
            };
            if !retry || attempt >= self.backoff.len() {
                match status {
                    Some(s) if (200..300).contains(&s) => tracing::info!(url = %redacted, status = s, "webhook delivered"),
                    Some(s) => tracing::warn!(url = %redacted, status = s, "webhook failed"),
                    None => tracing::warn!(url = %redacted, "webhook failed: connection error"),
                }
                return status;
            }
            tokio::time::sleep(self.backoff[attempt]).await;
            attempt += 1;
        }
    }
}

#[async_trait]
impl WebhookSender for HttpWebhookSender {
    async fn validate(&self, url: &str) -> Result<(), ApiError> {
        if self.disabled {
            return Ok(());
        }
        self.check(url).await.map(|_| ()).map_err(|reason| ApiError::unprocessable("webhook_rejected", format!("webhook rejected: {reason}")).with_param("webhook"))
    }

    async fn send(&self, run: &RunRow, values: Option<Value>, error: Option<Value>) {
        if self.disabled {
            return;
        }
        let Some(url) = run.webhook.clone() else { return };
        let body = Self::body(run, values, error);
        self.deliver(&url, &body).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::http::{MockResponse, MockTransport};
    use nexura_tools::netpolicy::StaticResolver;

    fn sender(policy: serde_json::Value, resolver: StaticResolver) -> (HttpWebhookSender, MockTransport) {
        let mut cfg: WebhooksConfig = serde_json::from_value(serde_json::json!({"signing_secret": "s3cret"})).unwrap();
        cfg.url = serde_json::from_value(policy).unwrap();
        cfg.headers.insert("X-Team".into(), "${{ env.LG_WEBHOOK_TEAM }}".into());
        let env: EnvLookup = Arc::new(|k: &str| (k == "LG_WEBHOOK_TEAM").then(|| "core".to_string()));
        let mock = MockTransport::new();
        let mut s = HttpWebhookSender::from_config(&cfg, false, &env).unwrap().with_transport(Arc::new(mock.clone()), Arc::new(resolver));
        s.backoff = vec![Duration::ZERO; 3];
        (s, mock)
    }

    #[tokio::test]
    async fn validation_rules() {
        let r = StaticResolver::new().with("hooks.example.com", &["93.184.216.34"]).with("mixed.example.com", &["93.184.216.34", "10.0.0.5"]).with("inner.example.com", &["10.1.2.3"]);
        let (s, _) = sender(serde_json::json!({}), r.clone());
        assert!(s.validate("https://hooks.example.com/x?token=1").await.is_ok());
        for bad in ["http://hooks.example.com/x", "https://u:p@hooks.example.com/", "/relative", "https://mixed.example.com/", "https://inner.example.com/", "https://169.254.169.254/latest", "https://127.0.0.1/"] {
            let e = s.validate(bad).await.unwrap_err();
            assert_eq!(e.code, "webhook_rejected", "{bad}");
            assert!(!e.detail.contains("token"), "{bad}");
        }
        let (s, _) = sender(serde_json::json!({"require_https": false, "allowed_domains": ["*.example.com"], "allowed_ports": [443, 8443], "allowed_private_hosts": ["inner.example.com"]}), r);
        assert!(s.validate("https://inner.example.com/").await.is_ok(), "allow-listed private host");
        assert!(s.validate("https://example.com/").await.is_err(), "*.domain does not match the apex");
        assert!(s.validate("http://hooks.example.com/").await.is_err(), "port 80 not allowed");
        assert!(s.validate("https://hooks.example.com:8443/").await.is_ok());
    }

    #[tokio::test]
    async fn delivery_signature_and_retries() {
        let (s, mock) = sender(serde_json::json!({}), StaticResolver::new().with("hooks.example.com", &["93.184.216.34"]));
        mock.push(MockResponse::text(503, "busy"));
        mock.push(MockResponse::text(503, "busy"));
        mock.push(MockResponse::json(200, serde_json::json!({})));
        let body = serde_json::json!({"run_id": "r"});
        assert_eq!(s.deliver("https://hooks.example.com/h", &body).await, Some(200));
        let reqs = mock.requests();
        assert_eq!(reqs.len(), 3);
        let raw = serde_json::to_vec(&body).unwrap();
        assert_eq!(reqs[2].header_value("x-nexura-signature"), Some(signature("s3cret", &raw).as_str()));
        assert_eq!(reqs[2].header_value("x-team"), Some("core"));
        assert!(reqs[2].header_value("user-agent").unwrap().starts_with("warpra-server/"));
        assert_eq!(redact_url("https://u:p@hooks.example.com:8443/a/b?token=secret#x").as_deref(), Some("https://hooks.example.com:8443/a/b"));
        assert_eq!(redact_url("nope"), None);
    }

    #[test]
    fn header_templates_need_the_prefix() {
        let mut cfg = WebhooksConfig::default();
        cfg.headers.insert("A".into(), "${{ env.OTHER_VAR }}".into());
        let env: EnvLookup = Arc::new(|_: &str| Some("x".to_string()));
        assert!(HttpWebhookSender::from_config(&cfg, false, &env).is_err());
    }
}
