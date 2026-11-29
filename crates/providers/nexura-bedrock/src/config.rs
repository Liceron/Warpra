//! [`BedrockConfig`], authentication selection and the signed-request helper.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use chrono::{DateTime, Utc};
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{DynTransport, HttpRequest, HttpResponse, ReqwestTransport};
use percent_encoding::{utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use serde_json::{Map, Value};

use crate::error::from_http_error;
use crate::sigv4::{sign_request, AwsCredentials, SigningRequest};

/// SigV4 signing name of the Bedrock runtime.
pub const SIGNING_SERVICE: &str = "bedrock";

const PATH_SET: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'_').remove(b'.').remove(b'~');

/// Percent-encode a model id / ARN / inference-profile id for use as one URL path segment
/// (`:` becomes `%3A`, `/` becomes `%2F`).
pub fn encode_model_id(model_id: &str) -> String {
    utf8_percent_encode(model_id, PATH_SET).to_string()
}

/// How requests are authenticated.
#[derive(Clone, PartialEq, Eq)]
pub enum BedrockAuth {
    /// AWS Signature Version 4 with access keys (optionally temporary credentials).
    Sigv4(AwsCredentials),
    /// Bedrock API key (`Authorization: Bearer ...`, env `AWS_BEARER_TOKEN_BEDROCK`).
    Bearer(String),
    /// No authentication (custom gateways / test servers only).
    None,
}

impl fmt::Debug for BedrockAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BedrockAuth::Sigv4(c) => f.debug_tuple("Sigv4").field(c).finish(),
            BedrockAuth::Bearer(_) => f.write_str("Bearer(***)"),
            BedrockAuth::None => f.write_str("None"),
        }
    }
}

impl BedrockAuth {
    /// Secrets that must never appear in error messages.
    pub(crate) fn secrets(&self) -> Vec<String> {
        match self {
            BedrockAuth::Sigv4(c) => {
                let mut v = vec![c.secret_access_key.clone()];
                v.extend(c.session_token.clone());
                v
            }
            BedrockAuth::Bearer(t) => vec![t.clone()],
            BedrockAuth::None => Vec::new(),
        }
    }
}

/// Clock used for signing (injectable for deterministic tests).
pub type Clock = Arc<dyn Fn() -> DateTime<Utc> + Send + Sync>;

/// Configuration shared by [`BedrockChat`](crate::BedrockChat) and
/// [`BedrockEmbeddings`](crate::BedrockEmbeddings). `model` is a model id, ARN or inference profile.
#[derive(Clone)]
pub struct BedrockConfig {
    /// AWS region used for the endpoint and the signature scope.
    pub region: String,
    /// Endpoint base URL without trailing slash (default `https://bedrock-runtime.{region}.amazonaws.com`).
    pub base_url: String,
    /// Authentication.
    pub auth: BedrockAuth,
    /// Model id (e.g. `anthropic.claude-3-5-sonnet-20241022-v2:0`, `us.amazon.nova-pro-v1:0`) or ARN.
    pub model: String,
    /// Default request timeout.
    pub timeout: Duration,
    /// Extra headers on every request.
    pub extra_headers: BTreeMap<String, String>,
    /// Fields merged into every chat request's `additionalModelRequestFields`.
    pub additional_model_request_fields: Map<String, Value>,
    /// HTTP transport (inject a `MockTransport` in tests).
    pub transport: DynTransport,
    /// Signing clock override.
    pub clock: Option<Clock>,
}

impl fmt::Debug for BedrockConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BedrockConfig")
            .field("region", &self.region)
            .field("base_url", &self.base_url)
            .field("auth", &self.auth)
            .field("model", &self.model)
            .field("timeout", &self.timeout)
            .finish()
    }
}

impl BedrockConfig {
    /// Start a builder for `model`.
    pub fn builder(model: impl Into<String>) -> BedrockConfigBuilder {
        BedrockConfigBuilder::new(model)
    }

    /// `{base}/model/{encoded model id}/{operation}`.
    pub fn operation_url(&self, operation: &str) -> String {
        format!("{}/model/{}/{}", self.base_url, encode_model_id(&self.model), operation)
    }

    /// POST a JSON body to `operation` (`converse`, `converse-stream`, `invoke`), authenticating per
    /// [`BedrockAuth`]; non-2xx responses become typed errors.
    pub(crate) async fn post(
        &self,
        operation: &str,
        body: &Value,
        extra: &BTreeMap<String, String>,
        timeout: Option<Duration>,
        ctx: Option<&ExecutionContext>,
    ) -> Result<HttpResponse> {
        self.post_url(SIGNING_SERVICE, self.operation_url(operation), body, extra, timeout, ctx).await
    }

    /// POST `body` to an arbitrary `url` signed for SigV4 `service` (for example
    /// `bedrock-agent-runtime` hosts, which sign as `bedrock`).
    pub(crate) async fn post_url(
        &self,
        service: &str,
        url: String,
        body: &Value,
        extra: &BTreeMap<String, String>,
        timeout: Option<Duration>,
        ctx: Option<&ExecutionContext>,
    ) -> Result<HttpResponse> {
        let payload = serde_json::to_vec(body)?;
        let mut headers: Vec<(String, String)> = vec![("content-type".into(), "application/json".into())];
        for (k, v) in self.extra_headers.iter().chain(extra.iter()) {
            headers.retain(|(n, _)| !n.eq_ignore_ascii_case(k));
            headers.push((k.clone(), v.clone()));
        }
        match &self.auth {
            BedrockAuth::Sigv4(creds) => {
                let time = self.clock.as_ref().map(|c| c()).unwrap_or_else(Utc::now);
                let signed = sign_request(
                    creds,
                    &SigningRequest {
                        method: "POST",
                        url: &url,
                        headers: &headers,
                        body: &payload,
                        region: &self.region,
                        service,
                        time,
                        include_content_sha256: true,
                    },
                )?;
                headers.extend(signed.headers);
            }
            BedrockAuth::Bearer(t) => headers.push(("authorization".into(), format!("Bearer {t}"))),
            BedrockAuth::None => {}
        }
        let mut http = HttpRequest::post(url).body(Bytes::from(payload)).timeout(Some(timeout.unwrap_or(self.timeout)));
        http.headers = headers;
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
        let error_type = resp.header("x-amzn-errortype").map(String::from);
        let text = resp.text().await.unwrap_or_default();
        let secrets = self.auth.secrets();
        let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        Err(from_http_error(status, error_type.as_deref(), retry_after, &text, &refs))
    }
}

type EnvFn = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Builder for [`BedrockConfig`].
pub struct BedrockConfigBuilder {
    region: Option<String>,
    base_url: Option<String>,
    auth: Option<BedrockAuth>,
    model: String,
    timeout: Duration,
    extra_headers: BTreeMap<String, String>,
    additional: Map<String, Value>,
    transport: Option<DynTransport>,
    clock: Option<Clock>,
    env: Option<EnvFn>,
}

impl BedrockConfigBuilder {
    fn new(model: impl Into<String>) -> Self {
        Self {
            region: None,
            base_url: None,
            auth: None,
            model: model.into(),
            timeout: Duration::from_secs(600),
            extra_headers: BTreeMap::new(),
            additional: Map::new(),
            transport: None,
            clock: None,
            env: Some(Arc::new(|n| std::env::var(n).ok())),
        }
    }

    /// AWS region (otherwise `AWS_REGION`, then `AWS_DEFAULT_REGION`).
    pub fn region(mut self, region: impl Into<String>) -> Self {
        self.region = Some(region.into());
        self
    }

    /// Override the endpoint (VPC endpoints, FIPS, gateways, test servers).
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Use explicit AWS credentials (SigV4).
    pub fn credentials(mut self, creds: AwsCredentials) -> Self {
        self.auth = Some(BedrockAuth::Sigv4(creds));
        self
    }

    /// Use a Bedrock API key (bearer authentication).
    pub fn bearer_token(mut self, token: impl Into<String>) -> Self {
        self.auth = Some(BedrockAuth::Bearer(token.into()));
        self
    }

    /// Send requests unauthenticated (custom gateways and tests).
    pub fn no_auth(mut self) -> Self {
        self.auth = Some(BedrockAuth::None);
        self
    }

    /// Do not read any environment variables.
    pub fn no_env(mut self) -> Self {
        self.env = None;
        self
    }

    /// Read configuration from `lookup` instead of the process environment.
    pub fn env_lookup(mut self, lookup: impl Fn(&str) -> Option<String> + Send + Sync + 'static) -> Self {
        self.env = Some(Arc::new(lookup));
        self
    }

    /// Override the model id.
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

    /// Add a default `additionalModelRequestFields` entry.
    pub fn additional_field(mut self, k: impl Into<String>, v: impl Into<Value>) -> Self {
        self.additional.insert(k.into(), v.into());
        self
    }

    /// Inject an HTTP transport.
    pub fn transport(mut self, t: DynTransport) -> Self {
        self.transport = Some(t);
        self
    }

    /// Override the signing clock (tests).
    pub fn clock(mut self, c: impl Fn() -> DateTime<Utc> + Send + Sync + 'static) -> Self {
        self.clock = Some(Arc::new(c));
        self
    }

    /// Finish. Environment resolution order: `AWS_BEARER_TOKEN_BEDROCK` (API key) wins over
    /// `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`/`AWS_SESSION_TOKEN`; the region comes from
    /// `AWS_REGION` then `AWS_DEFAULT_REGION`.
    pub fn build(self) -> Result<BedrockConfig> {
        if self.model.trim().is_empty() {
            return Err(NexuraError::Config("bedrock: model must not be empty".into()));
        }
        let env = |n: &str| self.env.as_ref().and_then(|f| f(n)).filter(|v| !v.is_empty());
        let auth = match self.auth.clone() {
            Some(a) => a,
            None => {
                if let Some(t) = env("AWS_BEARER_TOKEN_BEDROCK") {
                    BedrockAuth::Bearer(t)
                } else if let Some(c) = self.env.as_ref().and_then(|f| AwsCredentials::from_lookup(&**f)) {
                    BedrockAuth::Sigv4(c)
                } else if self.base_url.is_some() {
                    BedrockAuth::None
                } else {
                    return Err(NexuraError::Config(
                        "bedrock: no credentials (set AWS_BEARER_TOKEN_BEDROCK or AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY, or pass them explicitly)".into(),
                    ));
                }
            }
        };
        let region = self.region.clone().or_else(|| env("AWS_REGION")).or_else(|| env("AWS_DEFAULT_REGION"));
        let needs_region = self.base_url.is_none() || matches!(auth, BedrockAuth::Sigv4(_));
        let region = match region {
            Some(r) => r,
            None if needs_region => {
                return Err(NexuraError::Config("bedrock: no region (set AWS_REGION or call .region(..))".into()));
            }
            None => "us-east-1".to_string(),
        };
        let base_url = match &self.base_url {
            Some(u) => u.trim_end_matches('/').to_string(),
            None => format!("https://bedrock-runtime.{region}.amazonaws.com"),
        };
        Ok(BedrockConfig {
            region,
            base_url,
            auth,
            model: self.model,
            timeout: self.timeout,
            extra_headers: self.extra_headers,
            additional_model_request_fields: self.additional,
            transport: self.transport.unwrap_or_else(ReqwestTransport::shared),
            clock: self.clock,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> + Send + Sync + 'static {
        move |n| pairs.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string())
    }

    #[test]
    fn model_id_encoding() {
        assert_eq!(encode_model_id("anthropic.claude-3-sonnet-20240229-v1:0"), "anthropic.claude-3-sonnet-20240229-v1%3A0");
        assert_eq!(encode_model_id("us.amazon.nova-pro-v1:0"), "us.amazon.nova-pro-v1%3A0");
        assert_eq!(
            encode_model_id("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-3-7-sonnet-20250219-v1:0"),
            "arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Ainference-profile%2Fus.anthropic.claude-3-7-sonnet-20250219-v1%3A0"
        );
    }

    #[test]
    fn env_resolution_sigv4_and_region() {
        let c = BedrockConfig::builder("m")
            .env_lookup(env_of(&[("AWS_ACCESS_KEY_ID", "AK"), ("AWS_SECRET_ACCESS_KEY", "SK"), ("AWS_SESSION_TOKEN", "ST"), ("AWS_DEFAULT_REGION", "eu-west-1")]))
            .build()
            .unwrap();
        assert_eq!(c.region, "eu-west-1");
        assert_eq!(c.base_url, "https://bedrock-runtime.eu-west-1.amazonaws.com");
        match &c.auth {
            BedrockAuth::Sigv4(cr) => assert_eq!(cr.session_token.as_deref(), Some("ST")),
            other => panic!("{other:?}"),
        }
        // AWS_REGION beats AWS_DEFAULT_REGION.
        let c = BedrockConfig::builder("m")
            .env_lookup(env_of(&[("AWS_ACCESS_KEY_ID", "AK"), ("AWS_SECRET_ACCESS_KEY", "SK"), ("AWS_REGION", "us-west-2"), ("AWS_DEFAULT_REGION", "eu-west-1")]))
            .build()
            .unwrap();
        assert_eq!(c.region, "us-west-2");
    }

    #[test]
    fn bearer_env_wins_and_is_masked() {
        let c = BedrockConfig::builder("m")
            .env_lookup(env_of(&[("AWS_BEARER_TOKEN_BEDROCK", "bearer-secret"), ("AWS_ACCESS_KEY_ID", "AK"), ("AWS_SECRET_ACCESS_KEY", "SK"), ("AWS_REGION", "us-east-1")]))
            .build()
            .unwrap();
        assert!(matches!(c.auth, BedrockAuth::Bearer(_)));
        assert!(!format!("{c:?}").contains("bearer-secret"));
    }

    #[test]
    fn missing_pieces_error() {
        assert!(BedrockConfig::builder("m").no_env().region("us-east-1").build().is_err());
        assert!(BedrockConfig::builder("m").no_env().bearer_token("t").build().is_err()); // no region, default host
        assert!(BedrockConfig::builder("m").no_env().bearer_token("t").region("us-east-1").build().is_ok());
        assert!(BedrockConfig::builder("m").no_env().credentials(AwsCredentials::new("a", "b")).base_url("http://x").build().is_err()); // sigv4 needs a region
        assert!(BedrockConfig::builder("m").no_env().base_url("http://x/").build().is_ok());
        assert!(BedrockConfig::builder(" ").no_env().no_auth().base_url("http://x").build().is_err());
    }

    #[test]
    fn explicit_values_beat_env() {
        let c = BedrockConfig::builder("m")
            .env_lookup(env_of(&[("AWS_BEARER_TOKEN_BEDROCK", "env-token"), ("AWS_REGION", "eu-west-1")]))
            .credentials(AwsCredentials::new("AK", "SK"))
            .region("ap-south-1")
            .build()
            .unwrap();
        assert_eq!(c.region, "ap-south-1");
        assert!(matches!(c.auth, BedrockAuth::Sigv4(_)));
        assert_eq!(
            c.operation_url("converse"),
            "https://bedrock-runtime.ap-south-1.amazonaws.com/model/m/converse"
        );
    }
}
