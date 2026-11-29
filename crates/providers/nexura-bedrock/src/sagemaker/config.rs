//! [`SageMakerConfig`]: endpoint, SigV4 credentials and the signed-request helper.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use chrono::Utc;
use nexura_core::context::ExecutionContext;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{DynTransport, HttpRequest, HttpResponse, ReqwestTransport};

use super::wire::map_http_error;
use crate::config::{encode_model_id, Clock};
use crate::sigv4::{sign_request, AwsCredentials, SigningRequest};

/// SigV4 signing name of the SageMaker runtime.
pub const SAGEMAKER_SERVICE: &str = "sagemaker";

/// Header selecting an inference component on a multi-component endpoint
/// (<https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html>).
pub const INFERENCE_COMPONENT_HEADER: &str = "X-Amzn-SageMaker-Inference-Component";

/// Connection settings for one SageMaker real-time endpoint.
#[derive(Clone)]
pub struct SageMakerConfig {
    /// AWS region (endpoint host and signature scope).
    pub region: String,
    /// Endpoint name (`/endpoints/{name}/invocations`).
    pub endpoint_name: String,
    /// Scheme+host, default `https://runtime.sagemaker.{region}.amazonaws.com` (`.amazonaws.com.cn` in China).
    pub base_url: String,
    /// SigV4 credentials; `None` sends unsigned requests (gateways, tests).
    pub credentials: Option<AwsCredentials>,
    /// Sent as `X-Amzn-SageMaker-Inference-Component` when set.
    pub inference_component: Option<String>,
    /// Extra headers on every request.
    pub extra_headers: BTreeMap<String, String>,
    /// Default timeout.
    pub timeout: Duration,
    /// HTTP transport.
    pub transport: DynTransport,
    /// Signing clock override.
    pub clock: Option<Clock>,
}

impl fmt::Debug for SageMakerConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SageMakerConfig")
            .field("region", &self.region)
            .field("endpoint_name", &self.endpoint_name)
            .field("base_url", &self.base_url)
            .field("credentials", &self.credentials)
            .field("inference_component", &self.inference_component)
            .finish()
    }
}

impl SageMakerConfig {
    /// Builder for `endpoint_name`.
    pub fn builder(endpoint_name: impl Into<String>) -> SageMakerConfigBuilder {
        SageMakerConfigBuilder { endpoint: endpoint_name.into(), ..Default::default() }
    }

    /// `{base}/endpoints/{name}`.
    pub fn endpoint_url(&self) -> String {
        format!("{}/endpoints/{}", self.base_url, encode_model_id(&self.endpoint_name))
    }

    /// `.../invocations` or `.../invocations-response-stream`.
    pub fn invocations_url(&self, stream: bool) -> String {
        format!("{}/{}", self.endpoint_url(), if stream { "invocations-response-stream" } else { "invocations" })
    }

    pub(crate) fn secrets(&self) -> Vec<String> {
        self.credentials.iter().flat_map(|c| std::iter::once(c.secret_access_key.clone()).chain(c.session_token.clone())).collect()
    }

    /// POST `payload` (JSON bytes) to the invocations URL, SigV4-signed with service `sagemaker`.
    /// Non-2xx responses become typed errors labelled `sagemaker`.
    pub(crate) async fn invoke(
        &self,
        stream: bool,
        payload: Vec<u8>,
        extra: &[(String, String)],
        timeout: Option<Duration>,
        ctx: Option<&ExecutionContext>,
    ) -> Result<HttpResponse> {
        let url = self.invocations_url(stream);
        let mut headers: Vec<(String, String)> = vec![("content-type".into(), "application/json".into())];
        if let Some(c) = &self.inference_component {
            headers.push((INFERENCE_COMPONENT_HEADER.to_ascii_lowercase(), c.clone()));
        }
        for (k, v) in self.extra_headers.iter().chain(extra.iter().map(|(k, v)| (k, v))) {
            headers.retain(|(n, _)| !n.eq_ignore_ascii_case(k));
            headers.push((k.clone(), v.clone()));
        }
        if let Some(creds) = &self.credentials {
            let time = self.clock.as_ref().map(|c| c()).unwrap_or_else(Utc::now);
            let signed = sign_request(
                creds,
                &SigningRequest {
                    method: "POST",
                    url: &url,
                    headers: &headers,
                    body: &payload,
                    region: &self.region,
                    service: SAGEMAKER_SERVICE,
                    time,
                    include_content_sha256: false,
                },
            )?;
            headers.extend(signed.headers);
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
        let secrets = self.secrets();
        let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
        Err(map_http_error(status, error_type.as_deref(), retry_after, &text, &refs))
    }
}

type EnvFn = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Builder for [`SageMakerConfig`].
pub struct SageMakerConfigBuilder {
    endpoint: String,
    region: Option<String>,
    base_url: Option<String>,
    credentials: Option<AwsCredentials>,
    inference_component: Option<String>,
    extra_headers: BTreeMap<String, String>,
    timeout: Option<Duration>,
    transport: Option<DynTransport>,
    clock: Option<Clock>,
    env: Option<EnvFn>,
    no_auth: bool,
}

impl Default for SageMakerConfigBuilder {
    fn default() -> Self {
        Self {
            endpoint: String::new(),
            region: None,
            base_url: None,
            credentials: None,
            inference_component: None,
            extra_headers: BTreeMap::new(),
            timeout: None,
            transport: None,
            clock: None,
            env: Some(Arc::new(|n| std::env::var(n).ok())),
            no_auth: false,
        }
    }
}

impl SageMakerConfigBuilder {
    /// AWS region (else `AWS_REGION`, `AWS_REGION_NAME`, `AWS_DEFAULT_REGION`).
    pub fn region(mut self, r: impl Into<String>) -> Self {
        self.region = Some(r.into());
        self
    }
    /// Override scheme+host (VPC endpoints, test servers).
    pub fn base_url(mut self, u: impl Into<String>) -> Self {
        self.base_url = Some(u.into());
        self
    }
    /// Explicit SigV4 credentials (else `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`/`AWS_SESSION_TOKEN`).
    pub fn credentials(mut self, c: AwsCredentials) -> Self {
        self.credentials = Some(c);
        self
    }
    /// Send unsigned requests.
    pub fn no_auth(mut self) -> Self {
        self.no_auth = true;
        self
    }
    /// Target an inference component (`X-Amzn-SageMaker-Inference-Component`).
    pub fn inference_component(mut self, name: impl Into<String>) -> Self {
        self.inference_component = Some(name.into());
        self
    }
    /// Extra header on every request.
    pub fn extra_header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.extra_headers.insert(k.into(), v.into());
        self
    }
    /// Default timeout (default 600 s).
    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = Some(t);
        self
    }
    /// Inject the HTTP transport.
    pub fn transport(mut self, t: DynTransport) -> Self {
        self.transport = Some(t);
        self
    }
    /// Signing clock (tests).
    pub fn clock(mut self, c: impl Fn() -> chrono::DateTime<Utc> + Send + Sync + 'static) -> Self {
        self.clock = Some(Arc::new(c));
        self
    }
    /// Do not read the environment.
    pub fn no_env(mut self) -> Self {
        self.env = None;
        self
    }
    /// Read configuration from `f` instead of the process environment.
    pub fn env_lookup(mut self, f: impl Fn(&str) -> Option<String> + Send + Sync + 'static) -> Self {
        self.env = Some(Arc::new(f));
        self
    }

    /// Finish. Fails without an endpoint name, a region, or (unless `no_auth`/`base_url`) credentials.
    /// Bedrock API keys are not used: SageMaker needs SigV4.
    pub fn build(self) -> Result<SageMakerConfig> {
        if self.endpoint.trim().is_empty() {
            return Err(NexuraError::Config("sagemaker: endpoint name must not be empty".into()));
        }
        let env = |n: &str| self.env.as_ref().and_then(|f| f(n)).filter(|v| !v.is_empty());
        let credentials = if self.no_auth {
            None
        } else {
            match self.credentials.clone().or_else(|| self.env.as_ref().and_then(|f| AwsCredentials::from_lookup(&**f))) {
                Some(c) => Some(c),
                None if self.base_url.is_some() => None,
                None => return Err(NexuraError::Config("sagemaker: no AWS credentials (set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or pass them)".into())),
            }
        };
        let region = self.region.clone().or_else(|| env("AWS_REGION")).or_else(|| env("AWS_REGION_NAME")).or_else(|| env("AWS_DEFAULT_REGION"));
        let region = match region {
            Some(r) => r,
            None if self.base_url.is_some() && credentials.is_none() => "us-east-1".to_string(),
            None => return Err(NexuraError::Config("sagemaker: no region (set AWS_REGION or call .region(..))".into())),
        };
        let base_url = match &self.base_url {
            Some(u) => u.trim_end_matches('/').to_string(),
            None => {
                let suffix = if region.starts_with("cn-") { "amazonaws.com.cn" } else { "amazonaws.com" };
                format!("https://runtime.sagemaker.{region}.{suffix}")
            }
        };
        Ok(SageMakerConfig {
            region,
            endpoint_name: self.endpoint,
            base_url,
            credentials,
            inference_component: self.inference_component,
            extra_headers: self.extra_headers,
            timeout: self.timeout.unwrap_or(Duration::from_secs(600)),
            transport: self.transport.unwrap_or_else(ReqwestTransport::shared),
            clock: self.clock,
        })
    }
}
