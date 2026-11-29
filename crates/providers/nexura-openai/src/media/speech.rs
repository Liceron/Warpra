//! Text to speech (`audio/speech`): JSON request, binary response streamed to the caller.

use async_trait::async_trait;
use nexura_core::http::DynTransport;
use nexura_core::{audio_content_type, ExecutionContext, Result, SpeechAudio, SpeechModel, SpeechRequest};
use serde_json::{json, Map, Value};

use super::{merge, spec_config, MediaClient};
use crate::config::OpenAIConfig;
use crate::spec::ProviderSpec;
use crate::spec_config::SpecOptions;

/// A [`SpeechModel`] over an OpenAI-compatible `/audio/speech` endpoint.
#[derive(Clone)]
pub struct OpenAISpeech {
    inner: MediaClient,
}

impl OpenAISpeech {
    /// Create a speech client using the shared `reqwest` transport.
    pub fn new(config: OpenAIConfig, model: impl Into<String>) -> Self {
        Self { inner: MediaClient::new(config, model) }
    }

    /// Create a speech client for a catalogue [`ProviderSpec`]; capability error unless the spec flags `speech`.
    pub fn from_spec(spec: &ProviderSpec, model: &str, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Self::from_spec_with(spec, model, SpecOptions::default(), lookup_env)
    }

    /// Like [`from_spec`](Self::from_spec) with explicit key, base or API version.
    pub fn from_spec_with(spec: &ProviderSpec, model: &str, opts: SpecOptions, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Ok(Self::new(spec_config(spec, spec.speech, "speech", model, opts, lookup_env)?, model))
    }

    /// Replace the HTTP transport (tests inject `MockTransport`).
    pub fn with_transport(mut self, transport: DynTransport) -> Self {
        self.inner = self.inner.with_transport(transport);
        self
    }

    /// The JSON body of a synthesis request.
    pub fn build_body(&self, req: &SpeechRequest) -> Value {
        let mut body = Map::new();
        self.inner.put_model(&mut body);
        body.insert("input".into(), json!(req.input));
        body.insert("voice".into(), json!(req.voice));
        if let Some(f) = &req.response_format {
            body.insert("response_format".into(), json!(f));
        }
        if let Some(s) = req.speed {
            body.insert("speed".into(), json!(s));
        }
        if let Some(i) = &req.instructions {
            body.insert("instructions".into(), json!(i));
        }
        merge(&mut body, &req.extra);
        Value::Object(body)
    }
}

#[async_trait]
impl SpeechModel for OpenAISpeech {
    fn model_id(&self) -> &str {
        &self.inner.id
    }

    async fn synthesize(&self, request: SpeechRequest, ctx: &ExecutionContext) -> Result<SpeechAudio> {
        request.validate()?;
        let req = self.inner.json_request("audio/speech", &self.build_body(&request), "*/*");
        let resp = self.inner.client.send(req, ctx).await?;
        let header_ct = resp
            .header("content-type")
            .map(|c| c.split(';').next().unwrap_or(c).trim().to_ascii_lowercase())
            .filter(|c| !c.is_empty() && c != "application/json" && c != "application/octet-stream");
        let format = request.response_format.as_deref().or_else(|| request.extra.get("response_format").and_then(Value::as_str));
        let content_type = header_ct.unwrap_or_else(|| audio_content_type(format).to_string());
        Ok(SpeechAudio { content_type, body: resp.body })
    }
}
