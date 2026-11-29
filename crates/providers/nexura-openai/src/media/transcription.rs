//! Speech to text (`audio/transcriptions`, `audio/translations`).

use async_trait::async_trait;
use nexura_core::http::DynTransport;
use nexura_core::{ExecutionContext, Multipart, Result, TranscriptionModel, TranscriptionRequest, TranscriptionResult, Usage};
use serde_json::Value;

use super::{spec_config, MediaClient};
use crate::config::OpenAIConfig;
use crate::spec::ProviderSpec;
use crate::spec_config::SpecOptions;

/// A [`TranscriptionModel`] over an OpenAI-compatible audio endpoint.
#[derive(Clone)]
pub struct OpenAITranscription {
    inner: MediaClient,
}

impl OpenAITranscription {
    /// Create a transcription client using the shared `reqwest` transport.
    pub fn new(config: OpenAIConfig, model: impl Into<String>) -> Self {
        Self { inner: MediaClient::new(config, model) }
    }

    /// Create a transcription client for a catalogue [`ProviderSpec`]; capability error unless the spec flags `transcription`.
    pub fn from_spec(spec: &ProviderSpec, model: &str, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Self::from_spec_with(spec, model, SpecOptions::default(), lookup_env)
    }

    /// Like [`from_spec`](Self::from_spec) with explicit key, base or API version.
    pub fn from_spec_with(spec: &ProviderSpec, model: &str, opts: SpecOptions, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Ok(Self::new(spec_config(spec, spec.transcription, "transcription", model, opts, lookup_env)?, model))
    }

    /// Replace the HTTP transport (tests inject `MockTransport`).
    pub fn with_transport(mut self, transport: DynTransport) -> Self {
        self.inner = self.inner.with_transport(transport);
        self
    }

    /// The multipart form. `language` is only sent for transcriptions.
    pub fn build_form(&self, req: &TranscriptionRequest, translate: bool) -> Multipart {
        let mut form = Multipart::new();
        form.file("file", &req.file);
        if !self.inner.is_azure() {
            form.text("model", &self.inner.model);
        }
        if let Some(l) = req.language.as_ref().filter(|_| !translate) {
            form.text("language", l);
        }
        if let Some(p) = &req.prompt {
            form.text("prompt", p);
        }
        if let Some(f) = &req.response_format {
            form.text("response_format", f);
        }
        if let Some(t) = req.temperature {
            form.text("temperature", &t.to_string());
        }
        for g in &req.timestamp_granularities {
            form.text("timestamp_granularities[]", g);
        }
        form.extra(&req.extra);
        form
    }

    async fn run(&self, request: TranscriptionRequest, translate: bool, ctx: &ExecutionContext) -> Result<TranscriptionResult> {
        request.validate()?;
        let route = if translate { "audio/translations" } else { "audio/transcriptions" };
        let req = self.inner.client.post_multipart(self.inner.url(route), self.build_form(&request, translate), "*/*");
        let resp = self.inner.client.send(req, ctx).await?;
        let bytes = resp.bytes().await?;
        let format = request.response_format.as_deref().unwrap_or("json");
        if matches!(format, "text" | "srt" | "vtt") {
            let raw = String::from_utf8(bytes.to_vec()).map_err(|_| self.inner.bad("transcription response is not valid UTF-8"))?;
            return Ok(TranscriptionResult { text: raw.clone(), formatted: Some(raw), ..Default::default() });
        }
        let v: Value = serde_json::from_slice(&bytes).map_err(|_| self.inner.bad("transcription response is not valid JSON"))?;
        let text = v.get("text").and_then(Value::as_str).ok_or_else(|| self.inner.bad("transcription response has no text"))?.to_string();
        let mut duration = v.get("duration").and_then(|d| d.as_f64().or_else(|| d.as_str().and_then(|s| s.parse().ok())));
        let usage = v.get("usage").filter(|u| u.is_object()).and_then(|u| {
            if duration.is_none() {
                duration = u.get("seconds").and_then(Value::as_f64);
            }
            let get = |k: &str| u.get(k).and_then(Value::as_u64);
            let usage = Usage { prompt_tokens: get("input_tokens"), completion_tokens: get("output_tokens"), total_tokens: get("total_tokens"), ..Default::default() };
            (usage.prompt_tokens.is_some() || usage.completion_tokens.is_some() || usage.total_tokens.is_some()).then_some(usage)
        });
        Ok(TranscriptionResult {
            text,
            language: v.get("language").and_then(Value::as_str).map(str::to_string),
            duration,
            segments: v.get("segments").filter(|s| !s.is_null()).cloned(),
            words: v.get("words").filter(|s| !s.is_null()).cloned(),
            usage,
            formatted: None,
        })
    }
}

#[async_trait]
impl TranscriptionModel for OpenAITranscription {
    fn model_id(&self) -> &str {
        &self.inner.id
    }

    async fn transcribe(&self, request: TranscriptionRequest, ctx: &ExecutionContext) -> Result<TranscriptionResult> {
        self.run(request, false, ctx).await
    }

    async fn translate(&self, request: TranscriptionRequest, ctx: &ExecutionContext) -> Result<TranscriptionResult> {
        self.run(request, true, ctx).await
    }
}
