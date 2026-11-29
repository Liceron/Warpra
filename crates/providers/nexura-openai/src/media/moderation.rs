//! Content moderation (`moderations`).

use std::collections::BTreeMap;

use async_trait::async_trait;
use nexura_core::http::DynTransport;
use nexura_core::{ExecutionContext, ModerationInput, ModerationModel, ModerationRequest, ModerationResult, ModerationVerdict, Result};
use serde_json::{json, Map, Value};

use super::{spec_config, MediaClient};
use crate::config::OpenAIConfig;
use crate::spec::ProviderSpec;
use crate::spec_config::SpecOptions;

/// A [`ModerationModel`] over an OpenAI-compatible `/moderations` endpoint.
#[derive(Clone)]
pub struct OpenAIModeration {
    inner: MediaClient,
}

impl OpenAIModeration {
    /// Create a moderation client using the shared `reqwest` transport.
    pub fn new(config: OpenAIConfig, model: impl Into<String>) -> Self {
        Self { inner: MediaClient::new(config, model) }
    }

    /// Create a moderation client for a catalogue [`ProviderSpec`]; capability error unless the spec flags `moderation`.
    pub fn from_spec(spec: &ProviderSpec, model: &str, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Self::from_spec_with(spec, model, SpecOptions::default(), lookup_env)
    }

    /// Like [`from_spec`](Self::from_spec) with explicit key, base or API version.
    pub fn from_spec_with(spec: &ProviderSpec, model: &str, opts: SpecOptions, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Ok(Self::new(spec_config(spec, spec.moderation, "moderation", model, opts, lookup_env)?, model))
    }

    /// Replace the HTTP transport (tests inject `MockTransport`).
    pub fn with_transport(mut self, transport: DynTransport) -> Self {
        self.inner = self.inner.with_transport(transport);
        self
    }

    /// The JSON body: `input` is an array of strings when every input is text, else an array of typed parts.
    pub fn build_body(&self, req: &ModerationRequest) -> Value {
        let mut body = Map::new();
        self.inner.put_model(&mut body);
        let texts: Vec<&str> = req
            .input
            .iter()
            .filter_map(|i| match i {
                ModerationInput::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let input = if texts.len() == req.input.len() { json!(texts) } else { json!(req.input) };
        body.insert("input".into(), input);
        Value::Object(body)
    }

    fn parse(&self, v: &Value) -> Result<ModerationResult> {
        let results = v.get("results").and_then(Value::as_array).ok_or_else(|| self.inner.bad("moderation response has no results list"))?;
        let mut out = Vec::with_capacity(results.len());
        for r in results {
            let categories: BTreeMap<String, bool> = r
                .get("categories")
                .and_then(Value::as_object)
                .map(|o| o.iter().filter_map(|(k, v)| v.as_bool().map(|b| (k.clone(), b))).collect())
                .unwrap_or_default();
            let category_scores: BTreeMap<String, f64> = r
                .get("category_scores")
                .and_then(Value::as_object)
                .map(|o| o.iter().filter_map(|(k, v)| v.as_f64().map(|f| (k.clone(), f))).collect())
                .unwrap_or_default();
            let applied = r.get("category_applied_input_types").and_then(Value::as_object).map(|o| {
                o.iter()
                    .map(|(k, v)| (k.clone(), v.as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default()))
                    .collect::<BTreeMap<String, Vec<String>>>()
            });
            let flagged = r.get("flagged").and_then(Value::as_bool).unwrap_or_else(|| categories.values().any(|b| *b));
            out.push(ModerationVerdict { flagged, categories, category_scores, category_applied_input_types: applied });
        }
        let text = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string);
        Ok(ModerationResult { id: text("id"), model: text("model"), results: out })
    }
}

#[async_trait]
impl ModerationModel for OpenAIModeration {
    fn model_id(&self) -> &str {
        &self.inner.id
    }

    async fn moderate(&self, request: ModerationRequest, ctx: &ExecutionContext) -> Result<ModerationResult> {
        request.validate()?;
        let req = self.inner.json_request("moderations", &self.build_body(&request), "application/json");
        let v = self.inner.send_json(req, "moderation", ctx).await?;
        self.parse(&v)
    }
}
