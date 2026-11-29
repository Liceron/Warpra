//! OpenAI-compatible media models: images, speech, transcription and moderation.
//!
//! Each model is built from the crate's [`OpenAIConfig`], so base URL, auth style, organisation
//! and project headers, timeout and Azure deployment URLs behave exactly as for chat and
//! embeddings. Routes follow OpenAI's public API reference
//! (<https://platform.openai.com/docs/api-reference>):
//!
//! | model | route | body |
//! |---|---|---|
//! | [`OpenAIImages`] | `images/generations`, `images/edits` | JSON, multipart |
//! | [`OpenAISpeech`] | `audio/speech` | JSON, binary (streamed) response |
//! | [`OpenAITranscription`] | `audio/transcriptions`, `audio/translations` | multipart |
//! | [`OpenAIModeration`] | `moderations` | JSON |
//!
//! Azure OpenAI uses `{endpoint}/openai/deployments/{deployment}/{route}?api-version=` with the
//! `api-key` header and no `model` field in the body.

mod images;
mod moderation;
mod speech;
mod transcription;

#[cfg(test)]
mod tests;

pub use images::OpenAIImages;
pub use moderation::OpenAIModeration;
pub use speech::OpenAISpeech;
pub use transcription::OpenAITranscription;

use nexura_core::http::{DynTransport, HttpRequest};
use nexura_core::{ExecutionContext, NexuraError, Result, Usage};
use serde_json::{Map, Value};

use crate::client::Client;
use crate::config::OpenAIConfig;
use crate::spec::ProviderSpec;
use crate::spec_config::SpecOptions;

/// Shared state of the four media models.
#[derive(Clone)]
pub(crate) struct MediaClient {
    pub client: Client,
    pub model: String,
    pub id: String,
}

impl MediaClient {
    pub fn new(config: OpenAIConfig, model: impl Into<String>) -> Self {
        let model = model.into();
        let id = format!("{}:{}", config.provider, model);
        Self { client: Client::new(config), model, id }
    }

    pub fn with_transport(mut self, transport: DynTransport) -> Self {
        self.client.transport = transport;
        self
    }

    pub fn provider(&self) -> &str {
        &self.client.config.provider
    }

    /// Azure addresses the model through the URL, so the body must not carry it.
    pub fn is_azure(&self) -> bool {
        self.client.config.azure.is_some()
    }

    pub fn url(&self, route: &str) -> String {
        self.client.config.url(route, &self.model)
    }

    /// Insert `model` unless Azure.
    pub fn put_model(&self, body: &mut Map<String, Value>) {
        if !self.is_azure() {
            body.insert("model".into(), Value::String(self.model.clone()));
        }
    }

    pub fn json_request(&self, route: &str, body: &Value, accept: &str) -> HttpRequest {
        self.client.post_accept(self.url(route), body, accept, &Default::default(), None)
    }

    /// Send and parse a JSON response.
    pub async fn send_json(&self, req: HttpRequest, what: &str, ctx: &ExecutionContext) -> Result<Value> {
        let resp = self.client.send(req, ctx).await?;
        let bytes = resp.bytes().await?;
        serde_json::from_slice::<Value>(&bytes).map_err(|_| self.bad(&format!("{what} response is not valid JSON")))
    }

    pub fn bad(&self, message: &str) -> NexuraError {
        NexuraError::ProviderResponse { provider: self.provider().to_string(), message: message.into() }
    }
}

/// Build the config for a spec provider, failing with a capability error when the spec's flag is off.
pub(crate) fn spec_config(
    spec: &ProviderSpec,
    enabled: bool,
    capability: &str,
    model: &str,
    opts: SpecOptions,
    lookup_env: impl Fn(&str) -> Option<String>,
) -> Result<OpenAIConfig> {
    if !enabled {
        return Err(NexuraError::Capability { provider: spec.slug.clone(), capability: capability.into() });
    }
    OpenAIConfig::from_provider_spec_with(spec, model, opts, lookup_env)
}

/// Merge `extra` into `body` (extra wins).
pub(crate) fn merge(body: &mut Map<String, Value>, extra: &Map<String, Value>) {
    for (k, v) in extra {
        body.insert(k.clone(), v.clone());
    }
}

/// Token usage from `{input_tokens, output_tokens, total_tokens}` or `{prompt_tokens, ...}`.
pub(crate) fn parse_usage(v: &Value) -> Option<Usage> {
    let u = v.get("usage").filter(|u| u.is_object())?;
    let get = |keys: &[&str]| keys.iter().find_map(|k| u.get(*k).and_then(Value::as_u64));
    let usage = Usage {
        prompt_tokens: get(&["input_tokens", "prompt_tokens"]),
        completion_tokens: get(&["output_tokens", "completion_tokens"]),
        total_tokens: get(&["total_tokens"]),
        ..Default::default()
    };
    if usage.prompt_tokens.is_none() && usage.completion_tokens.is_none() && usage.total_tokens.is_none() {
        return None;
    }
    Some(usage)
}
