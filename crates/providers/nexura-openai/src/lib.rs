//! # nexura-openai
//!
//! OpenAI Chat Completions, Responses API and Embeddings clients for the Nexura Rust ecosystem,
//! plus configuration presets for every OpenAI-compatible provider (Azure OpenAI, Groq, Mistral,
//! DeepSeek, xAI, Together, Fireworks, OpenRouter, Perplexity, Cerebras, NVIDIA NIM, the
//! Hugging Face router, Sarvam, LM Studio, vLLM, Ollama's `/v1` layer, LiteLLM).
//!
//! All network I/O goes through [`nexura_core::http::HttpTransport`], so tests use
//! `MockTransport` and never touch the network.
//!
//! ```no_run
//! use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, Message};
//! use nexura_openai::{OpenAIChat, OpenAIConfig, Preset};
//!
//! # async fn demo() -> nexura_core::Result<()> {
//! let cfg = OpenAIConfig::from_env(Preset::OpenAI)?;
//! let model = OpenAIChat::new(cfg, "gpt-4.1-mini");
//! let resp = model
//!     .generate(GenerationRequest::new(vec![Message::user("Say hi")]), &ExecutionContext::new())
//!     .await?;
//! println!("{}", resp.message.text());
//! # Ok(()) }
//! ```

mod chat;
mod client;
mod config;
mod embeddings;
mod media;
mod error;
mod pipeline;
mod responses;
mod spec;
mod spec_config;
mod urls;
mod wire;

pub use chat::OpenAIChat;
pub use config::{AuthStyle, AzureConfig, MaxTokensField, OpenAIConfig, Preset, DEFAULT_AZURE_API_VERSION};
pub use embeddings::OpenAIEmbeddings;
pub use media::{OpenAIImages, OpenAIModeration, OpenAISpeech, OpenAITranscription};
pub use error::{error_from_payload, error_from_response, map_error_response, mask_secrets};
pub use responses::{OpenAIResponses, OPENAI_OUTPUT_ITEMS_KEY};
pub use spec::{
    BaseClass, Constraints, DottedModelRewrite, ModelIdBase, ProviderCatalog, ProviderInfo, ProviderSpec, SpecAuth, SpecialHandling, UrlStyle,
    BASE_PARAMS, EXEMPT_PARAMS, STANDARD_PARAMS, TOOL_PARAMS,
};
pub use spec_config::SpecOptions;

#[cfg(test)]
mod spec_tests;

#[cfg(test)]
pub(crate) mod testutil {
    use nexura_core::http::{HttpRequest, MockTransport};
    use serde_json::Value;

    pub fn last_json(t: &MockTransport) -> Value {
        t.last_request().expect("a request was sent").json_body().expect("json body")
    }

    pub fn header<'a>(r: &'a HttpRequest, name: &str) -> Option<&'a str> {
        r.header_value(name)
    }
}
