//! # nexura-anthropic
//!
//! Anthropic Messages API client implementing [`nexura_core::model::ChatModel`]:
//! tools, extended thinking (signed blocks round-tripped through `Message::provider_data`),
//! prompt caching, structured output, multimodal input and SSE streaming.
//!
//! ```no_run
//! use nexura_anthropic::{AnthropicChat, AnthropicConfig};
//! use nexura_core::prelude::*;
//!
//! # async fn demo() -> nexura_core::Result<()> {
//! let model = AnthropicChat::new(AnthropicConfig::builder("claude-sonnet-4-5").build()?);
//! let req = GenerationRequest::new(vec![Message::user("hello")]);
//! let resp = model.generate(req, &ExecutionContext::new()).await?;
//! println!("{}", resp.message.text());
//! # Ok(()) }
//! ```

mod chat;
mod config;
mod error;
mod models;
mod request;
mod response;
mod stream;
mod vertex;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod vertex_tests;

pub use chat::AnthropicChat;
pub use config::{
    AnthropicConfig, AnthropicConfigBuilder, StructuredOutputMode, ANTHROPIC_VERSION, DEFAULT_BASE_URL, DEFAULT_MAX_TOKENS,
};
pub use error::{classify as classify_error, from_http_error, is_context_length_message, redact as redact_secrets};
pub use models::{supports_effort, supports_output_format, supports_sampling};
pub use request::{DEFAULT_STRUCTURED_TOOL, FILES_API_BETA, THINKING_KEY};
pub use response::{map_stop_reason, usage_from_value};
pub use vertex::{StaticToken, TokenFuture, TokenSource, VertexConfig, VERTEX_ANTHROPIC_VERSION};
