//! # nexura-ollama
//!
//! Ollama native API client: [`OllamaChat`] (`/api/chat`, NDJSON streaming), [`OllamaEmbeddings`]
//! (`/api/embed`) and model listing (`GET /api/tags`).
//!
//! ```no_run
//! use nexura_ollama::{OllamaChat, OllamaConfig};
//! use nexura_core::prelude::*;
//!
//! # async fn demo() -> nexura_core::Result<()> {
//! let model = OllamaChat::new(OllamaConfig::builder("llama3.2").build()?); // OLLAMA_HOST honoured
//! let resp = model.generate(GenerationRequest::new(vec![Message::user("hi")]), &ExecutionContext::new()).await?;
//! println!("{}", resp.message.text());
//! # Ok(()) }
//! ```

mod chat;
mod config;
mod embed;
mod error;

#[cfg(test)]
mod tests;

pub use chat::{OllamaChat, THINKING_KEY};
pub use config::{normalize_host, OllamaConfig, OllamaConfigBuilder, OllamaModelInfo, CLOUD_BASE_URL, DEFAULT_BASE_URL};
pub use embed::OllamaEmbeddings;
pub use error::{from_http_error, is_context_length_message, PROVIDER};
