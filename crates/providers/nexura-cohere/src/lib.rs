//! # nexura-cohere
//!
//! Cohere v2 client: [`CohereChat`] (`/v2/chat`, SSE streaming), [`CohereEmbeddings`]
//! (`/v2/embed`) and [`CohereRerank`] (`/v2/rerank`, plus the local [`Reranker`] trait).
//!
//! ```no_run
//! use nexura_cohere::{CohereChat, CohereConfig};
//! use nexura_core::prelude::*;
//!
//! # async fn demo() -> nexura_core::Result<()> {
//! let model = CohereChat::new(CohereConfig::builder("command-a-03-2025").build()?);
//! let resp = model.generate(GenerationRequest::new(vec![Message::user("hi")]), &ExecutionContext::new()).await?;
//! println!("{}", resp.message.text());
//! # Ok(()) }
//! ```

mod chat;
mod config;
mod embed;
mod error;
mod rerank;

#[cfg(test)]
mod tests;

pub use chat::{map_finish_reason, parse_usage, CohereChat, THINKING_KEY};
pub use config::{CohereConfig, CohereConfigBuilder, DEFAULT_BASE_URL};
pub use embed::{CohereEmbeddings, DEFAULT_MAX_CONCURRENCY, MAX_BATCH};
pub use error::{from_http_error, is_context_length_message, PROVIDER};
pub use rerank::{CohereRerank, Reranker};
