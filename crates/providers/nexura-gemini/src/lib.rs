//! # nexura-gemini
//!
//! Google Gemini (AI Studio) and Vertex AI client for the Nexura Rust framework.
//!
//! * [`GeminiChat`]: [`ChatModel`](nexura_core::ChatModel) over `generateContent` and
//!   `streamGenerateContent?alt=sse`, with function calling, structured output, multimodal
//!   input, thinking and `thoughtSignature` round-tripping through `Message.provider_data`.
//! * [`GeminiEmbeddings`]: [`EmbeddingModel`](nexura_core::EmbeddingModel) via
//!   `:batchEmbedContents` (AI Studio) or `:predict` (Vertex AI).
//! * [`VertexMaasChat`]: Llama/DeepSeek/Qwen/... on Vertex MaaS (OpenAI-compatible endpoint).
//! * [`VertexRerank`]: Discovery Engine ranking API; [`VertexMultimodalEmbeddings`]: `multimodalembedding@001`.
//! * [`vertex_token_source`]: adapter giving `nexura-anthropic`'s Vertex mode its bearer tokens.
//! * [`GeminiConfig`]: AI Studio (API key) or Vertex AI (bearer tokens) endpoints.
//! * [`auth`]: [`TokenProvider`], static tokens and a service-account JWT-bearer flow with
//!   token caching.
//! * [`schema::to_gemini_schema`]: JSON Schema to Gemini's OpenAPI-subset schema.
//!
//! All network I/O goes through [`nexura_core::http::HttpTransport`], so everything is testable
//! with `MockTransport`.

pub mod auth;
pub mod chat;
pub mod config;
pub mod convert;
pub mod embeddings;
pub mod errors;
pub mod maas;
pub mod multimodal;
pub mod rerank;
pub mod schema;
#[cfg(test)]
mod vertex_partner_tests;

pub use auth::{TokenFuture, vertex_token_source, CLOUD_PLATFORM_SCOPE, ServiceAccountKey, ServiceAccountTokenProvider, StaticTokenProvider, TokenProvider};
pub use chat::GeminiChat;
pub use config::{Auth, DEFAULT_BASE_URL, GeminiConfig, VertexTarget, vertex_base_url};
pub use convert::{GEMINI_SIGNATURES_KEY, GEMINI_TEXT_SIGNATURE_KEY, SKIP_SIGNATURE_VALIDATOR};
pub use embeddings::GeminiEmbeddings;
pub use schema::to_gemini_schema;
pub use maas::{MAAS_PROVIDER, VertexMaasChat, is_openapi_maas_model, vertex_host_url};
pub use multimodal::{MediaSource, MultimodalEmbedding, MultimodalInput, VertexMultimodalEmbeddings, VideoEmbedding};
pub use rerank::{DEFAULT_RANKING_MODEL, VertexRerank};
