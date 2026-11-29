//! # nexura-core
//!
//! Shared contracts for every crate in the Nexura Rust ecosystem.
//!
//! * [`message`]: provider-neutral conversation messages, tool calls, usage.
//! * [`model`]: the [`ChatModel`](model::ChatModel) and [`EmbeddingModel`](model::EmbeddingModel)
//!   traits, generation requests, stream deltas and the streaming tool-call assembler.
//! * [`tool`]: the [`Tool`](tool::Tool) trait and JSON-schema tool specs.
//! * [`vectorstore`]: documents, vector records, a portable metadata filter and the
//!   [`VectorStore`](vectorstore::VectorStore) trait.
//! * [`http`]: an injectable HTTP transport (real `reqwest` or scripted mock), SSE and NDJSON
//!   parsers. Every provider and vector-store client talks HTTP through this trait so tests never
//!   need the network.
//! * [`canonical`]: RFC 8785-style canonical JSON and SHA-256 digests (approval binding).
//! * [`context`]: execution context with cancellation and budget hooks.
//! * [`error`]: the single error enum with stable Nexura error codes.

pub mod canonical;
pub mod context;
pub mod error;
pub mod http;
pub mod media;
pub mod message;
pub mod model;
pub mod rerank;
pub mod tool;
pub mod vectorstore;

pub use context::{Budget, ExecutionContext, ReservationId};
pub use error::{NexuraError, Result};
pub use media::{
    audio_content_type, mime_from_filename, BinaryInput, GeneratedImage, ImageEditRequest, ImageGenerationRequest, ImageModel, ImageResult, ImageUrlRef,
    ModerationInput, ModerationModel, ModerationRequest, ModerationResult, ModerationVerdict, Multipart, SpeechAudio, SpeechModel, SpeechRequest,
    TranscriptionModel, TranscriptionRequest, TranscriptionResult,
};
pub use message::{Attachment, AttachmentSource, Message, ModelResponse, Role, ToolCall, ToolResult, Usage};
pub use model::{
    collect_stream, BoxDeltaStream, CachePolicy, ChatModel, EmbedPurpose, EmbeddingModel, EmbeddingResult, GenerationRequest,
    ProviderCapabilities, StreamDelta, ToolCallAssembler, ToolChoice,
};
pub use rerank::{RerankHit, RerankModel, RerankRequest, RerankResult};
pub use tool::{DynTool, FnTool, Tool, ToolContext, ToolEffect, ToolOutput, ToolSpec};
pub use vectorstore::{CollectionConfig, DistanceMetric, Document, Filter, VectorRecord, VectorSearchQuery, VectorSearchResult, VectorStore};

/// Convenience re-exports for downstream crates.
pub mod prelude {
    pub use crate::context::*;
    pub use crate::error::*;
    pub use crate::message::*;
    pub use crate::model::*;
    pub use crate::rerank::*;
    pub use crate::tool::*;
    pub use crate::vectorstore::*;
    pub use async_trait::async_trait;
}
