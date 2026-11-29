//! # nexura-llm
//!
//! Model-layer glue for the Nexura Rust ecosystem, built on the contracts in `nexura-core`
//! ([`ChatModel`](nexura_core::ChatModel), [`EmbeddingModel`](nexura_core::EmbeddingModel),
//! [`Budget`](nexura_core::Budget)). It contains no provider clients; provider crates implement
//! `ChatModel` and register a constructor in a [`ModelRegistry`].
//!
//! * [`fake`]: [`FakeChatModel`](fake::FakeChatModel) (scripted, recording, streaming) and
//!   [`FakeEmbeddings`](fake::FakeEmbeddings) for tests in every crate.
//! * Wrappers, each a `ChatModel` around another: [`RetryingModel`], [`FallbackModel`],
//!   [`RateLimitedModel`], [`TimeoutModel`], [`BudgetedModel`], [`CachingModel`], [`MeteredModel`].
//!   Compose them fluently with [`ChatModelExt`].
//! * Usage accounting: [`PriceTable`], [`UsageLedger`], [`SharedBudget`].
//! * [`ModelSettings`] / [`UsageLimits`] and [`apply_model_settings`].
//! * [`parse_model_string`], [`ModelRegistry`], [`init_chat_model`].
//!
//! ```
//! use std::time::Duration;
//! use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, Message, ToolCall};
//! use nexura_llm::fake::{FakeChatModel, Response};
//! use nexura_llm::{ChatModelExt, RetryPolicy};
//!
//! # tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
//! let model = FakeChatModel::new(vec![Response::server_error(503), Response::text("hi")])
//!     .with_timeout(Duration::from_secs(30))
//!     .with_retry(RetryPolicy::new().base_delay(Duration::from_millis(1)));
//! let req = GenerationRequest::new(vec![Message::user("hello")]);
//! let reply = model.generate(req, &ExecutionContext::new()).await.unwrap();
//! assert_eq!(reply.message.text(), "hi");
//! # });
//! ```

pub mod budget;
pub mod budgeted;
pub mod cache;
pub mod ext;
pub mod fake;
pub mod fake_media;
pub mod fallback;
pub mod ledger;
pub mod pricing;
pub mod ratelimit;
pub mod registry;
pub mod retry;
pub mod settings;
pub mod timeout;
mod util;

pub use budget::{BudgetLimits, BudgetStatus, FailurePolicy, SharedBudget, SharedBudgetBuilder};
pub use budgeted::{estimate_embed_tokens, BudgetedEmbeddings, BudgetedModel};
pub use cache::{CacheStats, CachingModel, MemoryCache, ResponseCache};
pub use ext::ChatModelExt;
pub use fake::{FakeChatModel, FakeEmbeddings, ScriptedModel};
pub use fake_media::{FakeImageModel, FakeModerationModel, FakeSpeechModel, FakeTranscriptionModel};
pub use fallback::{default_fallback_on, FallbackModel};
pub use ledger::{MeteredModel, UsageLedger, UsageRecord, UsageTotals};
pub use pricing::{Cost, CostBasis, ModelPrice, PriceTable};
pub use ratelimit::{Permit, RateLimitedModel, RateLimiter, RateLimiterBuilder};
pub use registry::{
    default_registry, init_chat_model, init_embedding_model, init_rerank_model, parse_model_string, ChatModelFactory, EmbeddingModelFactory, ImageModelFactory,
    ModelRegistry, ModerationModelFactory, RerankModelFactory, SpeechModelFactory, TranscriptionModelFactory,
    ModelSpec, ProviderOptions,
};
pub use retry::{Jitter, RetryPolicy, RetryingEmbeddings, RetryingModel};
pub use settings::{apply_model_settings, ModelSettings, UsageLimits};
pub use timeout::TimeoutModel;
pub use util::response_to_deltas;
