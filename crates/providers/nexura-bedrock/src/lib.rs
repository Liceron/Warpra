//! # nexura-bedrock
//!
//! AWS Bedrock Runtime client without the AWS SDK:
//!
//! * [`BedrockChat`]: `Converse` / `ConverseStream` (binary [event-stream](eventstream) framing),
//!   tools, images/documents, reasoning, structured output, prompt-cache points.
//! * [`BedrockEmbeddings`]: `InvokeModel` for Titan text/multimodal, Nova multimodal and Cohere Embed models.
//! * [`BedrockRerank`]: Agent Runtime `Rerank` (`amazon.rerank-v1`, `cohere.rerank-v3-5`).
//! * [`sagemaker`]: SageMaker `InvokeEndpoint` chat (TGI and OpenAI-style), streaming and embeddings.
//! * [`sigv4`]: a built-in AWS Signature Version 4 signer (verified against the AWS test-suite
//!   `get-vanilla` vector), plus Bedrock API-key bearer authentication.
//!
//! ```no_run
//! use nexura_bedrock::{BedrockChat, BedrockConfig};
//! use nexura_core::prelude::*;
//!
//! # async fn demo() -> nexura_core::Result<()> {
//! // Credentials and region come from AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_REGION
//! // (or AWS_BEARER_TOKEN_BEDROCK).
//! let model = BedrockChat::new(BedrockConfig::builder("us.anthropic.claude-3-5-haiku-20241022-v1:0").build()?);
//! let resp = model.generate(GenerationRequest::new(vec![Message::user("hi")]), &ExecutionContext::new()).await?;
//! println!("{}", resp.message.text());
//! # Ok(()) }
//! ```

mod chat;
mod config;
mod embed;
mod error;
pub mod eventstream;
mod rerank;
pub mod sagemaker;
pub mod sigv4;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod cloud_tests;

pub use chat::{map_stop_reason, parse_usage, BedrockChat, REASONING_KEY};
pub use config::{encode_model_id, BedrockAuth, BedrockConfig, BedrockConfigBuilder, Clock, SIGNING_SERVICE};
pub use embed::{BedrockEmbeddings, COHERE_MAX_BATCH, NOVA_DEFAULT_DIMENSIONS, SINGLE_INPUT_CONCURRENCY};
pub use rerank::{BedrockRerank, MAX_SOURCES as RERANK_MAX_SOURCES};
pub use error::{classify as classify_error, from_http_error, from_stream_exception, is_context_length_message, PROVIDER};
pub use sigv4::AwsCredentials;
