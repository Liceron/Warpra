//! Amazon SageMaker real-time endpoints (`InvokeEndpoint`, `InvokeEndpointWithResponseStream`) with
//! the crate's SigV4 signer (service `sagemaker`, host `runtime.sagemaker.{region}.amazonaws.com`).
//!
//! * [`SageMakerCompletion`] (`sagemaker`): TGI `inputs`/`parameters` payloads, optional streaming.
//! * [`SageMakerChat`] (`sagemaker_chat`): OpenAI / Messages-API containers.
//! * [`SageMakerEmbeddings`]: TEI / Cohere / OpenAI-shaped embedding containers.
//!
//! API: <https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpoint.html>,
//! <https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_runtime_InvokeEndpointWithResponseStream.html>.
//! The optional `X-Amzn-SageMaker-Inference-Component` header is set through
//! [`SageMakerConfigBuilder::inference_component`].

mod chat;
mod completion;
mod config;
mod embed;
pub mod wire;

pub use chat::{SageMakerChat, CHAT_PROVIDER};
pub use completion::{chatml_prompt, plain_prompt, PromptFormatter, SageMakerCompletion};
pub use config::{SageMakerConfig, SageMakerConfigBuilder, INFERENCE_COMPONENT_HEADER, SAGEMAKER_SERVICE};
pub use embed::{EmbeddingFlavor, SageMakerEmbeddings, DEFAULT_MAX_CONCURRENCY};
