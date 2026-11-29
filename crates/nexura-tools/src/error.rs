//! Error type of the crate.

use nexura_core::NexuraError;

/// Errors of the toolkits. Messages never contain credentials.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ToolsError {
    /// Invalid input or configuration.
    #[error("{0}")]
    Invalid(String),
    /// The OpenAPI document is malformed or uses an unsupported feature.
    #[error("openapi: {0}")]
    OpenApi(String),
    /// A destination was refused by the network policy.
    #[error("blocked by policy: {0}")]
    Denied(String),
    /// A filesystem operation was refused or failed.
    #[error("filesystem: {0}")]
    Fs(String),
    /// A skill is invalid, unknown, or breaks the text-only rule.
    #[error("skill: {0}")]
    Skill(String),
    /// A prompt template has an unbalanced or invalid tag.
    #[error("prompt syntax: {0}")]
    PromptSyntax(String),
    /// Rendering failed because variables are missing.
    #[error("{message}")]
    PromptVariables {
        /// Human readable message.
        message: String,
        /// Dotted variable paths that were not found.
        missing: Vec<String>,
    },
    /// Unknown prompt name, version or label.
    #[error("prompt not found: {0}")]
    PromptNotFound(String),
    /// Other prompt registry failure (corrupt file, store error).
    #[error("prompt: {0}")]
    Prompt(String),
}

/// Result alias.
pub type Result<T, E = ToolsError> = std::result::Result<T, E>;

impl From<ToolsError> for NexuraError {
    fn from(e: ToolsError) -> Self {
        match e {
            ToolsError::PromptNotFound(m) => NexuraError::NotFound(m),
            ToolsError::Prompt(m) => NexuraError::Storage(m),
            other => NexuraError::Validation(other.to_string()),
        }
    }
}
