//! Errors of context selection.

use nexura_core::NexuraError;

use super::models::ContextDecisionRecord;

/// Protected context cannot fit the capacity (Python `ContextOverflowError`). Mandatory
/// instructions and evidence are never silently discarded.
#[derive(Debug, Clone)]
pub struct ContextOverflowError {
    /// Human-readable message.
    pub message: String,
    /// Tokens the protected items need.
    pub required_tokens: usize,
    /// The policy's `max_context_tokens`.
    pub max_context_tokens: usize,
    /// Tokens of the protected items.
    pub protected_tokens: usize,
    /// Ids of the protected items that did not fit.
    pub overflow_items: Vec<String>,
    /// The audit record with status `overflow_failed` (Python builds it but drops it).
    pub decision_record: Box<ContextDecisionRecord>,
}

/// Failure of context selection or projection.
#[derive(Debug, Clone)]
pub enum ContextError {
    /// Protected material exceeds the capacity.
    Overflow(ContextOverflowError),
    /// Structured input could not be parsed (strict `project_json`).
    MalformedStructuredData(String),
}

impl std::fmt::Display for ContextError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ContextError::Overflow(e) => f.write_str(&e.message),
            ContextError::MalformedStructuredData(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for ContextError {}

impl From<ContextError> for NexuraError {
    /// Context failures surface as validation errors (core has no dedicated variant).
    fn from(e: ContextError) -> Self {
        NexuraError::Validation(e.to_string())
    }
}
