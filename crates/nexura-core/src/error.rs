//! The single error type used across the Nexura ecosystem.
//!
//! Every variant maps to a stable string code via [`NexuraError::code`], mirroring the
//! Python SDK's error taxonomy so that REST responses, journals and traces stay compatible.

use std::time::Duration;

/// Crate-wide result alias.
pub type Result<T, E = NexuraError> = std::result::Result<T, E>;

/// All errors raised by Nexura crates.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NexuraError {
    // ---- validation -------------------------------------------------------------------
    #[error("validation error: {0}")]
    Validation(String),

    // ---- tools --------------------------------------------------------------------------
    #[error("unknown tool '{name}'")]
    UnknownTool { name: String },
    #[error("invalid arguments for tool '{tool}': {message}")]
    ToolValidation { tool: String, message: String },
    #[error("tool '{tool}' failed: {message}")]
    ToolExecution { tool: String, message: String },
    /// Raised by a tool to ask the model to try again with a corrected call.
    #[error("model retry requested: {0}")]
    ModelRetry(String),

    // ---- providers ------------------------------------------------------------------------
    #[error("provider '{provider}' does not support {capability}")]
    Capability { provider: String, capability: String },
    #[error("provider '{provider}' authentication failed: {message}")]
    ProviderAuth { provider: String, message: String },
    #[error("provider '{provider}' rate limited: {message}")]
    ProviderRateLimited {
        provider: String,
        message: String,
        retry_after: Option<Duration>,
        /// True when the provider signalled an exhausted quota rather than a transient limit.
        quota_exceeded: bool,
    },
    #[error("provider '{provider}' request rejected ({status}): {message}")]
    ProviderClient { provider: String, status: u16, message: String, code: Option<String> },
    #[error("provider '{provider}' content filtered: {message}")]
    ProviderContentFilter { provider: String, message: String },
    #[error("provider '{provider}' context length exceeded: {message}")]
    ProviderContextLength { provider: String, message: String },
    #[error("provider '{provider}' server error ({status}): {message}")]
    ProviderServer { provider: String, status: u16, message: String },
    #[error("provider '{provider}' returned an invalid response: {message}")]
    ProviderResponse { provider: String, message: String },
    #[error("provider '{provider}' timed out after {seconds:.1}s")]
    ProviderTimeout { provider: String, seconds: f64 },
    #[error("malformed tool call arguments for '{tool}': {message}")]
    MalformedToolCallArguments { tool: String, message: String },
    #[error("stream cancelled: {0}")]
    StreamCancelled(String),

    // ---- runner -----------------------------------------------------------------------------
    #[error("max turns ({0}) exceeded")]
    MaxTurnsExceeded(u32),
    #[error("max tool calls ({0}) exceeded")]
    MaxToolCallsExceeded(u32),
    #[error("max handoffs ({0}) exceeded")]
    MaxHandoffsExceeded(u32),
    #[error("model timed out")]
    ModelTimeout,
    #[error("execution cancelled")]
    Cancelled,
    #[error("output validation failed: {0}")]
    OutputValidation(String),
    #[error("guardrail '{guardrail}' tripped: {message}")]
    GuardrailTripwire { guardrail: String, message: String },
    #[error("usage limit exceeded: {0}")]
    UsageLimitExceeded(String),
    #[error("budget exceeded: {0}")]
    BudgetExceeded(String),
    #[error("approval decision rejected: {0}")]
    ApprovalDecision(String),
    #[error("run recovery failed: {0}")]
    RunRecovery(String),

    // ---- storage ----------------------------------------------------------------------------------
    #[error("storage error: {0}")]
    Storage(String),
    #[error("session conflict: expected revision {expected}, found {actual}")]
    SessionConflict { expected: i64, actual: i64 },
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("not found: {0}")]
    NotFound(String),
    #[error("conflict: {0}")]
    Conflict(String),

    // ---- workflow / graph ----------------------------------------------------------------------
    #[error("workflow error: {0}")]
    Workflow(String),
    #[error("graph error: {0}")]
    Graph(String),
    /// A graph node or workflow step requested human input; carries the interrupt payload.
    #[error("interrupted")]
    Interrupted(serde_json::Value),
    #[error("recursion limit ({0}) reached")]
    RecursionLimit(u32),

    // ---- vector stores -----------------------------------------------------------------------------
    #[error("vector store error: {0}")]
    VectorStore(String),
    #[error("vector dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    // ---- transport ------------------------------------------------------------------------------------
    #[error("http error: {0}")]
    Http(String),
    #[error("module unavailable: {0}")]
    ModuleUnavailable(String),
    #[error("configuration error: {0}")]
    Config(String),

    #[error("{0}")]
    Other(String),
}

impl NexuraError {
    /// Stable machine-readable code (compatible with the Python SDK codes where they exist).
    pub fn code(&self) -> &'static str {
        use NexuraError::*;
        match self {
            Validation(_) => "VALIDATION_ERROR",
            UnknownTool { .. } => "UNKNOWN_TOOL",
            ToolValidation { .. } => "TOOL_VALIDATION_ERROR",
            ToolExecution { .. } => "TOOL_EXECUTION_ERROR",
            ModelRetry(_) => "MODEL_RETRY",
            Capability { .. } => "CAPABILITY_ERROR",
            ProviderAuth { .. } => "PROVIDER_AUTH_ERROR",
            ProviderRateLimited { quota_exceeded: true, .. } => "PROVIDER_QUOTA_EXCEEDED",
            ProviderRateLimited { .. } => "PROVIDER_RATE_LIMITED",
            ProviderClient { .. } => "PROVIDER_CLIENT_ERROR",
            ProviderContentFilter { .. } => "PROVIDER_CONTENT_FILTER",
            ProviderContextLength { .. } => "PROVIDER_CONTEXT_LENGTH",
            ProviderServer { .. } => "PROVIDER_SERVER_ERROR",
            ProviderResponse { .. } => "PROVIDER_RESPONSE_ERROR",
            ProviderTimeout { .. } => "PROVIDER_TIMEOUT",
            MalformedToolCallArguments { .. } => "MALFORMED_TOOL_CALL_ARGUMENTS",
            StreamCancelled(_) => "STREAM_CANCELLED",
            MaxTurnsExceeded(_) => "MAX_TURNS_EXCEEDED",
            MaxToolCallsExceeded(_) => "MAX_TOOL_CALLS_EXCEEDED",
            MaxHandoffsExceeded(_) => "MAX_HANDOFFS_EXCEEDED",
            ModelTimeout => "MODEL_TIMEOUT",
            Cancelled => "EXECUTION_CANCELLED",
            OutputValidation(_) => "OUTPUT_VALIDATION_ERROR",
            GuardrailTripwire { .. } => "GUARDRAIL_TRIPWIRE",
            UsageLimitExceeded(_) => "USAGE_LIMIT_EXCEEDED",
            BudgetExceeded(_) => "BUDGET_EXCEEDED",
            ApprovalDecision(_) => "APPROVAL_DECISION_ERROR",
            RunRecovery(_) => "RUN_RECOVERY_ERROR",
            Storage(_) => "STORAGE_ERROR",
            SessionConflict { .. } => "SESSION_CONFLICT",
            Serialization(_) => "SERIALIZATION_ERROR",
            NotFound(_) => "NOT_FOUND",
            Conflict(_) => "CONFLICT",
            Workflow(_) => "WORKFLOW_ERROR",
            Graph(_) => "GRAPH_ERROR",
            Interrupted(_) => "INTERRUPTED",
            RecursionLimit(_) => "GRAPH_RECURSION_LIMIT",
            VectorStore(_) => "VECTOR_STORE_ERROR",
            DimensionMismatch { .. } => "VECTOR_DIMENSION_MISMATCH",
            Http(_) => "HTTP_ERROR",
            ModuleUnavailable(_) => "MODULE_UNAVAILABLE",
            Config(_) => "CONFIG_ERROR",
            Other(_) => "ERROR",
        }
    }

    /// Whether retrying the same request later may succeed (rate limits, 5xx, timeouts,
    /// transport failures). Quota exhaustion and client errors are not retryable.
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            NexuraError::ProviderRateLimited { quota_exceeded: false, .. }
                | NexuraError::ProviderServer { .. }
                | NexuraError::ProviderTimeout { .. }
                | NexuraError::Http(_)
        )
    }

    /// Server-suggested retry delay, when known.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            NexuraError::ProviderRateLimited { retry_after, .. } => *retry_after,
            _ => None,
        }
    }

    pub fn validation(msg: impl Into<String>) -> Self {
        NexuraError::Validation(msg.into())
    }

    pub fn other(msg: impl Into<String>) -> Self {
        NexuraError::Other(msg.into())
    }
}

impl From<serde_json::Error> for NexuraError {
    fn from(e: serde_json::Error) -> Self {
        NexuraError::Serialization(e.to_string())
    }
}

impl From<std::io::Error> for NexuraError {
    fn from(e: std::io::Error) -> Self {
        NexuraError::Storage(e.to_string())
    }
}

impl From<reqwest::Error> for NexuraError {
    fn from(e: reqwest::Error) -> Self {
        // Never include URLs with possible credentials; reqwest's Display may contain the URL.
        let kind = if e.is_timeout() {
            "timeout"
        } else if e.is_connect() {
            "connect"
        } else if e.is_decode() {
            "decode"
        } else if e.is_body() {
            "body"
        } else {
            "request"
        };
        NexuraError::Http(format!("{kind} error: {}", e.without_url()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_stable() {
        assert_eq!(NexuraError::MaxTurnsExceeded(3).code(), "MAX_TURNS_EXCEEDED");
        let q = NexuraError::ProviderRateLimited {
            provider: "p".into(),
            message: "m".into(),
            retry_after: None,
            quota_exceeded: true,
        };
        assert_eq!(q.code(), "PROVIDER_QUOTA_EXCEEDED");
        assert!(!q.is_retryable());
    }

    #[test]
    fn retryable_classification() {
        assert!(NexuraError::ProviderServer { provider: "x".into(), status: 503, message: "".into() }.is_retryable());
        assert!(!NexuraError::ProviderClient { provider: "x".into(), status: 400, message: "".into(), code: None }.is_retryable());
    }
}
