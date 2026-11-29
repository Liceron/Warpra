//! Error types: [`GraphError`] (run-level), [`NodeError`] (node-level) and the internal bubble-up signals.

use nexura_core::NexuraError;
use thiserror::Error;

use crate::types::{Command, Interrupt};

/// Crate result alias.
pub type Result<T, E = GraphError> = std::result::Result<T, E>;

/// Signals that unwind through nodes without being treated as failures
/// Never retried.
#[derive(Debug, Clone)]
pub enum GraphBubbleUp {
    /// The node called `interrupt()` (or a static breakpoint fired inside a subgraph; empty list).
    Interrupt(Vec<Interrupt>),
    /// `Command(graph=PARENT)` travelling up to an enclosing graph.
    ParentCommand(Box<Command>),
}

/// Coarse classification of a [`NodeError`], used by [`crate::types::RetryOn::Kinds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// Network / 5xx style failure; retried by the default policy.
    Transient,
    /// Logic failure; not retried by default.
    Failed,
    /// Validation failure; not retried by default.
    Validation,
    /// A graph-level error raised inside a node (e.g. `InvalidUpdate`).
    Graph,
    /// Cancelled.
    Cancelled,
    /// A [`NodeTimeoutError`]; retried by the default retry policy.
    Timeout,
}

/// Which timeout of a [`crate::TimeoutPolicy`] fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeoutKind {
    /// No observable progress within `idle_timeout`.
    Idle,
    /// The attempt exceeded `run_timeout`.
    Run,
}

impl TimeoutKind {
    /// `"idle"` / `"run"`.
    pub fn as_str(&self) -> &'static str {
        match self {
            TimeoutKind::Idle => "idle",
            TimeoutKind::Run => "run",
        }
    }
}

/// A node attempt exceeded one of its configured timeouts.
///
/// Both `idle_timeout` and `run_timeout` reflect the configured policy (`None` when not
/// configured); `kind` and `timeout` say which one fired. It is an ordinary failure to the retry
/// policy: the default policy retries it, and a node-level error handler receives it.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeTimeoutError {
    /// Node name.
    pub node: String,
    /// The timeout (seconds) that fired.
    pub timeout: f64,
    /// Configured run timeout, seconds.
    pub run_timeout: Option<f64>,
    /// Configured idle timeout, seconds.
    pub idle_timeout: Option<f64>,
    /// Seconds the attempt ran before it was cancelled.
    pub elapsed: f64,
    /// Which timeout fired.
    pub kind: TimeoutKind,
}

impl NodeTimeoutError {
    /// Build the error for the timeout that fired (`None` when `kind`'s timeout is not configured,
    /// mirroring Python's `ValueError`).
    pub fn new(node: impl Into<String>, elapsed: f64, kind: TimeoutKind, idle_timeout: Option<f64>, run_timeout: Option<f64>) -> Option<Self> {
        let timeout = match kind {
            TimeoutKind::Idle => idle_timeout?,
            TimeoutKind::Run => run_timeout?,
        };
        Some(NodeTimeoutError { node: node.into(), timeout, run_timeout, idle_timeout, elapsed, kind })
    }
}

impl std::fmt::Display for NodeTimeoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind {
            TimeoutKind::Idle => {
                write!(f, "Node '{}' exceeded its idle timeout of {:.3}s without making progress (elapsed: {:.3}s).", self.node, self.timeout, self.elapsed)
            }
            TimeoutKind::Run => write!(f, "Node '{}' exceeded its run timeout of {:.3}s (elapsed: {:.3}s).", self.node, self.timeout, self.elapsed),
        }
    }
}

impl std::error::Error for NodeTimeoutError {}

/// Error returned by a node function.
#[derive(Debug, Error)]
pub enum NodeError {
    /// Interrupt / parent command bubbling up. Must be propagated with `?`.
    #[error("graph bubble-up")]
    Bubble(GraphBubbleUp),
    /// Transient failure (connection, 5xx, rate limit). Retried by the default retry policy.
    #[error("{0}")]
    Transient(String),
    /// Logic failure. Not retried by the default retry policy.
    #[error("{0}")]
    Failed(String),
    /// Invalid input / output.
    #[error("{0}")]
    Validation(String),
    /// Graph error raised while running the node (writers, nested graph).
    #[error("{0}")]
    Graph(Box<GraphError>),
    /// The node exceeded its [`crate::TimeoutPolicy`].
    #[error("{0}")]
    Timeout(NodeTimeoutError),
    /// The node was cancelled.
    #[error("node cancelled")]
    Cancelled,
}

impl NodeError {
    /// Logic failure.
    pub fn failed(msg: impl Into<String>) -> Self {
        NodeError::Failed(msg.into())
    }
    /// Transient failure.
    pub fn transient(msg: impl Into<String>) -> Self {
        NodeError::Transient(msg.into())
    }
    /// Validation failure.
    pub fn validation(msg: impl Into<String>) -> Self {
        NodeError::Validation(msg.into())
    }
    /// Classify this error.
    pub fn kind(&self) -> ErrorKind {
        match self {
            NodeError::Transient(_) => ErrorKind::Transient,
            NodeError::Failed(_) => ErrorKind::Failed,
            NodeError::Validation(_) => ErrorKind::Validation,
            NodeError::Graph(_) | NodeError::Bubble(_) => ErrorKind::Graph,
            NodeError::Cancelled => ErrorKind::Cancelled,
            NodeError::Timeout(_) => ErrorKind::Timeout,
        }
    }
    /// True for interrupt / parent-command signals.
    pub fn is_bubble(&self) -> bool {
        matches!(self, NodeError::Bubble(_))
    }
}

impl From<GraphBubbleUp> for NodeError {
    fn from(b: GraphBubbleUp) -> Self {
        NodeError::Bubble(b)
    }
}

impl From<serde_json::Error> for NodeError {
    fn from(e: serde_json::Error) -> Self {
        NodeError::Validation(e.to_string())
    }
}

impl From<NexuraError> for NodeError {
    fn from(e: NexuraError) -> Self {
        match e {
            NexuraError::Interrupted(v) => NodeError::Bubble(GraphBubbleUp::Interrupt(vec![Interrupt::new(v, String::new())])),
            e if e.is_retryable() => NodeError::Transient(e.to_string()),
            e => NodeError::Failed(e.to_string()),
        }
    }
}

impl From<GraphError> for NodeError {
    fn from(e: GraphError) -> Self {
        match e {
            GraphError::Interrupted(v) => NodeError::Bubble(GraphBubbleUp::Interrupt(v)),
            GraphError::ParentCommand(c) => NodeError::Bubble(GraphBubbleUp::ParentCommand(c)),
            e => NodeError::Graph(Box::new(e)),
        }
    }
}

/// Errors returned by graph construction and execution.
#[derive(Debug, Error)]
pub enum GraphError {
    /// `GraphRecursionError`: the superstep budget was exhausted.
    #[error(
        "Recursion limit of {limit} reached without hitting a stop condition. You can increase the limit by setting the `recursion_limit` config key."
    )]
    Recursion {
        /// The configured recursion limit.
        limit: u32,
    },
    /// Invalid channel update / node return value.
    #[error("{0}")]
    InvalidUpdate(String),
    /// No input / empty command.
    #[error("{0}")]
    EmptyInput(String),
    /// Reading an empty channel.
    #[error("channel '{0}' is empty")]
    EmptyChannel(String),
    /// A node failed.
    #[error("node '{node}' failed (task {task_id}): {source}")]
    Node {
        /// Node name.
        node: String,
        /// Task id.
        task_id: String,
        /// Underlying error.
        source: Box<NodeError>,
    },
    /// The run was interrupted (internal bubble; `invoke` reports interrupts via `GraphOutput`).
    #[error("graph interrupted")]
    Interrupted(Vec<Interrupt>),
    /// A parent command reached a graph that has no parent.
    #[error("parent command")]
    ParentCommand(Box<Command>),
    /// Builder / compile validation error.
    #[error("{0}")]
    Validation(String),
    /// Configuration error (e.g. missing thread_id).
    #[error("{0}")]
    Config(String),
    /// Checkpointer failure.
    #[error("checkpoint error: {0}")]
    Checkpoint(String),
    /// Store failure.
    #[error("store error: {0}")]
    Store(String),
    /// Step timeout.
    #[error("Timed out")]
    Timeout,
    /// Run cancelled.
    #[error("run cancelled")]
    Cancelled,
    /// Resume handling failure (ambiguous or unknown interrupt).
    #[error("{0}")]
    Resume(String),
    /// Strict resume mode: the resume does not match the pending interrupts.
    /// Raised before anything is written, so the pending interrupts can still be answered.
    #[error("{message}")]
    UnknownInterrupt {
        /// Human readable message.
        message: String,
        /// How the resume does not match.
        reason: UnknownInterruptReason,
        /// Interrupt ids named by the resume that are not pending (`not_pending`).
        interrupt_ids: Vec<String>,
        /// Interrupts still waiting for an answer (sorted).
        pending_ids: Vec<String>,
    },
}

/// Why a strict resume was refused ([`GraphError::UnknownInterrupt`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnknownInterruptReason {
    /// The resume names interrupts that are not pending.
    NotPending,
    /// The resume is an empty map.
    EmptyMap,
    /// A single value was given while several interrupts are pending.
    Ambiguous,
}

impl UnknownInterruptReason {
    /// `"not_pending"`, `"empty_map"` or `"ambiguous"` (Python's `reason`).
    pub fn as_str(&self) -> &'static str {
        match self {
            UnknownInterruptReason::NotPending => "not_pending",
            UnknownInterruptReason::EmptyMap => "empty_map",
            UnknownInterruptReason::Ambiguous => "ambiguous",
        }
    }
}

impl From<NexuraError> for GraphError {
    fn from(e: NexuraError) -> Self {
        match e {
            NexuraError::RecursionLimit(n) => GraphError::Recursion { limit: n },
            NexuraError::Interrupted(v) => GraphError::Interrupted(vec![Interrupt::new(v, String::new())]),
            e => GraphError::Checkpoint(e.to_string()),
        }
    }
}

impl From<GraphError> for NexuraError {
    fn from(e: GraphError) -> Self {
        match e {
            GraphError::Recursion { limit } => NexuraError::RecursionLimit(limit),
            GraphError::Interrupted(is) => NexuraError::Interrupted(serde_json::to_value(is).unwrap_or_default()),
            GraphError::Validation(m) | GraphError::Config(m) => NexuraError::Validation(m),
            GraphError::Cancelled => NexuraError::Cancelled,
            GraphError::Checkpoint(m) | GraphError::Store(m) => NexuraError::Storage(m),
            e => NexuraError::Graph(e.to_string()),
        }
    }
}

impl From<serde_json::Error> for GraphError {
    fn from(e: serde_json::Error) -> Self {
        GraphError::InvalidUpdate(e.to_string())
    }
}
