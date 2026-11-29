//! Execution context: identity, cancellation and budget admission hooks.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::error::{NexuraError, Result};
use crate::message::Usage;

/// Opaque id of a budget reservation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReservationId(pub String);

/// Estimated-cost admission control shared by agents and workflow steps.
///
/// `admit` reserves an estimate before dispatch (and may refuse with
/// [`NexuraError::BudgetExceeded`]); `settle` replaces the reservation with reported usage.
#[async_trait]
pub trait Budget: Send + Sync {
    async fn admit(&self, model_id: &str, estimated_tokens: u64, operation: &str) -> Result<ReservationId>;
    async fn settle(&self, reservation: ReservationId, model_id: &str, usage: Option<&Usage>, failed: bool) -> Result<()>;
}

/// Per-call execution context passed to models, tools and stores.
#[derive(Clone, Default)]
pub struct ExecutionContext {
    pub run_id: Option<String>,
    pub workspace_id: Option<String>,
    pub node_id: Option<String>,
    pub agent_name: Option<String>,
    pub cancel: CancellationToken,
    pub budget: Option<Arc<dyn Budget>>,
    /// Arbitrary metadata (tags, trace ids).
    pub metadata: BTreeMap<String, Value>,
}

impl std::fmt::Debug for ExecutionContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExecutionContext")
            .field("run_id", &self.run_id)
            .field("workspace_id", &self.workspace_id)
            .field("node_id", &self.node_id)
            .field("agent_name", &self.agent_name)
            .field("cancelled", &self.cancel.is_cancelled())
            .field("has_budget", &self.budget.is_some())
            .finish()
    }
}

impl ExecutionContext {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_run_id(mut self, id: impl Into<String>) -> Self {
        self.run_id = Some(id.into());
        self
    }

    pub fn with_budget(mut self, b: Arc<dyn Budget>) -> Self {
        self.budget = Some(b);
        self
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Error if cancelled.
    pub fn check_cancelled(&self) -> Result<()> {
        if self.cancel.is_cancelled() {
            Err(NexuraError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// A child context sharing identity and budget, with a child cancellation token.
    pub fn child(&self) -> Self {
        let mut c = self.clone();
        c.cancel = self.cancel.child_token();
        c
    }
}
