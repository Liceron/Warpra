//! `RunContext` (what tools, hooks, guardrails and instruction closures see about the run) and
//! the conservative context-selection subsystem ([`ContextSelector`], [`ContextPolicy`]).
//!
//! Selection mirrors the Python `nexura_agents.context` package: protected invariants are
//! never dropped, short contexts bypass selection, overflow of protected material fails
//! explicitly, and every decision is recorded in a [`ContextDecisionRecord`].

mod errors;
mod estimator;
mod models;
mod projector;
mod protection;
pub(crate) mod pyfmt;
mod selector;

pub use errors::{ContextError, ContextOverflowError};
pub use estimator::{CharacterTokenEstimator, HeuristicTokenEstimator, TokenEstimator, WordTokenEstimator};
pub use models::{
    ContextBundle, ContextContent, ContextDecisionRecord, ContextItem, ContextItemRecord, ContextPolicy, Decision, ItemType, OverflowStrategy, SelectionStatus,
};
pub use projector::{bound_logs, compact_table, project_json};
pub use protection::inspect_item_invariants;
pub use selector::{scrub_preview, ContextSelector, SelectScope};


use std::any::Any;
use std::sync::Arc;

use nexura_core::{ExecutionContext, Message, NexuraError, Result, Usage};
use parking_lot::Mutex;
use serde_json::{Map, Value};
use crate::hooks::ToolInfo;
use tokio::sync::mpsc::UnboundedSender;

/// A custom event emitted from inside a tool (`RunContext::emit`).
#[derive(Debug, Clone)]
pub struct CustomEvent {
    /// Event name (non-empty).
    pub name: String,
    /// Event payload.
    pub data: Value,
    /// Agent that was active.
    pub agent: String,
    /// Tool call that emitted it.
    pub tool_call_id: Option<String>,
    /// Tool that emitted it.
    pub tool_name: Option<String>,
}

/// Per-run context. Clones share `state`, `metadata`, nested usage and the event channel;
/// `messages` is a copy.
#[derive(Clone)]
pub struct RunContext {
    /// Run id.
    pub run_id: String,
    /// Name of the agent currently active.
    pub agent_name: String,
    /// Current model turn (1-based; 0 before the first).
    pub turn: u32,
    /// Usage accumulated so far (snapshot).
    pub usage: Usage,
    /// Transcript copy (refreshed per tool call).
    pub messages: Vec<Message>,
    /// Inside a tool call: the call id.
    pub tool_call_id: Option<String>,
    /// Inside a tool call: the tool name.
    pub tool_name: Option<String>,
    /// How many times this tool has been retried in the run.
    pub retry: u32,
    /// Run tags.
    pub tags: Vec<String>,
    /// Cancellation, run identity and budget.
    pub exec: ExecutionContext,
    /// Inside a tool call: stable `nx-<32 hex>` key for remote deduplication.
    pub idempotency_key: Option<String>,
    /// True when a human approved this exact call.
    pub approval_granted: bool,
    /// Inside a tool call: frozen metadata about the tool (for hooks, guardrails, policy).
    pub tool: Option<ToolInfo>,
    metadata: Arc<Mutex<Map<String, Value>>>,
    state: Arc<Mutex<Map<String, Value>>>,
    deps: Option<Arc<dyn Any + Send + Sync>>,
    nested_usage: Arc<Mutex<Vec<Usage>>>,
    compaction: Arc<Mutex<Vec<(String, String)>>>,
    events: Option<UnboundedSender<CustomEvent>>,
    verdicts: Arc<crate::verdict_journal::RunVerdicts>,
}

impl std::fmt::Debug for RunContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunContext").field("run_id", &self.run_id).field("agent_name", &self.agent_name).field("turn", &self.turn).finish()
    }
}

impl RunContext {
    /// A bare context (tests, standalone tool calls).
    pub fn new(run_id: impl Into<String>, agent_name: impl Into<String>) -> Self {
        Self {
            run_id: run_id.into(),
            agent_name: agent_name.into(),
            turn: 0,
            usage: Usage::default(),
            messages: Vec::new(),
            tool_call_id: None,
            tool_name: None,
            retry: 0,
            tags: Vec::new(),
            exec: ExecutionContext::default(),
            idempotency_key: None,
            approval_granted: false,
            tool: None,
            metadata: Arc::default(),
            state: Arc::default(),
            deps: None,
            nested_usage: Arc::default(),
            compaction: Arc::default(),
            events: None,
            verdicts: Arc::default(),
        }
    }

    pub(crate) fn wire(
        mut self,
        state: Map<String, Value>,
        metadata: Map<String, Value>,
        deps: Option<Arc<dyn Any + Send + Sync>>,
        events: UnboundedSender<CustomEvent>,
    ) -> Self {
        self.state = Arc::new(Mutex::new(state));
        self.metadata = Arc::new(Mutex::new(metadata));
        self.deps = deps;
        self.events = Some(events);
        self
    }

    /// The run's guardrail verdict store (see [`crate::verdict_journal`]).
    pub fn verdicts(&self) -> &Arc<crate::verdict_journal::RunVerdicts> {
        &self.verdicts
    }

    /// Application dependencies passed to the run, downcast to `T`.
    pub fn deps<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.deps.as_deref().and_then(|d| d.downcast_ref::<T>())
    }

    /// Shared handle to the raw dependency object.
    pub fn deps_arc(&self) -> Option<Arc<dyn Any + Send + Sync>> {
        self.deps.clone()
    }

    /// Read one state key.
    pub fn state_get(&self, key: &str) -> Option<Value> {
        self.state.lock().get(key).cloned()
    }

    /// Write one state key (must be JSON, it is persisted with sessions and interruptions).
    pub fn state_set(&self, key: impl Into<String>, value: Value) {
        self.state.lock().insert(key.into(), value);
    }

    /// Mutate the whole state map under the lock.
    pub fn state_update<R>(&self, f: impl FnOnce(&mut Map<String, Value>) -> R) -> R {
        f(&mut self.state.lock())
    }

    /// Copy of the state.
    pub fn state_snapshot(&self) -> Map<String, Value> {
        self.state.lock().clone()
    }

    /// Read one metadata key (`"handoff_input"` is reserved for handoffs).
    pub fn metadata_get(&self, key: &str) -> Option<Value> {
        self.metadata.lock().get(key).cloned()
    }

    /// Write one metadata key.
    pub fn metadata_set(&self, key: impl Into<String>, value: Value) {
        self.metadata.lock().insert(key.into(), value);
    }

    pub(crate) fn metadata_remove(&self, key: &str) {
        self.metadata.lock().remove(key);
    }

    /// Copy of the metadata.
    pub fn metadata_snapshot(&self) -> Map<String, Value> {
        self.metadata.lock().clone()
    }

    /// Emit a `custom` run event (forwarded live while tools run).
    pub fn emit(&self, name: &str, data: Value) -> Result<()> {
        if name.trim().is_empty() {
            return Err(NexuraError::Validation("event name must be a non-empty string".into()));
        }
        if let Some(tx) = &self.events {
            let _ = tx.send(CustomEvent {
                name: name.to_string(),
                data,
                agent: self.agent_name.clone(),
                tool_call_id: self.tool_call_id.clone(),
                tool_name: self.tool_name.clone(),
            });
        }
        Ok(())
    }

    /// Report usage of nested model calls (sub-agents, judges); the runner drains it.
    pub fn add_usage(&self, usage: Usage) {
        self.nested_usage.lock().push(usage);
    }

    /// A summary cached by `compact_context` for this run (keyed by a content digest).
    pub fn compaction_summary(&self, digest: &str) -> Option<String> {
        self.compaction.lock().iter().find(|(k, _)| k == digest).map(|(_, v)| v.clone())
    }

    /// Cache a compaction summary; at most 64 are kept (oldest dropped). Summaries are persisted
    /// in `RunInterruption::compaction_summaries` and checkpoints.
    pub fn store_compaction_summary(&self, digest: impl Into<String>, summary: impl Into<String>) {
        let digest = digest.into();
        let mut m = self.compaction.lock();
        m.retain(|(k, _)| *k != digest);
        m.push((digest, summary.into()));
        while m.len() > 64 {
            m.remove(0);
        }
    }

    /// Copy of the cached compaction summaries.
    pub fn compaction_summaries(&self) -> std::collections::BTreeMap<String, String> {
        self.compaction.lock().iter().cloned().collect()
    }

    pub(crate) fn load_compaction_summaries(&self, saved: &std::collections::BTreeMap<String, String>) {
        *self.compaction.lock() = saved.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    }

    pub(crate) fn take_nested_usage(&self) -> Vec<Usage> {
        std::mem::take(&mut *self.nested_usage.lock())
    }

    pub(crate) fn for_tool(&self, call_id: &str, name: &str, retry: u32, idempotency_key: String, messages: Vec<Message>, tool: Option<ToolInfo>) -> Self {
        let mut c = self.clone();
        c.tool_call_id = Some(call_id.to_string());
        c.tool_name = Some(name.to_string());
        c.retry = retry;
        c.idempotency_key = Some(idempotency_key);
        c.messages = messages;
        c.tool = tool;
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_and_emit() {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let ctx = RunContext::new("r", "a").wire(Map::new(), Map::new(), Some(Arc::new(7u32)), tx);
        let c2 = ctx.clone();
        c2.state_set("k", serde_json::json!(1));
        assert_eq!(ctx.state_get("k"), Some(serde_json::json!(1)));
        assert_eq!(ctx.deps::<u32>(), Some(&7));
        assert!(ctx.deps::<String>().is_none());
        ctx.emit("x", serde_json::json!({"a": 1})).unwrap();
        assert_eq!(rx.try_recv().unwrap().name, "x");
        assert!(ctx.emit(" ", Value::Null).is_err());
    }
}
