//! Run-scoped runtime handed to nodes: context, store, stream writer,
//! `previous`, execution info and the idle-timeout heartbeat.

use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde_json::Value;

use super::ctx::NodeCtx;
use crate::error::NodeError;
use crate::store::BaseStore;
use crate::stream::StreamWriter;

/// Read-only execution info of the current node run.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionInfo {
    /// Checkpoint id of the superstep the task belongs to.
    pub checkpoint_id: String,
    /// Checkpoint namespace of the task (`parent|node:task_id`).
    pub checkpoint_ns: String,
    /// Task id.
    pub task_id: String,
    /// Thread id (`None` without a checkpointer / thread).
    pub thread_id: Option<String>,
    /// Run id, when the config carries one.
    pub run_id: Option<String>,
    /// Current attempt, 1-indexed (2, 3, ... on retries).
    pub node_attempt: u32,
    /// Unix timestamp (seconds) at which the first attempt started.
    pub node_first_attempt_time: Option<f64>,
}

/// Bundle of run-scoped context and utilities.
#[derive(Clone)]
pub struct Runtime {
    /// Static context of the run (`RunConfig::with_context`), e.g. `user_id`, `db_conn`.
    pub context: Option<Value>,
    /// Long-term store of the graph, when compiled with one.
    pub store: Option<Arc<dyn BaseStore>>,
    /// Writer for the `custom` stream (a no-op unless that mode is requested).
    pub stream_writer: StreamWriter,
    /// Value saved by the previous invocation of a functional entrypoint on this thread.
    pub previous: Option<Value>,
    /// Execution info of the current task.
    pub execution_info: ExecutionInfo,
    heartbeat: Arc<dyn Fn() + Send + Sync>,
}

impl Runtime {
    pub(crate) fn new(
        context: Option<Value>,
        store: Option<Arc<dyn BaseStore>>,
        stream_writer: StreamWriter,
        previous: Option<Value>,
        execution_info: ExecutionInfo,
        heartbeat: Arc<dyn Fn() + Send + Sync>,
    ) -> Self {
        Runtime { context, store, stream_writer, previous, execution_info, heartbeat }
    }

    /// Record progress for the current node's idle timeout (`runtime.heartbeat()`). A no-op outside
    /// a timed attempt. The only signal honoured under `RefreshOn::Heartbeat`.
    pub fn heartbeat(&self) {
        (self.heartbeat)()
    }

    /// Deserialise the run context into `T`. Fails when no context was supplied.
    pub fn context_as<T: DeserializeOwned>(&self) -> Result<T, NodeError> {
        match &self.context {
            Some(v) => serde_json::from_value(v.clone()).map_err(|e| NodeError::Validation(format!("invalid run context: {e}"))),
            None => Err(NodeError::Validation("no context was supplied for this run".into())),
        }
    }

    /// Context value at `key` (when the context is an object).
    pub fn context_get(&self, key: &str) -> Option<&Value> {
        self.context.as_ref()?.get(key)
    }
}

tokio::task_local! {
    static CURRENT: NodeCtx;
}

/// Run `fut` with `ctx` as the current node context (what [`get_runtime`] reads).
pub(crate) async fn scope_ctx<F: std::future::Future>(ctx: NodeCtx, fut: F) -> F::Output {
    CURRENT.scope(ctx, fut).await
}

/// The runtime of the node currently executing on this task.
/// Returns `None` outside a node. Like Python's context variable it is not propagated into tasks the
/// node spawns itself with `tokio::spawn`.
pub fn get_runtime() -> Option<Runtime> {
    CURRENT.try_with(NodeCtx::runtime).ok()
}
