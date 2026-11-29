//! The Pregel engine: compiled graph, run loop, state API.

pub mod algo;
pub mod cache;
pub(crate) mod ctx;
pub(crate) mod loop_;
pub mod node;
pub mod replay;
pub mod runtime;
mod state;
pub(crate) mod timeout;
pub(crate) mod writers;

use std::collections::{BTreeSet, HashMap};
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::Stream;
use indexmap::IndexMap;
use serde_json::Value;
use tokio::sync::mpsc;

pub use self::algo::{
    apply_writes, checkpoint_ns_for_parent_command, interrupt_id, prepare_next_tasks, recast_checkpoint_ns, strip_task_ids, task_id, task_path_str, CacheKey,
    PrepareCtx, Task, TaskPath, TaskWrites,
};
pub use self::cache::{Cache, InMemoryCache};
pub use self::ctx::NodeCtx;
pub use self::loop_::StreamOpts;
pub use self::node::{node_fn, typed_node, Branch, ChannelWrite, FnNode, Node, PregelNode, ReadSet, RouterFn, TypedNode};
pub use self::ctx::NodeFailure;
pub use self::replay::ReplayState;
pub use self::runtime::{get_runtime, ExecutionInfo, Runtime};
pub use self::state::{PregelTask, StateSnapshot, StateUpdate, TaskState};
use crate::channels::ChannelMap;
use crate::checkpoint::CheckpointSaver;
use crate::error::{GraphError, NodeError};
use crate::graph::draw::GraphDef;
use crate::store::BaseStore;
use crate::stream::{StreamEvent, StreamSink};
use crate::types::{CachePolicy, GraphInput, GraphOutput, Keys, NodeOutput, Nodes, RetryPolicy, RunConfig, StreamMode};

/// How a graph obtains its checkpointer.
#[derive(Clone, Default)]
pub enum CheckpointerMode {
    /// Use the parent's checkpointer (none at the root).
    #[default]
    Inherit,
    /// Use this saver.
    Saver(Arc<dyn CheckpointSaver>),
    /// Subgraph keeps its own persistent state across calls: inherits the parent's saver but
    /// strips task ids from its namespace (`checkpointer=True`).
    Persistent,
    /// Never checkpoint, even if the parent does (`checkpointer=False`).
    Disabled,
}

pub(crate) struct PregelInner {
    pub name: String,
    pub nodes: IndexMap<String, PregelNode>,
    pub channels: ChannelMap,
    pub output: Keys,
    pub stream: Keys,
    pub interrupt_before: Nodes,
    pub interrupt_after: Nodes,
    pub trigger_to_nodes: HashMap<String, Vec<String>>,
    pub checkpointer: CheckpointerMode,
    pub store: Option<Arc<dyn BaseStore>>,
    pub cache: Option<Arc<dyn Cache>>,
    pub retry_policy: Vec<RetryPolicy>,
    pub cache_policy: Option<CachePolicy>,
    pub step_timeout: Option<Duration>,
    pub context_validator: Option<ContextValidator>,
    pub graph: GraphDef,
    pub schemas: crate::graph::GraphSchemas,
}

/// Validates a run context against the graph's `context_schema` (message on failure).
pub type ContextValidator = Arc<dyn Fn(&Value) -> Result<(), String> + Send + Sync>;

/// A compiled graph. Cheap to clone; immutable after compilation.
#[derive(Clone)]
pub struct Pregel {
    pub(crate) inner: Arc<PregelInner>,
}

struct AbortOnDrop<S> {
    inner: S,
    handle: tokio::task::JoinHandle<()>,
}

impl<S: Stream + Unpin> Stream for AbortOnDrop<S> {
    type Item = S::Item;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

impl<S> Drop for AbortOnDrop<S> {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

struct RecvStream<T>(mpsc::UnboundedReceiver<T>);

impl<T> Stream for RecvStream<T> {
    type Item = T;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<T>> {
        self.0.poll_recv(cx)
    }
}

impl Pregel {
    pub(crate) fn from_inner(inner: PregelInner) -> Pregel {
        Pregel { inner: Arc::new(inner) }
    }

    /// Graph name.
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// Names of the nodes (including the hidden `__start__` node of a `StateGraph`).
    pub fn node_names(&self) -> Vec<String> {
        self.inner.nodes.keys().cloned().collect()
    }

    /// Names of every channel (state keys, `branch:to:*` triggers, join barriers, ...).
    pub fn channel_names(&self) -> Vec<String> {
        self.inner.channels.keys().cloned().collect()
    }

    /// Trigger channels of a node.
    pub fn node_triggers(&self, node: &str) -> Option<Vec<String>> {
        self.inner.nodes.get(node).map(|n| n.triggers.clone())
    }

    /// Mermaid flowchart text of the graph (`draw_mermaid`).
    pub fn draw_mermaid(&self) -> String {
        crate::graph::draw::draw_mermaid(&self.inner.graph)
    }

    /// Static description of the graph (nodes and edges, `__start__` / `__end__` as edge endpoints).
    pub fn graph_def(&self) -> &GraphDef {
        &self.inner.graph
    }

    /// Drawing JSON of the graph. `xray = Some(n)` expands subgraph nodes `n` levels deep
    /// (`Some(u32::MAX)` = unlimited, like `xray=true`) with `parent:child` ids; `None` / `Some(0)`
    /// leave subgraphs as single nodes.
    pub fn get_graph(&self, xray: Option<u32>) -> crate::graph::draw::GraphJson {
        crate::graph::draw::build_graph_json(self, xray.unwrap_or(0))
    }

    /// JSON Schemas advertised by the graph (all `None` unless set on the builder).
    pub fn schemas(&self) -> crate::graph::GraphSchemas {
        self.inner.schemas.clone()
    }

    /// Subgraphs of the graph as `(namespace, graph)` pairs (namespace = node names joined by `|`).
    /// `namespace` restricts the result to that exact subgraph (a nested one needs `recurse`);
    /// `recurse` descends into subgraphs of subgraphs.
    pub fn get_subgraphs(&self, namespace: Option<&str>, recurse: bool) -> Vec<(String, Pregel)> {
        let mut out = Vec::new();
        for (name, node) in &self.inner.nodes {
            if let Some(ns) = namespace {
                if ns != name && !ns.starts_with(&format!("{name}|")) {
                    continue;
                }
            }
            let Some(sub) = node.bound.as_subgraph() else { continue };
            if namespace == Some(name.as_str()) {
                out.push((name.clone(), sub.clone()));
                return out;
            }
            if namespace.is_none() {
                out.push((name.clone(), sub.clone()));
            }
            if recurse {
                let child = namespace.map(|ns| &ns[name.len() + 1..]);
                for (n, s) in sub.get_subgraphs(child, true) {
                    out.push((format!("{name}|{n}"), s));
                }
            }
        }
        out
    }

    /// Run to completion (or interrupt) and return the final output.
    pub async fn invoke(&self, input: impl Into<GraphInput>, cfg: RunConfig) -> Result<GraphOutput, GraphError> {
        self.invoke_with(input, cfg, StreamOpts::default()).await
    }

    /// [`Pregel::invoke`] with per-call options.
    pub async fn invoke_with(&self, input: impl Into<GraphInput>, cfg: RunConfig, opts: StreamOpts) -> Result<GraphOutput, GraphError> {
        let req = loop_::RunRequest { input: input.into(), cfg, opts, sink: StreamSink::null(), nested: None };
        let r = loop_::run(self.inner.clone(), req).await?;
        Ok(GraphOutput { value: r.output, interrupts: r.interrupts })
    }

    /// Stream events of the requested `modes`. Dropping the stream cancels the run.
    pub fn stream(&self, input: impl Into<GraphInput>, cfg: RunConfig, modes: &[StreamMode], opts: StreamOpts) -> BoxStream<'static, Result<StreamEvent, GraphError>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let modes: BTreeSet<StreamMode> = modes.iter().copied().collect();
        let sink = StreamSink::new(Some(tx.clone()), modes, opts.subgraphs);
        let inner = self.inner.clone();
        let input = input.into();
        let handle = tokio::spawn(async move {
            let req = loop_::RunRequest { input, cfg, opts, sink, nested: None };
            if let Err(e) = loop_::run(inner, req).await {
                let _ = tx.send(Err(e));
            }
        });
        Box::pin(AbortOnDrop { inner: RecvStream(rx), handle })
    }

    /// Run this graph as a node of `ctx`'s graph (checkpoint namespace = the calling task's).
    pub(crate) async fn run_nested(&self, input: Value, ctx: &NodeCtx) -> Result<GraphOutput, GraphError> {
        let shared = &ctx.inner.shared;
        let mut ns = ctx.inner.ns.clone();
        if matches!(self.inner.checkpointer, CheckpointerMode::Persistent) {
            ns = strip_task_ids(&ns);
        }
        let count = ctx.inner.scratchpad.subgraph_counter.fetch_add(1, Ordering::SeqCst);
        if count > 0 {
            ns = format!("{ns}|{count}");
        }
        let mut cfg = ctx.inner.config.clone();
        cfg.checkpoint_ns = ns.clone();
        cfg.checkpoint_id = None;
        let req = loop_::RunRequest {
            input: GraphInput::Value(input),
            cfg,
            opts: StreamOpts { subgraphs: false, durability: shared.durability, ..Default::default() },
            sink: shared.sink.child(&ns),
            nested: Some(loop_::NestedLink {
                saver: shared.saver.clone(),
                null_resume: shared.null_resume.clone(),
                resume_map: shared.resume_map.clone(),
                resuming: ctx.is_resuming(),
                store: shared.store.clone(),
                progress: ctx.inner.progress.clone(),
                replay: shared.replay.lock().clone(),
            }),
        };
        let r = loop_::run(self.inner.clone(), req).await?;
        Ok(GraphOutput { value: r.output, interrupts: r.interrupts })
    }
}

#[async_trait]
impl Node for Pregel {
    async fn call(&self, input: Value, ctx: NodeCtx) -> Result<NodeOutput, NodeError> {
        let out = self.run_nested(input, &ctx).await?;
        Ok(NodeOutput::from(out.value))
    }
    fn as_subgraph(&self) -> Option<&Pregel> {
        Some(self)
    }
}

#[async_trait]
impl Node for Arc<dyn Node> {
    async fn call(&self, input: Value, ctx: NodeCtx) -> Result<NodeOutput, NodeError> {
        (**self).call(input, ctx).await
    }
    fn as_subgraph(&self) -> Option<&Pregel> {
        (**self).as_subgraph()
    }
}
