//! Node abstractions: the [`Node`] trait, [`PregelNode`], channel writers and conditional [`Branch`]es.

use std::collections::{BTreeMap, HashSet};
use std::future::Future;
use std::marker::PhantomData;
use std::sync::Arc;

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Map, Value};

use super::ctx::NodeCtx;
use super::Pregel;
use crate::error::NodeError;
use crate::types::{consts, CachePolicy, NodeOutput, RetryPolicy, Route, TimeoutPolicy};

/// An executable graph node. Closures are adapted with [`node_fn`]; a compiled [`Pregel`] is a node too.
#[async_trait]
pub trait Node: Send + Sync {
    /// Run the node against its input.
    async fn call(&self, input: Value, ctx: NodeCtx) -> Result<NodeOutput, NodeError>;
    /// The compiled graph behind this node, when it is a subgraph.
    fn as_subgraph(&self) -> Option<&Pregel> {
        None
    }
}

/// Closure adapter returned by [`node_fn`].
pub struct FnNode<F, Fut, O> {
    f: F,
    _p: PhantomData<fn() -> (Fut, O)>,
}

/// Wrap `async |input: Value, ctx: NodeCtx| -> Result<impl Into<NodeOutput>, NodeError>` as a [`Node`].
pub fn node_fn<F, Fut, O>(f: F) -> FnNode<F, Fut, O>
where
    F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, NodeError>> + Send + 'static,
    O: Into<NodeOutput> + 'static,
{
    FnNode { f, _p: PhantomData }
}

#[async_trait]
impl<F, Fut, O> Node for FnNode<F, Fut, O>
where
    F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, NodeError>> + Send + 'static,
    O: Into<NodeOutput> + 'static,
{
    async fn call(&self, input: Value, ctx: NodeCtx) -> Result<NodeOutput, NodeError> {
        (self.f)(input, ctx).await.map(Into::into)
    }
}

/// Typed adapter: deserialises the node input into `S` and serialises the returned partial update.
pub struct TypedNode<S, F, Fut, O> {
    f: F,
    _p: PhantomData<TypedMarker<S, Fut, O>>,
}

type TypedMarker<S, Fut, O> = fn() -> (S, Fut, O);

/// Wrap `async |state: S, ctx| -> Result<O: Serialize, NodeError>` as a [`Node`].
///
/// `S` is built from the object of available state channels, so fields that may be unset must
/// use `#[serde(default)]` / `Option`. `O` is the partial update (serialised to a JSON object).
pub fn typed_node<S, F, Fut, O>(f: F) -> TypedNode<S, F, Fut, O>
where
    S: DeserializeOwned + Send + 'static,
    F: Fn(S, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, NodeError>> + Send + 'static,
    O: Serialize + 'static,
{
    TypedNode { f, _p: PhantomData }
}

#[async_trait]
impl<S, F, Fut, O> Node for TypedNode<S, F, Fut, O>
where
    S: DeserializeOwned + Send + 'static,
    F: Fn(S, NodeCtx) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<O, NodeError>> + Send + 'static,
    O: Serialize + 'static,
{
    async fn call(&self, input: Value, ctx: NodeCtx) -> Result<NodeOutput, NodeError> {
        let s: S = serde_json::from_value(input).map_err(|e| NodeError::Validation(format!("invalid node input: {e}")))?;
        let out = (self.f)(s, ctx).await?;
        let v = serde_json::to_value(out)?;
        Ok(NodeOutput::from(v))
    }
}

/// Which channels a node reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadSet {
    /// One channel: the node input is its bare value (the task is skipped when empty).
    One(String),
    /// Several channels: the node input is an object of the available ones.
    Many(Vec<String>),
}

/// Router function of a conditional edge.
pub type RouterFn = Arc<dyn Fn(&Value) -> Result<Route, NodeError> + Send + Sync>;

/// A conditional edge.
#[derive(Clone)]
pub struct Branch {
    /// Branch name (unique per source node).
    pub name: String,
    /// The router.
    pub router: RouterFn,
    /// Optional label -> node map.
    pub ends: Option<BTreeMap<String, String>>,
    /// State channels the router reads (fresh).
    pub read: Vec<String>,
    /// Single-root state: the router receives the bare root value.
    pub root: bool,
}

/// What a node's post-execution writer produces.
#[derive(Clone)]
pub enum ChannelWrite {
    /// State update from the node output (keys outside `keys` are dropped).
    State {
        /// Allowed keys; `None` allows all.
        keys: Option<Arc<HashSet<String>>>,
        /// Single-root state.
        root: bool,
    },
    /// `Command.goto` / `Send` outputs.
    Control,
    /// Fixed writes (edge triggers, join barriers).
    Static(Vec<(String, Value)>),
    /// Conditional edge.
    Branch(Arc<Branch>),
    /// Functional API: write `__end__` and `__previous__`.
    Entry,
}

/// A node of the compiled graph.
#[derive(Clone)]
pub struct PregelNode {
    /// Node name.
    pub name: String,
    /// Channels whose update triggers the node.
    pub triggers: Vec<String>,
    /// Channels read as input.
    pub channels: ReadSet,
    /// The executable.
    pub bound: Arc<dyn Node>,
    /// Writers run after the node, in order.
    pub writers: Vec<ChannelWrite>,
    /// Retry policies (first matching wins).
    pub retry_policy: Vec<RetryPolicy>,
    /// Cache policy.
    pub cache_policy: Option<CachePolicy>,
    /// Tags.
    pub tags: Vec<String>,
    /// Metadata merged into task metadata.
    pub metadata: Map<String, Value>,
    /// Per-attempt timeout policy.
    pub timeout: Option<TimeoutPolicy>,
    /// Name of the node-level error handler node that takes over when this node fails.
    pub error_handler: Option<String>,
    /// This node is an error handler (never routed to another handler, never channel-triggered).
    pub is_error_handler: bool,
}

impl PregelNode {
    /// Hidden nodes (START) are excluded from streams and `interrupt_*="*"`.
    pub fn is_hidden(&self) -> bool {
        self.tags.iter().any(|t| t == consts::TAG_HIDDEN)
    }
}
