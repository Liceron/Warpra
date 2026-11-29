//! [`StateGraph`]: the builder that compiles nodes, edges and channels into a [`Pregel`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::future::Future;
use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use indexmap::{IndexMap, IndexSet};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::{Map, Value};

use super::draw::{DrawEdge, GraphDef};
use crate::channels::{BinaryOperatorAggregate, Channel, ChannelMap, EphemeralValue, LastValue, LastValueAfterFinish, NamedBarrierValue, Topic};
use crate::checkpoint::CheckpointSaver;
use crate::error::{GraphError, NodeError};
use crate::pregel::node::{node_fn, typed_node, Branch, ChannelWrite, Node, PregelNode, ReadSet};
use crate::pregel::{Cache, CheckpointerMode, NodeCtx, Pregel, PregelInner};
use crate::store::BaseStore;
use crate::types::{consts, CachePolicy, Keys, NodeOutput, Nodes, RetryPolicy, Route, TimeoutPolicy, END, START};

#[async_trait]
impl Node for Box<dyn Node> {
    async fn call(&self, input: Value, ctx: NodeCtx) -> Result<NodeOutput, NodeError> {
        (**self).call(input, ctx).await
    }
    fn as_subgraph(&self) -> Option<&Pregel> {
        (**self).as_subgraph()
    }
}

/// Box a node (for [`StateGraph::add_sequence`]).
pub fn boxed<N: Node + 'static>(n: N) -> Box<dyn Node> {
    Box::new(n)
}

/// Options of [`StateGraph::add_node_with`].
#[derive(Clone, Default)]
pub struct NodeOpts {
    /// Retry policies (first matching wins).
    pub retry: Vec<RetryPolicy>,
    /// Cache policy.
    pub cache: Option<CachePolicy>,
    /// Run only after the graph would otherwise finish.
    pub defer: bool,
    /// Metadata merged into the task metadata.
    pub metadata: Map<String, Value>,
    /// Restrict the node input to these state keys.
    pub input_keys: Option<Vec<String>>,
    /// Possible `Command.goto` targets (drawing / validation).
    pub destinations: Option<Vec<String>>,
    /// Per-attempt timeout (`add_node(..., timeout=...)`); a bare `Duration` is a hard run timeout.
    pub timeout: Option<TimeoutPolicy>,
    /// Node-level error handler: runs, in the same superstep, with the failed node's input after the
    /// node failed (retries exhausted). Receives the failure through [`NodeCtx::node_error`] and
    /// routes with a returned `Command` / update.
    pub error_handler: Option<Arc<dyn Node>>,
}

impl NodeOpts {
    /// Empty options.
    pub fn new() -> Self {
        Self::default()
    }
    /// Add a retry policy.
    pub fn retry(mut self, p: RetryPolicy) -> Self {
        self.retry.push(p);
        self
    }
    /// Set the cache policy.
    pub fn cache(mut self, p: CachePolicy) -> Self {
        self.cache = Some(p);
        self
    }
    /// Mark the node as deferred.
    pub fn defer(mut self, d: bool) -> Self {
        self.defer = d;
        self
    }
    /// Add a metadata entry.
    pub fn metadata(mut self, k: impl Into<String>, v: impl Into<Value>) -> Self {
        self.metadata.insert(k.into(), v.into());
        self
    }
    /// Restrict the input to these state keys.
    pub fn input_keys<I, S>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.input_keys = Some(keys.into_iter().map(Into::into).collect());
        self
    }
    /// Per-attempt timeout policy (validated when the node is added).
    pub fn timeout(mut self, t: impl Into<TimeoutPolicy>) -> Self {
        self.timeout = Some(t.into());
        self
    }
    /// Node-level error handler (`add_node(..., error_handler=...)`).
    pub fn error_handler(mut self, h: impl Node + 'static) -> Self {
        self.error_handler = Some(Arc::new(h));
        self
    }
    /// Declare possible goto targets.
    pub fn destinations<I, S>(mut self, d: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.destinations = Some(d.into_iter().map(Into::into).collect());
        self
    }
}

/// Options of [`StateGraph::compile`].
#[derive(Clone, Default)]
pub struct CompileOpts {
    /// Checkpointer mode.
    pub checkpointer: CheckpointerMode,
    /// Long-term store.
    pub store: Option<Arc<dyn BaseStore>>,
    /// Node result cache backend.
    pub cache: Option<Arc<dyn Cache>>,
    /// Static breakpoints before nodes.
    pub interrupt_before: Nodes,
    /// Static breakpoints after nodes.
    pub interrupt_after: Nodes,
    /// Graph name.
    pub name: Option<String>,
    /// Timeout for a whole superstep.
    pub step_timeout: Option<Duration>,
}

impl CompileOpts {
    /// Default options.
    pub fn new() -> Self {
        Self::default()
    }
    /// Use this checkpointer.
    pub fn checkpointer(mut self, s: Arc<dyn CheckpointSaver>) -> Self {
        self.checkpointer = CheckpointerMode::Saver(s);
        self
    }
    /// Set the checkpointer mode explicitly (`Persistent` / `Disabled` for subgraphs).
    pub fn checkpointer_mode(mut self, m: CheckpointerMode) -> Self {
        self.checkpointer = m;
        self
    }
    /// Attach a store.
    pub fn store(mut self, s: Arc<dyn BaseStore>) -> Self {
        self.store = Some(s);
        self
    }
    /// Attach a node cache.
    pub fn cache(mut self, c: Arc<dyn Cache>) -> Self {
        self.cache = Some(c);
        self
    }
    /// Interrupt before these nodes.
    pub fn interrupt_before<I, S>(mut self, n: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.interrupt_before = Nodes::list(n);
        self
    }
    /// Interrupt after these nodes.
    pub fn interrupt_after<I, S>(mut self, n: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.interrupt_after = Nodes::list(n);
        self
    }
    /// Interrupt before every node.
    pub fn interrupt_before_all(mut self) -> Self {
        self.interrupt_before = Nodes::All;
        self
    }
    /// Interrupt after every node.
    pub fn interrupt_after_all(mut self) -> Self {
        self.interrupt_after = Nodes::All;
        self
    }
    /// Name the graph.
    pub fn name(mut self, n: impl Into<String>) -> Self {
        self.name = Some(n.into());
        self
    }
    /// Superstep timeout.
    pub fn step_timeout(mut self, d: Duration) -> Self {
        self.step_timeout = Some(d);
        self
    }
}

struct NodeSpec {
    node: Arc<dyn Node>,
    opts: NodeOpts,
}

struct BranchSpec {
    branch: Branch,
}

/// Builder of a state machine over named channels.
///
/// `S` is the typed view of the state (any `Serialize + DeserializeOwned` struct); the engine
/// itself works on JSON objects with one channel per key. `StateGraph<Value>` (the default) is
/// the fully dynamic form.
pub struct StateGraph<S = Value> {
    channels: IndexMap<String, Box<dyn Channel>>,
    root: bool,
    nodes: IndexMap<String, NodeSpec>,
    edges: IndexSet<(String, String)>,
    waiting: Vec<(Vec<String>, String)>,
    branches: IndexMap<String, IndexMap<String, BranchSpec>>,
    input_keys: Option<Vec<String>>,
    output_keys: Option<Vec<String>>,
    retry_default: Vec<RetryPolicy>,
    cache_default: Option<CachePolicy>,
    error_handler_default: Option<Arc<dyn Node>>,
    timeout_default: Option<TimeoutPolicy>,
    context_validator: Option<crate::pregel::ContextValidator>,
    schemas: super::GraphSchemas,
    _s: PhantomData<fn() -> S>,
}

impl<S> Default for StateGraph<S> {
    fn default() -> Self {
        StateGraph {
            channels: IndexMap::new(),
            root: false,
            nodes: IndexMap::new(),
            edges: IndexSet::new(),
            waiting: Vec::new(),
            branches: IndexMap::new(),
            input_keys: None,
            output_keys: None,
            retry_default: Vec::new(),
            cache_default: None,
            error_handler_default: None,
            timeout_default: None,
            context_validator: None,
            schemas: super::GraphSchemas::default(),
            _s: PhantomData,
        }
    }
}

impl StateGraph<Value> {
    /// New dynamic graph with no channels (declare them with [`StateGraph::channel`] and friends).
    pub fn new() -> Self {
        Self::default()
    }

    /// Single-value state stored in the `__root__` channel.
    pub fn root(channel: impl Channel) -> Self {
        let mut g = StateGraph::<Value> { root: true, ..Default::default() };
        let mut c: Box<dyn Channel> = Box::new(channel);
        c.set_key(consts::ROOT.into());
        g.channels.insert(consts::ROOT.into(), c);
        g
    }
}

impl<S> StateGraph<S> {
    /// New graph with no channels whose typed view is `S` (declare channels with [`StateGraph::channel`]).
    pub fn with_type() -> Self {
        Self::default()
    }

    /// Declare a channel for state key `key`.
    pub fn channel(mut self, key: impl Into<String>, channel: impl Channel) -> Self {
        let key = key.into();
        let mut c: Box<dyn Channel> = Box::new(channel);
        c.set_key(key.clone());
        self.channels.insert(key, c);
        self
    }

    /// Declare a plain last-value key.
    pub fn last_value(self, key: impl Into<String>) -> Self {
        self.channel(key, LastValue::new())
    }

    /// Declare a reducer key (the first write seeds the value).
    pub fn reducer<F>(self, key: impl Into<String>, f: F) -> Self
    where
        F: Fn(Value, Value) -> Result<Value, GraphError> + Send + Sync + 'static,
    {
        self.channel(key, BinaryOperatorAggregate::from_fn(f))
    }

    /// Declare a reducer key that starts from `initial`.
    pub fn reducer_with_initial<F>(self, key: impl Into<String>, f: F, initial: Value) -> Self
    where
        F: Fn(Value, Value) -> Result<Value, GraphError> + Send + Sync + 'static,
    {
        self.channel(key, BinaryOperatorAggregate::from_fn(f).with_initial(initial))
    }

    /// Declare an `add_messages` key (`MessagesState`).
    pub fn messages(self, key: impl Into<String>) -> Self {
        self.channel(key, super::message::message_channel())
    }

    /// Restrict the keys START copies into state (input schema).
    pub fn input_keys<I, K>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = K>,
        K: Into<String>,
    {
        self.input_keys = Some(keys.into_iter().map(Into::into).collect());
        self
    }

    /// Restrict the keys returned by `invoke` / `values` streams (output schema).
    pub fn output_keys<I, K>(mut self, keys: I) -> Self
    where
        I: IntoIterator<Item = K>,
        K: Into<String>,
    {
        self.output_keys = Some(keys.into_iter().map(Into::into).collect());
        self
    }

    /// Default retry policy / cache policy for nodes without their own (`set_node_defaults`).
    pub fn set_node_defaults(&mut self, retry: Vec<RetryPolicy>, cache: Option<CachePolicy>) -> &mut Self {
        self.retry_default = retry;
        self.cache_default = cache;
        self
    }

    /// Default error handler for every regular node without its own (`set_node_defaults(error_handler=...)`).
    /// Applied at compile time as the node `__default_error_handler__`; it is never invoked for
    /// failures of error-handler nodes (a failing handler fails the run). Retry and timeout defaults
    /// also apply to handler nodes, the cache default does not.
    pub fn set_default_error_handler(&mut self, handler: impl Node + 'static) -> &mut Self {
        self.error_handler_default = Some(Arc::new(handler));
        self
    }

    /// Default timeout for nodes without their own (`set_node_defaults(timeout=...)`); also applies to
    /// error-handler nodes. Validated like [`TimeoutPolicy::coerce`].
    pub fn set_default_timeout(&mut self, t: impl Into<TimeoutPolicy>) -> Result<&mut Self, GraphError> {
        self.timeout_default = t.into().coerce()?;
        Ok(self)
    }

    /// Declare the shape of the run context (`context_schema`): contexts passed with
    /// `RunConfig::with_context` must deserialise into `C`, otherwise the run fails with
    /// `GraphError::Validation` before any node runs.
    pub fn set_context_schema<C: serde::de::DeserializeOwned + 'static>(&mut self) -> &mut Self {
        self.context_validator = Some(Arc::new(|v: &Value| serde_json::from_value::<C>(v.clone()).map(|_| ()).map_err(|e| e.to_string())));
        self
    }

    /// Advertise a JSON Schema for the run input ([`Pregel::schemas`]); informational only.
    pub fn set_input_schema(&mut self, schema: Value) -> &mut Self {
        self.schemas.input = Some(schema);
        self
    }

    /// Advertise a JSON Schema for the run output.
    pub fn set_output_schema(&mut self, schema: Value) -> &mut Self {
        self.schemas.output = Some(schema);
        self
    }

    /// Advertise a JSON Schema for the whole state.
    pub fn set_state_schema(&mut self, schema: Value) -> &mut Self {
        self.schemas.state = Some(schema);
        self
    }

    /// Advertise a JSON Schema for `RunConfig.configurable`.
    pub fn set_config_schema_json(&mut self, schema: Value) -> &mut Self {
        self.schemas.config = Some(schema);
        self
    }

    /// Advertise a JSON Schema for the run context (independent of the typed
    /// [`StateGraph::set_context_schema`] validator).
    pub fn set_context_schema_json(&mut self, schema: Value) -> &mut Self {
        self.schemas.context = Some(schema);
        self
    }

    /// Add a node.
    pub fn add_node(&mut self, name: impl Into<String>, node: impl Node + 'static) -> Result<&mut Self, GraphError> {
        self.add_node_with(name, node, NodeOpts::default())
    }

    /// Add a node from a closure `async |input: Value, ctx: NodeCtx| -> Result<impl Into<NodeOutput>, NodeError>`.
    pub fn add_node_fn<F, Fut, O>(&mut self, name: impl Into<String>, f: F) -> Result<&mut Self, GraphError>
    where
        F: Fn(Value, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O, NodeError>> + Send + 'static,
        O: Into<NodeOutput> + 'static,
    {
        self.add_node_with(name, node_fn(f), NodeOpts::default())
    }

    /// Add a node with options (retry, cache, defer, metadata, input keys, destinations).
    pub fn add_node_with(&mut self, name: impl Into<String>, node: impl Node + 'static, mut opts: NodeOpts) -> Result<&mut Self, GraphError> {
        let name = name.into();
        if let Some(t) = opts.timeout.take() {
            opts.timeout = t.coerce()?;
        }
        if self.nodes.contains_key(&name) {
            return Err(GraphError::Validation(format!("Node `{name}` already present.")));
        }
        if name == START || name == END {
            return Err(GraphError::Validation(format!("Node `{name}` is reserved.")));
        }
        for c in [consts::NS_SEP, consts::NS_END] {
            if name.contains(c) {
                return Err(GraphError::Validation(format!("'{c}' is a reserved character and is not allowed in the node names.")));
            }
        }
        if opts.error_handler.is_some() {
            let handler_name = format!("{}{name}", consts::ERROR_HANDLER_PREFIX);
            if self.nodes.contains_key(&handler_name) {
                return Err(GraphError::Validation(format!("Auto-generated error handler node `{handler_name}` already exists.")));
            }
        }
        self.nodes.insert(name, NodeSpec { node: Arc::new(node), opts });
        Ok(self)
    }

    /// Add several nodes and chain them with edges.
    pub fn add_sequence<I>(&mut self, nodes: I) -> Result<&mut Self, GraphError>
    where
        I: IntoIterator<Item = (String, Box<dyn Node>)>,
    {
        let mut prev: Option<String> = None;
        for (name, node) in nodes {
            self.add_node(name.clone(), node)?;
            if let Some(p) = prev {
                self.add_edge(p, name.clone())?;
            }
            prev = Some(name);
        }
        Ok(self)
    }

    /// Add a static edge `start -> end` (`START` / `END` allowed).
    pub fn add_edge(&mut self, start: impl Into<String>, end: impl Into<String>) -> Result<&mut Self, GraphError> {
        let (start, end) = (start.into(), end.into());
        if start == END {
            return Err(GraphError::Validation("END cannot be a start node".into()));
        }
        if end == START {
            return Err(GraphError::Validation("START cannot be an end node".into()));
        }
        self.edges.insert((start, end));
        Ok(self)
    }

    /// Add a join (waiting) edge: `end` runs once **all** `starts` have run.
    pub fn add_join_edge<I, K>(&mut self, starts: I, end: impl Into<String>) -> Result<&mut Self, GraphError>
    where
        I: IntoIterator<Item = K>,
        K: Into<String>,
    {
        let starts: Vec<String> = starts.into_iter().map(Into::into).collect();
        let end = end.into();
        for s in &starts {
            if s == END {
                return Err(GraphError::Validation("END cannot be a start node".into()));
            }
            if !self.nodes.contains_key(s) {
                return Err(GraphError::Validation(format!("Need to add_node `{s}` first")));
            }
        }
        if end == START {
            return Err(GraphError::Validation("START cannot be an end node".into()));
        }
        if end != END && !self.nodes.contains_key(&end) {
            return Err(GraphError::Validation(format!("Need to add_node `{end}` first")));
        }
        self.waiting.push((starts, end));
        Ok(self)
    }

    /// `add_edge(START, key)`.
    pub fn set_entry_point(&mut self, key: impl Into<String>) -> Result<&mut Self, GraphError> {
        self.add_edge(START, key)
    }

    /// `add_edge(key, END)`.
    pub fn set_finish_point(&mut self, key: impl Into<String>) -> Result<&mut Self, GraphError> {
        self.add_edge(key, END)
    }

    /// Conditional edges: `router(state)` returns node name(s) / a `Send` list (`Into<Route>`).
    /// `path_map` maps router labels to node names. The router sees the state including the
    /// source node's own writes.
    pub fn add_conditional_edges<F, R>(&mut self, source: impl Into<String>, router: F, path_map: Option<&[(&str, &str)]>) -> Result<&mut Self, GraphError>
    where
        F: Fn(&Value) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        self.add_conditional_edges_named(source, "condition", router, path_map)
    }

    /// [`StateGraph::add_conditional_edges`] with an explicit branch name.
    pub fn add_conditional_edges_named<F, R>(
        &mut self,
        source: impl Into<String>,
        name: impl Into<String>,
        router: F,
        path_map: Option<&[(&str, &str)]>,
    ) -> Result<&mut Self, GraphError>
    where
        F: Fn(&Value) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        let router_fn: crate::pregel::node::RouterFn = Arc::new(move |v: &Value| Ok(router(v).into()));
        self.insert_branch(source.into(), name.into(), router_fn, path_map)
    }

    fn insert_branch(
        &mut self,
        source: String,
        name: String,
        router: crate::pregel::node::RouterFn,
        path_map: Option<&[(&str, &str)]>,
    ) -> Result<&mut Self, GraphError> {
        let ends: Option<BTreeMap<String, String>> = path_map.map(|m| m.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect());
        let branch = Branch { name: name.clone(), router, ends, read: Vec::new(), root: self.root };
        let per_source = self.branches.entry(source.clone()).or_default();
        if per_source.contains_key(&name) {
            return Err(GraphError::Validation(format!("Branch with name `{name}` already exists for node `{source}`")));
        }
        per_source.insert(name, BranchSpec { branch });
        Ok(self)
    }

    /// Conditional entry point (`add_conditional_edges(START, ...)`).
    pub fn set_conditional_entry_point<F, R>(&mut self, router: F, path_map: Option<&[(&str, &str)]>) -> Result<&mut Self, GraphError>
    where
        F: Fn(&Value) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        self.add_conditional_edges(START, router, path_map)
    }
}

impl<S: Serialize + DeserializeOwned + Default + Send + 'static> StateGraph<S> {
    /// Typed graph whose channels are the fields of `S::default()` (all plain last-value keys;
    /// override individual keys with [`StateGraph::reducer`] / [`StateGraph::messages`] / [`StateGraph::channel`]).
    pub fn typed() -> Self {
        let mut g = Self::default();
        if let Ok(Value::Object(m)) = serde_json::to_value(S::default()) {
            for k in m.keys() {
                let mut c: Box<dyn Channel> = Box::new(LastValue::new());
                c.set_key(k.clone());
                g.channels.insert(k.clone(), c);
            }
        }
        g
    }
}

impl<S: Serialize + DeserializeOwned + Send + 'static> StateGraph<S> {
    /// Add a typed node: the input is deserialised into `S` (use `#[serde(default)]` for keys that
    /// may be unset) and the returned partial update is serialised to a JSON object.
    pub fn add_typed_node<F, Fut, O>(&mut self, name: impl Into<String>, f: F) -> Result<&mut Self, GraphError>
    where
        F: Fn(S, NodeCtx) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O, NodeError>> + Send + 'static,
        O: Serialize + 'static,
    {
        self.add_node(name, typed_node::<S, F, Fut, O>(f))
    }

    /// Typed conditional edges: the router receives the (fresh) state deserialised into `S`.
    pub fn add_typed_conditional_edges<F, R>(&mut self, source: impl Into<String>, router: F, path_map: Option<&[(&str, &str)]>) -> Result<&mut Self, GraphError>
    where
        F: Fn(&S) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        let router_fn: crate::pregel::node::RouterFn = Arc::new(move |v: &Value| {
            let s: S = serde_json::from_value(v.clone()).map_err(|e| NodeError::Validation(format!("invalid router input: {e}")))?;
            Ok(router(&s).into())
        });
        self.insert_branch(source.into(), "condition".into(), router_fn, path_map)
    }
}

fn join_name(starts: &[String], end: &str) -> String {
    format!("join:{}:{end}", starts.join("+"))
}

impl<S> StateGraph<S> {
    fn state_keys(&self) -> Vec<String> {
        self.channels.keys().cloned().collect()
    }

    fn validate(&self, opts: &CompileOpts) -> Result<(), GraphError> {
        let mut sources: IndexSet<&str> = IndexSet::new();
        for (s, _) in &self.edges {
            sources.insert(s);
        }
        for (ss, _) in &self.waiting {
            for s in ss {
                sources.insert(s);
            }
        }
        for s in self.branches.keys() {
            sources.insert(s);
        }
        for s in &sources {
            if *s != START && !self.nodes.contains_key(*s) {
                return Err(GraphError::Validation(format!("Found edge starting at unknown node '{s}'")));
            }
        }
        let has_entry = self.edges.iter().any(|(s, _)| s == START) || self.branches.contains_key(START);
        if !has_entry {
            return Err(GraphError::Validation("Graph must have an entrypoint: add at least one edge from START to another node".into()));
        }
        for (src, bs) in &self.branches {
            for (name, b) in bs {
                if let Some(ends) = &b.branch.ends {
                    for t in ends.values() {
                        if t != END && !self.nodes.contains_key(t) {
                            return Err(GraphError::Validation(format!("At '{src}' node, '{name}' branch found unknown target '{t}'")));
                        }
                    }
                }
            }
        }
        let ends: Vec<&String> = self.edges.iter().map(|(_, e)| e).chain(self.waiting.iter().map(|(_, e)| e)).collect();
        for e in ends {
            if e != END && !self.nodes.contains_key(e) {
                return Err(GraphError::Validation(format!("Found edge ending at unknown node `{e}`")));
            }
        }
        for spec in self.nodes.values() {
            if let Some(d) = &spec.opts.destinations {
                for t in d {
                    if t != END && !self.nodes.contains_key(t) {
                        return Err(GraphError::Validation(format!("Found edge ending at unknown node `{t}`")));
                    }
                }
            }
        }
        for n in [&opts.interrupt_before, &opts.interrupt_after] {
            if let Nodes::List(l) = n {
                for x in l {
                    if !self.nodes.contains_key(x) {
                        return Err(GraphError::Validation(format!("Interrupt node `{x}` not found")));
                    }
                }
            }
        }
        Ok(())
    }

    /// Validate and compile into an executable [`Pregel`].
    pub fn compile(&self, opts: CompileOpts) -> Result<Pregel, GraphError> {
        self.validate(&opts)?;
        let keys = self.state_keys();
        let state_keys: Arc<HashSet<String>> = Arc::new(keys.iter().cloned().collect());
        let input_set: Arc<HashSet<String>> = match &self.input_keys {
            Some(k) => Arc::new(k.iter().cloned().collect()),
            None => state_keys.clone(),
        };

        let mut channels: ChannelMap = ChannelMap::new();
        for (k, c) in &self.channels {
            channels.insert(k.clone(), c.box_clone());
        }
        let mut start_ch: Box<dyn Channel> = Box::new(EphemeralValue::new(true));
        start_ch.set_key(START.into());
        channels.insert(START.into(), start_ch);
        for (n, spec) in &self.nodes {
            let key = format!("{}{n}", consts::BRANCH_PREFIX);
            let mut c: Box<dyn Channel> = if spec.opts.defer { Box::new(LastValueAfterFinish::new()) } else { Box::new(EphemeralValue::new(false)) };
            c.set_key(key.clone());
            channels.insert(key, c);
        }
        let mut tasks_ch: Box<dyn Channel> = Box::new(Topic::new(false));
        tasks_ch.set_key(consts::TASKS.into());
        channels.insert(consts::TASKS.into(), tasks_ch);

        // nodes
        let read_of = |only: &Option<Vec<String>>| -> ReadSet {
            if self.root {
                ReadSet::One(consts::ROOT.into())
            } else {
                ReadSet::Many(only.clone().unwrap_or_else(|| keys.clone()))
            }
        };
        // node-level error handlers (`__error_handler__{node}`) and the graph default
        // (`__default_error_handler__`): ordinary nodes that no channel triggers; the engine schedules
        // them when the node they guard fails.
        type HandlerNode<'a> = (Arc<dyn Node>, &'a Option<Vec<String>>);
        let mut handler_nodes: IndexMap<String, HandlerNode<'_>> = IndexMap::new();
        for (n, spec) in &self.nodes {
            if let Some(h) = &spec.opts.error_handler {
                let hn = format!("{}{n}", consts::ERROR_HANDLER_PREFIX);
                if self.nodes.contains_key(&hn) {
                    return Err(GraphError::Validation(format!("Auto-generated error handler node `{hn}` already exists.")));
                }
                handler_nodes.insert(hn, (h.clone(), &spec.opts.input_keys));
            }
        }
        let default_handler = match &self.error_handler_default {
            Some(h) => {
                if self.nodes.contains_key(consts::DEFAULT_ERROR_HANDLER_NODE) {
                    return Err(GraphError::Validation(format!(
                        "Auto-generated default error handler node `{}` already exists.",
                        consts::DEFAULT_ERROR_HANDLER_NODE
                    )));
                }
                handler_nodes.insert(consts::DEFAULT_ERROR_HANDLER_NODE.to_string(), (h.clone(), &None));
                Some(consts::DEFAULT_ERROR_HANDLER_NODE.to_string())
            }
            None => None,
        };
        let mut nodes: IndexMap<String, PregelNode> = IndexMap::new();
        nodes.insert(
            START.into(),
            PregelNode {
                name: START.into(),
                triggers: vec![START.into()],
                channels: ReadSet::One(START.into()),
                bound: Arc::new(node_fn(|input: Value, _ctx: NodeCtx| async move { Ok::<NodeOutput, NodeError>(NodeOutput::Update(input)) })),
                writers: vec![ChannelWrite::State { keys: Some(input_set.clone()), root: self.root }, ChannelWrite::Control],
                retry_policy: Vec::new(),
                cache_policy: None,
                tags: vec![consts::TAG_HIDDEN.into()],
                metadata: Map::new(),
                timeout: None,
                error_handler: None,
                is_error_handler: false,
            },
        );
        for (n, spec) in &self.nodes {
            nodes.insert(
                n.clone(),
                PregelNode {
                    name: n.clone(),
                    triggers: vec![format!("{}{n}", consts::BRANCH_PREFIX)],
                    channels: read_of(&spec.opts.input_keys),
                    bound: spec.node.clone(),
                    writers: vec![ChannelWrite::State { keys: Some(state_keys.clone()), root: self.root }, ChannelWrite::Control],
                    retry_policy: spec.opts.retry.clone(),
                    cache_policy: spec.opts.cache.clone(),
                    tags: Vec::new(),
                    metadata: spec.opts.metadata.clone(),
                    timeout: spec.opts.timeout.or(self.timeout_default),
                    error_handler: spec.opts.error_handler.as_ref().map(|_| format!("{}{n}", consts::ERROR_HANDLER_PREFIX)).or_else(|| default_handler.clone()),
                    is_error_handler: false,
                },
            );
        }
        for (hn, (h, input_keys)) in handler_nodes {
            nodes.insert(
                hn.clone(),
                PregelNode {
                    name: hn,
                    triggers: Vec::new(),
                    channels: read_of(input_keys),
                    bound: h,
                    writers: vec![ChannelWrite::State { keys: Some(state_keys.clone()), root: self.root }, ChannelWrite::Control],
                    retry_policy: Vec::new(),
                    cache_policy: None,
                    tags: Vec::new(),
                    metadata: Map::new(),
                    timeout: self.timeout_default,
                    error_handler: None,
                    is_error_handler: true,
                },
            );
        }
        // edges
        for (s, e) in &self.edges {
            if e == END {
                continue;
            }
            let node = nodes.get_mut(s).expect("validated");
            node.writers.push(ChannelWrite::Static(vec![(format!("{}{e}", consts::BRANCH_PREFIX), Value::Null)]));
        }
        for (starts, end) in &self.waiting {
            if end == END {
                continue;
            }
            let ch_name = join_name(starts, end);
            let deferred = self.nodes.get(end).is_some_and(|n| n.opts.defer);
            let mut c: Box<dyn Channel> =
                if deferred { Box::new(NamedBarrierValue::after_finish(starts.clone())) } else { Box::new(NamedBarrierValue::new(starts.clone())) };
            c.set_key(ch_name.clone());
            channels.insert(ch_name.clone(), c);
            nodes.get_mut(end).expect("validated").triggers.push(ch_name.clone());
            for s in starts {
                nodes.get_mut(s).expect("validated").writers.push(ChannelWrite::Static(vec![(ch_name.clone(), Value::String(s.clone()))]));
            }
        }
        for (src, bs) in &self.branches {
            for b in bs.values() {
                let mut branch = b.branch.clone();
                branch.read = if self.root { vec![consts::ROOT.to_string()] } else { keys.clone() };
                nodes.get_mut(src).expect("validated").writers.push(ChannelWrite::Branch(Arc::new(branch)));
            }
        }
        let mut trigger_to_nodes: HashMap<String, Vec<String>> = HashMap::new();
        for (n, node) in &nodes {
            for t in &node.triggers {
                trigger_to_nodes.entry(t.clone()).or_default().push(n.clone());
            }
        }

        // drawing
        let mut def = GraphDef { nodes: self.nodes.keys().cloned().collect(), edges: Vec::new() };
        for (s, e) in &self.edges {
            def.edges.push(DrawEdge { source: s.clone(), target: e.clone(), conditional: false, label: None });
        }
        for (ss, e) in &self.waiting {
            for s in ss {
                def.edges.push(DrawEdge { source: s.clone(), target: e.clone(), conditional: false, label: None });
            }
        }
        for (src, bs) in &self.branches {
            for b in bs.values() {
                match &b.branch.ends {
                    Some(m) => {
                        for (label, t) in m {
                            def.edges.push(DrawEdge { source: src.clone(), target: t.clone(), conditional: true, label: (label != t).then(|| label.clone()) });
                        }
                    }
                    None => def.edges.push(DrawEdge { source: src.clone(), target: END.into(), conditional: true, label: None }),
                }
            }
        }
        for (n, spec) in &self.nodes {
            for t in spec.opts.destinations.iter().flatten() {
                def.edges.push(DrawEdge { source: n.clone(), target: t.clone(), conditional: true, label: None });
            }
        }

        let output = if self.root {
            Keys::One(consts::ROOT.into())
        } else {
            Keys::Many(self.output_keys.clone().unwrap_or_else(|| keys.clone()))
        };
        let stream = if self.root { Keys::One(consts::ROOT.into()) } else { Keys::Many(keys.clone()) };
        Ok(Pregel::from_inner(PregelInner {
            name: opts.name.unwrap_or_else(|| "LangGraph".into()),
            nodes,
            channels,
            output,
            stream,
            interrupt_before: opts.interrupt_before,
            interrupt_after: opts.interrupt_after,
            trigger_to_nodes,
            checkpointer: opts.checkpointer,
            store: opts.store,
            cache: opts.cache,
            retry_policy: self.retry_default.clone(),
            cache_policy: self.cache_default.clone(),
            step_timeout: opts.step_timeout,
            context_validator: self.context_validator.clone(),
            graph: def,
            schemas: self.schemas.clone(),
        }))
    }
}
