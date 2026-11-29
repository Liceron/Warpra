//! Core value types: constants, versions, `Send`, `Command`, `Interrupt`, policies and run configuration.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::{ErrorKind, GraphError, NodeError};

/// Virtual entry node and its input channel.
pub const START: &str = "__start__";
/// Virtual terminal node.
pub const END: &str = "__end__";

/// Reserved strings (see spec section 0.1).
pub mod consts {
    /// Pseudo task name for graph input / null writes.
    pub const INPUT: &str = "__input__";
    /// Interrupt write channel / versions_seen key.
    pub const INTERRUPT: &str = "__interrupt__";
    /// Resume write channel.
    pub const RESUME: &str = "__resume__";
    /// Error write channel.
    pub const ERROR: &str = "__error__";
    /// Name of the failed node, written next to `ERROR` when a node-level error handler takes over.
    pub const ERROR_SOURCE_NODE: &str = "__error_source_node__";
    /// Name of the auto-generated graph-wide default error handler node.
    pub const DEFAULT_ERROR_HANDLER_NODE: &str = "__default_error_handler__";
    /// Prefix of auto-generated per-node error handler nodes (`__error_handler__{node}`).
    pub const ERROR_HANDLER_PREFIX: &str = "__error_handler__";
    /// `configurable` key a server may set to request strict resume (`CONFIG_KEY_STRICT_RESUME`).
    pub const CONFIG_KEY_STRICT_RESUME: &str = "__pregel_strict_resume";
    /// Marker so a successful task with no output still records "finished".
    pub const NO_WRITES: &str = "__no_writes__";
    /// The `Send` queue channel.
    pub const TASKS: &str = "__pregel_tasks";
    /// Functional-API task return value write.
    pub const RETURN: &str = "__return__";
    /// Functional-API saved value channel.
    pub const PREVIOUS: &str = "__previous__";
    /// PUSH task kind.
    pub const PUSH: &str = "__pregel_push";
    /// PULL task kind.
    pub const PULL: &str = "__pregel_pull";
    /// Name of the single-value state channel.
    pub const ROOT: &str = "__root__";
    /// Checkpoint namespace segment separator.
    pub const NS_SEP: char = '|';
    /// `node:task_id` separator.
    pub const NS_END: char = ':';
    /// Task id for writes not owned by a task.
    pub const NULL_TASK_ID: &str = "00000000-0000-0000-0000-000000000000";
    /// Tag marking hidden nodes (START).
    pub const TAG_HIDDEN: &str = "langsmith:hidden";
    /// Tag excluding LLM calls from the `messages` stream.
    pub const TAG_NOSTREAM: &str = "nostream";
    /// Prefix of per-node trigger channels.
    pub const BRANCH_PREFIX: &str = "branch:to:";
    /// Reserved write-channel index map (`WRITES_IDX_MAP`).
    pub fn writes_idx(channel: &str) -> Option<i64> {
        match channel {
            ERROR => Some(-1),
            "__scheduled__" => Some(-2),
            INTERRUPT => Some(-3),
            RESUME => Some(-4),
            _ => None,
        }
    }
    /// Channels that never go through `update()` in `apply_writes`.
    pub fn is_pseudo_write(channel: &str) -> bool {
        matches!(channel, NO_WRITES | PUSH | RESUME | INTERRUPT | RETURN | ERROR | ERROR_SOURCE_NODE)
    }
    /// Channels that are control writes (not task output).
    pub fn is_control_write(channel: &str) -> bool {
        matches!(channel, ERROR | ERROR_SOURCE_NODE | INTERRUPT | RESUME)
    }
    /// Reserved channel names that never trigger `consume()`.
    pub fn is_reserved(channel: &str) -> bool {
        matches!(channel, INPUT | INTERRUPT | RESUME | ERROR | ERROR_SOURCE_NODE | NO_WRITES | PUSH | PULL)
    }
}

/// Monotonic channel version: `"{n:032}.{rand:016}"`; the empty string is the null version.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(transparent)]
pub struct Version(pub String);

impl Version {
    /// The null version (compares below every real version).
    pub fn null() -> Self {
        Version(String::new())
    }
    /// Next version after `current` (the maximum existing version, if any).
    pub fn next(current: Option<&Version>) -> Version {
        let n = current.map_or(1, |v| v.int_part() + 1);
        let frac: u64 = rand::random::<u64>() % 10_000_000_000_000_000;
        Version(format!("{n:032}.{frac:016}"))
    }
    /// Integer part of the version.
    pub fn int_part(&self) -> u64 {
        self.0.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0)
    }
}

/// Map of channel name to version.
pub type ChannelVersions = BTreeMap<String, Version>;

/// Dynamic fan-out packet: run `node` with `arg` as its entire input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Send {
    /// Target node.
    pub node: String,
    /// Node input.
    pub arg: Value,
    /// Timeout policy for this packet's task; overrides the target node's own timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<TimeoutPolicy>,
}

impl Send {
    /// Create a `Send`.
    pub fn new(node: impl Into<String>, arg: impl Into<Value>) -> Self {
        Send { node: node.into(), arg: arg.into(), timeout: None }
    }
    /// Override the target node's timeout for this packet (`Send(..., timeout=...)`).
    pub fn with_timeout(mut self, t: impl Into<TimeoutPolicy>) -> Self {
        self.timeout = Some(t.into());
        self
    }
    /// JSON form stored in the `__pregel_tasks` channel.
    pub fn to_value(&self) -> Value {
        let mut v = serde_json::json!({"node": self.node, "arg": self.arg});
        if let (Some(t), Some(o)) = (&self.timeout, v.as_object_mut()) {
            o.insert("timeout".into(), serde_json::to_value(t).unwrap_or(Value::Null));
        }
        v
    }
    /// Parse the JSON form.
    pub fn from_value(v: &Value) -> Option<Send> {
        let o = v.as_object()?;
        let timeout = o.get("timeout").and_then(|t| serde_json::from_value::<TimeoutPolicy>(t.clone()).ok());
        Some(Send { node: o.get("node")?.as_str()?.to_string(), arg: o.get("arg")?.clone(), timeout })
    }
}

/// A `goto` target.
#[derive(Debug, Clone, PartialEq)]
pub enum Goto {
    /// Trigger a node by name.
    Node(String),
    /// Dynamic fan-out packet.
    Send(Send),
}

impl From<&str> for Goto {
    fn from(s: &str) -> Self {
        Goto::Node(s.to_string())
    }
}
impl From<String> for Goto {
    fn from(s: String) -> Self {
        Goto::Node(s)
    }
}
impl From<Send> for Goto {
    fn from(s: Send) -> Self {
        Goto::Send(s)
    }
}

/// Resume payload of a [`Command`].
#[derive(Debug, Clone, PartialEq)]
pub enum Resume {
    /// Answer for the (single) pending interrupt.
    Value(Value),
    /// Answers keyed by interrupt id (32-hex xxh3 digests).
    ByInterruptId(BTreeMap<String, Value>),
}

/// State update carried by a [`Command`].
#[derive(Debug, Clone, PartialEq)]
pub enum Update {
    /// Key/value map.
    Map(Map<String, Value>),
    /// Ordered key/value pairs.
    Pairs(Vec<(String, Value)>),
    /// A bare value for single-root state.
    Root(Value),
}

impl From<Value> for Update {
    fn from(v: Value) -> Self {
        match v {
            Value::Object(m) => Update::Map(m),
            other => Update::Root(other),
        }
    }
}

impl Update {
    /// Flatten into `(key, value)` pairs (`Root` uses the `__root__` key).
    pub fn into_pairs(self) -> Vec<(String, Value)> {
        match self {
            Update::Map(m) => m.into_iter().collect(),
            Update::Pairs(p) => p,
            Update::Root(v) => vec![(consts::ROOT.to_string(), v)],
        }
    }
}

/// Combined state update + control flow.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Command {
    /// Target graph: `None` = current, `Some(Command::PARENT)` = the enclosing graph.
    pub graph: Option<String>,
    /// State update.
    pub update: Option<Update>,
    /// Resume payload.
    pub resume: Option<Resume>,
    /// Nodes / sends to schedule in addition to static edges.
    pub goto: Vec<Goto>,
}

impl Command {
    /// Value of `graph` meaning "the parent graph".
    pub const PARENT: &'static str = "__parent__";
    /// Empty command.
    pub fn new() -> Self {
        Self::default()
    }
    /// Set the state update (object -> map, anything else -> root value).
    pub fn update(mut self, v: impl Into<Value>) -> Self {
        self.update = Some(Update::from(v.into()));
        self
    }
    /// Add a `goto` target.
    pub fn goto(mut self, g: impl Into<Goto>) -> Self {
        self.goto.push(g.into());
        self
    }
    /// Set a single resume value.
    pub fn resume(mut self, v: impl Into<Value>) -> Self {
        self.resume = Some(Resume::Value(v.into()));
        self
    }
    /// Set resume values by interrupt id.
    pub fn resume_map(mut self, m: BTreeMap<String, Value>) -> Self {
        self.resume = Some(Resume::ByInterruptId(m));
        self
    }
    /// Target the parent graph.
    pub fn parent(mut self) -> Self {
        self.graph = Some(Self::PARENT.to_string());
        self
    }
}

/// A pending human-in-the-loop question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Interrupt {
    /// Payload shown to the human.
    pub value: Value,
    /// Stable id (xxh3-128 hex of the task namespace, plus `|n` for later interrupts).
    pub id: String,
}

impl Interrupt {
    /// Create an interrupt.
    pub fn new(value: Value, id: String) -> Self {
        Interrupt { value, id }
    }
}

/// `Overwrite(value)` wrapper for reducer channels: serialises as `{"__overwrite__": v}`.
#[derive(Debug, Clone, PartialEq)]
pub struct Overwrite(pub Value);

impl Overwrite {
    /// JSON form.
    pub fn to_value(&self) -> Value {
        serde_json::json!({"__overwrite__": self.0})
    }
    /// Detect any of the supported overwrite forms and return the inner value.
    pub fn detect(v: &Value) -> Option<Value> {
        let o = v.as_object()?;
        if o.len() == 1 {
            if let Some(x) = o.get("__overwrite__") {
                return Some(x.clone());
            }
        }
        if o.len() == 2 && o.get("type").and_then(Value::as_str) == Some("__overwrite__") {
            return o.get("value").cloned();
        }
        None
    }
}

/// Which errors a [`RetryPolicy`] retries.
#[derive(Clone, Default)]
pub enum RetryOn {
    /// Retry transient errors and node timeouts (the default predicate retries a `NodeTimeoutError`).
    #[default]
    Default,
    /// Retry every non-bubble error.
    Always,
    /// Never retry.
    Never,
    /// Retry errors of these kinds.
    Kinds(Vec<ErrorKind>),
    /// Custom predicate.
    Predicate(Arc<dyn Fn(&NodeError) -> bool + std::marker::Send + Sync>),
}

/// Node retry configuration.
#[derive(Clone)]
pub struct RetryPolicy {
    /// Seconds before the first retry.
    pub initial_interval: f64,
    /// Multiplier applied per attempt.
    pub backoff_factor: f64,
    /// Upper bound on the delay in seconds.
    pub max_interval: f64,
    /// Total attempts including the first.
    pub max_attempts: u32,
    /// Add `U(0,1)` seconds to each delay.
    pub jitter: bool,
    /// Which errors to retry.
    pub retry_on: RetryOn,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy { initial_interval: 0.5, backoff_factor: 2.0, max_interval: 128.0, max_attempts: 3, jitter: true, retry_on: RetryOn::Default }
    }
}

impl RetryPolicy {
    /// Whether this policy retries `e`.
    pub fn matches(&self, e: &NodeError) -> bool {
        if e.is_bubble() {
            return false;
        }
        match &self.retry_on {
            RetryOn::Default => matches!(e.kind(), ErrorKind::Transient | ErrorKind::Timeout),
            RetryOn::Always => true,
            RetryOn::Never => false,
            RetryOn::Kinds(k) => k.contains(&e.kind()),
            RetryOn::Predicate(p) => p(e),
        }
    }
    /// Delay before retry number `attempts` (1-based), without jitter.
    pub fn interval(&self, attempts: u32) -> f64 {
        (self.initial_interval * self.backoff_factor.powi(attempts as i32 - 1)).min(self.max_interval)
    }
}

/// Cache key function type.
pub type KeyFunc = Arc<dyn Fn(&Value) -> Vec<u8> + std::marker::Send + Sync>;

/// Node-level result cache policy.
#[derive(Clone, Default)]
pub struct CachePolicy {
    /// Custom key function; default = JSON bytes of the node input.
    pub key_func: Option<KeyFunc>,
    /// Time-to-live in seconds.
    pub ttl: Option<u64>,
}

impl CachePolicy {
    /// Cache with the given ttl in seconds.
    pub fn ttl(seconds: u64) -> Self {
        CachePolicy { key_func: None, ttl: Some(seconds) }
    }
}

/// When checkpoints are persisted (`Durability = "sync" | "async" | "exit"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Durability {
    /// Persist every superstep and wait for it before the next one starts.
    Sync,
    /// Persist every superstep in the background while the next superstep runs; the writes are
    /// serialised and joined before the run returns.
    #[default]
    Async,
    /// Persist a single checkpoint when the run exits.
    Exit,
}

impl Durability {
    /// Every mode.
    pub const ALL: [Durability; 3] = [Durability::Sync, Durability::Async, Durability::Exit];
    /// Lowercase name (`"sync"`, `"async"`, `"exit"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Durability::Sync => "sync",
            Durability::Async => "async",
            Durability::Exit => "exit",
        }
    }
}

impl std::fmt::Display for Durability {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for Durability {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Durability::ALL.into_iter().find(|d| d.as_str() == s).ok_or_else(|| format!("unknown durability '{s}' (expected one of: sync, async, exit)"))
    }
}

/// Stream modes. The serde / `as_str` names match the names Python clients use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StreamMode {
    /// Full state after each superstep.
    Values,
    /// Per-task updates.
    Updates,
    /// Checkpoint snapshots.
    Checkpoints,
    /// Task start / finish events.
    Tasks,
    /// Debug wrapper of checkpoints + tasks.
    Debug,
    /// LLM message chunks.
    Messages,
    /// Custom payloads from `StreamWriter`.
    Custom,
    /// Tool-call lifecycle events (`tool-started`, `tool-output-delta`, `tool-finished`, `tool-error`).
    Tools,
}

impl StreamMode {
    /// Every mode, in Python's declaration order.
    pub const ALL: [StreamMode; 8] = [
        StreamMode::Values,
        StreamMode::Updates,
        StreamMode::Checkpoints,
        StreamMode::Tasks,
        StreamMode::Debug,
        StreamMode::Messages,
        StreamMode::Custom,
        StreamMode::Tools,
    ];
    /// Lowercase name.
    pub fn as_str(&self) -> &'static str {
        match self {
            StreamMode::Values => "values",
            StreamMode::Updates => "updates",
            StreamMode::Checkpoints => "checkpoints",
            StreamMode::Tasks => "tasks",
            StreamMode::Debug => "debug",
            StreamMode::Messages => "messages",
            StreamMode::Custom => "custom",
            StreamMode::Tools => "tools",
        }
    }
}

impl std::fmt::Display for StreamMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for StreamMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        StreamMode::ALL
            .into_iter()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| format!("unknown stream mode '{s}' (expected one of: values, updates, checkpoints, tasks, debug, messages, custom, tools)"))
    }
}

/// Which signals refresh a [`TimeoutPolicy`]'s idle timeout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RefreshOn {
    /// Standard progress signals (writes, stream events, custom writes, child tasks, messages, tool
    /// events) and explicit heartbeats.
    #[default]
    Auto,
    /// Only explicit `ctx.heartbeat()` / `Runtime::heartbeat` calls.
    Heartbeat,
}

/// Per-attempt node timeouts.
///
/// Seconds are `f64`, as in Python. A bare `Duration` / number converts into a hard `run_timeout`.
/// Timeouts are cooperative: the attempt future is dropped at its next await point.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct TimeoutPolicy {
    /// Hard wall-clock cap (seconds) for one attempt. Never refreshed by progress or heartbeats.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_timeout: Option<f64>,
    /// Maximum time (seconds) one attempt may go without observable progress.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_timeout: Option<f64>,
    /// Which signals refresh `idle_timeout`.
    #[serde(default)]
    pub refresh_on: RefreshOn,
}

impl TimeoutPolicy {
    /// Policy with only a hard run timeout.
    pub fn run(d: std::time::Duration) -> Self {
        TimeoutPolicy { run_timeout: Some(d.as_secs_f64()), ..Default::default() }
    }
    /// Policy with only an idle timeout.
    pub fn idle(d: std::time::Duration) -> Self {
        TimeoutPolicy { idle_timeout: Some(d.as_secs_f64()), ..Default::default() }
    }
    /// Set the hard run timeout.
    pub fn with_run_timeout(mut self, d: std::time::Duration) -> Self {
        self.run_timeout = Some(d.as_secs_f64());
        self
    }
    /// Set the idle timeout.
    pub fn with_idle_timeout(mut self, d: std::time::Duration) -> Self {
        self.idle_timeout = Some(d.as_secs_f64());
        self
    }
    /// Choose which signals refresh the idle timeout.
    pub fn with_refresh_on(mut self, r: RefreshOn) -> Self {
        self.refresh_on = r;
        self
    }
    /// Validate like `TimeoutPolicy.coerce`: every set timeout must be finite and greater than 0;
    /// a policy with neither timeout normalises to `None`.
    pub fn coerce(self) -> Result<Option<TimeoutPolicy>, GraphError> {
        for (field, v) in [("run_timeout", self.run_timeout), ("idle_timeout", self.idle_timeout)] {
            if let Some(v) = v {
                if !v.is_finite() || v <= 0.0 {
                    return Err(GraphError::Validation(format!("{field} must be greater than 0")));
                }
            }
        }
        Ok((self.run_timeout.is_some() || self.idle_timeout.is_some()).then_some(self))
    }
}

impl From<std::time::Duration> for TimeoutPolicy {
    fn from(d: std::time::Duration) -> Self {
        TimeoutPolicy::run(d)
    }
}

impl From<f64> for TimeoutPolicy {
    /// A number of seconds is a hard run timeout (validated by [`TimeoutPolicy::coerce`]).
    fn from(secs: f64) -> Self {
        TimeoutPolicy { run_timeout: Some(secs), ..Default::default() }
    }
}

/// A node selection for static breakpoints.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Nodes {
    /// No nodes.
    #[default]
    None,
    /// Every (non-hidden) node.
    All,
    /// Specific nodes.
    List(Vec<String>),
}

impl Nodes {
    /// Build a list selection.
    pub fn list<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Nodes::List(names.into_iter().map(Into::into).collect())
    }
    /// True when nothing is selected.
    pub fn is_empty(&self) -> bool {
        matches!(self, Nodes::None) || matches!(self, Nodes::List(l) if l.is_empty())
    }
}

/// Channel selection: one channel (value is returned bare) or several (object).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Keys {
    /// A single channel.
    One(String),
    /// Several channels.
    Many(Vec<String>),
}

impl Keys {
    /// Iterate the channel names.
    pub fn names(&self) -> Vec<&str> {
        match self {
            Keys::One(s) => vec![s.as_str()],
            Keys::Many(v) => v.iter().map(String::as_str).collect(),
        }
    }
}

/// Run configuration (`RunnableConfig` + `configurable`).
#[derive(Debug, Clone, Default)]
pub struct RunConfig {
    /// Thread id (required with a checkpointer).
    pub thread_id: Option<String>,
    /// Checkpoint namespace (`""` at the root).
    pub checkpoint_ns: String,
    /// Address a specific checkpoint (time travel / fork).
    pub checkpoint_id: Option<String>,
    /// Ancestor namespace -> checkpoint id.
    pub checkpoint_map: BTreeMap<String, String>,
    /// Maximum supersteps per invocation (0 = default 25).
    pub recursion_limit: u32,
    /// Tags.
    pub tags: Vec<String>,
    /// Run metadata (scalar entries are copied into checkpoint metadata).
    pub metadata: Map<String, Value>,
    /// Run id.
    pub run_id: Option<String>,
    /// Free-form configurable values.
    pub configurable: Map<String, Value>,
    /// Run-scoped context (`context=` of `invoke` / `stream`), available to nodes through
    /// [`crate::Runtime::context`]. Inherited by subgraphs.
    pub context: Option<Value>,
    /// Strict resume mode: a resume that does not match the pending interrupts is refused with
    /// [`GraphError::UnknownInterrupt`] before anything is written. Also enabled by
    /// `configurable["__pregel_strict_resume"] = true`.
    pub strict_resume: bool,
}

impl RunConfig {
    /// Default recursion limit.
    pub const DEFAULT_RECURSION_LIMIT: u32 = 25;
    /// Empty config.
    pub fn new() -> Self {
        Self::default()
    }
    /// Config for a thread.
    pub fn thread(thread_id: impl Into<String>) -> Self {
        RunConfig { thread_id: Some(thread_id.into()), ..Default::default() }
    }
    /// Address a checkpoint.
    pub fn with_checkpoint_id(mut self, id: impl Into<String>) -> Self {
        self.checkpoint_id = Some(id.into());
        self
    }
    /// Set the checkpoint namespace.
    pub fn with_checkpoint_ns(mut self, ns: impl Into<String>) -> Self {
        self.checkpoint_ns = ns.into();
        self
    }
    /// Set the recursion limit.
    pub fn with_recursion_limit(mut self, n: u32) -> Self {
        self.recursion_limit = n;
        self
    }
    /// Add a tag.
    pub fn with_tag(mut self, t: impl Into<String>) -> Self {
        self.tags.push(t.into());
        self
    }
    /// Add a metadata entry.
    pub fn with_metadata(mut self, k: impl Into<String>, v: impl Into<Value>) -> Self {
        self.metadata.insert(k.into(), v.into());
        self
    }
    /// Add a configurable entry.
    pub fn with_configurable(mut self, k: impl Into<String>, v: impl Into<Value>) -> Self {
        self.configurable.insert(k.into(), v.into());
        self
    }
    /// Set the run context (`context=` argument of `invoke` / `stream`).
    pub fn with_context(mut self, ctx: impl Serialize) -> Self {
        self.context = serde_json::to_value(ctx).ok();
        self
    }
    /// Enable or disable strict resume mode.
    pub fn with_strict_resume(mut self, strict: bool) -> Self {
        self.strict_resume = strict;
        self
    }
    /// Whether strict resume is requested (flag or `configurable["__pregel_strict_resume"]`).
    pub fn is_strict_resume(&self) -> bool {
        self.strict_resume || self.configurable.get(consts::CONFIG_KEY_STRICT_RESUME).and_then(Value::as_bool).unwrap_or(false)
    }
    /// Effective recursion limit.
    pub fn limit(&self) -> u32 {
        if self.recursion_limit == 0 { Self::DEFAULT_RECURSION_LIMIT } else { self.recursion_limit }
    }
    /// The checkpoint address of this config.
    pub fn checkpoint_config(&self) -> Result<crate::checkpoint::CheckpointConfig, GraphError> {
        let thread_id = self.thread_id.clone().ok_or_else(|| {
            GraphError::Config(
                "Checkpointer requires one or more of the following 'configurable' keys: thread_id, checkpoint_ns, checkpoint_id".into(),
            )
        })?;
        Ok(crate::checkpoint::CheckpointConfig { thread_id, checkpoint_ns: self.checkpoint_ns.clone(), checkpoint_id: self.checkpoint_id.clone() })
    }
}

/// Input of a run.
#[derive(Debug, Clone)]
pub enum GraphInput {
    /// A fresh input value.
    Value(Value),
    /// A command (resume / update / goto).
    Command(Command),
    /// No input: continue from the latest (or addressed) checkpoint.
    Resume,
}

impl From<Value> for GraphInput {
    fn from(v: Value) -> Self {
        GraphInput::Value(v)
    }
}
impl From<Command> for GraphInput {
    fn from(c: Command) -> Self {
        GraphInput::Command(c)
    }
}
impl From<()> for GraphInput {
    fn from(_: ()) -> Self {
        GraphInput::Resume
    }
}

/// Result of `invoke`.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphOutput {
    /// Final value of the output channels.
    pub value: Value,
    /// Interrupts raised by the run (empty when it completed).
    pub interrupts: Vec<Interrupt>,
}

impl GraphOutput {
    /// Python-style shape: the value with an `__interrupt__` entry when interrupted.
    pub fn into_python_shape(self) -> Value {
        if self.interrupts.is_empty() {
            return self.value;
        }
        let mut m = match self.value {
            Value::Object(m) => m,
            Value::Null => Map::new(),
            other => {
                let mut m = Map::new();
                m.insert(consts::ROOT.into(), other);
                m
            }
        };
        m.insert(consts::INTERRUPT.into(), serde_json::to_value(&self.interrupts).unwrap_or_default());
        Value::Object(m)
    }
}

/// A routing destination.
#[derive(Debug, Clone, PartialEq)]
pub enum Dest {
    /// Node name (or a path-map label).
    Node(String),
    /// Dynamic fan-out.
    Send(Send),
}

/// What a conditional-edge router returns.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Route(pub Vec<Dest>);

impl From<&str> for Route {
    fn from(s: &str) -> Self {
        Route(vec![Dest::Node(s.to_string())])
    }
}
impl From<String> for Route {
    fn from(s: String) -> Self {
        Route(vec![Dest::Node(s)])
    }
}
impl From<Vec<String>> for Route {
    fn from(v: Vec<String>) -> Self {
        Route(v.into_iter().map(Dest::Node).collect())
    }
}
impl From<Vec<&str>> for Route {
    fn from(v: Vec<&str>) -> Self {
        Route(v.into_iter().map(|s| Dest::Node(s.to_string())).collect())
    }
}
impl From<Send> for Route {
    fn from(s: Send) -> Self {
        Route(vec![Dest::Send(s)])
    }
}
impl From<Vec<Send>> for Route {
    fn from(v: Vec<Send>) -> Self {
        Route(v.into_iter().map(Dest::Send).collect())
    }
}
impl From<Vec<Dest>> for Route {
    fn from(v: Vec<Dest>) -> Self {
        Route(v)
    }
}

/// What a node returns.
#[derive(Debug, Clone, Default)]
pub enum NodeOutput {
    /// No update.
    #[default]
    None,
    /// State update (object for dict state, any value for single-root state).
    Update(Value),
    /// A command.
    Command(Command),
    /// A dynamic fan-out packet.
    Send(Send),
    /// Several outputs, applied in order.
    List(Vec<NodeOutput>),
    /// Functional API result: `(return value, saved value)`.
    Entry(Value, Value),
}

impl From<Value> for NodeOutput {
    fn from(v: Value) -> Self {
        if v.is_null() { NodeOutput::None } else { NodeOutput::Update(v) }
    }
}
impl From<Command> for NodeOutput {
    fn from(c: Command) -> Self {
        NodeOutput::Command(c)
    }
}
impl From<Send> for NodeOutput {
    fn from(s: Send) -> Self {
        NodeOutput::Send(s)
    }
}
impl From<()> for NodeOutput {
    fn from(_: ()) -> Self {
        NodeOutput::None
    }
}
impl From<Vec<Send>> for NodeOutput {
    fn from(v: Vec<Send>) -> Self {
        NodeOutput::List(v.into_iter().map(NodeOutput::Send).collect())
    }
}

/// True when `s` looks like an xxh3-128 hex digest (resume-map key).
pub fn is_xxh3_hexdigest(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
