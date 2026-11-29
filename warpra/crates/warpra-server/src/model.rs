//! Wire objects (spec 3) and request bodies (spec 4-9) as serde structs.
//!
//! Response objects serialise every "always present" key, even when null. Request bodies treat `null`
//! and absent alike (`#[serde(default)]` + `Option`) and ignore unknown fields.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::util::fmt_ts;

/// Serialise a timestamp in the wire format of spec 2.1.
pub fn ser_ts<S: Serializer>(t: &DateTime<Utc>, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(&fmt_ts(t))
}

/// Serialise an optional timestamp (`null` when absent).
pub fn ser_opt_ts<S: Serializer>(t: &Option<DateTime<Utc>>, s: S) -> Result<S::Ok, S::Error> {
    match t {
        Some(t) => s.serialize_str(&fmt_ts(t)),
        None => s.serialize_none(),
    }
}

/// Deserialise "field absent" as `None`, `null` as `Some(None)` and a value as `Some(Some(v))`
/// (for PATCH fields where an explicit null clears the stored value). Use with
/// `#[serde(default, deserialize_with = "double_option")]`.
pub fn double_option<'de, T: Deserialize<'de>, D: Deserializer<'de>>(d: D) -> Result<Option<Option<T>>, D::Error> {
    Option::<T>::deserialize(d).map(Some)
}

// ------------------------------------------------------------------------------------------------
// Enums
// ------------------------------------------------------------------------------------------------

/// Thread status (spec 7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ThreadStatus {
    /// No active run, no pending tasks.
    #[default]
    Idle,
    /// A run is running or a pending run is due.
    Busy,
    /// The latest checkpoint has pending tasks (interrupts, breakpoints, cancelled run).
    Interrupted,
    /// The last finished run failed.
    Error,
}

impl ThreadStatus {
    /// Wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            ThreadStatus::Idle => "idle",
            ThreadStatus::Busy => "busy",
            ThreadStatus::Interrupted => "interrupted",
            ThreadStatus::Error => "error",
        }
    }
    /// Parse a wire name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "idle" => Some(ThreadStatus::Idle),
            "busy" => Some(ThreadStatus::Busy),
            "interrupted" => Some(ThreadStatus::Interrupted),
            "error" => Some(ThreadStatus::Error),
            _ => None,
        }
    }
    /// Status rule of spec 7.3 from its inputs (in priority order).
    pub fn derive(busy: bool, errored: bool, has_next: bool) -> Self {
        if busy {
            ThreadStatus::Busy
        } else if errored {
            ThreadStatus::Error
        } else if has_next {
            ThreadStatus::Interrupted
        } else {
            ThreadStatus::Idle
        }
    }
}

/// Run status (spec 3.7 / 7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunStatus {
    /// Waiting to be claimed.
    Pending,
    /// Claimed by a worker.
    Running,
    /// Failed.
    Error,
    /// Finished.
    Success,
    /// Exceeded the background job timeout.
    Timeout,
    /// Stopped on interrupts or cancelled.
    Interrupted,
}

impl RunStatus {
    /// Wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            RunStatus::Pending => "pending",
            RunStatus::Running => "running",
            RunStatus::Error => "error",
            RunStatus::Success => "success",
            RunStatus::Timeout => "timeout",
            RunStatus::Interrupted => "interrupted",
        }
    }
    /// Parse a wire name.
    pub fn parse(s: &str) -> Option<Self> {
        serde_json::from_value(Value::String(s.to_string())).ok()
    }
    /// `success | error | timeout | interrupted`.
    pub fn is_terminal(self) -> bool {
        !matches!(self, RunStatus::Pending | RunStatus::Running)
    }
}

/// Multitask strategy (spec 7.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum MultitaskStrategy {
    /// 409 when the thread has active runs.
    Reject,
    /// Cancel active runs (interrupt).
    Interrupt,
    /// Cancel active runs and delete their checkpoints.
    Rollback,
    /// Queue behind active runs (default).
    #[default]
    Enqueue,
}

impl MultitaskStrategy {
    /// Wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            MultitaskStrategy::Reject => "reject",
            MultitaskStrategy::Interrupt => "interrupt",
            MultitaskStrategy::Rollback => "rollback",
            MultitaskStrategy::Enqueue => "enqueue",
        }
    }
}

/// `if_exists` of create routes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum IfExists {
    /// 409 on duplicates (default).
    #[default]
    Raise,
    /// Return the existing object unchanged.
    DoNothing,
}

/// `sort_order`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SortOrder {
    /// Ascending.
    Asc,
    /// Descending (default).
    #[default]
    Desc,
}

/// Thread TTL / prune strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TtlStrategy {
    /// Delete the thread.
    #[default]
    Delete,
    /// Keep only the latest checkpoint.
    KeepLatest,
}

impl TtlStrategy {
    /// Wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            TtlStrategy::Delete => "delete",
            TtlStrategy::KeepLatest => "keep_latest",
        }
    }
    /// Parse a wire name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "delete" => Some(TtlStrategy::Delete),
            "keep_latest" => Some(TtlStrategy::KeepLatest),
            _ => None,
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Response objects
// ------------------------------------------------------------------------------------------------

/// Assistant (spec 3.2).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Assistant {
    /// Id.
    pub assistant_id: Uuid,
    /// Graph registry key.
    pub graph_id: String,
    /// Config (`{}` when empty).
    pub config: Value,
    /// Context (`{}` when empty).
    pub context: Value,
    /// Creation time of the active version.
    #[serde(serialize_with = "ser_ts")]
    pub created_at: DateTime<Utc>,
    /// Metadata.
    pub metadata: Value,
    /// Active version.
    pub version: i32,
    /// Name.
    pub name: String,
    /// Description.
    pub description: Option<String>,
    /// Last change.
    #[serde(serialize_with = "ser_ts")]
    pub updated_at: DateTime<Utc>,
}

/// AssistantVersion (spec 3.2; no `updated_at`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AssistantVersion {
    /// Id.
    pub assistant_id: Uuid,
    /// Graph registry key.
    pub graph_id: String,
    /// Config.
    pub config: Value,
    /// Context.
    pub context: Value,
    /// When this version was created.
    #[serde(serialize_with = "ser_ts")]
    pub created_at: DateTime<Utc>,
    /// Metadata.
    pub metadata: Value,
    /// Version number.
    pub version: i32,
    /// Name.
    pub name: String,
    /// Description.
    pub description: Option<String>,
}

/// Checkpoint address, response form (spec 3.5): all four keys always present.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CheckpointAddr {
    /// Thread id.
    pub thread_id: String,
    /// Namespace (`""` at the root).
    pub checkpoint_ns: String,
    /// Checkpoint id (`null` for an empty thread).
    pub checkpoint_id: Option<String>,
    /// Ancestor namespace -> checkpoint id (`{}` at the root).
    pub checkpoint_map: Option<Map<String, Value>>,
}

/// Checkpoint address, request form (spec 3.5): every key optional.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct CheckpointIn {
    /// Must equal the path thread when present.
    #[serde(default)]
    pub thread_id: Option<String>,
    /// Namespace (default root).
    #[serde(default)]
    pub checkpoint_ns: Option<String>,
    /// Checkpoint id (default latest).
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    /// Ancestor map.
    #[serde(default)]
    pub checkpoint_map: Option<Map<String, Value>>,
}

/// ThreadTask (spec 3.6): all keys always present.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThreadTask {
    /// Task id.
    pub id: String,
    /// Node name.
    pub name: String,
    /// `"{type}: {message}"` of a recorded error.
    pub error: Option<String>,
    /// Interrupts raised by the task.
    pub interrupts: Vec<Value>,
    /// Subgraph checkpoint address.
    pub checkpoint: Option<CheckpointAddr>,
    /// Subgraph state (`subgraphs=true`).
    pub state: Option<Box<ThreadState>>,
    /// Task result writes.
    pub result: Option<Value>,
}

/// ThreadState (spec 3.6): all keys always present.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThreadState {
    /// State values (wire-converted).
    pub values: Value,
    /// Nodes still to run.
    pub next: Vec<String>,
    /// Address of this checkpoint.
    pub checkpoint: CheckpointAddr,
    /// Checkpoint metadata (`{}` for an empty thread).
    pub metadata: Value,
    /// Checkpoint timestamp.
    pub created_at: Option<String>,
    /// Parent address.
    pub parent_checkpoint: Option<CheckpointAddr>,
    /// Planned tasks.
    pub tasks: Vec<ThreadTask>,
    /// Pending interrupts.
    pub interrupts: Vec<Value>,
}

/// Thread TTL as returned with `include=ttl`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThreadTtlOut {
    /// Strategy.
    pub strategy: TtlStrategy,
    /// Minutes.
    pub ttl: f64,
    /// Expiry.
    #[serde(serialize_with = "ser_opt_ts")]
    pub expires_at: Option<DateTime<Utc>>,
}

/// Thread (spec 3.3).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Thread {
    /// Id.
    pub thread_id: Uuid,
    /// Creation time.
    #[serde(serialize_with = "ser_ts")]
    pub created_at: DateTime<Utc>,
    /// Last change.
    #[serde(serialize_with = "ser_ts")]
    pub updated_at: DateTime<Utc>,
    /// Last root checkpoint write.
    #[serde(serialize_with = "ser_ts")]
    pub state_updated_at: DateTime<Utc>,
    /// Metadata.
    pub metadata: Value,
    /// Derived status.
    pub status: ThreadStatus,
    /// Latest root values (`null` before the first checkpoint).
    pub values: Value,
    /// Pending interrupts by task id.
    pub interrupts: Value,
    /// Config of the last run (`include=config` / `select`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config: Option<Value>,
    /// Context of the last run (`include=context` / `select`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<Value>,
    /// Last failed run error (`include=error`); `Some(Value::Null)` when none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<Value>,
    /// TTL (`include=ttl`); `Some(Value::Null)` when none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ttl: Option<Value>,
    /// `extract` results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extracted: Option<Map<String, Value>>,
}

/// Run (spec 3.7).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Run {
    /// Id (UUIDv7).
    pub run_id: Uuid,
    /// Thread (temporary for stateless runs).
    pub thread_id: Uuid,
    /// Resolved assistant id.
    pub assistant_id: Uuid,
    /// Creation time.
    #[serde(serialize_with = "ser_ts")]
    pub created_at: DateTime<Utc>,
    /// Last transition.
    #[serde(serialize_with = "ser_ts")]
    pub updated_at: DateTime<Utc>,
    /// Status.
    pub status: RunStatus,
    /// Request metadata.
    pub metadata: Value,
    /// Effective strategy.
    pub multitask_strategy: MultitaskStrategy,
    /// Why the run was cancelled.
    pub cancel_reason: Option<String>,
    /// Stored request (spec 3.7 `kwargs`).
    pub kwargs: Value,
}

/// Cron (spec 3.8).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Cron {
    /// Id.
    pub cron_id: Uuid,
    /// Resolved assistant id.
    pub assistant_id: Uuid,
    /// Thread (null = stateless cron).
    pub thread_id: Option<Uuid>,
    /// `delete | keep` for stateless crons.
    pub on_run_completed: Option<String>,
    /// Last instant.
    #[serde(serialize_with = "ser_opt_ts")]
    pub end_time: Option<DateTime<Utc>>,
    /// Schedule (spec 9.1).
    pub schedule: String,
    /// IANA timezone (null = UTC).
    pub timezone: Option<String>,
    /// Creation time.
    #[serde(serialize_with = "ser_ts")]
    pub created_at: DateTime<Utc>,
    /// Last change.
    #[serde(serialize_with = "ser_ts")]
    pub updated_at: DateTime<Utc>,
    /// Stored run body.
    pub payload: Value,
    /// Creator principal.
    pub user_id: Option<String>,
    /// Next fire.
    #[serde(serialize_with = "ser_opt_ts")]
    pub next_run_date: Option<DateTime<Utc>>,
    /// Metadata.
    pub metadata: Value,
    /// Enabled flag.
    pub enabled: bool,
}

/// GraphSchema (spec 4.6): the six keys are always present.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GraphSchemaOut {
    /// Graph id.
    pub graph_id: String,
    /// Input JSON Schema.
    pub input_schema: Option<Value>,
    /// Output JSON Schema.
    pub output_schema: Option<Value>,
    /// State JSON Schema.
    pub state_schema: Option<Value>,
    /// Config JSON Schema.
    pub config_schema: Option<Value>,
    /// Context JSON Schema.
    pub context_schema: Option<Value>,
}

/// Store item (spec 3.9); `score` is only serialised for semantic searches.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StoreItem {
    /// Namespace.
    pub namespace: Vec<String>,
    /// Key.
    pub key: String,
    /// Value.
    pub value: Value,
    /// Creation time.
    #[serde(serialize_with = "ser_ts")]
    pub created_at: DateTime<Utc>,
    /// Last update.
    #[serde(serialize_with = "ser_ts")]
    pub updated_at: DateTime<Utc>,
    /// Similarity (semantic queries only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

// ------------------------------------------------------------------------------------------------
// Request bodies: assistants (spec 4)
// ------------------------------------------------------------------------------------------------

/// Config (spec 3.1), request form.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConfigIn {
    /// Tags.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<Vec<String>>,
    /// Recursion limit (>= 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recursion_limit: Option<u32>,
    /// Configurable values (deny-list applies).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub configurable: Option<Map<String, Value>>,
    /// Run metadata (RemoteGraph).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

/// `POST /assistants` (spec 4.4).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AssistantCreate {
    /// Registered graph.
    pub graph_id: Option<String>,
    /// Id (random v4 when absent).
    #[serde(default)]
    pub assistant_id: Option<String>,
    /// Config.
    #[serde(default)]
    pub config: Option<ConfigIn>,
    /// Context.
    #[serde(default)]
    pub context: Option<Map<String, Value>>,
    /// Metadata.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Duplicate handling.
    #[serde(default)]
    pub if_exists: Option<IfExists>,
    /// Name (default `"Untitled"`).
    #[serde(default)]
    pub name: Option<String>,
    /// Description.
    #[serde(default)]
    pub description: Option<String>,
}

/// `PATCH /assistants/{id}`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AssistantUpdate {
    /// New graph.
    #[serde(default)]
    pub graph_id: Option<String>,
    /// Replaces the config.
    #[serde(default)]
    pub config: Option<ConfigIn>,
    /// Replaces the context.
    #[serde(default)]
    pub context: Option<Map<String, Value>>,
    /// Merged into the metadata.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// New name.
    #[serde(default)]
    pub name: Option<String>,
    /// New description.
    #[serde(default)]
    pub description: Option<String>,
}

/// `POST /assistants/search` and `/count`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AssistantSearch {
    /// Containment filter.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Graph filter.
    #[serde(default)]
    pub graph_id: Option<String>,
    /// Case-insensitive substring.
    #[serde(default)]
    pub name: Option<String>,
    /// Page size (default 10).
    #[serde(default)]
    pub limit: Option<i64>,
    /// Offset.
    #[serde(default)]
    pub offset: Option<i64>,
    /// Sort field.
    #[serde(default)]
    pub sort_by: Option<String>,
    /// Sort direction.
    #[serde(default)]
    pub sort_order: Option<SortOrder>,
    /// Projection.
    #[serde(default)]
    pub select: Option<Vec<String>>,
}

/// `POST /assistants/{id}/versions`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AssistantVersionsBody {
    /// Containment filter.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Page size (default 10).
    #[serde(default)]
    pub limit: Option<i64>,
    /// Offset.
    #[serde(default)]
    pub offset: Option<i64>,
}

/// `POST /assistants/{id}/latest`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct AssistantLatestBody {
    /// Version to activate.
    pub version: Option<i32>,
}

// ------------------------------------------------------------------------------------------------
// Request bodies: threads (spec 5)
// ------------------------------------------------------------------------------------------------

/// Thread TTL in requests: minutes, or `{ttl, strategy}`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum TtlIn {
    /// Minutes (strategy `delete`).
    Minutes(f64),
    /// Full form.
    Full {
        /// Minutes.
        ttl: f64,
        /// Strategy (default `delete`).
        #[serde(default)]
        strategy: Option<TtlStrategy>,
    },
}

impl TtlIn {
    /// `(strategy, minutes)`.
    pub fn parts(&self) -> (TtlStrategy, f64) {
        match self {
            TtlIn::Minutes(m) => (TtlStrategy::Delete, *m),
            TtlIn::Full { ttl, strategy } => (strategy.unwrap_or_default(), *ttl),
        }
    }
}

/// One `supersteps[].updates[]` entry.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct SuperstepUpdate {
    /// Values.
    #[serde(default)]
    pub values: Option<Value>,
    /// Unsupported (422 when non-null).
    #[serde(default)]
    pub command: Option<Value>,
    /// Node the update is attributed to.
    #[serde(default)]
    pub as_node: Option<String>,
}

/// One `supersteps[]` entry.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Superstep {
    /// Updates of the step.
    #[serde(default)]
    pub updates: Vec<SuperstepUpdate>,
}

/// `POST /threads` (spec 5.2).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ThreadCreate {
    /// Id (random v4 when absent).
    #[serde(default)]
    pub thread_id: Option<String>,
    /// Metadata.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Duplicate handling.
    #[serde(default)]
    pub if_exists: Option<IfExists>,
    /// Initial state.
    #[serde(default)]
    pub supersteps: Option<Vec<Superstep>>,
    /// TTL.
    #[serde(default)]
    pub ttl: Option<TtlIn>,
}

/// `PATCH /threads/{id}`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ThreadUpdate {
    /// Merged into the metadata.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Replaces the TTL.
    #[serde(default)]
    pub ttl: Option<TtlIn>,
}

/// `POST /threads/search` and `/count` (spec 5.4).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ThreadSearch {
    /// Containment filter on metadata.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Containment filter on the cached values.
    #[serde(default)]
    pub values: Option<Map<String, Value>>,
    /// Restrict to these ids.
    #[serde(default)]
    pub ids: Option<Vec<String>>,
    /// Status filter.
    #[serde(default)]
    pub status: Option<ThreadStatus>,
    /// Page size.
    #[serde(default)]
    pub limit: Option<i64>,
    /// Offset.
    #[serde(default)]
    pub offset: Option<i64>,
    /// Sort field.
    #[serde(default)]
    pub sort_by: Option<String>,
    /// Sort direction.
    #[serde(default)]
    pub sort_order: Option<SortOrder>,
    /// Projection.
    #[serde(default)]
    pub select: Option<Vec<String>>,
    /// `{alias: dot.path}`.
    #[serde(default)]
    pub extract: Option<Map<String, Value>>,
}

/// `POST /threads/prune`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ThreadPrune {
    /// Threads to prune.
    #[serde(default)]
    pub thread_ids: Vec<String>,
    /// Strategy (default `delete`).
    #[serde(default)]
    pub strategy: Option<TtlStrategy>,
}

/// `POST /threads/{id}/state/checkpoint`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StateCheckpointBody {
    /// Address.
    #[serde(default)]
    pub checkpoint: Option<CheckpointIn>,
    /// Include subgraph states.
    #[serde(default)]
    pub subgraphs: Option<bool>,
    /// Projection.
    #[serde(default)]
    pub select: Option<Vec<String>>,
}

/// `POST /threads/{id}/state`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StateUpdateBody {
    /// Values as returned by `as_node` (object, list or null).
    #[serde(default)]
    pub values: Option<Value>,
    /// Node the update is attributed to.
    #[serde(default)]
    pub as_node: Option<String>,
    /// Address shorthand.
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    /// Address (wins over `checkpoint_id`).
    #[serde(default)]
    pub checkpoint: Option<CheckpointIn>,
}

/// `before` of the history body: a checkpoint id or an address.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum BeforeIn {
    /// Checkpoint id.
    Id(String),
    /// Address.
    Checkpoint(CheckpointIn),
}

/// `POST /threads/{id}/history`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct HistoryBody {
    /// Page size (default 10).
    #[serde(default)]
    pub limit: Option<i64>,
    /// Strictly older than this checkpoint.
    #[serde(default)]
    pub before: Option<BeforeIn>,
    /// Checkpoint metadata filter.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Namespace selection.
    #[serde(default)]
    pub checkpoint: Option<CheckpointIn>,
    /// Projection of each state.
    #[serde(default)]
    pub select: Option<Vec<String>>,
}

// ------------------------------------------------------------------------------------------------
// Request bodies: store (spec 8)
// ------------------------------------------------------------------------------------------------

/// `index` of a store put: `false` or a list of paths.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum IndexIn {
    /// `false` disables embedding (`true` = store default).
    Flag(bool),
    /// Field paths to embed.
    Fields(Vec<String>),
}

/// `PUT /store/items`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StorePut {
    /// Namespace.
    #[serde(default)]
    pub namespace: Vec<String>,
    /// Key.
    #[serde(default)]
    pub key: Option<String>,
    /// Value (must be an object).
    #[serde(default)]
    pub value: Option<Value>,
    /// Index choice.
    #[serde(default)]
    pub index: Option<IndexIn>,
    /// TTL in minutes.
    #[serde(default)]
    pub ttl: Option<f64>,
}

/// `DELETE /store/items`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StoreDelete {
    /// Namespace.
    #[serde(default)]
    pub namespace: Vec<String>,
    /// Key.
    #[serde(default)]
    pub key: Option<String>,
}

/// `POST /store/items/search`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StoreSearch {
    /// Prefix (default `[]`).
    #[serde(default)]
    pub namespace_prefix: Option<Vec<String>>,
    /// Value filter.
    #[serde(default)]
    pub filter: Option<Map<String, Value>>,
    /// Page size (default 10).
    #[serde(default)]
    pub limit: Option<i64>,
    /// Offset.
    #[serde(default)]
    pub offset: Option<i64>,
    /// Semantic query.
    #[serde(default)]
    pub query: Option<String>,
    /// Refresh TTLs of returned items.
    #[serde(default)]
    pub refresh_ttl: Option<bool>,
}

/// `POST /store/namespaces`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct StoreNamespaces {
    /// Prefix labels (`"*"` wildcard).
    #[serde(default)]
    pub prefix: Option<Vec<String>>,
    /// Suffix labels.
    #[serde(default)]
    pub suffix: Option<Vec<String>>,
    /// Truncation depth.
    #[serde(default)]
    pub max_depth: Option<i64>,
    /// Page size (default 100).
    #[serde(default)]
    pub limit: Option<i64>,
    /// Offset.
    #[serde(default)]
    pub offset: Option<i64>,
}

// ------------------------------------------------------------------------------------------------
// Request bodies: runs and crons (spec 3.10 / 6.2 / 9.2) - parsed here, used by the run routes.
// ------------------------------------------------------------------------------------------------

/// Send packet (spec 3.10).
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
pub struct SendIn {
    /// Target node.
    pub node: String,
    /// Packet input.
    #[serde(default)]
    pub input: Value,
}

/// One `goto` target.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum GotoIn {
    /// Node name.
    Node(String),
    /// Send packet.
    Send(SendIn),
}

/// `goto`: one target or a list.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum GotoField {
    /// List (`[]` = no goto).
    Many(Vec<GotoIn>),
    /// Single target.
    One(GotoIn),
}

/// Command (spec 3.10).
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
pub struct CommandIn {
    /// Resume payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resume: Option<Value>,
    /// State update (object or `[[key, value]]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub update: Option<Value>,
    /// Navigation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goto: Option<GotoField>,
    /// Must be null.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<Value>,
}

/// `"*"` or a node list (`interrupt_before` / `interrupt_after`).
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum NodesIn {
    /// `"*"` (any other string is a single node name).
    All(String),
    /// Node names.
    List(Vec<String>),
}

/// `stream_mode`: one mode or a list.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
pub enum StreamModeIn {
    /// One mode.
    One(String),
    /// Several modes.
    Many(Vec<String>),
}

impl StreamModeIn {
    /// Modes in order, duplicates removed.
    pub fn modes(&self) -> Vec<String> {
        let raw: Vec<String> = match self {
            StreamModeIn::One(s) => vec![s.clone()],
            StreamModeIn::Many(v) => v.clone(),
        };
        let mut out: Vec<String> = Vec::new();
        for m in raw {
            if !out.contains(&m) {
                out.push(m);
            }
        }
        out
    }
}

/// RunCreate body (spec 6.2).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct RunCreate {
    /// Assistant id or graph id.
    #[serde(default)]
    pub assistant_id: Option<String>,
    /// Thread (only in `/runs/batch` elements).
    #[serde(default)]
    pub thread_id: Option<String>,
    /// Graph input.
    #[serde(default)]
    pub input: Option<Value>,
    /// Command.
    #[serde(default)]
    pub command: Option<CommandIn>,
    /// Run metadata.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Config.
    #[serde(default)]
    pub config: Option<ConfigIn>,
    /// Context.
    #[serde(default)]
    pub context: Option<Map<String, Value>>,
    /// Start checkpoint.
    #[serde(default)]
    pub checkpoint: Option<CheckpointIn>,
    /// Start checkpoint id.
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    /// Deprecated durability switch.
    #[serde(default)]
    pub checkpoint_during: Option<bool>,
    /// `sync | async | exit`.
    #[serde(default)]
    pub durability: Option<String>,
    /// Breakpoints.
    #[serde(default)]
    pub interrupt_before: Option<NodesIn>,
    /// Breakpoints.
    #[serde(default)]
    pub interrupt_after: Option<NodesIn>,
    /// Stream modes.
    #[serde(default)]
    pub stream_mode: Option<StreamModeIn>,
    /// Subgraph events.
    #[serde(default)]
    pub stream_subgraphs: Option<bool>,
    /// Resumable stream.
    #[serde(default)]
    pub stream_resumable: Option<bool>,
    /// LangSmith feedback keys (stored only).
    #[serde(default)]
    pub feedback_keys: Option<Vec<String>>,
    /// Webhook URL.
    #[serde(default)]
    pub webhook: Option<String>,
    /// Multitask strategy.
    #[serde(default)]
    pub multitask_strategy: Option<MultitaskStrategy>,
    /// `create | reject`.
    #[serde(default)]
    pub if_not_exists: Option<String>,
    /// `delete | keep` (stateless).
    #[serde(default)]
    pub on_completion: Option<String>,
    /// `cancel | continue`.
    #[serde(default)]
    pub on_disconnect: Option<String>,
    /// Delay.
    #[serde(default)]
    pub after_seconds: Option<f64>,
    /// Strict resume (P7).
    #[serde(default)]
    pub strict_resume: Option<bool>,
    /// Accepted and ignored.
    #[serde(default)]
    pub langsmith_tracer: Option<Value>,
}

/// Cron create body (spec 9.2).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct CronCreate {
    /// Schedule.
    #[serde(default)]
    pub schedule: Option<String>,
    /// Assistant id or graph id.
    #[serde(default)]
    pub assistant_id: Option<String>,
    /// Input.
    #[serde(default)]
    pub input: Option<Value>,
    /// Metadata of every fired run.
    #[serde(default)]
    pub metadata: Option<Map<String, Value>>,
    /// Config.
    #[serde(default)]
    pub config: Option<ConfigIn>,
    /// Context.
    #[serde(default)]
    pub context: Option<Map<String, Value>>,
    /// Deprecated durability switch.
    #[serde(default)]
    pub checkpoint_during: Option<bool>,
    /// Breakpoints.
    #[serde(default)]
    pub interrupt_before: Option<NodesIn>,
    /// Breakpoints.
    #[serde(default)]
    pub interrupt_after: Option<NodesIn>,
    /// Webhook.
    #[serde(default)]
    pub webhook: Option<String>,
    /// Multitask strategy of fires.
    #[serde(default)]
    pub multitask_strategy: Option<MultitaskStrategy>,
    /// Last instant.
    #[serde(default)]
    pub end_time: Option<String>,
    /// Enabled (default true).
    #[serde(default)]
    pub enabled: Option<bool>,
    /// IANA timezone.
    #[serde(default)]
    pub timezone: Option<String>,
    /// Stream modes.
    #[serde(default)]
    pub stream_mode: Option<StreamModeIn>,
    /// Subgraph events.
    #[serde(default)]
    pub stream_subgraphs: Option<bool>,
    /// Resumable stream.
    #[serde(default)]
    pub stream_resumable: Option<bool>,
    /// Durability.
    #[serde(default)]
    pub durability: Option<String>,
    /// `delete | keep` (stateless crons).
    #[serde(default)]
    pub on_run_completed: Option<String>,
}

/// One row of the paginated search helpers.
#[derive(Debug, Clone, PartialEq)]
pub struct Page<T> {
    /// Rows of this page.
    pub rows: Vec<T>,
    /// Total matching rows.
    pub total: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn enums_and_ttl() {
        assert_eq!(ThreadStatus::derive(true, true, true), ThreadStatus::Busy);
        assert_eq!(ThreadStatus::derive(false, true, true), ThreadStatus::Error);
        assert_eq!(ThreadStatus::derive(false, false, true), ThreadStatus::Interrupted);
        assert_eq!(ThreadStatus::derive(false, false, false), ThreadStatus::Idle);
        assert_eq!(RunStatus::parse("timeout"), Some(RunStatus::Timeout));
        assert!(RunStatus::Success.is_terminal() && !RunStatus::Pending.is_terminal());
        let t: TtlIn = serde_json::from_value(json!(30)).unwrap();
        assert_eq!(t.parts(), (TtlStrategy::Delete, 30.0));
        let t: TtlIn = serde_json::from_value(json!({"ttl": 5, "strategy": "keep_latest"})).unwrap();
        assert_eq!(t.parts(), (TtlStrategy::KeepLatest, 5.0));
    }

    #[test]
    fn null_equals_absent_and_unknown_ignored() {
        let a: ThreadCreate = serde_json::from_value(json!({"thread_id": null, "metadata": null, "zzz": 1})).unwrap();
        assert!(a.thread_id.is_none() && a.metadata.is_none());
        let b: BeforeIn = serde_json::from_value(json!({"checkpoint_id": "x"})).unwrap();
        assert!(matches!(b, BeforeIn::Checkpoint(c) if c.checkpoint_id.as_deref() == Some("x")));
        let c: CommandIn = serde_json::from_value(json!({"goto": ["a", {"node": "b", "input": 1}]})).unwrap();
        assert!(matches!(c.goto, Some(GotoField::Many(ref v)) if v.len() == 2));
        let s = StreamModeIn::Many(vec!["values".into(), "updates".into(), "values".into()]);
        assert_eq!(s.modes(), vec!["values", "updates"]);
        #[derive(Deserialize)]
        struct P {
            #[serde(default, deserialize_with = "double_option")]
            end_time: Option<Option<String>>,
        }
        let p: P = serde_json::from_value(json!({})).unwrap();
        assert_eq!(p.end_time, None);
        let p: P = serde_json::from_value(json!({"end_time": null})).unwrap();
        assert_eq!(p.end_time, Some(None));
    }
}
