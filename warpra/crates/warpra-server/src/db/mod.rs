//! Server metadata persistence (spec 12): the [`MetaStore`] trait, row types and the memory, SQLite
//! and Postgres implementations.
//!
//! Every backend creates all `nexura_lgs_*` tables (assistants, versions, threads, runs, run events,
//! crons) up front, recorded in the `nexura_lgs_migrations` ledger. This trait covers assistants and
//! threads (plus the run-derived thread status rule); run / event / cron queries belong to
//! [`crate::queue::RunStore`] and [`crate::cron::CronStore`], implemented next to these files by the
//! run builder (the backend structs expose their pools / maps as `pub(crate)` for that purpose).

pub mod memory;
mod memory_runs;
pub mod migrations;
pub mod postgres;
mod postgres_runs;
pub mod sqlite;
mod sqlite_runs;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::{Map, Value};
use uuid::Uuid;

use crate::model::{
    Assistant, AssistantVersion, MultitaskStrategy, Page, RunStatus, SortOrder, Thread, ThreadStatus, TtlStrategy,
};
use crate::util::{json_contains, now};

pub use memory::MemoryMetaStore;
pub use postgres::PostgresMetaStore;
pub use sqlite::SqliteMetaStore;

/// Persistence error.
#[derive(Debug, thiserror::Error)]
pub enum DbError {
    /// Unique / state conflict (`if_exists=raise`, ...).
    #[error("{0}")]
    Conflict(String),
    /// Database unreachable.
    #[error("database unavailable: {0}")]
    Unavailable(String),
    /// Ledger / schema problem (newer ledger version, failed migration).
    #[error("migration error: {0}")]
    Migration(String),
    /// Any other database error.
    #[error("database error: {0}")]
    Other(String),
}

impl From<sqlx::Error> for DbError {
    fn from(e: sqlx::Error) -> Self {
        match e {
            sqlx::Error::PoolTimedOut | sqlx::Error::PoolClosed | sqlx::Error::Io(_) => DbError::Unavailable(e.to_string()),
            other => DbError::Other(other.to_string()),
        }
    }
}

/// Result alias of the persistence layer.
pub type DbResult<T> = Result<T, DbError>;

/// Which backend holds checkpoints, store and server tables (spec 10.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// In-process maps; data lost on exit.
    Memory,
    /// One SQLite file (single replica).
    Sqlite,
    /// Postgres (multiple replicas).
    Postgres,
}

impl BackendKind {
    /// Lowercase name.
    pub fn as_str(self) -> &'static str {
        match self {
            BackendKind::Memory => "memory",
            BackendKind::Sqlite => "sqlite",
            BackendKind::Postgres => "postgres",
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Rows
// ------------------------------------------------------------------------------------------------

/// `nexura_lgs_assistants` row (mirrors the active version).
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantRow {
    /// Id.
    pub assistant_id: Uuid,
    /// Graph registry key.
    pub graph_id: String,
    /// Name.
    pub name: String,
    /// Description.
    pub description: Option<String>,
    /// Config object.
    pub config: Value,
    /// Context object.
    pub context: Value,
    /// Metadata object.
    pub metadata: Map<String, Value>,
    /// Active version.
    pub version: i32,
    /// Default assistant of its graph.
    pub is_default: bool,
    /// Creation time of the active version.
    pub created_at: DateTime<Utc>,
    /// Last change.
    pub updated_at: DateTime<Utc>,
}

impl AssistantRow {
    /// Wire object (spec 3.2).
    pub fn to_wire(&self) -> Assistant {
        Assistant {
            assistant_id: self.assistant_id,
            graph_id: self.graph_id.clone(),
            config: self.config.clone(),
            context: self.context.clone(),
            created_at: self.created_at,
            metadata: Value::Object(self.metadata.clone()),
            version: self.version,
            name: self.name.clone(),
            description: self.description.clone(),
            updated_at: self.updated_at,
        }
    }
    /// The version row of the active state.
    pub fn version_row(&self) -> AssistantVersionRow {
        AssistantVersionRow {
            assistant_id: self.assistant_id,
            version: self.version,
            graph_id: self.graph_id.clone(),
            name: self.name.clone(),
            description: self.description.clone(),
            config: self.config.clone(),
            context: self.context.clone(),
            metadata: self.metadata.clone(),
            created_at: self.created_at,
        }
    }
}

/// `nexura_lgs_assistant_versions` row.
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantVersionRow {
    /// Assistant id.
    pub assistant_id: Uuid,
    /// Version number.
    pub version: i32,
    /// Graph.
    pub graph_id: String,
    /// Name.
    pub name: String,
    /// Description.
    pub description: Option<String>,
    /// Config.
    pub config: Value,
    /// Context.
    pub context: Value,
    /// Metadata.
    pub metadata: Map<String, Value>,
    /// Creation time.
    pub created_at: DateTime<Utc>,
}

impl AssistantVersionRow {
    /// Wire object (spec 3.2).
    pub fn to_wire(&self) -> AssistantVersion {
        AssistantVersion {
            assistant_id: self.assistant_id,
            graph_id: self.graph_id.clone(),
            config: self.config.clone(),
            context: self.context.clone(),
            created_at: self.created_at,
            metadata: Value::Object(self.metadata.clone()),
            version: self.version,
            name: self.name.clone(),
            description: self.description.clone(),
        }
    }
}

/// `nexura_lgs_threads` row.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreadRow {
    /// Id.
    pub thread_id: Uuid,
    /// Metadata.
    pub metadata: Map<String, Value>,
    /// Stored status (recomputed by [`MetaStore::recompute_thread_status`]).
    pub status: ThreadStatus,
    /// Mirrors `metadata.graph_id`.
    pub graph_id: Option<String>,
    /// Cached latest root values (wire-converted), `None` before the first checkpoint.
    pub values: Option<Value>,
    /// Cached pending interrupts by task id.
    pub interrupts: Value,
    /// The latest root checkpoint has pending tasks (input of status rule 3; column beyond spec 12.2).
    pub has_next: bool,
    /// `{error, message}` of the last failed run while it is still the current status (rule 2).
    pub last_error: Option<Value>,
    /// Config of the last run.
    pub last_config: Option<Value>,
    /// Context of the last run.
    pub last_context: Option<Value>,
    /// Stateless-run thread.
    pub temporary: bool,
    /// TTL strategy.
    pub ttl_strategy: Option<TtlStrategy>,
    /// TTL minutes.
    pub ttl_minutes: Option<f64>,
    /// Expiry.
    pub expires_at: Option<DateTime<Utc>>,
    /// Creation time.
    pub created_at: DateTime<Utc>,
    /// Last change.
    pub updated_at: DateTime<Utc>,
    /// Last root checkpoint write.
    pub state_updated_at: DateTime<Utc>,
}

impl ThreadRow {
    /// A fresh idle thread.
    pub fn new(thread_id: Uuid, metadata: Map<String, Value>) -> Self {
        let t = now();
        let graph_id = metadata.get("graph_id").and_then(Value::as_str).map(String::from);
        ThreadRow {
            thread_id,
            metadata,
            status: ThreadStatus::Idle,
            graph_id,
            values: None,
            interrupts: Value::Object(Map::new()),
            has_next: false,
            last_error: None,
            last_config: None,
            last_context: None,
            temporary: false,
            ttl_strategy: None,
            ttl_minutes: None,
            expires_at: None,
            created_at: t,
            updated_at: t,
            state_updated_at: t,
        }
    }

    /// Wire object (spec 3.3) without the optional fields.
    pub fn to_wire(&self) -> Thread {
        Thread {
            thread_id: self.thread_id,
            created_at: self.created_at,
            updated_at: self.updated_at,
            state_updated_at: self.state_updated_at,
            metadata: Value::Object(self.metadata.clone()),
            status: self.status,
            values: self.values.clone().unwrap_or(Value::Null),
            interrupts: self.interrupts.clone(),
            config: None,
            context: None,
            error: None,
            ttl: None,
            extracted: None,
        }
    }
}

/// `nexura_lgs_runs` row (queried by [`crate::queue::RunStore`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RunRow {
    /// Id (UUIDv7).
    pub run_id: Uuid,
    /// Thread.
    pub thread_id: Uuid,
    /// Assistant.
    pub assistant_id: Uuid,
    /// Status.
    pub status: RunStatus,
    /// Request metadata.
    pub metadata: Value,
    /// Stored request.
    pub kwargs: Value,
    /// Effective strategy.
    pub multitask_strategy: MultitaskStrategy,
    /// Why it was cancelled.
    pub cancel_reason: Option<String>,
    /// `interrupt | rollback` once a cancel was requested.
    pub cancel_requested: Option<String>,
    /// Not claimable before this instant.
    pub run_at: DateTime<Utc>,
    /// Claims so far.
    pub attempt: i32,
    /// Owning replica.
    pub worker_id: Option<String>,
    /// Lease expiry.
    pub lease_expires_at: Option<DateTime<Utc>>,
    /// First claim.
    pub started_at: Option<DateTime<Utc>>,
    /// Terminal transition.
    pub ended_at: Option<DateTime<Utc>>,
    /// Output (spec 7.1 step 6).
    pub output: Option<Value>,
    /// `{error, message}`.
    pub error: Option<Value>,
    /// Webhook URL (full, never returned to clients).
    pub webhook: Option<String>,
    /// Next event sequence number.
    pub next_seq: i64,
    /// Event log cap exceeded.
    pub log_truncated: bool,
    /// Creation time.
    pub created_at: DateTime<Utc>,
    /// Last transition.
    pub updated_at: DateTime<Utc>,
}

impl RunRow {
    /// Wire object (spec 3.7).
    pub fn to_wire(&self) -> crate::model::Run {
        crate::model::Run {
            run_id: self.run_id,
            thread_id: self.thread_id,
            assistant_id: self.assistant_id,
            created_at: self.created_at,
            updated_at: self.updated_at,
            status: self.status,
            metadata: self.metadata.clone(),
            multitask_strategy: self.multitask_strategy,
            cancel_reason: self.cancel_reason.clone(),
            kwargs: self.kwargs.clone(),
        }
    }
    /// The pending cancel action, if any.
    pub fn cancel_action(&self) -> Option<crate::queue::CancelAction> {
        self.cancel_requested.as_deref().and_then(crate::queue::CancelAction::parse)
    }
    /// Stateless run on a temporary thread.
    pub fn is_temporary(&self) -> bool {
        self.kwargs.get("temporary").and_then(Value::as_bool).unwrap_or(false)
    }
}

/// Parse a stored multitask strategy (unknown values fall back to `enqueue`).
pub fn parse_strategy(s: &str) -> MultitaskStrategy {
    serde_json::from_value(Value::String(s.to_string())).unwrap_or_default()
}

/// `(status, output, error)` columns of a terminal outcome.
pub fn outcome_parts(o: crate::queue::RunOutcome) -> (RunStatus, Option<Value>, Option<Value>) {
    use crate::queue::RunOutcome as O;
    match o {
        O::Success(v) => (RunStatus::Success, Some(v), None),
        O::Interrupted(v) | O::Cancelled(v) => (RunStatus::Interrupted, Some(v), None),
        O::Failed { status, error } => (status, Some(serde_json::json!({"__error__": error})), Some(error)),
    }
}

/// Thread changes of a new run (spec 3.3 / 5.9): `metadata.graph_id` / `assistant_id` when absent,
/// `last_config` / `last_context` from the run, and the TTL expiry pushed forward.
pub fn apply_run_to_thread(th: &mut ThreadRow, graph_id: &str, assistant_id: uuid::Uuid, kwargs: &Value) {
    if !th.metadata.contains_key("graph_id") {
        th.metadata.insert("graph_id".into(), Value::String(graph_id.to_string()));
    }
    if !th.metadata.contains_key("assistant_id") {
        th.metadata.insert("assistant_id".into(), Value::String(assistant_id.to_string()));
    }
    th.graph_id = th.metadata.get("graph_id").and_then(Value::as_str).map(String::from);
    th.last_config = kwargs.get("config").cloned();
    th.last_context = kwargs.get("context").cloned();
    if let Some(m) = th.ttl_minutes {
        th.expires_at = Some(expiry(m));
    }
}

/// `{"error": "RunRecoveryExhausted", ...}` of a run whose attempts are used up (spec 13.2).
pub fn recovery_exhausted(attempts: i32) -> Value {
    serde_json::json!({"error": "RunRecoveryExhausted", "message": format!("the run was lost by its worker {attempts} time(s) and will not be retried")})
}

/// `nexura_lgs_run_events` row.
#[derive(Debug, Clone, PartialEq)]
pub struct RunEventRow {
    /// Run.
    pub run_id: Uuid,
    /// 1-based gap-free sequence number.
    pub seq: i64,
    /// SSE event name.
    pub event: String,
    /// Payload.
    pub data: Option<Value>,
    /// Write time.
    pub created_at: DateTime<Utc>,
}

/// `nexura_lgs_crons` row (queried by [`crate::cron::CronStore`]).
#[derive(Debug, Clone, PartialEq)]
pub struct CronRow {
    /// Id.
    pub cron_id: Uuid,
    /// Assistant.
    pub assistant_id: Uuid,
    /// Thread (null = stateless).
    pub thread_id: Option<Uuid>,
    /// Schedule.
    pub schedule: String,
    /// IANA timezone.
    pub timezone: Option<String>,
    /// Last instant.
    pub end_time: Option<DateTime<Utc>>,
    /// Enabled.
    pub enabled: bool,
    /// Stored run body.
    pub payload: Value,
    /// Metadata.
    pub metadata: Value,
    /// `delete | keep`.
    pub on_run_completed: Option<String>,
    /// Creator.
    pub user_id: Option<String>,
    /// Next fire.
    pub next_run_date: Option<DateTime<Utc>>,
    /// Creation time.
    pub created_at: DateTime<Utc>,
    /// Last change.
    pub updated_at: DateTime<Utc>,
}

// ------------------------------------------------------------------------------------------------
// Queries
// ------------------------------------------------------------------------------------------------

/// Outcome of an insert with `if_exists`.
#[derive(Debug, Clone, PartialEq)]
pub enum Inserted<T> {
    /// A new row was created.
    Created(T),
    /// The id existed (`if_exists=do_nothing`); the stored row, unchanged.
    Existing(T),
}

impl<T> Inserted<T> {
    /// The row either way.
    pub fn into_inner(self) -> T {
        match self {
            Inserted::Created(t) | Inserted::Existing(t) => t,
        }
    }
}

/// Assistant filters (search and count).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AssistantFilter {
    /// Metadata containment.
    pub metadata: Option<Map<String, Value>>,
    /// Exact graph id.
    pub graph_id: Option<String>,
    /// Case-insensitive name substring.
    pub name: Option<String>,
}

impl AssistantFilter {
    /// In-process evaluation (memory and SQLite backends).
    pub fn matches(&self, r: &AssistantRow) -> bool {
        self.metadata.as_ref().is_none_or(|m| json_contains(&Value::Object(r.metadata.clone()), &Value::Object(m.clone())))
            && self.graph_id.as_ref().is_none_or(|g| &r.graph_id == g)
            && self.name.as_ref().is_none_or(|n| r.name.to_lowercase().contains(&n.to_lowercase()))
    }
}

/// Assistant sort fields (`AssistantSortBy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AssistantSort {
    /// Id.
    AssistantId,
    /// Graph id.
    GraphId,
    /// Name.
    Name,
    /// Creation time (default).
    #[default]
    CreatedAt,
    /// Update time.
    UpdatedAt,
}

impl AssistantSort {
    /// Parse a wire name.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "assistant_id" => AssistantSort::AssistantId,
            "graph_id" => AssistantSort::GraphId,
            "name" => AssistantSort::Name,
            "created_at" => AssistantSort::CreatedAt,
            "updated_at" => AssistantSort::UpdatedAt,
            _ => return None,
        })
    }
    /// Column name.
    pub fn column(self) -> &'static str {
        match self {
            AssistantSort::AssistantId => "assistant_id",
            AssistantSort::GraphId => "graph_id",
            AssistantSort::Name => "name",
            AssistantSort::CreatedAt => "created_at",
            AssistantSort::UpdatedAt => "updated_at",
        }
    }
}

/// Paginated assistant search.
#[derive(Debug, Clone, PartialEq)]
pub struct AssistantQuery {
    /// Filters.
    pub filter: AssistantFilter,
    /// Sort field.
    pub sort_by: AssistantSort,
    /// Direction.
    pub order: SortOrder,
    /// Page size.
    pub limit: u64,
    /// Offset.
    pub offset: u64,
}

/// Changes of `PATCH /assistants/{id}` (creates a new version).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AssistantPatch {
    /// New graph.
    pub graph_id: Option<String>,
    /// Replacement config.
    pub config: Option<Value>,
    /// Replacement context.
    pub context: Option<Value>,
    /// Shallow metadata merge (null removes).
    pub metadata: Option<Map<String, Value>>,
    /// New name.
    pub name: Option<String>,
    /// New description.
    pub description: Option<String>,
}

impl AssistantPatch {
    /// Apply to a copy of `cur` (version / timestamps untouched).
    pub fn apply(&self, cur: &AssistantRow) -> AssistantRow {
        let mut n = cur.clone();
        if let Some(g) = &self.graph_id {
            n.graph_id = g.clone();
        }
        if let Some(c) = &self.config {
            n.config = c.clone();
        }
        if let Some(c) = &self.context {
            n.context = c.clone();
        }
        if let Some(m) = &self.metadata {
            crate::util::merge_metadata(&mut n.metadata, m);
        }
        if let Some(x) = &self.name {
            n.name = x.clone();
        }
        if let Some(d) = &self.description {
            n.description = Some(d.clone());
        }
        n
    }
}

/// Outcome of `set_assistant_version`.
#[derive(Debug, Clone, PartialEq)]
pub enum SetVersion {
    /// The assistant now mirrors that version.
    Done(Box<AssistantRow>),
    /// Unknown assistant.
    NoAssistant,
    /// Unknown version.
    NoVersion,
}

/// Thread filters (search and count).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ThreadFilter {
    /// Metadata containment.
    pub metadata: Option<Map<String, Value>>,
    /// Containment on the cached values.
    pub values: Option<Map<String, Value>>,
    /// Restrict to these ids.
    pub ids: Option<Vec<Uuid>>,
    /// Status.
    pub status: Option<ThreadStatus>,
}

impl ThreadFilter {
    /// In-process evaluation (memory and SQLite backends).
    pub fn matches(&self, r: &ThreadRow) -> bool {
        self.metadata.as_ref().is_none_or(|m| json_contains(&Value::Object(r.metadata.clone()), &Value::Object(m.clone())))
            && self.values.as_ref().is_none_or(|v| r.values.as_ref().is_some_and(|rv| json_contains(rv, &Value::Object(v.clone()))))
            && self.ids.as_ref().is_none_or(|ids| ids.contains(&r.thread_id))
            && self.status.is_none_or(|s| r.status == s)
    }
}

/// Thread sort fields (`ThreadSortBy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThreadSort {
    /// Id.
    ThreadId,
    /// Status.
    Status,
    /// Creation time (default).
    #[default]
    CreatedAt,
    /// Update time.
    UpdatedAt,
    /// Last state write.
    StateUpdatedAt,
}

impl ThreadSort {
    /// Parse a wire name.
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "thread_id" => ThreadSort::ThreadId,
            "status" => ThreadSort::Status,
            "created_at" => ThreadSort::CreatedAt,
            "updated_at" => ThreadSort::UpdatedAt,
            "state_updated_at" => ThreadSort::StateUpdatedAt,
            _ => return None,
        })
    }
    /// Column name.
    pub fn column(self) -> &'static str {
        match self {
            ThreadSort::ThreadId => "thread_id",
            ThreadSort::Status => "status",
            ThreadSort::CreatedAt => "created_at",
            ThreadSort::UpdatedAt => "updated_at",
            ThreadSort::StateUpdatedAt => "state_updated_at",
        }
    }
}

/// Paginated thread search.
#[derive(Debug, Clone, PartialEq)]
pub struct ThreadQuery {
    /// Filters.
    pub filter: ThreadFilter,
    /// Sort field.
    pub sort_by: ThreadSort,
    /// Direction.
    pub order: SortOrder,
    /// Page size.
    pub limit: u64,
    /// Offset.
    pub offset: u64,
}

/// Changes of `PATCH /threads/{id}` (and server-side metadata additions).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ThreadPatch {
    /// Shallow metadata merge (null removes).
    pub metadata: Option<Map<String, Value>>,
    /// `Some(Some((strategy, minutes)))` sets the TTL and `expires_at = now + ttl`; `Some(None)` clears it.
    pub ttl: Option<Option<(TtlStrategy, f64)>>,
    /// Clear `expires_at` but keep the TTL settings (after a `keep_latest` sweep).
    pub clear_expiry: bool,
}

impl ThreadPatch {
    /// Apply to a copy of `cur` (timestamps untouched).
    pub fn apply(&self, cur: &ThreadRow) -> ThreadRow {
        let mut n = cur.clone();
        if let Some(m) = &self.metadata {
            crate::util::merge_metadata(&mut n.metadata, m);
            n.graph_id = n.metadata.get("graph_id").and_then(Value::as_str).map(String::from);
        }
        match &self.ttl {
            Some(Some((s, m))) => {
                n.ttl_strategy = Some(*s);
                n.ttl_minutes = Some(*m);
                n.expires_at = Some(expiry(*m));
            }
            Some(None) => {
                n.ttl_strategy = None;
                n.ttl_minutes = None;
                n.expires_at = None;
            }
            None => {}
        }
        if self.clear_expiry {
            n.expires_at = None;
        }
        n
    }
}

/// Values cached on the thread row after a root checkpoint write (spec 7.3).
#[derive(Debug, Clone, PartialEq)]
pub struct ThreadStateCache {
    /// Latest root values (wire-converted), `None` when there is no checkpoint.
    pub values: Option<Value>,
    /// Pending interrupts by task id.
    pub interrupts: Value,
    /// The latest checkpoint has pending tasks.
    pub has_next: bool,
    /// Clear `last_error` (a `POST /state` or a successful run resets status rule 2).
    pub clear_error: bool,
    /// `{error, message}` of a failed task of the latest checkpoint (or of a failed run); sets
    /// `last_error` and wins over `clear_error`.
    pub error: Option<Value>,
}

/// `expires_at = now + minutes`.
pub fn expiry(minutes: f64) -> DateTime<Utc> {
    crate::util::trunc_micros(now() + chrono::Duration::microseconds((minutes * 60_000_000.0).round() as i64))
}

// ------------------------------------------------------------------------------------------------
// In-process search helpers shared by the memory and SQLite backends
// ------------------------------------------------------------------------------------------------

fn order<T: Ord>(a: T, b: T, o: SortOrder) -> std::cmp::Ordering {
    match o {
        SortOrder::Asc => a.cmp(&b),
        SortOrder::Desc => b.cmp(&a),
    }
}

/// Filter, sort (ties by id ascending) and paginate assistants in process.
pub fn page_assistants(rows: impl IntoIterator<Item = AssistantRow>, q: &AssistantQuery) -> Page<AssistantRow> {
    let mut v: Vec<AssistantRow> = rows.into_iter().filter(|r| q.filter.matches(r)).collect();
    v.sort_by(|a, b| {
        let primary = match q.sort_by {
            AssistantSort::AssistantId => order(a.assistant_id, b.assistant_id, q.order),
            AssistantSort::GraphId => order(&a.graph_id, &b.graph_id, q.order),
            AssistantSort::Name => order(&a.name, &b.name, q.order),
            AssistantSort::CreatedAt => order(a.created_at, b.created_at, q.order),
            AssistantSort::UpdatedAt => order(a.updated_at, b.updated_at, q.order),
        };
        primary.then(a.assistant_id.cmp(&b.assistant_id))
    });
    let total = v.len() as u64;
    let rows = v.into_iter().skip(q.offset as usize).take(q.limit as usize).collect();
    Page { rows, total }
}

/// Filter, sort (ties by id ascending) and paginate threads in process.
pub fn page_threads(rows: impl IntoIterator<Item = ThreadRow>, q: &ThreadQuery) -> Page<ThreadRow> {
    let mut v: Vec<ThreadRow> = rows.into_iter().filter(|r| q.filter.matches(r)).collect();
    v.sort_by(|a, b| {
        let primary = match q.sort_by {
            ThreadSort::ThreadId => order(a.thread_id, b.thread_id, q.order),
            ThreadSort::Status => order(a.status.as_str(), b.status.as_str(), q.order),
            ThreadSort::CreatedAt => order(a.created_at, b.created_at, q.order),
            ThreadSort::UpdatedAt => order(a.updated_at, b.updated_at, q.order),
            ThreadSort::StateUpdatedAt => order(a.state_updated_at, b.state_updated_at, q.order),
        };
        primary.then(a.thread_id.cmp(&b.thread_id))
    });
    let total = v.len() as u64;
    let rows = v.into_iter().skip(q.offset as usize).take(q.limit as usize).collect();
    Page { rows, total }
}

/// Versions newest first, filtered by metadata containment, paginated.
pub fn page_versions(rows: impl IntoIterator<Item = AssistantVersionRow>, metadata: Option<&Map<String, Value>>, limit: u64, offset: u64) -> Vec<AssistantVersionRow> {
    let mut v: Vec<AssistantVersionRow> =
        rows.into_iter().filter(|r| metadata.is_none_or(|m| json_contains(&Value::Object(r.metadata.clone()), &Value::Object(m.clone())))).collect();
    v.sort_by_key(|r| std::cmp::Reverse(r.version));
    v.into_iter().skip(offset as usize).take(limit as usize).collect()
}

// ------------------------------------------------------------------------------------------------
// The trait
// ------------------------------------------------------------------------------------------------

/// Assistants and threads (spec 4 / 5 / 12.2).
///
/// Timestamps are set by the implementation (database clock on Postgres). Every method is atomic.
#[async_trait]
pub trait MetaStore: Send + Sync {
    /// Backend kind.
    fn kind(&self) -> BackendKind;
    /// Connectivity probe (`SELECT 1`), used by `/ok`.
    async fn ping(&self) -> DbResult<()>;
    /// Versions recorded in `nexura_lgs_migrations`.
    async fn applied_migrations(&self) -> DbResult<Vec<i64>>;

    // --- assistants -------------------------------------------------------------------------------
    /// Insert a default assistant unless the id exists (user edits are kept; no re-versioning).
    /// Returns the stored row.
    async fn upsert_default_assistant(&self, row: AssistantRow) -> DbResult<AssistantRow>;
    /// Insert an assistant (version 1). `DoNothing` returns the existing row; `Raise` -> [`DbError::Conflict`].
    async fn create_assistant(&self, row: AssistantRow, if_exists: crate::model::IfExists) -> DbResult<Inserted<AssistantRow>>;
    /// Get an assistant.
    async fn get_assistant(&self, id: Uuid) -> DbResult<Option<AssistantRow>>;
    /// Create version `max(version) + 1` from the active one with `patch` applied and activate it.
    async fn update_assistant(&self, id: Uuid, patch: &AssistantPatch) -> DbResult<Option<AssistantRow>>;
    /// Delete an assistant and its versions. False when absent.
    async fn delete_assistant(&self, id: Uuid) -> DbResult<bool>;
    /// Search.
    async fn search_assistants(&self, q: &AssistantQuery) -> DbResult<Page<AssistantRow>>;
    /// Count.
    async fn count_assistants(&self, f: &AssistantFilter) -> DbResult<u64>;
    /// Versions newest first (`None` when the assistant does not exist).
    async fn list_assistant_versions(&self, id: Uuid, metadata: Option<&Map<String, Value>>, limit: u64, offset: u64) -> DbResult<Option<Vec<AssistantVersionRow>>>;
    /// Make an existing version active (no new row).
    async fn set_assistant_version(&self, id: Uuid, version: i32) -> DbResult<SetVersion>;

    // --- threads ----------------------------------------------------------------------------------
    /// Insert a thread. `DoNothing` returns the existing row; `Raise` -> [`DbError::Conflict`].
    async fn create_thread(&self, row: ThreadRow, if_exists: crate::model::IfExists) -> DbResult<Inserted<ThreadRow>>;
    /// Get a thread.
    async fn get_thread(&self, id: Uuid) -> DbResult<Option<ThreadRow>>;
    /// Merge metadata / replace TTL; bumps `updated_at`. `graph_id` follows `metadata.graph_id`.
    async fn update_thread(&self, id: Uuid, patch: &ThreadPatch) -> DbResult<Option<ThreadRow>>;
    /// Delete a thread with its runs, run events and crons. False when absent.
    async fn delete_thread(&self, id: Uuid) -> DbResult<bool>;
    /// Search.
    async fn search_threads(&self, q: &ThreadQuery) -> DbResult<Page<ThreadRow>>;
    /// Count.
    async fn count_threads(&self, f: &ThreadFilter) -> DbResult<u64>;
    /// Store the cached root state, bump `state_updated_at` / `updated_at`, then recompute the status
    /// (same transaction).
    async fn set_thread_state(&self, id: Uuid, cache: &ThreadStateCache) -> DbResult<Option<ThreadRow>>;
    /// Recompute the stored status (spec 7.3): busy (running run, or pending run with `run_at <= now`),
    /// else error (`last_error` set), else interrupted (`has_next`), else idle. Bumps `updated_at` when
    /// it changes.
    async fn recompute_thread_status(&self, id: Uuid) -> DbResult<Option<ThreadRow>>;
    /// True when the thread has a running run or a due pending run.
    async fn thread_busy(&self, id: Uuid) -> DbResult<bool>;
    /// True when the thread has any pending (due or delayed) or running run.
    async fn thread_has_active_runs(&self, id: Uuid) -> DbResult<bool>;
    /// Threads whose `expires_at <= now`, oldest expiry first, at most `limit`.
    async fn expired_threads(&self, limit: u64) -> DbResult<Vec<ThreadRow>>;
}
