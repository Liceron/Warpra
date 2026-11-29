//! Run queue seam (spec 7.4 / 7.5 / 12.4 / 13.2): [`RunStore`] (implemented by
//! [`crate::db::MemoryMetaStore`], [`crate::db::SqliteMetaStore`] and [`crate::db::PostgresMetaStore`]
//! in `db/*_runs.rs`) and [`RunHooks`] (implemented by [`crate::runs::ServerHooks`]; [`NoRuns`] when the
//! server runs without run machinery).

use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::Value;
use uuid::Uuid;

use crate::db::{DbResult, RunEventRow, RunRow};
use crate::error::ApiError;
use crate::model::{MultitaskStrategy, RunStatus};

/// Cancel action (spec 7.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CancelAction {
    /// Stop the run; it ends `interrupted`.
    Interrupt,
    /// Stop the run and delete it with its checkpoints.
    Rollback,
}

impl CancelAction {
    /// Wire name (`runs.cancel_requested`).
    pub fn as_str(self) -> &'static str {
        match self {
            CancelAction::Interrupt => "interrupt",
            CancelAction::Rollback => "rollback",
        }
    }
    /// Parse a wire name.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "interrupt" => Some(CancelAction::Interrupt),
            "rollback" => Some(CancelAction::Rollback),
            _ => None,
        }
    }
}

/// `cancel_reason` values (spec 3.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CancelReason {
    /// `POST .../cancel`.
    User,
    /// Multitask `interrupt`.
    MultitaskInterrupt,
    /// Multitask `rollback`.
    MultitaskRollback,
    /// Client disconnect with `on_disconnect=cancel`.
    Disconnect,
    /// The assistant was deleted.
    AssistantDeleted,
    /// The thread was deleted.
    ThreadDeleted,
}

impl CancelReason {
    /// Wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            CancelReason::User => "user",
            CancelReason::MultitaskInterrupt => "multitask_interrupt",
            CancelReason::MultitaskRollback => "multitask_rollback",
            CancelReason::Disconnect => "disconnect",
            CancelReason::AssistantDeleted => "assistant_deleted",
            CancelReason::ThreadDeleted => "thread_deleted",
        }
    }
}

/// How the run's thread is obtained.
#[derive(Debug, Clone, PartialEq)]
pub enum ThreadTarget {
    /// Must exist (`if_not_exists=reject`) -> 404 otherwise.
    Existing,
    /// Create with this metadata when missing (`if_not_exists=create`).
    CreateIfMissing(serde_json::Map<String, Value>),
    /// Stateless run: a new temporary thread with this metadata (deleted after the run, spec 7.7).
    Temporary(serde_json::Map<String, Value>),
    /// Stateless run with `on_completion=keep`: a new regular thread with this metadata.
    Fresh(serde_json::Map<String, Value>),
}

/// A validated run to insert (spec 6.2 after validation and merging).
#[derive(Debug, Clone, PartialEq)]
pub struct NewRun {
    /// UUIDv7.
    pub run_id: Uuid,
    /// Thread.
    pub thread_id: Uuid,
    /// Resolved assistant.
    pub assistant_id: Uuid,
    /// Graph of the assistant (thread `metadata.graph_id` is set from it when absent).
    pub graph_id: String,
    /// Request metadata.
    pub metadata: Value,
    /// Stored request (spec 3.7 `kwargs`).
    pub kwargs: Value,
    /// Effective strategy.
    pub multitask_strategy: MultitaskStrategy,
    /// `run_at = now + after_seconds`.
    pub after_seconds: f64,
    /// Full webhook URL.
    pub webhook: Option<String>,
    /// Thread handling.
    pub thread: ThreadTarget,
}

/// Result of [`RunStore::create_run`].
#[derive(Debug, Clone, PartialEq)]
pub struct CreatedRun {
    /// The inserted run (status `pending`).
    pub run: RunRow,
    /// Runs cancelled by the multitask strategy (`interrupt` / `rollback`), after the update: pending
    /// ones are already final (`interrupted`, or deleted for rollback), running ones carry
    /// `cancel_requested` and must be signalled to their worker.
    pub cancelled: Vec<RunRow>,
}

/// Terminal outcome reported by a worker.
#[derive(Debug, Clone, PartialEq)]
pub enum RunOutcome {
    /// `success` with its output.
    Success(Value),
    /// `interrupted` (interrupts or breakpoints) with its output.
    Interrupted(Value),
    /// `error` / `timeout` with `{error, message}`.
    Failed {
        /// `Error` or `Timeout`.
        status: RunStatus,
        /// `{error, message}`.
        error: Value,
    },
    /// Cancelled with action `interrupt` (the row stays, status `interrupted`) with the output so far.
    Cancelled(Value),
}

/// Which active runs to select (cancel routes, assistant deletion).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ActiveFilter {
    /// Restrict to a thread.
    pub thread_id: Option<Uuid>,
    /// Restrict to an assistant.
    pub assistant_id: Option<Uuid>,
    /// Include `pending` runs.
    pub pending: bool,
    /// Include `running` runs.
    pub running: bool,
}

/// Result of a recovery pass (lease sweeper, startup recovery).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recovery {
    /// Runs put back to `pending`.
    pub requeued: Vec<RunRow>,
    /// Runs that exhausted their attempts (now `error` with `RunRecoveryExhausted`).
    pub failed: Vec<RunRow>,
    /// Runs that had a pending cancel request: finalised (`interrupted`) or deleted (`rollback`).
    pub cancelled: Vec<RunRow>,
}

/// Run / event queries (implemented for every backend: memory, SQLite, Postgres).
///
/// Every state transition recomputes the thread status in the same transaction
/// ([`crate::db::postgres::RECOMPUTE_THREAD_STATUS`] / `MemTables::recompute` / `sqlite::recompute_c`).
#[async_trait]
pub trait RunStore: Send + Sync {
    /// Insert a run applying the multitask strategy under the thread lock (spec 7.4): 409 `thread_busy`
    /// for `reject`, cancel active runs for `interrupt` / `rollback`; 404 for a missing thread with
    /// [`ThreadTarget::Existing`]; 429 `queue_full` above `max_pending`. Sets thread `metadata.graph_id`
    /// / `assistant_id` when absent, `last_config` / `last_context` and refreshes the TTL expiry.
    async fn create_run(&self, run: NewRun, max_pending: u64) -> Result<CreatedRun, ApiError>;
    /// A run of a thread.
    async fn get_run(&self, thread_id: Uuid, run_id: Uuid) -> DbResult<Option<RunRow>>;
    /// A run by id alone.
    async fn get_run_by_id(&self, run_id: Uuid) -> DbResult<Option<RunRow>>;
    /// Runs of a thread, newest first.
    async fn list_runs(&self, thread_id: Uuid, status: Option<RunStatus>, limit: u64, offset: u64) -> DbResult<Vec<RunRow>>;
    /// Delete a run with its events (409 `run_active` is decided by the caller). Recomputes the thread status.
    async fn delete_run(&self, thread_id: Uuid, run_id: Uuid) -> DbResult<bool>;
    /// Claim up to `slots` due runs (spec 12.4).
    async fn claim(&self, worker_id: &str, slots: usize, lease: Duration) -> DbResult<Vec<RunRow>>;
    /// Claim one specific run (local fast path, spec 12.5).
    async fn claim_specific(&self, run_id: Uuid, worker_id: &str, lease: Duration) -> DbResult<Option<RunRow>>;
    /// Renew leases; returns the still-owned runs with their pending cancel action (spec 12.7).
    async fn heartbeat(&self, worker_id: &str, run_ids: &[Uuid], lease: Duration) -> DbResult<Vec<(Uuid, Option<CancelAction>)>>;
    /// Record a terminal outcome (sets `ended_at`, `output` / `error`, thread `last_error`, status and
    /// `next_seq`) when the run is still `running` and owned by `worker_id`; `None` otherwise (the
    /// worker lost the run and must stay silent).
    async fn finish(&self, run_id: Uuid, worker_id: &str, outcome: RunOutcome, next_seq: i64) -> DbResult<Option<RunRow>>;
    /// Delete a rolled-back run owned by `worker_id` (row and events). False when it was not owned.
    async fn delete_owned(&self, run_id: Uuid, worker_id: &str) -> DbResult<bool>;
    /// Mark runs for cancellation (terminal runs are skipped); pending ones are finalised immediately
    /// (`interrupted`, or deleted for rollback). Returns the affected rows after the update.
    async fn request_cancel(&self, run_ids: &[Uuid], action: CancelAction, reason: CancelReason) -> DbResult<Vec<RunRow>>;
    /// Active runs matching `f`, oldest first.
    async fn find_active(&self, f: &ActiveFilter) -> DbResult<Vec<RunRow>>;
    /// Active (pending or running) runs of a thread.
    async fn active_runs(&self, thread_id: Uuid) -> DbResult<Vec<RunRow>> {
        self.find_active(&ActiveFilter { thread_id: Some(thread_id), pending: true, running: true, ..Default::default() }).await
    }
    /// Lease sweeper (spec 13.2): runs whose lease expired go back to `pending`, or to `error` after
    /// `max_attempts`.
    async fn requeue_expired(&self, max_attempts: u32) -> DbResult<Recovery>;
    /// Startup recovery (spec 13.2): every `running` run of `worker_id` (or every `running` run when
    /// `None`, single-replica backends) is recovered like an expired lease.
    async fn recover_running(&self, worker_id: Option<&str>, max_attempts: u32) -> DbResult<Recovery>;
    /// SIGTERM drain: requeue this worker's running runs (`refund_attempt` gives the attempt back).
    async fn requeue_worker(&self, worker_id: &str, refund_attempt: bool) -> DbResult<Vec<RunRow>>;
    /// Reserve the next sequence number of a run without an owner (API-published events).
    async fn reserve_seq(&self, run_id: Uuid) -> DbResult<Option<i64>>;
    /// Append events (seq assigned by the owner).
    async fn append_events(&self, events: &[RunEventRow]) -> DbResult<()>;
    /// Events with `seq > after_seq`, ascending.
    async fn read_events(&self, run_id: Uuid, after_seq: i64) -> DbResult<Vec<RunEventRow>>;
    /// Highest logged sequence number of a run (0 when none).
    async fn max_seq(&self, run_id: Uuid) -> DbResult<i64>;
    /// Flag a run whose event log hit the per-run cap.
    async fn set_log_truncated(&self, run_id: Uuid) -> DbResult<()>;
    /// Delete log rows of runs terminal before `before` (event-log janitor).
    async fn purge_events(&self, before: DateTime<Utc>) -> DbResult<u64>;
    /// Number of pending runs (429 back-pressure).
    async fn pending_count(&self) -> DbResult<u64>;
    /// Temporary threads without active runs whose last run ended before `ended_before` (stateless janitor).
    async fn stale_temporary_threads(&self, ended_before: DateTime<Utc>) -> DbResult<Vec<Uuid>>;
}

/// What thread / assistant routes need from the run machinery. The foundation uses [`NoRuns`]: no run
/// can exist while the run routes answer 501, so there is nothing to cancel.
#[async_trait]
pub trait RunHooks: Send + Sync {
    /// Cancel every pending / running run of a thread (action interrupt) and wait up to `wait` for the
    /// running ones to stop (thread delete / prune, spec 5.5).
    async fn cancel_thread_runs(&self, thread_id: Uuid, reason: CancelReason, wait: Duration) -> Result<(), ApiError>;
    /// Cancel every pending / running run of an assistant (assistant delete).
    async fn cancel_assistant_runs(&self, assistant_id: Uuid, reason: CancelReason) -> Result<(), ApiError>;
    /// Publish a thread-level event (`state_update`, spec 5.10).
    fn thread_event(&self, thread_id: Uuid, event: crate::broker::ThreadEvent);
}

/// [`RunHooks`] while no run execution is wired in.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoRuns;

#[async_trait]
impl RunHooks for NoRuns {
    async fn cancel_thread_runs(&self, _thread_id: Uuid, _reason: CancelReason, _wait: Duration) -> Result<(), ApiError> {
        Ok(())
    }
    async fn cancel_assistant_runs(&self, _assistant_id: Uuid, _reason: CancelReason) -> Result<(), ApiError> {
        Ok(())
    }
    fn thread_event(&self, _thread_id: Uuid, _event: crate::broker::ThreadEvent) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(CancelAction::parse("rollback"), Some(CancelAction::Rollback));
        assert_eq!(CancelAction::Interrupt.as_str(), "interrupt");
        assert_eq!(CancelReason::MultitaskRollback.as_str(), "multitask_rollback");
        assert_eq!(CancelReason::ThreadDeleted.as_str(), "thread_deleted");
    }
}
