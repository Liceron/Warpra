//! Durable runs: checkpoint envelope, execution journal, leases and crash recovery.
//!
//! * [`ExecutionStore`] / [`InMemoryExecutionStore`] / [`SqliteExecutionStore`]: the journal of
//!   run state, step intents and outcomes, effects and events, fenced by leases with fencing
//!   tokens.
//! * [`SqliteCheckpointStore`]: checkpoints, run claims and approvals in one SQLite file.
//! * [`PostgresExecutionStore`] / [`PostgresCheckpointStore`]: the same on Postgres, for runs shared
//!   by several hosts (live tests need `NEXURA_TEST_POSTGRES_URL`).
//! * [`AgentJournal`]: the runner-internal lease + heartbeat + intent/outcome recorder.
//! * [`DurableConfig`], [`Runner::run_durable`](crate::Runner::run_durable) and
//!   [`Runner::recover`](crate::Runner::recover): start a run under a caller-chosen id and resume
//!   it after a crash.
//! * [`ResolvedOutcome`]: a person's answer for a tool call whose outcome was unknown after a
//!   crash (pass it with `Decisions::outcome`).

mod contracts;
mod exec_store;
mod journal;
mod owner;
mod postgres;
mod sqlite;

use std::sync::Arc;
use std::time::Duration;

use nexura_core::{NexuraError, Result};
use serde_json::{json, Value};

pub use contracts::*;
pub use exec_store::{DynExecutionStore, ExecutionStore, InMemoryExecutionStore};
pub use journal::AgentJournal;
pub(crate) use journal::check_unclaimed;
pub use owner::{lease_owner_is_dead, new_lease_owner};
pub use postgres::{sql as postgres_sql, PostgresCheckpointStore, PostgresExecutionStore, PostgresOptions};
pub use sqlite::{SqliteCheckpointStore, SqliteExecutionStore, CHECKPOINT_SCHEMA, EXEC_MIGRATIONS};

pub(crate) use sqlite::connect as sqlite_connect;

use crate::checkpoint::CheckpointStore;
use crate::interruption::RunInterruption;
use crate::runner::RunConfig;

/// Default lease length of a durable run (the heartbeat renews every third of it).
pub const DEFAULT_LEASE_TTL: Duration = Duration::from_secs(30);

/// Where and how a run is made durable ([`Runner::run_durable`](crate::Runner::run_durable)).
#[derive(Clone)]
pub struct DurableConfig {
    /// Caller-chosen run id (non-empty); also the id to pass to `recover`.
    pub run_id: String,
    /// Journal-capable checkpoint store (e.g. [`SqliteCheckpointStore`]).
    pub store: Arc<dyn CheckpointStore>,
    /// Lease length; the heartbeat renews every `lease_ttl / 3`.
    pub lease_ttl: Duration,
}

impl DurableConfig {
    /// A config with the default 30 s lease.
    pub fn new(run_id: impl Into<String>, store: Arc<dyn CheckpointStore>) -> Self {
        Self { run_id: run_id.into(), store, lease_ttl: DEFAULT_LEASE_TTL }
    }
    /// Set the lease length.
    pub fn lease_ttl(mut self, ttl: Duration) -> Self {
        self.lease_ttl = ttl;
        self
    }
}

/// A person's answer for a tool call whose outcome is unknown after a crash
/// (`reason == "outcome_unknown_after_crash"`, `pause_reason() == "effect_unknown"`).
///
/// * `confirmed(result)`: the action happened; `result` becomes the tool result and the call is
///   not run again.
/// * `not_applied()`: the action did not happen; the call is sent again as a new attempt (a new
///   idempotency key). A tool that requires approval pauses for a fresh one.
/// * `failed(reason)`: the action failed; the run fails.
///
/// The resolution is recorded on the call's effect in the journal.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedOutcome {
    /// Tool result for `confirmed` (strings pass through, other JSON is serialized).
    pub result: Value,
    /// What happened.
    pub resolution: EffectResolution,
    /// Why (used by `failed`).
    pub reason: String,
}

impl ResolvedOutcome {
    /// The action happened and returned `result`.
    pub fn confirmed(result: impl Into<Value>) -> Self {
        Self { result: result.into(), resolution: EffectResolution::Confirmed, reason: String::new() }
    }
    /// The action did not happen: send the call again.
    pub fn not_applied() -> Self {
        Self { result: Value::Null, resolution: EffectResolution::NotApplied, reason: String::new() }
    }
    /// The action failed; the run fails with `reason`.
    pub fn failed(reason: impl Into<String>) -> Self {
        Self { result: Value::Null, resolution: EffectResolution::Failed, reason: reason.into() }
    }
}

/// What `recover` does with tool calls that may have executed before the crash and cannot be
/// proven either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnUncertain {
    /// Pause with `RunInterruption.reason = "outcome_unknown_after_crash"` (default).
    #[default]
    Pause,
    /// Mark the effects indeterminate and fail with `RunRecovery`.
    Fail,
    /// Mark the effects indeterminate and tell the model the outcome is unknown (no retry).
    TellModel,
}

/// Options of [`Runner::recover_with`](crate::Runner::recover_with).
#[derive(Clone, Default)]
pub struct RecoverOptions {
    /// Policy for calls whose outcome is unknown.
    pub on_uncertain: OnUncertain,
    /// Per-run options (deps, cancel, timeout, session store). The overall timeout restarts.
    pub config: RunConfig,
    /// Checkpoint store to recover from (default: the runner's).
    pub store: Option<Arc<dyn CheckpointStore>>,
    /// Lease length (default: the runner's).
    pub lease_ttl: Option<Duration>,
}

/// Checkpoint envelope schema version.
pub const ENVELOPE_VERSION: i64 = 1;

/// Build the checkpoint envelope the runner stores:
/// `{"schema_version":1,"phase","interruption":"<RunInterruption JSON>","output_attempts","agent_started_at",["final_text"]}`.
pub fn encode_checkpoint(phase: &str, interruption: &RunInterruption, final_text: Option<&str>) -> Result<Value> {
    let mut v = json!({
        "schema_version": ENVELOPE_VERSION,
        "phase": phase,
        "interruption": interruption.to_json()?,
        "output_attempts": interruption.output_attempts,
        "agent_started_at": interruption.agent_started_at,
    });
    if let Some(t) = final_text {
        v["final_text"] = t.into();
    }
    Ok(v)
}

/// A decoded checkpoint.
#[derive(Debug, Clone)]
pub struct DecodedCheckpoint {
    /// `model_next`, `tools_pending`, `paused` or `completed`.
    pub phase: String,
    /// The run state at that point (`pending` holds the calls without a result).
    pub interruption: RunInterruption,
    /// Final answer text (completed phase only).
    pub final_text: Option<String>,
}

/// Decode a checkpoint envelope; corrupt, unknown-version or unknown-phase data is a
/// `RunRecovery` error.
pub fn decode_checkpoint(run_id: &str, payload: &Value) -> Result<DecodedCheckpoint> {
    let bad = |m: &str| NexuraError::RunRecovery(format!("Checkpoint of run '{run_id}' is unusable: {m}."));
    if payload.get("schema_version").and_then(Value::as_i64) != Some(ENVELOPE_VERSION) {
        return Err(bad("unsupported schema_version"));
    }
    let phase = payload.get("phase").and_then(Value::as_str).ok_or_else(|| bad("missing phase"))?;
    if !matches!(phase, "model_next" | "tools_pending" | "paused" | "completed") {
        return Err(bad("unknown phase"));
    }
    let raw = payload.get("interruption").and_then(Value::as_str).ok_or_else(|| bad("missing interruption"))?;
    let interruption = RunInterruption::from_json(raw).map_err(|e| bad(&format!("interruption does not load ({e})")))?;
    Ok(DecodedCheckpoint { phase: phase.to_string(), interruption, final_text: payload.get("final_text").and_then(Value::as_str).map(str::to_string) })
}
