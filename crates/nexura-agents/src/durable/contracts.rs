//! Execution contract v1: step keys, idempotency keys, effect records and the shapes the
//! execution store persists.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use nexura_core::canonical::sha256_hex;
use nexura_core::{NexuraError, Result, ToolEffect};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Journal row schema version written by this crate.
pub const JOURNAL_SCHEMA_VERSION: i64 = 1;
/// Run `state` layout version written by this crate.
pub const STATE_VERSION: i64 = 2;
/// Workspace used when a store does not name one.
pub const DEFAULT_WORKSPACE: &str = "default";

const LEASE_LOST_PREFIX: &str = "LeaseLost: ";
const CHECKPOINT_LEASE_LOST_PREFIX: &str = "CheckpointLeaseLost: ";
const EXEC_CONFLICT_PREFIX: &str = "ExecutionConflict: ";
const EFFECT_RESOLVED_PREFIX: &str = "EffectAlreadyResolved: ";
const DEFINITION_MISMATCH_PREFIX: &str = "DefinitionMismatch: ";

/// The journal lease of a run is stale, expired or owned by another worker.
pub fn lease_lost(msg: impl AsRef<str>) -> NexuraError {
    NexuraError::Conflict(format!("{LEASE_LOST_PREFIX}{}", msg.as_ref()))
}
/// A checkpoint write or delete came from a writer that no longer holds the run's claim.
pub fn checkpoint_lease_lost(msg: impl AsRef<str>) -> NexuraError {
    NexuraError::Conflict(format!("{CHECKPOINT_LEASE_LOST_PREFIX}{}", msg.as_ref()))
}
pub(crate) fn execution_conflict(msg: impl AsRef<str>) -> NexuraError {
    NexuraError::Conflict(format!("{EXEC_CONFLICT_PREFIX}{}", msg.as_ref()))
}
pub(crate) fn effect_already_resolved(msg: impl AsRef<str>) -> NexuraError {
    NexuraError::Conflict(format!("{EFFECT_RESOLVED_PREFIX}{}", msg.as_ref()))
}
pub(crate) fn definition_mismatch(msg: impl AsRef<str>) -> NexuraError {
    NexuraError::Conflict(format!("{DEFINITION_MISMATCH_PREFIX}{}", msg.as_ref()))
}

fn conflict_has(e: &NexuraError, prefix: &str) -> bool {
    matches!(e, NexuraError::Conflict(m) if m.starts_with(prefix))
}
/// True for the error of a stale or expired journal lease (`LeaseLostError` in the Python SDK).
pub fn is_lease_lost(e: &NexuraError) -> bool {
    conflict_has(e, LEASE_LOST_PREFIX)
}
/// True for the error of a fenced checkpoint write (`CheckpointLeaseLostError`).
pub fn is_checkpoint_lease_lost(e: &NexuraError) -> bool {
    conflict_has(e, CHECKPOINT_LEASE_LOST_PREFIX)
}
/// True for either kind of lost lease.
pub fn is_any_lease_lost(e: &NexuraError) -> bool {
    is_lease_lost(e) || is_checkpoint_lease_lost(e)
}
/// True when a journal write conflicts with immutable journal facts.
pub fn is_execution_conflict(e: &NexuraError) -> bool {
    conflict_has(e, EXEC_CONFLICT_PREFIX)
}
/// True when an effect was already resolved (once only).
pub fn is_effect_already_resolved(e: &NexuraError) -> bool {
    conflict_has(e, EFFECT_RESOLVED_PREFIX)
}
/// True when a claim was made against a different agent definition digest.
pub fn is_definition_mismatch(e: &NexuraError) -> bool {
    conflict_has(e, DEFINITION_MISMATCH_PREFIX)
}

// ------------------------------------------------------------------------------- identities

/// `(workspace, run)` identity of a journaled run.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExecutionId {
    /// Workspace (tenant) id, non-empty.
    pub workspace_id: String,
    /// Run id, non-empty.
    pub run_id: String,
}

impl ExecutionId {
    /// Build an id; both parts must be non-empty.
    pub fn new(workspace_id: impl Into<String>, run_id: impl Into<String>) -> Result<Self> {
        let (w, r) = (workspace_id.into(), run_id.into());
        if w.is_empty() || r.is_empty() {
            return Err(NexuraError::Validation("workspace_id and run_id must be non-empty.".into()));
        }
        Ok(Self { workspace_id: w, run_id: r })
    }
}

fn escape_call_id(id: &str) -> String {
    if id.is_empty() {
        return "-".into();
    }
    id.replace('%', "%25").replace('#', "%23")
}

/// Step key of a tool call: `turn:<n>/call:<escaped id>`, with `#<attempt>` appended from the
/// second attempt on. An empty call id becomes `-`; `%` and `#` in ids are percent-escaped.
pub fn call_step_key(turn: u32, call_id: &str, attempt: u32) -> String {
    let base = format!("turn:{turn}/call:{}", escape_call_id(call_id));
    if attempt >= 2 {
        format!("{base}#{attempt}")
    } else {
        base
    }
}

/// Inverse of [`call_step_key`]: `(turn, call id, attempt)`.
pub fn parse_call_step_key(key: &str) -> Result<(u32, String, u32)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^turn:(0|[1-9][0-9]*)/call:(.+)$").expect("static regex"));
    let bad = || NexuraError::Validation(format!("'{key}' is not an agent call step key."));
    let caps = re.captures(key).ok_or_else(bad)?;
    let turn: u32 = caps[1].parse().map_err(|_| bad())?;
    let mut rest = caps[2].to_string();
    let mut attempt = 1;
    if let Some((head, tail)) = rest.rsplit_once('#') {
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) && !tail.starts_with('0') {
            if let Ok(n) = tail.parse::<u32>() {
                if n >= 2 {
                    attempt = n;
                    rest = head.to_string();
                }
            }
        }
    }
    let id = if rest == "-" { String::new() } else { rest.replace("%23", "#").replace("%25", "%") };
    Ok((turn, id, attempt))
}

/// Validate a step key against the agent (`turn:<n>/model` or `turn:<n>/call:<id>`) and
/// workflow (`<name>#<n>[.<m>][[<i>]]`) grammars.
pub fn validate_step_key(key: &str) -> Result<()> {
    static AGENT: OnceLock<Regex> = OnceLock::new();
    static FLOW: OnceLock<Regex> = OnceLock::new();
    let agent = AGENT.get_or_init(|| Regex::new(r"^turn:(0|[1-9][0-9]*)/(?:model|call:.+)$").expect("static regex"));
    let flow = FLOW.get_or_init(|| Regex::new(r"^.+#(0|[1-9][0-9]*)(?:\.([1-9][0-9]*))?(?:\[(0|[1-9][0-9]*)\])?$").expect("static regex"));
    if agent.is_match(key) || flow.is_match(key) {
        Ok(())
    } else {
        Err(NexuraError::Validation(format!("Invalid step key '{key}'.")))
    }
}

/// `sha256_hex(compact_json([workspace_id, run_id, step_key, effect_index]))`.
pub fn effect_id_for(workspace_id: &str, run_id: &str, step_key: &str, effect_index: u32) -> String {
    let compact = serde_json::to_string(&json!([workspace_id, run_id, step_key, effect_index])).unwrap_or_default();
    sha256_hex(compact.as_bytes())
}

/// The idempotency key tools see: `"nx-" + effect_id[..32]`. Identical on every crash re-run
/// of the same step; a new attempt (`#2`) gets a new key.
pub fn idempotency_key_for(workspace_id: &str, run_id: &str, step_key: &str) -> String {
    format!("nx-{}", &effect_id_for(workspace_id, run_id, step_key, 0)[..32])
}

// ------------------------------------------------------------------------------- records

/// Progress of one effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectStatus {
    /// Dispatched, no result recorded.
    Pending,
    /// Finished and its result recorded.
    Confirmed,
    /// Outcome unknown (crash, timeout); needs a decision.
    Indeterminate,
    /// A person or reconcile hook decided the outcome.
    Resolved,
}

impl EffectStatus {
    /// Stored string form.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Confirmed => "confirmed",
            Self::Indeterminate => "indeterminate",
            Self::Resolved => "resolved",
        }
    }
}

/// How an indeterminate effect was resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectResolution {
    /// The action happened.
    Confirmed,
    /// The action did not happen (send it again).
    NotApplied,
    /// The action failed.
    Failed,
}

impl EffectResolution {
    /// Stored string form.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Confirmed => "confirmed",
            Self::NotApplied => "not_applied",
            Self::Failed => "failed",
        }
    }
}

fn default_dispatched() -> String {
    "dispatched".into()
}

/// What a run is about to do: committed *before* a non-pure tool starts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepIntent {
    /// Step key (`turn:<n>/call:<id>[#attempt]`).
    pub step_key: String,
    /// `RunInterruption::action_digest` of the call.
    pub payload_digest: String,
    /// `nx-<32 hex>` key the tool receives.
    pub idempotency_key: String,
    /// Recovery class the call was sent under.
    #[serde(default)]
    pub effect_class: ToolEffect,
    /// Approval consumed by this dispatch, if any.
    #[serde(default)]
    pub approval_id: Option<String>,
    /// Budget reservations linked to the step.
    #[serde(default)]
    pub reservation_ids: Vec<String>,
    /// Always `"dispatched"`.
    #[serde(default = "default_dispatched")]
    pub status: String,
}

impl StepIntent {
    /// An intent with the default `dispatched` status and no approval / reservations.
    pub fn new(step_key: impl Into<String>, payload_digest: impl Into<String>, idempotency_key: impl Into<String>, effect_class: ToolEffect) -> Self {
        Self {
            step_key: step_key.into(),
            payload_digest: payload_digest.into(),
            idempotency_key: idempotency_key.into(),
            effect_class,
            approval_id: None,
            reservation_ids: Vec::new(),
            status: default_dispatched(),
        }
    }
}

/// Final status of a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    /// The step produced a result.
    Completed,
    /// The step failed or its result is uncertain.
    Failed,
}

/// What a step produced: immutable once written.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepOutcome {
    /// Step key.
    pub step_key: String,
    /// `completed` or `failed`.
    pub status: StepStatus,
    /// The result (the tool's text as a JSON string).
    pub output: Value,
}

/// One external effect of a step and what is known about it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectRecord {
    /// Owning run.
    pub execution_id: ExecutionId,
    /// The intent that caused it.
    pub intent: StepIntent,
    /// Index within the step (always 0 for agent calls).
    #[serde(default)]
    pub effect_index: u32,
    /// Progress.
    pub status: EffectStatus,
    /// Present iff `status == Resolved`.
    #[serde(default)]
    pub resolution: Option<EffectResolution>,
    /// Result (text) or reason.
    #[serde(default)]
    pub result: Value,
    /// Who resolved it.
    #[serde(default)]
    pub resolved_by: Option<String>,
}

impl EffectRecord {
    /// A new pending effect for `intent` (effect index 0).
    pub fn pending(execution_id: ExecutionId, intent: StepIntent) -> Self {
        Self { execution_id, intent, effect_index: 0, status: EffectStatus::Pending, resolution: None, result: Value::Null, resolved_by: None }
    }
    /// Stable id of the effect.
    pub fn effect_id(&self) -> String {
        effect_id_for(&self.execution_id.workspace_id, &self.execution_id.run_id, &self.intent.step_key, self.effect_index)
    }
}

/// Answer of a tool's `reconcile` hook about a possibly applied effect.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ReconcileResult {
    /// The effect happened; `result` is what the tool would have returned.
    Applied {
        /// Result of the original call.
        result: Value,
    },
    /// The effect did not happen: running the call again is safe.
    NotApplied,
    /// Cannot tell: the run pauses (or fails) per `OnUncertain`.
    Unknown,
}

/// Kind of journaled run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionKind {
    /// An agent run.
    Agent,
    /// A workflow run.
    Workflow,
}

/// Journal status of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionStatus {
    /// A worker is (or was) executing it.
    Running,
    /// Stopped without finishing; recoverable.
    Interrupted,
    /// Waiting for a decision; holds no lease.
    Paused,
    /// Finished.
    Completed,
    /// Failed; terminal.
    Failed,
}

impl ExecutionStatus {
    /// Stored string form.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Interrupted => "interrupted",
            Self::Paused => "paused",
            Self::Completed => "completed",
            Self::Failed => "failed",
        }
    }
    /// Parse the stored form.
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "running" => Self::Running,
            "interrupted" => Self::Interrupted,
            "paused" => Self::Paused,
            "completed" => Self::Completed,
            "failed" => Self::Failed,
            other => return Err(NexuraError::Storage(format!("unknown execution status '{other}'"))),
        })
    }
    /// Completed or failed.
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed)
    }
}

/// A journaled run (one row of `nexura_exec_runs`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionRun {
    /// Identity.
    pub execution_id: ExecutionId,
    /// Digest of the agent definition the run started under.
    pub definition_digest: String,
    /// Free-form run state (`agent`, `pause_reason`, `pending_effects`, ...).
    pub state: Map<String, Value>,
    /// Kind.
    pub kind: ExecutionKind,
    /// Parent run, if nested.
    #[serde(default)]
    pub parent_run_id: Option<String>,
    /// Origin marker (`{"source": "sdk"}`).
    pub origin: Value,
    /// Status.
    pub status: ExecutionStatus,
    /// Opaque resume cursor.
    #[serde(default)]
    pub cursor: Option<String>,
    /// Journal row schema version.
    pub journal_schema_version: i64,
    /// State layout version.
    pub state_version: i64,
    /// Current lease owner.
    #[serde(default)]
    pub lease_owner: Option<String>,
    /// When the lease expires (store clock, unix seconds).
    #[serde(default)]
    pub lease_expires_at: Option<f64>,
    /// Fencing token; grows with every acquisition after expiry, never decreases.
    pub fencing_token: u64,
    /// Row revision (bumped by every write).
    pub revision: i64,
    /// Creation time (store clock).
    pub created_at: f64,
    /// Last write time (store clock).
    pub updated_at: f64,
}

impl ExecutionRun {
    /// The lease handle matching the row's current owner (None when free).
    pub fn lease(&self) -> Option<ExecutionLease> {
        Some(ExecutionLease {
            execution_id: self.execution_id.clone(),
            owner: self.lease_owner.clone()?,
            fencing_token: self.fencing_token,
            expires_at: self.lease_expires_at.unwrap_or(0.0),
        })
    }
}

/// Handle proving ownership of a run; every journal write is fenced by it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionLease {
    /// Run the lease is for.
    pub execution_id: ExecutionId,
    /// Owner string (`nx1.<host>.<pid>.<start>.<uuid>`).
    pub owner: String,
    /// Fencing token at acquisition.
    pub fencing_token: u64,
    /// Expiry as of the last renewal.
    pub expires_at: f64,
}

/// Intent or outcome to record in a commit.
#[derive(Debug, Clone, PartialEq)]
pub enum StepRecord {
    /// Intent recorded before the call starts.
    Intent(StepIntent),
    /// Outcome recorded after the call.
    Outcome(StepOutcome),
}

impl StepRecord {
    pub(crate) fn step_key(&self) -> &str {
        match self {
            Self::Intent(i) => &i.step_key,
            Self::Outcome(o) => &o.step_key,
        }
    }
}

/// The journal of one step.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ExecutionStep {
    /// Recorded intent.
    pub intent: Option<StepIntent>,
    /// Recorded outcome.
    pub outcome: Option<StepOutcome>,
}

/// One appended journal event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionEvent {
    /// Per-run sequence starting at 1.
    pub sequence: i64,
    /// `payload["type"]` or `custom`.
    pub event_type: String,
    /// The event object.
    pub payload: Value,
    /// Store clock.
    pub timestamp: f64,
}

/// A consistent read of one run.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionSnapshot {
    /// The run row.
    pub run: ExecutionRun,
    /// Steps by key.
    pub steps: BTreeMap<String, ExecutionStep>,
    /// Effects by effect id.
    pub effects: BTreeMap<String, EffectRecord>,
    /// Events in sequence order.
    pub events: Vec<ExecutionEvent>,
}

/// One fenced journal transaction.
#[derive(Debug, Clone, PartialEq)]
pub struct CommitRequest {
    /// New run state.
    pub state: Map<String, Value>,
    /// New cursor.
    pub cursor: Option<String>,
    /// New status (`paused`, `completed`, `failed` release the lease).
    pub status: ExecutionStatus,
    /// Intents / outcomes (immutable once written).
    pub steps: Vec<StepRecord>,
    /// Effect records (new ones must be pending; only pending -> confirmed/indeterminate).
    pub effects: Vec<EffectRecord>,
    /// Events appended with consecutive sequence numbers.
    pub events: Vec<Value>,
    /// Refuse unless the stored revision equals this.
    pub expected_revision: Option<i64>,
}

impl CommitRequest {
    /// A commit of `state` with status `running` and nothing else.
    pub fn new(state: Map<String, Value>) -> Self {
        Self { state, cursor: None, status: ExecutionStatus::Running, steps: Vec::new(), effects: Vec::new(), events: Vec::new(), expected_revision: None }
    }
}

/// Parameters of [`ExecutionStore::create`](super::ExecutionStore::create).
#[derive(Debug, Clone)]
pub struct CreateRun {
    /// Identity of the new run.
    pub execution_id: ExecutionId,
    /// Leasing owner.
    pub owner: String,
    /// Agent definition digest.
    pub definition_digest: String,
    /// Initial state.
    pub state: Map<String, Value>,
    /// Lease duration.
    pub ttl: std::time::Duration,
    /// Kind.
    pub kind: ExecutionKind,
    /// Parent run.
    pub parent_run_id: Option<String>,
    /// Origin; defaults to `{"source": "sdk"}`.
    pub origin: Option<Value>,
}

impl CreateRun {
    /// An agent run with default origin and no parent.
    pub fn agent(execution_id: ExecutionId, owner: impl Into<String>, definition_digest: impl Into<String>, state: Map<String, Value>, ttl: std::time::Duration) -> Self {
        Self {
            execution_id,
            owner: owner.into(),
            definition_digest: definition_digest.into(),
            state,
            ttl,
            kind: ExecutionKind::Agent,
            parent_run_id: None,
            origin: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_keys_escape_and_parse() {
        assert_eq!(call_step_key(2, "abc", 1), "turn:2/call:abc");
        assert_eq!(call_step_key(2, "abc", 2), "turn:2/call:abc#2");
        assert_eq!(call_step_key(0, "", 1), "turn:0/call:-");
        assert_eq!(call_step_key(1, "a#b%c", 1), "turn:1/call:a%23b%25c");
        for (turn, id, attempt) in [(3u32, "x", 1u32), (1, "a#b%c", 4), (0, "", 1), (7, "id#2", 1), (7, "id#2", 3)] {
            let key = call_step_key(turn, id, attempt);
            assert_eq!(parse_call_step_key(&key).unwrap(), (turn, id.to_string(), attempt), "{key}");
        }
        assert!(parse_call_step_key("turn:1/model").is_err());
        assert!(validate_step_key("turn:1/model").is_ok());
        assert!(validate_step_key("turn:1/call:x#2").is_ok());
        assert!(validate_step_key("node#3.2[1]").is_ok());
        assert!(validate_step_key("garbage").is_err());
    }

    #[test]
    fn idempotency_key_format_and_stability() {
        let k = idempotency_key_for("default", "run-1", "turn:1/call:c1");
        assert!(k.starts_with("nx-") && k.len() == 35 && k[3..].bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(k, idempotency_key_for("default", "run-1", "turn:1/call:c1"));
        assert_ne!(k, idempotency_key_for("default", "run-1", "turn:1/call:c1#2"));
        assert_ne!(k, idempotency_key_for("other", "run-1", "turn:1/call:c1"));
        let compact = r#"["default","run-1","turn:1/call:c1",0]"#;
        assert_eq!(effect_id_for("default", "run-1", "turn:1/call:c1", 0), sha256_hex(compact.as_bytes()));
        assert_eq!(&effect_id_for("default", "run-1", "turn:1/call:c1", 0)[..32], &k[3..]);
    }

    #[test]
    fn lease_error_predicates() {
        assert!(is_lease_lost(&lease_lost("x")) && !is_checkpoint_lease_lost(&lease_lost("x")));
        assert!(is_checkpoint_lease_lost(&checkpoint_lease_lost("x")) && is_any_lease_lost(&checkpoint_lease_lost("x")));
        assert!(!is_any_lease_lost(&NexuraError::Conflict("other".into())));
    }

    #[test]
    fn reconcile_result_json_uses_status_discriminator() {
        let v = serde_json::to_value(ReconcileResult::Applied { result: json!("r") }).unwrap();
        assert_eq!(v, json!({"status": "applied", "result": "r"}));
        assert_eq!(serde_json::to_value(ReconcileResult::NotApplied).unwrap(), json!({"status": "not_applied"}));
        let back: ReconcileResult = serde_json::from_value(json!({"status": "unknown"})).unwrap();
        assert_eq!(back, ReconcileResult::Unknown);
    }
}
