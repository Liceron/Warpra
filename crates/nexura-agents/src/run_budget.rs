//! Run-scoped budgets and the settlement of their reservations across a crash or takeover
//! (spec 6.4 / 6.5; Python `usage/linkage.py`, `usage/recovery.py`).
//!
//! A process that dies between admitting a model or tool call and settling it leaves a
//! *reservation* open: it keeps counting against the allowance and nothing ends it. This module
//! gives a budget what it needs to be cleaned up:
//!
//! * [`RunBudget`]: a [`Budget`] that belongs to a scope (`workspace_id`, `run_id`), can link a
//!   reservation to the run step it was made for, list its open reservations and end one. Give it
//!   to a runner with [`RunnerBuilder::run_budget`](crate::RunnerBuilder::run_budget). Core's
//!   plain `Budget` cannot be swept, so it keeps working through `RunConfig.exec` as before (both
//!   may be set: a call must be admitted by both).
//! * [`DispatchFrame`] / [`dispatch_scope`]: the runner opens a scope around every model call and
//!   tool call; reservations made inside record the scope (`metadata["execution"]` and friends),
//!   including those a tool makes through its `ExecutionContext` (sub-agents).
//! * [`settle_run_reservations`]: what a new owner does before any step runs, and what a run does
//!   when it ends: a reservation of a step that was (or may have been) dispatched is settled as
//!   *unknown usage at its estimate*, one whose step wrote no intent never dispatched and is
//!   *released* without charge. Nothing is refunded on time alone, and a second settlement of the
//!   same reservation is a no-op (the first stands).
//! * The run's journal state records `budget_scope`: a run started under a scope is continued
//!   (resume, recover) only under a runner that has a `RunBudget` (fail closed); a different
//!   scope continues with a `custom` event `budget_scope_changed`.
//!
//! [`InMemoryRunBudget`] is a complete in-process implementation (token allowance, reservations,
//! ledger inspection); a persistent budget (SQLite, Postgres) implements the same trait.
//!
//! Scopes are task-local like hook inheritance: work moved to a `tokio::spawn`ed task loses the
//! current scope (wrap it with [`dispatch_scope`] and the saved path to keep it).

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{Budget, NexuraError, ReservationId, Result, Usage};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::durable::ExecutionStep;
use crate::events::now_secs;

// ------------------------------------------------------------------------------- linkage

/// One step of one run that budget reservations are made for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DispatchFrame {
    /// Workspace of the run.
    pub workspace_id: String,
    /// Run id.
    pub run_id: String,
    /// Step key (`turn:<n>/model`, `turn:<n>/call:<id>`, or `run` outside any step).
    pub step_key: String,
    /// The dispatcher commits a step intent before the step dispatches (a non-pure tool call on a
    /// journaled run): "no intent in the journal" then proves the step never dispatched. Model
    /// calls and pure steps write no intent: their reservation is taken right before the request,
    /// so it may have been billed.
    pub tracked: bool,
    /// Fencing token of the lease of the owner that dispatched (`None`: no lease). A terminal
    /// sweep ends only reservations made under a token no newer than its own.
    pub fencing_token: Option<u64>,
}

impl DispatchFrame {
    /// A frame (workspace defaults to `default` when empty).
    pub fn new(workspace_id: impl Into<String>, run_id: impl Into<String>, step_key: impl Into<String>, tracked: bool, fencing_token: Option<u64>) -> Self {
        let ws: String = workspace_id.into();
        Self { workspace_id: if ws.is_empty() { crate::durable::DEFAULT_WORKSPACE.to_string() } else { ws }, run_id: run_id.into(), step_key: step_key.into(), tracked, fencing_token }
    }

    /// The JSON form stored in reservation metadata.
    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("workspace_id".into(), self.workspace_id.clone().into());
        m.insert("run_id".into(), self.run_id.clone().into());
        m.insert("step_key".into(), self.step_key.clone().into());
        m.insert("tracked".into(), self.tracked.into());
        if let Some(t) = self.fencing_token {
            m.insert("fencing_token".into(), t.into());
        }
        Value::Object(m)
    }

    /// Parse the stored form; anything malformed is `None`.
    pub fn from_value(v: &Value) -> Option<Self> {
        let o = v.as_object()?;
        let text = |k: &str| o.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
        Some(Self {
            workspace_id: text("workspace_id")?,
            run_id: text("run_id")?,
            step_key: text("step_key")?,
            tracked: o.get("tracked").and_then(Value::as_bool) == Some(true),
            fencing_token: o.get("fencing_token").and_then(Value::as_u64),
        })
    }
}

tokio::task_local! {
    static DISPATCH_PATH: Vec<DispatchFrame>;
}

/// The enclosing dispatch scopes, outermost first (one per run).
pub fn current_dispatch_path() -> Vec<DispatchFrame> {
    DISPATCH_PATH.try_with(Clone::clone).unwrap_or_default()
}

/// Run `fut` inside a dispatch scope: reservations made inside are linked to `frame`. A run
/// appears once on the path: a step of a run already on it replaces that run's entry.
pub async fn dispatch_scope<F: Future>(frame: DispatchFrame, fut: F) -> F::Output {
    let mut path: Vec<DispatchFrame> = current_dispatch_path().into_iter().filter(|f| (&f.workspace_id, &f.run_id) != (&frame.workspace_id, &frame.run_id)).collect();
    path.push(frame);
    DISPATCH_PATH.scope(path, fut).await
}

/// Run `fut` with exactly `path` as the dispatch path (to carry a scope into a spawned task).
pub async fn with_dispatch_path<F: Future>(path: Vec<DispatchFrame>, fut: F) -> F::Output {
    DISPATCH_PATH.scope(path, fut).await
}

/// Reservation metadata with the dispatch `path` recorded (`execution`, `execution_workspace_id`,
/// `execution_run_id`, `step_key`); unchanged when the path is empty or already recorded.
pub fn link_metadata(mut metadata: Map<String, Value>, path: &[DispatchFrame]) -> Map<String, Value> {
    let Some(inner) = path.last() else { return metadata };
    if metadata.contains_key("execution") {
        return metadata;
    }
    metadata.insert("execution".into(), Value::Array(path.iter().map(DispatchFrame::to_value).collect()));
    metadata.insert("execution_workspace_id".into(), inner.workspace_id.clone().into());
    metadata.insert("execution_run_id".into(), inner.run_id.clone().into());
    metadata.insert("step_key".into(), inner.step_key.clone().into());
    metadata
}

/// The dispatch path recorded on a reservation (empty when it has none).
pub fn frames_of(metadata: &Map<String, Value>) -> Vec<DispatchFrame> {
    metadata.get("execution").and_then(Value::as_array).map(|a| a.iter().filter_map(DispatchFrame::from_value).collect()).unwrap_or_default()
}

// ------------------------------------------------------------------------------- the trait

/// The scope a [`RunBudget`] belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetScope {
    /// Workspace (tenant).
    pub workspace_id: String,
    /// Run (or other unit) whose allowance this is.
    pub run_id: String,
}

impl BudgetScope {
    /// The JSON form kept in the run's journal state (`budget_scope`).
    pub fn to_value(&self) -> Value {
        json!({"workspace_id": self.workspace_id, "run_id": self.run_id})
    }

    /// Parse the journal form.
    pub fn from_value(v: &Value) -> Option<Self> {
        serde_json::from_value(v.clone()).ok()
    }
}

/// A reservation that is neither committed nor released.
#[derive(Debug, Clone, PartialEq)]
pub struct OpenReservation {
    /// Reservation id.
    pub reservation_id: String,
    /// The scope of the budget that made it.
    pub scope: BudgetScope,
    /// Creation time (unix seconds).
    pub created_at: f64,
    /// Metadata, including the dispatch path ([`frames_of`]).
    pub metadata: Map<String, Value>,
}

/// How an open reservation ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ReservationAction {
    /// Committed as unknown usage at the reservation's estimate (tokens and cost).
    SettledUnknown,
    /// Released without charge.
    Released,
}

/// A budget scoped to a run whose reservations can be linked to steps and swept after a crash.
///
/// Implementations must make [`end_reservation`](Self::end_reservation) idempotent: ending a
/// reservation that is already committed or released changes nothing and returns `Ok(false)`
/// (the first settlement stands, so a stale owner settling late never double-charges).
#[async_trait]
pub trait RunBudget: Budget {
    /// The scope this budget belongs to.
    fn scope(&self) -> BudgetScope;
    /// Record the dispatch path on a reservation that `admit` just made (`link_metadata`).
    async fn link_reservation(&self, reservation: &ReservationId, metadata: Map<String, Value>) -> Result<()>;
    /// Every active or expired reservation of this budget's ledger (expired ones still count as
    /// reserved: time alone never proves a call was not billed).
    async fn open_reservations(&self) -> Result<Vec<OpenReservation>>;
    /// End one open reservation; `note` is recorded with the entry. `Ok(true)` when this call
    /// ended it.
    async fn end_reservation(&self, reservation_id: &str, action: ReservationAction, note: Map<String, Value>) -> Result<bool>;
}

/// What recovery (or a run's end) did with one open reservation.
#[derive(Debug, Clone, PartialEq)]
pub struct ReservationSettlement {
    /// Reservation id.
    pub reservation_id: String,
    /// What happened to it.
    pub action: ReservationAction,
    /// The step it was made for, when linked.
    pub step_key: Option<String>,
    /// Why.
    pub reason: String,
}

/// Options of [`settle_run_reservations`].
#[derive(Debug, Clone)]
pub struct SweepOptions {
    /// Also end reservations without a dispatch path whose budget scope is this run.
    pub include_unlinked: bool,
    /// `"takeover"` or `"terminal"` (recorded on the entries).
    pub context: String,
    /// A terminal sweep by a lease holder: end only reservations made under a token no newer
    /// than this (a stale owner never ends the new owner's in-flight reservations).
    pub max_fencing_token: Option<u64>,
    /// With `max_fencing_token`: unlinked reservations are ended only when created before this
    /// moment (the sweep owner's last lease confirmation). A takeover passes `None` for both and
    /// ends everything.
    pub unlinked_before: Option<f64>,
}

impl SweepOptions {
    /// A takeover sweep: every open reservation of the run.
    pub fn takeover(include_unlinked: bool) -> Self {
        Self { include_unlinked, context: "takeover".into(), max_fencing_token: None, unlinked_before: None }
    }

    /// A terminal sweep fenced by the owner's token and the time its lease was last confirmed.
    pub fn terminal(include_unlinked: bool, max_fencing_token: Option<u64>, unlinked_before: Option<f64>) -> Self {
        Self { include_unlinked, context: "terminal".into(), max_fencing_token, unlinked_before }
    }
}

fn frame_of_run<'a>(frames: &'a [DispatchFrame], workspace_id: &str, run_id: &str) -> Option<&'a DispatchFrame> {
    frames.iter().find(|f| f.workspace_id == workspace_id && f.run_id == run_id)
}

/// The open reservations that belong to the run `(workspace_id, run_id)`: those whose dispatch
/// path names it, plus (with `include_unlinked`) path-less ones whose budget scope is the run.
/// Oldest first.
pub fn reservations_of_run(all: Vec<OpenReservation>, workspace_id: &str, run_id: &str, include_unlinked: bool) -> Vec<OpenReservation> {
    let mut found: Vec<OpenReservation> = all
        .into_iter()
        .filter(|r| {
            let frames = frames_of(&r.metadata);
            if frames.is_empty() {
                include_unlinked && r.scope.workspace_id == workspace_id && r.scope.run_id == run_id
            } else {
                frame_of_run(&frames, workspace_id, run_id).is_some()
            }
        })
        .collect();
    found.sort_by(|a, b| a.created_at.total_cmp(&b.created_at).then_with(|| a.reservation_id.cmp(&b.reservation_id)));
    found
}

/// What to do with one open reservation of a run, from its dispatch frame and the run's journal.
///
/// * no frame for the run: settled as unknown ("unlinked reservation of the run's budget scope");
/// * an untracked step (model call, pure step): settled as unknown, it was taken right before the
///   request;
/// * a tracked step and no journal: settled as unknown, nothing proves it did not dispatch;
/// * a tracked step with an intent: settled as unknown (with or without an outcome);
/// * a tracked step without an intent: released, it never dispatched.
pub fn decide_reservation(res: &OpenReservation, workspace_id: &str, run_id: &str, steps: Option<&BTreeMap<String, ExecutionStep>>) -> (ReservationAction, Option<String>, String) {
    let frames = frames_of(&res.metadata);
    let Some(frame) = frame_of_run(&frames, workspace_id, run_id) else {
        return (ReservationAction::SettledUnknown, None, "unlinked reservation of the run's budget scope".into());
    };
    let key = Some(frame.step_key.clone());
    if !frame.tracked {
        return (ReservationAction::SettledUnknown, key, "taken at admission right before dispatch (model call or pure step, no intent)".into());
    }
    let Some(steps) = steps else {
        return (ReservationAction::SettledUnknown, key, "no execution journal to prove no dispatch".into());
    };
    match steps.get(&frame.step_key) {
        Some(step) if step.intent.is_some() => {
            if step.outcome.is_none() {
                (ReservationAction::SettledUnknown, key, "intent dispatched without an outcome".into())
            } else {
                (ReservationAction::SettledUnknown, key, "step finished but its settlement was lost".into())
            }
        }
        _ => (ReservationAction::Released, key, "no step intent: never dispatched".into()),
    }
}

/// End every open reservation of the execution `(workspace_id, run_id)` in `budget`. `steps` is the
/// run's journal steps, or `None` for a run without a journal. A reservation already settled
/// meanwhile (by its original owner) is left as it is.
pub async fn settle_run_reservations(
    budget: &dyn RunBudget,
    workspace_id: &str,
    run_id: &str,
    steps: Option<&BTreeMap<String, ExecutionStep>>,
    opts: &SweepOptions,
) -> Result<Vec<ReservationSettlement>> {
    let mut done = Vec::new();
    for res in reservations_of_run(budget.open_reservations().await?, workspace_id, run_id, opts.include_unlinked) {
        if let Some(max) = opts.max_fencing_token {
            match frame_of_run(&frames_of(&res.metadata), workspace_id, run_id) {
                None => {
                    if opts.unlinked_before.is_none_or(|t| res.created_at >= t) {
                        continue; // left to a takeover
                    }
                }
                Some(f) if f.fencing_token.is_some_and(|t| t > max) => continue, // a newer owner's: not ours to end
                Some(_) => {}
            }
        }
        let (action, step_key, reason) = decide_reservation(&res, workspace_id, run_id, steps);
        let mut note = Map::new();
        note.insert("settled_by".into(), format!("execution_{}", opts.context).into());
        note.insert("settlement_reason".into(), reason.clone().into());
        note.insert("execution_run_id".into(), run_id.into());
        if budget.end_reservation(&res.reservation_id, action, note).await? {
            done.push(ReservationSettlement { reservation_id: res.reservation_id, action, step_key, reason });
        }
    }
    Ok(done)
}

/// The combined budget the runner hands to models and tools: it admits through the run budget
/// (linking the reservation to the current dispatch path) and through an extra plain budget.
pub(crate) struct LinkedBudget {
    pub run: Arc<dyn RunBudget>,
    pub extra: Option<Arc<dyn Budget>>,
}

const ID_SEPARATOR: char = '\u{1f}';

#[async_trait]
impl Budget for LinkedBudget {
    async fn admit(&self, model_id: &str, estimated_tokens: u64, operation: &str) -> Result<ReservationId> {
        let id = self.run.admit(model_id, estimated_tokens, operation).await?;
        let path = current_dispatch_path();
        if !path.is_empty() {
            if let Err(e) = self.run.link_reservation(&id, link_metadata(Map::new(), &path)).await {
                let mut note = Map::new();
                note.insert("settled_by".into(), "execution_admission".into());
                let _ = self.run.end_reservation(&id.0, ReservationAction::Released, note).await;
                return Err(e);
            }
        }
        let Some(extra) = &self.extra else { return Ok(id) };
        match extra.admit(model_id, estimated_tokens, operation).await {
            Ok(other) => Ok(ReservationId(format!("{}{ID_SEPARATOR}{}", id.0, other.0))),
            Err(e) => {
                // refused before dispatch: nothing to charge
                let mut note = Map::new();
                note.insert("settled_by".into(), "execution_admission".into());
                let _ = self.run.end_reservation(&id.0, ReservationAction::Released, note).await;
                Err(e)
            }
        }
    }

    async fn settle(&self, reservation: ReservationId, model_id: &str, usage: Option<&Usage>, failed: bool) -> Result<()> {
        match (&self.extra, reservation.0.split_once(ID_SEPARATOR)) {
            (Some(extra), Some((a, b))) => {
                let first = self.run.settle(ReservationId(a.to_string()), model_id, usage, failed).await;
                let second = extra.settle(ReservationId(b.to_string()), model_id, usage, failed).await;
                first.and(second)
            }
            _ => self.run.settle(reservation, model_id, usage, failed).await,
        }
    }
}

// ------------------------------------------------------------------------------- in memory

/// Where a reservation of an [`InMemoryRunBudget`] stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReservationState {
    /// Admitted, not settled.
    Active,
    /// Settled (reported usage, or the estimate for unknown usage and failed calls).
    Committed,
    /// Released without charge.
    Released,
}

/// A reservation of an [`InMemoryRunBudget`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReservationRecord {
    /// `res_<32 hex>`.
    pub id: String,
    /// Model it was admitted for.
    pub model_id: String,
    /// Estimated tokens.
    pub estimated_tokens: u64,
    /// State.
    pub state: ReservationState,
    /// Tokens charged once committed.
    pub charged_tokens: u64,
    /// `true` when the charge is the estimate because usage was unknown.
    pub usage_unknown: bool,
    /// Creation time.
    pub created_at: f64,
    /// Metadata (dispatch path, settlement notes).
    pub metadata: Map<String, Value>,
}

/// An in-process [`RunBudget`] with a token allowance: a call is admitted while
/// `committed + reserved + estimate <= max_tokens`. Failed calls and calls with unreported usage
/// are charged their estimate (a call that failed in flight may have been billed). Share it
/// between runner instances in one process (`Arc`) to see the effect of a takeover; a persistent
/// budget implements [`RunBudget`] over a database.
pub struct InMemoryRunBudget {
    scope: BudgetScope,
    max_tokens: Option<u64>,
    state: Mutex<BTreeMap<String, ReservationRecord>>,
}

impl InMemoryRunBudget {
    /// A budget for `scope`, with an optional token allowance.
    pub fn new(workspace_id: impl Into<String>, run_id: impl Into<String>, max_tokens: Option<u64>) -> Arc<Self> {
        Arc::new(Self { scope: BudgetScope { workspace_id: workspace_id.into(), run_id: run_id.into() }, max_tokens, state: Mutex::new(BTreeMap::new()) })
    }

    /// Every reservation made so far, oldest first.
    pub fn reservations(&self) -> Vec<ReservationRecord> {
        let mut v: Vec<ReservationRecord> = self.state.lock().values().cloned().collect();
        v.sort_by(|a, b| a.created_at.total_cmp(&b.created_at).then_with(|| a.id.cmp(&b.id)));
        v
    }

    /// One reservation.
    pub fn reservation(&self, id: &str) -> Option<ReservationRecord> {
        self.state.lock().get(id).cloned()
    }

    /// Tokens charged by committed reservations.
    pub fn spent_tokens(&self) -> u64 {
        self.state.lock().values().filter(|r| r.state == ReservationState::Committed).map(|r| r.charged_tokens).sum()
    }

    /// Tokens held by active reservations.
    pub fn reserved_tokens(&self) -> u64 {
        self.state.lock().values().filter(|r| r.state == ReservationState::Active).map(|r| r.estimated_tokens).sum()
    }
}

#[async_trait]
impl Budget for InMemoryRunBudget {
    async fn admit(&self, model_id: &str, estimated_tokens: u64, operation: &str) -> Result<ReservationId> {
        if model_id.is_empty() || estimated_tokens == 0 {
            return Err(NexuraError::BudgetExceeded("Budget admission refused: model or token estimate is unavailable.".into()));
        }
        let mut s = self.state.lock();
        if let Some(max) = self.max_tokens {
            let used: u64 = s.values().map(|r| match r.state {
                ReservationState::Active => r.estimated_tokens,
                ReservationState::Committed => r.charged_tokens,
                ReservationState::Released => 0,
            }).sum();
            if used + estimated_tokens > max {
                return Err(NexuraError::BudgetExceeded(format!(
                    "Run '{}' token limit exceeded: {} + {estimated_tokens} > {max} ({operation}).",
                    self.scope.run_id, used
                )));
            }
        }
        let id = format!("res_{}", uuid::Uuid::new_v4().simple());
        s.insert(
            id.clone(),
            ReservationRecord {
                id: id.clone(),
                model_id: model_id.to_string(),
                estimated_tokens,
                state: ReservationState::Active,
                charged_tokens: 0,
                usage_unknown: false,
                created_at: now_secs(),
                metadata: Map::new(),
            },
        );
        Ok(ReservationId(id))
    }

    async fn settle(&self, reservation: ReservationId, _model_id: &str, usage: Option<&Usage>, failed: bool) -> Result<()> {
        let mut s = self.state.lock();
        let Some(r) = s.get_mut(&reservation.0) else { return Err(NexuraError::NotFound(format!("reservation '{}'", reservation.0))) };
        if r.state != ReservationState::Active {
            return Ok(()); // idempotent: the first settlement stands
        }
        let reported = usage.and_then(|u| u.total_tokens.or_else(|| u.prompt_tokens.zip(u.completion_tokens).map(|(p, c)| p + c)));
        r.state = ReservationState::Committed;
        match (failed, reported) {
            (false, Some(t)) => r.charged_tokens = t,
            // failed in flight, or usage not reported: it may have been billed, so the estimate stands
            _ => {
                r.charged_tokens = r.estimated_tokens;
                r.usage_unknown = true;
            }
        }
        Ok(())
    }
}

#[async_trait]
impl RunBudget for InMemoryRunBudget {
    fn scope(&self) -> BudgetScope {
        self.scope.clone()
    }

    async fn link_reservation(&self, reservation: &ReservationId, metadata: Map<String, Value>) -> Result<()> {
        let mut s = self.state.lock();
        let r = s.get_mut(&reservation.0).ok_or_else(|| NexuraError::NotFound(format!("reservation '{}'", reservation.0)))?;
        r.metadata.extend(metadata);
        Ok(())
    }

    async fn open_reservations(&self) -> Result<Vec<OpenReservation>> {
        Ok(self
            .state
            .lock()
            .values()
            .filter(|r| r.state == ReservationState::Active)
            .map(|r| OpenReservation { reservation_id: r.id.clone(), scope: self.scope.clone(), created_at: r.created_at, metadata: r.metadata.clone() })
            .collect())
    }

    async fn end_reservation(&self, reservation_id: &str, action: ReservationAction, note: Map<String, Value>) -> Result<bool> {
        let mut s = self.state.lock();
        let Some(r) = s.get_mut(reservation_id) else { return Ok(false) };
        if r.state != ReservationState::Active {
            return Ok(false);
        }
        match action {
            ReservationAction::Released => r.state = ReservationState::Released,
            ReservationAction::SettledUnknown => {
                r.state = ReservationState::Committed;
                r.charged_tokens = r.estimated_tokens;
                r.usage_unknown = true;
            }
        }
        r.metadata.extend(note);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::durable::{StepIntent, StepOutcome, StepStatus};
    use nexura_core::ToolEffect;

    fn frame(step: &str, tracked: bool, token: Option<u64>) -> DispatchFrame {
        DispatchFrame::new("ws", "run-1", step, tracked, token)
    }

    fn open(id: &str, frames: &[DispatchFrame], scope_run: &str, created: f64) -> OpenReservation {
        let mut metadata = Map::new();
        if !frames.is_empty() {
            metadata = link_metadata(metadata, frames);
        }
        OpenReservation { reservation_id: id.into(), scope: BudgetScope { workspace_id: "ws".into(), run_id: scope_run.into() }, created_at: created, metadata }
    }

    fn step(intent: bool, outcome: bool) -> ExecutionStep {
        ExecutionStep {
            intent: intent.then(|| StepIntent::new("k", "d", "nx-1", ToolEffect::NonIdempotent)),
            outcome: outcome.then(|| StepOutcome { step_key: "k".into(), status: StepStatus::Completed, output: json!("ok") }),
        }
    }

    #[test]
    fn frames_round_trip_and_reject_malformed_input() {
        let f = frame("turn:1/call:c", true, Some(3));
        assert_eq!(DispatchFrame::from_value(&f.to_value()), Some(f.clone()));
        assert_eq!(DispatchFrame::new("", "r", "s", false, None).workspace_id, "default");
        for bad in [json!(null), json!({"workspace_id": "w"}), json!({"workspace_id": "", "run_id": "r", "step_key": "s"}), json!([1])] {
            assert_eq!(DispatchFrame::from_value(&bad), None, "{bad}");
        }
        let md = link_metadata(Map::new(), &[frame("run", false, None), DispatchFrame::new("ws2", "child", "turn:1/model", false, Some(2))]);
        assert_eq!(md["execution_run_id"], json!("child"));
        assert_eq!(md["execution_workspace_id"], json!("ws2"));
        assert_eq!(md["step_key"], json!("turn:1/model"));
        assert_eq!(frames_of(&md).len(), 2);
        assert_eq!(link_metadata(md.clone(), &[frame("other", true, None)]), md, "an existing path is kept");
        assert_eq!(link_metadata(Map::new(), &[]), Map::new());
    }

    #[tokio::test]
    async fn dispatch_scopes_nest_and_replace_the_same_run() {
        assert!(current_dispatch_path().is_empty());
        dispatch_scope(frame("run", false, None), async {
            assert_eq!(current_dispatch_path().len(), 1);
            dispatch_scope(frame("turn:1/model", false, Some(1)), async {
                let p = current_dispatch_path();
                assert_eq!(p.len(), 1, "the same run appears once");
                assert_eq!(p[0].step_key, "turn:1/model");
                dispatch_scope(DispatchFrame::new("ws", "child", "turn:1/model", false, None), async {
                    assert_eq!(current_dispatch_path().iter().map(|f| f.run_id.as_str()).collect::<Vec<_>>(), vec!["run-1", "child"]);
                })
                .await;
            })
            .await;
            assert_eq!(current_dispatch_path()[0].step_key, "run", "the scope ends with its future");
        })
        .await;
        assert!(current_dispatch_path().is_empty());
    }

    #[test]
    fn a_reservation_belongs_to_the_run_its_path_names() {
        let mine = open("a", &[frame("turn:1/model", false, None)], "other", 2.0);
        let nested = open("b", &[DispatchFrame::new("ws", "parent", "s", false, None), frame("turn:2/model", false, None)], "x", 1.0);
        let theirs = open("c", &[DispatchFrame::new("ws", "run-2", "s", false, None)], "run-1", 0.5);
        let unlinked_own = open("d", &[], "run-1", 3.0);
        let unlinked_other = open("e", &[], "run-9", 3.5);
        let all = vec![mine, nested, theirs, unlinked_own, unlinked_other];
        let ids = |v: Vec<OpenReservation>| v.into_iter().map(|r| r.reservation_id).collect::<Vec<_>>();
        assert_eq!(ids(reservations_of_run(all.clone(), "ws", "run-1", false)), vec!["b", "a"], "oldest first, no unlinked");
        assert_eq!(ids(reservations_of_run(all.clone(), "ws", "run-1", true)), vec!["b", "a", "d"]);
        assert_eq!(ids(reservations_of_run(all, "other-ws", "run-1", true)), Vec::<String>::new());
    }

    #[test]
    fn every_branch_of_the_settlement_decision() {
        let steps: BTreeMap<String, ExecutionStep> = [("dispatched".to_string(), step(true, false)), ("finished".to_string(), step(true, true)), ("outcome-only".to_string(), step(false, true))].into();
        let res = |f: DispatchFrame| open("r", &[f], "run-1", 1.0);
        // unlinked
        let (a, k, why) = decide_reservation(&open("r", &[], "run-1", 1.0), "ws", "run-1", Some(&steps));
        assert_eq!((a, k, why.as_str()), (ReservationAction::SettledUnknown, None, "unlinked reservation of the run's budget scope"));
        // untracked: model call / pure step
        let (a, k, why) = decide_reservation(&res(frame("turn:1/model", false, None)), "ws", "run-1", Some(&steps));
        assert_eq!((a, k.as_deref()), (ReservationAction::SettledUnknown, Some("turn:1/model")));
        assert!(why.contains("right before dispatch"));
        // tracked without a journal
        let (a, _, why) = decide_reservation(&res(frame("dispatched", true, None)), "ws", "run-1", None);
        assert_eq!(a, ReservationAction::SettledUnknown);
        assert_eq!(why, "no execution journal to prove no dispatch");
        // tracked with an intent: dispatched or finished
        let (a, _, why) = decide_reservation(&res(frame("dispatched", true, None)), "ws", "run-1", Some(&steps));
        assert_eq!((a, why.as_str()), (ReservationAction::SettledUnknown, "intent dispatched without an outcome"));
        let (a, _, why) = decide_reservation(&res(frame("finished", true, None)), "ws", "run-1", Some(&steps));
        assert_eq!((a, why.as_str()), (ReservationAction::SettledUnknown, "step finished but its settlement was lost"));
        // tracked without an intent (also an outcome without an intent, and an unknown key): never dispatched
        for key in ["absent", "outcome-only"] {
            let (a, k, why) = decide_reservation(&res(frame(key, true, None)), "ws", "run-1", Some(&steps));
            assert_eq!((a, k.as_deref(), why.as_str()), (ReservationAction::Released, Some(key), "no step intent: never dispatched"));
        }
    }

    #[tokio::test]
    async fn a_sweep_ends_what_it_should_once_and_respects_fencing() {
        let budget = InMemoryRunBudget::new("ws", "run-1", Some(1000));
        let mk = |step: &str, tracked: bool, token: Option<u64>| {
            let budget = budget.clone();
            let f = frame(step, tracked, token);
            async move {
                let id = budget.admit("m", 100, "t").await.unwrap();
                budget.link_reservation(&id, link_metadata(Map::new(), &[f])).await.unwrap();
                id.0
            }
        };
        let model = mk("turn:1/model", false, Some(1)).await;
        let sent = mk("turn:1/call:a", true, Some(1)).await;
        let unsent = mk("turn:1/call:b", true, Some(1)).await;
        let newer = mk("turn:2/model", false, Some(2)).await;
        let loose = budget.admit("m", 100, "t").await.unwrap().0;
        let steps: BTreeMap<String, ExecutionStep> = [("turn:1/call:a".to_string(), step(true, false))].into();
        assert_eq!(budget.reserved_tokens(), 500);

        // a terminal sweep by the owner of token 1 leaves the newer owner's reservation and, because it
        // was created after the lease confirmation, the unlinked one
        let done = settle_run_reservations(&*budget, "ws", "run-1", Some(&steps), &SweepOptions::terminal(true, Some(1), Some(0.0))).await.unwrap();
        let mut got: Vec<(String, ReservationAction)> = done.iter().map(|d| (d.reservation_id.clone(), d.action)).collect();
        got.sort();
        let mut want = vec![(model.clone(), ReservationAction::SettledUnknown), (sent.clone(), ReservationAction::SettledUnknown), (unsent.clone(), ReservationAction::Released)];
        want.sort();
        assert_eq!(got, want);
        assert_eq!(budget.reservation(&newer).unwrap().state, ReservationState::Active);
        assert_eq!(budget.reservation(&loose).unwrap().state, ReservationState::Active);
        assert_eq!(budget.reservation(&unsent).unwrap().state, ReservationState::Released);
        assert_eq!(budget.reservation(&sent).unwrap().charged_tokens, 100, "settled as unknown usage at the estimate");
        assert_eq!(budget.reservation(&sent).unwrap().metadata["settled_by"], json!("execution_terminal"));
        assert_eq!(budget.spent_tokens(), 200);

        // a takeover then ends everything left, including the unlinked reservation of the run's own scope
        let done = settle_run_reservations(&*budget, "ws", "run-1", Some(&steps), &SweepOptions::takeover(true)).await.unwrap();
        assert_eq!(done.len(), 2);
        assert_eq!(budget.reserved_tokens(), 0);
        assert_eq!(budget.spent_tokens(), 400);
        // idempotent: nothing is left, and a late stale settlement changes nothing
        assert!(settle_run_reservations(&*budget, "ws", "run-1", Some(&steps), &SweepOptions::takeover(true)).await.unwrap().is_empty());
        assert!(!budget.end_reservation(&sent, ReservationAction::Released, Map::new()).await.unwrap());
        assert_eq!(budget.reservation(&sent).unwrap().state, ReservationState::Committed);
        // an unlinked reservation is not touched without include_unlinked, and a terminal sweep leaves it to a takeover
        let again = budget.admit("m", 50, "t").await.unwrap().0;
        assert!(settle_run_reservations(&*budget, "ws", "run-1", None, &SweepOptions::takeover(false)).await.unwrap().is_empty());
        assert!(settle_run_reservations(&*budget, "ws", "run-1", None, &SweepOptions::terminal(true, Some(1), None)).await.unwrap().is_empty());
        assert_eq!(budget.reservation(&again).unwrap().state, ReservationState::Active);
    }

    #[tokio::test]
    async fn the_in_memory_budget_admits_settles_and_refuses() {
        let b = InMemoryRunBudget::new("ws", "r", Some(300));
        let a = b.admit("m", 200, "op").await.unwrap();
        assert!(matches!(b.admit("m", 150, "op").await, Err(NexuraError::BudgetExceeded(m)) if m.contains("200 + 150 > 300")));
        assert!(matches!(b.admit("", 1, "op").await, Err(NexuraError::BudgetExceeded(_))));
        assert!(matches!(b.admit("m", 0, "op").await, Err(NexuraError::BudgetExceeded(_))));
        b.settle(a.clone(), "m", Some(&Usage::new(30, 20)), false).await.unwrap();
        assert_eq!((b.spent_tokens(), b.reserved_tokens()), (50, 0));
        b.settle(a, "m", None, true).await.unwrap();
        assert_eq!(b.spent_tokens(), 50, "the first settlement stands");
        let c = b.admit("m", 250, "op").await.unwrap();
        b.settle(c.clone(), "m", None, false).await.unwrap();
        let rec = b.reservation(&c.0).unwrap();
        assert_eq!((rec.charged_tokens, rec.usage_unknown), (250, true), "unreported usage is charged at the estimate");
        let d = b.admit("m", 10, "op").await;
        assert!(d.is_err(), "300 spent");
        assert!(matches!(b.settle(ReservationId("res_nope".into()), "m", None, false).await, Err(NexuraError::NotFound(_))));
        assert_eq!(b.scope(), BudgetScope { workspace_id: "ws".into(), run_id: "r".into() });
        assert_eq!(BudgetScope::from_value(&b.scope().to_value()), Some(b.scope()));
    }

    #[tokio::test]
    async fn the_linked_budget_links_inside_a_scope_and_combines_with_a_plain_budget() {
        let run = InMemoryRunBudget::new("ws", "run-1", None);
        let extra = InMemoryRunBudget::new("ws", "other", Some(100));
        let linked = LinkedBudget { run: run.clone(), extra: Some(extra.clone()) };
        let id = dispatch_scope(frame("turn:1/model", false, Some(1)), linked.admit("m", 60, "op")).await.unwrap();
        let rec = run.reservations().remove(0);
        assert_eq!(frames_of(&rec.metadata)[0].step_key, "turn:1/model");
        assert_eq!(extra.reserved_tokens(), 60);
        // the extra budget refuses: the run budget's reservation is released, not charged
        assert!(linked.admit("m", 60, "op").await.is_err());
        let released: Vec<_> = run.reservations().into_iter().filter(|r| r.state == ReservationState::Released).collect();
        assert_eq!(released.len(), 1);
        linked.settle(id, "m", Some(&Usage::new(10, 5)), false).await.unwrap();
        assert_eq!((run.spent_tokens(), extra.spent_tokens()), (15, 15));
        // outside a scope nothing is linked
        linked.admit("m", 10, "op").await.unwrap();
        let active: Vec<_> = run.reservations().into_iter().filter(|r| r.state == ReservationState::Active).collect();
        assert_eq!(active.len(), 1);
        assert!(frames_of(&active[0].metadata).is_empty());
    }
}
