//! `AgentJournal`: the runner-internal view of one run's lease, heartbeat, step intents and
//! outcomes (spec 6.4).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use nexura_core::{NexuraError, Result};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use super::contracts::*;
use super::exec_store::DynExecutionStore;
use super::owner::lease_owner_is_dead;
use crate::checkpoint::CheckpointStore;

struct Inner {
    lease: Option<ExecutionLease>,
    status: ExecutionStatus,
    stored_digest: Option<String>,
    state: Map<String, Value>,
    steps: BTreeMap<String, ExecutionStep>,
    /// Effects by step key (one effect per step).
    effects: BTreeMap<String, EffectRecord>,
}

/// Lease, heartbeat, intents and outcomes of one run; one instance per runner attempt.
///
/// The heartbeat (a tokio task renewing every `ttl / 3`) is aborted when the journal is dropped,
/// so a run future that is dropped (a crash) stops renewing and its lease runs out.
pub struct AgentJournal {
    checkpoints: Arc<dyn CheckpointStore>,
    store: DynExecutionStore,
    eid: ExecutionId,
    ttl: Duration,
    inner: tokio::sync::Mutex<Inner>,
    owner: Mutex<Option<String>>,
    lost: AtomicBool,
    closed: AtomicBool,
    stop: CancellationToken,
    heartbeat: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for AgentJournal {
    fn drop(&mut self) {
        if let Some(h) = self.heartbeat.get_mut().take() {
            h.abort();
        }
    }
}

impl AgentJournal {
    /// A journal over the checkpoint store's execution store; `None` when the store is not
    /// journal-capable.
    pub fn open(checkpoints: Arc<dyn CheckpointStore>, run_id: &str, ttl: Duration, stop: CancellationToken) -> Result<Option<Arc<Self>>> {
        let Some(store) = checkpoints.execution_store() else { return Ok(None) };
        let eid = ExecutionId::new(checkpoints.workspace_id(), run_id)?;
        Ok(Some(Arc::new(Self {
            checkpoints,
            store,
            eid,
            ttl,
            inner: tokio::sync::Mutex::new(Inner {
                lease: None,
                status: ExecutionStatus::Running,
                stored_digest: None,
                state: Map::new(),
                steps: BTreeMap::new(),
                effects: BTreeMap::new(),
            }),
            owner: Mutex::new(None),
            lost: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            stop,
            heartbeat: Mutex::new(None),
        })))
    }

    /// Run id.
    pub fn run_id(&self) -> &str {
        &self.eid.run_id
    }
    /// Workspace id.
    pub fn workspace_id(&self) -> &str {
        &self.eid.workspace_id
    }
    /// The lease owner string of this attempt (set by `begin` / `takeover`).
    pub fn owner(&self) -> Option<String> {
        self.owner.lock().clone()
    }
    /// True once the lease or the checkpoint claim was found lost.
    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }
    /// Fencing token of the held lease.
    pub async fn fencing_token(&self) -> Option<u64> {
        self.inner.lock().await.lease.as_ref().map(|l| l.fencing_token)
    }
    /// Whether the journal lease is held (and not lost).
    pub async fn held(&self) -> bool {
        !self.is_lost() && self.inner.lock().await.lease.is_some()
    }
    /// Journal status as last read or written.
    pub async fn status(&self) -> ExecutionStatus {
        self.inner.lock().await.status
    }
    /// Definition digest stored with the run.
    pub async fn stored_digest(&self) -> Option<String> {
        self.inner.lock().await.stored_digest.clone()
    }
    /// The journal steps as last read or written (what a budget sweep consults).
    pub async fn steps(&self) -> BTreeMap<String, ExecutionStep> {
        self.inner.lock().await.steps.clone()
    }
    /// The budget scope recorded in the run state, when the run started under a `RunBudget`.
    pub async fn budget_scope(&self) -> Option<crate::run_budget::BudgetScope> {
        self.inner.lock().await.state.get("budget_scope").and_then(crate::run_budget::BudgetScope::from_value)
    }
    /// `state.pause_reason` as last read or written.
    pub async fn pause_reason(&self) -> Option<String> {
        self.inner.lock().await.state.get("pause_reason").and_then(Value::as_str).map(str::to_string)
    }

    /// Record that the lease or claim is gone (stops the run's in-flight work).
    pub(crate) fn note_lost(&self) {
        self.mark_lost();
    }

    fn mark_lost(&self) {
        if !self.lost.swap(true, Ordering::SeqCst) {
            self.stop.cancel();
        }
    }

    /// Error once the lease is known to be lost.
    pub fn check(&self) -> Result<()> {
        if self.is_lost() {
            return Err(lease_lost(format!(
                "Run '{}': the run lease was lost (another worker took the run over); this worker stops without writing.",
                self.eid.run_id
            )));
        }
        Ok(())
    }

    async fn snapshot(&self) -> Result<Option<ExecutionSnapshot>> {
        self.store.get(&self.eid).await
    }

    fn load(inner: &mut Inner, snap: &ExecutionSnapshot) {
        inner.stored_digest = Some(snap.run.definition_digest.clone());
        inner.status = snap.run.status;
        inner.state = snap.run.state.clone();
        inner.steps = snap.steps.clone();
        inner.effects = snap.effects.values().map(|e| (e.intent.step_key.clone(), e.clone())).collect();
    }

    fn initial_state(agent_name: &str, pre_journal_turn: Option<u32>, budget_scope: Option<&crate::run_budget::BudgetScope>) -> Map<String, Value> {
        let mut s = Map::new();
        s.insert("agent".into(), agent_name.into());
        s.insert("pause_reason".into(), Value::Null);
        if let Some(scope) = budget_scope {
            // the RunBudget scope the run started under: continuing the run needs a budget again
            s.insert("budget_scope".into(), scope.to_value());
        }
        if let Some(t) = pre_journal_turn {
            // The run was checkpointed before it had a journal: calls of turns up to this one may
            // have been sent without an intent, so a missing intent does not prove "never sent".
            s.insert("pre_journal_turn".into(), t.into());
        }
        s
    }

    /// True when a call of `turn` without an intent may still have been sent.
    pub async fn unjournaled_dispatch_possible(&self, turn: u32) -> bool {
        self.inner.lock().await.state.get("pre_journal_turn").and_then(Value::as_u64).is_some_and(|l| u64::from(turn) <= l)
    }

    async fn claim_existing(&self, snap: &ExecutionSnapshot, owner: &str) -> Result<bool> {
        if snap.run.status.is_terminal() {
            return Err(NexuraError::RunRecovery(format!("Run '{}' has already finished.", self.eid.run_id)));
        }
        // The stored digest: a changed definition is the runner's business (it warns), so the
        // claim must not refuse it.
        let lease = match self.store.claim(&self.eid, owner, self.ttl, &snap.run.definition_digest).await {
            Ok(l) => l,
            Err(e) if is_execution_conflict(&e) => return Err(NexuraError::RunRecovery(format!("Run '{}' has already finished.", self.eid.run_id))),
            Err(e) => return Err(e),
        };
        let Some(lease) = lease else { return Ok(false) };
        let mut g = self.inner.lock().await;
        Self::load(&mut g, snap);
        g.lease = Some(lease);
        *self.owner.lock() = Some(owner.to_string());
        Ok(true)
    }

    /// A run owner that died on this host: release its leases on its behalf.
    async fn release_dead_owner(&self, snap: Option<&ExecutionSnapshot>) {
        let Some(snap) = snap else { return };
        let run = &snap.run;
        if let (Some(dead), Some(exp)) = (run.lease_owner.as_deref(), run.lease_expires_at) {
            if lease_owner_is_dead(Some(dead)) {
                let handle = ExecutionLease { execution_id: self.eid.clone(), owner: dead.to_string(), fencing_token: run.fencing_token, expires_at: exp };
                let _ = self.store.release(&handle).await;
                let _ = self.checkpoints.release(&self.eid.run_id, dead).await;
            }
        }
    }

    /// Start a new run (leased from its first write) or take over the stored row of a resumed
    /// run. `pre_journal_turn` is set when resuming a run that has no journal row yet.
    pub async fn begin(&self, owner: &str, digest: &str, agent_name: &str, pre_journal_turn: Option<u32>) -> Result<()> {
        self.begin_scoped(owner, digest, agent_name, pre_journal_turn, None).await
    }

    /// [`begin`](Self::begin) for a run under a [`RunBudget`](crate::run_budget::RunBudget): a
    /// new journal row records the budget `scope` in its state (`budget_scope`).
    pub async fn begin_scoped(&self, owner: &str, digest: &str, agent_name: &str, pre_journal_turn: Option<u32>, budget_scope: Option<&crate::run_budget::BudgetScope>) -> Result<()> {
        if pre_journal_turn.is_some() {
            // resume: an owner that died between its paused checkpoint and the pause commit
            // still holds the run; give it back on its behalf
            let snap = self.snapshot().await?;
            self.release_dead_owner(snap.as_ref()).await;
        }
        if !self.checkpoints.claim(&self.eid.run_id, owner, self.ttl).await? {
            return Err(NexuraError::RunRecovery(format!("Run '{}' is being executed by another caller.", self.eid.run_id)));
        }
        let result: Result<()> = async {
            match self.snapshot().await? {
                None => {
                    let run = self
                        .store
                        .create(CreateRun::agent(self.eid.clone(), owner, digest, Self::initial_state(agent_name, pre_journal_turn, budget_scope), self.ttl))
                        .await?;
                    let mut g = self.inner.lock().await;
                    g.stored_digest = Some(digest.to_string());
                    g.state = run.state.clone();
                    g.status = run.status;
                    g.lease = run.lease();
                    *self.owner.lock() = Some(owner.to_string());
                    Ok(())
                }
                Some(snap) => {
                    if self.claim_existing(&snap, owner).await? {
                        Ok(())
                    } else {
                        Err(NexuraError::RunRecovery(format!("Run '{}' is being executed by another caller.", self.eid.run_id)))
                    }
                }
            }
        }
        .await;
        if result.is_err() {
            let _ = self.checkpoints.release(&self.eid.run_id, owner).await;
        }
        result
    }

    /// Recovery: take the run (at once when its owner process is gone). `Ok(false)` when busy.
    /// A run that is already terminal in the journal is loaded without a lease (recovery may
    /// then only replay a completed checkpoint).
    pub async fn takeover(&self, owner: &str, digest: &str, agent_name: &str, checkpoint_turn: Option<u32>) -> Result<bool> {
        let snap = self.snapshot().await?;
        self.release_dead_owner(snap.as_ref()).await;
        if !self.checkpoints.claim(&self.eid.run_id, owner, self.ttl).await? {
            return Ok(false);
        }
        let result: Result<bool> = async {
            match self.snapshot().await? {
                None => {
                    *self.owner.lock() = Some(owner.to_string());
                    let Some(turn) = checkpoint_turn else { return Ok(true) };
                    // A checkpoint written before the journal existed: journal it now, keeping the
                    // rule that its unanswered calls may have been sent.
                    let run = match self
                        .store
                        .create(CreateRun::agent(self.eid.clone(), owner, digest, Self::initial_state(agent_name, Some(turn), None), self.ttl))
                        .await
                    {
                        Ok(r) => r,
                        Err(e) if is_execution_conflict(&e) => return Ok(false),
                        Err(e) => return Err(e),
                    };
                    let mut g = self.inner.lock().await;
                    g.stored_digest = Some(digest.to_string());
                    g.state = run.state.clone();
                    g.status = run.status;
                    g.lease = run.lease();
                    Ok(true)
                }
                Some(snap) if snap.run.status.is_terminal() => {
                    Self::load(&mut *self.inner.lock().await, &snap);
                    *self.owner.lock() = Some(owner.to_string());
                    Ok(true)
                }
                Some(snap) => self.claim_existing(&snap, owner).await,
            }
        }
        .await;
        if !matches!(result, Ok(true)) {
            let _ = self.checkpoints.release(&self.eid.run_id, owner).await;
        }
        result
    }

    // ------------------------------------------------------------------ lease upkeep

    /// Renew the journal lease (fenced) and then the checkpoint claim.
    pub async fn renew(&self) -> Result<()> {
        let owner = self.owner();
        let lease = self.inner.lock().await.lease.clone();
        let (Some(lease), Some(owner)) = (lease, owner) else { return Ok(()) };
        self.check()?;
        match self.store.renew(&lease, self.ttl).await {
            Ok(l) => self.inner.lock().await.lease = Some(l),
            Err(e) => {
                if is_lease_lost(&e) {
                    self.mark_lost();
                }
                return Err(e);
            }
        }
        // only after the fenced renewal: the checkpoint claim is renewed by owner alone
        if !self.checkpoints.claim(&self.eid.run_id, &owner, self.ttl).await? {
            self.mark_lost();
            return Err(lease_lost(format!("Run '{}': the checkpoint claim was lost.", self.eid.run_id)));
        }
        Ok(())
    }

    /// Start the heartbeat: a tokio interval renewing every `ttl / 3`. It holds only a weak
    /// reference and is aborted when the journal drops.
    pub async fn start_heartbeat(self: &Arc<Self>) {
        if !self.held().await {
            return;
        }
        let mut slot = self.heartbeat.lock();
        if slot.is_some() {
            return;
        }
        let weak: Weak<Self> = Arc::downgrade(self);
        let period = self.ttl / 3;
        *slot = Some(tokio::spawn(async move {
            let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                tick.tick().await;
                let Some(j) = weak.upgrade() else { return };
                if j.closed.load(Ordering::SeqCst) {
                    return;
                }
                match j.renew().await {
                    Ok(()) => {}
                    Err(e) if is_any_lease_lost(&e) => return,
                    Err(_) => continue, // a transient store error: try again next beat
                }
            }
        }));
    }

    /// Stop the heartbeat and give both leases back (best effort, idempotent). A lost lease is
    /// not touched: it belongs to someone else now.
    pub async fn close(&self) {
        if self.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Some(h) = self.heartbeat.lock().take() {
            h.abort();
        }
        let lease = self.inner.lock().await.lease.take();
        let lost = self.is_lost();
        if let (Some(lease), false) = (lease, lost) {
            let _ = self.store.release(&lease).await;
        }
        if let (Some(owner), false) = (self.owner(), lost) {
            let _ = self.checkpoints.release(&self.eid.run_id, &owner).await;
        }
    }

    // ------------------------------------------------------------------ journal writes

    async fn commit_locked(&self, g: &mut Inner, status: ExecutionStatus, steps: Vec<StepRecord>, effects: Vec<EffectRecord>, events: Vec<Value>) -> Result<()> {
        self.check()?;
        let Some(lease) = g.lease.clone() else {
            return Err(lease_lost(format!("Run '{}': no run lease is held.", self.eid.run_id)));
        };
        let mut req = CommitRequest::new(g.state.clone());
        req.status = status;
        req.steps = steps.clone();
        req.effects = effects.clone();
        req.events = events;
        if let Err(e) = self.store.commit(&lease, req).await {
            if is_lease_lost(&e) {
                self.mark_lost();
            }
            return Err(e);
        }
        for s in steps {
            match s {
                StepRecord::Intent(i) => {
                    let k = i.step_key.clone();
                    g.steps.entry(k).or_default().intent = Some(i);
                }
                StepRecord::Outcome(o) => {
                    let k = o.step_key.clone();
                    g.steps.entry(k).or_default().outcome = Some(o);
                }
            }
        }
        for e in effects {
            g.effects.insert(e.intent.step_key.clone(), e);
        }
        g.status = status;
        if matches!(status, ExecutionStatus::Paused | ExecutionStatus::Completed | ExecutionStatus::Failed) {
            g.lease = None; // the store released it with this commit
        }
        Ok(())
    }

    /// A resumed or recovered run is `running` again before it does anything.
    pub async fn ensure_running(&self) -> Result<()> {
        let mut g = self.inner.lock().await;
        if g.lease.is_some() && g.status != ExecutionStatus::Running {
            g.state.insert("pause_reason".into(), Value::Null);
            g.state.remove("pending_effects");
            self.commit_locked(&mut g, ExecutionStatus::Running, vec![], vec![], vec![json!({"type": "run_resumed"})]).await?;
        }
        Ok(())
    }

    /// The newest attempt of a call: `(attempt, step key, journal step)`.
    pub async fn latest(&self, turn: u32, call_id: &str) -> (u32, String, Option<ExecutionStep>) {
        let g = self.inner.lock().await;
        Self::latest_in(&g, turn, call_id)
    }

    fn latest_in(g: &Inner, turn: u32, call_id: &str) -> (u32, String, Option<ExecutionStep>) {
        let base = call_step_key(turn, call_id, 1);
        if !g.steps.contains_key(&base) {
            return (1, base, None);
        }
        let mut attempt = 1;
        while g.steps.contains_key(&call_step_key(turn, call_id, attempt + 1)) {
            attempt += 1;
        }
        let key = call_step_key(turn, call_id, attempt);
        let step = g.steps.get(&key).cloned();
        (attempt, key, step)
    }

    /// The step key for the next dispatch of a call: the same key (and so the same idempotency
    /// key) while the newest attempt is still open (a crash re-run of a pure, idempotent or
    /// reconcilable call); a new attempt once it is indeterminate or resolved.
    pub async fn dispatch_key(&self, turn: u32, call_id: &str) -> String {
        let g = self.inner.lock().await;
        let (attempt, key, step) = Self::latest_in(&g, turn, call_id);
        let Some(step) = step.filter(|s| s.intent.is_some()) else { return key };
        let effect = g.effects.get(&key);
        if step.outcome.is_none() && effect.is_none_or(|e| e.status == EffectStatus::Pending) {
            return key;
        }
        call_step_key(turn, call_id, attempt + 1)
    }

    /// The effect of a step key.
    pub async fn effect_of(&self, step_key: &str) -> Option<EffectRecord> {
        self.inner.lock().await.effects.get(step_key).cloned()
    }

    /// Commit the intent and a pending effect just before a non-pure call starts. A re-run of
    /// the same attempt keeps its intent and key; it only asserts the lease with a fenced renew.
    pub async fn record_intent(&self, intent: StepIntent, tool_name: &str) -> Result<()> {
        self.check()?;
        let known = self.inner.lock().await.steps.get(&intent.step_key).is_some_and(|s| s.intent.is_some());
        if known {
            if self.inner.lock().await.lease.is_none() {
                self.mark_lost();
                return Err(lease_lost(format!("Run '{}': no run lease is held.", self.eid.run_id)));
            }
            return self.renew().await;
        }
        let mut event = json!({"type": "tool_dispatched", "step_key": intent.step_key, "tool": tool_name});
        let mut g = self.inner.lock().await;
        if let Some(a) = &intent.approval_id {
            let mut consumed: Vec<Value> = g.state.get("consumed_approvals").and_then(Value::as_array).cloned().unwrap_or_default();
            consumed.push(json!({"approval_id": a, "step_key": intent.step_key}));
            g.state.insert("consumed_approvals".into(), Value::Array(consumed));
            event["approval_id"] = json!(a);
        }
        let effect = EffectRecord::pending(self.eid.clone(), intent.clone());
        self.commit_locked(&mut g, ExecutionStatus::Running, vec![StepRecord::Intent(intent)], vec![effect], vec![event]).await
    }

    /// Commit the call's outcome once its result is in the checkpoint. Nothing happens when the
    /// step has no intent or already has an outcome.
    pub async fn record_outcome(&self, key: &str, output: &str, uncertain: bool) -> Result<()> {
        let mut g = self.inner.lock().await;
        let Some(step) = g.steps.get(key) else { return Ok(()) };
        if step.intent.is_none() || step.outcome.is_some() {
            return Ok(());
        }
        let mut effects = Vec::new();
        if let Some(e) = g.effects.get(key).filter(|e| e.status == EffectStatus::Pending) {
            let mut e = e.clone();
            if uncertain {
                e.status = EffectStatus::Indeterminate; // e.g. a timed-out tool may still be running
            } else {
                e.status = EffectStatus::Confirmed;
                e.result = json!(output);
            }
            effects.push(e);
        }
        let outcome = StepOutcome { step_key: key.to_string(), status: if uncertain { StepStatus::Failed } else { StepStatus::Completed }, output: json!(output) };
        self.commit_locked(&mut g, ExecutionStatus::Running, vec![StepRecord::Outcome(outcome)], effects, vec![json!({"type": "tool_completed", "step_key": key})]).await
    }

    fn indeterminate(g: &Inner, keys: &[String]) -> Vec<EffectRecord> {
        keys.iter()
            .filter_map(|k| g.effects.get(k))
            .filter(|e| e.status == EffectStatus::Pending)
            .map(|e| {
                let mut e = e.clone();
                e.status = EffectStatus::Indeterminate;
                e
            })
            .collect()
    }

    /// Mark the pending effects of `keys` indeterminate (event `effect_unknown`).
    pub async fn mark_indeterminate(&self, keys: &[String]) -> Result<()> {
        let mut g = self.inner.lock().await;
        let effects = Self::indeterminate(&g, keys);
        if effects.is_empty() {
            return Ok(());
        }
        let status = g.status;
        self.commit_locked(&mut g, if status == ExecutionStatus::Paused { ExecutionStatus::Running } else { status }, vec![], effects, vec![json!({"type": "effect_unknown", "step_keys": keys})])
            .await
    }

    /// `paused` with `pause_reason`; in-doubt effects become indeterminate. A paused run holds
    /// no lease: the store releases the journal lease with the commit and the checkpoint claim
    /// is released too.
    pub async fn pause(&self, pause_reason: &str, keys: &[String]) -> Result<()> {
        {
            let mut g = self.inner.lock().await;
            let effects = Self::indeterminate(&g, keys);
            g.state.insert("pause_reason".into(), pause_reason.into());
            let ids: Vec<String> = keys.iter().filter_map(|k| g.effects.get(k).map(EffectRecord::effect_id)).collect();
            g.state.insert("pending_effects".into(), json!(ids));
            self.commit_locked(&mut g, ExecutionStatus::Paused, vec![], effects, vec![json!({"type": "run_paused", "pause_reason": pause_reason})]).await?;
        }
        if let Some(owner) = self.owner() {
            let _ = self.checkpoints.release(&self.eid.run_id, &owner).await;
        }
        Ok(())
    }

    /// Terminal status. A failed run's dispatched-but-unfinished effects become indeterminate.
    pub async fn finish(&self, status: ExecutionStatus) -> Result<()> {
        let mut g = self.inner.lock().await;
        if g.lease.is_none() {
            return Ok(()); // already terminal / released
        }
        let mut effects = Vec::new();
        if status == ExecutionStatus::Failed {
            let open: Vec<String> = g.steps.iter().filter(|(_, s)| s.intent.is_some() && s.outcome.is_none()).map(|(k, _)| k.clone()).collect();
            effects = Self::indeterminate(&g, &open);
        }
        g.state.insert("pause_reason".into(), Value::Null);
        g.state.remove("pending_effects");
        self.commit_locked(&mut g, status, vec![], effects, vec![json!({"type": format!("run_{}", status.as_str())})]).await
    }

    /// Record a person's resolution of an in-doubt effect (once). A step that was never
    /// dispatched under a journal has nothing to record.
    pub async fn resolve(&self, key: &str, resolution: EffectResolution, actor: &str, result: Value) -> Result<()> {
        let effect = self.inner.lock().await.effects.get(key).cloned();
        let Some(mut effect) = effect else { return Ok(()) };
        if effect.status == EffectStatus::Pending {
            self.mark_indeterminate(&[key.to_string()]).await?;
            effect = self.inner.lock().await.effects.get(key).cloned().unwrap_or(effect);
        }
        match effect.status {
            EffectStatus::Resolved => {
                if effect.resolution == Some(resolution) {
                    return Ok(());
                }
                return Err(effect_already_resolved(format!("Effect of '{key}' is already resolved as {}.", effect.resolution.map(EffectResolution::as_str).unwrap_or("?"))));
            }
            EffectStatus::Confirmed => {
                if resolution == EffectResolution::Confirmed {
                    return Ok(());
                }
                return Err(effect_already_resolved(format!("Effect of '{key}' already completed.")));
            }
            _ => {}
        }
        self.check()?;
        let lease = self.inner.lock().await.lease.clone().ok_or_else(|| lease_lost(format!("Run '{}': no run lease is held.", self.eid.run_id)))?;
        match self.store.resolve_effect(&lease, &effect.effect_id(), resolution, actor, result, None).await {
            Ok(rec) => {
                self.inner.lock().await.effects.insert(key.to_string(), rec);
                Ok(())
            }
            Err(e) => {
                if is_lease_lost(&e) {
                    self.mark_lost();
                }
                Err(e)
            }
        }
    }

    // ------------------------------------------------------------------ run state, claims, gates

    /// A key of the run's journal state (as last read or written).
    pub async fn state_get(&self, key: &str) -> Option<Value> {
        self.inner.lock().await.state.get(key).cloned()
    }

    /// Set a key of the run's journal state. Nothing is written until the journal's next commit
    /// (a pause, an intent, a claim, ...), which carries the whole state.
    pub async fn state_set(&self, key: &str, value: Value) {
        self.inner.lock().await.state.insert(key.to_string(), value);
    }

    /// Commit the current state with one event, keeping the run `running` (or `paused` /
    /// terminal when it already is, which never happens while the lease is held).
    pub async fn commit_state(&self, event: Value) -> Result<()> {
        let mut g = self.inner.lock().await;
        // a paused row that this worker just took over is running again from its first write
        self.commit_locked(&mut g, ExecutionStatus::Running, vec![], vec![], vec![event]).await
    }

    /// Hook approval gates recorded for the run (`turn:<n>/call:<id>` step keys of calls a hook
    /// gated): they hold even when the hook is gone after a crash.
    pub async fn hook_gates(&self) -> Vec<String> {
        self.inner.lock().await.state.get("hook_gates").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default()
    }

    /// Remember that a hook gated the call with this first step key. The gate goes in the run's
    /// state, so the commit that pauses the run (or any earlier one) persists it before the call
    /// can be sent; gates of earlier turns are dropped (only the current batch can be recovered).
    pub async fn record_hook_gate(&self, key: &str) {
        let prefix = format!("{}/", key.split('/').next().unwrap_or_default());
        let mut g = self.inner.lock().await;
        let mut gates: Vec<String> = g.state.get("hook_gates").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).filter(|k| k.starts_with(&prefix)).map(str::to_string).collect()).unwrap_or_default();
        if !gates.iter().any(|k| k == key) {
            gates.push(key.to_string());
        }
        gates.sort();
        g.state.insert("hook_gates".into(), json!(gates));
    }

    /// True when a dispatch was made under this approval (an intent carries it).
    pub async fn approval_used(&self, approval_id: &str) -> bool {
        let g = self.inner.lock().await;
        approval_used_in(&g.state, &g.steps, approval_id)
    }

    /// The recorded claim of this approval when no dispatch was made under it yet.
    pub async fn unused_claim(&self, approval_id: &str) -> Option<Value> {
        let g = self.inner.lock().await;
        let claim = g.state.get("approval_claim")?;
        (claim.get("approval_id").and_then(Value::as_str) == Some(approval_id) && !approval_used_in(&g.state, &g.steps, approval_id)).then(|| claim.clone())
    }

    /// The recorded approval claim, if any.
    pub async fn approval_claim(&self) -> Option<Value> {
        self.inner.lock().await.state.get("approval_claim").filter(|c| c.is_object()).cloned()
    }

    /// A resume claims an approval: its decisions are recorded (fenced), before the approval is
    /// consumed. The run is `running` from this commit; a takeover that finds the claim without a
    /// dispatch under it continues with these decisions (or asks again once it expired).
    pub async fn record_claim(&self, claim: Value) -> Result<()> {
        let id = claim.get("approval_id").cloned().unwrap_or(Value::Null);
        let mut g = self.inner.lock().await;
        let mut events = vec![json!({"type": "approval_claimed", "approval_id": id})];
        if g.status != ExecutionStatus::Running {
            events.push(json!({"type": "run_resumed"}));
        }
        g.state.insert("approval_claim".into(), claim);
        g.state.insert("pause_reason".into(), Value::Null);
        g.state.remove("pending_effects");
        self.commit_locked(&mut g, ExecutionStatus::Running, vec![], vec![], events).await
    }

    /// Put back the claim a refused resume replaced (the run keeps running).
    pub async fn restore_claim(&self, claim: Option<Value>) -> Result<()> {
        let id = claim.as_ref().and_then(|c| c.get("approval_id")).cloned().unwrap_or(Value::Null);
        let mut g = self.inner.lock().await;
        g.state.insert("approval_claim".into(), claim.unwrap_or(Value::Null));
        self.commit_locked(&mut g, ExecutionStatus::Running, vec![], vec![], vec![json!({"type": "approval_claim_restored", "approval_id": id})]).await
    }

    /// Refuse a resume that may not use this approval on this run (see [`check_unclaimed`]).
    pub async fn refuse_claimed(&self, interruption: &crate::interruption::RunInterruption) -> Result<()> {
        let g = self.inner.lock().await;
        check_unclaimed(&g.state, &g.steps, g.status, interruption)
    }

    /// The run's journal as stored, read without taking or changing anything.
    pub async fn peek(&self) -> Result<Option<ExecutionSnapshot>> {
        self.snapshot().await
    }
}

fn approval_used_in(state: &Map<String, Value>, steps: &BTreeMap<String, ExecutionStep>, approval_id: &str) -> bool {
    state.get("consumed_approvals").and_then(Value::as_array).is_some_and(|a| a.iter().any(|i| i.get("approval_id").and_then(Value::as_str) == Some(approval_id)))
        || steps.values().any(|s| s.intent.as_ref().and_then(|i| i.approval_id.as_deref()) == Some(approval_id))
}

/// Whether a resume may use `interruption`'s approval on a run with this journal: a finished run,
/// an approval that a dispatch already used, an approval an earlier resume claimed (continue with
/// `recover`), and approval pauses whose calls were dispatched under another approval are refused.
pub(crate) fn check_unclaimed(state: &Map<String, Value>, steps: &BTreeMap<String, ExecutionStep>, status: ExecutionStatus, interruption: &crate::interruption::RunInterruption) -> Result<()> {
    let deny = |m: &str| NexuraError::ApprovalDecision(m.to_string());
    if status.is_terminal() || approval_used_in(state, steps, &interruption.interruption_id) {
        return Err(deny("Interruption already consumed or expired; refusing replay."));
    }
    let held = state.get("approval_claim");
    if held.and_then(|c| c.get("approval_id")).and_then(Value::as_str) == Some(interruption.interruption_id.as_str()) {
        return Err(deny("This approval was claimed by an earlier resume that stopped before it dispatched anything; continue the run with recover()."));
    }
    let recovery_reason = matches!(interruption.reason.as_deref(), Some("outcome_unknown_after_crash") | Some("effect_not_applied"));
    if !recovery_reason {
        // an approval pause asks about calls that were never sent: a call of its turn with an
        // intent was sent under another approval, never twice
        for (key, step) in steps {
            if step.intent.is_none() {
                continue;
            }
            if let Ok((turn, call_id, _)) = parse_call_step_key(key) {
                if turn == interruption.turn && interruption.pending.iter().any(|c| c.id == call_id) {
                    return Err(NexuraError::ApprovalDecision(format!("Call '{call_id}' of this interruption was already dispatched; refusing to approve it again.")));
                }
            }
        }
    }
    Ok(())
}
