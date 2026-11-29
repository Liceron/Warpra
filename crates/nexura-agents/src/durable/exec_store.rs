//! The execution journal store: [`ExecutionStore`], the transaction rules shared by every
//! backend, and the in-memory implementation.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::{NexuraError, Result};
use parking_lot::Mutex;
use serde_json::{json, Value};

use super::contracts::*;
use crate::events::now_secs;

/// Atomic journal of runs, steps, effects and events. Implementations never dispatch effects.
///
/// Every mutation after `create` is fenced by an unexpired `(owner, fencing_token)` lease;
/// stale handles fail with an error for which [`is_lease_lost`] is true. Journal facts (step
/// intents and outcomes, effect intents) are immutable once written; a conflicting rewrite
/// fails with [`is_execution_conflict`].
#[async_trait]
pub trait ExecutionStore: Send + Sync {
    /// Apply versioned migrations; refuse databases from a newer release.
    async fn init_db(&self) -> Result<()>;
    /// Atomically create a run and lease it to `owner` (fencing token 1). A duplicate identity
    /// is an error.
    async fn create(&self, params: CreateRun) -> Result<ExecutionRun>;
    /// A consistent snapshot, or `None` when the run is unknown.
    async fn get(&self, id: &ExecutionId) -> Result<Option<ExecutionSnapshot>>;
    /// Claim a free, expired or own lease. A live competitor yields `Ok(None)`; a terminal run
    /// is an execution conflict; a different `definition_digest` is a definition mismatch.
    /// Every acquisition after expiry increments the fencing token.
    async fn claim(&self, id: &ExecutionId, owner: &str, ttl: Duration, definition_digest: &str) -> Result<Option<ExecutionLease>>;
    /// Extend a live lease (stale handles fail with lease-lost).
    async fn renew(&self, lease: &ExecutionLease, ttl: Duration) -> Result<ExecutionLease>;
    /// Give a lease back (fenced); the token never decreases.
    async fn release(&self, lease: &ExecutionLease) -> Result<()>;
    /// Commit run state, steps, effects and events in one fenced transaction.
    async fn commit(&self, lease: &ExecutionLease, req: CommitRequest) -> Result<ExecutionRun>;
    /// Running or interrupted runs whose lease is free or expired by the *store* clock.
    async fn list_recoverable(&self, workspace_id: Option<&str>) -> Result<Vec<ExecutionRun>>;
    /// Resolve an indeterminate effect once, recording the actor (fenced).
    async fn resolve_effect(
        &self,
        lease: &ExecutionLease,
        effect_id: &str,
        resolution: EffectResolution,
        actor: &str,
        result: Value,
        reason: Option<&str>,
    ) -> Result<EffectRecord>;
    /// Release backend resources.
    async fn close(&self) -> Result<()> {
        Ok(())
    }
}

/// Shared store handle.
pub type DynExecutionStore = Arc<dyn ExecutionStore>;

pub(crate) fn check_ttl(owner: &str, ttl: Duration) -> Result<()> {
    if owner.is_empty() {
        return Err(NexuraError::Validation("owner must be non-empty.".into()));
    }
    if ttl.is_zero() {
        return Err(NexuraError::Validation("ttl must be positive.".into()));
    }
    Ok(())
}

pub(crate) fn build_run(p: &CreateRun, now: f64) -> Result<ExecutionRun> {
    check_ttl(&p.owner, p.ttl)?;
    if p.definition_digest.is_empty() {
        return Err(NexuraError::Validation("definition_digest must be non-empty.".into()));
    }
    if let Some(parent) = &p.parent_run_id {
        if parent.is_empty() || *parent == p.execution_id.run_id {
            return Err(NexuraError::Validation("parent_run_id must be a non-empty run id different from the run's own.".into()));
        }
    }
    Ok(ExecutionRun {
        execution_id: p.execution_id.clone(),
        definition_digest: p.definition_digest.clone(),
        state: p.state.clone(),
        kind: p.kind,
        parent_run_id: p.parent_run_id.clone(),
        origin: p.origin.clone().unwrap_or_else(|| json!({"source": "sdk"})),
        status: ExecutionStatus::Running,
        cursor: None,
        journal_schema_version: JOURNAL_SCHEMA_VERSION,
        state_version: STATE_VERSION,
        lease_owner: Some(p.owner.clone()),
        lease_expires_at: Some(now + p.ttl.as_secs_f64()),
        fencing_token: 1,
        revision: 1,
        created_at: now,
        updated_at: now,
    })
}

/// The mutable working copy of one run inside a store transaction. Steps and effects may be a
/// partial view (only what the operation touches); `last_sequence` is the newest event number.
pub(crate) struct Txn {
    pub run: ExecutionRun,
    pub steps: BTreeMap<String, ExecutionStep>,
    pub effects: BTreeMap<String, EffectRecord>,
    pub last_sequence: i64,
    pub now: f64,
    pub run_dirty: bool,
    pub dirty_steps: BTreeSet<String>,
    pub dirty_effects: BTreeSet<String>,
    pub new_events: Vec<ExecutionEvent>,
}

impl Txn {
    pub fn new(run: ExecutionRun, steps: BTreeMap<String, ExecutionStep>, effects: BTreeMap<String, EffectRecord>, last_sequence: i64, now: f64) -> Self {
        Self { run, steps, effects, last_sequence, now, run_dirty: false, dirty_steps: BTreeSet::new(), dirty_effects: BTreeSet::new(), new_events: Vec::new() }
    }

    fn check(&self, lease: &ExecutionLease) -> Result<()> {
        let r = &self.run;
        if r.execution_id != lease.execution_id
            || r.lease_owner.as_deref() != Some(lease.owner.as_str())
            || r.fencing_token != lease.fencing_token
            || r.lease_expires_at.is_none_or(|e| e <= self.now)
        {
            return Err(lease_lost("Run lease is stale, expired or owned by another worker."));
        }
        Ok(())
    }

    fn touch(&mut self) {
        self.run.revision += 1;
        self.run.updated_at = self.now;
        self.run_dirty = true;
    }

    fn push_event(&mut self, payload: Value) {
        self.last_sequence += 1;
        let event_type = payload.get("type").and_then(Value::as_str).unwrap_or("custom").to_string();
        self.new_events.push(ExecutionEvent { sequence: self.last_sequence, event_type, payload, timestamp: self.now });
    }

    pub fn lease_of(&self) -> ExecutionLease {
        self.run.lease().unwrap_or(ExecutionLease {
            execution_id: self.run.execution_id.clone(),
            owner: String::new(),
            fencing_token: self.run.fencing_token,
            expires_at: 0.0,
        })
    }

    pub fn claim(&mut self, owner: &str, ttl: Duration, digest: &str) -> Result<Option<ExecutionLease>> {
        check_ttl(owner, ttl)?;
        if self.run.definition_digest != digest {
            return Err(definition_mismatch("Execution definition_digest differs."));
        }
        if self.run.status.is_terminal() {
            return Err(execution_conflict("Terminal runs cannot be claimed."));
        }
        let active = self.run.lease_expires_at.is_some_and(|e| e > self.now);
        if active && self.run.lease_owner.as_deref().is_some_and(|o| o != owner) {
            return Ok(None);
        }
        let own_live = active && self.run.lease_owner.as_deref() == Some(owner);
        self.run.fencing_token += if own_live { 0 } else { 1 };
        self.run.lease_owner = Some(owner.to_string());
        self.run.lease_expires_at = Some(self.now + ttl.as_secs_f64());
        self.touch();
        Ok(Some(self.lease_of()))
    }

    pub fn renew(&mut self, lease: &ExecutionLease, ttl: Duration) -> Result<ExecutionLease> {
        check_ttl(&lease.owner, ttl)?;
        self.check(lease)?;
        self.run.lease_expires_at = Some(self.now + ttl.as_secs_f64());
        self.touch();
        Ok(self.lease_of())
    }

    pub fn release(&mut self, lease: &ExecutionLease) -> Result<()> {
        self.check(lease)?;
        self.run.lease_owner = None;
        self.run.lease_expires_at = None;
        self.touch();
        Ok(())
    }

    pub fn commit(&mut self, lease: &ExecutionLease, req: CommitRequest) -> Result<ExecutionRun> {
        self.check(lease)?;
        if let Some(rev) = req.expected_revision {
            if self.run.revision != rev {
                return Err(execution_conflict("Execution revision changed."));
            }
        }
        for step in &req.steps {
            validate_step_key(step.step_key())?;
            let key = step.step_key().to_string();
            let old = self.steps.get(&key).cloned().unwrap_or_default();
            let mut new = old.clone();
            match step {
                StepRecord::Intent(i) => {
                    if old.intent.as_ref().is_some_and(|o| o != i) {
                        return Err(execution_conflict("Step intent is immutable."));
                    }
                    if old.outcome.is_some() && old.intent.is_none() {
                        return Err(execution_conflict("Cannot dispatch a completed pure step."));
                    }
                    new.intent = Some(i.clone());
                }
                StepRecord::Outcome(o) => {
                    if old.outcome.as_ref().is_some_and(|x| x != o) {
                        return Err(execution_conflict("Step already has an outcome."));
                    }
                    new.outcome = Some(o.clone());
                }
            }
            if new != old || !self.steps.contains_key(&key) {
                self.dirty_steps.insert(key.clone());
            }
            self.steps.insert(key, new);
        }
        for effect in &req.effects {
            if effect.execution_id != lease.execution_id {
                return Err(execution_conflict("Effect belongs to another execution."));
            }
            match self.steps.get(&effect.intent.step_key) {
                Some(s) if s.intent.as_ref() == Some(&effect.intent) => {}
                _ => return Err(execution_conflict("Effect must link to the persisted step intent.")),
            }
            let id = effect.effect_id();
            match self.effects.get(&id) {
                None => {
                    if effect.status != EffectStatus::Pending {
                        return Err(execution_conflict("New effects must be pending."));
                    }
                }
                Some(old) if old != effect => {
                    if old.intent != effect.intent {
                        return Err(execution_conflict("Effect intent is immutable."));
                    }
                    let allowed: &[EffectStatus] = match old.status {
                        EffectStatus::Pending => &[EffectStatus::Confirmed, EffectStatus::Indeterminate],
                        _ => &[],
                    };
                    if !allowed.contains(&effect.status) {
                        return Err(execution_conflict("Invalid effect transition; use resolve_effect."));
                    }
                }
                Some(_) => {}
            }
            if effect.resolution.is_some() || effect.resolved_by.is_some() {
                return Err(execution_conflict("Use resolve_effect to record operator resolution."));
            }
            self.dirty_effects.insert(id.clone());
            self.effects.insert(id, effect.clone());
        }
        for e in req.events {
            self.push_event(e);
        }
        self.run.state = req.state;
        self.run.cursor = req.cursor;
        self.run.status = req.status;
        self.run.journal_schema_version = JOURNAL_SCHEMA_VERSION;
        self.run.state_version = STATE_VERSION;
        if matches!(req.status, ExecutionStatus::Paused | ExecutionStatus::Completed | ExecutionStatus::Failed) {
            self.run.lease_owner = None;
            self.run.lease_expires_at = None;
        }
        self.touch();
        Ok(self.run.clone())
    }

    pub fn resolve(&mut self, lease: &ExecutionLease, effect_id: &str, resolution: EffectResolution, actor: &str, result: Value, reason: Option<&str>) -> Result<EffectRecord> {
        self.check(lease)?;
        if actor.is_empty() {
            return Err(NexuraError::Validation("actor must be non-empty.".into()));
        }
        let old = self.effects.get(effect_id).cloned().ok_or_else(|| NexuraError::NotFound(format!("effect '{effect_id}'")))?;
        match old.status {
            EffectStatus::Resolved => return Err(effect_already_resolved("Effect is already resolved.")),
            EffectStatus::Indeterminate => {}
            _ => return Err(execution_conflict("Only indeterminate effects may be resolved.")),
        }
        let mut effect = old;
        effect.status = EffectStatus::Resolved;
        effect.resolution = Some(resolution);
        effect.result = result;
        effect.resolved_by = Some(actor.to_string());
        self.effects.insert(effect_id.to_string(), effect.clone());
        self.dirty_effects.insert(effect_id.to_string());
        let mut ev = json!({"type": "effect_resolved", "effect_id": effect_id, "resolution": resolution.as_str(), "actor": actor});
        if let Some(r) = reason {
            ev["reason"] = json!(r);
        }
        self.push_event(ev);
        if self.run.status == ExecutionStatus::Paused {
            self.run.lease_owner = None;
            self.run.lease_expires_at = None;
        }
        self.touch();
        Ok(effect)
    }
}

pub(crate) fn recoverable(run: &ExecutionRun, now: f64, workspace: Option<&str>) -> bool {
    matches!(run.status, ExecutionStatus::Running | ExecutionStatus::Interrupted)
        && workspace.is_none_or(|w| w == run.execution_id.workspace_id)
        && (run.lease_owner.is_none() || run.lease_expires_at.is_none_or(|e| e <= now))
}

// ------------------------------------------------------------------------------- in memory

/// In-process [`ExecutionStore`] (tests, single-process durability checks). Runs are lost on
/// exit; use `SqliteExecutionStore` for crash recovery across processes.
#[derive(Default, Clone)]
pub struct InMemoryExecutionStore {
    runs: Arc<Mutex<HashMap<ExecutionId, ExecutionSnapshot>>>,
}

impl InMemoryExecutionStore {
    /// An empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Run `f` on the stored snapshot of `id` as a transaction and write the result back.
    fn edit<T>(&self, id: &ExecutionId, f: impl FnOnce(&mut Txn) -> Result<T>) -> Result<T> {
        let mut g = self.runs.lock();
        let snap = g.get_mut(id).ok_or_else(|| NexuraError::NotFound(format!("run '{}'", id.run_id)))?;
        let last = snap.events.last().map(|e| e.sequence).unwrap_or(0);
        let mut tx = Txn::new(snap.run.clone(), snap.steps.clone(), snap.effects.clone(), last, now_secs());
        let out = f(&mut tx)?;
        if tx.run_dirty {
            snap.run = tx.run;
        }
        for k in &tx.dirty_steps {
            if let Some(s) = tx.steps.get(k) {
                snap.steps.insert(k.clone(), s.clone());
            }
        }
        for k in &tx.dirty_effects {
            if let Some(e) = tx.effects.get(k) {
                snap.effects.insert(k.clone(), e.clone());
            }
        }
        snap.events.extend(tx.new_events);
        Ok(out)
    }
}

#[async_trait]
impl ExecutionStore for InMemoryExecutionStore {
    async fn init_db(&self) -> Result<()> {
        Ok(())
    }
    async fn create(&self, params: CreateRun) -> Result<ExecutionRun> {
        let run = build_run(&params, now_secs())?;
        let mut g = self.runs.lock();
        if g.contains_key(&run.execution_id) {
            return Err(execution_conflict("Execution already exists."));
        }
        g.insert(run.execution_id.clone(), ExecutionSnapshot { run: run.clone(), steps: BTreeMap::new(), effects: BTreeMap::new(), events: Vec::new() });
        Ok(run)
    }
    async fn get(&self, id: &ExecutionId) -> Result<Option<ExecutionSnapshot>> {
        Ok(self.runs.lock().get(id).cloned())
    }
    async fn claim(&self, id: &ExecutionId, owner: &str, ttl: Duration, digest: &str) -> Result<Option<ExecutionLease>> {
        self.edit(id, |tx| tx.claim(owner, ttl, digest))
    }
    async fn renew(&self, lease: &ExecutionLease, ttl: Duration) -> Result<ExecutionLease> {
        self.edit(&lease.execution_id, |tx| tx.renew(lease, ttl))
    }
    async fn release(&self, lease: &ExecutionLease) -> Result<()> {
        self.edit(&lease.execution_id, |tx| tx.release(lease))
    }
    async fn commit(&self, lease: &ExecutionLease, req: CommitRequest) -> Result<ExecutionRun> {
        self.edit(&lease.execution_id, |tx| tx.commit(lease, req))
    }
    async fn list_recoverable(&self, workspace_id: Option<&str>) -> Result<Vec<ExecutionRun>> {
        let now = now_secs();
        let mut v: Vec<ExecutionRun> = self.runs.lock().values().filter(|s| recoverable(&s.run, now, workspace_id)).map(|s| s.run.clone()).collect();
        v.sort_by(|a, b| a.execution_id.cmp(&b.execution_id));
        Ok(v)
    }
    async fn resolve_effect(
        &self,
        lease: &ExecutionLease,
        effect_id: &str,
        resolution: EffectResolution,
        actor: &str,
        result: Value,
        reason: Option<&str>,
    ) -> Result<EffectRecord> {
        self.edit(&lease.execution_id, |tx| tx.resolve(lease, effect_id, resolution, actor, result, reason))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::ToolEffect;
    use serde_json::Map;

    pub(crate) fn eid() -> ExecutionId {
        ExecutionId::new("ws", "run-1").unwrap()
    }

    fn state() -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("agent".into(), json!("a"));
        m
    }

    fn intent(key: &str) -> StepIntent {
        StepIntent::new(key, "digest", idempotency_key_for("ws", "run-1", key), ToolEffect::NonIdempotent)
    }

    #[tokio::test]
    async fn lease_lifecycle_and_fencing_tokens() {
        let s = InMemoryExecutionStore::new();
        let run = s.create(CreateRun::agent(eid(), "owner-a", "d1", state(), Duration::from_millis(80))).await.unwrap();
        assert_eq!(run.fencing_token, 1);
        let lease_a = run.lease().unwrap();
        // a live competitor is refused, the owner re-claims without a new token
        assert!(s.claim(&eid(), "owner-b", Duration::from_secs(1), "d1").await.unwrap().is_none());
        let same = s.claim(&eid(), "owner-a", Duration::from_millis(80), "d1").await.unwrap().unwrap();
        assert_eq!(same.fencing_token, 1);
        // a different definition digest is refused
        assert!(is_definition_mismatch(&s.claim(&eid(), "owner-a", Duration::from_secs(1), "other").await.unwrap_err()));
        tokio::time::sleep(Duration::from_millis(120)).await;
        // expired: another owner takes it with a bigger token and the old handle is fenced
        let lease_b = s.claim(&eid(), "owner-b", Duration::from_secs(5), "d1").await.unwrap().unwrap();
        assert_eq!(lease_b.fencing_token, 2);
        assert!(is_lease_lost(&s.renew(&lease_a, Duration::from_secs(1)).await.unwrap_err()));
        assert!(is_lease_lost(&s.commit(&lease_a, CommitRequest::new(state())).await.unwrap_err()));
        assert!(is_lease_lost(&s.release(&lease_a).await.unwrap_err()));
        s.commit(&lease_b, CommitRequest::new(state())).await.unwrap();
        // release keeps the token; the next claim bumps it
        s.release(&lease_b).await.unwrap();
        let lease_c = s.claim(&eid(), "owner-c", Duration::from_secs(5), "d1").await.unwrap().unwrap();
        assert_eq!(lease_c.fencing_token, 3);
    }

    #[tokio::test]
    async fn expired_lease_cannot_commit_even_for_its_owner() {
        let s = InMemoryExecutionStore::new();
        let run = s.create(CreateRun::agent(eid(), "o", "d", state(), Duration::from_millis(30))).await.unwrap();
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(is_lease_lost(&s.commit(&run.lease().unwrap(), CommitRequest::new(state())).await.unwrap_err()));
        assert_eq!(s.list_recoverable(Some("ws")).await.unwrap().len(), 1);
        assert!(s.list_recoverable(Some("other")).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn journal_facts_are_immutable_and_effects_follow_the_state_machine() {
        let s = InMemoryExecutionStore::new();
        let run = s.create(CreateRun::agent(eid(), "o", "d", state(), Duration::from_secs(5))).await.unwrap();
        let lease = run.lease().unwrap();
        let key = "turn:1/call:c1";
        let i = intent(key);
        let eff = EffectRecord::pending(eid(), i.clone());
        let mut req = CommitRequest::new(state());
        req.steps = vec![StepRecord::Intent(i.clone())];
        req.effects = vec![eff.clone()];
        req.events = vec![json!({"type": "tool_dispatched", "step_key": key})];
        s.commit(&lease, req).await.unwrap();
        // a different intent for the same step is refused
        let mut other = i.clone();
        other.payload_digest = "changed".into();
        let mut bad = CommitRequest::new(state());
        bad.steps = vec![StepRecord::Intent(other)];
        assert!(is_execution_conflict(&s.commit(&lease, bad).await.unwrap_err()));
        // an effect needs its persisted intent
        let mut orphan = CommitRequest::new(state());
        orphan.effects = vec![EffectRecord::pending(eid(), intent("turn:1/call:zzz"))];
        assert!(is_execution_conflict(&s.commit(&lease, orphan).await.unwrap_err()));
        // pending -> confirmed is allowed, confirmed -> indeterminate is not
        let mut done = eff.clone();
        done.status = EffectStatus::Confirmed;
        done.result = json!("ok");
        let mut ok = CommitRequest::new(state());
        ok.steps = vec![StepRecord::Outcome(StepOutcome { step_key: key.into(), status: StepStatus::Completed, output: json!("ok") })];
        ok.effects = vec![done.clone()];
        s.commit(&lease, ok).await.unwrap();
        let mut back = done.clone();
        back.status = EffectStatus::Indeterminate;
        let mut bad = CommitRequest::new(state());
        bad.effects = vec![back];
        assert!(is_execution_conflict(&s.commit(&lease, bad).await.unwrap_err()));
        // an outcome cannot be rewritten
        let mut bad = CommitRequest::new(state());
        bad.steps = vec![StepRecord::Outcome(StepOutcome { step_key: key.into(), status: StepStatus::Failed, output: json!("x") })];
        assert!(is_execution_conflict(&s.commit(&lease, bad).await.unwrap_err()));
        let snap = s.get(&eid()).await.unwrap().unwrap();
        assert_eq!(snap.events.len(), 1);
        assert_eq!(snap.events[0].sequence, 1);
        assert_eq!(snap.effects[&eff.effect_id()].status, EffectStatus::Confirmed);
    }

    #[tokio::test]
    async fn resolve_only_indeterminate_effects_once() {
        let s = InMemoryExecutionStore::new();
        let run = s.create(CreateRun::agent(eid(), "o", "d", state(), Duration::from_secs(5))).await.unwrap();
        let lease = run.lease().unwrap();
        let key = "turn:1/call:c1";
        let i = intent(key);
        let eff = EffectRecord::pending(eid(), i.clone());
        let mut req = CommitRequest::new(state());
        req.steps = vec![StepRecord::Intent(i)];
        req.effects = vec![eff.clone()];
        s.commit(&lease, req).await.unwrap();
        let id = eff.effect_id();
        assert!(is_execution_conflict(&s.resolve_effect(&lease, &id, EffectResolution::Confirmed, "me", json!(1), None).await.unwrap_err()));
        let mut ind = eff.clone();
        ind.status = EffectStatus::Indeterminate;
        let mut req = CommitRequest::new(state());
        req.effects = vec![ind];
        s.commit(&lease, req).await.unwrap();
        let rec = s.resolve_effect(&lease, &id, EffectResolution::NotApplied, "me", json!("why"), Some("checked")).await.unwrap();
        assert_eq!((rec.status, rec.resolution, rec.resolved_by.as_deref()), (EffectStatus::Resolved, Some(EffectResolution::NotApplied), Some("me")));
        assert!(is_effect_already_resolved(&s.resolve_effect(&lease, &id, EffectResolution::Confirmed, "me", json!(1), None).await.unwrap_err()));
        let snap = s.get(&eid()).await.unwrap().unwrap();
        assert_eq!(snap.events.last().unwrap().event_type, "effect_resolved");
    }

    #[tokio::test]
    async fn paused_and_terminal_commits_release_the_lease() {
        let s = InMemoryExecutionStore::new();
        let run = s.create(CreateRun::agent(eid(), "o", "d", state(), Duration::from_secs(5))).await.unwrap();
        let lease = run.lease().unwrap();
        let mut req = CommitRequest::new(state());
        req.status = ExecutionStatus::Paused;
        let paused = s.commit(&lease, req).await.unwrap();
        assert!(paused.lease_owner.is_none());
        let again = s.claim(&eid(), "p", Duration::from_secs(5), "d").await.unwrap().unwrap();
        let mut req = CommitRequest::new(state());
        req.status = ExecutionStatus::Completed;
        s.commit(&again, req).await.unwrap();
        assert!(is_execution_conflict(&s.claim(&eid(), "q", Duration::from_secs(5), "d").await.unwrap_err()));
        assert!(s.create(CreateRun::agent(eid(), "o", "d", state(), Duration::from_secs(5))).await.is_err());
    }
}
