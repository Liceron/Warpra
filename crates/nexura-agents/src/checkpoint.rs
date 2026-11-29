//! Persistence seams for durable runs and single-use approvals.
//!
//! The runner calls [`CheckpointStore`] at its pause points (`model_next`, `tools_pending`,
//! `paused`, `completed`) and [`ApprovalStore`] when it issues and consumes interruptions. The
//! durable journal / recovery layer (lease, fencing, effect journal) is a separate component
//! built on these traits. A store that returns an execution store from
//! [`CheckpointStore::execution_store`] is *journal-capable*: the runner then leases each run
//! (claim + fencing), journals tool intents / outcomes and can recover the run after a crash.
//! In-memory implementations live here; `SqliteCheckpointStore` is the durable one.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::Result;
use parking_lot::Mutex;
use serde_json::Value;

use crate::durable::{checkpoint_lease_lost, DynExecutionStore, InMemoryExecutionStore};
use crate::events::now_secs;

/// Where a run can be resumed from.
#[async_trait]
pub trait CheckpointStore: Send + Sync {
    /// Save the latest checkpoint of a run. `phase` is one of `model_next`, `tools_pending`,
    /// `paused`, `completed`. `payload` is the self-contained JSON envelope the runner builds with
    /// [`encode_checkpoint`](crate::durable::encode_checkpoint):
    /// `{"schema_version": 1, "phase", "interruption": "<RunInterruption JSON>", ...}` (also for
    /// `paused`; decode it with [`decode_checkpoint`](crate::durable::decode_checkpoint)).
    /// Durable stores keep it as an object and add `phase` when it is missing.
    async fn save(&self, run_id: &str, phase: &str, payload: &Value) -> Result<()>;
    /// Latest `(phase, payload)` of a run.
    async fn load(&self, run_id: &str) -> Result<Option<(String, Value)>>;
    /// Delete a run's checkpoint (the runner does this on completion and failure).
    async fn delete(&self, run_id: &str) -> Result<()>;

    /// Like [`save`](Self::save) but fenced: `owner` is the run's recovery/execution lease
    /// holder (`None` outside durable runs). A stale holder, or an owner-less writer while a
    /// lease is live, fails with `CheckpointLeaseLost` (see
    /// [`is_checkpoint_lease_lost`](crate::durable::is_checkpoint_lease_lost)). A save by the
    /// holder renews its claim. The default ignores the owner and calls `save`.
    async fn save_fenced(&self, run_id: &str, phase: &str, payload: &Value, owner: Option<&str>) -> Result<()> {
        let _ = owner;
        self.save(run_id, phase, payload).await
    }
    /// Like [`delete`](Self::delete) but refused for a stale holder. A plain `delete` is an
    /// operator purge and always deletes. The default calls `delete`.
    async fn delete_fenced(&self, run_id: &str, owner: Option<&str>) -> Result<()> {
        let _ = owner;
        self.delete(run_id).await
    }
    /// Take the run's exclusive claim for `lease` (renewing it when `owner` already holds it).
    /// Returns false while another owner's claim is live. The default always succeeds.
    async fn claim(&self, run_id: &str, owner: &str, lease: Duration) -> Result<bool> {
        let _ = (run_id, owner, lease);
        Ok(true)
    }
    /// Give the claim back (only the holder's).
    async fn release(&self, run_id: &str, owner: &str) -> Result<()> {
        let _ = (run_id, owner);
        Ok(())
    }
    /// Run ids that still have a checkpoint, oldest update first.
    async fn list_incomplete(&self, limit: usize) -> Result<Vec<String>> {
        let _ = limit;
        Ok(Vec::new())
    }
    /// The execution journal living next to this store; `Some` makes the store journal-capable.
    fn execution_store(&self) -> Option<DynExecutionStore> {
        None
    }
    /// Workspace (tenant) id used for journal identities.
    fn workspace_id(&self) -> String {
        crate::durable::DEFAULT_WORKSPACE.to_string()
    }
}

/// Fence rule shared by the checkpoint stores. `held` is the live claim `(holder, ...)`.
pub(crate) fn check_fence(run_id: &str, owner: Option<&str>, held: Option<&str>) -> Result<()> {
    match (held, owner) {
        (None, Some(_)) => Err(checkpoint_lease_lost(format!("Recovery lease of run '{run_id}' is gone; checkpoint not written."))),
        (None, None) => Ok(()),
        (Some(h), Some(o)) if h == o => Ok(()),
        (Some(_), _) => Err(checkpoint_lease_lost(format!("Run '{run_id}' is being recovered by another caller; checkpoint not written."))),
    }
}

/// Trusted, immutable approval envelopes plus permanent consumption tombstones.
#[async_trait]
pub trait ApprovalStore: Send + Sync {
    /// Register once; refuse replacing an existing id with a different payload.
    async fn save_approval(&self, approval_id: &str, payload: &str, expires_at: f64) -> Result<()>;
    /// Load the trusted envelope (also after consumption).
    async fn load_approval(&self, approval_id: &str) -> Result<Option<String>>;
    /// Atomically consume an unexpired, matching, not-yet-consumed envelope; false otherwise.
    async fn consume_approval(&self, approval_id: &str, payload: &str) -> Result<bool>;
}

#[derive(Default)]
struct Inner {
    checkpoints: HashMap<String, (f64, String, Value)>,
    approvals: HashMap<String, (String, f64, bool)>,
    /// `run_id -> (owner, expires_at, lease_seconds)`
    claims: HashMap<String, (String, f64, f64)>,
}

/// In-memory [`CheckpointStore`] + [`ApprovalStore`]. [`new`](Self::new) is not journal-capable
/// (the runner only calls the checkpoint seam); [`durable`](Self::durable) pairs it with an
/// [`InMemoryExecutionStore`] so the runner leases, journals and can recover runs within the
/// process.
#[derive(Default, Clone)]
pub struct InMemoryCheckpointStore {
    inner: Arc<Mutex<Inner>>,
    exec: Option<InMemoryExecutionStore>,
    workspace: Option<String>,
}

impl InMemoryCheckpointStore {
    /// An empty store without a journal.
    pub fn new() -> Self {
        Self::default()
    }
    /// An empty journal-capable store.
    pub fn durable() -> Self {
        Self { exec: Some(InMemoryExecutionStore::new()), ..Self::default() }
    }
    /// A journal-capable store over an existing execution store.
    pub fn with_execution_store(exec: InMemoryExecutionStore) -> Self {
        Self { exec: Some(exec), ..Self::default() }
    }
    /// Use `workspace` for journal identities instead of `default`.
    pub fn with_workspace(mut self, workspace: impl Into<String>) -> Self {
        self.workspace = Some(workspace.into());
        self
    }
    fn live_holder(g: &Inner, run_id: &str) -> Option<String> {
        g.claims.get(run_id).filter(|(_, exp, _)| *exp > now_secs()).map(|(o, _, _)| o.clone())
    }
}

#[async_trait]
impl CheckpointStore for InMemoryCheckpointStore {
    async fn save(&self, run_id: &str, phase: &str, payload: &Value) -> Result<()> {
        self.save_fenced(run_id, phase, payload, None).await
    }
    async fn load(&self, run_id: &str) -> Result<Option<(String, Value)>> {
        Ok(self.inner.lock().checkpoints.get(run_id).map(|(_, p, v)| (p.clone(), v.clone())))
    }
    async fn delete(&self, run_id: &str) -> Result<()> {
        self.inner.lock().checkpoints.remove(run_id);
        Ok(())
    }
    async fn save_fenced(&self, run_id: &str, phase: &str, payload: &Value, owner: Option<&str>) -> Result<()> {
        let mut g = self.inner.lock();
        // Without a journal (plain checkpoint use) nothing is fenced unless an owner is given.
        let held = Self::live_holder(&g, run_id);
        if owner.is_some() || held.is_some() {
            check_fence(run_id, owner, held.as_deref())?;
        }
        if let (Some(o), Some((owner_now, exp, secs))) = (owner, g.claims.get_mut(run_id)) {
            if owner_now == o {
                *exp = now_secs() + *secs;
            }
        }
        g.checkpoints.insert(run_id.into(), (now_secs(), phase.into(), payload.clone()));
        Ok(())
    }
    async fn delete_fenced(&self, run_id: &str, owner: Option<&str>) -> Result<()> {
        let mut g = self.inner.lock();
        let held = Self::live_holder(&g, run_id);
        if owner.is_some() || held.is_some() {
            check_fence(run_id, owner, held.as_deref())?;
        }
        g.checkpoints.remove(run_id);
        Ok(())
    }
    async fn claim(&self, run_id: &str, owner: &str, lease: Duration) -> Result<bool> {
        let mut g = self.inner.lock();
        if let Some(h) = Self::live_holder(&g, run_id) {
            if h != owner {
                return Ok(false);
            }
        }
        g.claims.insert(run_id.into(), (owner.into(), now_secs() + lease.as_secs_f64(), lease.as_secs_f64()));
        Ok(true)
    }
    async fn release(&self, run_id: &str, owner: &str) -> Result<()> {
        let mut g = self.inner.lock();
        if g.claims.get(run_id).is_some_and(|(o, _, _)| o == owner) {
            g.claims.remove(run_id);
        }
        Ok(())
    }
    async fn list_incomplete(&self, limit: usize) -> Result<Vec<String>> {
        let g = self.inner.lock();
        let mut v: Vec<(f64, String)> = g.checkpoints.iter().map(|(k, (t, _, _))| (*t, k.clone())).collect();
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        Ok(v.into_iter().take(limit).map(|(_, k)| k).collect())
    }
    fn execution_store(&self) -> Option<DynExecutionStore> {
        self.exec.clone().map(|e| Arc::new(e) as DynExecutionStore)
    }
    fn workspace_id(&self) -> String {
        self.workspace.clone().unwrap_or_else(|| crate::durable::DEFAULT_WORKSPACE.to_string())
    }
}

#[async_trait]
impl ApprovalStore for InMemoryCheckpointStore {
    async fn save_approval(&self, id: &str, payload: &str, expires_at: f64) -> Result<()> {
        let mut g = self.inner.lock();
        match g.approvals.get(id) {
            Some((p, _, _)) if p != payload => Err(nexura_core::NexuraError::ApprovalDecision(
                "An approval with this id already exists with a different payload.".into(),
            )),
            Some(_) => Ok(()),
            None => {
                g.approvals.insert(id.into(), (payload.into(), expires_at, false));
                Ok(())
            }
        }
    }
    async fn load_approval(&self, id: &str) -> Result<Option<String>> {
        Ok(self.inner.lock().approvals.get(id).map(|(p, _, _)| p.clone()))
    }
    async fn consume_approval(&self, id: &str, payload: &str) -> Result<bool> {
        let mut g = self.inner.lock();
        match g.approvals.get_mut(id) {
            Some((p, exp, consumed)) if !*consumed && p == payload && *exp > now_secs() => {
                *consumed = true;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn approvals_are_single_use_and_immutable() {
        let s = InMemoryCheckpointStore::new();
        let future = now_secs() + 60.0;
        s.save_approval("a", "p", future).await.unwrap();
        s.save_approval("a", "p", future).await.unwrap();
        assert!(s.save_approval("a", "other", future).await.is_err());
        assert!(!s.consume_approval("a", "wrong").await.unwrap());
        assert!(s.consume_approval("a", "p").await.unwrap());
        assert!(!s.consume_approval("a", "p").await.unwrap());
        assert_eq!(s.load_approval("a").await.unwrap().as_deref(), Some("p"));
        s.save_approval("old", "p", now_secs() - 1.0).await.unwrap();
        assert!(!s.consume_approval("old", "p").await.unwrap());
    }

    #[tokio::test]
    async fn checkpoints_roundtrip() {
        let s = InMemoryCheckpointStore::new();
        s.save("r", "model_next", &serde_json::json!({"turn": 1})).await.unwrap();
        assert_eq!(s.load("r").await.unwrap().unwrap().0, "model_next");
        s.delete("r").await.unwrap();
        assert!(s.load("r").await.unwrap().is_none());
    }
}
