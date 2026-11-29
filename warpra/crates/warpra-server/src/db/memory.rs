//! In-process [`MetaStore`] (backend `memory`, single replica, data lost on exit).

use std::collections::{BTreeMap, HashMap};

use async_trait::async_trait;
use parking_lot::Mutex;
use serde_json::{Map, Value};
use uuid::Uuid;

use super::{
    page_assistants, page_threads, page_versions, AssistantFilter, AssistantPatch, AssistantQuery, AssistantRow, AssistantVersionRow, BackendKind, CronRow, DbError,
    DbResult, Inserted, MetaStore, RunEventRow, RunRow, SetVersion, ThreadFilter, ThreadPatch, ThreadQuery, ThreadRow, ThreadStateCache,
};
use crate::model::{IfExists, Page, RunStatus, ThreadStatus};
use crate::util::now;

/// All tables of the memory backend. The run builder extends the run / event / cron maps.
#[derive(Debug, Default)]
pub struct MemTables {
    /// Assistants by id.
    pub assistants: HashMap<Uuid, AssistantRow>,
    /// Versions by `(assistant, version)`.
    pub versions: BTreeMap<(Uuid, i32), AssistantVersionRow>,
    /// Threads by id.
    pub threads: HashMap<Uuid, ThreadRow>,
    /// Runs by id.
    pub runs: HashMap<Uuid, RunRow>,
    /// Run events by `(run, seq)`.
    pub run_events: BTreeMap<(Uuid, i64), RunEventRow>,
    /// Crons by id.
    pub crons: HashMap<Uuid, CronRow>,
}

impl MemTables {
    /// Spec 7.3 rule 1.
    pub fn thread_busy(&self, id: Uuid) -> bool {
        let t = now();
        self.runs.values().any(|r| r.thread_id == id && (r.status == RunStatus::Running || (r.status == RunStatus::Pending && r.run_at <= t)))
    }

    /// Recompute and store a thread's status (bumps `updated_at` on change).
    pub fn recompute(&mut self, id: Uuid) -> Option<ThreadRow> {
        let busy = self.thread_busy(id);
        let th = self.threads.get_mut(&id)?;
        let s = ThreadStatus::derive(busy, th.last_error.is_some(), th.has_next);
        if s != th.status {
            th.status = s;
            th.updated_at = now();
        }
        Some(th.clone())
    }
}

/// [`MetaStore`] over [`MemTables`] behind one mutex (every method is atomic).
#[derive(Debug, Default)]
pub struct MemoryMetaStore {
    /// The tables (crate-visible for the run / cron stores).
    pub(crate) tables: Mutex<MemTables>,
}

impl MemoryMetaStore {
    /// Empty store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Lock the tables (for the run / cron stores of the memory backend and for tests).
    pub fn tables(&self) -> parking_lot::MutexGuard<'_, MemTables> {
        self.tables.lock()
    }
}

#[async_trait]
impl MetaStore for MemoryMetaStore {
    fn kind(&self) -> BackendKind {
        BackendKind::Memory
    }

    async fn ping(&self) -> DbResult<()> {
        Ok(())
    }

    async fn applied_migrations(&self) -> DbResult<Vec<i64>> {
        Ok(super::migrations::known_versions())
    }

    async fn upsert_default_assistant(&self, row: AssistantRow) -> DbResult<AssistantRow> {
        let mut t = self.tables.lock();
        if let Some(existing) = t.assistants.get(&row.assistant_id) {
            return Ok(existing.clone());
        }
        t.versions.insert((row.assistant_id, row.version), row.version_row());
        t.assistants.insert(row.assistant_id, row.clone());
        Ok(row)
    }

    async fn create_assistant(&self, row: AssistantRow, if_exists: IfExists) -> DbResult<Inserted<AssistantRow>> {
        let mut t = self.tables.lock();
        if let Some(existing) = t.assistants.get(&row.assistant_id) {
            return match if_exists {
                IfExists::DoNothing => Ok(Inserted::Existing(existing.clone())),
                IfExists::Raise => Err(DbError::Conflict(format!("assistant {} already exists", row.assistant_id))),
            };
        }
        t.versions.insert((row.assistant_id, row.version), row.version_row());
        t.assistants.insert(row.assistant_id, row.clone());
        Ok(Inserted::Created(row))
    }

    async fn get_assistant(&self, id: Uuid) -> DbResult<Option<AssistantRow>> {
        Ok(self.tables.lock().assistants.get(&id).cloned())
    }

    async fn update_assistant(&self, id: Uuid, patch: &AssistantPatch) -> DbResult<Option<AssistantRow>> {
        let mut t = self.tables.lock();
        let Some(cur) = t.assistants.get(&id).cloned() else { return Ok(None) };
        let max = t.versions.range((id, i32::MIN)..=(id, i32::MAX)).map(|(k, _)| k.1).max().unwrap_or(cur.version);
        let mut n = patch.apply(&cur);
        let ts = now();
        n.version = max + 1;
        n.created_at = ts;
        n.updated_at = ts;
        t.versions.insert((id, n.version), n.version_row());
        t.assistants.insert(id, n.clone());
        Ok(Some(n))
    }

    async fn delete_assistant(&self, id: Uuid) -> DbResult<bool> {
        let mut t = self.tables.lock();
        let existed = t.assistants.remove(&id).is_some();
        t.versions.retain(|k, _| k.0 != id);
        Ok(existed)
    }

    async fn search_assistants(&self, q: &AssistantQuery) -> DbResult<Page<AssistantRow>> {
        let rows: Vec<AssistantRow> = self.tables.lock().assistants.values().cloned().collect();
        Ok(page_assistants(rows, q))
    }

    async fn count_assistants(&self, f: &AssistantFilter) -> DbResult<u64> {
        Ok(self.tables.lock().assistants.values().filter(|r| f.matches(r)).count() as u64)
    }

    async fn list_assistant_versions(&self, id: Uuid, metadata: Option<&Map<String, Value>>, limit: u64, offset: u64) -> DbResult<Option<Vec<AssistantVersionRow>>> {
        let t = self.tables.lock();
        if !t.assistants.contains_key(&id) {
            return Ok(None);
        }
        let rows: Vec<AssistantVersionRow> = t.versions.range((id, i32::MIN)..=(id, i32::MAX)).map(|(_, v)| v.clone()).collect();
        Ok(Some(page_versions(rows, metadata, limit, offset)))
    }

    async fn set_assistant_version(&self, id: Uuid, version: i32) -> DbResult<SetVersion> {
        let mut t = self.tables.lock();
        let Some(cur) = t.assistants.get(&id).cloned() else { return Ok(SetVersion::NoAssistant) };
        let Some(v) = t.versions.get(&(id, version)).cloned() else { return Ok(SetVersion::NoVersion) };
        let n = AssistantRow {
            assistant_id: id,
            graph_id: v.graph_id,
            name: v.name,
            description: v.description,
            config: v.config,
            context: v.context,
            metadata: v.metadata,
            version: v.version,
            is_default: cur.is_default,
            created_at: v.created_at,
            updated_at: now(),
        };
        t.assistants.insert(id, n.clone());
        Ok(SetVersion::Done(Box::new(n)))
    }

    async fn create_thread(&self, row: ThreadRow, if_exists: IfExists) -> DbResult<Inserted<ThreadRow>> {
        let mut t = self.tables.lock();
        if let Some(existing) = t.threads.get(&row.thread_id) {
            return match if_exists {
                IfExists::DoNothing => Ok(Inserted::Existing(existing.clone())),
                IfExists::Raise => Err(DbError::Conflict(format!("thread {} already exists", row.thread_id))),
            };
        }
        t.threads.insert(row.thread_id, row.clone());
        Ok(Inserted::Created(row))
    }

    async fn get_thread(&self, id: Uuid) -> DbResult<Option<ThreadRow>> {
        Ok(self.tables.lock().threads.get(&id).cloned())
    }

    async fn update_thread(&self, id: Uuid, patch: &ThreadPatch) -> DbResult<Option<ThreadRow>> {
        let mut t = self.tables.lock();
        let Some(cur) = t.threads.get(&id) else { return Ok(None) };
        let mut n = patch.apply(cur);
        n.updated_at = now();
        t.threads.insert(id, n.clone());
        Ok(Some(n))
    }

    async fn delete_thread(&self, id: Uuid) -> DbResult<bool> {
        let mut t = self.tables.lock();
        let existed = t.threads.remove(&id).is_some();
        let runs: Vec<Uuid> = t.runs.values().filter(|r| r.thread_id == id).map(|r| r.run_id).collect();
        t.runs.retain(|_, r| r.thread_id != id);
        t.run_events.retain(|k, _| !runs.contains(&k.0));
        t.crons.retain(|_, c| c.thread_id != Some(id));
        Ok(existed)
    }

    async fn search_threads(&self, q: &ThreadQuery) -> DbResult<Page<ThreadRow>> {
        let rows: Vec<ThreadRow> = self.tables.lock().threads.values().cloned().collect();
        Ok(page_threads(rows, q))
    }

    async fn count_threads(&self, f: &ThreadFilter) -> DbResult<u64> {
        Ok(self.tables.lock().threads.values().filter(|r| f.matches(r)).count() as u64)
    }

    async fn set_thread_state(&self, id: Uuid, cache: &ThreadStateCache) -> DbResult<Option<ThreadRow>> {
        let mut t = self.tables.lock();
        let Some(th) = t.threads.get_mut(&id) else { return Ok(None) };
        let ts = now();
        th.values = cache.values.clone();
        th.interrupts = cache.interrupts.clone();
        th.has_next = cache.has_next;
        if let Some(e) = &cache.error {
            th.last_error = Some(e.clone());
        } else if cache.clear_error {
            th.last_error = None;
        }
        th.state_updated_at = ts;
        th.updated_at = ts;
        Ok(t.recompute(id))
    }

    async fn recompute_thread_status(&self, id: Uuid) -> DbResult<Option<ThreadRow>> {
        Ok(self.tables.lock().recompute(id))
    }

    async fn thread_busy(&self, id: Uuid) -> DbResult<bool> {
        Ok(self.tables.lock().thread_busy(id))
    }

    async fn thread_has_active_runs(&self, id: Uuid) -> DbResult<bool> {
        Ok(self.tables.lock().runs.values().any(|r| r.thread_id == id && matches!(r.status, RunStatus::Pending | RunStatus::Running)))
    }

    async fn expired_threads(&self, limit: u64) -> DbResult<Vec<ThreadRow>> {
        let t = self.tables.lock();
        let n = now();
        let mut v: Vec<ThreadRow> = t.threads.values().filter(|r| r.expires_at.is_some_and(|e| e <= n)).cloned().collect();
        v.sort_by_key(|r| r.expires_at);
        v.truncate(limit as usize);
        Ok(v)
    }
}
