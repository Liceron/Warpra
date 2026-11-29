//! [`RunStore`] and [`CronStore`] of the memory backend: every operation runs under the table mutex.

use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use uuid::Uuid;

use super::memory::{MemTables, MemoryMetaStore};
use super::{recovery_exhausted, CronRow, DbResult, RunEventRow, RunRow, ThreadRow};
use crate::cron::{page_crons, CronFilter, CronSort, CronStore, NextFire};
use crate::error::ApiError;
use crate::model::{MultitaskStrategy, Page, RunStatus, SortOrder};
use crate::queue::{ActiveFilter, CancelAction, CancelReason, CreatedRun, NewRun, Recovery, RunOutcome, RunStore, ThreadTarget};
use crate::util::now;

fn secs(d: Duration) -> chrono::Duration {
    chrono::Duration::microseconds(d.as_micros() as i64)
}

fn after(seconds: f64) -> DateTime<Utc> {
    crate::util::trunc_micros(now() + chrono::Duration::microseconds((seconds.max(0.0) * 1e6) as i64))
}

impl MemTables {
    fn is_active(r: &RunRow) -> bool {
        matches!(r.status, RunStatus::Pending | RunStatus::Running)
    }

    /// Apply a cancel request to one run (spec 7.5); `None` for terminal / missing runs.
    fn cancel_one(&mut self, run_id: Uuid, action: CancelAction, reason: CancelReason) -> Option<RunRow> {
        let r = self.runs.get_mut(&run_id)?;
        let t = now();
        match r.status {
            RunStatus::Pending => match action {
                CancelAction::Interrupt => {
                    r.status = RunStatus::Interrupted;
                    r.cancel_reason = Some(reason.as_str().into());
                    r.cancel_requested = Some(action.as_str().into());
                    r.ended_at = Some(t);
                    r.updated_at = t;
                    let out = r.clone();
                    self.recompute(out.thread_id);
                    Some(out)
                }
                CancelAction::Rollback => {
                    let mut out = self.runs.remove(&run_id)?;
                    out.cancel_reason = Some(reason.as_str().into());
                    out.cancel_requested = Some(action.as_str().into());
                    self.run_events.retain(|k, _| k.0 != run_id);
                    self.recompute(out.thread_id);
                    Some(out)
                }
            },
            RunStatus::Running => {
                if r.cancel_requested.as_deref() != Some("rollback") {
                    r.cancel_requested = Some(action.as_str().into());
                }
                if r.cancel_reason.is_none() {
                    r.cancel_reason = Some(reason.as_str().into());
                }
                r.updated_at = t;
                Some(r.clone())
            }
            _ => None,
        }
    }

    fn claimable(&self, r: &RunRow, t: DateTime<Utc>) -> bool {
        r.status == RunStatus::Pending
            && r.run_at <= t
            && !self.runs.values().any(|x| x.thread_id == r.thread_id && x.status == RunStatus::Running)
            && !self.runs.values().any(|y| {
                y.thread_id == r.thread_id && y.status == RunStatus::Pending && y.run_at <= t && (y.created_at, y.run_id) < (r.created_at, r.run_id)
            })
    }

    fn claim_one(&mut self, run_id: Uuid, worker_id: &str, lease: Duration) -> Option<RunRow> {
        let t = now();
        let r = self.runs.get_mut(&run_id)?;
        r.status = RunStatus::Running;
        r.worker_id = Some(worker_id.into());
        r.attempt += 1;
        r.started_at = r.started_at.or(Some(t));
        r.lease_expires_at = Some(t + secs(lease));
        r.updated_at = t;
        let out = r.clone();
        self.recompute(out.thread_id);
        Some(out)
    }

    /// Recover one running run whose worker is gone (spec 13.2).
    fn recover_one(&mut self, run_id: Uuid, max_attempts: u32, rec: &mut Recovery) {
        let t = now();
        let Some(r) = self.runs.get_mut(&run_id) else { return };
        let thread_id = r.thread_id;
        match r.cancel_action() {
            Some(CancelAction::Interrupt) => {
                r.status = RunStatus::Interrupted;
                r.worker_id = None;
                r.lease_expires_at = None;
                r.ended_at = Some(t);
                r.updated_at = t;
                rec.cancelled.push(r.clone());
            }
            Some(CancelAction::Rollback) => {
                if let Some(r) = self.runs.remove(&run_id) {
                    self.run_events.retain(|k, _| k.0 != run_id);
                    rec.cancelled.push(r);
                }
            }
            None if r.attempt as u32 >= max_attempts => {
                let err = recovery_exhausted(r.attempt);
                r.status = RunStatus::Error;
                r.error = Some(err.clone());
                r.output = Some(serde_json::json!({"__error__": err}));
                r.worker_id = None;
                r.lease_expires_at = None;
                r.ended_at = Some(t);
                r.updated_at = t;
                rec.failed.push(r.clone());
                if let Some(th) = self.threads.get_mut(&thread_id) {
                    th.last_error = Some(err);
                }
            }
            None => {
                r.status = RunStatus::Pending;
                r.worker_id = None;
                r.lease_expires_at = None;
                r.run_at = t;
                r.updated_at = t;
                rec.requeued.push(r.clone());
            }
        }
        self.recompute(thread_id);
    }
}

#[async_trait]
impl RunStore for MemoryMetaStore {
    async fn create_run(&self, run: NewRun, max_pending: u64) -> Result<CreatedRun, ApiError> {
        let mut t = self.tables();
        let pending = t.runs.values().filter(|r| r.status == RunStatus::Pending).count() as u64;
        if pending >= max_pending {
            return Err(ApiError::new(axum::http::StatusCode::TOO_MANY_REQUESTS, "queue_full", "too many pending runs; retry later"));
        }
        let tid = run.thread_id;
        match &run.thread {
            ThreadTarget::Existing => {
                if !t.threads.contains_key(&tid) {
                    return Err(ApiError::thread_not_found(tid));
                }
            }
            ThreadTarget::CreateIfMissing(m) => {
                t.threads.entry(tid).or_insert_with(|| ThreadRow::new(tid, m.clone()));
            }
            ThreadTarget::Temporary(m) | ThreadTarget::Fresh(m) => {
                let mut row = ThreadRow::new(tid, m.clone());
                row.temporary = matches!(run.thread, ThreadTarget::Temporary(_));
                t.threads.insert(tid, row);
            }
        }
        let active: Vec<Uuid> = t.runs.values().filter(|r| r.thread_id == tid && MemTables::is_active(r)).map(|r| r.run_id).collect();
        let mut cancelled = Vec::new();
        if !active.is_empty() {
            match run.multitask_strategy {
                MultitaskStrategy::Reject => return Err(ApiError::thread_busy(tid)),
                MultitaskStrategy::Enqueue => {}
                MultitaskStrategy::Interrupt | MultitaskStrategy::Rollback => {
                    let (action, reason) = if run.multitask_strategy == MultitaskStrategy::Interrupt {
                        (CancelAction::Interrupt, CancelReason::MultitaskInterrupt)
                    } else {
                        (CancelAction::Rollback, CancelReason::MultitaskRollback)
                    };
                    for id in active {
                        if let Some(r) = t.cancel_one(id, action, reason) {
                            cancelled.push(r);
                        }
                    }
                }
            }
        }
        let ts = now();
        let row = RunRow {
            run_id: run.run_id,
            thread_id: tid,
            assistant_id: run.assistant_id,
            status: RunStatus::Pending,
            metadata: run.metadata,
            kwargs: run.kwargs.clone(),
            multitask_strategy: run.multitask_strategy,
            cancel_reason: None,
            cancel_requested: None,
            run_at: if run.after_seconds > 0.0 { after(run.after_seconds) } else { ts },
            attempt: 0,
            worker_id: None,
            lease_expires_at: None,
            started_at: None,
            ended_at: None,
            output: None,
            error: None,
            webhook: run.webhook,
            next_seq: 1,
            log_truncated: false,
            created_at: ts,
            updated_at: ts,
        };
        t.runs.insert(row.run_id, row.clone());
        if let Some(th) = t.threads.get_mut(&tid) {
            super::apply_run_to_thread(th, &run.graph_id, run.assistant_id, &run.kwargs);
            th.updated_at = ts;
        }
        t.recompute(tid);
        Ok(CreatedRun { run: row, cancelled })
    }

    async fn get_run(&self, thread_id: Uuid, run_id: Uuid) -> DbResult<Option<RunRow>> {
        Ok(self.tables().runs.get(&run_id).filter(|r| r.thread_id == thread_id).cloned())
    }

    async fn get_run_by_id(&self, run_id: Uuid) -> DbResult<Option<RunRow>> {
        Ok(self.tables().runs.get(&run_id).cloned())
    }

    async fn list_runs(&self, thread_id: Uuid, status: Option<RunStatus>, limit: u64, offset: u64) -> DbResult<Vec<RunRow>> {
        let t = self.tables();
        let mut v: Vec<RunRow> = t.runs.values().filter(|r| r.thread_id == thread_id && status.is_none_or(|s| r.status == s)).cloned().collect();
        v.sort_by_key(|r| std::cmp::Reverse((r.created_at, r.run_id)));
        Ok(v.into_iter().skip(offset as usize).take(limit as usize).collect())
    }

    async fn delete_run(&self, thread_id: Uuid, run_id: Uuid) -> DbResult<bool> {
        let mut t = self.tables();
        if t.runs.get(&run_id).is_none_or(|r| r.thread_id != thread_id) {
            return Ok(false);
        }
        t.runs.remove(&run_id);
        t.run_events.retain(|k, _| k.0 != run_id);
        t.recompute(thread_id);
        Ok(true)
    }

    async fn claim(&self, worker_id: &str, slots: usize, lease: Duration) -> DbResult<Vec<RunRow>> {
        let mut t = self.tables();
        let ts = now();
        let mut cands: Vec<RunRow> = t.runs.values().filter(|r| t.claimable(r, ts)).cloned().collect();
        cands.sort_by_key(|r| (r.run_at, r.created_at, r.run_id));
        let mut out = Vec::new();
        for c in cands.into_iter().take(slots) {
            if let Some(r) = t.claim_one(c.run_id, worker_id, lease) {
                out.push(r);
            }
        }
        Ok(out)
    }

    async fn claim_specific(&self, run_id: Uuid, worker_id: &str, lease: Duration) -> DbResult<Option<RunRow>> {
        let mut t = self.tables();
        let ok = t.runs.get(&run_id).is_some_and(|r| t.claimable(r, now()));
        Ok(if ok { t.claim_one(run_id, worker_id, lease) } else { None })
    }

    async fn heartbeat(&self, worker_id: &str, run_ids: &[Uuid], lease: Duration) -> DbResult<Vec<(Uuid, Option<CancelAction>)>> {
        let mut t = self.tables();
        let exp = now() + secs(lease);
        let mut out = Vec::new();
        for id in run_ids {
            if let Some(r) = t.runs.get_mut(id).filter(|r| r.status == RunStatus::Running && r.worker_id.as_deref() == Some(worker_id)) {
                r.lease_expires_at = Some(exp);
                out.push((*id, r.cancel_action()));
            }
        }
        Ok(out)
    }

    async fn finish(&self, run_id: Uuid, worker_id: &str, outcome: RunOutcome, next_seq: i64) -> DbResult<Option<RunRow>> {
        let mut t = self.tables();
        let Some(r) = t.runs.get_mut(&run_id).filter(|r| r.status == RunStatus::Running && r.worker_id.as_deref() == Some(worker_id)) else { return Ok(None) };
        let ts = now();
        let (status, output, error) = super::outcome_parts(outcome);
        r.status = status;
        r.output = output;
        r.error = error.clone();
        r.ended_at = Some(ts);
        r.updated_at = ts;
        r.lease_expires_at = None;
        r.next_seq = r.next_seq.max(next_seq);
        let out = r.clone();
        if let Some(th) = t.threads.get_mut(&out.thread_id) {
            match status {
                RunStatus::Error | RunStatus::Timeout => th.last_error = error,
                RunStatus::Success => th.last_error = None,
                _ => {}
            }
        }
        t.recompute(out.thread_id);
        Ok(Some(out))
    }

    async fn delete_owned(&self, run_id: Uuid, worker_id: &str) -> DbResult<bool> {
        let mut t = self.tables();
        let Some(r) = t.runs.get(&run_id).filter(|r| r.status == RunStatus::Running && r.worker_id.as_deref() == Some(worker_id)).cloned() else { return Ok(false) };
        t.runs.remove(&run_id);
        t.run_events.retain(|k, _| k.0 != run_id);
        t.recompute(r.thread_id);
        Ok(true)
    }

    async fn request_cancel(&self, run_ids: &[Uuid], action: CancelAction, reason: CancelReason) -> DbResult<Vec<RunRow>> {
        let mut t = self.tables();
        Ok(run_ids.iter().filter_map(|id| t.cancel_one(*id, action, reason)).collect())
    }

    async fn find_active(&self, f: &ActiveFilter) -> DbResult<Vec<RunRow>> {
        let t = self.tables();
        let mut v: Vec<RunRow> = t
            .runs
            .values()
            .filter(|r| (f.pending && r.status == RunStatus::Pending) || (f.running && r.status == RunStatus::Running))
            .filter(|r| f.thread_id.is_none_or(|x| r.thread_id == x) && f.assistant_id.is_none_or(|x| r.assistant_id == x))
            .cloned()
            .collect();
        v.sort_by_key(|r| (r.created_at, r.run_id));
        Ok(v)
    }

    async fn requeue_expired(&self, max_attempts: u32) -> DbResult<Recovery> {
        let mut t = self.tables();
        let ts = now();
        let ids: Vec<Uuid> = t.runs.values().filter(|r| r.status == RunStatus::Running && r.lease_expires_at.is_some_and(|l| l < ts)).map(|r| r.run_id).collect();
        let mut rec = Recovery::default();
        for id in ids {
            t.recover_one(id, max_attempts, &mut rec);
        }
        Ok(rec)
    }

    async fn recover_running(&self, worker_id: Option<&str>, max_attempts: u32) -> DbResult<Recovery> {
        let mut t = self.tables();
        let ids: Vec<Uuid> = t.runs.values().filter(|r| r.status == RunStatus::Running && worker_id.is_none_or(|w| r.worker_id.as_deref() == Some(w))).map(|r| r.run_id).collect();
        let mut rec = Recovery::default();
        for id in ids {
            t.recover_one(id, max_attempts, &mut rec);
        }
        Ok(rec)
    }

    async fn requeue_worker(&self, worker_id: &str, refund_attempt: bool) -> DbResult<Vec<RunRow>> {
        let mut t = self.tables();
        let ts = now();
        let mut out = Vec::new();
        let mut threads = Vec::new();
        for r in t.runs.values_mut().filter(|r| r.status == RunStatus::Running && r.worker_id.as_deref() == Some(worker_id)) {
            r.status = RunStatus::Pending;
            r.worker_id = None;
            r.lease_expires_at = None;
            r.run_at = ts;
            r.updated_at = ts;
            if refund_attempt {
                r.attempt = (r.attempt - 1).max(0);
            }
            threads.push(r.thread_id);
            out.push(r.clone());
        }
        for th in threads {
            t.recompute(th);
        }
        Ok(out)
    }

    async fn reserve_seq(&self, run_id: Uuid) -> DbResult<Option<i64>> {
        let mut t = self.tables();
        let max = t.run_events.range((run_id, i64::MIN)..=(run_id, i64::MAX)).map(|(k, _)| k.1).max().unwrap_or(0);
        Ok(t.runs.get_mut(&run_id).map(|r| {
            let s = r.next_seq.max(max + 1);
            r.next_seq = s + 1;
            s
        }))
    }

    async fn append_events(&self, events: &[RunEventRow]) -> DbResult<()> {
        let mut t = self.tables();
        for e in events {
            if t.runs.contains_key(&e.run_id) {
                t.run_events.insert((e.run_id, e.seq), e.clone());
            }
        }
        Ok(())
    }

    async fn read_events(&self, run_id: Uuid, after_seq: i64) -> DbResult<Vec<RunEventRow>> {
        let t = self.tables();
        Ok(t.run_events.range((run_id, after_seq.saturating_add(1))..=(run_id, i64::MAX)).map(|(_, e)| e.clone()).collect())
    }

    async fn max_seq(&self, run_id: Uuid) -> DbResult<i64> {
        let t = self.tables();
        Ok(t.run_events.range((run_id, i64::MIN)..=(run_id, i64::MAX)).map(|(k, _)| k.1).max().unwrap_or(0))
    }

    async fn set_log_truncated(&self, run_id: Uuid) -> DbResult<()> {
        if let Some(r) = self.tables().runs.get_mut(&run_id) {
            r.log_truncated = true;
        }
        Ok(())
    }

    async fn purge_events(&self, before: DateTime<Utc>) -> DbResult<u64> {
        let mut t = self.tables();
        let old: std::collections::HashSet<Uuid> = t.runs.values().filter(|r| r.status.is_terminal() && r.ended_at.is_some_and(|e| e < before)).map(|r| r.run_id).collect();
        let n = t.run_events.len();
        t.run_events.retain(|k, _| !old.contains(&k.0));
        Ok((n - t.run_events.len()) as u64)
    }

    async fn pending_count(&self) -> DbResult<u64> {
        Ok(self.tables().runs.values().filter(|r| r.status == RunStatus::Pending).count() as u64)
    }

    async fn stale_temporary_threads(&self, ended_before: DateTime<Utc>) -> DbResult<Vec<Uuid>> {
        let t = self.tables();
        Ok(t.threads
            .values()
            .filter(|th| th.temporary)
            .filter(|th| {
                let runs: Vec<&RunRow> = t.runs.values().filter(|r| r.thread_id == th.thread_id).collect();
                !runs.iter().any(|r| MemTables::is_active(r))
                    && match runs.iter().filter_map(|r| r.ended_at).max() {
                        Some(e) => e < ended_before,
                        None => th.created_at < ended_before,
                    }
            })
            .map(|th| th.thread_id)
            .collect())
    }
}

#[async_trait]
impl CronStore for MemoryMetaStore {
    async fn create_cron(&self, row: CronRow, max_enabled: u64) -> Result<CronRow, ApiError> {
        let mut t = self.tables();
        if row.enabled && t.crons.values().filter(|c| c.enabled).count() as u64 >= max_enabled {
            return Err(ApiError::unprocessable("cron_limit", format!("at most {max_enabled} enabled crons")));
        }
        if let Some(tid) = row.thread_id {
            if !t.threads.contains_key(&tid) {
                return Err(ApiError::thread_not_found(tid));
            }
        }
        t.crons.insert(row.cron_id, row.clone());
        Ok(row)
    }

    async fn get_cron(&self, id: Uuid) -> DbResult<Option<CronRow>> {
        Ok(self.tables().crons.get(&id).cloned())
    }

    async fn update_cron(&self, row: &CronRow) -> DbResult<Option<CronRow>> {
        let mut t = self.tables();
        let Some(c) = t.crons.get_mut(&row.cron_id) else { return Ok(None) };
        let created = c.created_at;
        *c = row.clone();
        c.created_at = created;
        c.updated_at = now();
        Ok(Some(c.clone()))
    }

    async fn delete_cron(&self, id: Uuid) -> DbResult<bool> {
        Ok(self.tables().crons.remove(&id).is_some())
    }

    async fn search_crons(&self, f: &CronFilter, sort_by: CronSort, order: SortOrder, limit: u64, offset: u64) -> DbResult<Page<CronRow>> {
        let rows: Vec<CronRow> = self.tables().crons.values().cloned().collect();
        Ok(page_crons(rows, f, sort_by, order, limit, offset))
    }

    async fn count_crons(&self, f: &CronFilter) -> DbResult<u64> {
        Ok(self.tables().crons.values().filter(|c| f.matches(c)).count() as u64)
    }

    async fn fire_due(&self, at: DateTime<Utc>, limit: u64, next: &NextFire) -> DbResult<Vec<CronRow>> {
        let mut t = self.tables();
        let mut due: Vec<CronRow> = t.crons.values().filter(|c| c.enabled && c.next_run_date.is_some_and(|d| d <= at)).cloned().collect();
        due.sort_by_key(|c| c.next_run_date);
        due.truncate(limit as usize);
        let ts = now();
        for c in &due {
            if let Some(row) = t.crons.get_mut(&c.cron_id) {
                row.next_run_date = next(c, at);
                row.updated_at = ts;
            }
        }
        Ok(due)
    }

    async fn disable_cron(&self, id: Uuid) -> DbResult<()> {
        if let Some(c) = self.tables().crons.get_mut(&id) {
            c.enabled = false;
            c.next_run_date = None;
            c.updated_at = now();
        }
        Ok(())
    }
}
