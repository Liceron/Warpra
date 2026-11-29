//! [`RunStore`] and [`CronStore`] on SQLite (single replica). Every transition runs in one
//! `BEGIN IMMEDIATE` transaction (SQLite serialises writers) together with the thread status
//! recompute; timestamps are fixed-width RFC 3339 text, so string comparisons order them.

use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::Value;
use sqlx::sqlite::{SqliteConnection, SqliteRow};
use sqlx::Row;
use uuid::Uuid;

use super::sqlite::{get_thread_c, insert_thread_c, json, opt_ts, recompute_c, rjson, rts, ruuid, ts, write_thread_c, SqliteMetaStore};
use super::{parse_strategy, recovery_exhausted, CronRow, DbResult, RunEventRow, RunRow, ThreadRow};
use crate::cron::{page_crons, CronFilter, CronSort, CronStore, NextFire};
use crate::error::ApiError;
use crate::model::{MultitaskStrategy, Page, RunStatus, SortOrder};
use crate::queue::{ActiveFilter, CancelAction, CancelReason, CreatedRun, NewRun, Recovery, RunOutcome, RunStore, ThreadTarget};
use crate::util::now;

fn opt_json(r: &SqliteRow, c: &str) -> DbResult<Option<Value>> {
    r.try_get::<Option<String>, _>(c)?.map(rjson).transpose()
}

fn opt_rts(r: &SqliteRow, c: &str) -> DbResult<Option<DateTime<Utc>>> {
    r.try_get::<Option<String>, _>(c)?.map(rts).transpose()
}

pub(crate) fn run_from_row(r: &SqliteRow) -> DbResult<RunRow> {
    Ok(RunRow {
        run_id: ruuid(r.try_get("run_id")?)?,
        thread_id: ruuid(r.try_get("thread_id")?)?,
        assistant_id: ruuid(r.try_get("assistant_id")?)?,
        status: RunStatus::parse(&r.try_get::<String, _>("status")?).unwrap_or(RunStatus::Error),
        metadata: rjson(r.try_get("metadata")?)?,
        kwargs: rjson(r.try_get("kwargs")?)?,
        multitask_strategy: parse_strategy(&r.try_get::<String, _>("multitask_strategy")?),
        cancel_reason: r.try_get("cancel_reason")?,
        cancel_requested: r.try_get("cancel_requested")?,
        run_at: rts(r.try_get("run_at")?)?,
        attempt: r.try_get::<i64, _>("attempt")? as i32,
        worker_id: r.try_get("worker_id")?,
        lease_expires_at: opt_rts(r, "lease_expires_at")?,
        started_at: opt_rts(r, "started_at")?,
        ended_at: opt_rts(r, "ended_at")?,
        output: opt_json(r, "output")?,
        error: opt_json(r, "error")?,
        webhook: r.try_get("webhook")?,
        next_seq: r.try_get("next_seq")?,
        log_truncated: r.try_get::<i64, _>("log_truncated")? != 0,
        created_at: rts(r.try_get("created_at")?)?,
        updated_at: rts(r.try_get("updated_at")?)?,
    })
}

async fn insert_run_c(c: &mut SqliteConnection, r: &RunRow) -> DbResult<()> {
    sqlx::query(
        "INSERT INTO nexura_lgs_runs (run_id, thread_id, assistant_id, status, metadata, kwargs, multitask_strategy, cancel_reason, cancel_requested, run_at, attempt, worker_id, lease_expires_at, started_at, ended_at, output, error, webhook, next_seq, log_truncated, created_at, updated_at)
         VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    )
    .bind(r.run_id.to_string())
    .bind(r.thread_id.to_string())
    .bind(r.assistant_id.to_string())
    .bind(r.status.as_str())
    .bind(json(&r.metadata))
    .bind(json(&r.kwargs))
    .bind(r.multitask_strategy.as_str())
    .bind(&r.cancel_reason)
    .bind(&r.cancel_requested)
    .bind(ts(&r.run_at))
    .bind(r.attempt as i64)
    .bind(&r.worker_id)
    .bind(opt_ts(&r.lease_expires_at))
    .bind(opt_ts(&r.started_at))
    .bind(opt_ts(&r.ended_at))
    .bind(r.output.as_ref().map(json))
    .bind(r.error.as_ref().map(json))
    .bind(&r.webhook)
    .bind(r.next_seq)
    .bind(r.log_truncated as i64)
    .bind(ts(&r.created_at))
    .bind(ts(&r.updated_at))
    .execute(&mut *c)
    .await?;
    Ok(())
}

async fn write_run_c(c: &mut SqliteConnection, r: &RunRow) -> DbResult<()> {
    sqlx::query(
        "UPDATE nexura_lgs_runs SET status = ?, cancel_reason = ?, cancel_requested = ?, run_at = ?, attempt = ?, worker_id = ?, lease_expires_at = ?, started_at = ?, ended_at = ?,
         output = ?, error = ?, next_seq = ?, log_truncated = ?, updated_at = ? WHERE run_id = ?",
    )
    .bind(r.status.as_str())
    .bind(&r.cancel_reason)
    .bind(&r.cancel_requested)
    .bind(ts(&r.run_at))
    .bind(r.attempt as i64)
    .bind(&r.worker_id)
    .bind(opt_ts(&r.lease_expires_at))
    .bind(opt_ts(&r.started_at))
    .bind(opt_ts(&r.ended_at))
    .bind(r.output.as_ref().map(json))
    .bind(r.error.as_ref().map(json))
    .bind(r.next_seq)
    .bind(r.log_truncated as i64)
    .bind(ts(&r.updated_at))
    .bind(r.run_id.to_string())
    .execute(&mut *c)
    .await?;
    Ok(())
}

async fn get_run_c(c: &mut SqliteConnection, id: Uuid) -> DbResult<Option<RunRow>> {
    let r = sqlx::query("SELECT * FROM nexura_lgs_runs WHERE run_id = ?").bind(id.to_string()).fetch_optional(&mut *c).await?;
    r.as_ref().map(run_from_row).transpose()
}

async fn remove_run_c(c: &mut SqliteConnection, id: Uuid) -> DbResult<()> {
    sqlx::query("DELETE FROM nexura_lgs_run_events WHERE run_id = ?").bind(id.to_string()).execute(&mut *c).await?;
    sqlx::query("DELETE FROM nexura_lgs_runs WHERE run_id = ?").bind(id.to_string()).execute(&mut *c).await?;
    Ok(())
}

async fn runs_where(c: &mut SqliteConnection, sql: &str, binds: &[String]) -> DbResult<Vec<RunRow>> {
    let mut q = sqlx::query(sql);
    for b in binds {
        q = q.bind(b);
    }
    let rows = q.fetch_all(&mut *c).await?;
    rows.iter().map(run_from_row).collect()
}

fn secs(d: Duration) -> chrono::Duration {
    chrono::Duration::microseconds(d.as_micros() as i64)
}

/// Apply a cancel request to one run inside a transaction (spec 7.5).
async fn cancel_one_c(c: &mut SqliteConnection, id: Uuid, action: CancelAction, reason: CancelReason) -> DbResult<Option<RunRow>> {
    let Some(mut r) = get_run_c(c, id).await? else { return Ok(None) };
    let t = now();
    match r.status {
        RunStatus::Pending => {
            r.cancel_reason = Some(reason.as_str().into());
            r.cancel_requested = Some(action.as_str().into());
            match action {
                CancelAction::Interrupt => {
                    r.status = RunStatus::Interrupted;
                    r.ended_at = Some(t);
                    r.updated_at = t;
                    write_run_c(c, &r).await?;
                }
                CancelAction::Rollback => remove_run_c(c, id).await?,
            }
            recompute_c(c, r.thread_id).await?;
            Ok(Some(r))
        }
        RunStatus::Running => {
            if r.cancel_requested.as_deref() != Some("rollback") {
                r.cancel_requested = Some(action.as_str().into());
            }
            if r.cancel_reason.is_none() {
                r.cancel_reason = Some(reason.as_str().into());
            }
            r.updated_at = t;
            write_run_c(c, &r).await?;
            Ok(Some(r))
        }
        _ => Ok(None),
    }
}

/// Recover one orphaned running run (spec 13.2).
async fn recover_one_c(c: &mut SqliteConnection, mut r: RunRow, max_attempts: u32, rec: &mut Recovery) -> DbResult<()> {
    let t = now();
    r.worker_id = None;
    r.lease_expires_at = None;
    r.updated_at = t;
    match r.cancel_action() {
        Some(CancelAction::Interrupt) => {
            r.status = RunStatus::Interrupted;
            r.ended_at = Some(t);
            write_run_c(c, &r).await?;
            rec.cancelled.push(r.clone());
        }
        Some(CancelAction::Rollback) => {
            remove_run_c(c, r.run_id).await?;
            rec.cancelled.push(r.clone());
        }
        None if r.attempt as u32 >= max_attempts => {
            let err = recovery_exhausted(r.attempt);
            r.status = RunStatus::Error;
            r.error = Some(err.clone());
            r.output = Some(serde_json::json!({"__error__": err}));
            r.ended_at = Some(t);
            write_run_c(c, &r).await?;
            if let Some(mut th) = get_thread_c(c, r.thread_id).await? {
                th.last_error = Some(err);
                write_thread_c(c, &th).await?;
            }
            rec.failed.push(r.clone());
        }
        None => {
            r.status = RunStatus::Pending;
            r.run_at = t;
            write_run_c(c, &r).await?;
            rec.requeued.push(r.clone());
        }
    }
    recompute_c(c, r.thread_id).await?;
    Ok(())
}

const CLAIMABLE: &str = "r.status = 'pending' AND r.run_at <= ?1
    AND NOT EXISTS (SELECT 1 FROM nexura_lgs_runs x WHERE x.thread_id = r.thread_id AND x.status = 'running')
    AND NOT EXISTS (SELECT 1 FROM nexura_lgs_runs y WHERE y.thread_id = r.thread_id AND y.status = 'pending' AND y.run_at <= ?1
                    AND (y.created_at < r.created_at OR (y.created_at = r.created_at AND y.run_id < r.run_id)))";

async fn claim_row_c(c: &mut SqliteConnection, mut r: RunRow, worker_id: &str, lease: Duration) -> DbResult<RunRow> {
    let t = now();
    r.status = RunStatus::Running;
    r.worker_id = Some(worker_id.into());
    r.attempt += 1;
    r.started_at = r.started_at.or(Some(t));
    r.lease_expires_at = Some(t + secs(lease));
    r.updated_at = t;
    write_run_c(c, &r).await?;
    recompute_c(c, r.thread_id).await?;
    Ok(r)
}

#[async_trait]
impl RunStore for SqliteMetaStore {
    async fn create_run(&self, run: NewRun, max_pending: u64) -> Result<CreatedRun, ApiError> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(super::DbError::from)?;
        let pending: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nexura_lgs_runs WHERE status = 'pending'").fetch_one(&mut *tx).await.map_err(super::DbError::from)?;
        if pending as u64 >= max_pending {
            return Err(ApiError::new(axum::http::StatusCode::TOO_MANY_REQUESTS, "queue_full", "too many pending runs; retry later"));
        }
        let tid = run.thread_id;
        let existing = get_thread_c(&mut tx, tid).await?;
        match (&run.thread, existing.is_some()) {
            (ThreadTarget::Existing, false) => return Err(ApiError::thread_not_found(tid)),
            (ThreadTarget::CreateIfMissing(m), false) => insert_thread_c(&mut tx, &ThreadRow::new(tid, m.clone())).await?,
            (ThreadTarget::Temporary(m) | ThreadTarget::Fresh(m), _) => {
                let mut row = ThreadRow::new(tid, m.clone());
                row.temporary = matches!(run.thread, ThreadTarget::Temporary(_));
                insert_thread_c(&mut tx, &row).await?;
            }
            _ => {}
        }
        let active = runs_where(&mut tx, "SELECT * FROM nexura_lgs_runs WHERE thread_id = ? AND status IN ('pending', 'running') ORDER BY created_at, run_id", &[tid.to_string()]).await?;
        let mut cancelled = Vec::new();
        if !active.is_empty() {
            match run.multitask_strategy {
                MultitaskStrategy::Reject => return Err(ApiError::thread_busy(tid)),
                MultitaskStrategy::Enqueue => {}
                s => {
                    let (action, reason) = if s == MultitaskStrategy::Interrupt {
                        (CancelAction::Interrupt, CancelReason::MultitaskInterrupt)
                    } else {
                        (CancelAction::Rollback, CancelReason::MultitaskRollback)
                    };
                    for a in active {
                        if let Some(r) = cancel_one_c(&mut tx, a.run_id, action, reason).await? {
                            cancelled.push(r);
                        }
                    }
                }
            }
        }
        let t = now();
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
            run_at: if run.after_seconds > 0.0 { crate::util::trunc_micros(t + chrono::Duration::microseconds((run.after_seconds * 1e6) as i64)) } else { t },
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
            created_at: t,
            updated_at: t,
        };
        insert_run_c(&mut tx, &row).await?;
        if let Some(mut th) = get_thread_c(&mut tx, tid).await? {
            super::apply_run_to_thread(&mut th, &run.graph_id, run.assistant_id, &run.kwargs);
            th.updated_at = t;
            write_thread_c(&mut tx, &th).await?;
        }
        recompute_c(&mut tx, tid).await?;
        tx.commit().await.map_err(super::DbError::from)?;
        Ok(CreatedRun { run: row, cancelled })
    }

    async fn get_run(&self, thread_id: Uuid, run_id: Uuid) -> DbResult<Option<RunRow>> {
        Ok(self.get_run_by_id(run_id).await?.filter(|r| r.thread_id == thread_id))
    }

    async fn get_run_by_id(&self, run_id: Uuid) -> DbResult<Option<RunRow>> {
        let mut c = self.pool.acquire().await?;
        get_run_c(&mut c, run_id).await
    }

    async fn list_runs(&self, thread_id: Uuid, status: Option<RunStatus>, limit: u64, offset: u64) -> DbResult<Vec<RunRow>> {
        let rows = sqlx::query(
            "SELECT * FROM nexura_lgs_runs WHERE thread_id = ?1 AND (?2 IS NULL OR status = ?2) ORDER BY created_at DESC, run_id DESC LIMIT ?3 OFFSET ?4",
        )
        .bind(thread_id.to_string())
        .bind(status.map(|s| s.as_str()))
        .bind(limit as i64)
        .bind(offset as i64)
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(run_from_row).collect()
    }

    async fn delete_run(&self, thread_id: Uuid, run_id: Uuid) -> DbResult<bool> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        if get_run_c(&mut tx, run_id).await?.is_none_or(|r| r.thread_id != thread_id) {
            return Ok(false);
        }
        remove_run_c(&mut tx, run_id).await?;
        recompute_c(&mut tx, thread_id).await?;
        tx.commit().await?;
        Ok(true)
    }

    async fn claim(&self, worker_id: &str, slots: usize, lease: Duration) -> DbResult<Vec<RunRow>> {
        if slots == 0 {
            return Ok(Vec::new());
        }
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let sql = format!("SELECT * FROM nexura_lgs_runs r WHERE {CLAIMABLE} ORDER BY r.run_at, r.created_at, r.run_id LIMIT ?2");
        let rows = sqlx::query(&sql).bind(ts(&now())).bind(slots as i64).fetch_all(&mut *tx).await?;
        let cands: Vec<RunRow> = rows.iter().map(run_from_row).collect::<DbResult<_>>()?;
        let mut out = Vec::new();
        for r in cands {
            out.push(claim_row_c(&mut tx, r, worker_id, lease).await?);
        }
        tx.commit().await?;
        Ok(out)
    }

    async fn claim_specific(&self, run_id: Uuid, worker_id: &str, lease: Duration) -> DbResult<Option<RunRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let sql = format!("SELECT * FROM nexura_lgs_runs r WHERE {CLAIMABLE} AND r.run_id = ?2");
        let row = sqlx::query(&sql).bind(ts(&now())).bind(run_id.to_string()).fetch_optional(&mut *tx).await?;
        let out = match row.as_ref().map(run_from_row).transpose()? {
            Some(r) => Some(claim_row_c(&mut tx, r, worker_id, lease).await?),
            None => None,
        };
        tx.commit().await?;
        Ok(out)
    }

    async fn heartbeat(&self, worker_id: &str, run_ids: &[Uuid], lease: Duration) -> DbResult<Vec<(Uuid, Option<CancelAction>)>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let exp = ts(&(now() + secs(lease)));
        let mut out = Vec::new();
        for id in run_ids {
            let r = sqlx::query("UPDATE nexura_lgs_runs SET lease_expires_at = ? WHERE run_id = ? AND status = 'running' AND worker_id = ? RETURNING cancel_requested")
                .bind(&exp)
                .bind(id.to_string())
                .bind(worker_id)
                .fetch_optional(&mut *tx)
                .await?;
            if let Some(r) = r {
                let a: Option<String> = r.try_get("cancel_requested")?;
                out.push((*id, a.as_deref().and_then(CancelAction::parse)));
            }
        }
        tx.commit().await?;
        Ok(out)
    }

    async fn finish(&self, run_id: Uuid, worker_id: &str, outcome: RunOutcome, next_seq: i64) -> DbResult<Option<RunRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let Some(mut r) = get_run_c(&mut tx, run_id).await?.filter(|r| r.status == RunStatus::Running && r.worker_id.as_deref() == Some(worker_id)) else { return Ok(None) };
        let t = now();
        let (status, output, error) = super::outcome_parts(outcome);
        r.status = status;
        r.output = output;
        r.error = error.clone();
        r.ended_at = Some(t);
        r.updated_at = t;
        r.lease_expires_at = None;
        r.next_seq = r.next_seq.max(next_seq);
        write_run_c(&mut tx, &r).await?;
        if let Some(mut th) = get_thread_c(&mut tx, r.thread_id).await? {
            match status {
                RunStatus::Error | RunStatus::Timeout => th.last_error = error,
                RunStatus::Success => th.last_error = None,
                _ => {}
            }
            write_thread_c(&mut tx, &th).await?;
        }
        recompute_c(&mut tx, r.thread_id).await?;
        tx.commit().await?;
        Ok(Some(r))
    }

    async fn delete_owned(&self, run_id: Uuid, worker_id: &str) -> DbResult<bool> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let Some(r) = get_run_c(&mut tx, run_id).await?.filter(|r| r.status == RunStatus::Running && r.worker_id.as_deref() == Some(worker_id)) else { return Ok(false) };
        remove_run_c(&mut tx, run_id).await?;
        recompute_c(&mut tx, r.thread_id).await?;
        tx.commit().await?;
        Ok(true)
    }

    async fn request_cancel(&self, run_ids: &[Uuid], action: CancelAction, reason: CancelReason) -> DbResult<Vec<RunRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let mut out = Vec::new();
        for id in run_ids {
            if let Some(r) = cancel_one_c(&mut tx, *id, action, reason).await? {
                out.push(r);
            }
        }
        tx.commit().await?;
        Ok(out)
    }

    async fn find_active(&self, f: &ActiveFilter) -> DbResult<Vec<RunRow>> {
        let mut c = self.pool.acquire().await?;
        let rows = runs_where(&mut c, "SELECT * FROM nexura_lgs_runs WHERE status IN ('pending', 'running') ORDER BY created_at, run_id", &[]).await?;
        Ok(rows
            .into_iter()
            .filter(|r| (f.pending && r.status == RunStatus::Pending) || (f.running && r.status == RunStatus::Running))
            .filter(|r| f.thread_id.is_none_or(|x| r.thread_id == x) && f.assistant_id.is_none_or(|x| r.assistant_id == x))
            .collect())
    }

    async fn requeue_expired(&self, max_attempts: u32) -> DbResult<Recovery> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let rows = runs_where(&mut tx, "SELECT * FROM nexura_lgs_runs WHERE status = 'running' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?", &[ts(&now())]).await?;
        let mut rec = Recovery::default();
        for r in rows {
            recover_one_c(&mut tx, r, max_attempts, &mut rec).await?;
        }
        tx.commit().await?;
        Ok(rec)
    }

    async fn recover_running(&self, worker_id: Option<&str>, max_attempts: u32) -> DbResult<Recovery> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let rows = match worker_id {
            Some(w) => runs_where(&mut tx, "SELECT * FROM nexura_lgs_runs WHERE status = 'running' AND worker_id = ?", &[w.to_string()]).await?,
            None => runs_where(&mut tx, "SELECT * FROM nexura_lgs_runs WHERE status = 'running'", &[]).await?,
        };
        let mut rec = Recovery::default();
        for r in rows {
            recover_one_c(&mut tx, r, max_attempts, &mut rec).await?;
        }
        tx.commit().await?;
        Ok(rec)
    }

    async fn requeue_worker(&self, worker_id: &str, refund_attempt: bool) -> DbResult<Vec<RunRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let rows = runs_where(&mut tx, "SELECT * FROM nexura_lgs_runs WHERE status = 'running' AND worker_id = ?", &[worker_id.to_string()]).await?;
        let t = now();
        let mut out = Vec::new();
        for mut r in rows {
            r.status = RunStatus::Pending;
            r.worker_id = None;
            r.lease_expires_at = None;
            r.run_at = t;
            r.updated_at = t;
            if refund_attempt {
                r.attempt = (r.attempt - 1).max(0);
            }
            write_run_c(&mut tx, &r).await?;
            recompute_c(&mut tx, r.thread_id).await?;
            out.push(r);
        }
        tx.commit().await?;
        Ok(out)
    }

    async fn reserve_seq(&self, run_id: Uuid) -> DbResult<Option<i64>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let max: Option<i64> = sqlx::query_scalar("SELECT MAX(seq) FROM nexura_lgs_run_events WHERE run_id = ?").bind(run_id.to_string()).fetch_one(&mut *tx).await?;
        let r = sqlx::query("UPDATE nexura_lgs_runs SET next_seq = MAX(next_seq, ?) + 1 WHERE run_id = ? RETURNING next_seq - 1 AS seq")
            .bind(max.unwrap_or(0) + 1)
            .bind(run_id.to_string())
            .fetch_optional(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(match r {
            Some(r) => Some(r.try_get("seq")?),
            None => None,
        })
    }

    async fn append_events(&self, events: &[RunEventRow]) -> DbResult<()> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        for e in events {
            sqlx::query("INSERT OR IGNORE INTO nexura_lgs_run_events (run_id, seq, event, data, created_at) SELECT ?, ?, ?, ?, ? WHERE EXISTS (SELECT 1 FROM nexura_lgs_runs WHERE run_id = ?)")
                .bind(e.run_id.to_string())
                .bind(e.seq)
                .bind(&e.event)
                .bind(e.data.as_ref().map(json))
                .bind(ts(&e.created_at))
                .bind(e.run_id.to_string())
                .execute(&mut *tx)
                .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    async fn read_events(&self, run_id: Uuid, after_seq: i64) -> DbResult<Vec<RunEventRow>> {
        let rows = sqlx::query("SELECT * FROM nexura_lgs_run_events WHERE run_id = ? AND seq > ? ORDER BY seq").bind(run_id.to_string()).bind(after_seq).fetch_all(&self.pool).await?;
        rows.iter()
            .map(|r| {
                Ok(RunEventRow {
                    run_id: ruuid(r.try_get("run_id")?)?,
                    seq: r.try_get("seq")?,
                    event: r.try_get("event")?,
                    data: opt_json(r, "data")?,
                    created_at: rts(r.try_get("created_at")?)?,
                })
            })
            .collect()
    }

    async fn max_seq(&self, run_id: Uuid) -> DbResult<i64> {
        let m: Option<i64> = sqlx::query_scalar("SELECT MAX(seq) FROM nexura_lgs_run_events WHERE run_id = ?").bind(run_id.to_string()).fetch_one(&self.pool).await?;
        Ok(m.unwrap_or(0))
    }

    async fn set_log_truncated(&self, run_id: Uuid) -> DbResult<()> {
        sqlx::query("UPDATE nexura_lgs_runs SET log_truncated = 1 WHERE run_id = ?").bind(run_id.to_string()).execute(&self.pool).await?;
        Ok(())
    }

    async fn purge_events(&self, before: DateTime<Utc>) -> DbResult<u64> {
        let n = sqlx::query(
            "DELETE FROM nexura_lgs_run_events WHERE run_id IN (SELECT run_id FROM nexura_lgs_runs WHERE status NOT IN ('pending', 'running') AND ended_at IS NOT NULL AND ended_at < ?)",
        )
        .bind(ts(&before))
        .execute(&self.pool)
        .await?
        .rows_affected();
        Ok(n)
    }

    async fn pending_count(&self) -> DbResult<u64> {
        let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nexura_lgs_runs WHERE status = 'pending'").fetch_one(&self.pool).await?;
        Ok(n as u64)
    }

    async fn stale_temporary_threads(&self, ended_before: DateTime<Utc>) -> DbResult<Vec<Uuid>> {
        let rows = sqlx::query(
            "SELECT t.thread_id FROM nexura_lgs_threads t WHERE t.temporary = 1
               AND NOT EXISTS (SELECT 1 FROM nexura_lgs_runs r WHERE r.thread_id = t.thread_id AND r.status IN ('pending', 'running'))
               AND COALESCE((SELECT MAX(r.ended_at) FROM nexura_lgs_runs r WHERE r.thread_id = t.thread_id), t.created_at) < ?",
        )
        .bind(ts(&ended_before))
        .fetch_all(&self.pool)
        .await?;
        rows.iter().map(|r| ruuid(r.try_get("thread_id")?)).collect()
    }
}

// ------------------------------------------------------------------------------------------------
// Crons
// ------------------------------------------------------------------------------------------------

fn cron_from_row(r: &SqliteRow) -> DbResult<CronRow> {
    Ok(CronRow {
        cron_id: ruuid(r.try_get("cron_id")?)?,
        assistant_id: ruuid(r.try_get("assistant_id")?)?,
        thread_id: r.try_get::<Option<String>, _>("thread_id")?.map(ruuid).transpose()?,
        schedule: r.try_get("schedule")?,
        timezone: r.try_get("timezone")?,
        end_time: opt_rts(r, "end_time")?,
        enabled: r.try_get::<i64, _>("enabled")? != 0,
        payload: rjson(r.try_get("payload")?)?,
        metadata: rjson(r.try_get("metadata")?)?,
        on_run_completed: r.try_get("on_run_completed")?,
        user_id: r.try_get("user_id")?,
        next_run_date: opt_rts(r, "next_run_date")?,
        created_at: rts(r.try_get("created_at")?)?,
        updated_at: rts(r.try_get("updated_at")?)?,
    })
}

async fn write_cron_c(c: &mut SqliteConnection, x: &CronRow) -> DbResult<()> {
    sqlx::query(
        "UPDATE nexura_lgs_crons SET schedule = ?, timezone = ?, end_time = ?, enabled = ?, payload = ?, metadata = ?, on_run_completed = ?, next_run_date = ?, updated_at = ? WHERE cron_id = ?",
    )
    .bind(&x.schedule)
    .bind(&x.timezone)
    .bind(opt_ts(&x.end_time))
    .bind(x.enabled as i64)
    .bind(json(&x.payload))
    .bind(json(&x.metadata))
    .bind(&x.on_run_completed)
    .bind(opt_ts(&x.next_run_date))
    .bind(ts(&x.updated_at))
    .bind(x.cron_id.to_string())
    .execute(&mut *c)
    .await?;
    Ok(())
}

impl SqliteMetaStore {
    async fn all_crons(&self) -> DbResult<Vec<CronRow>> {
        let rows = sqlx::query("SELECT * FROM nexura_lgs_crons").fetch_all(&self.pool).await?;
        rows.iter().map(cron_from_row).collect()
    }
}

#[async_trait]
impl CronStore for SqliteMetaStore {
    async fn create_cron(&self, row: CronRow, max_enabled: u64) -> Result<CronRow, ApiError> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(super::DbError::from)?;
        let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nexura_lgs_crons WHERE enabled = 1").fetch_one(&mut *tx).await.map_err(super::DbError::from)?;
        if row.enabled && n as u64 >= max_enabled {
            return Err(ApiError::unprocessable("cron_limit", format!("at most {max_enabled} enabled crons")));
        }
        if let Some(tid) = row.thread_id {
            if get_thread_c(&mut tx, tid).await?.is_none() {
                return Err(ApiError::thread_not_found(tid));
            }
        }
        sqlx::query(
            "INSERT INTO nexura_lgs_crons (cron_id, assistant_id, thread_id, schedule, timezone, end_time, enabled, payload, metadata, on_run_completed, user_id, next_run_date, created_at, updated_at)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        )
        .bind(row.cron_id.to_string())
        .bind(row.assistant_id.to_string())
        .bind(row.thread_id.map(|t| t.to_string()))
        .bind(&row.schedule)
        .bind(&row.timezone)
        .bind(opt_ts(&row.end_time))
        .bind(row.enabled as i64)
        .bind(json(&row.payload))
        .bind(json(&row.metadata))
        .bind(&row.on_run_completed)
        .bind(&row.user_id)
        .bind(opt_ts(&row.next_run_date))
        .bind(ts(&row.created_at))
        .bind(ts(&row.updated_at))
        .execute(&mut *tx)
        .await
        .map_err(super::DbError::from)?;
        tx.commit().await.map_err(super::DbError::from)?;
        Ok(row)
    }

    async fn get_cron(&self, id: Uuid) -> DbResult<Option<CronRow>> {
        let r = sqlx::query("SELECT * FROM nexura_lgs_crons WHERE cron_id = ?").bind(id.to_string()).fetch_optional(&self.pool).await?;
        r.as_ref().map(cron_from_row).transpose()
    }

    async fn update_cron(&self, row: &CronRow) -> DbResult<Option<CronRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let Some(cur) = sqlx::query("SELECT * FROM nexura_lgs_crons WHERE cron_id = ?").bind(row.cron_id.to_string()).fetch_optional(&mut *tx).await? else { return Ok(None) };
        let cur = cron_from_row(&cur)?;
        let mut n = row.clone();
        n.created_at = cur.created_at;
        n.updated_at = now();
        write_cron_c(&mut tx, &n).await?;
        tx.commit().await?;
        Ok(Some(n))
    }

    async fn delete_cron(&self, id: Uuid) -> DbResult<bool> {
        Ok(sqlx::query("DELETE FROM nexura_lgs_crons WHERE cron_id = ?").bind(id.to_string()).execute(&self.pool).await?.rows_affected() > 0)
    }

    async fn search_crons(&self, f: &CronFilter, sort_by: CronSort, order: SortOrder, limit: u64, offset: u64) -> DbResult<Page<CronRow>> {
        Ok(page_crons(self.all_crons().await?, f, sort_by, order, limit, offset))
    }

    async fn count_crons(&self, f: &CronFilter) -> DbResult<u64> {
        Ok(self.all_crons().await?.iter().filter(|c| f.matches(c)).count() as u64)
    }

    async fn fire_due(&self, at: DateTime<Utc>, limit: u64, next: &NextFire) -> DbResult<Vec<CronRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let rows = sqlx::query("SELECT * FROM nexura_lgs_crons WHERE enabled = 1 AND next_run_date IS NOT NULL AND next_run_date <= ? ORDER BY next_run_date LIMIT ?")
            .bind(ts(&at))
            .bind(limit as i64)
            .fetch_all(&mut *tx)
            .await?;
        let due: Vec<CronRow> = rows.iter().map(cron_from_row).collect::<DbResult<_>>()?;
        let t = now();
        for c in &due {
            let mut n = c.clone();
            n.next_run_date = next(c, at);
            n.updated_at = t;
            write_cron_c(&mut tx, &n).await?;
        }
        tx.commit().await?;
        Ok(due)
    }

    async fn disable_cron(&self, id: Uuid) -> DbResult<()> {
        sqlx::query("UPDATE nexura_lgs_crons SET enabled = 0, next_run_date = NULL, updated_at = ? WHERE cron_id = ?").bind(ts(&now())).bind(id.to_string()).execute(&self.pool).await?;
        Ok(())
    }
}
