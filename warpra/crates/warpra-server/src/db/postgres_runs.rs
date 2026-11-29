//! [`RunStore`] and [`CronStore`] on Postgres (multiple replicas). Timestamps come from the database
//! clock; creation locks the thread row (`FOR UPDATE`), claims use the spec 12.4 statements with
//! `SKIP LOCKED` (a unique violation on `nexura_lgs_runs_one_running` means another replica won),
//! the lease sweeper runs under a per-schema transaction advisory lock, and cron fires lock their rows
//! with `FOR UPDATE SKIP LOCKED`.

use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::Value;
use sqlx::postgres::{PgConnection, PgRow};
use sqlx::types::Json;
use sqlx::{Postgres, QueryBuilder, Row};
use uuid::Uuid;

use super::postgres::{dir, get_thread_c, recompute_c, PostgresMetaStore, CLAIM_RUNS, CLAIM_SPECIFIC_RUN};
use super::{parse_strategy, recovery_exhausted, CronRow, DbError, DbResult, RunEventRow, RunRow, ThreadRow};
use crate::cron::{CronFilter, CronSort, CronStore, NextFire};
use crate::error::ApiError;
use crate::model::{MultitaskStrategy, Page, RunStatus, SortOrder};
use crate::queue::{ActiveFilter, CancelAction, CancelReason, CreatedRun, NewRun, Recovery, RunOutcome, RunStore, ThreadTarget};

fn run_from_row(r: &PgRow) -> DbResult<RunRow> {
    let oj = |c: &str| -> DbResult<Option<Value>> { Ok(r.try_get::<Option<Json<Value>>, _>(c)?.map(|j| j.0)) };
    Ok(RunRow {
        run_id: r.try_get("run_id")?,
        thread_id: r.try_get("thread_id")?,
        assistant_id: r.try_get("assistant_id")?,
        status: RunStatus::parse(&r.try_get::<String, _>("status")?).unwrap_or(RunStatus::Error),
        metadata: r.try_get::<Json<Value>, _>("metadata")?.0,
        kwargs: r.try_get::<Json<Value>, _>("kwargs")?.0,
        multitask_strategy: parse_strategy(&r.try_get::<String, _>("multitask_strategy")?),
        cancel_reason: r.try_get("cancel_reason")?,
        cancel_requested: r.try_get("cancel_requested")?,
        run_at: r.try_get("run_at")?,
        attempt: r.try_get("attempt")?,
        worker_id: r.try_get("worker_id")?,
        lease_expires_at: r.try_get("lease_expires_at")?,
        started_at: r.try_get("started_at")?,
        ended_at: r.try_get("ended_at")?,
        output: oj("output")?,
        error: oj("error")?,
        webhook: r.try_get("webhook")?,
        next_seq: r.try_get("next_seq")?,
        log_truncated: r.try_get("log_truncated")?,
        created_at: r.try_get("created_at")?,
        updated_at: r.try_get("updated_at")?,
    })
}

fn rows(v: Vec<PgRow>) -> DbResult<Vec<RunRow>> {
    v.iter().map(run_from_row).collect()
}

fn is_unique_violation(e: &sqlx::Error) -> bool {
    matches!(e, sqlx::Error::Database(d) if d.code().as_deref() == Some("23505"))
}

async fn insert_thread_pg(c: &mut PgConnection, t: &ThreadRow) -> DbResult<()> {
    sqlx::query(
        "INSERT INTO nexura_lgs_threads (thread_id, metadata, status, graph_id, \"values\", interrupts, has_next, temporary, created_at, updated_at, state_updated_at)
         VALUES ($1,$2,$3,$4,NULL,'{}',FALSE,$5,now(),now(),now()) ON CONFLICT (thread_id) DO NOTHING",
    )
    .bind(t.thread_id)
    .bind(Json(Value::Object(t.metadata.clone())))
    .bind(t.status.as_str())
    .bind(&t.graph_id)
    .bind(t.temporary)
    .execute(&mut *c)
    .await?;
    Ok(())
}

async fn cancel_one_pg(c: &mut PgConnection, id: Uuid, action: CancelAction, reason: CancelReason) -> DbResult<Option<RunRow>> {
    let Some(cur) = sqlx::query("SELECT * FROM nexura_lgs_runs WHERE run_id = $1 FOR UPDATE").bind(id).fetch_optional(&mut *c).await? else { return Ok(None) };
    let cur = run_from_row(&cur)?;
    let out = match (cur.status, action) {
        (RunStatus::Pending, CancelAction::Interrupt) => {
            let r = sqlx::query(
                "UPDATE nexura_lgs_runs SET status = 'interrupted', cancel_reason = $2, cancel_requested = 'interrupt', ended_at = now(), updated_at = now() WHERE run_id = $1 RETURNING *",
            )
            .bind(id)
            .bind(reason.as_str())
            .fetch_one(&mut *c)
            .await?;
            run_from_row(&r)?
        }
        (RunStatus::Pending, CancelAction::Rollback) => {
            sqlx::query("DELETE FROM nexura_lgs_runs WHERE run_id = $1").bind(id).execute(&mut *c).await?;
            RunRow { cancel_reason: Some(reason.as_str().into()), cancel_requested: Some("rollback".into()), ..cur }
        }
        (RunStatus::Running, _) => {
            let r = sqlx::query(
                "UPDATE nexura_lgs_runs SET cancel_requested = CASE WHEN cancel_requested = 'rollback' THEN 'rollback' ELSE $3 END,
                 cancel_reason = COALESCE(cancel_reason, $2), updated_at = now() WHERE run_id = $1 RETURNING *",
            )
            .bind(id)
            .bind(reason.as_str())
            .bind(action.as_str())
            .fetch_one(&mut *c)
            .await?;
            return Ok(Some(run_from_row(&r)?));
        }
        _ => return Ok(None),
    };
    recompute_c(c, out.thread_id).await?;
    Ok(Some(out))
}

async fn recover_one_pg(c: &mut PgConnection, r: RunRow, max_attempts: u32, rec: &mut Recovery) -> DbResult<()> {
    match r.cancel_action() {
        Some(CancelAction::Interrupt) => {
            let x = sqlx::query("UPDATE nexura_lgs_runs SET status = 'interrupted', worker_id = NULL, lease_expires_at = NULL, ended_at = now(), updated_at = now() WHERE run_id = $1 RETURNING *")
                .bind(r.run_id)
                .fetch_one(&mut *c)
                .await?;
            rec.cancelled.push(run_from_row(&x)?);
        }
        Some(CancelAction::Rollback) => {
            sqlx::query("DELETE FROM nexura_lgs_runs WHERE run_id = $1").bind(r.run_id).execute(&mut *c).await?;
            rec.cancelled.push(r.clone());
        }
        None if r.attempt as u32 >= max_attempts => {
            let err = recovery_exhausted(r.attempt);
            let x = sqlx::query(
                "UPDATE nexura_lgs_runs SET status = 'error', error = $2, output = $3, worker_id = NULL, lease_expires_at = NULL, ended_at = now(), updated_at = now() WHERE run_id = $1 RETURNING *",
            )
            .bind(r.run_id)
            .bind(Json(&err))
            .bind(Json(serde_json::json!({"__error__": err})))
            .fetch_one(&mut *c)
            .await?;
            sqlx::query("UPDATE nexura_lgs_threads SET last_error = $2 WHERE thread_id = $1").bind(r.thread_id).bind(Json(&err)).execute(&mut *c).await?;
            rec.failed.push(run_from_row(&x)?);
        }
        None => {
            let x = sqlx::query("UPDATE nexura_lgs_runs SET status = 'pending', worker_id = NULL, lease_expires_at = NULL, run_at = now(), updated_at = now() WHERE run_id = $1 RETURNING *")
                .bind(r.run_id)
                .fetch_one(&mut *c)
                .await?;
            rec.requeued.push(run_from_row(&x)?);
        }
    }
    recompute_c(c, r.thread_id).await?;
    Ok(())
}

impl PostgresMetaStore {
    async fn claim_with(&self, sql: &str, worker_id: &str, slots: usize, lease: Duration, run_id: Option<Uuid>) -> DbResult<Vec<RunRow>> {
        let mut tx = self.pool.begin().await?;
        let mut q = sqlx::query(sql).bind(slots as i64).bind(worker_id).bind(lease.as_secs_f64());
        if let Some(id) = run_id {
            q = q.bind(id);
        }
        let claimed = match q.fetch_all(&mut *tx).await {
            Ok(r) => rows(r)?,
            Err(e) if is_unique_violation(&e) => return Ok(Vec::new()),
            Err(e) => return Err(e.into()),
        };
        for r in &claimed {
            recompute_c(&mut tx, r.thread_id).await?;
        }
        tx.commit().await?;
        Ok(claimed)
    }
}

#[async_trait]
impl RunStore for PostgresMetaStore {
    async fn create_run(&self, run: NewRun, max_pending: u64) -> Result<CreatedRun, ApiError> {
        let pending: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nexura_lgs_runs WHERE status = 'pending'").fetch_one(&self.pool).await.map_err(DbError::from)?;
        if pending as u64 >= max_pending {
            return Err(ApiError::new(axum::http::StatusCode::TOO_MANY_REQUESTS, "queue_full", "too many pending runs; retry later"));
        }
        let tid = run.thread_id;
        let mut tx = self.pool.begin().await.map_err(DbError::from)?;
        match &run.thread {
            ThreadTarget::Existing => {}
            ThreadTarget::CreateIfMissing(m) => insert_thread_pg(&mut tx, &ThreadRow::new(tid, m.clone())).await?,
            ThreadTarget::Temporary(m) | ThreadTarget::Fresh(m) => {
                let mut row = ThreadRow::new(tid, m.clone());
                row.temporary = matches!(run.thread, ThreadTarget::Temporary(_));
                insert_thread_pg(&mut tx, &row).await?;
            }
        }
        let Some(mut th) = get_thread_c(&mut tx, tid, true).await? else { return Err(ApiError::thread_not_found(tid)) };
        let active = rows(
            sqlx::query("SELECT * FROM nexura_lgs_runs WHERE thread_id = $1 AND status IN ('pending', 'running') ORDER BY created_at, run_id FOR UPDATE")
                .bind(tid)
                .fetch_all(&mut *tx)
                .await
                .map_err(DbError::from)?,
        )?;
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
                        if let Some(r) = cancel_one_pg(&mut tx, a.run_id, action, reason).await? {
                            cancelled.push(r);
                        }
                    }
                }
            }
        }
        let r = sqlx::query(
            "INSERT INTO nexura_lgs_runs (run_id, thread_id, assistant_id, status, metadata, kwargs, multitask_strategy, run_at, attempt, webhook, next_seq, created_at, updated_at)
             VALUES ($1,$2,$3,'pending',$4,$5,$6, now() + make_interval(secs => $7), 0, $8, 1, clock_timestamp(), clock_timestamp()) RETURNING *",
        )
        .bind(run.run_id)
        .bind(tid)
        .bind(run.assistant_id)
        .bind(Json(&run.metadata))
        .bind(Json(&run.kwargs))
        .bind(run.multitask_strategy.as_str())
        .bind(run.after_seconds)
        .bind(&run.webhook)
        .fetch_one(&mut *tx)
        .await
        .map_err(DbError::from)?;
        let row = run_from_row(&r)?;
        super::apply_run_to_thread(&mut th, &run.graph_id, run.assistant_id, &run.kwargs);
        sqlx::query("UPDATE nexura_lgs_threads SET metadata = $2, graph_id = $3, last_config = $4, last_context = $5, expires_at = $6, updated_at = now() WHERE thread_id = $1")
            .bind(tid)
            .bind(Json(Value::Object(th.metadata.clone())))
            .bind(&th.graph_id)
            .bind(th.last_config.as_ref().map(Json))
            .bind(th.last_context.as_ref().map(Json))
            .bind(th.expires_at)
            .execute(&mut *tx)
            .await
            .map_err(DbError::from)?;
        recompute_c(&mut tx, tid).await?;
        tx.commit().await.map_err(DbError::from)?;
        Ok(CreatedRun { run: row, cancelled })
    }

    async fn get_run(&self, thread_id: Uuid, run_id: Uuid) -> DbResult<Option<RunRow>> {
        let r = sqlx::query("SELECT * FROM nexura_lgs_runs WHERE run_id = $1 AND thread_id = $2").bind(run_id).bind(thread_id).fetch_optional(&self.pool).await?;
        r.as_ref().map(run_from_row).transpose()
    }

    async fn get_run_by_id(&self, run_id: Uuid) -> DbResult<Option<RunRow>> {
        let r = sqlx::query("SELECT * FROM nexura_lgs_runs WHERE run_id = $1").bind(run_id).fetch_optional(&self.pool).await?;
        r.as_ref().map(run_from_row).transpose()
    }

    async fn list_runs(&self, thread_id: Uuid, status: Option<RunStatus>, limit: u64, offset: u64) -> DbResult<Vec<RunRow>> {
        rows(
            sqlx::query("SELECT * FROM nexura_lgs_runs WHERE thread_id = $1 AND ($2::text IS NULL OR status = $2) ORDER BY created_at DESC, run_id DESC LIMIT $3 OFFSET $4")
                .bind(thread_id)
                .bind(status.map(|s| s.as_str()))
                .bind(limit as i64)
                .bind(offset as i64)
                .fetch_all(&self.pool)
                .await?,
        )
    }

    async fn delete_run(&self, thread_id: Uuid, run_id: Uuid) -> DbResult<bool> {
        let mut tx = self.pool.begin().await?;
        let n = sqlx::query("DELETE FROM nexura_lgs_runs WHERE run_id = $1 AND thread_id = $2").bind(run_id).bind(thread_id).execute(&mut *tx).await?.rows_affected();
        recompute_c(&mut tx, thread_id).await?;
        tx.commit().await?;
        Ok(n > 0)
    }

    async fn claim(&self, worker_id: &str, slots: usize, lease: Duration) -> DbResult<Vec<RunRow>> {
        if slots == 0 {
            return Ok(Vec::new());
        }
        self.claim_with(CLAIM_RUNS, worker_id, slots, lease, None).await
    }

    async fn claim_specific(&self, run_id: Uuid, worker_id: &str, lease: Duration) -> DbResult<Option<RunRow>> {
        Ok(self.claim_with(CLAIM_SPECIFIC_RUN, worker_id, 1, lease, Some(run_id)).await?.into_iter().next())
    }

    async fn heartbeat(&self, worker_id: &str, run_ids: &[Uuid], lease: Duration) -> DbResult<Vec<(Uuid, Option<CancelAction>)>> {
        let rs = sqlx::query(
            "UPDATE nexura_lgs_runs SET lease_expires_at = now() + make_interval(secs => $3) WHERE run_id = ANY($1) AND worker_id = $2 AND status = 'running' RETURNING run_id, cancel_requested",
        )
        .bind(run_ids)
        .bind(worker_id)
        .bind(lease.as_secs_f64())
        .fetch_all(&self.pool)
        .await?;
        rs.iter().map(|r| Ok((r.try_get("run_id")?, r.try_get::<Option<String>, _>("cancel_requested")?.as_deref().and_then(CancelAction::parse)))).collect()
    }

    async fn finish(&self, run_id: Uuid, worker_id: &str, outcome: RunOutcome, next_seq: i64) -> DbResult<Option<RunRow>> {
        let (status, output, error) = super::outcome_parts(outcome);
        let mut tx = self.pool.begin().await?;
        let r = sqlx::query(
            "UPDATE nexura_lgs_runs SET status = $3, output = $4, error = $5, ended_at = now(), updated_at = now(), lease_expires_at = NULL, next_seq = GREATEST(next_seq, $6)
             WHERE run_id = $1 AND status = 'running' AND worker_id = $2 RETURNING *",
        )
        .bind(run_id)
        .bind(worker_id)
        .bind(status.as_str())
        .bind(output.as_ref().map(Json))
        .bind(error.as_ref().map(Json))
        .bind(next_seq)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(r) = r else { return Ok(None) };
        let row = run_from_row(&r)?;
        match status {
            RunStatus::Error | RunStatus::Timeout => {
                sqlx::query("UPDATE nexura_lgs_threads SET last_error = $2 WHERE thread_id = $1").bind(row.thread_id).bind(error.as_ref().map(Json)).execute(&mut *tx).await?;
            }
            RunStatus::Success => {
                sqlx::query("UPDATE nexura_lgs_threads SET last_error = NULL WHERE thread_id = $1").bind(row.thread_id).execute(&mut *tx).await?;
            }
            _ => {}
        }
        recompute_c(&mut tx, row.thread_id).await?;
        tx.commit().await?;
        Ok(Some(row))
    }

    async fn delete_owned(&self, run_id: Uuid, worker_id: &str) -> DbResult<bool> {
        let mut tx = self.pool.begin().await?;
        let t: Option<Uuid> = sqlx::query_scalar("DELETE FROM nexura_lgs_runs WHERE run_id = $1 AND status = 'running' AND worker_id = $2 RETURNING thread_id")
            .bind(run_id)
            .bind(worker_id)
            .fetch_optional(&mut *tx)
            .await?;
        if let Some(t) = t {
            recompute_c(&mut tx, t).await?;
        }
        tx.commit().await?;
        Ok(t.is_some())
    }

    async fn request_cancel(&self, run_ids: &[Uuid], action: CancelAction, reason: CancelReason) -> DbResult<Vec<RunRow>> {
        let mut tx = self.pool.begin().await?;
        let mut out = Vec::new();
        for id in run_ids {
            if let Some(r) = cancel_one_pg(&mut tx, *id, action, reason).await? {
                out.push(r);
            }
        }
        tx.commit().await?;
        Ok(out)
    }

    async fn find_active(&self, f: &ActiveFilter) -> DbResult<Vec<RunRow>> {
        let mut statuses: Vec<&str> = Vec::new();
        if f.pending {
            statuses.push("pending");
        }
        if f.running {
            statuses.push("running");
        }
        rows(
            sqlx::query("SELECT * FROM nexura_lgs_runs WHERE status = ANY($1) AND ($2::uuid IS NULL OR thread_id = $2) AND ($3::uuid IS NULL OR assistant_id = $3) ORDER BY created_at, run_id")
                .bind(&statuses)
                .bind(f.thread_id)
                .bind(f.assistant_id)
                .fetch_all(&self.pool)
                .await?,
        )
    }

    async fn requeue_expired(&self, max_attempts: u32) -> DbResult<Recovery> {
        let mut tx = self.pool.begin().await?;
        let locked: bool = sqlx::query_scalar("SELECT pg_try_advisory_xact_lock(hashtext(current_schema() || ':nexura_lgs_lease_sweeper'))").fetch_one(&mut *tx).await?;
        let mut rec = Recovery::default();
        if !locked {
            return Ok(rec);
        }
        let expired = rows(sqlx::query("SELECT * FROM nexura_lgs_runs WHERE status = 'running' AND lease_expires_at < now() FOR UPDATE SKIP LOCKED").fetch_all(&mut *tx).await?)?;
        for r in expired {
            recover_one_pg(&mut tx, r, max_attempts, &mut rec).await?;
        }
        tx.commit().await?;
        Ok(rec)
    }

    async fn recover_running(&self, worker_id: Option<&str>, max_attempts: u32) -> DbResult<Recovery> {
        let mut tx = self.pool.begin().await?;
        let found = rows(
            sqlx::query("SELECT * FROM nexura_lgs_runs WHERE status = 'running' AND ($1::text IS NULL OR worker_id = $1) FOR UPDATE SKIP LOCKED").bind(worker_id).fetch_all(&mut *tx).await?,
        )?;
        let mut rec = Recovery::default();
        for r in found {
            recover_one_pg(&mut tx, r, max_attempts, &mut rec).await?;
        }
        tx.commit().await?;
        Ok(rec)
    }

    async fn requeue_worker(&self, worker_id: &str, refund_attempt: bool) -> DbResult<Vec<RunRow>> {
        let mut tx = self.pool.begin().await?;
        let out = rows(
            sqlx::query(
                "UPDATE nexura_lgs_runs SET status = 'pending', worker_id = NULL, lease_expires_at = NULL, run_at = now(), updated_at = now(),
                 attempt = CASE WHEN $2 THEN GREATEST(attempt - 1, 0) ELSE attempt END WHERE status = 'running' AND worker_id = $1 RETURNING *",
            )
            .bind(worker_id)
            .bind(refund_attempt)
            .fetch_all(&mut *tx)
            .await?,
        )?;
        for r in &out {
            recompute_c(&mut tx, r.thread_id).await?;
        }
        tx.commit().await?;
        Ok(out)
    }

    async fn reserve_seq(&self, run_id: Uuid) -> DbResult<Option<i64>> {
        Ok(sqlx::query_scalar(
            "UPDATE nexura_lgs_runs SET next_seq = GREATEST(next_seq, COALESCE((SELECT MAX(seq) FROM nexura_lgs_run_events WHERE run_id = $1), 0) + 1) + 1
             WHERE run_id = $1 RETURNING next_seq - 1",
        )
        .bind(run_id)
        .fetch_optional(&self.pool)
        .await?)
    }

    async fn append_events(&self, events: &[RunEventRow]) -> DbResult<()> {
        if events.is_empty() {
            return Ok(());
        }
        let mut qb = QueryBuilder::<Postgres>::new("INSERT INTO nexura_lgs_run_events (run_id, seq, event, data, created_at) SELECT v.run_id, v.seq, v.event, v.data, v.created_at FROM (");
        qb.push_values(events, |mut b, e| {
            b.push_bind(e.run_id).push_bind(e.seq).push_bind(&e.event).push_bind(e.data.as_ref().map(Json)).push_bind(e.created_at);
        });
        qb.push(") AS v(run_id, seq, event, data, created_at) WHERE EXISTS (SELECT 1 FROM nexura_lgs_runs r WHERE r.run_id = v.run_id) ON CONFLICT DO NOTHING");
        qb.build().execute(&self.pool).await?;
        Ok(())
    }

    async fn read_events(&self, run_id: Uuid, after_seq: i64) -> DbResult<Vec<RunEventRow>> {
        let rs = sqlx::query("SELECT * FROM nexura_lgs_run_events WHERE run_id = $1 AND seq > $2 ORDER BY seq").bind(run_id).bind(after_seq).fetch_all(&self.pool).await?;
        rs.iter()
            .map(|r| {
                Ok(RunEventRow {
                    run_id: r.try_get("run_id")?,
                    seq: r.try_get("seq")?,
                    event: r.try_get("event")?,
                    data: r.try_get::<Option<Json<Value>>, _>("data")?.map(|j| j.0),
                    created_at: r.try_get("created_at")?,
                })
            })
            .collect()
    }

    async fn max_seq(&self, run_id: Uuid) -> DbResult<i64> {
        let m: Option<i64> = sqlx::query_scalar("SELECT MAX(seq) FROM nexura_lgs_run_events WHERE run_id = $1").bind(run_id).fetch_one(&self.pool).await?;
        Ok(m.unwrap_or(0))
    }

    async fn set_log_truncated(&self, run_id: Uuid) -> DbResult<()> {
        sqlx::query("UPDATE nexura_lgs_runs SET log_truncated = TRUE WHERE run_id = $1").bind(run_id).execute(&self.pool).await?;
        Ok(())
    }

    async fn purge_events(&self, before: DateTime<Utc>) -> DbResult<u64> {
        Ok(sqlx::query("DELETE FROM nexura_lgs_run_events e USING nexura_lgs_runs r WHERE e.run_id = r.run_id AND r.status NOT IN ('pending', 'running') AND r.ended_at < $1")
            .bind(before)
            .execute(&self.pool)
            .await?
            .rows_affected())
    }

    async fn pending_count(&self) -> DbResult<u64> {
        let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nexura_lgs_runs WHERE status = 'pending'").fetch_one(&self.pool).await?;
        Ok(n as u64)
    }

    async fn stale_temporary_threads(&self, ended_before: DateTime<Utc>) -> DbResult<Vec<Uuid>> {
        Ok(sqlx::query_scalar(
            "SELECT t.thread_id FROM nexura_lgs_threads t WHERE t.temporary
               AND NOT EXISTS (SELECT 1 FROM nexura_lgs_runs r WHERE r.thread_id = t.thread_id AND r.status IN ('pending', 'running'))
               AND COALESCE((SELECT MAX(r.ended_at) FROM nexura_lgs_runs r WHERE r.thread_id = t.thread_id), t.created_at) < $1",
        )
        .bind(ended_before)
        .fetch_all(&self.pool)
        .await?)
    }
}

// ------------------------------------------------------------------------------------------------
// Crons
// ------------------------------------------------------------------------------------------------

fn cron_from_row(r: &PgRow) -> DbResult<CronRow> {
    Ok(CronRow {
        cron_id: r.try_get("cron_id")?,
        assistant_id: r.try_get("assistant_id")?,
        thread_id: r.try_get("thread_id")?,
        schedule: r.try_get("schedule")?,
        timezone: r.try_get("timezone")?,
        end_time: r.try_get("end_time")?,
        enabled: r.try_get("enabled")?,
        payload: r.try_get::<Json<Value>, _>("payload")?.0,
        metadata: r.try_get::<Json<Value>, _>("metadata")?.0,
        on_run_completed: r.try_get("on_run_completed")?,
        user_id: r.try_get("user_id")?,
        next_run_date: r.try_get("next_run_date")?,
        created_at: r.try_get("created_at")?,
        updated_at: r.try_get("updated_at")?,
    })
}

fn push_cron_where(qb: &mut QueryBuilder<'_, Postgres>, f: &CronFilter) {
    qb.push(" WHERE TRUE");
    if let Some(a) = f.assistant_id {
        qb.push(" AND assistant_id = ").push_bind(a);
    }
    if let Some(t) = f.thread_id {
        qb.push(" AND thread_id = ").push_bind(t);
    }
    if let Some(e) = f.enabled {
        qb.push(" AND enabled = ").push_bind(e);
    }
    if let Some(m) = &f.metadata {
        qb.push(" AND metadata @> ").push_bind(Json(Value::Object(m.clone())));
    }
}

#[async_trait]
impl CronStore for PostgresMetaStore {
    async fn create_cron(&self, row: CronRow, max_enabled: u64) -> Result<CronRow, ApiError> {
        let mut tx = self.pool.begin().await.map_err(DbError::from)?;
        sqlx::query("SELECT pg_advisory_xact_lock(hashtext(current_schema() || ':nexura_lgs_crons'))").execute(&mut *tx).await.map_err(DbError::from)?;
        let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM nexura_lgs_crons WHERE enabled").fetch_one(&mut *tx).await.map_err(DbError::from)?;
        if row.enabled && n as u64 >= max_enabled {
            return Err(ApiError::unprocessable("cron_limit", format!("at most {max_enabled} enabled crons")));
        }
        if let Some(t) = row.thread_id {
            if get_thread_c(&mut tx, t, true).await?.is_none() {
                return Err(ApiError::thread_not_found(t));
            }
        }
        let r = sqlx::query(
            "INSERT INTO nexura_lgs_crons (cron_id, assistant_id, thread_id, schedule, timezone, end_time, enabled, payload, metadata, on_run_completed, user_id, next_run_date, created_at, updated_at)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,now(),now()) RETURNING *",
        )
        .bind(row.cron_id)
        .bind(row.assistant_id)
        .bind(row.thread_id)
        .bind(&row.schedule)
        .bind(&row.timezone)
        .bind(row.end_time)
        .bind(row.enabled)
        .bind(Json(&row.payload))
        .bind(Json(&row.metadata))
        .bind(&row.on_run_completed)
        .bind(&row.user_id)
        .bind(row.next_run_date)
        .fetch_one(&mut *tx)
        .await
        .map_err(DbError::from)?;
        let out = cron_from_row(&r)?;
        tx.commit().await.map_err(DbError::from)?;
        Ok(out)
    }

    async fn get_cron(&self, id: Uuid) -> DbResult<Option<CronRow>> {
        let r = sqlx::query("SELECT * FROM nexura_lgs_crons WHERE cron_id = $1").bind(id).fetch_optional(&self.pool).await?;
        r.as_ref().map(cron_from_row).transpose()
    }

    async fn update_cron(&self, row: &CronRow) -> DbResult<Option<CronRow>> {
        let r = sqlx::query(
            "UPDATE nexura_lgs_crons SET schedule = $2, timezone = $3, end_time = $4, enabled = $5, payload = $6, metadata = $7, on_run_completed = $8, next_run_date = $9, updated_at = now()
             WHERE cron_id = $1 RETURNING *",
        )
        .bind(row.cron_id)
        .bind(&row.schedule)
        .bind(&row.timezone)
        .bind(row.end_time)
        .bind(row.enabled)
        .bind(Json(&row.payload))
        .bind(Json(&row.metadata))
        .bind(&row.on_run_completed)
        .bind(row.next_run_date)
        .fetch_optional(&self.pool)
        .await?;
        r.as_ref().map(cron_from_row).transpose()
    }

    async fn delete_cron(&self, id: Uuid) -> DbResult<bool> {
        Ok(sqlx::query("DELETE FROM nexura_lgs_crons WHERE cron_id = $1").bind(id).execute(&self.pool).await?.rows_affected() > 0)
    }

    async fn search_crons(&self, f: &CronFilter, sort_by: CronSort, order: SortOrder, limit: u64, offset: u64) -> DbResult<Page<CronRow>> {
        let mut qb = QueryBuilder::<Postgres>::new("SELECT *, COUNT(*) OVER () AS total_count FROM nexura_lgs_crons");
        push_cron_where(&mut qb, f);
        qb.push(format!(" ORDER BY {} {} NULLS LAST, cron_id ASC", sort_by.column(), dir(order)));
        qb.push(" LIMIT ").push_bind(limit as i64).push(" OFFSET ").push_bind(offset as i64);
        let rs = qb.build().fetch_all(&self.pool).await?;
        let total = match rs.first() {
            Some(r) => r.try_get::<i64, _>("total_count")? as u64,
            None => self.count_crons(f).await?,
        };
        Ok(Page { rows: rs.iter().map(cron_from_row).collect::<DbResult<_>>()?, total })
    }

    async fn count_crons(&self, f: &CronFilter) -> DbResult<u64> {
        let mut qb = QueryBuilder::<Postgres>::new("SELECT COUNT(*) FROM nexura_lgs_crons");
        push_cron_where(&mut qb, f);
        let n: i64 = qb.build_query_scalar().fetch_one(&self.pool).await?;
        Ok(n as u64)
    }

    async fn fire_due(&self, at: DateTime<Utc>, limit: u64, next: &NextFire) -> DbResult<Vec<CronRow>> {
        let mut tx = self.pool.begin().await?;
        let rs = sqlx::query("SELECT * FROM nexura_lgs_crons WHERE enabled AND next_run_date <= $1 ORDER BY next_run_date LIMIT $2 FOR UPDATE SKIP LOCKED")
            .bind(at)
            .bind(limit as i64)
            .fetch_all(&mut *tx)
            .await?;
        let due: Vec<CronRow> = rs.iter().map(cron_from_row).collect::<DbResult<_>>()?;
        for c in &due {
            sqlx::query("UPDATE nexura_lgs_crons SET next_run_date = $2, updated_at = now() WHERE cron_id = $1").bind(c.cron_id).bind(next(c, at)).execute(&mut *tx).await?;
        }
        tx.commit().await?;
        Ok(due)
    }

    async fn disable_cron(&self, id: Uuid) -> DbResult<()> {
        sqlx::query("UPDATE nexura_lgs_crons SET enabled = FALSE, next_run_date = NULL, updated_at = now() WHERE cron_id = $1").bind(id).execute(&self.pool).await?;
        Ok(())
    }
}
