//! Postgres [`MetaStore`] (multiple replicas). Timestamps come from the database clock (`now()`).
//! JSON containment filters use `@>` on JSONB (GIN `jsonb_path_ops` indexes).
//!
//! Also exports the SQL the run builder needs inside its own transactions: [`RECOMPUTE_THREAD_STATUS`]
//! and the claim statements of spec 12.4 ([`CLAIM_RUNS`], [`CLAIM_SPECIFIC_RUN`]).

use async_trait::async_trait;
use serde_json::{Map, Value};
use sqlx::postgres::{PgConnection, PgRow};
use sqlx::types::Json;
use sqlx::{PgPool, Postgres, QueryBuilder, Row};
use uuid::Uuid;

use super::{
    AssistantFilter, AssistantPatch, AssistantQuery, AssistantRow, AssistantVersionRow, BackendKind, DbError, DbResult, Inserted, MetaStore, SetVersion, ThreadFilter,
    ThreadPatch, ThreadQuery, ThreadRow, ThreadStateCache,
};
use crate::model::{IfExists, Page, SortOrder, ThreadStatus, TtlStrategy};

/// Recompute one thread's status (spec 7.3) in SQL; `$1` = thread id. Bumps `updated_at` only when the
/// status changes. Returns the thread row. Safe to run inside any transaction (e.g. a run transition).
pub const RECOMPUTE_THREAD_STATUS: &str = "UPDATE nexura_lgs_threads t
SET status = s.new_status, updated_at = CASE WHEN t.status <> s.new_status THEN now() ELSE t.updated_at END
FROM (
  SELECT CASE
    WHEN EXISTS (SELECT 1 FROM nexura_lgs_runs r WHERE r.thread_id = t2.thread_id
                 AND (r.status = 'running' OR (r.status = 'pending' AND r.run_at <= now()))) THEN 'busy'
    WHEN t2.last_error IS NOT NULL THEN 'error'
    WHEN t2.has_next THEN 'interrupted'
    ELSE 'idle' END AS new_status
  FROM nexura_lgs_threads t2 WHERE t2.thread_id = $1
) s
WHERE t.thread_id = $1
RETURNING t.*";

/// Busy predicate (spec 7.3 rule 1); `$1` = thread id.
pub const THREAD_BUSY: &str =
    "SELECT EXISTS(SELECT 1 FROM nexura_lgs_runs WHERE thread_id = $1 AND (status = 'running' OR (status = 'pending' AND run_at <= now())))";

/// Claim up to `$1` due runs for worker `$2` with a lease of `$3` seconds (spec 12.4). Follow it, in the
/// same transaction, with [`RECOMPUTE_THREAD_STATUS`] for every claimed thread. A unique violation on
/// `nexura_lgs_runs_one_running` means another replica won the thread: roll back and retry next poll.
pub const CLAIM_RUNS: &str = "WITH cand AS (
  SELECT r.run_id
  FROM nexura_lgs_runs r JOIN nexura_lgs_threads t ON t.thread_id = r.thread_id
  WHERE r.status = 'pending' AND r.run_at <= now()
    AND NOT EXISTS (SELECT 1 FROM nexura_lgs_runs x WHERE x.thread_id = r.thread_id AND x.status = 'running')
    AND NOT EXISTS (SELECT 1 FROM nexura_lgs_runs y WHERE y.thread_id = r.thread_id AND y.status = 'pending'
                    AND y.run_at <= now() AND (y.created_at, y.run_id) < (r.created_at, r.run_id))
  ORDER BY r.run_at, r.created_at
  LIMIT $1
  FOR UPDATE OF r, t SKIP LOCKED)
UPDATE nexura_lgs_runs r
SET status = 'running', worker_id = $2, attempt = r.attempt + 1, started_at = coalesce(r.started_at, now()),
    lease_expires_at = now() + make_interval(secs => $3), updated_at = now()
FROM cand WHERE r.run_id = cand.run_id
RETURNING r.*";

/// [`CLAIM_RUNS`] restricted to one run (`$4`), used by the local fast path (spec 12.5).
pub const CLAIM_SPECIFIC_RUN: &str = "WITH cand AS (
  SELECT r.run_id
  FROM nexura_lgs_runs r JOIN nexura_lgs_threads t ON t.thread_id = r.thread_id
  WHERE r.status = 'pending' AND r.run_at <= now() AND r.run_id = $4
    AND NOT EXISTS (SELECT 1 FROM nexura_lgs_runs x WHERE x.thread_id = r.thread_id AND x.status = 'running')
    AND NOT EXISTS (SELECT 1 FROM nexura_lgs_runs y WHERE y.thread_id = r.thread_id AND y.status = 'pending'
                    AND y.run_at <= now() AND (y.created_at, y.run_id) < (r.created_at, r.run_id))
  LIMIT $1
  FOR UPDATE OF r, t SKIP LOCKED)
UPDATE nexura_lgs_runs r
SET status = 'running', worker_id = $2, attempt = r.attempt + 1, started_at = coalesce(r.started_at, now()),
    lease_expires_at = now() + make_interval(secs => $3), updated_at = now()
FROM cand WHERE r.run_id = cand.run_id
RETURNING r.*";

/// [`MetaStore`] on Postgres.
#[derive(Debug, Clone)]
pub struct PostgresMetaStore {
    /// Shared pool (crate-visible for the run / cron stores).
    pub(crate) pool: PgPool,
}

fn jobj(v: Value) -> Map<String, Value> {
    v.as_object().cloned().unwrap_or_default()
}

fn assistant_from_row(r: &PgRow) -> DbResult<AssistantRow> {
    Ok(AssistantRow {
        assistant_id: r.try_get("assistant_id")?,
        graph_id: r.try_get("graph_id")?,
        name: r.try_get("name")?,
        description: r.try_get("description")?,
        config: r.try_get::<Json<Value>, _>("config")?.0,
        context: r.try_get::<Json<Value>, _>("context")?.0,
        metadata: jobj(r.try_get::<Json<Value>, _>("metadata")?.0),
        version: r.try_get("version")?,
        is_default: r.try_get("is_default")?,
        created_at: r.try_get("created_at")?,
        updated_at: r.try_get("updated_at")?,
    })
}

fn version_from_row(r: &PgRow) -> DbResult<AssistantVersionRow> {
    Ok(AssistantVersionRow {
        assistant_id: r.try_get("assistant_id")?,
        version: r.try_get("version")?,
        graph_id: r.try_get("graph_id")?,
        name: r.try_get("name")?,
        description: r.try_get("description")?,
        config: r.try_get::<Json<Value>, _>("config")?.0,
        context: r.try_get::<Json<Value>, _>("context")?.0,
        metadata: jobj(r.try_get::<Json<Value>, _>("metadata")?.0),
        created_at: r.try_get("created_at")?,
    })
}

/// Decode a `nexura_lgs_threads` row.
pub(crate) fn thread_from_row(r: &PgRow) -> DbResult<ThreadRow> {
    let oj = |c: &str| -> DbResult<Option<Value>> { Ok(r.try_get::<Option<Json<Value>>, _>(c)?.map(|j| j.0)) };
    Ok(ThreadRow {
        thread_id: r.try_get("thread_id")?,
        metadata: jobj(r.try_get::<Json<Value>, _>("metadata")?.0),
        status: ThreadStatus::parse(&r.try_get::<String, _>("status")?).unwrap_or_default(),
        graph_id: r.try_get("graph_id")?,
        values: oj("values")?,
        interrupts: r.try_get::<Json<Value>, _>("interrupts")?.0,
        has_next: r.try_get("has_next")?,
        last_error: oj("last_error")?,
        last_config: oj("last_config")?,
        last_context: oj("last_context")?,
        temporary: r.try_get("temporary")?,
        ttl_strategy: r.try_get::<Option<String>, _>("ttl_strategy")?.and_then(|s| TtlStrategy::parse(&s)),
        ttl_minutes: r.try_get("ttl_minutes")?,
        expires_at: r.try_get("expires_at")?,
        created_at: r.try_get("created_at")?,
        updated_at: r.try_get("updated_at")?,
        state_updated_at: r.try_get("state_updated_at")?,
    })
}

const INSERT_VERSION: &str = "INSERT INTO nexura_lgs_assistant_versions (assistant_id, version, graph_id, name, description, config, context, metadata, created_at)
SELECT assistant_id, version, graph_id, name, description, config, context, metadata, created_at FROM nexura_lgs_assistants WHERE assistant_id = $1";

async fn insert_assistant(c: &mut PgConnection, a: &AssistantRow, on_conflict_nothing: bool) -> DbResult<Option<AssistantRow>> {
    let sql = format!(
        "INSERT INTO nexura_lgs_assistants (assistant_id, graph_id, name, description, config, context, metadata, version, is_default, created_at, updated_at)
         VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,now(),now()) {} RETURNING *",
        if on_conflict_nothing { "ON CONFLICT (assistant_id) DO NOTHING" } else { "" }
    );
    let r = sqlx::query(&sql)
        .bind(a.assistant_id)
        .bind(&a.graph_id)
        .bind(&a.name)
        .bind(&a.description)
        .bind(Json(&a.config))
        .bind(Json(&a.context))
        .bind(Json(Value::Object(a.metadata.clone())))
        .bind(a.version)
        .bind(a.is_default)
        .fetch_optional(&mut *c)
        .await?;
    let Some(r) = r else { return Ok(None) };
    let row = assistant_from_row(&r)?;
    sqlx::query(INSERT_VERSION).bind(row.assistant_id).execute(&mut *c).await?;
    Ok(Some(row))
}

async fn get_assistant_c(c: &mut PgConnection, id: Uuid, lock: bool) -> DbResult<Option<AssistantRow>> {
    let sql = if lock { "SELECT * FROM nexura_lgs_assistants WHERE assistant_id = $1 FOR UPDATE" } else { "SELECT * FROM nexura_lgs_assistants WHERE assistant_id = $1" };
    let r = sqlx::query(sql).bind(id).fetch_optional(&mut *c).await?;
    r.as_ref().map(assistant_from_row).transpose()
}

pub(crate) async fn get_thread_c(c: &mut PgConnection, id: Uuid, lock: bool) -> DbResult<Option<ThreadRow>> {
    let sql = if lock { "SELECT * FROM nexura_lgs_threads WHERE thread_id = $1 FOR UPDATE" } else { "SELECT * FROM nexura_lgs_threads WHERE thread_id = $1" };
    let r = sqlx::query(sql).bind(id).fetch_optional(&mut *c).await?;
    r.as_ref().map(thread_from_row).transpose()
}

/// Run [`RECOMPUTE_THREAD_STATUS`] on a connection / transaction.
pub(crate) async fn recompute_c(c: &mut PgConnection, id: Uuid) -> DbResult<Option<ThreadRow>> {
    let r = sqlx::query(RECOMPUTE_THREAD_STATUS).bind(id).fetch_optional(&mut *c).await?;
    r.as_ref().map(thread_from_row).transpose()
}

pub(crate) fn dir(o: SortOrder) -> &'static str {
    match o {
        SortOrder::Asc => "ASC",
        SortOrder::Desc => "DESC",
    }
}

fn push_assistant_where(qb: &mut QueryBuilder<'_, Postgres>, f: &AssistantFilter) {
    qb.push(" WHERE TRUE");
    if let Some(m) = &f.metadata {
        qb.push(" AND metadata @> ").push_bind(Json(Value::Object(m.clone())));
    }
    if let Some(g) = &f.graph_id {
        qb.push(" AND graph_id = ").push_bind(g.clone());
    }
    if let Some(n) = &f.name {
        qb.push(" AND strpos(lower(name), lower(").push_bind(n.clone()).push(")) > 0");
    }
}

fn push_thread_where(qb: &mut QueryBuilder<'_, Postgres>, f: &ThreadFilter) {
    qb.push(" WHERE TRUE");
    if let Some(m) = &f.metadata {
        qb.push(" AND metadata @> ").push_bind(Json(Value::Object(m.clone())));
    }
    if let Some(v) = &f.values {
        qb.push(" AND \"values\" @> ").push_bind(Json(Value::Object(v.clone())));
    }
    if let Some(ids) = &f.ids {
        qb.push(" AND thread_id = ANY(").push_bind(ids.clone()).push(")");
    }
    if let Some(s) = f.status {
        qb.push(" AND status = ").push_bind(s.as_str());
    }
}

impl PostgresMetaStore {
    /// Wrap a pool whose schema was migrated with [`super::migrations::migrate_postgres`].
    pub fn new(pool: PgPool) -> Self {
        PostgresMetaStore { pool }
    }

    /// The shared pool.
    pub fn pool(&self) -> &PgPool {
        &self.pool
    }
}

#[async_trait]
impl MetaStore for PostgresMetaStore {
    fn kind(&self) -> BackendKind {
        BackendKind::Postgres
    }

    async fn ping(&self) -> DbResult<()> {
        sqlx::query("SELECT 1").execute(&self.pool).await?;
        Ok(())
    }

    async fn applied_migrations(&self) -> DbResult<Vec<i64>> {
        super::migrations::applied_postgres(&self.pool).await
    }

    async fn upsert_default_assistant(&self, row: AssistantRow) -> DbResult<AssistantRow> {
        let mut tx = self.pool.begin().await?;
        let out = match insert_assistant(&mut tx, &row, true).await? {
            Some(r) => r,
            None => get_assistant_c(&mut tx, row.assistant_id, false).await?.ok_or_else(|| DbError::Other("default assistant vanished".into()))?,
        };
        tx.commit().await?;
        Ok(out)
    }

    async fn create_assistant(&self, row: AssistantRow, if_exists: IfExists) -> DbResult<Inserted<AssistantRow>> {
        let mut tx = self.pool.begin().await?;
        match insert_assistant(&mut tx, &row, true).await? {
            Some(r) => {
                tx.commit().await?;
                Ok(Inserted::Created(r))
            }
            None => {
                let existing = get_assistant_c(&mut tx, row.assistant_id, false).await?.ok_or_else(|| DbError::Other("assistant vanished".into()))?;
                tx.commit().await?;
                match if_exists {
                    IfExists::DoNothing => Ok(Inserted::Existing(existing)),
                    IfExists::Raise => Err(DbError::Conflict(format!("assistant {} already exists", row.assistant_id))),
                }
            }
        }
    }

    async fn get_assistant(&self, id: Uuid) -> DbResult<Option<AssistantRow>> {
        let mut c = self.pool.acquire().await?;
        get_assistant_c(&mut c, id, false).await
    }

    async fn update_assistant(&self, id: Uuid, patch: &AssistantPatch) -> DbResult<Option<AssistantRow>> {
        let mut tx = self.pool.begin().await?;
        let Some(cur) = get_assistant_c(&mut tx, id, true).await? else { return Ok(None) };
        let max: Option<i32> = sqlx::query_scalar("SELECT MAX(version) FROM nexura_lgs_assistant_versions WHERE assistant_id = $1").bind(id).fetch_one(&mut *tx).await?;
        let n = patch.apply(&cur);
        let r = sqlx::query(
            "UPDATE nexura_lgs_assistants SET graph_id = $2, name = $3, description = $4, config = $5, context = $6, metadata = $7, version = $8, created_at = now(), updated_at = now()
             WHERE assistant_id = $1 RETURNING *",
        )
        .bind(id)
        .bind(&n.graph_id)
        .bind(&n.name)
        .bind(&n.description)
        .bind(Json(&n.config))
        .bind(Json(&n.context))
        .bind(Json(Value::Object(n.metadata.clone())))
        .bind(max.unwrap_or(cur.version) + 1)
        .fetch_one(&mut *tx)
        .await?;
        let row = assistant_from_row(&r)?;
        sqlx::query(INSERT_VERSION).bind(id).execute(&mut *tx).await?;
        tx.commit().await?;
        Ok(Some(row))
    }

    async fn delete_assistant(&self, id: Uuid) -> DbResult<bool> {
        let n = sqlx::query("DELETE FROM nexura_lgs_assistants WHERE assistant_id = $1").bind(id).execute(&self.pool).await?.rows_affected();
        Ok(n > 0)
    }

    async fn search_assistants(&self, q: &AssistantQuery) -> DbResult<Page<AssistantRow>> {
        let mut qb = QueryBuilder::<Postgres>::new("SELECT *, COUNT(*) OVER () AS total_count FROM nexura_lgs_assistants");
        push_assistant_where(&mut qb, &q.filter);
        qb.push(format!(" ORDER BY {} {}, assistant_id ASC", q.sort_by.column(), dir(q.order)));
        qb.push(" LIMIT ").push_bind(q.limit as i64).push(" OFFSET ").push_bind(q.offset as i64);
        let rows = qb.build().fetch_all(&self.pool).await?;
        let total = match rows.first() {
            Some(r) => r.try_get::<i64, _>("total_count")? as u64,
            None => self.count_assistants(&q.filter).await?,
        };
        Ok(Page { rows: rows.iter().map(assistant_from_row).collect::<DbResult<_>>()?, total })
    }

    async fn count_assistants(&self, f: &AssistantFilter) -> DbResult<u64> {
        let mut qb = QueryBuilder::<Postgres>::new("SELECT COUNT(*) FROM nexura_lgs_assistants");
        push_assistant_where(&mut qb, f);
        let n: i64 = qb.build_query_scalar().fetch_one(&self.pool).await?;
        Ok(n as u64)
    }

    async fn list_assistant_versions(&self, id: Uuid, metadata: Option<&Map<String, Value>>, limit: u64, offset: u64) -> DbResult<Option<Vec<AssistantVersionRow>>> {
        if self.get_assistant(id).await?.is_none() {
            return Ok(None);
        }
        let mut qb = QueryBuilder::<Postgres>::new("SELECT * FROM nexura_lgs_assistant_versions WHERE assistant_id = ");
        qb.push_bind(id);
        if let Some(m) = metadata {
            qb.push(" AND metadata @> ").push_bind(Json(Value::Object(m.clone())));
        }
        qb.push(" ORDER BY version DESC LIMIT ").push_bind(limit as i64).push(" OFFSET ").push_bind(offset as i64);
        let rows = qb.build().fetch_all(&self.pool).await?;
        Ok(Some(rows.iter().map(version_from_row).collect::<DbResult<_>>()?))
    }

    async fn set_assistant_version(&self, id: Uuid, version: i32) -> DbResult<SetVersion> {
        let mut tx = self.pool.begin().await?;
        if get_assistant_c(&mut tx, id, true).await?.is_none() {
            return Ok(SetVersion::NoAssistant);
        }
        let r = sqlx::query(
            "UPDATE nexura_lgs_assistants a SET graph_id = v.graph_id, name = v.name, description = v.description, config = v.config, context = v.context,
             metadata = v.metadata, version = v.version, created_at = v.created_at, updated_at = now()
             FROM nexura_lgs_assistant_versions v WHERE a.assistant_id = $1 AND v.assistant_id = $1 AND v.version = $2 RETURNING a.*",
        )
        .bind(id)
        .bind(version)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(r) = r else { return Ok(SetVersion::NoVersion) };
        let row = assistant_from_row(&r)?;
        tx.commit().await?;
        Ok(SetVersion::Done(Box::new(row)))
    }

    async fn create_thread(&self, row: ThreadRow, if_exists: IfExists) -> DbResult<Inserted<ThreadRow>> {
        let r = sqlx::query(
            "INSERT INTO nexura_lgs_threads (thread_id, metadata, status, graph_id, \"values\", interrupts, has_next, last_error, last_config, last_context, temporary, ttl_strategy, ttl_minutes, expires_at, created_at, updated_at, state_updated_at)
             VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,now(),now(),now()) ON CONFLICT (thread_id) DO NOTHING RETURNING *",
        )
        .bind(row.thread_id)
        .bind(Json(Value::Object(row.metadata.clone())))
        .bind(row.status.as_str())
        .bind(&row.graph_id)
        .bind(row.values.as_ref().map(Json))
        .bind(Json(&row.interrupts))
        .bind(row.has_next)
        .bind(row.last_error.as_ref().map(Json))
        .bind(row.last_config.as_ref().map(Json))
        .bind(row.last_context.as_ref().map(Json))
        .bind(row.temporary)
        .bind(row.ttl_strategy.map(|s| s.as_str()))
        .bind(row.ttl_minutes)
        .bind(row.expires_at)
        .fetch_optional(&self.pool)
        .await?;
        match r {
            Some(r) => Ok(Inserted::Created(thread_from_row(&r)?)),
            None => {
                let existing = self.get_thread(row.thread_id).await?.ok_or_else(|| DbError::Other("thread vanished".into()))?;
                match if_exists {
                    IfExists::DoNothing => Ok(Inserted::Existing(existing)),
                    IfExists::Raise => Err(DbError::Conflict(format!("thread {} already exists", row.thread_id))),
                }
            }
        }
    }

    async fn get_thread(&self, id: Uuid) -> DbResult<Option<ThreadRow>> {
        let mut c = self.pool.acquire().await?;
        get_thread_c(&mut c, id, false).await
    }

    async fn update_thread(&self, id: Uuid, patch: &ThreadPatch) -> DbResult<Option<ThreadRow>> {
        let mut tx = self.pool.begin().await?;
        let Some(cur) = get_thread_c(&mut tx, id, true).await? else { return Ok(None) };
        let n = patch.apply(&cur);
        let r = sqlx::query(
            "UPDATE nexura_lgs_threads SET metadata = $2, graph_id = $3, ttl_strategy = $4, ttl_minutes = $5, expires_at = $6, updated_at = now() WHERE thread_id = $1 RETURNING *",
        )
        .bind(id)
        .bind(Json(Value::Object(n.metadata.clone())))
        .bind(&n.graph_id)
        .bind(n.ttl_strategy.map(|s| s.as_str()))
        .bind(n.ttl_minutes)
        .bind(n.expires_at)
        .fetch_one(&mut *tx)
        .await?;
        let row = thread_from_row(&r)?;
        tx.commit().await?;
        Ok(Some(row))
    }

    async fn delete_thread(&self, id: Uuid) -> DbResult<bool> {
        // runs, run events and crons go through ON DELETE CASCADE
        let n = sqlx::query("DELETE FROM nexura_lgs_threads WHERE thread_id = $1").bind(id).execute(&self.pool).await?.rows_affected();
        Ok(n > 0)
    }

    async fn search_threads(&self, q: &ThreadQuery) -> DbResult<Page<ThreadRow>> {
        let mut qb = QueryBuilder::<Postgres>::new("SELECT *, COUNT(*) OVER () AS total_count FROM nexura_lgs_threads");
        push_thread_where(&mut qb, &q.filter);
        qb.push(format!(" ORDER BY {} {}, thread_id ASC", q.sort_by.column(), dir(q.order)));
        qb.push(" LIMIT ").push_bind(q.limit as i64).push(" OFFSET ").push_bind(q.offset as i64);
        let rows = qb.build().fetch_all(&self.pool).await?;
        let total = match rows.first() {
            Some(r) => r.try_get::<i64, _>("total_count")? as u64,
            None => self.count_threads(&q.filter).await?,
        };
        Ok(Page { rows: rows.iter().map(thread_from_row).collect::<DbResult<_>>()?, total })
    }

    async fn count_threads(&self, f: &ThreadFilter) -> DbResult<u64> {
        let mut qb = QueryBuilder::<Postgres>::new("SELECT COUNT(*) FROM nexura_lgs_threads");
        push_thread_where(&mut qb, f);
        let n: i64 = qb.build_query_scalar().fetch_one(&self.pool).await?;
        Ok(n as u64)
    }

    async fn set_thread_state(&self, id: Uuid, cache: &ThreadStateCache) -> DbResult<Option<ThreadRow>> {
        let mut tx = self.pool.begin().await?;
        let n = sqlx::query(
            "UPDATE nexura_lgs_threads SET \"values\" = $2, interrupts = $3, has_next = $4,
             last_error = CASE WHEN $6::jsonb IS NOT NULL THEN $6::jsonb WHEN $5 THEN NULL ELSE last_error END, state_updated_at = now(), updated_at = now() WHERE thread_id = $1",
        )
        .bind(id)
        .bind(cache.values.as_ref().map(Json))
        .bind(Json(&cache.interrupts))
        .bind(cache.has_next)
        .bind(cache.clear_error)
        .bind(cache.error.as_ref().map(Json))
        .execute(&mut *tx)
        .await?
        .rows_affected();
        if n == 0 {
            return Ok(None);
        }
        let out = recompute_c(&mut tx, id).await?;
        tx.commit().await?;
        Ok(out)
    }

    async fn recompute_thread_status(&self, id: Uuid) -> DbResult<Option<ThreadRow>> {
        let mut c = self.pool.acquire().await?;
        recompute_c(&mut c, id).await
    }

    async fn thread_busy(&self, id: Uuid) -> DbResult<bool> {
        Ok(sqlx::query_scalar(THREAD_BUSY).bind(id).fetch_one(&self.pool).await?)
    }

    async fn thread_has_active_runs(&self, id: Uuid) -> DbResult<bool> {
        Ok(sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM nexura_lgs_runs WHERE thread_id = $1 AND status IN ('pending', 'running'))").bind(id).fetch_one(&self.pool).await?)
    }

    async fn expired_threads(&self, limit: u64) -> DbResult<Vec<ThreadRow>> {
        let rows = sqlx::query("SELECT * FROM nexura_lgs_threads WHERE expires_at IS NOT NULL AND expires_at <= now() ORDER BY expires_at LIMIT $1")
            .bind(limit as i64)
            .fetch_all(&self.pool)
            .await?;
        rows.iter().map(thread_from_row).collect()
    }
}
