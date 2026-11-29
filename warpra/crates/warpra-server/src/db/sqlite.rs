//! SQLite [`MetaStore`] (single replica). Shares one `SqlitePool` (WAL) with the checkpoint saver and
//! the store. JSON columns are TEXT, timestamps fixed-width RFC 3339 TEXT (so they sort as strings),
//! uuids lowercase hyphenated TEXT. Searches with JSON containment are evaluated in process.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde_json::{Map, Value};
use sqlx::sqlite::{SqliteConnection, SqliteRow};
use sqlx::{Row, SqlitePool};
use uuid::Uuid;

use super::{
    page_assistants, page_threads, page_versions, AssistantFilter, AssistantPatch, AssistantQuery, AssistantRow, AssistantVersionRow, BackendKind, DbError, DbResult,
    Inserted, MetaStore, SetVersion, ThreadFilter, ThreadPatch, ThreadQuery, ThreadRow, ThreadStateCache,
};
use crate::model::{IfExists, Page, ThreadStatus, TtlStrategy};
use crate::util::{fmt_ts, now, parse_ts};

/// Busy predicate of spec 7.3 rule 1 (`?1` thread id, `?2` now as RFC 3339 text).
pub const THREAD_BUSY_SQL: &str =
    "SELECT EXISTS(SELECT 1 FROM nexura_lgs_runs WHERE thread_id = ?1 AND (status = 'running' OR (status = 'pending' AND run_at <= ?2))) AS busy";

/// [`MetaStore`] on SQLite.
#[derive(Debug, Clone)]
pub struct SqliteMetaStore {
    /// Shared pool (crate-visible for the run / cron stores).
    pub(crate) pool: SqlitePool,
}

pub(crate) fn ts(t: &DateTime<Utc>) -> String {
    fmt_ts(t)
}

pub(crate) fn opt_ts(t: &Option<DateTime<Utc>>) -> Option<String> {
    t.as_ref().map(fmt_ts)
}

pub(crate) fn rts(s: String) -> DbResult<DateTime<Utc>> {
    parse_ts(&s).ok_or_else(|| DbError::Other(format!("bad timestamp {s:?}")))
}

pub(crate) fn json(v: &Value) -> String {
    serde_json::to_string(v).unwrap_or_else(|_| "null".into())
}

pub(crate) fn rjson(s: String) -> DbResult<Value> {
    serde_json::from_str(&s).map_err(|e| DbError::Other(format!("bad json column: {e}")))
}

fn robj(s: String) -> DbResult<Map<String, Value>> {
    Ok(rjson(s)?.as_object().cloned().unwrap_or_default())
}

pub(crate) fn ruuid(s: String) -> DbResult<Uuid> {
    Uuid::parse_str(&s).map_err(|e| DbError::Other(format!("bad uuid column: {e}")))
}

fn assistant_from_row(r: &SqliteRow) -> DbResult<AssistantRow> {
    Ok(AssistantRow {
        assistant_id: ruuid(r.try_get("assistant_id")?)?,
        graph_id: r.try_get("graph_id")?,
        name: r.try_get("name")?,
        description: r.try_get("description")?,
        config: rjson(r.try_get("config")?)?,
        context: rjson(r.try_get("context")?)?,
        metadata: robj(r.try_get("metadata")?)?,
        version: r.try_get::<i64, _>("version")? as i32,
        is_default: r.try_get::<i64, _>("is_default")? != 0,
        created_at: rts(r.try_get("created_at")?)?,
        updated_at: rts(r.try_get("updated_at")?)?,
    })
}

fn version_from_row(r: &SqliteRow) -> DbResult<AssistantVersionRow> {
    Ok(AssistantVersionRow {
        assistant_id: ruuid(r.try_get("assistant_id")?)?,
        version: r.try_get::<i64, _>("version")? as i32,
        graph_id: r.try_get("graph_id")?,
        name: r.try_get("name")?,
        description: r.try_get("description")?,
        config: rjson(r.try_get("config")?)?,
        context: rjson(r.try_get("context")?)?,
        metadata: robj(r.try_get("metadata")?)?,
        created_at: rts(r.try_get("created_at")?)?,
    })
}

fn thread_from_row(r: &SqliteRow) -> DbResult<ThreadRow> {
    let opt_json = |c: &str| -> DbResult<Option<Value>> { r.try_get::<Option<String>, _>(c)?.map(rjson).transpose() };
    Ok(ThreadRow {
        thread_id: ruuid(r.try_get("thread_id")?)?,
        metadata: robj(r.try_get("metadata")?)?,
        status: ThreadStatus::parse(&r.try_get::<String, _>("status")?).unwrap_or_default(),
        graph_id: r.try_get("graph_id")?,
        values: opt_json("values")?,
        interrupts: rjson(r.try_get("interrupts")?)?,
        has_next: r.try_get::<i64, _>("has_next")? != 0,
        last_error: opt_json("last_error")?,
        last_config: opt_json("last_config")?,
        last_context: opt_json("last_context")?,
        temporary: r.try_get::<i64, _>("temporary")? != 0,
        ttl_strategy: r.try_get::<Option<String>, _>("ttl_strategy")?.and_then(|s| TtlStrategy::parse(&s)),
        ttl_minutes: r.try_get("ttl_minutes")?,
        expires_at: r.try_get::<Option<String>, _>("expires_at")?.map(rts).transpose()?,
        created_at: rts(r.try_get("created_at")?)?,
        updated_at: rts(r.try_get("updated_at")?)?,
        state_updated_at: rts(r.try_get("state_updated_at")?)?,
    })
}

async fn insert_assistant(c: &mut SqliteConnection, a: &AssistantRow) -> DbResult<()> {
    sqlx::query(
        "INSERT INTO nexura_lgs_assistants (assistant_id, graph_id, name, description, config, context, metadata, version, is_default, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
    )
    .bind(a.assistant_id.to_string())
    .bind(&a.graph_id)
    .bind(&a.name)
    .bind(&a.description)
    .bind(json(&a.config))
    .bind(json(&a.context))
    .bind(json(&Value::Object(a.metadata.clone())))
    .bind(a.version as i64)
    .bind(a.is_default as i64)
    .bind(ts(&a.created_at))
    .bind(ts(&a.updated_at))
    .execute(&mut *c)
    .await?;
    insert_version(c, &a.version_row()).await
}

async fn insert_version(c: &mut SqliteConnection, v: &AssistantVersionRow) -> DbResult<()> {
    sqlx::query(
        "INSERT INTO nexura_lgs_assistant_versions (assistant_id, version, graph_id, name, description, config, context, metadata, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
    )
    .bind(v.assistant_id.to_string())
    .bind(v.version as i64)
    .bind(&v.graph_id)
    .bind(&v.name)
    .bind(&v.description)
    .bind(json(&v.config))
    .bind(json(&v.context))
    .bind(json(&Value::Object(v.metadata.clone())))
    .bind(ts(&v.created_at))
    .execute(&mut *c)
    .await?;
    Ok(())
}

async fn write_assistant(c: &mut SqliteConnection, a: &AssistantRow) -> DbResult<()> {
    sqlx::query("UPDATE nexura_lgs_assistants SET graph_id = ?, name = ?, description = ?, config = ?, context = ?, metadata = ?, version = ?, created_at = ?, updated_at = ? WHERE assistant_id = ?")
        .bind(&a.graph_id)
        .bind(&a.name)
        .bind(&a.description)
        .bind(json(&a.config))
        .bind(json(&a.context))
        .bind(json(&Value::Object(a.metadata.clone())))
        .bind(a.version as i64)
        .bind(ts(&a.created_at))
        .bind(ts(&a.updated_at))
        .bind(a.assistant_id.to_string())
        .execute(&mut *c)
        .await?;
    Ok(())
}

async fn get_assistant_c(c: &mut SqliteConnection, id: Uuid) -> DbResult<Option<AssistantRow>> {
    let r = sqlx::query("SELECT * FROM nexura_lgs_assistants WHERE assistant_id = ?").bind(id.to_string()).fetch_optional(&mut *c).await?;
    r.as_ref().map(assistant_from_row).transpose()
}

pub(crate) async fn get_thread_c(c: &mut SqliteConnection, id: Uuid) -> DbResult<Option<ThreadRow>> {
    let r = sqlx::query("SELECT * FROM nexura_lgs_threads WHERE thread_id = ?").bind(id.to_string()).fetch_optional(&mut *c).await?;
    r.as_ref().map(thread_from_row).transpose()
}

pub(crate) async fn insert_thread_c(c: &mut SqliteConnection, t: &ThreadRow) -> DbResult<()> {
    sqlx::query(
        "INSERT INTO nexura_lgs_threads (thread_id, metadata, status, graph_id, \"values\", interrupts, has_next, last_error, last_config, last_context, temporary, ttl_strategy, ttl_minutes, expires_at, created_at, updated_at, state_updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
    )
    .bind(t.thread_id.to_string())
    .bind(json(&Value::Object(t.metadata.clone())))
    .bind(t.status.as_str())
    .bind(&t.graph_id)
    .bind(t.values.as_ref().map(json))
    .bind(json(&t.interrupts))
    .bind(t.has_next as i64)
    .bind(t.last_error.as_ref().map(json))
    .bind(t.last_config.as_ref().map(json))
    .bind(t.last_context.as_ref().map(json))
    .bind(t.temporary as i64)
    .bind(t.ttl_strategy.map(|s| s.as_str()))
    .bind(t.ttl_minutes)
    .bind(opt_ts(&t.expires_at))
    .bind(ts(&t.created_at))
    .bind(ts(&t.updated_at))
    .bind(ts(&t.state_updated_at))
    .execute(&mut *c)
    .await?;
    Ok(())
}

/// Write every mutable column of a thread row.
pub(crate) async fn write_thread_c(c: &mut SqliteConnection, t: &ThreadRow) -> DbResult<()> {
    sqlx::query(
        "UPDATE nexura_lgs_threads SET metadata = ?, status = ?, graph_id = ?, \"values\" = ?, interrupts = ?, has_next = ?, last_error = ?, last_config = ?, last_context = ?, temporary = ?, ttl_strategy = ?, ttl_minutes = ?, expires_at = ?, updated_at = ?, state_updated_at = ? WHERE thread_id = ?",
    )
    .bind(json(&Value::Object(t.metadata.clone())))
    .bind(t.status.as_str())
    .bind(&t.graph_id)
    .bind(t.values.as_ref().map(json))
    .bind(json(&t.interrupts))
    .bind(t.has_next as i64)
    .bind(t.last_error.as_ref().map(json))
    .bind(t.last_config.as_ref().map(json))
    .bind(t.last_context.as_ref().map(json))
    .bind(t.temporary as i64)
    .bind(t.ttl_strategy.map(|s| s.as_str()))
    .bind(t.ttl_minutes)
    .bind(opt_ts(&t.expires_at))
    .bind(ts(&t.updated_at))
    .bind(ts(&t.state_updated_at))
    .bind(t.thread_id.to_string())
    .execute(&mut *c)
    .await?;
    Ok(())
}

/// Spec 7.3 rule 1 on a connection.
pub(crate) async fn thread_busy_c(c: &mut SqliteConnection, id: Uuid) -> DbResult<bool> {
    let busy: i64 = sqlx::query_scalar(THREAD_BUSY_SQL).bind(id.to_string()).bind(ts(&now())).fetch_one(&mut *c).await?;
    Ok(busy != 0)
}

/// Recompute and store a thread's status on a connection (call inside the caller's transaction).
pub(crate) async fn recompute_c(c: &mut SqliteConnection, id: Uuid) -> DbResult<Option<ThreadRow>> {
    let Some(mut t) = get_thread_c(c, id).await? else { return Ok(None) };
    let busy = thread_busy_c(c, id).await?;
    let s = ThreadStatus::derive(busy, t.last_error.is_some(), t.has_next);
    if s != t.status {
        t.status = s;
        t.updated_at = now();
        write_thread_c(c, &t).await?;
    }
    Ok(Some(t))
}

impl SqliteMetaStore {
    /// Wrap a pool whose schema was migrated with [`super::migrations::migrate_sqlite`].
    pub fn new(pool: SqlitePool) -> Self {
        SqliteMetaStore { pool }
    }

    /// The shared pool.
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    async fn all_assistants(&self) -> DbResult<Vec<AssistantRow>> {
        let rows = sqlx::query("SELECT * FROM nexura_lgs_assistants").fetch_all(&self.pool).await?;
        rows.iter().map(assistant_from_row).collect()
    }

    async fn threads_where(&self, f: &ThreadFilter) -> DbResult<Vec<ThreadRow>> {
        // narrow in SQL by status when possible, JSON containment and ids in process
        let rows = match f.status {
            Some(s) => sqlx::query("SELECT * FROM nexura_lgs_threads WHERE status = ?").bind(s.as_str()).fetch_all(&self.pool).await?,
            None => sqlx::query("SELECT * FROM nexura_lgs_threads").fetch_all(&self.pool).await?,
        };
        rows.iter().map(thread_from_row).collect()
    }
}

#[async_trait]
impl MetaStore for SqliteMetaStore {
    fn kind(&self) -> BackendKind {
        BackendKind::Sqlite
    }

    async fn ping(&self) -> DbResult<()> {
        sqlx::query("SELECT 1").execute(&self.pool).await?;
        Ok(())
    }

    async fn applied_migrations(&self) -> DbResult<Vec<i64>> {
        super::migrations::applied_sqlite(&self.pool).await
    }

    async fn upsert_default_assistant(&self, row: AssistantRow) -> DbResult<AssistantRow> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        if let Some(existing) = get_assistant_c(&mut tx, row.assistant_id).await? {
            tx.commit().await?;
            return Ok(existing);
        }
        insert_assistant(&mut tx, &row).await?;
        tx.commit().await?;
        Ok(row)
    }

    async fn create_assistant(&self, row: AssistantRow, if_exists: IfExists) -> DbResult<Inserted<AssistantRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        if let Some(existing) = get_assistant_c(&mut tx, row.assistant_id).await? {
            tx.commit().await?;
            return match if_exists {
                IfExists::DoNothing => Ok(Inserted::Existing(existing)),
                IfExists::Raise => Err(DbError::Conflict(format!("assistant {} already exists", row.assistant_id))),
            };
        }
        insert_assistant(&mut tx, &row).await?;
        tx.commit().await?;
        Ok(Inserted::Created(row))
    }

    async fn get_assistant(&self, id: Uuid) -> DbResult<Option<AssistantRow>> {
        let mut c = self.pool.acquire().await?;
        get_assistant_c(&mut c, id).await
    }

    async fn update_assistant(&self, id: Uuid, patch: &AssistantPatch) -> DbResult<Option<AssistantRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let Some(cur) = get_assistant_c(&mut tx, id).await? else { return Ok(None) };
        let max: Option<i64> = sqlx::query_scalar("SELECT MAX(version) FROM nexura_lgs_assistant_versions WHERE assistant_id = ?").bind(id.to_string()).fetch_one(&mut *tx).await?;
        let mut n = patch.apply(&cur);
        let t = now();
        n.version = max.unwrap_or(cur.version as i64) as i32 + 1;
        n.created_at = t;
        n.updated_at = t;
        insert_version(&mut tx, &n.version_row()).await?;
        write_assistant(&mut tx, &n).await?;
        tx.commit().await?;
        Ok(Some(n))
    }

    async fn delete_assistant(&self, id: Uuid) -> DbResult<bool> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query("DELETE FROM nexura_lgs_assistant_versions WHERE assistant_id = ?").bind(id.to_string()).execute(&mut *tx).await?;
        let n = sqlx::query("DELETE FROM nexura_lgs_assistants WHERE assistant_id = ?").bind(id.to_string()).execute(&mut *tx).await?.rows_affected();
        tx.commit().await?;
        Ok(n > 0)
    }

    async fn search_assistants(&self, q: &AssistantQuery) -> DbResult<Page<AssistantRow>> {
        Ok(page_assistants(self.all_assistants().await?, q))
    }

    async fn count_assistants(&self, f: &AssistantFilter) -> DbResult<u64> {
        Ok(self.all_assistants().await?.iter().filter(|r| f.matches(r)).count() as u64)
    }

    async fn list_assistant_versions(&self, id: Uuid, metadata: Option<&Map<String, Value>>, limit: u64, offset: u64) -> DbResult<Option<Vec<AssistantVersionRow>>> {
        if self.get_assistant(id).await?.is_none() {
            return Ok(None);
        }
        let rows = sqlx::query("SELECT * FROM nexura_lgs_assistant_versions WHERE assistant_id = ?").bind(id.to_string()).fetch_all(&self.pool).await?;
        let rows: Vec<AssistantVersionRow> = rows.iter().map(version_from_row).collect::<DbResult<_>>()?;
        Ok(Some(page_versions(rows, metadata, limit, offset)))
    }

    async fn set_assistant_version(&self, id: Uuid, version: i32) -> DbResult<SetVersion> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let Some(cur) = get_assistant_c(&mut tx, id).await? else { return Ok(SetVersion::NoAssistant) };
        let r = sqlx::query("SELECT * FROM nexura_lgs_assistant_versions WHERE assistant_id = ? AND version = ?")
            .bind(id.to_string())
            .bind(version as i64)
            .fetch_optional(&mut *tx)
            .await?;
        let Some(v) = r.as_ref().map(version_from_row).transpose()? else { return Ok(SetVersion::NoVersion) };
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
        write_assistant(&mut tx, &n).await?;
        tx.commit().await?;
        Ok(SetVersion::Done(Box::new(n)))
    }

    async fn create_thread(&self, row: ThreadRow, if_exists: IfExists) -> DbResult<Inserted<ThreadRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        if let Some(existing) = get_thread_c(&mut tx, row.thread_id).await? {
            tx.commit().await?;
            return match if_exists {
                IfExists::DoNothing => Ok(Inserted::Existing(existing)),
                IfExists::Raise => Err(DbError::Conflict(format!("thread {} already exists", row.thread_id))),
            };
        }
        insert_thread_c(&mut tx, &row).await?;
        tx.commit().await?;
        Ok(Inserted::Created(row))
    }

    async fn get_thread(&self, id: Uuid) -> DbResult<Option<ThreadRow>> {
        let mut c = self.pool.acquire().await?;
        get_thread_c(&mut c, id).await
    }

    async fn update_thread(&self, id: Uuid, patch: &ThreadPatch) -> DbResult<Option<ThreadRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let Some(cur) = get_thread_c(&mut tx, id).await? else { return Ok(None) };
        let mut n = patch.apply(&cur);
        n.updated_at = now();
        write_thread_c(&mut tx, &n).await?;
        tx.commit().await?;
        Ok(Some(n))
    }

    async fn delete_thread(&self, id: Uuid) -> DbResult<bool> {
        let s = id.to_string();
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        sqlx::query("DELETE FROM nexura_lgs_run_events WHERE run_id IN (SELECT run_id FROM nexura_lgs_runs WHERE thread_id = ?)").bind(&s).execute(&mut *tx).await?;
        sqlx::query("DELETE FROM nexura_lgs_runs WHERE thread_id = ?").bind(&s).execute(&mut *tx).await?;
        sqlx::query("DELETE FROM nexura_lgs_crons WHERE thread_id = ?").bind(&s).execute(&mut *tx).await?;
        let n = sqlx::query("DELETE FROM nexura_lgs_threads WHERE thread_id = ?").bind(&s).execute(&mut *tx).await?.rows_affected();
        tx.commit().await?;
        Ok(n > 0)
    }

    async fn search_threads(&self, q: &ThreadQuery) -> DbResult<Page<ThreadRow>> {
        Ok(page_threads(self.threads_where(&q.filter).await?, q))
    }

    async fn count_threads(&self, f: &ThreadFilter) -> DbResult<u64> {
        Ok(self.threads_where(f).await?.iter().filter(|r| f.matches(r)).count() as u64)
    }

    async fn set_thread_state(&self, id: Uuid, cache: &ThreadStateCache) -> DbResult<Option<ThreadRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let Some(mut t) = get_thread_c(&mut tx, id).await? else { return Ok(None) };
        let n = now();
        t.values = cache.values.clone();
        t.interrupts = cache.interrupts.clone();
        t.has_next = cache.has_next;
        if let Some(e) = &cache.error {
            t.last_error = Some(e.clone());
        } else if cache.clear_error {
            t.last_error = None;
        }
        t.state_updated_at = n;
        t.updated_at = n;
        write_thread_c(&mut tx, &t).await?;
        let out = recompute_c(&mut tx, id).await?;
        tx.commit().await?;
        Ok(out)
    }

    async fn recompute_thread_status(&self, id: Uuid) -> DbResult<Option<ThreadRow>> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let out = recompute_c(&mut tx, id).await?;
        tx.commit().await?;
        Ok(out)
    }

    async fn thread_busy(&self, id: Uuid) -> DbResult<bool> {
        let mut c = self.pool.acquire().await?;
        thread_busy_c(&mut c, id).await
    }

    async fn thread_has_active_runs(&self, id: Uuid) -> DbResult<bool> {
        let n: i64 = sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM nexura_lgs_runs WHERE thread_id = ? AND status IN ('pending', 'running'))")
            .bind(id.to_string())
            .fetch_one(&self.pool)
            .await?;
        Ok(n != 0)
    }

    async fn expired_threads(&self, limit: u64) -> DbResult<Vec<ThreadRow>> {
        let rows = sqlx::query("SELECT * FROM nexura_lgs_threads WHERE expires_at IS NOT NULL AND expires_at <= ? ORDER BY expires_at LIMIT ?")
            .bind(ts(&now()))
            .bind(limit as i64)
            .fetch_all(&self.pool)
            .await?;
        rows.iter().map(thread_from_row).collect()
    }
}
