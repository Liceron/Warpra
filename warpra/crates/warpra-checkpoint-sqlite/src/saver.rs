use std::collections::BTreeSet;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::{NexuraError, Result};
use warpra::checkpoint::{
    all_special, dropped_subgraph_call_namespaces, is_valid_filter_key, write_idx, writes_sort_key, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, JsonSerde, ListQuery, PendingWrite, PruneHead, PruneStrategy, Serde,
};
use warpra::types::ChannelVersions;
use serde_json::{Map, Value};
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous};
use sqlx::{Row, SqlitePool};

use crate::storage_err;

/// DDL executed by [`SqliteSaver::setup`] (in order).
pub const SETUP_STATEMENTS: [&str; 2] = [
    "CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint BLOB,
    metadata BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
)",
    "CREATE TABLE IF NOT EXISTS writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_path TEXT NOT NULL DEFAULT '',
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    value BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
)",
];

const PUT_SQL: &str = "INSERT OR REPLACE INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata) VALUES (?,?,?,?,?,?,?)";
const WRITES_COLS: &str = "(thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value) VALUES (?,?,?,?,?,?,?,?,?)";

/// A bound SQL parameter of a dynamically built query.
#[derive(Debug, Clone, PartialEq)]
pub enum SqlParam {
    /// Text value.
    Text(String),
    /// Integer value.
    Int(i64),
    /// Floating point value.
    Real(f64),
    /// SQL NULL.
    Null,
}

fn metadata_param(v: &Value) -> (&'static str, SqlParam) {
    match v {
        Value::Null => ("IS ?", SqlParam::Null),
        Value::String(s) => ("= ?", SqlParam::Text(s.clone())),
        Value::Bool(b) => ("= ?", SqlParam::Int(i64::from(*b))),
        Value::Number(n) => match n.as_i64() {
            Some(i) => ("= ?", SqlParam::Int(i)),
            None => ("= ?", SqlParam::Real(n.as_f64().unwrap_or(0.0))),
        },
        other => ("= ?", SqlParam::Text(serde_json::to_string(other).unwrap_or_default())),
    }
}

/// Build the `list` query (spec 5.5). Only `?` placeholders are used for user data; filter keys are
/// validated with [`is_valid_filter_key`] and travel as a bound JSON path (`$."key"`).
pub fn build_list_query(
    query: &ListQuery,
    filter: Option<&Map<String, Value>>,
    before: Option<&CheckpointConfig>,
    limit: Option<usize>,
) -> Result<(String, Vec<SqlParam>)> {
    let mut wheres: Vec<String> = Vec::new();
    let mut params: Vec<SqlParam> = Vec::new();
    if let Some(t) = &query.thread_id {
        wheres.push("thread_id = ?".into());
        params.push(SqlParam::Text(t.clone()));
    }
    if let Some(ns) = &query.checkpoint_ns {
        wheres.push("checkpoint_ns = ?".into());
        params.push(SqlParam::Text(ns.clone()));
    }
    if let Some(id) = &query.checkpoint_id {
        wheres.push("checkpoint_id = ?".into());
        params.push(SqlParam::Text(id.clone()));
    }
    if let Some(f) = filter {
        for (k, v) in f {
            if !is_valid_filter_key(k) {
                return Err(NexuraError::Validation(format!(
                    "Invalid filter key: '{k}'. Filter keys must contain only alphanumeric characters, underscores, dots, and hyphens."
                )));
            }
            let (op, p) = metadata_param(v);
            wheres.push(format!("json_extract(CAST(metadata AS TEXT), ?) {op}"));
            params.push(SqlParam::Text(format!("$.\"{k}\"")));
            params.push(p);
        }
    }
    if let Some(id) = before.and_then(|b| b.checkpoint_id.as_ref()) {
        wheres.push("checkpoint_id < ?".into());
        params.push(SqlParam::Text(id.clone()));
    }
    let mut sql = String::from("SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints");
    if !wheres.is_empty() {
        sql.push_str(" WHERE ");
        sql.push_str(&wheres.join(" AND "));
    }
    sql.push_str(" ORDER BY checkpoint_id DESC");
    if let Some(l) = limit {
        sql.push_str(" LIMIT ?");
        params.push(SqlParam::Int(i64::try_from(l).unwrap_or(i64::MAX)));
    }
    Ok((sql, params))
}

/// [`CheckpointSaver`] backed by SQLite (WAL journal, whole checkpoint stored as one blob).
pub struct SqliteSaver {
    pool: SqlitePool,
    serde: Arc<dyn Serde>,
}

impl SqliteSaver {
    /// Open (creating when missing) a database file and run [`SqliteSaver::setup`].
    pub async fn from_path(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let opts = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .synchronous(SqliteSynchronous::Normal)
            .busy_timeout(Duration::from_secs(10));
        let pool = SqlitePoolOptions::new().max_connections(4).connect_with(opts).await.map_err(storage_err)?;
        let s = Self::from_pool(pool);
        s.setup().await?;
        Ok(s)
    }

    /// A private in-memory database (one never-expiring connection) with the schema created.
    pub async fn in_memory() -> Result<Self> {
        let pool = Self::memory_pool().await?;
        let s = Self::from_pool(pool);
        s.setup().await?;
        Ok(s)
    }

    pub(crate) async fn memory_pool() -> Result<SqlitePool> {
        let opts = SqliteConnectOptions::from_str("sqlite::memory:").map_err(storage_err)?;
        SqlitePoolOptions::new()
            .max_connections(1)
            .min_connections(1)
            .idle_timeout(None)
            .max_lifetime(None)
            .connect_with(opts)
            .await
            .map_err(storage_err)
    }

    /// Wrap an existing pool (call [`SqliteSaver::setup`] before use). An in-memory pool must have
    /// exactly one connection.
    pub fn from_pool(pool: SqlitePool) -> Self {
        SqliteSaver { pool, serde: Arc::new(JsonSerde) }
    }

    /// Use a custom serializer.
    pub fn with_serde(mut self, serde: Arc<dyn Serde>) -> Self {
        self.serde = serde;
        self
    }

    /// The underlying pool (e.g. to share it with a [`crate::SqliteStore`]).
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    /// Create the tables (idempotent), enable WAL and migrate old databases that lack
    /// `writes.task_path`.
    pub async fn setup(&self) -> Result<()> {
        sqlx::query("PRAGMA journal_mode=WAL").execute(&self.pool).await.map_err(storage_err)?;
        for stmt in SETUP_STATEMENTS {
            sqlx::query(stmt).execute(&self.pool).await.map_err(storage_err)?;
        }
        let cols = sqlx::query("SELECT name FROM pragma_table_info('writes')").fetch_all(&self.pool).await.map_err(storage_err)?;
        let has_task_path = cols.iter().any(|r| r.get::<String, _>("name") == "task_path");
        if !has_task_path {
            sqlx::query("ALTER TABLE writes ADD COLUMN task_path TEXT NOT NULL DEFAULT ''").execute(&self.pool).await.map_err(storage_err)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tuple(&self, thread: &str, ns: &str, id: &str, parent: Option<String>, ty: Option<String>, blob: Option<Vec<u8>>, meta: Option<Vec<u8>>) -> Result<(CheckpointTuple, ())> {
        let v = self.serde.loads_typed(ty.as_deref().unwrap_or("json"), &blob.unwrap_or_default())?;
        let checkpoint: Checkpoint = serde_json::from_value(v).map_err(|e| NexuraError::Serialization(e.to_string()))?;
        let metadata: CheckpointMetadata = match meta {
            Some(m) if !m.is_empty() => serde_json::from_slice(&m).map_err(|e| NexuraError::Serialization(e.to_string()))?,
            _ => CheckpointMetadata::default(),
        };
        let cfg = |i: &str| CheckpointConfig { thread_id: thread.into(), checkpoint_ns: ns.into(), checkpoint_id: Some(i.into()) };
        Ok((
            CheckpointTuple { config: cfg(id), checkpoint, metadata, parent_config: parent.as_deref().map(cfg), pending_writes: Vec::new() },
            (),
        ))
    }

    async fn load_writes(&self, thread: &str, ns: &str, id: &str) -> Result<Vec<PendingWrite>> {
        let rows = sqlx::query("SELECT task_id, channel, type, value, task_path, idx FROM writes WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?")
            .bind(thread)
            .bind(ns)
            .bind(id)
            .fetch_all(&self.pool)
            .await
            .map_err(storage_err)?;
        let mut out: Vec<((String, String, i64), PendingWrite)> = Vec::with_capacity(rows.len());
        for r in rows {
            let task_id: String = r.get("task_id");
            let channel: String = r.get("channel");
            let ty: Option<String> = r.get("type");
            let blob: Option<Vec<u8>> = r.get("value");
            let task_path: String = r.get("task_path");
            let idx: i64 = r.get("idx");
            let value = self.serde.loads_typed(ty.as_deref().unwrap_or("json"), &blob.unwrap_or_default())?;
            out.push((writes_sort_key(&task_path, &task_id, idx), (task_id, channel, value)));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out.into_iter().map(|x| x.1).collect())
    }
}

#[async_trait]
impl CheckpointSaver for SqliteSaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        let row = match &config.checkpoint_id {
            Some(id) => sqlx::query(
                "SELECT thread_id, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?",
            )
            .bind(&config.thread_id)
            .bind(&config.checkpoint_ns)
            .bind(id)
            .fetch_optional(&self.pool)
            .await,
            None => sqlx::query(
                "SELECT thread_id, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? ORDER BY checkpoint_id DESC LIMIT 1",
            )
            .bind(&config.thread_id)
            .bind(&config.checkpoint_ns)
            .fetch_optional(&self.pool)
            .await,
        }
        .map_err(storage_err)?;
        let Some(r) = row else { return Ok(None) };
        let id: String = r.get("checkpoint_id");
        let (mut t, ()) = self.decode_tuple(&config.thread_id, &config.checkpoint_ns, &id, r.get("parent_checkpoint_id"), r.get("type"), r.get("checkpoint"), r.get("metadata"))?;
        t.pending_writes = self.load_writes(&config.thread_id, &config.checkpoint_ns, &id).await?;
        Ok(Some(t))
    }

    async fn list(
        &self,
        query: &ListQuery,
        filter: Option<&Map<String, Value>>,
        before: Option<&CheckpointConfig>,
        limit: Option<usize>,
    ) -> Result<Vec<CheckpointTuple>> {
        let (sql, params) = build_list_query(query, filter, before, limit)?;
        let mut q = sqlx::query(&sql);
        for p in &params {
            q = match p {
                SqlParam::Text(s) => q.bind(s.as_str()),
                SqlParam::Int(i) => q.bind(*i),
                SqlParam::Real(f) => q.bind(*f),
                SqlParam::Null => q.bind(Option::<String>::None),
            };
        }
        let rows = q.fetch_all(&self.pool).await.map_err(storage_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let thread: String = r.get("thread_id");
            let ns: String = r.get("checkpoint_ns");
            let id: String = r.get("checkpoint_id");
            let (mut t, ()) = self.decode_tuple(&thread, &ns, &id, r.get("parent_checkpoint_id"), r.get("type"), r.get("checkpoint"), r.get("metadata"))?;
            t.pending_writes = self.load_writes(&thread, &ns, &id).await?;
            out.push(t);
        }
        Ok(out)
    }

    async fn put(&self, config: &CheckpointConfig, checkpoint: &Checkpoint, metadata: &CheckpointMetadata, _new_versions: &ChannelVersions) -> Result<CheckpointConfig> {
        let cp = serde_json::to_value(checkpoint).map_err(|e| NexuraError::Serialization(e.to_string()))?;
        let (ty, blob) = self.serde.dumps_typed(&cp)?;
        let meta = serde_json::to_vec(&metadata.to_value()).map_err(|e| NexuraError::Serialization(e.to_string()))?;
        sqlx::query(PUT_SQL)
            .bind(&config.thread_id)
            .bind(&config.checkpoint_ns)
            .bind(&checkpoint.id)
            .bind(config.checkpoint_id.as_deref())
            .bind(ty)
            .bind(blob)
            .bind(meta)
            .execute(&self.pool)
            .await
            .map_err(storage_err)?;
        Ok(CheckpointConfig { thread_id: config.thread_id.clone(), checkpoint_ns: config.checkpoint_ns.clone(), checkpoint_id: Some(checkpoint.id.clone()) })
    }

    async fn put_writes(&self, config: &CheckpointConfig, writes: &[(String, Value)], task_id: &str, task_path: &str) -> Result<()> {
        let id = config.checkpoint_id.as_deref().ok_or_else(|| NexuraError::Storage("put_writes requires config.checkpoint_id".into()))?;
        let verb = if all_special(writes) { "INSERT OR REPLACE" } else { "INSERT OR IGNORE" };
        let sql = format!("{verb} INTO writes {WRITES_COLS}");
        let mut dumped = Vec::with_capacity(writes.len());
        for (i, (c, v)) in writes.iter().enumerate() {
            dumped.push((write_idx(c, i), c, self.serde.dumps_typed(v)?));
        }
        let mut tx = self.pool.begin().await.map_err(storage_err)?;
        for (idx, channel, (ty, blob)) in dumped {
            sqlx::query(&sql)
                .bind(&config.thread_id)
                .bind(&config.checkpoint_ns)
                .bind(id)
                .bind(task_id)
                .bind(task_path)
                .bind(idx)
                .bind(channel.as_str())
                .bind(ty)
                .bind(blob)
                .execute(&mut *tx)
                .await
                .map_err(storage_err)?;
        }
        tx.commit().await.map_err(storage_err)
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        let mut tx = self.pool.begin().await.map_err(storage_err)?;
        sqlx::query("DELETE FROM checkpoints WHERE thread_id = ?").bind(thread_id).execute(&mut *tx).await.map_err(storage_err)?;
        sqlx::query("DELETE FROM writes WHERE thread_id = ?").bind(thread_id).execute(&mut *tx).await.map_err(storage_err)?;
        tx.commit().await.map_err(storage_err)
    }

    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        if run_ids.is_empty() {
            return Ok(());
        }
        let ids_json = serde_json::to_string(run_ids).map_err(|e| NexuraError::Serialization(e.to_string()))?;
        let mut tx = self.pool.begin().await.map_err(storage_err)?;
        let victims = sqlx::query(
            "SELECT thread_id, checkpoint_ns, checkpoint_id FROM checkpoints WHERE json_extract(CAST(metadata AS TEXT), '$.run_id') IN (SELECT value FROM json_each(?))",
        )
        .bind(&ids_json)
        .fetch_all(&mut *tx)
        .await
        .map_err(storage_err)?;
        let victims: Vec<(String, String, String)> = victims.iter().map(|r| (r.get("thread_id"), r.get("checkpoint_ns"), r.get("checkpoint_id"))).collect();
        for (t, ns, id) in &victims {
            sqlx::query("DELETE FROM writes WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?").bind(t).bind(ns).bind(id).execute(&mut *tx).await.map_err(storage_err)?;
            sqlx::query("DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?").bind(t).bind(ns).bind(id).execute(&mut *tx).await.map_err(storage_err)?;
        }
        for (t, ns, id) in &victims {
            sqlx::query("UPDATE checkpoints SET parent_checkpoint_id = NULL WHERE thread_id = ? AND checkpoint_ns = ? AND parent_checkpoint_id = ?")
                .bind(t)
                .bind(ns)
                .bind(id)
                .execute(&mut *tx)
                .await
                .map_err(storage_err)?;
        }
        tx.commit().await.map_err(storage_err)
    }

    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        if source_thread_id == target_thread_id {
            return Ok(());
        }
        let mut tx = self.pool.begin().await.map_err(storage_err)?;
        sqlx::query(
            "INSERT OR REPLACE INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata) SELECT ?, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ?",
        )
        .bind(target_thread_id)
        .bind(source_thread_id)
        .execute(&mut *tx)
        .await
        .map_err(storage_err)?;
        sqlx::query(
            "INSERT OR IGNORE INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value) SELECT ?, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value FROM writes WHERE thread_id = ?",
        )
        .bind(target_thread_id)
        .bind(source_thread_id)
        .execute(&mut *tx)
        .await
        .map_err(storage_err)?;
        tx.commit().await.map_err(storage_err)
    }

    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        for thread in thread_ids {
            if strategy == PruneStrategy::Delete {
                self.delete_thread(thread).await?;
                continue;
            }
            let mut tx = self.pool.begin().await.map_err(storage_err)?;
            let rows = sqlx::query("SELECT checkpoint_ns, MAX(checkpoint_id) AS head FROM checkpoints WHERE thread_id = ? GROUP BY checkpoint_ns")
                .bind(thread)
                .fetch_all(&mut *tx)
                .await
                .map_err(storage_err)?;
            let mut heads: Vec<PruneHead> = Vec::with_capacity(rows.len());
            for r in &rows {
                let ns: String = r.get("checkpoint_ns");
                let head_id: String = r.get("head");
                let meta: Option<Vec<u8>> = sqlx::query("SELECT metadata FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?")
                    .bind(thread)
                    .bind(&ns)
                    .bind(&head_id)
                    .fetch_one(&mut *tx)
                    .await
                    .map_err(storage_err)?
                    .get("metadata");
                let root_id = meta
                    .and_then(|m| serde_json::from_slice::<Value>(&m).ok())
                    .and_then(|v| v.get("parents").and_then(|p| p.get("")).and_then(Value::as_str).map(str::to_string));
                heads.push(PruneHead { ns, head_id, root_id });
            }
            let mut saved_roots = BTreeSet::new();
            for root in heads.iter().filter_map(|h| h.root_id.as_ref()) {
                let found = sqlx::query("SELECT 1 FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = '' AND checkpoint_id = ?")
                    .bind(thread)
                    .bind(root)
                    .fetch_optional(&mut *tx)
                    .await
                    .map_err(storage_err)?;
                if found.is_some() {
                    saved_roots.insert(root.clone());
                }
            }
            let dropped = dropped_subgraph_call_namespaces(&heads, &saved_roots);
            for h in &heads {
                if dropped.contains(&h.ns) {
                    sqlx::query("DELETE FROM writes WHERE thread_id = ? AND checkpoint_ns = ?").bind(thread).bind(&h.ns).execute(&mut *tx).await.map_err(storage_err)?;
                    sqlx::query("DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ?").bind(thread).bind(&h.ns).execute(&mut *tx).await.map_err(storage_err)?;
                    continue;
                }
                sqlx::query("DELETE FROM writes WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id <> ?").bind(thread).bind(&h.ns).bind(&h.head_id).execute(&mut *tx).await.map_err(storage_err)?;
                sqlx::query("DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id <> ?").bind(thread).bind(&h.ns).bind(&h.head_id).execute(&mut *tx).await.map_err(storage_err)?;
                sqlx::query("UPDATE checkpoints SET parent_checkpoint_id = NULL WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?")
                    .bind(thread)
                    .bind(&h.ns)
                    .bind(&h.head_id)
                    .execute(&mut *tx)
                    .await
                    .map_err(storage_err)?;
            }
            tx.commit().await.map_err(storage_err)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn list_query_shapes() {
        let q = ListQuery::thread("t").with_ns("");
        let (sql, p) = build_list_query(&q, None, None, None).unwrap();
        assert_eq!(
            sql,
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = ? AND checkpoint_ns = ? ORDER BY checkpoint_id DESC"
        );
        assert_eq!(p, vec![SqlParam::Text("t".into()), SqlParam::Text("".into())]);
        let (sql, _) = build_list_query(&ListQuery::default(), None, None, Some(3)).unwrap();
        assert!(!sql.contains("WHERE") && sql.ends_with("ORDER BY checkpoint_id DESC LIMIT ?"));
    }

    #[test]
    fn filter_before_limit_are_bound_not_interpolated() {
        let f = json!({"source": "loop", "step": 2, "none": null, "ok": true, "my-key.x": 1.5}).as_object().cloned().unwrap();
        let before = CheckpointConfig::new("t").with_id("abc");
        let (sql, p) = build_list_query(&ListQuery::thread("t"), Some(&f), Some(&before), Some(5)).unwrap();
        assert!(!sql.contains("loop") && !sql.contains("my-key") && !sql.contains("abc"));
        assert!(sql.contains("json_extract(CAST(metadata AS TEXT), ?) = ?"));
        assert!(sql.contains("json_extract(CAST(metadata AS TEXT), ?) IS ?"));
        assert!(sql.contains("checkpoint_id < ?"));
        assert!(p.contains(&SqlParam::Text("$.\"my-key.x\"".into())));
        assert!(p.contains(&SqlParam::Null) && p.contains(&SqlParam::Real(1.5)) && p.contains(&SqlParam::Int(1)));
        assert_eq!(p.last(), Some(&SqlParam::Int(5)));
    }

    #[test]
    fn invalid_filter_keys_are_rejected() {
        for bad in ["a'; DROP TABLE checkpoints;--", "a b", "", "x\"y"] {
            let f = json!({ bad: 1 }).as_object().cloned().unwrap();
            assert!(build_list_query(&ListQuery::default(), Some(&f), None, None).is_err(), "{bad}");
        }
    }

    #[tokio::test]
    async fn setup_is_idempotent_and_migrates_task_path() {
        let pool = SqliteSaver::memory_pool().await.unwrap();
        sqlx::query("CREATE TABLE writes (thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '', checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL, idx INTEGER NOT NULL, channel TEXT NOT NULL, type TEXT, value BLOB, PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx))")
            .execute(&pool)
            .await
            .unwrap();
        let s = SqliteSaver::from_pool(pool);
        s.setup().await.unwrap();
        s.setup().await.unwrap();
        let cols = sqlx::query("SELECT name FROM pragma_table_info('writes')").fetch_all(s.pool()).await.unwrap();
        assert!(cols.iter().any(|r| r.get::<String, _>("name") == "task_path"));
    }

    #[tokio::test]
    async fn file_database_persists_across_savers_and_uses_wal() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cp.db");
        let cp = Checkpoint::empty();
        {
            let s = SqliteSaver::from_path(&path).await.unwrap();
            let mode: String = sqlx::query("PRAGMA journal_mode").fetch_one(s.pool()).await.unwrap().get(0);
            assert_eq!(mode.to_lowercase(), "wal");
            s.put(&CheckpointConfig::new("t"), &cp, &CheckpointMetadata::default(), &ChannelVersions::new()).await.unwrap();
        }
        let s2 = SqliteSaver::from_path(&path).await.unwrap();
        let t = s2.get_tuple(&CheckpointConfig::new("t")).await.unwrap().unwrap();
        assert_eq!(t.checkpoint.id, cp.id);
    }
}
