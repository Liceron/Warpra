use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::{NexuraError, Result};
use warpra::checkpoint::{
    all_special, dropped_subgraph_call_namespaces, is_valid_filter_key, write_idx, writes_sort_key, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, JsonSerde, ListQuery, PendingWrite, PruneHead, PruneStrategy, Serde,
};
use warpra::types::ChannelVersions;
use serde_json::{Map, Value};
use sqlx::postgres::PgPoolOptions;
use sqlx::{PgPool, Row};

use crate::{bind_params, storage_err};

/// Schema migrations; the position in the list is the version number (spec 5.6). Version 0
/// creates `checkpoint_migrations`; indexes use `CONCURRENTLY` and therefore run outside a transaction.
pub const MIGRATIONS: [&str; 10] = [
    "CREATE TABLE IF NOT EXISTS checkpoint_migrations ( v INTEGER PRIMARY KEY )",
    "CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
)",
    "CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    version TEXT NOT NULL,
    type TEXT NOT NULL,
    blob BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
)",
    "CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    blob BYTEA NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
)",
    "ALTER TABLE checkpoint_blobs ALTER COLUMN blob DROP NOT NULL",
    "SELECT 1",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id)",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id)",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id)",
    "ALTER TABLE checkpoint_writes ADD COLUMN IF NOT EXISTS task_path TEXT NOT NULL DEFAULT ''",
];

/// Insert of one channel blob; blobs are immutable per `(channel, version)`.
pub const PUT_BLOB_SQL: &str = "INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, type, blob) VALUES ($1, $2, $3, $4, $5, $6) ON CONFLICT (thread_id, checkpoint_ns, channel, version) DO NOTHING";

/// Upsert of the checkpoint row.
pub const PUT_CHECKPOINT_SQL: &str = "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata) VALUES ($1, $2, $3, $4, $5, $6) ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET checkpoint = EXCLUDED.checkpoint, metadata = EXCLUDED.metadata";

/// Delete the writes of the checkpoints `(thread[i], ns[i], id[i])` passed as three `text[]` parameters.
const DELETE_WRITES_OF_SQL: &str = "DELETE FROM checkpoint_writes w USING unnest($1::text[], $2::text[], $3::text[]) AS v(t, n, i) WHERE w.thread_id = v.t AND w.checkpoint_ns = v.n AND w.checkpoint_id = v.i";
/// Delete the checkpoints `(thread[i], ns[i], id[i])`.
const DELETE_CHECKPOINTS_OF_SQL: &str = "DELETE FROM checkpoints c USING unnest($1::text[], $2::text[], $3::text[]) AS v(t, n, i) WHERE c.thread_id = v.t AND c.checkpoint_ns = v.n AND c.checkpoint_id = v.i";
/// Clear the parent link of checkpoints whose parent is one of `(thread[i], ns[i], id[i])`.
const UNLINK_CHILDREN_SQL: &str = "UPDATE checkpoints c SET parent_checkpoint_id = NULL FROM unnest($1::text[], $2::text[], $3::text[]) AS v(t, n, i) WHERE c.thread_id = v.t AND c.checkpoint_ns = v.n AND c.parent_checkpoint_id = v.i";
/// Delete blobs of the `(thread[i], ns[i])` pairs that no remaining checkpoint references by `(channel, version)`.
const GC_BLOBS_SQL: &str = "DELETE FROM checkpoint_blobs b USING (SELECT DISTINCT t, n FROM unnest($1::text[], $2::text[]) AS u(t, n)) v WHERE b.thread_id = v.t AND b.checkpoint_ns = v.n AND NOT EXISTS (SELECT 1 FROM checkpoints c WHERE c.thread_id = b.thread_id AND c.checkpoint_ns = b.checkpoint_ns AND c.checkpoint -> 'channel_versions' ->> b.channel = b.version)";
/// `copy_thread` statements, each taking `$1` = source and `$2` = target thread.
const COPY_THREAD_SQL: [&str; 3] = [
    "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata) SELECT $2::text, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata FROM checkpoints WHERE thread_id = $1 ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE SET parent_checkpoint_id = EXCLUDED.parent_checkpoint_id, type = EXCLUDED.type, checkpoint = EXCLUDED.checkpoint, metadata = EXCLUDED.metadata",
    "INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, version, type, blob) SELECT $2::text, checkpoint_ns, channel, version, type, blob FROM checkpoint_blobs WHERE thread_id = $1 ON CONFLICT (thread_id, checkpoint_ns, channel, version) DO NOTHING",
    "INSERT INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, blob) SELECT $2::text, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, blob FROM checkpoint_writes WHERE thread_id = $1 ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx) DO NOTHING",
];

const SELECT_BASE: &str = "SELECT thread_id, checkpoint, checkpoint_ns, checkpoint_id, parent_checkpoint_id, metadata FROM checkpoints";

/// A bound query parameter.
#[derive(Debug, Clone, PartialEq)]
pub enum PgParam {
    /// `text`.
    Text(String),
    /// `int8`.
    Int(i64),
    /// `jsonb`.
    Json(Value),
    /// `text[]`.
    TextArray(Vec<String>),
    /// `timestamptz`.
    Time(chrono::DateTime<chrono::Utc>),
    /// SQL NULL (typed as text).
    Null,
}

/// SQL + parameters of `get_tuple`: exact id, or the newest checkpoint of `(thread, ns)`.
pub fn build_get_query(config: &CheckpointConfig) -> (String, Vec<PgParam>) {
    let mut params = vec![PgParam::Text(config.thread_id.clone()), PgParam::Text(config.checkpoint_ns.clone())];
    let sql = match &config.checkpoint_id {
        Some(id) => {
            params.push(PgParam::Text(id.clone()));
            format!("{SELECT_BASE} WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3")
        }
        None => format!("{SELECT_BASE} WHERE thread_id = $1 AND checkpoint_ns = $2 ORDER BY checkpoint_id DESC LIMIT 1"),
    };
    (sql, params)
}

/// SQL + parameters of `list`. The metadata filter is JSONB containment (`metadata @> $n`), the
/// keys are validated with [`is_valid_filter_key`], and every value is a bound parameter.
pub fn build_list_query(query: &ListQuery, filter: Option<&Map<String, Value>>, before: Option<&CheckpointConfig>, limit: Option<usize>) -> Result<(String, Vec<PgParam>)> {
    let mut wheres: Vec<String> = Vec::new();
    let mut params: Vec<PgParam> = Vec::new();
    let push = |wheres: &mut Vec<String>, params: &mut Vec<PgParam>, tmpl: &str, p: PgParam| {
        params.push(p);
        wheres.push(tmpl.replace('?', &format!("${}", params.len())));
    };
    if let Some(t) = &query.thread_id {
        push(&mut wheres, &mut params, "thread_id = ?", PgParam::Text(t.clone()));
    }
    if let Some(ns) = &query.checkpoint_ns {
        push(&mut wheres, &mut params, "checkpoint_ns = ?", PgParam::Text(ns.clone()));
    }
    if let Some(id) = &query.checkpoint_id {
        push(&mut wheres, &mut params, "checkpoint_id = ?", PgParam::Text(id.clone()));
    }
    if let Some(f) = filter.filter(|f| !f.is_empty()) {
        if let Some(bad) = f.keys().find(|k| !is_valid_filter_key(k)) {
            return Err(NexuraError::Validation(format!(
                "Invalid filter key: '{bad}'. Filter keys must contain only alphanumeric characters, underscores, dots, and hyphens."
            )));
        }
        push(&mut wheres, &mut params, "metadata @> ?::jsonb", PgParam::Json(Value::Object(f.clone())));
    }
    if let Some(id) = before.and_then(|b| b.checkpoint_id.as_ref()) {
        push(&mut wheres, &mut params, "checkpoint_id < ?", PgParam::Text(id.clone()));
    }
    let mut sql = SELECT_BASE.to_string();
    if !wheres.is_empty() {
        sql.push_str(" WHERE ");
        sql.push_str(&wheres.join(" AND "));
    }
    sql.push_str(" ORDER BY checkpoint_id DESC");
    if let Some(l) = limit {
        params.push(PgParam::Int(i64::try_from(l).unwrap_or(i64::MAX)));
        sql.push_str(&format!(" LIMIT ${}", params.len()));
    }
    Ok((sql, params))
}

/// `put_writes` insert: upsert when every write is on a special channel, else insert-or-ignore.
pub fn build_put_writes_sql(special: bool) -> String {
    let base = "INSERT INTO checkpoint_writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, blob) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)";
    if special {
        format!("{base} DO UPDATE SET channel = EXCLUDED.channel, type = EXCLUDED.type, blob = EXCLUDED.blob")
    } else {
        format!("{base} DO NOTHING")
    }
}

/// A row of `checkpoint_blobs`.
#[derive(Debug, Clone, PartialEq)]
pub struct BlobRow {
    /// Channel name.
    pub channel: String,
    /// Channel version the blob belongs to.
    pub version: String,
    /// Serializer type tag.
    pub type_: String,
    /// Serialized value.
    pub blob: Vec<u8>,
}

fn is_inline(v: &Value) -> bool {
    matches!(v, Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_))
}

/// Split a checkpoint for storage: the JSONB keeps scalar channel values inline; every other value
/// is removed and returned as a blob row, but only for channels listed in `new_versions` (older
/// versions already have their blob).
pub fn split_checkpoint(cp: &Checkpoint, new_versions: &ChannelVersions, serde: &dyn Serde) -> Result<(Value, Vec<BlobRow>)> {
    let mut inline: BTreeMap<String, Value> = BTreeMap::new();
    let mut blobs = Vec::new();
    for (ch, v) in &cp.channel_values {
        if is_inline(v) {
            inline.insert(ch.clone(), v.clone());
        } else if let Some(ver) = new_versions.get(ch) {
            let (type_, blob) = serde.dumps_typed(v)?;
            blobs.push(BlobRow { channel: ch.clone(), version: ver.0.clone(), type_, blob });
        }
    }
    let mut stripped = cp.clone();
    stripped.channel_values = inline;
    let json = serde_json::to_value(&stripped).map_err(|e| NexuraError::Serialization(e.to_string()))?;
    Ok((json, blobs))
}

/// Rebuild a checkpoint from its JSONB and the blobs `(channel, type, bytes)` joined by
/// `(channel, version)`. Blobs of type `empty` are skipped; blobs win over inline values.
pub fn merge_checkpoint(json: Value, blobs: &[(String, String, Vec<u8>)], serde: &dyn Serde) -> Result<Checkpoint> {
    let mut cp: Checkpoint = serde_json::from_value(json).map_err(|e| NexuraError::Serialization(e.to_string()))?;
    for (channel, type_, bytes) in blobs {
        if type_ == "empty" {
            continue;
        }
        cp.channel_values.insert(channel.clone(), serde.loads_typed(type_, bytes)?);
    }
    Ok(cp)
}

/// Make metadata safe for JSONB: strip NUL characters from strings and drop the legacy `writes` key.
pub fn sanitize_metadata(v: Value) -> Value {
    match v {
        Value::String(s) => Value::String(s.replace('\0', "")),
        Value::Array(a) => Value::Array(a.into_iter().map(sanitize_metadata).collect()),
        Value::Object(m) => Value::Object(m.into_iter().filter(|(k, _)| k != "writes").map(|(k, v)| (k.replace('\0', ""), sanitize_metadata(v))).collect()),
        other => other,
    }
}

/// [`CheckpointSaver`] backed by PostgreSQL: scalar values inline in `checkpoints.checkpoint`
/// (JSONB), other channel values as one blob per `(channel, version)` in `checkpoint_blobs`.
pub struct PostgresSaver {
    pool: PgPool,
    serde: Arc<dyn Serde>,
}

impl PostgresSaver {
    /// Connect with a URL (the URL is never included in errors) and wrap the pool.
    /// Call [`PostgresSaver::setup`] once before use.
    pub async fn connect(url: &str) -> Result<Self> {
        let pool = PgPoolOptions::new().max_connections(5).connect(url).await.map_err(|e| NexuraError::Storage(format!("postgres connection failed: {e}")))?;
        Ok(Self::from_pool(pool))
    }

    /// Wrap an existing pool.
    pub fn from_pool(pool: PgPool) -> Self {
        PostgresSaver { pool, serde: Arc::new(JsonSerde) }
    }

    /// Use a custom serializer.
    pub fn with_serde(mut self, serde: Arc<dyn Serde>) -> Self {
        self.serde = serde;
        self
    }

    /// The underlying pool.
    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// Apply pending migrations (idempotent). Runs on one connection, outside any transaction.
    pub async fn setup(&self) -> Result<()> {
        let mut conn = self.pool.acquire().await.map_err(storage_err)?;
        sqlx::query(MIGRATIONS[0]).execute(&mut *conn).await.map_err(storage_err)?;
        let last: Option<i32> = sqlx::query("SELECT v FROM checkpoint_migrations ORDER BY v DESC LIMIT 1").fetch_optional(&mut *conn).await.map_err(storage_err)?.map(|r| r.get::<i32, _>("v"));
        let start = last.map_or(0, |v| v as usize + 1);
        for (v, sql) in MIGRATIONS.iter().enumerate().skip(start) {
            sqlx::query(sql).execute(&mut *conn).await.map_err(storage_err)?;
            sqlx::query("INSERT INTO checkpoint_migrations (v) VALUES ($1) ON CONFLICT DO NOTHING").bind(v as i32).execute(&mut *conn).await.map_err(storage_err)?;
        }
        Ok(())
    }

    async fn build_tuple(&self, row: &sqlx::postgres::PgRow) -> Result<CheckpointTuple> {
        let thread: String = row.get("thread_id");
        let ns: String = row.get("checkpoint_ns");
        let id: String = row.get("checkpoint_id");
        let parent: Option<String> = row.get("parent_checkpoint_id");
        let cp_json: Value = row.get("checkpoint");
        let meta_json: Value = row.get("metadata");
        let versions: Vec<(String, String)> = cp_json
            .get("channel_versions")
            .and_then(Value::as_object)
            .map(|m| m.iter().filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect())
            .unwrap_or_default();
        let blobs = if versions.is_empty() {
            Vec::new()
        } else {
            let (chs, vers): (Vec<String>, Vec<String>) = versions.into_iter().unzip();
            sqlx::query(
                "SELECT bl.channel, bl.type, bl.blob FROM checkpoint_blobs bl INNER JOIN unnest($3::text[], $4::text[]) AS cv(channel, version) ON bl.channel = cv.channel AND bl.version = cv.version WHERE bl.thread_id = $1 AND bl.checkpoint_ns = $2",
            )
            .bind(&thread)
            .bind(&ns)
            .bind(chs.as_slice())
            .bind(vers.as_slice())
            .fetch_all(&self.pool)
            .await
            .map_err(storage_err)?
            .into_iter()
            .map(|r| (r.get::<String, _>("channel"), r.get::<String, _>("type"), r.get::<Option<Vec<u8>>, _>("blob").unwrap_or_default()))
            .collect()
        };
        let checkpoint = merge_checkpoint(cp_json, &blobs, self.serde.as_ref())?;
        let metadata: CheckpointMetadata = serde_json::from_value(meta_json).map_err(|e| NexuraError::Serialization(e.to_string()))?;
        let wrows = sqlx::query("SELECT task_id, channel, type, blob, task_path, idx FROM checkpoint_writes WHERE thread_id = $1 AND checkpoint_ns = $2 AND checkpoint_id = $3")
            .bind(&thread)
            .bind(&ns)
            .bind(&id)
            .fetch_all(&self.pool)
            .await
            .map_err(storage_err)?;
        let mut writes: Vec<((String, String, i64), PendingWrite)> = Vec::with_capacity(wrows.len());
        for r in wrows {
            let task_id: String = r.get("task_id");
            let channel: String = r.get("channel");
            let ty: Option<String> = r.get("type");
            let blob: Vec<u8> = r.get("blob");
            let path: String = r.get("task_path");
            let idx: i32 = r.get("idx");
            let value = self.serde.loads_typed(ty.as_deref().unwrap_or("json"), &blob)?;
            writes.push((writes_sort_key(&path, &task_id, i64::from(idx)), (task_id, channel, value)));
        }
        writes.sort_by(|a, b| a.0.cmp(&b.0));
        let cfg = |i: &str| CheckpointConfig { thread_id: thread.clone(), checkpoint_ns: ns.clone(), checkpoint_id: Some(i.to_string()) };
        Ok(CheckpointTuple { config: cfg(&id), checkpoint, metadata, parent_config: parent.as_deref().map(cfg), pending_writes: writes.into_iter().map(|w| w.1).collect() })
    }
}

#[async_trait]
impl CheckpointSaver for PostgresSaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        let (sql, params) = build_get_query(config);
        let row = bind_params(sqlx::query(&sql), &params).fetch_optional(&self.pool).await.map_err(storage_err)?;
        match row {
            Some(r) => Ok(Some(self.build_tuple(&r).await?)),
            None => Ok(None),
        }
    }

    async fn list(&self, query: &ListQuery, filter: Option<&Map<String, Value>>, before: Option<&CheckpointConfig>, limit: Option<usize>) -> Result<Vec<CheckpointTuple>> {
        let (sql, params) = build_list_query(query, filter, before, limit)?;
        let rows = bind_params(sqlx::query(&sql), &params).fetch_all(&self.pool).await.map_err(storage_err)?;
        let mut out = Vec::with_capacity(rows.len());
        for r in &rows {
            out.push(self.build_tuple(r).await?);
        }
        Ok(out)
    }

    async fn put(&self, config: &CheckpointConfig, checkpoint: &Checkpoint, metadata: &CheckpointMetadata, new_versions: &ChannelVersions) -> Result<CheckpointConfig> {
        let (json, blobs) = split_checkpoint(checkpoint, new_versions, self.serde.as_ref())?;
        let meta = sanitize_metadata(metadata.to_value());
        let mut tx = self.pool.begin().await.map_err(storage_err)?;
        for b in &blobs {
            sqlx::query(PUT_BLOB_SQL)
                .bind(&config.thread_id)
                .bind(&config.checkpoint_ns)
                .bind(&b.channel)
                .bind(&b.version)
                .bind(&b.type_)
                .bind(&b.blob)
                .execute(&mut *tx)
                .await
                .map_err(storage_err)?;
        }
        sqlx::query(PUT_CHECKPOINT_SQL)
            .bind(&config.thread_id)
            .bind(&config.checkpoint_ns)
            .bind(&checkpoint.id)
            .bind(config.checkpoint_id.as_deref())
            .bind(&json)
            .bind(&meta)
            .execute(&mut *tx)
            .await
            .map_err(storage_err)?;
        tx.commit().await.map_err(storage_err)?;
        Ok(CheckpointConfig { thread_id: config.thread_id.clone(), checkpoint_ns: config.checkpoint_ns.clone(), checkpoint_id: Some(checkpoint.id.clone()) })
    }

    async fn put_writes(&self, config: &CheckpointConfig, writes: &[(String, Value)], task_id: &str, task_path: &str) -> Result<()> {
        let id = config.checkpoint_id.as_deref().ok_or_else(|| NexuraError::Storage("put_writes requires config.checkpoint_id".into()))?;
        let sql = build_put_writes_sql(all_special(writes));
        let mut dumped = Vec::with_capacity(writes.len());
        for (i, (c, v)) in writes.iter().enumerate() {
            dumped.push((write_idx(c, i) as i32, c, self.serde.dumps_typed(v)?));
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
        for t in ["checkpoints", "checkpoint_blobs", "checkpoint_writes"] {
            sqlx::query(&format!("DELETE FROM {t} WHERE thread_id = $1")).bind(thread_id).execute(&mut *tx).await.map_err(storage_err)?;
        }
        tx.commit().await.map_err(storage_err)
    }

    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        if run_ids.is_empty() {
            return Ok(());
        }
        let mut tx = self.pool.begin().await.map_err(storage_err)?;
        let rows = sqlx::query("SELECT thread_id, checkpoint_ns, checkpoint_id FROM checkpoints WHERE metadata->>'run_id' = ANY($1)").bind(run_ids).fetch_all(&mut *tx).await.map_err(storage_err)?;
        if rows.is_empty() {
            return tx.commit().await.map_err(storage_err);
        }
        let threads: Vec<String> = rows.iter().map(|r| r.get("thread_id")).collect();
        let namespaces: Vec<String> = rows.iter().map(|r| r.get("checkpoint_ns")).collect();
        let ids: Vec<String> = rows.iter().map(|r| r.get("checkpoint_id")).collect();
        sqlx::query(DELETE_WRITES_OF_SQL).bind(&threads).bind(&namespaces).bind(&ids).execute(&mut *tx).await.map_err(storage_err)?;
        sqlx::query(DELETE_CHECKPOINTS_OF_SQL).bind(&threads).bind(&namespaces).bind(&ids).execute(&mut *tx).await.map_err(storage_err)?;
        sqlx::query(UNLINK_CHILDREN_SQL).bind(&threads).bind(&namespaces).bind(&ids).execute(&mut *tx).await.map_err(storage_err)?;
        sqlx::query(GC_BLOBS_SQL).bind(&threads).bind(&namespaces).execute(&mut *tx).await.map_err(storage_err)?;
        tx.commit().await.map_err(storage_err)
    }

    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        if source_thread_id == target_thread_id {
            return Ok(());
        }
        let mut tx = self.pool.begin().await.map_err(storage_err)?;
        for sql in COPY_THREAD_SQL {
            sqlx::query(sql).bind(source_thread_id).bind(target_thread_id).execute(&mut *tx).await.map_err(storage_err)?;
        }
        tx.commit().await.map_err(storage_err)
    }

    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        if thread_ids.is_empty() {
            return Ok(());
        }
        if strategy == PruneStrategy::Delete {
            let mut tx = self.pool.begin().await.map_err(storage_err)?;
            for t in ["checkpoints", "checkpoint_blobs", "checkpoint_writes"] {
                sqlx::query(&format!("DELETE FROM {t} WHERE thread_id = ANY($1)")).bind(thread_ids).execute(&mut *tx).await.map_err(storage_err)?;
            }
            return tx.commit().await.map_err(storage_err);
        }
        for thread in thread_ids {
            // one snapshot per thread: a run appending meanwhile is neither seen nor deleted
            let mut tx = self.pool.begin().await.map_err(storage_err)?;
            sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ").execute(&mut *tx).await.map_err(storage_err)?;
            let rows = sqlx::query(
                "SELECT DISTINCT ON (checkpoint_ns) checkpoint_ns, checkpoint_id, metadata->'parents'->>'' AS root FROM checkpoints WHERE thread_id = $1 ORDER BY checkpoint_ns, checkpoint_id DESC",
            )
            .bind(thread)
            .fetch_all(&mut *tx)
            .await
            .map_err(storage_err)?;
            let heads: Vec<PruneHead> =
                rows.iter().map(|r| PruneHead { ns: r.get("checkpoint_ns"), head_id: r.get("checkpoint_id"), root_id: r.get::<Option<String>, _>("root") }).collect();
            let roots: Vec<String> = heads.iter().filter_map(|h| h.root_id.clone()).collect();
            let saved_roots: BTreeSet<String> = if roots.is_empty() {
                BTreeSet::new()
            } else {
                sqlx::query("SELECT checkpoint_id FROM checkpoints WHERE thread_id = $1 AND checkpoint_ns = '' AND checkpoint_id = ANY($2)")
                    .bind(thread)
                    .bind(&roots)
                    .fetch_all(&mut *tx)
                    .await
                    .map_err(storage_err)?
                    .iter()
                    .map(|r| r.get::<String, _>("checkpoint_id"))
                    .collect()
            };
            let dropped = dropped_subgraph_call_namespaces(&heads, &saved_roots);
            if !dropped.is_empty() {
                let dropped_list: Vec<String> = dropped.iter().cloned().collect();
                for t in ["checkpoints", "checkpoint_writes", "checkpoint_blobs"] {
                    sqlx::query(&format!("DELETE FROM {t} WHERE thread_id = $1 AND checkpoint_ns = ANY($2)")).bind(thread).bind(&dropped_list).execute(&mut *tx).await.map_err(storage_err)?;
                }
            }
            let kept: Vec<&PruneHead> = heads.iter().filter(|h| !dropped.contains(&h.ns)).collect();
            let kept_ns: Vec<String> = kept.iter().map(|h| h.ns.clone()).collect();
            let kept_ids: Vec<String> = kept.iter().map(|h| h.head_id.clone()).collect();
            if !kept.is_empty() {
                sqlx::query("DELETE FROM checkpoint_writes w USING unnest($2::text[], $3::text[]) AS h(ns, head) WHERE w.thread_id = $1 AND w.checkpoint_ns = h.ns AND w.checkpoint_id <> h.head")
                    .bind(thread)
                    .bind(&kept_ns)
                    .bind(&kept_ids)
                    .execute(&mut *tx)
                    .await
                    .map_err(storage_err)?;
                sqlx::query("DELETE FROM checkpoints c USING unnest($2::text[], $3::text[]) AS h(ns, head) WHERE c.thread_id = $1 AND c.checkpoint_ns = h.ns AND c.checkpoint_id <> h.head")
                    .bind(thread)
                    .bind(&kept_ns)
                    .bind(&kept_ids)
                    .execute(&mut *tx)
                    .await
                    .map_err(storage_err)?;
                sqlx::query("UPDATE checkpoints c SET parent_checkpoint_id = NULL FROM unnest($2::text[], $3::text[]) AS h(ns, head) WHERE c.thread_id = $1 AND c.checkpoint_ns = h.ns AND c.checkpoint_id = h.head")
                    .bind(thread)
                    .bind(&kept_ns)
                    .bind(&kept_ids)
                    .execute(&mut *tx)
                    .await
                    .map_err(storage_err)?;
                let thread_col = vec![thread.clone(); kept_ns.len()];
                sqlx::query(GC_BLOBS_SQL).bind(&thread_col).bind(&kept_ns).execute(&mut *tx).await.map_err(storage_err)?;
            }
            tx.commit().await.map_err(storage_err)?;
        }
        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use warpra::types::Version;
    use serde_json::json;
    use std::collections::HashMap;

    fn cp() -> (Checkpoint, ChannelVersions) {
        let mut c = Checkpoint::empty();
        let mut nv = ChannelVersions::new();
        for (i, (k, v)) in [("s", json!("str")), ("n", json!(1)), ("nul", Value::Null), ("obj", json!({"a": [1, 2]})), ("arr", json!([1])), ("raw", json!({"$bytes": "aGk="}))].into_iter().enumerate() {
            c.channel_values.insert(k.into(), v);
            let ver = Version(format!("{:032}.{:016}", i + 1, 7));
            c.channel_versions.insert(k.into(), ver.clone());
            nv.insert(k.into(), ver);
        }
        (c, nv)
    }

    #[test]
    fn migrations_are_ordered_and_complete() {
        assert_eq!(MIGRATIONS.len(), 10);
        assert!(MIGRATIONS[0].contains("checkpoint_migrations"));
        assert!(MIGRATIONS[3].contains("checkpoint_writes"));
        assert!(MIGRATIONS[9].contains("task_path"));
        assert_eq!(MIGRATIONS.iter().filter(|m| m.contains("CONCURRENTLY")).count(), 3);
        for m in MIGRATIONS {
            assert!(!m.trim_end().ends_with(';') && !m.contains(";\n"), "one statement per migration: {m}");
        }
    }

    #[test]
    fn split_keeps_scalars_inline_and_blobs_only_for_new_versions() {
        let (c, nv) = cp();
        let (json, blobs) = split_checkpoint(&c, &nv, &JsonSerde).unwrap();
        let inline = json["channel_values"].as_object().unwrap();
        assert_eq!(inline.keys().cloned().collect::<Vec<_>>(), ["n", "nul", "s"]);
        let mut names: Vec<_> = blobs.iter().map(|b| b.channel.as_str()).collect();
        names.sort();
        assert_eq!(names, ["arr", "obj", "raw"]);
        let raw = blobs.iter().find(|b| b.channel == "raw").unwrap();
        assert_eq!((raw.type_.as_str(), raw.blob.as_slice()), ("bytes", &b"hi"[..]));
        assert_eq!(raw.version, c.channel_versions["raw"].0);
        // only channels with a new version get blobs
        let mut partial = nv.clone();
        partial.remove("obj");
        let (_, blobs) = split_checkpoint(&c, &partial, &JsonSerde).unwrap();
        assert!(blobs.iter().all(|b| b.channel != "obj"));
    }

    #[test]
    fn split_then_merge_roundtrips_through_a_fake_blob_table() {
        let (c, nv) = cp();
        let (json, blobs) = split_checkpoint(&c, &nv, &JsonSerde).unwrap();
        // fake `checkpoint_blobs` keyed like the primary key, join by (channel, version) like the SQL
        let mut table: HashMap<(String, String), (String, Vec<u8>)> = HashMap::new();
        for b in blobs {
            table.insert((b.channel, b.version), (b.type_, b.blob));
        }
        let joined: Vec<(String, String, Vec<u8>)> = json["channel_versions"]
            .as_object()
            .unwrap()
            .iter()
            .filter_map(|(ch, v)| table.get(&(ch.clone(), v.as_str().unwrap().to_string())).map(|(t, b)| (ch.clone(), t.clone(), b.clone())))
            .collect();
        let back = merge_checkpoint(json, &joined, &JsonSerde).unwrap();
        assert_eq!(back, c);
        // a later checkpoint reusing old versions needs no new blobs but still loads them
        let mut c2 = c.clone();
        c2.id = "next".into();
        c2.channel_values.insert("s".into(), json!("changed"));
        let (json2, blobs2) = split_checkpoint(&c2, &ChannelVersions::new(), &JsonSerde).unwrap();
        assert!(blobs2.is_empty());
        let joined2: Vec<_> = json2["channel_versions"]
            .as_object()
            .unwrap()
            .iter()
            .filter_map(|(ch, v)| table.get(&(ch.clone(), v.as_str().unwrap().to_string())).map(|(t, b)| (ch.clone(), t.clone(), b.clone())))
            .collect();
        assert_eq!(merge_checkpoint(json2, &joined2, &JsonSerde).unwrap(), c2);
    }

    #[test]
    fn merge_skips_empty_blobs() {
        let (mut c, nv) = cp();
        c.channel_values.remove("obj");
        let (json, _) = split_checkpoint(&c, &nv, &JsonSerde).unwrap();
        let back = merge_checkpoint(json, &[("obj".into(), "empty".into(), vec![])], &JsonSerde).unwrap();
        assert!(!back.channel_values.contains_key("obj"));
    }

    #[test]
    fn metadata_sanitising() {
        let m = sanitize_metadata(json!({"a": "x\u{0}y", "writes": {"n": 1}, "n": {"deep": ["q\u{0}"]}}));
        assert_eq!(m, json!({"a": "xy", "n": {"deep": ["q"]}}));
    }

    #[test]
    fn get_query_shapes() {
        let (sql, p) = build_get_query(&CheckpointConfig::new("t"));
        assert!(sql.ends_with("ORDER BY checkpoint_id DESC LIMIT 1") && sql.contains("checkpoint_ns = $2"));
        assert_eq!(p.len(), 2);
        let (sql, p) = build_get_query(&CheckpointConfig::new("t").with_id("c"));
        assert!(sql.ends_with("checkpoint_id = $3") && !sql.contains("LIMIT"));
        assert_eq!(p[2], PgParam::Text("c".into()));
    }

    #[test]
    fn list_query_numbers_placeholders_in_order() {
        let f = json!({"source": "loop", "step": 2}).as_object().cloned().unwrap();
        let q = ListQuery { thread_id: Some("t".into()), checkpoint_ns: Some("".into()), checkpoint_id: None };
        let (sql, p) = build_list_query(&q, Some(&f), Some(&CheckpointConfig::new("t").with_id("zz")), Some(4)).unwrap();
        assert_eq!(
            sql,
            "SELECT thread_id, checkpoint, checkpoint_ns, checkpoint_id, parent_checkpoint_id, metadata FROM checkpoints WHERE thread_id = $1 AND checkpoint_ns = $2 AND metadata @> $3::jsonb AND checkpoint_id < $4 ORDER BY checkpoint_id DESC LIMIT $5"
        );
        assert_eq!(p[2], PgParam::Json(json!({"source": "loop", "step": 2})));
        assert_eq!(p[3], PgParam::Text("zz".into()));
        assert_eq!(p[4], PgParam::Int(4));
        let (sql, p) = build_list_query(&ListQuery::default(), None, None, None).unwrap();
        assert!(!sql.contains("WHERE") && p.is_empty());
    }

    #[test]
    fn list_query_rejects_bad_filter_keys_and_never_inlines_values() {
        let bad = json!({"x'; DROP TABLE checkpoints; --": 1}).as_object().cloned().unwrap();
        assert!(build_list_query(&ListQuery::default(), Some(&bad), None, None).is_err());
        let evil = json!({"k": "'; DROP TABLE checkpoints; --"}).as_object().cloned().unwrap();
        let (sql, _) = build_list_query(&ListQuery::thread("'; DELETE FROM x; --"), Some(&evil), None, Some(1)).unwrap();
        assert!(!sql.contains("DROP") && !sql.contains("DELETE"));
    }

    #[test]
    fn put_writes_sql_variants() {
        assert!(build_put_writes_sql(true).ends_with("DO UPDATE SET channel = EXCLUDED.channel, type = EXCLUDED.type, blob = EXCLUDED.blob"));
        assert!(build_put_writes_sql(false).ends_with("DO NOTHING"));
        assert!(PUT_BLOB_SQL.ends_with("DO NOTHING"));
        assert!(PUT_CHECKPOINT_SQL.contains("DO UPDATE SET checkpoint = EXCLUDED.checkpoint, metadata = EXCLUDED.metadata"));
    }

    #[test]
    fn parity_statements_are_scoped_and_parameterised() {
        for sql in [DELETE_WRITES_OF_SQL, DELETE_CHECKPOINTS_OF_SQL, UNLINK_CHILDREN_SQL] {
            assert!(sql.contains("unnest($1::text[], $2::text[], $3::text[])"), "{sql}");
        }
        assert!(GC_BLOBS_SQL.contains("NOT EXISTS") && GC_BLOBS_SQL.contains("channel_versions"));
        assert_eq!(COPY_THREAD_SQL.len(), 3);
        assert!(COPY_THREAD_SQL[0].contains("INSERT INTO checkpoints") && COPY_THREAD_SQL[0].contains("DO UPDATE"));
        assert!(COPY_THREAD_SQL[1].contains("checkpoint_blobs") && COPY_THREAD_SQL[1].ends_with("DO NOTHING"));
        assert!(COPY_THREAD_SQL[2].contains("checkpoint_writes") && COPY_THREAD_SQL[2].ends_with("DO NOTHING"));
        for sql in COPY_THREAD_SQL {
            assert!(sql.contains("thread_id = $1") && sql.contains("SELECT $2"), "{sql}");
        }
    }
}
