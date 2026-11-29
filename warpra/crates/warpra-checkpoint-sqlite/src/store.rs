use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, SecondsFormat, Utc};
use nexura_core::{ExecutionContext, Result as CoreResult};
use warpra::store::{expiry_after, resolve_put_ttl, resolve_refresh, start_ttl_sweeper, validate_namespace, Clock, SystemClock};
use warpra::{BaseStore, GraphError, IndexConfig, Item, ListNamespacesOptions, PutIndex, PutTtl, SearchItem, SearchOptions, TTLConfig};
use serde_json::Value;
use sqlx::{Row, SqlitePool};
use tokio::task::JoinHandle;

use crate::paths::{bytes_to_vec, cosine, does_match, embedding_texts, matches_filter, vec_to_bytes};
use crate::saver::SqlParam;
use crate::SqliteSaver;

/// DDL executed by [`SqliteStore::setup`].
const STORE_DDL: [&str; 4] = [
    "CREATE TABLE IF NOT EXISTS store (
    prefix TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (prefix, key)
)",
    "CREATE INDEX IF NOT EXISTS store_prefix_idx ON store (prefix)",
    "CREATE TABLE IF NOT EXISTS store_vectors (
    prefix TEXT NOT NULL,
    key TEXT NOT NULL,
    field_name TEXT NOT NULL,
    embedding BLOB NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (prefix, key, field_name),
    FOREIGN KEY (prefix, key) REFERENCES store (prefix, key) ON DELETE CASCADE
)",
    "CREATE TABLE IF NOT EXISTS store_migrations (v INTEGER PRIMARY KEY)",
];

/// Store migrations applied after [`STORE_DDL`], in order; the position is the version recorded in
/// `store_migrations`. Applied entries are never edited - append new ones. Version 0-2 add TTL support
/// to databases created before it existed (their rows get `NULL` = never expires).
pub const STORE_MIGRATIONS: [&str; 3] = [
    "ALTER TABLE store ADD COLUMN expires_at TEXT",
    "ALTER TABLE store ADD COLUMN ttl_minutes REAL",
    "CREATE INDEX IF NOT EXISTS store_expires_at_idx ON store (expires_at) WHERE expires_at IS NOT NULL",
];

const ITEM_COLS: &str = "prefix, key, value, created_at, updated_at, expires_at, ttl_minutes";

fn gerr(e: impl std::fmt::Display) -> GraphError {
    GraphError::Store(e.to_string())
}

fn join_ns(ns: &[String]) -> String {
    ns.join(".")
}

fn split_ns(prefix: &str) -> Vec<String> {
    prefix.split('.').map(str::to_string).collect()
}

fn ts(t: DateTime<Utc>) -> String {
    t.to_rfc3339_opts(SecondsFormat::Micros, true)
}

fn parse_ts(s: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(s).map(|d| d.with_timezone(&Utc)).unwrap_or_else(|_| Utc::now())
}

/// SQL condition selecting namespaces that start with `prefix` by whole label (`("a",)` matches
/// `a` and `a.b` but not `ab`). `substr` is used instead of `LIKE` because `LIKE` is case-insensitive.
pub fn prefix_condition(prefix: &[String]) -> (String, Vec<SqlParam>) {
    if prefix.is_empty() {
        return (String::new(), Vec::new());
    }
    let joined = join_ns(prefix);
    let dotted = format!("{joined}.");
    (
        "(prefix = ? OR substr(prefix, 1, ?) = ?)".to_string(),
        vec![SqlParam::Text(joined), SqlParam::Int(dotted.chars().count() as i64), SqlParam::Text(dotted)],
    )
}

fn bind_all<'q>(mut q: sqlx::query::Query<'q, sqlx::Sqlite, sqlx::sqlite::SqliteArguments<'q>>, params: &'q [SqlParam]) -> sqlx::query::Query<'q, sqlx::Sqlite, sqlx::sqlite::SqliteArguments<'q>> {
    for p in params {
        q = match p {
            SqlParam::Text(s) => q.bind(s.as_str()),
            SqlParam::Int(i) => q.bind(*i),
            SqlParam::Real(f) => q.bind(*f),
            SqlParam::Null => q.bind(Option::<String>::None),
        };
    }
    q
}

/// [`BaseStore`] backed by SQLite.
///
/// Namespaces are stored as dot-joined text, values as JSON text. `created_at` is preserved on
/// update; searches without a query are ordered by `updated_at DESC`. Filters are evaluated in
/// Rust (same semantics as `InMemoryStore`). With an [`IndexConfig`], embeddings are stored as
/// little-endian `f32` blobs and similarity is computed in Rust.
pub struct SqliteStore {
    pool: SqlitePool,
    index: Option<IndexConfig>,
    ttl: Option<TTLConfig>,
    clock: Arc<dyn Clock>,
}

impl SqliteStore {
    /// Private in-memory database with the schema created.
    pub async fn in_memory() -> CoreResult<Self> {
        Self::from_pool(SqliteSaver::memory_pool().await?).await
    }

    /// Open a database file with the schema created.
    pub async fn from_path(path: impl AsRef<std::path::Path>) -> CoreResult<Self> {
        let saver = SqliteSaver::from_path(path).await?;
        Self::from_pool(saver.pool().clone()).await
    }

    /// Use an existing pool and create the schema.
    pub async fn from_pool(pool: SqlitePool) -> CoreResult<Self> {
        let s = SqliteStore { pool, index: None, ttl: None, clock: Arc::new(SystemClock) };
        s.setup().await?;
        Ok(s)
    }

    /// Enable the vector index.
    pub fn with_index(mut self, index: IndexConfig) -> Self {
        self.index = Some(index);
        self
    }

    /// Set the TTL configuration (default TTL, refresh-on-read, expired-item visibility).
    pub fn with_ttl(mut self, ttl: TTLConfig) -> Self {
        self.ttl = Some(ttl);
        self
    }

    /// Use a custom clock (e.g. [`warpra::ManualClock`] in tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Spawn the background TTL sweeper (see [`start_ttl_sweeper`]).
    pub fn start_ttl_sweeper(self: &Arc<Self>, interval: Duration) -> JoinHandle<()> {
        start_ttl_sweeper(self, interval)
    }

    fn omit_expired(&self) -> bool {
        self.ttl.as_ref().is_none_or(|c| c.omit_expired)
    }

    /// Create the tables and apply pending [`STORE_MIGRATIONS`] (idempotent).
    pub async fn setup(&self) -> CoreResult<()> {
        for s in STORE_DDL {
            sqlx::query(s).execute(&self.pool).await.map_err(crate::storage_err)?;
        }
        let last: Option<i64> = sqlx::query("SELECT MAX(v) AS v FROM store_migrations").fetch_one(&self.pool).await.map_err(crate::storage_err)?.get("v");
        for (v, sql) in STORE_MIGRATIONS.iter().enumerate().skip(last.map_or(0, |v| v as usize + 1)) {
            sqlx::query(sql).execute(&self.pool).await.map_err(crate::storage_err)?;
            sqlx::query("INSERT OR IGNORE INTO store_migrations (v) VALUES (?)").bind(v as i64).execute(&self.pool).await.map_err(crate::storage_err)?;
        }
        Ok(())
    }

    async fn embed_value(&self, value: &Value, index: &Option<PutIndex>) -> Result<Vec<(String, Vec<f32>)>, GraphError> {
        let Some(cfg) = &self.index else { return Ok(Vec::new()) };
        let fields = match index {
            Some(PutIndex::Disabled) => return Ok(Vec::new()),
            Some(PutIndex::Fields(f)) => f.clone(),
            None => cfg.fields.clone(),
        };
        let pairs = embedding_texts(value, &fields);
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = pairs.iter().map(|p| p.1.clone()).collect();
        let res = cfg.embedder.embed(&texts, nexura_core::EmbedPurpose::Document, &ExecutionContext::new()).await.map_err(gerr)?;
        if res.vectors.len() != texts.len() {
            return Err(GraphError::Store("embedding model returned a different number of vectors".into()));
        }
        Ok(pairs.into_iter().map(|p| p.0).zip(res.vectors).collect())
    }

    fn row_item(r: &sqlx::sqlite::SqliteRow) -> Result<(Item, Option<f64>, Option<String>), GraphError> {
        let item = Item {
            namespace: split_ns(&r.get::<String, _>("prefix")),
            key: r.get("key"),
            value: serde_json::from_str(&r.get::<String, _>("value")).map_err(gerr)?,
            created_at: parse_ts(&r.get::<String, _>("created_at")),
            updated_at: parse_ts(&r.get::<String, _>("updated_at")),
        };
        Ok((item, r.get("ttl_minutes"), r.get("expires_at")))
    }

    /// Set `expires_at = now + ttl_minutes` for the listed items (only those with a TTL).
    async fn refresh(&self, now: DateTime<Utc>, items: &[(String, String, f64)]) -> Result<(), GraphError> {
        for (prefix, key, minutes) in items {
            sqlx::query("UPDATE store SET expires_at = ? WHERE prefix = ? AND key = ?").bind(ts(expiry_after(now, *minutes))).bind(prefix).bind(key).execute(&self.pool).await.map_err(gerr)?;
        }
        Ok(())
    }
}

#[async_trait]
impl BaseStore for SqliteStore {
    fn supports_ttl(&self) -> bool {
        true
    }

    fn ttl_config(&self) -> Option<&TTLConfig> {
        self.ttl.as_ref()
    }

    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>, GraphError> {
        self.get_with_refresh(namespace, key, None).await
    }

    async fn get_with_refresh(&self, namespace: &[String], key: &str, refresh_ttl: Option<bool>) -> Result<Option<Item>, GraphError> {
        let now = self.clock.now();
        let now_s = ts(now);
        let prefix = join_ns(namespace);
        let row = sqlx::query(&format!("SELECT {ITEM_COLS} FROM store WHERE prefix = ? AND key = ?")).bind(&prefix).bind(key).fetch_optional(&self.pool).await.map_err(gerr)?;
        let Some(row) = row else { return Ok(None) };
        let (item, ttl_minutes, expires_at) = Self::row_item(&row)?;
        let expired = expires_at.as_deref().is_some_and(|e| e <= now_s.as_str());
        if expired && self.omit_expired() {
            return Ok(None);
        }
        if let (true, false, Some(m)) = (resolve_refresh(self.ttl.as_ref(), refresh_ttl), expired, ttl_minutes) {
            self.refresh(now, &[(prefix, key.to_string(), m)]).await?;
        }
        Ok(Some(item))
    }

    async fn put(&self, namespace: &[String], key: &str, value: Value, index: Option<PutIndex>) -> Result<(), GraphError> {
        self.put_with_ttl(namespace, key, value, index, PutTtl::Default).await
    }

    async fn put_with_ttl(&self, namespace: &[String], key: &str, value: Value, index: Option<PutIndex>, ttl: PutTtl) -> Result<(), GraphError> {
        validate_namespace(namespace)?;
        if !value.is_object() {
            return Err(GraphError::Store("Value must be a JSON object".into()));
        }
        let ttl_minutes = resolve_put_ttl(self.ttl.as_ref(), ttl)?;
        let vectors = self.embed_value(&value, &index).await?;
        let now_t = self.clock.now();
        let now = ts(now_t);
        let expires_at = ttl_minutes.map(|m| ts(expiry_after(now_t, m)));
        let prefix = join_ns(namespace);
        let mut tx = self.pool.begin().await.map_err(gerr)?;
        sqlx::query(
            "INSERT INTO store (prefix, key, value, created_at, updated_at, expires_at, ttl_minutes) VALUES (?,?,?,?,?,?,?) ON CONFLICT (prefix, key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at, expires_at = excluded.expires_at, ttl_minutes = excluded.ttl_minutes",
        )
        .bind(&prefix)
        .bind(key)
        .bind(serde_json::to_string(&value).map_err(gerr)?)
        .bind(&now)
        .bind(&now)
        .bind(expires_at)
        .bind(ttl_minutes)
        .execute(&mut *tx)
        .await
        .map_err(gerr)?;
        sqlx::query("DELETE FROM store_vectors WHERE prefix = ? AND key = ?").bind(&prefix).bind(key).execute(&mut *tx).await.map_err(gerr)?;
        for (field, v) in vectors {
            sqlx::query("INSERT INTO store_vectors (prefix, key, field_name, embedding, created_at, updated_at) VALUES (?,?,?,?,?,?)")
                .bind(&prefix)
                .bind(key)
                .bind(field)
                .bind(vec_to_bytes(&v))
                .bind(&now)
                .bind(&now)
                .execute(&mut *tx)
                .await
                .map_err(gerr)?;
        }
        tx.commit().await.map_err(gerr)
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<(), GraphError> {
        let prefix = join_ns(namespace);
        let mut tx = self.pool.begin().await.map_err(gerr)?;
        sqlx::query("DELETE FROM store_vectors WHERE prefix = ? AND key = ?").bind(&prefix).bind(key).execute(&mut *tx).await.map_err(gerr)?;
        sqlx::query("DELETE FROM store WHERE prefix = ? AND key = ?").bind(&prefix).bind(key).execute(&mut *tx).await.map_err(gerr)?;
        tx.commit().await.map_err(gerr)
    }

    async fn sweep_ttl(&self) -> Result<usize, GraphError> {
        let now = ts(self.clock.now());
        let mut tx = self.pool.begin().await.map_err(gerr)?;
        sqlx::query("DELETE FROM store_vectors WHERE EXISTS (SELECT 1 FROM store s WHERE s.prefix = store_vectors.prefix AND s.key = store_vectors.key AND s.expires_at IS NOT NULL AND s.expires_at <= ?)")
            .bind(&now)
            .execute(&mut *tx)
            .await
            .map_err(gerr)?;
        let n = sqlx::query("DELETE FROM store WHERE expires_at IS NOT NULL AND expires_at <= ?").bind(&now).execute(&mut *tx).await.map_err(gerr)?.rows_affected();
        tx.commit().await.map_err(gerr)?;
        Ok(n as usize)
    }

    async fn search(&self, namespace_prefix: &[String], options: SearchOptions) -> Result<Vec<SearchItem>, GraphError> {
        self.search_with_refresh(namespace_prefix, options, None).await
    }

    async fn search_with_refresh(&self, namespace_prefix: &[String], options: SearchOptions, refresh_ttl: Option<bool>) -> Result<Vec<SearchItem>, GraphError> {
        let query_vec = match (&options.query, &self.index) {
            (Some(q), Some(cfg)) => Some(cfg.embedder.embed_query(q, &ExecutionContext::new()).await.map_err(gerr)?),
            _ => None,
        };
        let now = self.clock.now();
        let (cond, params) = prefix_condition(namespace_prefix);
        let where_sql = if cond.is_empty() { String::new() } else { format!(" WHERE {cond}") };
        let mut item_conds: Vec<String> = Vec::new();
        let mut all_params = params.clone();
        if !cond.is_empty() {
            item_conds.push(cond.clone());
        }
        if self.omit_expired() {
            item_conds.push("(expires_at IS NULL OR expires_at > ?)".to_string());
            all_params.push(SqlParam::Text(ts(now)));
        }
        let item_where = if item_conds.is_empty() { String::new() } else { format!(" WHERE {}", item_conds.join(" AND ")) };
        let paged_in_sql = options.filter.is_none() && query_vec.is_none();
        let mut sql = format!("SELECT {ITEM_COLS} FROM store{item_where} ORDER BY updated_at DESC, prefix, key");
        if paged_in_sql {
            sql.push_str(" LIMIT ? OFFSET ?");
            all_params.push(SqlParam::Int(i64::try_from(options.limit).unwrap_or(i64::MAX)));
            all_params.push(SqlParam::Int(i64::try_from(options.offset).unwrap_or(i64::MAX)));
        }
        let rows = bind_all(sqlx::query(&sql), &all_params).fetch_all(&self.pool).await.map_err(gerr)?;
        let mut ttls: HashMap<(String, String), f64> = HashMap::new();
        let mut candidates: Vec<Item> = Vec::new();
        for r in rows {
            let (item, ttl_minutes, _) = Self::row_item(&r)?;
            if let Some(f) = &options.filter {
                if !matches_filter(&item.value, f)? {
                    continue;
                }
            }
            if let Some(m) = ttl_minutes {
                ttls.insert((join_ns(&item.namespace), item.key.clone()), m);
            }
            candidates.push(item);
        }
        let out: Vec<SearchItem> = match query_vec {
            None if paged_in_sql => candidates.into_iter().map(|item| SearchItem { item, score: None }).collect(),
            None => candidates.into_iter().skip(options.offset).take(options.limit).map(|item| SearchItem { item, score: None }).collect(),
            Some(qv) => {
                let vsql = format!("SELECT prefix, key, embedding FROM store_vectors{where_sql}");
                let vrows = bind_all(sqlx::query(&vsql), &params).fetch_all(&self.pool).await.map_err(gerr)?;
                let mut best: HashMap<(String, String), f64> = HashMap::new();
                for r in vrows {
                    let k = (r.get::<String, _>("prefix"), r.get::<String, _>("key"));
                    let s = cosine(&qv, &bytes_to_vec(&r.get::<Vec<u8>, _>("embedding")));
                    best.entry(k).and_modify(|b| *b = b.max(s)).or_insert(s);
                }
                let mut scored: Vec<(f64, Item)> = Vec::new();
                let mut unscored: Vec<Item> = Vec::new();
                for item in candidates {
                    match best.get(&(join_ns(&item.namespace), item.key.clone())) {
                        Some(s) => scored.push((*s, item)),
                        None => unscored.push(item),
                    }
                }
                scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut out: Vec<SearchItem> = scored.into_iter().map(|(s, item)| SearchItem { item, score: Some(s) }).collect();
                out.extend(unscored.into_iter().map(|item| SearchItem { item, score: None }));
                out.into_iter().skip(options.offset).take(options.limit).collect()
            }
        };
        if resolve_refresh(self.ttl.as_ref(), refresh_ttl) {
            let to_refresh: Vec<(String, String, f64)> = out
                .iter()
                .filter_map(|si| {
                    let (p, k) = (join_ns(&si.item.namespace), si.item.key.clone());
                    ttls.get(&(p.clone(), k.clone())).map(|m| (p, k, *m))
                })
                .collect();
            self.refresh(now, &to_refresh).await?;
        }
        Ok(out)
    }

    async fn list_namespaces(&self, options: ListNamespacesOptions) -> Result<Vec<Vec<String>>, GraphError> {
        let rows = if self.omit_expired() {
            sqlx::query("SELECT DISTINCT prefix FROM store WHERE expires_at IS NULL OR expires_at > ?").bind(ts(self.clock.now())).fetch_all(&self.pool).await
        } else {
            sqlx::query("SELECT DISTINCT prefix FROM store").fetch_all(&self.pool).await
        }
        .map_err(gerr)?;
        let mut out: Vec<Vec<String>> = Vec::new();
        for r in rows {
            let ns = split_ns(&r.get::<String, _>("prefix"));
            if options.prefix.as_ref().is_some_and(|p| !does_match(&ns, p, false)) || options.suffix.as_ref().is_some_and(|s| !does_match(&ns, s, true)) {
                continue;
            }
            let ns = match options.max_depth {
                Some(n) => ns[..n.min(ns.len())].to_vec(),
                None => ns,
            };
            if !out.contains(&ns) {
                out.push(ns);
            }
        }
        out.sort();
        Ok(out.into_iter().skip(options.offset).take(options.limit).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::{EmbedPurpose, EmbeddingModel, EmbeddingResult};
    use serde_json::json;
    use std::sync::Arc;

    struct Fake;

    #[async_trait]
    impl EmbeddingModel for Fake {
        fn model_id(&self) -> &str {
            "fake"
        }
        async fn embed(&self, texts: &[String], _p: EmbedPurpose, _c: &ExecutionContext) -> nexura_core::Result<EmbeddingResult> {
            let vectors = texts
                .iter()
                .map(|t| {
                    let t = t.to_lowercase();
                    vec![f32::from(u8::from(t.contains("cat"))), f32::from(u8::from(t.contains("dog"))), f32::from(u8::from(t.contains("car")))]
                })
                .collect();
            Ok(EmbeddingResult { vectors, usage: None, model: None })
        }
    }

    fn ns(p: &[&str]) -> Vec<String> {
        p.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn prefix_condition_uses_whole_labels() {
        assert_eq!(prefix_condition(&[]).0, "");
        let (sql, p) = prefix_condition(&ns(&["a", "b"]));
        assert_eq!(sql, "(prefix = ? OR substr(prefix, 1, ?) = ?)");
        assert_eq!(p, vec![SqlParam::Text("a.b".into()), SqlParam::Int(4), SqlParam::Text("a.b.".into())]);
    }

    #[tokio::test]
    async fn crud_search_filter_and_pagination() {
        let s = SqliteStore::in_memory().await.unwrap();
        s.put(&ns(&["users", "a"]), "k1", json!({"age": 30, "meta": {"c": "u"}}), None).await.unwrap();
        s.put(&ns(&["users", "b"]), "k2", json!({"age": 20}), None).await.unwrap();
        s.put(&ns(&["usersx"]), "k3", json!({"age": 99}), None).await.unwrap();
        s.put(&ns(&["Users"]), "k4", json!({"age": 1}), None).await.unwrap();
        let got = s.get(&ns(&["users", "a"]), "k1").await.unwrap().unwrap();
        assert_eq!(got.value["age"], 30);
        assert_eq!(got.namespace, ns(&["users", "a"]));
        assert!(s.get(&ns(&["users", "a"]), "nope").await.unwrap().is_none());
        let r = s.search(&ns(&["users"]), SearchOptions::default()).await.unwrap();
        assert_eq!(r.len(), 2, "whole-label, case-sensitive prefix");
        assert_eq!(s.search(&[], SearchOptions::default()).await.unwrap().len(), 4);
        let r = s.search(&ns(&["users"]), SearchOptions::default().filter(json!({"age": {"$gt": 25}}))).await.unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].item.key, "k1");
        assert_eq!(s.search(&ns(&["users"]), SearchOptions::default().filter(json!({"meta": {"c": "u"}}))).await.unwrap().len(), 1);
        assert!(s.search(&ns(&["users"]), SearchOptions::default().filter(json!({"age": {"$bogus": 1}}))).await.is_err());
        // newest update first, then pagination
        let r = s.search(&ns(&["users"]), SearchOptions::default().limit(1)).await.unwrap();
        assert_eq!(r[0].item.key, "k2");
        let r = s.search(&ns(&["users"]), SearchOptions::default().limit(1).offset(1)).await.unwrap();
        assert_eq!(r[0].item.key, "k1");
        s.delete(&ns(&["users", "a"]), "k1").await.unwrap();
        assert!(s.get(&ns(&["users", "a"]), "k1").await.unwrap().is_none());
        s.delete(&ns(&["users", "a"]), "k1").await.unwrap();
    }

    #[tokio::test]
    async fn update_preserves_created_at_and_replaces_value() {
        let s = SqliteStore::in_memory().await.unwrap();
        s.put(&ns(&["n"]), "k", json!({"v": 1}), None).await.unwrap();
        let first = s.get(&ns(&["n"]), "k").await.unwrap().unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        s.put(&ns(&["n"]), "k", json!({"v": 2}), None).await.unwrap();
        let second = s.get(&ns(&["n"]), "k").await.unwrap().unwrap();
        assert_eq!(second.value, json!({"v": 2}));
        assert_eq!(second.created_at, first.created_at);
        assert!(second.updated_at > first.updated_at);
    }

    #[tokio::test]
    async fn namespace_validation() {
        let s = SqliteStore::in_memory().await.unwrap();
        assert!(s.put(&[], "k", json!({}), None).await.is_err());
        assert!(s.put(&ns(&["a.b"]), "k", json!({}), None).await.is_err());
        assert!(s.put(&ns(&["langgraph"]), "k", json!({}), None).await.is_err());
        assert!(s.put(&ns(&["a"]), "k", json!(1), None).await.is_err());
    }

    #[tokio::test]
    async fn list_namespaces_prefix_suffix_depth() {
        let s = SqliteStore::in_memory().await.unwrap();
        for n in [&["a", "b", "c"][..], &["a", "b", "d"], &["a", "x"], &["z"]] {
            s.put(&ns(n), "k", json!({}), None).await.unwrap();
        }
        assert_eq!(s.list_namespaces(ListNamespacesOptions::default()).await.unwrap().len(), 4);
        let p = s.list_namespaces(ListNamespacesOptions { prefix: Some(ns(&["a", "*"])), ..Default::default() }).await.unwrap();
        assert_eq!(p.len(), 3);
        let sfx = s.list_namespaces(ListNamespacesOptions { suffix: Some(ns(&["d"])), ..Default::default() }).await.unwrap();
        assert_eq!(sfx, vec![ns(&["a", "b", "d"])]);
        let depth = s.list_namespaces(ListNamespacesOptions { max_depth: Some(2), ..Default::default() }).await.unwrap();
        assert_eq!(depth, vec![ns(&["a", "b"]), ns(&["a", "x"]), ns(&["z"])]);
        let page = s.list_namespaces(ListNamespacesOptions { limit: 1, offset: 1, ..Default::default() }).await.unwrap();
        assert_eq!(page, vec![ns(&["a", "b", "d"])]);
    }

    #[tokio::test]
    async fn vector_search_ranks_by_cosine_dedupes_and_cascades_on_delete() {
        let s = SqliteStore::in_memory().await.unwrap().with_index(IndexConfig::new(Arc::new(Fake)).with_fields(["text", "extra"]));
        s.put(&ns(&["m"]), "cat", json!({"text": "my cat"}), None).await.unwrap();
        s.put(&ns(&["m"]), "dog", json!({"text": "a dog", "extra": "cat dog"}), None).await.unwrap();
        s.put(&ns(&["m"]), "car", json!({"text": "fast car"}), None).await.unwrap();
        s.put(&ns(&["m"]), "plain", json!({"text": "ignored cat"}), Some(PutIndex::Disabled)).await.unwrap();
        let r = s.search(&ns(&["m"]), SearchOptions::default().query("cat")).await.unwrap();
        assert_eq!(r[0].item.key, "cat");
        assert!((r[0].score.unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(r[1].item.key, "dog");
        assert_eq!(r.iter().filter(|x| x.item.key == "dog").count(), 1);
        assert_eq!(r.last().unwrap().item.key, "plain");
        assert!(r.last().unwrap().score.is_none());
        let filtered = s.search(&ns(&["m"]), SearchOptions::default().query("cat").filter(json!({"text": "fast car"}))).await.unwrap();
        assert_eq!(filtered.len(), 1);
        s.delete(&ns(&["m"]), "cat").await.unwrap();
        let n: i64 = sqlx::query("SELECT COUNT(*) FROM store_vectors WHERE key = 'cat'").fetch_one(&s.pool).await.unwrap().get(0);
        assert_eq!(n, 0);
        // re-put replaces vectors
        s.put(&ns(&["m"]), "dog", json!({"text": "now a car"}), None).await.unwrap();
        let r = s.search(&ns(&["m"]), SearchOptions::default().query("car").limit(1)).await.unwrap();
        assert!((r[0].score.unwrap() - 1.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn without_index_queries_are_ignored() {
        let s = SqliteStore::in_memory().await.unwrap();
        s.put(&ns(&["m"]), "a", json!({"t": "x"}), None).await.unwrap();
        let r = s.search(&ns(&["m"]), SearchOptions::default().query("anything")).await.unwrap();
        assert_eq!(r.len(), 1);
        assert!(r[0].score.is_none());
    }

    #[tokio::test]
    async fn file_store_persists() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("store.db");
        SqliteStore::from_path(&p).await.unwrap().put(&ns(&["a"]), "k", json!({"v": 1}), None).await.unwrap();
        let s = SqliteStore::from_path(&p).await.unwrap();
        assert_eq!(s.get(&ns(&["a"]), "k").await.unwrap().unwrap().value, json!({"v": 1}));
    }
}
