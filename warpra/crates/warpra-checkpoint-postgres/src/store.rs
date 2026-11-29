use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use nexura_core::{EmbedPurpose, ExecutionContext, NexuraError, Result as CoreResult};
use warpra::store::{expiry_after, resolve_put_ttl, resolve_refresh, start_ttl_sweeper, validate_namespace, Clock, SystemClock};
use warpra::{BaseStore, GraphError, IndexConfig, Item, ListNamespacesOptions, PutIndex, PutTtl, SearchItem, SearchOptions, TTLConfig};
use serde_json::{Map, Value};
use sqlx::{PgPool, Row};
use tokio::task::JoinHandle;

use crate::{bind_params, PgParam};

fn gerr(e: impl std::fmt::Display) -> GraphError {
    GraphError::Store(e.to_string())
}

/// Where embeddings live and who ranks them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorBackend {
    /// `store_vectors.embedding` is a pgvector `vector(dims)`; ranking happens in SQL (`<=>`).
    Pgvector,
    /// `store_vectors.embedding` is `REAL[]`; cosine similarity is computed in Rust.
    Rust,
}

/// Upsert of one item with TTL columns: `$1` prefix, `$2` key, `$3` value, `$4` now (created / updated),
/// `$5` expires_at (NULL = never), `$6` ttl_minutes. `created_at` is preserved on update; the expiry
/// and TTL are replaced.
pub const STORE_UPSERT_SQL: &str = "INSERT INTO store (prefix, key, value, created_at, updated_at, expires_at, ttl_minutes) VALUES ($1, $2, $3, $4, $4, $5, $6) ON CONFLICT (prefix, key) DO UPDATE SET value = EXCLUDED.value, updated_at = EXCLUDED.updated_at, expires_at = EXCLUDED.expires_at, ttl_minutes = EXCLUDED.ttl_minutes";

/// Extend the expiry of live items with a TTL: `$1` prefixes, `$2` keys (parallel `text[]`), `$3` now.
pub const STORE_REFRESH_SQL: &str = "UPDATE store s SET expires_at = $3::timestamptz + (s.ttl_minutes * INTERVAL '1 minute') FROM unnest($1::text[], $2::text[]) AS v(p, k) WHERE s.prefix = v.p AND s.key = v.k AND s.ttl_minutes IS NOT NULL AND (s.expires_at IS NULL OR s.expires_at > $3::timestamptz)";

/// Delete every expired item (`$1` = now); vector rows follow through the foreign key cascade.
pub const STORE_SWEEP_SQL: &str = "DELETE FROM store WHERE expires_at IS NOT NULL AND expires_at <= $1";

/// Store migrations (version = position, tracked in `store_migrations`).
pub fn store_migrations() -> Vec<String> {
    vec![
        "CREATE TABLE IF NOT EXISTS store (prefix text NOT NULL, key text NOT NULL, value jsonb NOT NULL, created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (prefix, key))".into(),
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS store_prefix_idx ON store USING btree (prefix text_pattern_ops)".into(),
        // 2..4: TTL support (never edit applied entries; rows created before have NULL = never expires)
        "ALTER TABLE store ADD COLUMN IF NOT EXISTS expires_at TIMESTAMP WITH TIME ZONE".into(),
        "ALTER TABLE store ADD COLUMN IF NOT EXISTS ttl_minutes DOUBLE PRECISION".into(),
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_store_expires_at ON store (expires_at) WHERE expires_at IS NOT NULL".into(),
    ]
}

/// Vector migrations (version = position, tracked in `vector_migrations`).
pub fn vector_migrations(backend: VectorBackend, dims: usize) -> Vec<String> {
    let col = match backend {
        VectorBackend::Pgvector => format!("vector({dims})"),
        VectorBackend::Rust => "real[]".to_string(),
    };
    let mut v = vec![format!(
        "CREATE TABLE IF NOT EXISTS store_vectors (prefix text NOT NULL, key text NOT NULL, field_name text NOT NULL, embedding {col} NOT NULL, created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP, updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (prefix, key, field_name), FOREIGN KEY (prefix, key) REFERENCES store(prefix, key) ON DELETE CASCADE)"
    )];
    if backend == VectorBackend::Pgvector {
        v.push("CREATE INDEX CONCURRENTLY IF NOT EXISTS store_vectors_embedding_idx ON store_vectors USING hnsw (embedding vector_cosine_ops)".into());
    }
    v
}

/// pgvector text literal, e.g. `[0.1,0.2]`.
pub fn vector_literal(v: &[f32]) -> String {
    format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","))
}

/// Escape `\`, `%` and `_` for a `LIKE ... ESCAPE '\'` pattern.
pub fn escape_like(s: &str) -> String {
    s.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_")
}

fn regex_escape(s: &str) -> String {
    s.chars().map(|c| if c.is_alphanumeric() || c == '_' { c.to_string() } else { format!("\\{c}") }).collect()
}

/// Regex (Postgres ARE) matching dot-joined namespaces by label prefix / suffix; `*` matches any
/// single label.
pub fn namespace_match_pattern(path: &[String], suffix: bool) -> String {
    let segs: Vec<String> = path.iter().map(|p| if p == "*" { "[^.]+".to_string() } else { regex_escape(p) }).collect();
    let joined = segs.join("\\.");
    if suffix { format!("(^|\\.){joined}\\Z") } else { format!("^{joined}(\\.|\\Z)") }
}

struct Builder {
    params: Vec<PgParam>,
}

impl Builder {
    fn ph(&mut self, p: PgParam) -> usize {
        self.params.push(p);
        self.params.len()
    }

    fn prefix_cond(&mut self, col: &str, prefix: &[String]) -> Option<String> {
        if prefix.is_empty() {
            return None;
        }
        let joined = prefix.join(".");
        let a = self.ph(PgParam::Text(joined.clone()));
        let b = self.ph(PgParam::Text(format!("{}.%", escape_like(&joined))));
        Some(format!("({col}.prefix = ${a} OR {col}.prefix LIKE ${b} ESCAPE '\\')"))
    }

    fn filter_conds(&mut self, col: &str, filter: &Map<String, Value>) -> Result<Vec<String>, GraphError> {
        let mut out = Vec::new();
        for (k, fv) in filter {
            let kp = |b: &mut Builder| b.ph(PgParam::Text(k.clone()));
            match fv {
                Value::Object(m) if m.keys().any(|x| x.starts_with('$')) => {
                    for (op, operand) in m {
                        let ki = kp(self);
                        let c = match op.as_str() {
                            "$eq" => {
                                let v = self.ph(PgParam::Json(operand.clone()));
                                format!("{col}.value->${ki}::text = ${v}::jsonb")
                            }
                            "$ne" => {
                                let v = self.ph(PgParam::Json(operand.clone()));
                                format!("{col}.value->${ki}::text IS DISTINCT FROM ${v}::jsonb")
                            }
                            "$gt" | "$gte" | "$lt" | "$lte" => {
                                let sym = match op.as_str() {
                                    "$gt" => ">",
                                    "$gte" => ">=",
                                    "$lt" => "<",
                                    _ => "<=",
                                };
                                match operand {
                                    Value::Number(n) => {
                                        let v = self.ph(PgParam::Text(n.to_string()));
                                        format!("CASE WHEN jsonb_typeof({col}.value->${ki}::text) = 'number' THEN ({col}.value->>${ki}::text)::numeric {sym} ${v}::text::numeric ELSE false END")
                                    }
                                    Value::String(s) => {
                                        let v = self.ph(PgParam::Text(s.clone()));
                                        format!("{col}.value->>${ki}::text {sym} ${v}::text")
                                    }
                                    other => return Err(GraphError::Store(format!("Operator {op} needs a number or string operand, got {other}"))),
                                }
                            }
                            other => return Err(GraphError::Store(format!("Unsupported operator: {other}"))),
                        };
                        out.push(c);
                    }
                }
                Value::Object(_) => {
                    let ki = kp(self);
                    let v = self.ph(PgParam::Json(fv.clone()));
                    out.push(format!("{col}.value->${ki}::text @> ${v}::jsonb"));
                }
                other => {
                    let ki = kp(self);
                    let v = self.ph(PgParam::Json(other.clone()));
                    out.push(format!("{col}.value->${ki}::text = ${v}::jsonb"));
                }
            }
        }
        Ok(out)
    }

    fn where_clause(&mut self, prefix: &[String], filter: Option<&Map<String, Value>>, live_at: Option<DateTime<Utc>>) -> Result<String, GraphError> {
        let mut conds: Vec<String> = Vec::new();
        conds.extend(self.prefix_cond("s", prefix));
        if let Some(f) = filter {
            conds.extend(self.filter_conds("s", f)?);
        }
        if let Some(now) = live_at {
            let n = self.ph(PgParam::Time(now));
            conds.push(format!("(s.expires_at IS NULL OR s.expires_at > ${n})"));
        }
        Ok(if conds.is_empty() { String::new() } else { format!(" WHERE {}", conds.join(" AND ")) })
    }
}

/// Search without a vector query: newest `updated_at` first (spec 6.4).
/// With `vector = Some((literal, Pgvector))` ranks by cosine similarity in SQL and returns a
/// `score` column; with `None` the `score` column is NULL. (The Rust backend uses
/// [`build_search_query`] with `limit`/`offset` ignored via the candidates variant: see
/// [`PostgresStore`].)
pub fn build_search_query(prefix: &[String], filter: Option<&Map<String, Value>>, limit: usize, offset: usize, vector: Option<&str>, live_at: Option<DateTime<Utc>>) -> Result<(String, Vec<PgParam>), GraphError> {
    let mut b = Builder { params: Vec::new() };
    let lim = i64::try_from(limit).unwrap_or(i64::MAX);
    let off = i64::try_from(offset).unwrap_or(i64::MAX);
    match vector {
        None => {
            let w = b.where_clause(prefix, filter, live_at)?;
            let l = b.ph(PgParam::Int(lim));
            let o = b.ph(PgParam::Int(off));
            let sql = format!("SELECT s.prefix, s.key, s.value, s.created_at, s.updated_at, NULL::float8 AS score FROM store s{w} ORDER BY s.updated_at DESC, s.prefix, s.key LIMIT ${l} OFFSET ${o}");
            Ok((sql, b.params))
        }
        Some(lit) => {
            let q = b.ph(PgParam::Text(lit.to_string()));
            let w = b.where_clause(prefix, filter, live_at)?;
            let l = b.ph(PgParam::Int(lim));
            let o = b.ph(PgParam::Int(off));
            let sql = format!(
                "WITH scored AS (SELECT s.prefix, s.key, s.value, s.created_at, s.updated_at, 1 - (sv.embedding <=> ${q}::text::vector) AS score FROM store s JOIN store_vectors sv ON sv.prefix = s.prefix AND sv.key = s.key{w}) SELECT prefix, key, value, created_at, updated_at, score FROM (SELECT DISTINCT ON (prefix, key) * FROM scored ORDER BY prefix, key, score DESC) best ORDER BY score DESC, prefix, key LIMIT ${l} OFFSET ${o}"
            );
            Ok((sql, b.params))
        }
    }
}

/// Candidates (items joined with their vectors) for Rust-side ranking.
fn build_candidates_query(prefix: &[String], filter: Option<&Map<String, Value>>, live_at: Option<DateTime<Utc>>) -> Result<(String, Vec<PgParam>), GraphError> {
    let mut b = Builder { params: Vec::new() };
    let w = b.where_clause(prefix, filter, live_at)?;
    Ok((format!("SELECT s.prefix, s.key, s.value, s.created_at, s.updated_at, sv.embedding FROM store s JOIN store_vectors sv ON sv.prefix = s.prefix AND sv.key = s.key{w}"), b.params))
}

/// `list_namespaces` query (`live_at` hides items expired at that time): prefix / suffix regexes, optional truncation to `max_depth`, `"C"` collation
/// ordering, paging.
pub fn build_list_namespaces_query(opts: &ListNamespacesOptions, live_at: Option<DateTime<Utc>>) -> (String, Vec<PgParam>) {
    let mut b = Builder { params: Vec::new() };
    let mut conds: Vec<String> = Vec::new();
    for (path, suffix) in [(&opts.prefix, false), (&opts.suffix, true)] {
        if let Some(p) = path.as_ref().filter(|p| !p.is_empty()) {
            let i = b.ph(PgParam::Text(namespace_match_pattern(p, suffix)));
            conds.push(format!("prefix ~ ${i}"));
        }
    }
    if let Some(now) = live_at {
        let i = b.ph(PgParam::Time(now));
        conds.push(format!("(expires_at IS NULL OR expires_at > ${i})"));
    }
    let w = if conds.is_empty() { String::new() } else { format!(" WHERE {}", conds.join(" AND ")) };
    let expr = match opts.max_depth {
        Some(n) => format!("array_to_string((string_to_array(prefix, '.'))[1:{n}], '.')"),
        None => "prefix".to_string(),
    };
    let l = b.ph(PgParam::Int(i64::try_from(opts.limit).unwrap_or(i64::MAX)));
    let o = b.ph(PgParam::Int(i64::try_from(opts.offset).unwrap_or(i64::MAX)));
    (format!("SELECT DISTINCT tp FROM (SELECT ({expr}) COLLATE \"C\" AS tp FROM store{w}) q ORDER BY tp LIMIT ${l} OFFSET ${o}"), b.params)
}

/// [`BaseStore`] backed by PostgreSQL (`store` + optional `store_vectors`).
///
/// With an [`IndexConfig`], [`PostgresStore::setup`] tries `CREATE EXTENSION vector`; when pgvector
/// is present embeddings are `vector(dims)` ranked in SQL, otherwise they are `REAL[]` and cosine
/// similarity is computed in Rust ([`VectorBackend`]).
pub struct PostgresStore {
    pool: PgPool,
    index: Option<(IndexConfig, usize)>,
    backend: AtomicU8,
    ttl: Option<TTLConfig>,
    clock: Arc<dyn Clock>,
}

impl PostgresStore {
    /// Store without vector search.
    pub fn new(pool: PgPool) -> Self {
        PostgresStore { pool, index: None, backend: AtomicU8::new(0), ttl: None, clock: Arc::new(SystemClock) }
    }

    /// Store with a vector index of `dims`-dimensional embeddings.
    pub fn with_index(mut self, index: IndexConfig, dims: usize) -> Self {
        self.index = Some((index, dims));
        self
    }

    /// Set the TTL configuration (default TTL, refresh-on-read, expired-item visibility).
    pub fn with_ttl(mut self, ttl: TTLConfig) -> Self {
        self.ttl = Some(ttl);
        self
    }

    /// Use a custom clock for `created_at` / `updated_at` / expiry (e.g. [`warpra::ManualClock`] in tests).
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

    /// `Some(now)` when expired items must be hidden from reads.
    fn live_at(&self, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
        self.omit_expired().then_some(now)
    }

    async fn refresh(&self, now: DateTime<Utc>, items: &[(String, String)]) -> Result<(), GraphError> {
        if items.is_empty() {
            return Ok(());
        }
        let (prefixes, keys): (Vec<String>, Vec<String>) = items.iter().cloned().unzip();
        sqlx::query(STORE_REFRESH_SQL).bind(&prefixes).bind(&keys).bind(now).execute(&self.pool).await.map_err(gerr)?;
        Ok(())
    }

    /// The backend chosen by [`PostgresStore::setup`] (`None` before setup or without an index).
    pub fn vector_backend(&self) -> Option<VectorBackend> {
        match self.backend.load(Ordering::SeqCst) {
            1 => Some(VectorBackend::Pgvector),
            2 => Some(VectorBackend::Rust),
            _ => None,
        }
    }

    async fn run_migrations(&self, conn: &mut sqlx::PgConnection, table: &str, migrations: &[String]) -> CoreResult<()> {
        let st = crate::storage_err;
        sqlx::query(&format!("CREATE TABLE IF NOT EXISTS {table} (v INTEGER PRIMARY KEY)")).execute(&mut *conn).await.map_err(st)?;
        let last: Option<i32> = sqlx::query(&format!("SELECT v FROM {table} ORDER BY v DESC LIMIT 1")).fetch_optional(&mut *conn).await.map_err(st)?.map(|r| r.get::<i32, _>("v"));
        for (v, sql) in migrations.iter().enumerate().skip(last.map_or(0, |v| v as usize + 1)) {
            sqlx::query(sql).execute(&mut *conn).await.map_err(st)?;
            sqlx::query(&format!("INSERT INTO {table} (v) VALUES ($1) ON CONFLICT DO NOTHING")).bind(v as i32).execute(&mut *conn).await.map_err(st)?;
        }
        Ok(())
    }

    /// Create / migrate the tables and pick the vector backend.
    pub async fn setup(&self) -> CoreResult<()> {
        let st = crate::storage_err;
        let mut conn = self.pool.acquire().await.map_err(st)?;
        self.run_migrations(&mut conn, "store_migrations", &store_migrations()).await?;
        let Some((_, dims)) = &self.index else { return Ok(()) };
        // adopt the column type of an existing table; otherwise prefer pgvector when available
        let existing: Option<String> = sqlx::query("SELECT udt_name FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = 'store_vectors' AND column_name = 'embedding'")
            .fetch_optional(&mut *conn)
            .await
            .map_err(st)?
            .map(|r| r.get::<String, _>("udt_name"));
        let backend = match existing.as_deref() {
            Some("vector") => VectorBackend::Pgvector,
            Some(_) => VectorBackend::Rust,
            None => {
                let _ = sqlx::query("CREATE EXTENSION IF NOT EXISTS vector").execute(&mut *conn).await;
                let have: Option<i32> = sqlx::query("SELECT 1 AS one FROM pg_extension WHERE extname = 'vector'").fetch_optional(&mut *conn).await.map_err(st)?.map(|r| r.get::<i32, _>("one"));
                if have.is_some() { VectorBackend::Pgvector } else { VectorBackend::Rust }
            }
        };
        self.run_migrations(&mut conn, "vector_migrations", &vector_migrations(backend, *dims)).await?;
        self.backend.store(if backend == VectorBackend::Pgvector { 1 } else { 2 }, Ordering::SeqCst);
        Ok(())
    }

    fn backend(&self) -> VectorBackend {
        self.vector_backend().unwrap_or(VectorBackend::Rust)
    }

    async fn embed_value(&self, value: &Value, index: &Option<PutIndex>) -> Result<Vec<(String, Vec<f32>)>, GraphError> {
        let Some((cfg, dims)) = &self.index else { return Ok(Vec::new()) };
        let fields = match index {
            Some(PutIndex::Disabled) => return Ok(Vec::new()),
            Some(PutIndex::Fields(f)) => f.clone(),
            None => cfg.fields.clone(),
        };
        let mut pairs: Vec<(String, String)> = Vec::new();
        for f in &fields {
            let found = texts_at_path(value, f);
            if found.len() > 1 {
                pairs.extend(found.into_iter().enumerate().map(|(i, t)| (format!("{f}.{i}"), t)));
            } else if let Some(t) = found.into_iter().next() {
                pairs.push((f.clone(), t));
            }
        }
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = pairs.iter().map(|p| p.1.clone()).collect();
        let res = cfg.embedder.embed(&texts, EmbedPurpose::Document, &ExecutionContext::new()).await.map_err(gerr)?;
        if res.vectors.len() != texts.len() {
            return Err(GraphError::Store("embedding model returned a different number of vectors".into()));
        }
        if let Some(bad) = res.vectors.iter().find(|v| v.len() != *dims) {
            return Err(GraphError::Store(NexuraError::DimensionMismatch { expected: *dims, actual: bad.len() }.to_string()));
        }
        Ok(pairs.into_iter().map(|p| p.0).zip(res.vectors).collect())
    }
}

fn split_ns(prefix: &str) -> Vec<String> {
    prefix.split('.').map(str::to_string).collect()
}

fn item_from(r: &sqlx::postgres::PgRow) -> Item {
    Item {
        namespace: split_ns(&r.get::<String, _>("prefix")),
        key: r.get("key"),
        value: r.get("value"),
        created_at: r.get::<DateTime<Utc>, _>("created_at"),
        updated_at: r.get::<DateTime<Utc>, _>("updated_at"),
    }
}

fn texts_at_path(value: &Value, path: &str) -> Vec<String> {
    fn leaf(v: &Value) -> Option<String> {
        match v {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            other => Some(other.to_string()),
        }
    }
    if path == "$" {
        return vec![value.to_string()];
    }
    let mut cur: Vec<&Value> = vec![value];
    for tok in path.split('.') {
        let (name, idx) = match tok.find('[') {
            Some(i) => (&tok[..i], Some(&tok[i..])),
            None => (tok, None),
        };
        let mut next: Vec<&Value> = Vec::new();
        for v in cur {
            let base = if name.is_empty() { Some(v) } else { v.get(name) };
            let Some(base) = base else { continue };
            match idx {
                None => next.push(base),
                Some("[*]") => {
                    if let Value::Array(a) = base {
                        next.extend(a.iter());
                    }
                }
                Some(i) => {
                    if let (Value::Array(a), Ok(n)) = (base, i.trim_start_matches('[').trim_end_matches(']').parse::<i64>()) {
                        let pos = if n < 0 { a.len() as i64 + n } else { n };
                        if let Some(x) = usize::try_from(pos).ok().and_then(|p| a.get(p)) {
                            next.push(x);
                        }
                    }
                }
            }
        }
        cur = next;
    }
    cur.into_iter().filter_map(leaf).collect()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
    let na = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na * nb) }
}

#[async_trait]
impl BaseStore for PostgresStore {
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
        let prefix = namespace.join(".");
        let mut q = sqlx::query("SELECT prefix, key, value, created_at, updated_at FROM store WHERE prefix = $1 AND key = $2 AND ($3::timestamptz IS NULL OR expires_at IS NULL OR expires_at > $3::timestamptz)")
            .bind(&prefix)
            .bind(key);
        q = q.bind(self.live_at(now));
        let row = q.fetch_optional(&self.pool).await.map_err(gerr)?;
        let Some(row) = row else { return Ok(None) };
        if resolve_refresh(self.ttl.as_ref(), refresh_ttl) {
            self.refresh(now, &[(prefix, key.to_string())]).await?;
        }
        Ok(Some(item_from(&row)))
    }

    async fn sweep_ttl(&self) -> Result<usize, GraphError> {
        let n = sqlx::query(STORE_SWEEP_SQL).bind(self.clock.now()).execute(&self.pool).await.map_err(gerr)?.rows_affected();
        Ok(n as usize)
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
        let now = self.clock.now();
        let expires_at = ttl_minutes.map(|m| expiry_after(now, m));
        let vectors = self.embed_value(&value, &index).await?;
        let prefix = namespace.join(".");
        let backend = self.backend();
        let mut tx = self.pool.begin().await.map_err(gerr)?;
        sqlx::query(STORE_UPSERT_SQL).bind(&prefix).bind(key).bind(&value).bind(now).bind(expires_at).bind(ttl_minutes).execute(&mut *tx).await.map_err(gerr)?;
        if self.index.is_some() {
            sqlx::query("DELETE FROM store_vectors WHERE prefix = $1 AND key = $2").bind(&prefix).bind(key).execute(&mut *tx).await.map_err(gerr)?;
            for (field, v) in vectors {
                let q = match backend {
                    VectorBackend::Pgvector => {
                        sqlx::query("INSERT INTO store_vectors (prefix, key, field_name, embedding) VALUES ($1, $2, $3, $4::text::vector)").bind(&prefix).bind(key).bind(field).bind(vector_literal(&v))
                    }
                    VectorBackend::Rust => sqlx::query("INSERT INTO store_vectors (prefix, key, field_name, embedding) VALUES ($1, $2, $3, $4)").bind(&prefix).bind(key).bind(field).bind(v),
                };
                q.execute(&mut *tx).await.map_err(gerr)?;
            }
        }
        tx.commit().await.map_err(gerr)
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<(), GraphError> {
        sqlx::query("DELETE FROM store WHERE prefix = $1 AND key = $2").bind(namespace.join(".")).bind(key).execute(&self.pool).await.map_err(gerr)?;
        Ok(())
    }

    async fn search(&self, namespace_prefix: &[String], options: SearchOptions) -> Result<Vec<SearchItem>, GraphError> {
        self.search_with_refresh(namespace_prefix, options, None).await
    }

    async fn search_with_refresh(&self, namespace_prefix: &[String], options: SearchOptions, refresh_ttl: Option<bool>) -> Result<Vec<SearchItem>, GraphError> {
        let query_vec = match (&options.query, &self.index) {
            (Some(q), Some((cfg, _))) => Some(cfg.embedder.embed_query(q, &ExecutionContext::new()).await.map_err(gerr)?),
            _ => None,
        };
        let now = self.clock.now();
        let live = self.live_at(now);
        let filter = options.filter.as_ref();
        let out: Vec<SearchItem> = match query_vec {
            None => {
                let (sql, params) = build_search_query(namespace_prefix, filter, options.limit, options.offset, None, live)?;
                let rows = bind_params(sqlx::query(&sql), &params).fetch_all(&self.pool).await.map_err(gerr)?;
                rows.iter().map(|r| SearchItem { item: item_from(r), score: None }).collect()
            }
            Some(qv) if self.backend() == VectorBackend::Pgvector => {
                let (sql, params) = build_search_query(namespace_prefix, filter, options.limit, options.offset, Some(&vector_literal(&qv)), live)?;
                let rows = bind_params(sqlx::query(&sql), &params).fetch_all(&self.pool).await.map_err(gerr)?;
                rows.iter().map(|r| SearchItem { item: item_from(r), score: r.get::<Option<f64>, _>("score") }).collect()
            }
            Some(qv) => {
                let (sql, params) = build_candidates_query(namespace_prefix, filter, live)?;
                let rows = bind_params(sqlx::query(&sql), &params).fetch_all(&self.pool).await.map_err(gerr)?;
                let mut best: HashMap<(String, String), (f64, Item)> = HashMap::new();
                for r in &rows {
                    let item = item_from(r);
                    let score = cosine(&qv, &r.get::<Vec<f32>, _>("embedding"));
                    let k = (r.get::<String, _>("prefix"), item.key.clone());
                    match best.get_mut(&k) {
                        Some(e) if e.0 >= score => {}
                        _ => {
                            best.insert(k, (score, item));
                        }
                    }
                }
                let mut v: Vec<(f64, Item)> = best.into_values().collect();
                v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then_with(|| (&a.1.namespace, &a.1.key).cmp(&(&b.1.namespace, &b.1.key))));
                v.into_iter().skip(options.offset).take(options.limit).map(|(s, item)| SearchItem { item, score: Some(s) }).collect()
            }
        };
        if resolve_refresh(self.ttl.as_ref(), refresh_ttl) {
            let items: Vec<(String, String)> = out.iter().map(|si| (si.item.namespace.join("."), si.item.key.clone())).collect();
            self.refresh(now, &items).await?;
        }
        Ok(out)
    }

    async fn list_namespaces(&self, options: ListNamespacesOptions) -> Result<Vec<Vec<String>>, GraphError> {
        let (sql, params) = build_list_namespaces_query(&options, self.live_at(self.clock.now()));
        let rows = bind_params(sqlx::query(&sql), &params).fetch_all(&self.pool).await.map_err(gerr)?;
        Ok(rows.iter().map(|r| split_ns(&r.get::<String, _>("tp"))).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ns(p: &[&str]) -> Vec<String> {
        p.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn like_escaping_and_prefix_condition() {
        assert_eq!(escape_like(r"a_b%c\d"), r"a\_b\%c\\d");
        let (sql, p) = build_search_query(&ns(&["foo", "b_r"]), None, 10, 5, None, None).unwrap();
        assert!(sql.contains(r"(s.prefix = $1 OR s.prefix LIKE $2 ESCAPE '\')"), "{sql}");
        assert_eq!(p[0], PgParam::Text("foo.b_r".into()));
        assert_eq!(p[1], PgParam::Text(r"foo.b\_r.%".into()));
        assert!(sql.ends_with("ORDER BY s.updated_at DESC, s.prefix, s.key LIMIT $3 OFFSET $4"));
        assert_eq!(p[2..], [PgParam::Int(10), PgParam::Int(5)]);
        let (sql, p) = build_search_query(&[], None, 1, 0, None, None).unwrap();
        assert!(!sql.contains("WHERE") && p.len() == 2);
    }

    #[test]
    fn filter_sql_uses_bound_parameters_only() {
        let f = json!({"color": "red", "age": {"$gt": 25, "$ne": 3}, "meta": {"a": 1}, "s": {"$lte": "m"}, "t": {"$eq": [1]}}).as_object().cloned().unwrap();
        let (sql, p) = build_search_query(&ns(&["u"]), Some(&f), 10, 0, None, None).unwrap();
        assert!(!sql.contains("red") && !sql.contains("color") && !sql.contains("25"), "{sql}");
        assert!(sql.contains("s.value->$3::text = $4::jsonb"), "{sql}");
        assert!(sql.contains("::numeric > $"), "{sql}");
        assert!(sql.contains("IS DISTINCT FROM"));
        assert!(sql.contains("s.value->$") && sql.contains("@> $"));
        assert!(sql.contains("s.value->>$") && sql.contains("<= $"));
        assert!(p.contains(&PgParam::Json(json!("red"))));
        assert!(p.contains(&PgParam::Text("25".into())));
        // placeholders are dense: $1..$N with N = params
        for i in 1..=p.len() {
            assert!(sql.contains(&format!("${i}")), "missing ${i} in {sql}");
        }
    }

    #[test]
    fn unsupported_operators_error() {
        let f = json!({"a": {"$regex": "x"}}).as_object().cloned().unwrap();
        assert_eq!(build_search_query(&[], Some(&f), 1, 0, None, None).unwrap_err().to_string(), "store error: Unsupported operator: $regex");
        let f = json!({"a": {"$gt": [1]}}).as_object().cloned().unwrap();
        assert!(build_search_query(&[], Some(&f), 1, 0, None, None).is_err());
    }

    #[test]
    fn vector_query_ranks_by_cosine_distance_and_dedupes() {
        let (sql, p) = build_search_query(&ns(&["m"]), None, 3, 1, Some("[1,0]"), None).unwrap();
        assert!(sql.contains("1 - (sv.embedding <=> $1::text::vector) AS score"));
        assert!(sql.contains("DISTINCT ON (prefix, key)"));
        assert!(sql.ends_with("ORDER BY score DESC, prefix, key LIMIT $4 OFFSET $5"), "{sql}");
        assert_eq!(p[0], PgParam::Text("[1,0]".into()));
        assert_eq!(vector_literal(&[1.0, 0.5, -2.0]), "[1,0.5,-2]");
    }

    #[test]
    fn namespace_patterns() {
        assert_eq!(namespace_match_pattern(&ns(&["a", "*", "b"]), false), r"^a\.[^.]+\.b(\.|\Z)");
        assert_eq!(namespace_match_pattern(&ns(&["b"]), true), r"(^|\.)b\Z");
        assert_eq!(namespace_match_pattern(&ns(&["a-b", "c d"]), false), r"^a\-b\.c\ d(\.|\Z)");
        let re = regex_like_check(&namespace_match_pattern(&ns(&["a", "*"]), false));
        assert!(re);
    }

    // minimal sanity check of the generated shape without a regex engine dependency
    fn regex_like_check(p: &str) -> bool {
        p.starts_with('^') && p.ends_with(r"(\.|\Z)")
    }

    #[test]
    fn list_namespaces_query() {
        let opts = ListNamespacesOptions { prefix: Some(ns(&["a", "*"])), suffix: Some(ns(&["z"])), max_depth: Some(2), limit: 7, offset: 3 };
        let (sql, p) = build_list_namespaces_query(&opts, None);
        assert!(sql.contains("WHERE prefix ~ $1 AND prefix ~ $2"), "{sql}");
        assert!(sql.contains("(string_to_array(prefix, '.'))[1:2]"));
        assert!(sql.ends_with("ORDER BY tp LIMIT $3 OFFSET $4"));
        assert_eq!(p[2..], [PgParam::Int(7), PgParam::Int(3)]);
        let (sql, p) = build_list_namespaces_query(&ListNamespacesOptions::default(), None);
        assert!(!sql.contains("WHERE") && sql.contains("(prefix) COLLATE") && p.len() == 2);
        // empty paths are skipped
        let (sql, _) = build_list_namespaces_query(&ListNamespacesOptions { prefix: Some(vec![]), ..Default::default() }, None);
        assert!(!sql.contains("WHERE"));
    }

    #[test]
    fn migrations_per_backend() {
        assert_eq!(store_migrations().len(), 5);
        assert!(store_migrations()[1].contains("CONCURRENTLY"));
        let pg = vector_migrations(VectorBackend::Pgvector, 8);
        assert!(pg[0].contains("embedding vector(8) NOT NULL") && pg[1].contains("hnsw"));
        let rs = vector_migrations(VectorBackend::Rust, 8);
        assert_eq!(rs.len(), 1);
        assert!(rs[0].contains("embedding real[] NOT NULL") && rs[0].contains("ON DELETE CASCADE"));
    }

    #[test]
    fn text_extraction_and_cosine() {
        let v = json!({"a": {"b": ["x", "y"]}, "n": 3});
        assert_eq!(texts_at_path(&v, "a.b[*]"), vec!["x", "y"]);
        assert_eq!(texts_at_path(&v, "a.b[-1]"), vec!["y"]);
        assert_eq!(texts_at_path(&v, "n"), vec!["3"]);
        assert!((cosine(&[1.0, 1.0], &[1.0, 1.0]) - 1.0).abs() < 1e-9);
        assert_eq!(cosine(&[0.0], &[1.0]), 0.0);
    }

    #[test]
    fn expiry_filter_and_ttl_sql() {
        let now = chrono::Utc::now();
        let f = json!({"a": 1}).as_object().cloned().unwrap();
        let (sql, p) = build_search_query(&ns(&["u"]), Some(&f), 10, 0, None, Some(now)).unwrap();
        assert!(sql.contains("(s.expires_at IS NULL OR s.expires_at > $"), "{sql}");
        assert!(p.contains(&PgParam::Time(now)));
        for i in 1..=p.len() {
            assert!(sql.contains(&format!("${i}")), "missing ${i} in {sql}");
        }
        let (sql, p) = build_search_query(&ns(&["u"]), None, 10, 0, None, None).unwrap();
        assert!(!sql.contains("expires_at") && p.len() == 4);
        let (sql, p) = build_list_namespaces_query(&ListNamespacesOptions::default(), Some(now));
        assert!(sql.contains("WHERE (expires_at IS NULL OR expires_at > $1)") && sql.ends_with("LIMIT $2 OFFSET $3"), "{sql}");
        assert_eq!(p[0], PgParam::Time(now));
        assert!(STORE_UPSERT_SQL.contains("expires_at = EXCLUDED.expires_at") && STORE_UPSERT_SQL.contains("ttl_minutes = EXCLUDED.ttl_minutes"));
        assert!(!STORE_UPSERT_SQL.contains("created_at = EXCLUDED"), "created_at is preserved on update");
        assert!(STORE_REFRESH_SQL.contains("ttl_minutes IS NOT NULL") && STORE_REFRESH_SQL.contains("expires_at > $3"));
        assert!(STORE_SWEEP_SQL.contains("expires_at <= $1"));
    }

    #[test]
    fn ttl_migrations_are_appended_not_edited() {
        let m = store_migrations();
        assert_eq!(m.len(), 5);
        assert!(m[0].starts_with("CREATE TABLE IF NOT EXISTS store ") && !m[0].contains("expires_at"), "applied migrations are untouched");
        assert!(m[2].contains("ADD COLUMN IF NOT EXISTS expires_at") && m[3].contains("ADD COLUMN IF NOT EXISTS ttl_minutes DOUBLE PRECISION"));
        assert!(m[4].contains("CONCURRENTLY") && m[4].contains("WHERE expires_at IS NOT NULL"));
    }
}
