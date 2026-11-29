//! Postgres implementations of the execution journal ([`PostgresExecutionStore`]) and of the
//! checkpoint / approval stores ([`PostgresCheckpointStore`]), for runs shared by several hosts.
//!
//! The tables are the SQLite ones (`nexura_exec_*`, `nexura_run_checkpoints`, `nexura_run_claims`,
//! `nexura_sdk_approvals`, `nexura_meta`; the journal DDL is the same migration `1`, applied
//! through the same `nexura_exec_migrations` ledger) and the transaction rules are the shared
//! [`Txn`] ones, so every journal guarantee of the SQLite store holds here:
//!
//! * every mutation locks the run row (`SELECT ... FOR UPDATE`) and reads the lease clock from the
//!   *database* (`clock_timestamp()`) after that lock is taken, so a wait for the lock can never
//!   revive an expired lease and hosts with skewed clocks agree on expiry;
//! * run rows are updated only while `(fencing_token, revision, lease_owner)` are unchanged;
//! * `init_db` and the migrations run under a transaction-scoped advisory lock, so several
//!   processes may open the same database at once;
//! * a checkpoint claim is one atomic `INSERT .. ON CONFLICT DO UPDATE .. WHERE` statement.
//!
//! All statements are plain runtime queries built by the pure functions of [`sql`] (unit tested
//! without a database). Connection URLs never appear in error messages. Live tests are
//! `#[ignore]`d and read `NEXURA_TEST_POSTGRES_URL`.
//!
//! One difference from SQLite: the checkpoint fence of [`PostgresCheckpointStore::save_fenced`]
//! locks the claim row when it exists; a writer without an owner that races a first claim may
//! write one checkpoint just before the claim lands (the SQLite store's single write lock rules
//! that out). Such a writer is not a lease holder, which is the case the fence only reports when
//! a claim is already live.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::{NexuraError, Result};
use serde_json::{Map, Value};
use sqlx::postgres::{PgConnectOptions, PgPool, PgPoolOptions};
use sqlx::{PgConnection, Row};

use super::contracts::*;
use super::exec_store::{build_run, recoverable, ExecutionStore, Txn};
use super::sqlite::{CHECKPOINT_SCHEMA, EXEC_MIGRATIONS};
use crate::checkpoint::{check_fence, ApprovalStore, CheckpointStore};

/// Pure builders of the Postgres statements (numbered `$n` placeholders) and the fixed SQL of the
/// stores. Nothing here touches a database.
pub mod sql {
    /// Run-scoped lock key of the schema setup (`pg_advisory_xact_lock`).
    pub const SCHEMA_LOCK_KEY: i64 = 0x6e78_7572_6578_0001;

    /// Seconds since the epoch by the database clock, read inside the statement's transaction.
    pub const CLOCK: &str = "SELECT extract(epoch FROM clock_timestamp())::float8 AS now";

    /// Checkpoint, claim, approval and meta tables (the SQLite layout, `workspace_id` scoped).
    pub const CHECKPOINT_DDL: &[&str] = &[
        "CREATE TABLE IF NOT EXISTS nexura_run_checkpoints (
            workspace_id TEXT NOT NULL, run_id TEXT NOT NULL, data TEXT NOT NULL,
            updated_at DOUBLE PRECISION NOT NULL, PRIMARY KEY (workspace_id, run_id))",
        "CREATE TABLE IF NOT EXISTS nexura_run_claims (
            workspace_id TEXT NOT NULL, run_id TEXT NOT NULL, owner TEXT NOT NULL,
            expires_at DOUBLE PRECISION NOT NULL, lease_seconds DOUBLE PRECISION NOT NULL,
            PRIMARY KEY (workspace_id, run_id))",
        "CREATE TABLE IF NOT EXISTS nexura_sdk_approvals (
            workspace_id TEXT NOT NULL, approval_id TEXT NOT NULL, payload TEXT NOT NULL,
            expires_at DOUBLE PRECISION NOT NULL, consumed_at DOUBLE PRECISION,
            PRIMARY KEY (workspace_id, approval_id))",
        "CREATE TABLE IF NOT EXISTS nexura_meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)",
    ];

    /// The migrations ledger table.
    pub const LEDGER_DDL: &str = "CREATE TABLE IF NOT EXISTS nexura_exec_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at DOUBLE PRECISION NOT NULL)";

    /// `$from, $from+1, ..` (`n` placeholders).
    pub fn placeholders(from: usize, n: usize) -> String {
        (from..from + n).map(|i| format!("${i}")).collect::<Vec<_>>().join(", ")
    }

    /// `INSERT INTO table (cols) VALUES ($1, ..)`.
    pub fn insert(table: &str, cols: &[&str]) -> String {
        format!("INSERT INTO {table} ({}) VALUES ({})", cols.join(", "), placeholders(1, cols.len()))
    }

    /// An insert that does nothing when the primary key exists.
    pub fn insert_if_absent(table: &str, cols: &[&str], key: &[&str]) -> String {
        format!("{} ON CONFLICT ({}) DO NOTHING", insert(table, cols), key.join(", "))
    }

    /// An insert that overwrites every non-key column when the key exists.
    pub fn upsert(table: &str, cols: &[&str], key: &[&str]) -> String {
        let sets = cols.iter().filter(|c| !key.contains(c)).map(|c| format!("{c}=EXCLUDED.{c}")).collect::<Vec<_>>().join(", ");
        format!("{} ON CONFLICT ({}) DO UPDATE SET {sets}", insert(table, cols), key.join(", "))
    }

    /// `SELECT cols FROM table WHERE a=$1 AND b=$2` (`suffix`, e.g. `FOR UPDATE`, is appended).
    pub fn select(table: &str, cols: &str, key: &[&str], suffix: &str) -> String {
        let cond = key.iter().enumerate().map(|(i, k)| format!("{k}=${}", i + 1)).collect::<Vec<_>>().join(" AND ");
        let tail = if suffix.is_empty() { String::new() } else { format!(" {suffix}") };
        format!("SELECT {cols} FROM {table} WHERE {cond}{tail}")
    }

    /// `DELETE FROM table WHERE a=$1 AND b=$2`.
    pub fn delete(table: &str, key: &[&str]) -> String {
        let cond = key.iter().enumerate().map(|(i, k)| format!("{k}=${}", i + 1)).collect::<Vec<_>>().join(" AND ");
        format!("DELETE FROM {table} WHERE {cond}")
    }

    /// Columns of a run row (the integer version columns widened, so tables created with 4-byte
    /// integers by another client decode the same way).
    pub const RUN_COLUMNS: &str = "run_json, definition_digest, journal_schema_version::bigint AS journal_schema_version, state_version::bigint AS state_version, status, lease_owner, lease_expires_at, fencing_token, revision";

    /// Lock and read one run (`$1` workspace, `$2` run).
    pub fn lock_run() -> String {
        select("nexura_exec_runs", RUN_COLUMNS, &["workspace_id", "run_id"], "FOR UPDATE")
    }

    /// Read one run without a lock.
    pub fn read_run() -> String {
        select("nexura_exec_runs", RUN_COLUMNS, &["workspace_id", "run_id"], "")
    }

    /// The fenced run update: `$1..$9` new values, `$10 $11` identity, `$12 $13` the fencing token
    /// and revision read under the lock, `$14` the lease owner then (NULL-safe comparison).
    pub fn update_run() -> String {
        "UPDATE nexura_exec_runs SET definition_digest=$1, journal_schema_version=$2, state_version=$3, status=$4, lease_owner=$5, lease_expires_at=$6, fencing_token=$7, revision=$8, run_json=$9 \
         WHERE workspace_id=$10 AND run_id=$11 AND fencing_token=$12 AND revision=$13 AND lease_owner IS NOT DISTINCT FROM $14"
            .to_string()
    }

    /// Insert a run row.
    pub fn insert_run() -> String {
        insert_if_absent(
            "nexura_exec_runs",
            &["workspace_id", "run_id", "definition_digest", "journal_schema_version", "state_version", "status", "lease_owner", "lease_expires_at", "fencing_token", "revision", "run_json"],
            &["workspace_id", "run_id"],
        )
    }

    /// Insert or replace a step (`$1 $2` identity, `$3` key, `$4 $5` intent and outcome JSON).
    pub fn upsert_step() -> String {
        upsert("nexura_exec_steps", &["workspace_id", "run_id", "step_key", "intent_json", "outcome_json"], &["workspace_id", "run_id", "step_key"])
    }

    /// Insert or replace an effect.
    pub fn upsert_effect() -> String {
        upsert(
            "nexura_exec_effects",
            &["workspace_id", "run_id", "effect_id", "idempotency_key", "status", "resolution", "resolved_by", "record_json"],
            &["workspace_id", "run_id", "effect_id"],
        )
    }

    /// Append an event.
    pub fn insert_event() -> String {
        insert("nexura_exec_events", &["workspace_id", "run_id", "sequence", "event_type", "payload_json", "timestamp"])
    }

    /// Take or renew a checkpoint claim atomically. `$1` workspace, `$2` run, `$3` owner, `$4`
    /// lease seconds. Returns a row only when the claim now belongs to `$3` (it was free, expired
    /// by the database clock, or already `$3`'s).
    pub fn claim_run() -> String {
        "WITH c AS (SELECT extract(epoch FROM clock_timestamp())::float8 AS now) \
         INSERT INTO nexura_run_claims AS t (workspace_id, run_id, owner, expires_at, lease_seconds) \
         SELECT $1::text, $2::text, $3::text, c.now + $4::float8, $4::float8 FROM c \
         ON CONFLICT (workspace_id, run_id) DO UPDATE SET owner=EXCLUDED.owner, expires_at=EXCLUDED.expires_at, lease_seconds=EXCLUDED.lease_seconds \
         WHERE t.owner = EXCLUDED.owner OR t.expires_at <= (SELECT now FROM c) \
         RETURNING t.owner"
            .to_string()
    }

    /// Renew the holder's claim from the database clock (`$1` workspace, `$2` run, `$3` owner).
    pub fn renew_claim() -> String {
        "UPDATE nexura_run_claims SET expires_at = extract(epoch FROM clock_timestamp())::float8 + lease_seconds WHERE workspace_id=$1 AND run_id=$2 AND owner=$3".to_string()
    }

    /// Consume an approval (`$1` now, `$2` workspace, `$3` id, `$4` payload).
    pub fn consume_approval() -> String {
        "UPDATE nexura_sdk_approvals SET consumed_at=$1 WHERE workspace_id=$2 AND approval_id=$3 AND payload=$4 AND consumed_at IS NULL AND expires_at>$1".to_string()
    }

    /// Checkpoint upsert (`$1 $2` identity, `$3` data, `$4` updated_at).
    pub fn upsert_checkpoint() -> String {
        upsert("nexura_run_checkpoints", &["workspace_id", "run_id", "data", "updated_at"], &["workspace_id", "run_id"])
    }

    /// Run ids with a checkpoint, oldest first (`$1` workspace, `$2` limit).
    pub fn list_incomplete() -> String {
        "SELECT run_id FROM nexura_run_checkpoints WHERE workspace_id=$1 ORDER BY updated_at, run_id LIMIT $2".to_string()
    }

    /// Running or interrupted runs (the lease test is made against the database clock in Rust).
    pub fn list_open_runs() -> String {
        format!("SELECT {RUN_COLUMNS} FROM nexura_exec_runs WHERE status IN ('running', 'interrupted') ORDER BY workspace_id, run_id")
    }
}

fn db_err(e: sqlx::Error) -> NexuraError {
    NexuraError::Storage(format!("postgres: {e}"))
}

fn json_err(e: serde_json::Error) -> NexuraError {
    NexuraError::Serialization(e.to_string())
}

/// Connection settings of the Postgres stores.
#[derive(Debug, Clone)]
pub struct PostgresOptions {
    /// Largest connection pool (default 8).
    pub max_connections: u32,
    /// How long to wait for a free connection (default 10 s).
    pub acquire_timeout: Duration,
}

impl Default for PostgresOptions {
    fn default() -> Self {
        Self { max_connections: 8, acquire_timeout: Duration::from_secs(10) }
    }
}

/// Remove the URL (and its password) from an error message before it is shown or logged.
fn scrub(message: String, url: &str) -> String {
    let mut out = message.replace(url, "<postgres url>");
    if let Some(pass) = url.split("://").nth(1).and_then(|rest| rest.split('@').next()).and_then(|auth| auth.split_once(':')).map(|(_, p)| p.to_string()) {
        if !pass.is_empty() {
            out = out.replace(&pass, "***");
        }
    }
    out
}

async fn connect_pool(url: &str, opts: &PostgresOptions) -> Result<PgPool> {
    let parsed: PgConnectOptions = url.parse().map_err(|_| NexuraError::Config("invalid Postgres connection URL".into()))?;
    PgPoolOptions::new()
        .max_connections(opts.max_connections.max(1))
        .acquire_timeout(opts.acquire_timeout)
        .connect_with(parsed.clone())
        .await
        .map_err(|e| NexuraError::Storage(scrub(format!("postgres: cannot connect: {e}"), url)))
}

async fn db_now(c: &mut PgConnection) -> Result<f64> {
    let row = sqlx::query(sql::CLOCK).fetch_one(&mut *c).await.map_err(db_err)?;
    row.try_get::<f64, _>("now").map_err(db_err)
}

async fn schema_lock(c: &mut PgConnection) -> Result<()> {
    sqlx::query("SELECT pg_advisory_xact_lock($1)").bind(sql::SCHEMA_LOCK_KEY).execute(&mut *c).await.map_err(db_err)?;
    Ok(())
}

/// Apply the journal migrations (under the advisory lock). Refuses a newer release's ledger.
async fn init_exec_tables(pool: &PgPool) -> Result<()> {
    let mut tx = pool.begin().await.map_err(db_err)?;
    schema_lock(&mut tx).await?;
    // A ledger written by an older `nexura-runtime` has a `checksum` column and the journal as
    // version 2; the shared ledger is `(version, name, applied_at)` with the journal as version 1.
    let legacy: bool = sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = current_schema() AND table_name = 'nexura_exec_migrations' AND column_name = 'checksum')")
        .fetch_one(&mut *tx)
        .await
        .map_err(db_err)?;
    if legacy {
        sqlx::query("ALTER TABLE nexura_exec_migrations DROP COLUMN checksum").execute(&mut *tx).await.map_err(db_err)?;
        sqlx::query("UPDATE nexura_exec_migrations SET version = 1 WHERE version = 2 AND name = 'execution_contract_v1'").execute(&mut *tx).await.map_err(db_err)?;
    }
    sqlx::query(sql::LEDGER_DDL).execute(&mut *tx).await.map_err(db_err)?;
    let applied: Vec<i64> = sqlx::query("SELECT version::bigint AS version FROM nexura_exec_migrations")
        .fetch_all(&mut *tx)
        .await
        .map_err(db_err)?
        .iter()
        .map(|r| r.get::<i64, _>("version"))
        .collect();
    if let Some(v) = applied.iter().find(|v| !EXEC_MIGRATIONS.iter().any(|(k, _, _)| k == *v)) {
        return Err(NexuraError::Storage(format!("Unsupported execution migration version {v}; this database was written by a newer release.")));
    }
    let now = db_now(&mut tx).await?;
    for (version, name, statements) in EXEC_MIGRATIONS {
        if applied.contains(version) {
            continue;
        }
        for s in *statements {
            sqlx::query(s).execute(&mut *tx).await.map_err(db_err)?;
        }
        sqlx::query(&sql::insert("nexura_exec_migrations", &["version", "name", "applied_at"]))
            .bind(*version as i32)
            .bind(*name)
            .bind(now)
            .execute(&mut *tx)
            .await
            .map_err(db_err)?;
    }
    tx.commit().await.map_err(db_err)
}

async fn init_checkpoint_tables(pool: &PgPool) -> Result<()> {
    let mut tx = pool.begin().await.map_err(db_err)?;
    schema_lock(&mut tx).await?;
    for ddl in sql::CHECKPOINT_DDL {
        sqlx::query(ddl).execute(&mut *tx).await.map_err(db_err)?;
    }
    let row = sqlx::query("SELECT v FROM nexura_meta WHERE k='checkpoint_schema'").fetch_optional(&mut *tx).await.map_err(db_err)?;
    match row {
        None => {
            sqlx::query("INSERT INTO nexura_meta (k, v) VALUES ('checkpoint_schema', $1)").bind(CHECKPOINT_SCHEMA).execute(&mut *tx).await.map_err(db_err)?;
        }
        Some(r) => {
            let v: String = r.try_get("v").map_err(db_err)?;
            if v != CHECKPOINT_SCHEMA {
                return Err(NexuraError::Storage(format!("Unsupported checkpoint_schema '{v}' (expected '{CHECKPOINT_SCHEMA}'); this database was written by a different release.")));
            }
        }
    }
    tx.commit().await.map_err(db_err)
}

// ------------------------------------------------------------------------------- journal

/// Postgres [`ExecutionStore`] (the journal of `nexura_exec_*` tables).
#[derive(Clone)]
pub struct PostgresExecutionStore {
    pool: PgPool,
}

impl PostgresExecutionStore {
    /// Connect to `url` and apply the journal migrations.
    pub async fn connect(url: &str) -> Result<Self> {
        Self::connect_with(url, PostgresOptions::default()).await
    }

    /// [`connect`](Self::connect) with pool settings.
    pub async fn connect_with(url: &str, opts: PostgresOptions) -> Result<Self> {
        let pool = connect_pool(url, &opts).await?;
        init_exec_tables(&pool).await?;
        Ok(Self { pool })
    }

    async fn load_run(c: &mut PgConnection, id: &ExecutionId, lock: bool) -> Result<ExecutionRun> {
        let q = if lock { sql::lock_run() } else { sql::read_run() };
        let row = sqlx::query(&q)
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_optional(&mut *c)
            .await
            .map_err(db_err)?
            .ok_or_else(|| NexuraError::NotFound(format!("run '{}'", id.run_id)))?;
        run_from_row(&row)
    }

    async fn load_step(c: &mut PgConnection, id: &ExecutionId, key: &str) -> Result<Option<ExecutionStep>> {
        let row = sqlx::query(&sql::select("nexura_exec_steps", "intent_json, outcome_json", &["workspace_id", "run_id", "step_key"], ""))
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .bind(key)
            .fetch_optional(&mut *c)
            .await
            .map_err(db_err)?;
        row.map(|r| step_from_row(&r)).transpose()
    }

    async fn load_effect(c: &mut PgConnection, id: &ExecutionId, effect_id: &str) -> Result<Option<EffectRecord>> {
        let row = sqlx::query(&sql::select("nexura_exec_effects", "record_json", &["workspace_id", "run_id", "effect_id"], ""))
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .bind(effect_id)
            .fetch_optional(&mut *c)
            .await
            .map_err(db_err)?;
        row.map(|r| serde_json::from_str(&r.get::<String, _>("record_json")).map_err(json_err)).transpose()
    }

    async fn last_sequence(c: &mut PgConnection, id: &ExecutionId) -> Result<i64> {
        let row = sqlx::query("SELECT COALESCE(MAX(sequence), 0)::bigint AS s FROM nexura_exec_events WHERE workspace_id=$1 AND run_id=$2")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_one(&mut *c)
            .await
            .map_err(db_err)?;
        row.try_get("s").map_err(db_err)
    }

    /// Run `f` in a transaction that holds the run's row lock, on a view of the run containing the
    /// named steps and effects; persist what it changed.
    async fn edit<T>(&self, id: &ExecutionId, step_keys: &[String], effect_ids: &[String], f: impl FnOnce(&mut Txn) -> Result<T>) -> Result<T> {
        let mut tx = self.pool.begin().await.map_err(db_err)?;
        let run = Self::load_run(&mut tx, id, true).await?;
        // the clock is read after the row lock is held
        let now = db_now(&mut tx).await?;
        let mut steps = BTreeMap::new();
        for k in step_keys {
            if let Some(s) = Self::load_step(&mut tx, id, k).await? {
                steps.insert(k.clone(), s);
            }
        }
        let mut effects = BTreeMap::new();
        for e in effect_ids {
            if let Some(r) = Self::load_effect(&mut tx, id, e).await? {
                effects.insert(e.clone(), r);
            }
        }
        let last = Self::last_sequence(&mut tx, id).await?;
        let before = (run.fencing_token, run.revision, run.lease_owner.clone());
        let mut txn = Txn::new(run, steps, effects, last, now);
        let out = f(&mut txn)?;
        if txn.run_dirty {
            let r = &txn.run;
            let changed = sqlx::query(&sql::update_run())
                .bind(&r.definition_digest)
                .bind(r.journal_schema_version as i32)
                .bind(r.state_version as i32)
                .bind(r.status.as_str())
                .bind(&r.lease_owner)
                .bind(r.lease_expires_at)
                .bind(r.fencing_token as i64)
                .bind(r.revision)
                .bind(serde_json::to_string(r).map_err(json_err)?)
                .bind(&id.workspace_id)
                .bind(&id.run_id)
                .bind(before.0 as i64)
                .bind(before.1)
                .bind(&before.2)
                .execute(&mut *tx)
                .await
                .map_err(db_err)?
                .rows_affected();
            if changed != 1 {
                return Err(lease_lost("Fenced journal update refused."));
            }
        }
        for key in &txn.dirty_steps {
            let Some(step) = txn.steps.get(key) else { continue };
            let intent = step.intent.as_ref().map(serde_json::to_string).transpose().map_err(json_err)?;
            let outcome = step.outcome.as_ref().map(serde_json::to_string).transpose().map_err(json_err)?;
            sqlx::query(&sql::upsert_step()).bind(&id.workspace_id).bind(&id.run_id).bind(key).bind(intent).bind(outcome).execute(&mut *tx).await.map_err(db_err)?;
        }
        for eid in &txn.dirty_effects {
            let Some(e) = txn.effects.get(eid) else { continue };
            sqlx::query(&sql::upsert_effect())
                .bind(&id.workspace_id)
                .bind(&id.run_id)
                .bind(eid)
                .bind(&e.intent.idempotency_key)
                .bind(e.status.as_str())
                .bind(e.resolution.map(EffectResolution::as_str))
                .bind(&e.resolved_by)
                .bind(serde_json::to_string(e).map_err(json_err)?)
                .execute(&mut *tx)
                .await
                .map_err(|err| match err {
                    sqlx::Error::Database(d) if d.is_unique_violation() => execution_conflict("Idempotency key is already used by another effect."),
                    other => db_err(other),
                })?;
        }
        for ev in &txn.new_events {
            sqlx::query(&sql::insert_event())
                .bind(&id.workspace_id)
                .bind(&id.run_id)
                .bind(ev.sequence)
                .bind(&ev.event_type)
                .bind(serde_json::to_string(&ev.payload).map_err(json_err)?)
                .bind(ev.timestamp)
                .execute(&mut *tx)
                .await
                .map_err(db_err)?;
        }
        tx.commit().await.map_err(db_err)?;
        Ok(out)
    }
}

fn run_from_row(row: &sqlx::postgres::PgRow) -> Result<ExecutionRun> {
    let mut run: ExecutionRun = serde_json::from_str(&row.get::<String, _>("run_json")).map_err(json_err)?;
    // indexed columns are authoritative
    run.definition_digest = row.get("definition_digest");
    run.journal_schema_version = row.get("journal_schema_version");
    run.state_version = row.get("state_version");
    run.status = ExecutionStatus::parse(&row.get::<String, _>("status"))?;
    run.lease_owner = row.get("lease_owner");
    run.lease_expires_at = row.get("lease_expires_at");
    run.fencing_token = row.get::<i64, _>("fencing_token") as u64;
    run.revision = row.get("revision");
    if run.journal_schema_version > JOURNAL_SCHEMA_VERSION || run.state_version > STATE_VERSION {
        return Err(NexuraError::Storage("Unsupported journal or state version; the run was written by a newer release.".into()));
    }
    Ok(run)
}

fn step_from_row(row: &sqlx::postgres::PgRow) -> Result<ExecutionStep> {
    let parse = |col: &str| -> Result<Option<String>> { row.try_get::<Option<String>, _>(col).map_err(db_err) };
    Ok(ExecutionStep {
        intent: parse("intent_json")?.map(|s| serde_json::from_str(&s)).transpose().map_err(json_err)?,
        outcome: parse("outcome_json")?.map(|s| serde_json::from_str(&s)).transpose().map_err(json_err)?,
    })
}

#[async_trait]
impl ExecutionStore for PostgresExecutionStore {
    async fn init_db(&self) -> Result<()> {
        init_exec_tables(&self.pool).await
    }

    async fn create(&self, params: CreateRun) -> Result<ExecutionRun> {
        let mut tx = self.pool.begin().await.map_err(db_err)?;
        let now = db_now(&mut tx).await?;
        let run = build_run(&params, now)?;
        let id = &run.execution_id;
        let inserted = sqlx::query(&sql::insert_run())
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .bind(&run.definition_digest)
            .bind(run.journal_schema_version as i32)
            .bind(run.state_version as i32)
            .bind(run.status.as_str())
            .bind(&run.lease_owner)
            .bind(run.lease_expires_at)
            .bind(run.fencing_token as i64)
            .bind(run.revision)
            .bind(serde_json::to_string(&run).map_err(json_err)?)
            .execute(&mut *tx)
            .await
            .map_err(db_err)?
            .rows_affected();
        if inserted != 1 {
            return Err(execution_conflict("Execution already exists."));
        }
        tx.commit().await.map_err(db_err)?;
        Ok(run)
    }

    async fn get(&self, id: &ExecutionId) -> Result<Option<ExecutionSnapshot>> {
        let mut tx = self.pool.begin().await.map_err(db_err)?;
        // one snapshot for the run, its steps, effects and events
        sqlx::query("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY").execute(&mut *tx).await.map_err(db_err)?;
        let run = match Self::load_run(&mut tx, id, false).await {
            Ok(r) => r,
            Err(NexuraError::NotFound(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut steps = BTreeMap::new();
        for row in sqlx::query("SELECT step_key, intent_json, outcome_json FROM nexura_exec_steps WHERE workspace_id=$1 AND run_id=$2")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_all(&mut *tx)
            .await
            .map_err(db_err)?
        {
            steps.insert(row.get::<String, _>("step_key"), step_from_row(&row)?);
        }
        let mut effects = BTreeMap::new();
        for row in sqlx::query("SELECT effect_id, record_json FROM nexura_exec_effects WHERE workspace_id=$1 AND run_id=$2")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_all(&mut *tx)
            .await
            .map_err(db_err)?
        {
            effects.insert(row.get::<String, _>("effect_id"), serde_json::from_str(&row.get::<String, _>("record_json")).map_err(json_err)?);
        }
        let mut events = Vec::new();
        for row in sqlx::query("SELECT sequence, event_type, payload_json, timestamp FROM nexura_exec_events WHERE workspace_id=$1 AND run_id=$2 ORDER BY sequence")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_all(&mut *tx)
            .await
            .map_err(db_err)?
        {
            events.push(ExecutionEvent {
                sequence: row.get("sequence"),
                event_type: row.get("event_type"),
                payload: serde_json::from_str(&row.get::<String, _>("payload_json")).map_err(json_err)?,
                timestamp: row.get("timestamp"),
            });
        }
        Ok(Some(ExecutionSnapshot { run, steps, effects, events }))
    }

    async fn claim(&self, id: &ExecutionId, owner: &str, ttl: Duration, digest: &str) -> Result<Option<ExecutionLease>> {
        self.edit(id, &[], &[], |tx| tx.claim(owner, ttl, digest)).await
    }

    async fn renew(&self, lease: &ExecutionLease, ttl: Duration) -> Result<ExecutionLease> {
        self.edit(&lease.execution_id, &[], &[], |tx| tx.renew(lease, ttl)).await
    }

    async fn release(&self, lease: &ExecutionLease) -> Result<()> {
        self.edit(&lease.execution_id, &[], &[], |tx| tx.release(lease)).await
    }

    async fn commit(&self, lease: &ExecutionLease, req: CommitRequest) -> Result<ExecutionRun> {
        let mut keys: Vec<String> = req.steps.iter().map(|s| s.step_key().to_string()).collect();
        keys.extend(req.effects.iter().map(|e| e.intent.step_key.clone()));
        keys.sort();
        keys.dedup();
        let effect_ids: Vec<String> = req.effects.iter().map(EffectRecord::effect_id).collect();
        self.edit(&lease.execution_id, &keys, &effect_ids, |tx| tx.commit(lease, req)).await
    }

    async fn list_recoverable(&self, workspace_id: Option<&str>) -> Result<Vec<ExecutionRun>> {
        let mut c = self.pool.acquire().await.map_err(db_err)?;
        let now = db_now(&mut c).await?;
        let rows = sqlx::query(&sql::list_open_runs()).fetch_all(&mut *c).await.map_err(db_err)?;
        let mut out = Vec::new();
        for r in &rows {
            let run = run_from_row(r)?;
            if recoverable(&run, now, workspace_id) {
                out.push(run);
            }
        }
        Ok(out)
    }

    async fn resolve_effect(
        &self,
        lease: &ExecutionLease,
        effect_id: &str,
        resolution: EffectResolution,
        actor: &str,
        result: Value,
        reason: Option<&str>,
    ) -> Result<EffectRecord> {
        self.edit(&lease.execution_id, &[], &[effect_id.to_string()], |tx| tx.resolve(lease, effect_id, resolution, actor, result, reason)).await
    }

    async fn close(&self) -> Result<()> {
        self.pool.close().await;
        Ok(())
    }
}

// ------------------------------------------------------------------------------- checkpoints

/// Postgres [`CheckpointStore`] + [`ApprovalStore`], journal-capable (its
/// [`execution_store`](CheckpointStore::execution_store) is a [`PostgresExecutionStore`] on the
/// same database). Checkpoints, claims, approvals and the journal are scoped by `workspace_id`.
#[derive(Clone)]
pub struct PostgresCheckpointStore {
    pool: PgPool,
    workspace: String,
    exec: Arc<PostgresExecutionStore>,
}

impl PostgresCheckpointStore {
    /// Connect to `url` for workspace `default`, creating the tables when needed.
    pub async fn connect(url: &str) -> Result<Self> {
        Self::connect_in(url, DEFAULT_WORKSPACE, PostgresOptions::default()).await
    }

    /// Connect for an explicit workspace and pool settings.
    pub async fn connect_in(url: &str, workspace_id: impl Into<String>, opts: PostgresOptions) -> Result<Self> {
        let workspace = workspace_id.into();
        if workspace.is_empty() {
            return Err(NexuraError::Validation("workspace_id must be non-empty.".into()));
        }
        let pool = connect_pool(url, &opts).await?;
        init_checkpoint_tables(&pool).await?;
        init_exec_tables(&pool).await?;
        Ok(Self { exec: Arc::new(PostgresExecutionStore { pool: pool.clone() }), pool, workspace })
    }

    /// The journal on the same database.
    pub fn execution(&self) -> PostgresExecutionStore {
        (*self.exec).clone()
    }

    /// Close the connection pool.
    pub async fn close(&self) {
        self.pool.close().await;
    }

    /// The live claim holder of a run, locking the claim row when it exists.
    async fn live_holder(&self, c: &mut PgConnection, run_id: &str, now: f64) -> Result<Option<String>> {
        let row = sqlx::query(&sql::select("nexura_run_claims", "owner, expires_at", &["workspace_id", "run_id"], "FOR UPDATE"))
            .bind(&self.workspace)
            .bind(run_id)
            .fetch_optional(&mut *c)
            .await
            .map_err(db_err)?;
        Ok(row.filter(|r| r.get::<f64, _>("expires_at") > now).map(|r| r.get::<String, _>("owner")))
    }
}

#[async_trait]
impl CheckpointStore for PostgresCheckpointStore {
    async fn save(&self, run_id: &str, phase: &str, payload: &Value) -> Result<()> {
        self.save_fenced(run_id, phase, payload, None).await
    }

    async fn load(&self, run_id: &str) -> Result<Option<(String, Value)>> {
        let row = sqlx::query(&sql::select("nexura_run_checkpoints", "data", &["workspace_id", "run_id"], ""))
            .bind(&self.workspace)
            .bind(run_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(db_err)?;
        let Some(row) = row else { return Ok(None) };
        let v: Value = serde_json::from_str(&row.get::<String, _>("data")).map_err(json_err)?;
        let phase = v.get("phase").and_then(Value::as_str).ok_or_else(|| NexuraError::Serialization("stored checkpoint has no phase".into()))?.to_string();
        Ok(Some((phase, v)))
    }

    async fn delete(&self, run_id: &str) -> Result<()> {
        sqlx::query(&sql::delete("nexura_run_checkpoints", &["workspace_id", "run_id"])).bind(&self.workspace).bind(run_id).execute(&self.pool).await.map_err(db_err)?;
        Ok(())
    }

    async fn save_fenced(&self, run_id: &str, phase: &str, payload: &Value, owner: Option<&str>) -> Result<()> {
        let mut data: Map<String, Value> = match payload {
            Value::Object(m) => m.clone(),
            _ => return Err(NexuraError::Serialization("a checkpoint payload must be a JSON object".into())),
        };
        data.insert("phase".into(), phase.into());
        let text = serde_json::to_string(&Value::Object(data)).map_err(json_err)?;
        let mut tx = self.pool.begin().await.map_err(db_err)?;
        let now = db_now(&mut tx).await?;
        let held = self.live_holder(&mut tx, run_id, now).await?;
        if owner.is_some() || held.is_some() {
            check_fence(run_id, owner, held.as_deref())?;
        }
        if let (Some(o), Some(h)) = (owner, held.as_deref()) {
            if o == h {
                sqlx::query(&sql::renew_claim()).bind(&self.workspace).bind(run_id).bind(o).execute(&mut *tx).await.map_err(db_err)?;
            }
        }
        sqlx::query(&sql::upsert_checkpoint()).bind(&self.workspace).bind(run_id).bind(text).bind(now).execute(&mut *tx).await.map_err(db_err)?;
        tx.commit().await.map_err(db_err)
    }

    async fn delete_fenced(&self, run_id: &str, owner: Option<&str>) -> Result<()> {
        let mut tx = self.pool.begin().await.map_err(db_err)?;
        let now = db_now(&mut tx).await?;
        let held = self.live_holder(&mut tx, run_id, now).await?;
        if owner.is_some() || held.is_some() {
            check_fence(run_id, owner, held.as_deref())?;
        }
        sqlx::query(&sql::delete("nexura_run_checkpoints", &["workspace_id", "run_id"])).bind(&self.workspace).bind(run_id).execute(&mut *tx).await.map_err(db_err)?;
        tx.commit().await.map_err(db_err)
    }

    async fn claim(&self, run_id: &str, owner: &str, lease: Duration) -> Result<bool> {
        if owner.is_empty() || lease.is_zero() {
            return Err(NexuraError::Validation("claim needs an owner and a positive lease.".into()));
        }
        let row = sqlx::query(&sql::claim_run()).bind(&self.workspace).bind(run_id).bind(owner).bind(lease.as_secs_f64()).fetch_optional(&self.pool).await.map_err(db_err)?;
        Ok(row.is_some())
    }

    async fn release(&self, run_id: &str, owner: &str) -> Result<()> {
        sqlx::query("DELETE FROM nexura_run_claims WHERE workspace_id=$1 AND run_id=$2 AND owner=$3").bind(&self.workspace).bind(run_id).bind(owner).execute(&self.pool).await.map_err(db_err)?;
        Ok(())
    }

    async fn list_incomplete(&self, limit: usize) -> Result<Vec<String>> {
        let rows = sqlx::query(&sql::list_incomplete()).bind(&self.workspace).bind(limit as i64).fetch_all(&self.pool).await.map_err(db_err)?;
        Ok(rows.iter().map(|r| r.get::<String, _>("run_id")).collect())
    }

    fn execution_store(&self) -> Option<super::DynExecutionStore> {
        Some(self.exec.clone())
    }

    fn workspace_id(&self) -> String {
        self.workspace.clone()
    }
}

#[async_trait]
impl ApprovalStore for PostgresCheckpointStore {
    async fn save_approval(&self, approval_id: &str, payload: &str, expires_at: f64) -> Result<()> {
        let mut tx = self.pool.begin().await.map_err(db_err)?;
        let inserted = sqlx::query(&sql::insert_if_absent("nexura_sdk_approvals", &["workspace_id", "approval_id", "payload", "expires_at"], &["workspace_id", "approval_id"]))
        .bind(&self.workspace)
        .bind(approval_id)
        .bind(payload)
        .bind(expires_at)
        .execute(&mut *tx)
        .await
        .map_err(db_err)?
        .rows_affected();
        if inserted == 0 {
            let stored: String = sqlx::query(&sql::select("nexura_sdk_approvals", "payload", &["workspace_id", "approval_id"], "FOR UPDATE"))
                .bind(&self.workspace)
                .bind(approval_id)
                .fetch_one(&mut *tx)
                .await
                .map_err(db_err)?
                .get("payload");
            if stored != payload {
                return Err(NexuraError::ApprovalDecision("An approval with this id already exists with a different payload.".into()));
            }
        }
        tx.commit().await.map_err(db_err)
    }

    async fn load_approval(&self, approval_id: &str) -> Result<Option<String>> {
        let row = sqlx::query(&sql::select("nexura_sdk_approvals", "payload", &["workspace_id", "approval_id"], ""))
            .bind(&self.workspace)
            .bind(approval_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(db_err)?;
        Ok(row.map(|r| r.get::<String, _>("payload")))
    }

    async fn consume_approval(&self, approval_id: &str, payload: &str) -> Result<bool> {
        let now = crate::events::now_secs();
        let n = sqlx::query(&sql::consume_approval()).bind(now).bind(&self.workspace).bind(approval_id).bind(payload).execute(&self.pool).await.map_err(db_err)?.rows_affected();
        Ok(n == 1)
    }
}

#[cfg(test)]
mod tests {
    use super::sql::*;

    #[test]
    fn placeholders_are_numbered_from_the_start() {
        assert_eq!(placeholders(1, 3), "$1, $2, $3");
        assert_eq!(placeholders(4, 2), "$4, $5");
        assert_eq!(placeholders(1, 0), "");
    }

    #[test]
    fn insert_upsert_select_and_delete_builders() {
        assert_eq!(insert("t", &["a", "b"]), "INSERT INTO t (a, b) VALUES ($1, $2)");
        assert_eq!(insert_if_absent("t", &["a", "b"], &["a"]), "INSERT INTO t (a, b) VALUES ($1, $2) ON CONFLICT (a) DO NOTHING");
        assert_eq!(upsert("t", &["a", "b", "c"], &["a", "b"]), "INSERT INTO t (a, b, c) VALUES ($1, $2, $3) ON CONFLICT (a, b) DO UPDATE SET c=EXCLUDED.c");
        assert_eq!(select("t", "x, y", &["a", "b"], "FOR UPDATE"), "SELECT x, y FROM t WHERE a=$1 AND b=$2 FOR UPDATE");
        assert_eq!(select("t", "*", &["a"], ""), "SELECT * FROM t WHERE a=$1");
        assert_eq!(delete("t", &["a", "b"]), "DELETE FROM t WHERE a=$1 AND b=$2");
    }

    #[test]
    fn the_run_row_is_locked_and_the_update_is_fenced() {
        let lock = lock_run();
        assert!(lock.starts_with("SELECT run_json, definition_digest, journal_schema_version::bigint AS journal_schema_version"));
        assert!(lock.ends_with("FROM nexura_exec_runs WHERE workspace_id=$1 AND run_id=$2 FOR UPDATE"));
        assert!(!read_run().contains("FOR UPDATE"));
        let update = update_run();
        assert!(update.contains("fencing_token=$12 AND revision=$13 AND lease_owner IS NOT DISTINCT FROM $14"), "{update}");
        assert_eq!(update.matches('$').count(), 14, "every parameter is used once");
        let insert = insert_run();
        assert!(insert.ends_with("ON CONFLICT (workspace_id, run_id) DO NOTHING"));
        assert_eq!(insert.matches('$').count(), 11);
    }

    #[test]
    fn steps_effects_and_events() {
        assert_eq!(
            upsert_step(),
            "INSERT INTO nexura_exec_steps (workspace_id, run_id, step_key, intent_json, outcome_json) VALUES ($1, $2, $3, $4, $5) ON CONFLICT (workspace_id, run_id, step_key) DO UPDATE SET intent_json=EXCLUDED.intent_json, outcome_json=EXCLUDED.outcome_json"
        );
        let e = upsert_effect();
        assert!(e.contains("ON CONFLICT (workspace_id, run_id, effect_id) DO UPDATE SET idempotency_key=EXCLUDED.idempotency_key, status=EXCLUDED.status"), "{e}");
        assert!(e.contains("record_json=EXCLUDED.record_json") && e.matches('$').count() == 8);
        assert_eq!(insert_event(), "INSERT INTO nexura_exec_events (workspace_id, run_id, sequence, event_type, payload_json, timestamp) VALUES ($1, $2, $3, $4, $5, $6)");
    }

    #[test]
    fn the_claim_is_one_atomic_statement_on_the_database_clock() {
        let c = claim_run();
        assert!(c.starts_with("WITH c AS (SELECT extract(epoch FROM clock_timestamp())::float8 AS now) INSERT INTO nexura_run_claims AS t"));
        assert!(c.contains("ON CONFLICT (workspace_id, run_id) DO UPDATE SET owner=EXCLUDED.owner"));
        assert!(c.contains("WHERE t.owner = EXCLUDED.owner OR t.expires_at <= (SELECT now FROM c)"));
        assert!(c.ends_with("RETURNING t.owner"));
        assert!(renew_claim().contains("clock_timestamp()") && renew_claim().contains("lease_seconds"));
        assert!(CLOCK.contains("clock_timestamp()") && !CLOCK.contains("now()"), "transaction time would revive an expired lease");
    }

    #[test]
    fn approvals_checkpoints_and_listing() {
        assert!(consume_approval().contains("consumed_at IS NULL AND expires_at>$1"));
        assert_eq!(upsert_checkpoint(), "INSERT INTO nexura_run_checkpoints (workspace_id, run_id, data, updated_at) VALUES ($1, $2, $3, $4) ON CONFLICT (workspace_id, run_id) DO UPDATE SET data=EXCLUDED.data, updated_at=EXCLUDED.updated_at");
        assert!(list_incomplete().ends_with("ORDER BY updated_at, run_id LIMIT $2"));
        assert!(list_open_runs().contains("status IN ('running', 'interrupted')"));
    }

    #[test]
    fn the_ddl_is_valid_postgres_and_matches_the_sqlite_layout() {
        for ddl in CHECKPOINT_DDL.iter().chain(std::iter::once(&LEDGER_DDL)) {
            assert!(ddl.starts_with("CREATE TABLE IF NOT EXISTS"), "{ddl}");
            assert!(!ddl.contains("AUTOINCREMENT") && !ddl.contains("julianday") && !ddl.contains("WITHOUT ROWID"), "{ddl}");
        }
        assert!(CHECKPOINT_DDL.iter().any(|d| d.contains("nexura_run_claims") && d.contains("lease_seconds DOUBLE PRECISION NOT NULL")));
        for (_, _, statements) in super::EXEC_MIGRATIONS {
            for s in *statements {
                assert!(!s.contains("AUTOINCREMENT") && !s.contains("julianday") && !s.contains(" REAL"), "{s}");
            }
        }
    }

    #[test]
    fn connection_errors_never_show_the_url_or_the_password() {
        let url = "postgres://user:s3cret@db.internal:5432/nexura";
        let shown = super::scrub(format!("postgres: cannot connect: error connecting to {url} with password s3cret"), url);
        assert!(!shown.contains("s3cret") && !shown.contains("db.internal"), "{shown}");
    }
}
