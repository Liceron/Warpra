//! SQLite implementations of the checkpoint store, approval store and execution journal.
//!
//! One database file holds everything (`nexura_run_checkpoints`, `nexura_run_claims`,
//! `nexura_sdk_approvals`, `nexura_meta` and the `nexura_exec_*` journal tables). The file is
//! opened in WAL mode with `synchronous=FULL`, foreign keys and a 5 s busy timeout; every write
//! runs in a `BEGIN IMMEDIATE` transaction and lease expiry is judged by the database clock read
//! *after* the write lock is taken, so a lock wait can never revive an expired lease.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::{NexuraError, Result};
use serde_json::{Map, Value};
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions, SqliteSynchronous};
use sqlx::{Row, SqliteConnection, SqlitePool};

use super::contracts::*;
use super::exec_store::{build_run, recoverable, ExecutionStore, Txn};
use crate::checkpoint::{check_fence, ApprovalStore, CheckpointStore};
use crate::events::now_secs;

/// Checkpoint table layout version stored in `nexura_meta`.
pub const CHECKPOINT_SCHEMA: &str = "2";

/// Execution journal migrations: `(version, name, statements)`. Applied through the
/// `nexura_exec_migrations` ledger; a database with a newer version is refused.
pub const EXEC_MIGRATIONS: &[(i64, &str, &[&str])] = &[(
    1,
    "execution_contract_v1",
    &[
        "CREATE TABLE nexura_exec_runs (
            workspace_id TEXT NOT NULL, run_id TEXT NOT NULL,
            definition_digest TEXT NOT NULL,
            journal_schema_version INTEGER NOT NULL, state_version INTEGER NOT NULL,
            status TEXT NOT NULL, lease_owner TEXT, lease_expires_at DOUBLE PRECISION,
            fencing_token BIGINT NOT NULL, revision BIGINT NOT NULL,
            run_json TEXT NOT NULL,
            PRIMARY KEY (workspace_id, run_id)
        )",
        "CREATE TABLE nexura_exec_steps (
            workspace_id TEXT NOT NULL, run_id TEXT NOT NULL, step_key TEXT NOT NULL,
            intent_json TEXT, outcome_json TEXT,
            PRIMARY KEY (workspace_id, run_id, step_key),
            FOREIGN KEY (workspace_id, run_id) REFERENCES nexura_exec_runs (workspace_id, run_id)
        )",
        "CREATE TABLE nexura_exec_effects (
            workspace_id TEXT NOT NULL, run_id TEXT NOT NULL, effect_id TEXT NOT NULL,
            idempotency_key TEXT NOT NULL, status TEXT NOT NULL,
            resolution TEXT, resolved_by TEXT, record_json TEXT NOT NULL,
            PRIMARY KEY (workspace_id, run_id, effect_id),
            UNIQUE (workspace_id, idempotency_key),
            CHECK (status IN ('pending', 'confirmed', 'indeterminate', 'resolved')),
            CHECK ((status = 'resolved' AND resolution IS NOT NULL) OR
                   (status <> 'resolved' AND resolution IS NULL)),
            CHECK (resolution IS NULL OR resolution IN ('confirmed', 'not_applied', 'failed')),
            FOREIGN KEY (workspace_id, run_id) REFERENCES nexura_exec_runs (workspace_id, run_id)
        )",
        "CREATE TABLE nexura_exec_events (
            workspace_id TEXT NOT NULL, run_id TEXT NOT NULL, sequence BIGINT NOT NULL,
            event_type TEXT NOT NULL, payload_json TEXT NOT NULL,
            timestamp DOUBLE PRECISION NOT NULL,
            PRIMARY KEY (workspace_id, run_id, sequence),
            FOREIGN KEY (workspace_id, run_id) REFERENCES nexura_exec_runs (workspace_id, run_id)
        )",
        "CREATE INDEX nexura_exec_recovery ON nexura_exec_runs (status, lease_expires_at)",
    ],
)];

const CHECKPOINT_DDL: &[&str] = &[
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

const CLOCK_SQL: &str = "SELECT (julianday('now') - 2440587.5) * 86400.0 AS now";

pub(crate) fn db_err(e: sqlx::Error) -> NexuraError {
    NexuraError::Storage(format!("sqlite: {e}"))
}

fn json_err(e: serde_json::Error) -> NexuraError {
    NexuraError::Serialization(e.to_string())
}

pub(crate) async fn connect(path: &Path) -> Result<SqlitePool> {
    // Create the file owner-only *before* SQLite does, so the -wal / -shm files it derives from
    // the main file's mode are private from the start.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().create(true).append(true).mode(0o600).open(path).map_err(|e| NexuraError::Storage(format!("cannot create {}: {e}", path.display())))?;
    }
    let opts = SqliteConnectOptions::new()
        .filename(path)
        .create_if_missing(true)
        .journal_mode(SqliteJournalMode::Wal)
        .synchronous(SqliteSynchronous::Full)
        .foreign_keys(true)
        .busy_timeout(Duration::from_secs(5));
    let pool = SqlitePoolOptions::new().max_connections(4).connect_with(opts).await.map_err(db_err)?;
    Ok(pool)
}

async fn db_now(c: &mut SqliteConnection) -> Result<f64> {
    let row = sqlx::query(CLOCK_SQL).fetch_one(&mut *c).await.map_err(db_err)?;
    row.try_get::<f64, _>("now").map_err(db_err)
}

/// The version 1 layout had no `workspace_id`: `(table, columns that existed, default per column
/// that the version 2 DDL requires)`.
type V1Table = (&'static str, &'static [&'static str], &'static [(&'static str, &'static str)]);

const V1_TABLES: &[V1Table] = &[
    ("nexura_run_checkpoints", &["run_id", "data", "updated_at"], &[]),
    ("nexura_run_claims", &["run_id", "owner", "expires_at", "lease_seconds"], &[("lease_seconds", "30.0")]),
    ("nexura_sdk_approvals", &["approval_id", "payload", "expires_at", "consumed_at"], &[]),
];

async fn table_columns(c: &mut SqliteConnection, table: &str) -> Result<Vec<String>> {
    let rows = sqlx::query(&format!("PRAGMA table_info({table})")).fetch_all(&mut *c).await.map_err(db_err)?;
    Ok(rows.iter().map(|r| r.get::<String, _>("name")).collect())
}

/// Version 1 -> 2: add `workspace_id` to the checkpoint, claim and approval tables. Their rows
/// belong to workspace `default` (version 1 predates workspaces). Runs inside the caller's
/// `BEGIN IMMEDIATE` transaction, so it happens once; every step is all-or-nothing.
async fn migrate_checkpoint_v1_to_v2(c: &mut SqliteConnection) -> Result<()> {
    for ((table, columns, defaults), create) in V1_TABLES.iter().zip(CHECKPOINT_DDL.iter()) {
        let have = table_columns(c, table).await?;
        if have.is_empty() {
            continue; // the table never existed: the DDL below creates it
        }
        sqlx::query(&format!("ALTER TABLE {table} RENAME TO {table}_v1")).execute(&mut *c).await.map_err(db_err)?;
        sqlx::query(create).execute(&mut *c).await.map_err(db_err)?;
        let select = columns
            .iter()
            .map(|col| match (have.iter().any(|h| h == col), defaults.iter().find(|(d, _)| d == col)) {
                (true, Some((_, default))) => format!("COALESCE({col}, {default})"),
                (true, None) => (*col).to_string(),
                (false, Some((_, default))) => (*default).to_string(),
                (false, None) => "NULL".to_string(),
            })
            .collect::<Vec<_>>()
            .join(", ");
        sqlx::query(&format!("INSERT INTO {table} (workspace_id, {}) SELECT ?, {select} FROM {table}_v1", columns.join(", ")))
            .bind(DEFAULT_WORKSPACE)
            .execute(&mut *c)
            .await
            .map_err(db_err)?;
        sqlx::query(&format!("DROP TABLE {table}_v1")).execute(&mut *c).await.map_err(db_err)?;
    }
    sqlx::query("UPDATE nexura_meta SET v = ? WHERE k = 'checkpoint_schema'").bind(CHECKPOINT_SCHEMA).execute(&mut *c).await.map_err(db_err)?;
    Ok(())
}

async fn init_checkpoint_tables(pool: &SqlitePool) -> Result<()> {
    let mut tx = pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
    sqlx::query("CREATE TABLE IF NOT EXISTS nexura_meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)").execute(&mut *tx).await.map_err(db_err)?;
    let row = sqlx::query("SELECT v FROM nexura_meta WHERE k='checkpoint_schema'").fetch_optional(&mut *tx).await.map_err(db_err)?;
    let stored: Option<String> = row.map(|r| r.try_get("v")).transpose().map_err(db_err)?;
    // a version 1 file may also lack the meta row: tables without `workspace_id` are version 1
    let looks_v1 = stored.is_none() && {
        let cols = table_columns(&mut tx, "nexura_run_checkpoints").await?;
        !cols.is_empty() && !cols.iter().any(|c| c == "workspace_id")
    };
    if stored.as_deref() == Some("1") || looks_v1 {
        if looks_v1 {
            sqlx::query("INSERT INTO nexura_meta (k, v) VALUES ('checkpoint_schema', '1')").execute(&mut *tx).await.map_err(db_err)?;
        }
        migrate_checkpoint_v1_to_v2(&mut tx).await?;
    } else if let Some(v) = &stored {
        if v != CHECKPOINT_SCHEMA {
            return Err(NexuraError::Storage(format!("Unsupported checkpoint_schema '{v}' (expected '{CHECKPOINT_SCHEMA}'); this database was written by a newer release.")));
        }
    }
    for ddl in CHECKPOINT_DDL {
        sqlx::query(ddl).execute(&mut *tx).await.map_err(db_err)?;
    }
    if stored.is_none() && !looks_v1 {
        sqlx::query("INSERT INTO nexura_meta (k, v) VALUES ('checkpoint_schema', ?)").bind(CHECKPOINT_SCHEMA).execute(&mut *tx).await.map_err(db_err)?;
    }
    tx.commit().await.map_err(db_err)
}

/// Databases written by older `nexura-runtime` releases carry a ledger with a `checksum` column
/// and the journal recorded as version 2. The one shared ledger is `(version, name, applied_at)`
/// with the journal as version 1 (the Python layout): rebuild it in place. A no-op otherwise.
async fn normalize_legacy_ledger(c: &mut SqliteConnection) -> Result<()> {
    if !table_columns(c, "nexura_exec_migrations").await?.iter().any(|col| col == "checksum") {
        return Ok(());
    }
    for q in [
        "ALTER TABLE nexura_exec_migrations RENAME TO nexura_exec_migrations_legacy",
        "CREATE TABLE nexura_exec_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at DOUBLE PRECISION NOT NULL)",
        "INSERT INTO nexura_exec_migrations (version, name, applied_at) SELECT CASE WHEN version = 2 AND name = 'execution_contract_v1' THEN 1 ELSE version END, name, applied_at FROM nexura_exec_migrations_legacy",
        "DROP TABLE nexura_exec_migrations_legacy",
    ] {
        sqlx::query(q).execute(&mut *c).await.map_err(db_err)?;
    }
    Ok(())
}

async fn init_exec_tables(pool: &SqlitePool) -> Result<()> {
    let mut tx = pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
    normalize_legacy_ledger(&mut tx).await?;
    sqlx::query("CREATE TABLE IF NOT EXISTS nexura_exec_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at DOUBLE PRECISION NOT NULL)")
        .execute(&mut *tx)
        .await
        .map_err(db_err)?;
    let applied: Vec<i64> = sqlx::query("SELECT version FROM nexura_exec_migrations").fetch_all(&mut *tx).await.map_err(db_err)?.iter().map(|r| r.get::<i64, _>("version")).collect();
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
        sqlx::query("INSERT INTO nexura_exec_migrations (version, name, applied_at) VALUES (?, ?, ?)")
            .bind(version)
            .bind(name)
            .bind(now)
            .execute(&mut *tx)
            .await
            .map_err(db_err)?;
    }
    tx.commit().await.map_err(db_err)
}

async fn open_pool(path: &Path) -> Result<SqlitePool> {
    let pool = connect(path).await?;
    init_checkpoint_tables(&pool).await?;
    init_exec_tables(&pool).await?;
    Ok(pool)
}

// ------------------------------------------------------------------------------- journal

/// SQLite [`ExecutionStore`] (the journal of `nexura_exec_*` tables).
#[derive(Clone)]
pub struct SqliteExecutionStore {
    pool: SqlitePool,
}

impl SqliteExecutionStore {
    /// Open (creating when needed) the database at `path` and apply the journal migrations.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self { pool: open_pool(path.as_ref()).await? })
    }

    async fn load_run(c: &mut SqliteConnection, id: &ExecutionId) -> Result<ExecutionRun> {
        let row = sqlx::query("SELECT * FROM nexura_exec_runs WHERE workspace_id=? AND run_id=?")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_optional(&mut *c)
            .await
            .map_err(db_err)?
            .ok_or_else(|| NexuraError::NotFound(format!("run '{}'", id.run_id)))?;
        run_from_row(&row)
    }

    async fn load_step(c: &mut SqliteConnection, id: &ExecutionId, key: &str) -> Result<Option<ExecutionStep>> {
        let row = sqlx::query("SELECT intent_json, outcome_json FROM nexura_exec_steps WHERE workspace_id=? AND run_id=? AND step_key=?")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .bind(key)
            .fetch_optional(&mut *c)
            .await
            .map_err(db_err)?;
        row.map(|r| step_from_row(&r)).transpose()
    }

    async fn load_effect(c: &mut SqliteConnection, id: &ExecutionId, effect_id: &str) -> Result<Option<EffectRecord>> {
        let row = sqlx::query("SELECT record_json FROM nexura_exec_effects WHERE workspace_id=? AND run_id=? AND effect_id=?")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .bind(effect_id)
            .fetch_optional(&mut *c)
            .await
            .map_err(db_err)?;
        row.map(|r| serde_json::from_str(&r.get::<String, _>("record_json")).map_err(json_err)).transpose()
    }

    async fn last_sequence(c: &mut SqliteConnection, id: &ExecutionId) -> Result<i64> {
        let row = sqlx::query("SELECT COALESCE(MAX(sequence), 0) AS s FROM nexura_exec_events WHERE workspace_id=? AND run_id=?")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_one(&mut *c)
            .await
            .map_err(db_err)?;
        row.try_get("s").map_err(db_err)
    }

    /// Run `f` in a `BEGIN IMMEDIATE` transaction on a view of the run that contains the named
    /// steps and effects; persist what it changed.
    async fn edit<T>(&self, id: &ExecutionId, step_keys: &[String], effect_ids: &[String], f: impl FnOnce(&mut Txn) -> Result<T>) -> Result<T> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        let run = Self::load_run(&mut tx, id).await?;
        // the clock is read after the write lock is held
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
            let changed = sqlx::query(
                "UPDATE nexura_exec_runs SET definition_digest=?, journal_schema_version=?, state_version=?, status=?,
                 lease_owner=?, lease_expires_at=?, fencing_token=?, revision=?, run_json=?
                 WHERE workspace_id=? AND run_id=? AND fencing_token=? AND revision=?
                 AND (lease_owner=? OR (lease_owner IS NULL AND ? IS NULL))",
            )
            .bind(&r.definition_digest)
            .bind(r.journal_schema_version)
            .bind(r.state_version)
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
            sqlx::query(
                "INSERT INTO nexura_exec_steps (workspace_id, run_id, step_key, intent_json, outcome_json) VALUES (?, ?, ?, ?, ?)
                 ON CONFLICT (workspace_id, run_id, step_key) DO UPDATE SET intent_json=excluded.intent_json, outcome_json=excluded.outcome_json",
            )
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .bind(key)
            .bind(intent)
            .bind(outcome)
            .execute(&mut *tx)
            .await
            .map_err(db_err)?;
        }
        for eid in &txn.dirty_effects {
            let Some(e) = txn.effects.get(eid) else { continue };
            sqlx::query(
                "INSERT INTO nexura_exec_effects (workspace_id, run_id, effect_id, idempotency_key, status, resolution, resolved_by, record_json)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                 ON CONFLICT (workspace_id, run_id, effect_id) DO UPDATE SET status=excluded.status, resolution=excluded.resolution,
                 resolved_by=excluded.resolved_by, record_json=excluded.record_json",
            )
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
            sqlx::query("INSERT INTO nexura_exec_events (workspace_id, run_id, sequence, event_type, payload_json, timestamp) VALUES (?, ?, ?, ?, ?, ?)")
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

fn run_from_row(row: &sqlx::sqlite::SqliteRow) -> Result<ExecutionRun> {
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

fn step_from_row(row: &sqlx::sqlite::SqliteRow) -> Result<ExecutionStep> {
    let parse = |col: &str| -> Result<Option<String>> { row.try_get::<Option<String>, _>(col).map_err(db_err) };
    Ok(ExecutionStep {
        intent: parse("intent_json")?.map(|s| serde_json::from_str(&s)).transpose().map_err(json_err)?,
        outcome: parse("outcome_json")?.map(|s| serde_json::from_str(&s)).transpose().map_err(json_err)?,
    })
}

#[async_trait]
impl ExecutionStore for SqliteExecutionStore {
    async fn init_db(&self) -> Result<()> {
        init_exec_tables(&self.pool).await
    }

    async fn create(&self, params: CreateRun) -> Result<ExecutionRun> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        let now = db_now(&mut tx).await?;
        let run = build_run(&params, now)?;
        let id = &run.execution_id;
        if sqlx::query("SELECT 1 FROM nexura_exec_runs WHERE workspace_id=? AND run_id=?")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(db_err)?
            .is_some()
        {
            return Err(execution_conflict("Execution already exists."));
        }
        sqlx::query(
            "INSERT INTO nexura_exec_runs (workspace_id, run_id, definition_digest, journal_schema_version, state_version, status,
             lease_owner, lease_expires_at, fencing_token, revision, run_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(&id.workspace_id)
        .bind(&id.run_id)
        .bind(&run.definition_digest)
        .bind(run.journal_schema_version)
        .bind(run.state_version)
        .bind(run.status.as_str())
        .bind(&run.lease_owner)
        .bind(run.lease_expires_at)
        .bind(run.fencing_token as i64)
        .bind(run.revision)
        .bind(serde_json::to_string(&run).map_err(json_err)?)
        .execute(&mut *tx)
        .await
        .map_err(db_err)?;
        tx.commit().await.map_err(db_err)?;
        Ok(run)
    }

    async fn get(&self, id: &ExecutionId) -> Result<Option<ExecutionSnapshot>> {
        let mut tx = self.pool.begin().await.map_err(db_err)?;
        let run = match Self::load_run(&mut tx, id).await {
            Ok(r) => r,
            Err(NexuraError::NotFound(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        let mut steps = BTreeMap::new();
        for row in sqlx::query("SELECT step_key, intent_json, outcome_json FROM nexura_exec_steps WHERE workspace_id=? AND run_id=?")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_all(&mut *tx)
            .await
            .map_err(db_err)?
        {
            steps.insert(row.get::<String, _>("step_key"), step_from_row(&row)?);
        }
        let mut effects = BTreeMap::new();
        for row in sqlx::query("SELECT effect_id, record_json FROM nexura_exec_effects WHERE workspace_id=? AND run_id=?")
            .bind(&id.workspace_id)
            .bind(&id.run_id)
            .fetch_all(&mut *tx)
            .await
            .map_err(db_err)?
        {
            effects.insert(row.get::<String, _>("effect_id"), serde_json::from_str(&row.get::<String, _>("record_json")).map_err(json_err)?);
        }
        let mut events = Vec::new();
        for row in sqlx::query("SELECT sequence, event_type, payload_json, timestamp FROM nexura_exec_events WHERE workspace_id=? AND run_id=? ORDER BY sequence")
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
        let rows = sqlx::query("SELECT * FROM nexura_exec_runs WHERE status IN ('running', 'interrupted') ORDER BY workspace_id, run_id")
            .fetch_all(&mut *c)
            .await
            .map_err(db_err)?;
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

/// SQLite [`CheckpointStore`] + [`ApprovalStore`], journal-capable (its
/// [`execution_store`](CheckpointStore::execution_store) is a [`SqliteExecutionStore`] on the
/// same file). Checkpoints, claims, approvals and the journal are scoped by `workspace_id`.
#[derive(Clone)]
pub struct SqliteCheckpointStore {
    pool: SqlitePool,
    workspace: String,
    exec: Arc<SqliteExecutionStore>,
}

impl SqliteCheckpointStore {
    /// Open (creating when needed) the database at `path` for workspace `default`.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_in(path, DEFAULT_WORKSPACE).await
    }

    /// Open for an explicit workspace.
    pub async fn open_in(path: impl AsRef<Path>, workspace_id: impl Into<String>) -> Result<Self> {
        let workspace = workspace_id.into();
        if workspace.is_empty() {
            return Err(NexuraError::Validation("workspace_id must be non-empty.".into()));
        }
        let pool = open_pool(path.as_ref()).await?;
        Ok(Self { exec: Arc::new(SqliteExecutionStore { pool: pool.clone() }), pool, workspace })
    }

    /// The journal on the same database file.
    pub fn execution(&self) -> SqliteExecutionStore {
        (*self.exec).clone()
    }

    /// Close the connection pool.
    pub async fn close(&self) {
        self.pool.close().await;
    }

    async fn live_holder(&self, c: &mut SqliteConnection, run_id: &str, now: f64) -> Result<Option<String>> {
        let row = sqlx::query("SELECT owner, expires_at FROM nexura_run_claims WHERE workspace_id=? AND run_id=?")
            .bind(&self.workspace)
            .bind(run_id)
            .fetch_optional(&mut *c)
            .await
            .map_err(db_err)?;
        Ok(row.filter(|r| r.get::<f64, _>("expires_at") > now).map(|r| r.get::<String, _>("owner")))
    }
}

#[async_trait]
impl CheckpointStore for SqliteCheckpointStore {
    async fn save(&self, run_id: &str, phase: &str, payload: &Value) -> Result<()> {
        self.save_fenced(run_id, phase, payload, None).await
    }

    async fn load(&self, run_id: &str) -> Result<Option<(String, Value)>> {
        let row = sqlx::query("SELECT data FROM nexura_run_checkpoints WHERE workspace_id=? AND run_id=?")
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
        sqlx::query("DELETE FROM nexura_run_checkpoints WHERE workspace_id=? AND run_id=?").bind(&self.workspace).bind(run_id).execute(&self.pool).await.map_err(db_err)?;
        Ok(())
    }

    async fn save_fenced(&self, run_id: &str, phase: &str, payload: &Value, owner: Option<&str>) -> Result<()> {
        let mut data: Map<String, Value> = match payload {
            Value::Object(m) => m.clone(),
            _ => return Err(NexuraError::Serialization("a checkpoint payload must be a JSON object".into())),
        };
        data.insert("phase".into(), phase.into());
        let text = serde_json::to_string(&Value::Object(data)).map_err(json_err)?;
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        let now = db_now(&mut tx).await?;
        let held = self.live_holder(&mut tx, run_id, now).await?;
        if owner.is_some() || held.is_some() {
            check_fence(run_id, owner, held.as_deref())?;
        }
        if let (Some(o), Some(h)) = (owner, held.as_deref()) {
            if o == h {
                sqlx::query("UPDATE nexura_run_claims SET expires_at = ? + lease_seconds WHERE workspace_id=? AND run_id=? AND owner=?")
                    .bind(now)
                    .bind(&self.workspace)
                    .bind(run_id)
                    .bind(o)
                    .execute(&mut *tx)
                    .await
                    .map_err(db_err)?;
            }
        }
        sqlx::query(
            "INSERT INTO nexura_run_checkpoints (workspace_id, run_id, data, updated_at) VALUES (?, ?, ?, ?)
             ON CONFLICT (workspace_id, run_id) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at",
        )
        .bind(&self.workspace)
        .bind(run_id)
        .bind(text)
        .bind(now)
        .execute(&mut *tx)
        .await
        .map_err(db_err)?;
        tx.commit().await.map_err(db_err)
    }

    async fn delete_fenced(&self, run_id: &str, owner: Option<&str>) -> Result<()> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        let now = db_now(&mut tx).await?;
        let held = self.live_holder(&mut tx, run_id, now).await?;
        if owner.is_some() || held.is_some() {
            check_fence(run_id, owner, held.as_deref())?;
        }
        sqlx::query("DELETE FROM nexura_run_checkpoints WHERE workspace_id=? AND run_id=?").bind(&self.workspace).bind(run_id).execute(&mut *tx).await.map_err(db_err)?;
        tx.commit().await.map_err(db_err)
    }

    async fn claim(&self, run_id: &str, owner: &str, lease: Duration) -> Result<bool> {
        if owner.is_empty() || lease.is_zero() {
            return Err(NexuraError::Validation("claim needs an owner and a positive lease.".into()));
        }
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        let now = db_now(&mut tx).await?;
        if let Some(h) = self.live_holder(&mut tx, run_id, now).await? {
            if h != owner {
                return Ok(false);
            }
        }
        sqlx::query(
            "INSERT INTO nexura_run_claims (workspace_id, run_id, owner, expires_at, lease_seconds) VALUES (?, ?, ?, ?, ?)
             ON CONFLICT (workspace_id, run_id) DO UPDATE SET owner=excluded.owner, expires_at=excluded.expires_at, lease_seconds=excluded.lease_seconds",
        )
        .bind(&self.workspace)
        .bind(run_id)
        .bind(owner)
        .bind(now + lease.as_secs_f64())
        .bind(lease.as_secs_f64())
        .execute(&mut *tx)
        .await
        .map_err(db_err)?;
        tx.commit().await.map_err(db_err)?;
        Ok(true)
    }

    async fn release(&self, run_id: &str, owner: &str) -> Result<()> {
        sqlx::query("DELETE FROM nexura_run_claims WHERE workspace_id=? AND run_id=? AND owner=?")
            .bind(&self.workspace)
            .bind(run_id)
            .bind(owner)
            .execute(&self.pool)
            .await
            .map_err(db_err)?;
        Ok(())
    }

    async fn list_incomplete(&self, limit: usize) -> Result<Vec<String>> {
        let rows = sqlx::query("SELECT run_id FROM nexura_run_checkpoints WHERE workspace_id=? ORDER BY updated_at, run_id LIMIT ?")
            .bind(&self.workspace)
            .bind(limit as i64)
            .fetch_all(&self.pool)
            .await
            .map_err(db_err)?;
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
impl ApprovalStore for SqliteCheckpointStore {
    async fn save_approval(&self, approval_id: &str, payload: &str, expires_at: f64) -> Result<()> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        let row = sqlx::query("SELECT payload FROM nexura_sdk_approvals WHERE workspace_id=? AND approval_id=?")
            .bind(&self.workspace)
            .bind(approval_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(db_err)?;
        match row {
            Some(r) if r.get::<String, _>("payload") != payload => {
                return Err(NexuraError::ApprovalDecision("An approval with this id already exists with a different payload.".into()));
            }
            Some(_) => {}
            None => {
                sqlx::query("INSERT INTO nexura_sdk_approvals (workspace_id, approval_id, payload, expires_at, consumed_at) VALUES (?, ?, ?, ?, NULL)")
                    .bind(&self.workspace)
                    .bind(approval_id)
                    .bind(payload)
                    .bind(expires_at)
                    .execute(&mut *tx)
                    .await
                    .map_err(db_err)?;
            }
        }
        tx.commit().await.map_err(db_err)
    }

    async fn load_approval(&self, approval_id: &str) -> Result<Option<String>> {
        let row = sqlx::query("SELECT payload FROM nexura_sdk_approvals WHERE workspace_id=? AND approval_id=?")
            .bind(&self.workspace)
            .bind(approval_id)
            .fetch_optional(&self.pool)
            .await
            .map_err(db_err)?;
        Ok(row.map(|r| r.get::<String, _>("payload")))
    }

    async fn consume_approval(&self, approval_id: &str, payload: &str) -> Result<bool> {
        let n = sqlx::query(
            "UPDATE nexura_sdk_approvals SET consumed_at=? WHERE workspace_id=? AND approval_id=? AND payload=? AND consumed_at IS NULL AND expires_at>?",
        )
        .bind(now_secs())
        .bind(&self.workspace)
        .bind(approval_id)
        .bind(payload)
        .bind(now_secs())
        .execute(&self.pool)
        .await
        .map_err(db_err)?
        .rows_affected();
        Ok(n == 1)
    }
}
