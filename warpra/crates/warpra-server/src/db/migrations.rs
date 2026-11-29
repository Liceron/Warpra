//! Migrations of the `nexura_lgs_*` tables (spec 12.3).
//!
//! Own ledger `nexura_lgs_migrations` (never `_sqlx_migrations`); numbered SQL files embedded with
//! `include_str!`, applied in order, each in its own transaction and recorded with name and time.
//! Postgres holds `pg_advisory_lock(hashtext('nexura_lgs_migrations'))` for the whole run so concurrently
//! starting replicas do not race. A ledger version newer than this binary knows is a startup error.

use sqlx::{PgPool, Row, SqlitePool};

use super::{DbError, DbResult};

/// Ledger table name.
pub const LEDGER: &str = "nexura_lgs_migrations";

/// One numbered migration.
#[derive(Debug, Clone, Copy)]
pub struct Migration {
    /// Version (1-based, gap-free).
    pub version: i64,
    /// Name recorded in the ledger.
    pub name: &'static str,
    /// SQL (several statements).
    pub sql: &'static str,
}

/// Postgres migrations.
pub const POSTGRES: &[Migration] = &[Migration { version: 1, name: "initial_schema", sql: include_str!("sql/postgres_0001_initial.sql") }];

/// SQLite migrations.
pub const SQLITE: &[Migration] = &[Migration { version: 1, name: "initial_schema", sql: include_str!("sql/sqlite_0001_initial.sql") }];

/// Every version this binary knows.
pub fn known_versions() -> Vec<i64> {
    POSTGRES.iter().map(|m| m.version).collect()
}

fn check_downgrade(applied: &[i64], known: &[Migration]) -> DbResult<()> {
    let max_known = known.iter().map(|m| m.version).max().unwrap_or(0);
    if let Some(max) = applied.iter().max().filter(|m| **m > max_known) {
        return Err(DbError::Migration(format!(
            "{LEDGER} records version {max} but this binary only knows up to {max_known}; refusing to start (downgrade)"
        )));
    }
    Ok(())
}

/// Versions recorded in the Postgres ledger (empty when the ledger does not exist yet).
pub async fn applied_postgres(pool: &PgPool) -> DbResult<Vec<i64>> {
    let exists: Option<String> = sqlx::query_scalar("SELECT to_regclass($1)::text").bind(LEDGER).fetch_one(pool).await?;
    if exists.is_none() {
        return Ok(Vec::new());
    }
    let rows = sqlx::query(&format!("SELECT version FROM {LEDGER} ORDER BY version")).fetch_all(pool).await?;
    Ok(rows.iter().map(|r| r.get::<i32, _>("version") as i64).collect())
}

/// Versions not yet applied on Postgres (for `WARPRA_MIGRATE=skip`).
pub async fn pending_postgres(pool: &PgPool) -> DbResult<Vec<i64>> {
    let applied = applied_postgres(pool).await?;
    check_downgrade(&applied, POSTGRES)?;
    Ok(POSTGRES.iter().map(|m| m.version).filter(|v| !applied.contains(v)).collect())
}

/// Apply pending Postgres migrations under the advisory lock. Returns the versions applied now.
pub async fn migrate_postgres(pool: &PgPool) -> DbResult<Vec<i64>> {
    let mut conn = pool.acquire().await?;
    sqlx::query("SELECT pg_advisory_lock(hashtext($1))").bind(LEDGER).execute(&mut *conn).await?;
    let result: DbResult<Vec<i64>> = async {
        sqlx::query(&format!("CREATE TABLE IF NOT EXISTS {LEDGER} (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TIMESTAMPTZ NOT NULL)"))
            .execute(&mut *conn)
            .await?;
        let rows = sqlx::query(&format!("SELECT version FROM {LEDGER}")).fetch_all(&mut *conn).await?;
        let applied: Vec<i64> = rows.iter().map(|r| r.get::<i32, _>("version") as i64).collect();
        check_downgrade(&applied, POSTGRES)?;
        let mut done = Vec::new();
        for m in POSTGRES.iter().filter(|m| !applied.contains(&m.version)) {
            let mut tx = sqlx::Connection::begin(&mut *conn).await?;
            sqlx::raw_sql(m.sql).execute(&mut *tx).await.map_err(|e| DbError::Migration(format!("migration {} ({}) failed: {e}", m.version, m.name)))?;
            sqlx::query(&format!("INSERT INTO {LEDGER} (version, name, applied_at) VALUES ($1, $2, now())")).bind(m.version as i32).bind(m.name).execute(&mut *tx).await?;
            tx.commit().await?;
            done.push(m.version);
        }
        Ok(done)
    }
    .await;
    let unlock = sqlx::query("SELECT pg_advisory_unlock(hashtext($1))").bind(LEDGER).execute(&mut *conn).await;
    let done = result?;
    unlock?;
    Ok(done)
}

/// Versions recorded in the SQLite ledger.
pub async fn applied_sqlite(pool: &SqlitePool) -> DbResult<Vec<i64>> {
    let exists: Option<String> = sqlx::query_scalar("SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?").bind(LEDGER).fetch_optional(pool).await?;
    if exists.is_none() {
        return Ok(Vec::new());
    }
    let rows = sqlx::query(&format!("SELECT version FROM {LEDGER} ORDER BY version")).fetch_all(pool).await?;
    Ok(rows.iter().map(|r| r.get::<i64, _>("version")).collect())
}

/// Versions not yet applied on SQLite.
pub async fn pending_sqlite(pool: &SqlitePool) -> DbResult<Vec<i64>> {
    let applied = applied_sqlite(pool).await?;
    check_downgrade(&applied, SQLITE)?;
    Ok(SQLITE.iter().map(|m| m.version).filter(|v| !applied.contains(v)).collect())
}

/// Apply pending SQLite migrations (single replica: no lock needed beyond SQLite's own).
pub async fn migrate_sqlite(pool: &SqlitePool) -> DbResult<Vec<i64>> {
    sqlx::query(&format!("CREATE TABLE IF NOT EXISTS {LEDGER} (version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)")).execute(pool).await?;
    let applied = applied_sqlite(pool).await?;
    check_downgrade(&applied, SQLITE)?;
    let mut done = Vec::new();
    for m in SQLITE.iter().filter(|m| !applied.contains(&m.version)) {
        let mut tx = pool.begin().await?;
        sqlx::raw_sql(m.sql).execute(&mut *tx).await.map_err(|e| DbError::Migration(format!("migration {} ({}) failed: {e}", m.version, m.name)))?;
        sqlx::query(&format!("INSERT INTO {LEDGER} (version, name, applied_at) VALUES (?, ?, ?)"))
            .bind(m.version)
            .bind(m.name)
            .bind(crate::util::fmt_ts(&crate::util::now()))
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        done.push(m.version);
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_are_gap_free_and_aligned() {
        for (i, m) in POSTGRES.iter().enumerate() {
            assert_eq!(m.version, i as i64 + 1);
        }
        assert_eq!(POSTGRES.len(), SQLITE.len());
        assert!(check_downgrade(&[1], POSTGRES).is_ok());
        assert!(matches!(check_downgrade(&[1, 99], POSTGRES), Err(DbError::Migration(_))));
        for t in ["nexura_lgs_assistants", "nexura_lgs_assistant_versions", "nexura_lgs_threads", "nexura_lgs_runs", "nexura_lgs_run_events", "nexura_lgs_crons"] {
            assert!(POSTGRES[0].sql.contains(&format!("CREATE TABLE {t} (")), "{t}");
            assert!(SQLITE[0].sql.contains(&format!("CREATE TABLE {t} (")), "{t}");
        }
    }
}
