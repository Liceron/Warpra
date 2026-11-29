//! SQLite session store: durable conversation history with compare-and-swap writes.

use std::path::Path;

use async_trait::async_trait;
use nexura_core::{Message, NexuraError, Result};
use serde_json::{Map, Value};
use sqlx::{Row, SqlitePool};

use crate::durable::sqlite_connect;
use crate::events::now_secs;
use crate::session::{deserialize_session, serialize_session, session_state, SessionSnapshot, SessionStore};

fn db_err(e: sqlx::Error) -> NexuraError {
    NexuraError::Storage(format!("sqlite: {e}"))
}

/// Sessions in a SQLite file (WAL, `synchronous=FULL`, 5 s busy timeout, file mode 0600).
///
/// Tables `nexura_sessions(session_id, revision, data, updated_at)` and
/// `nexura_session_tombstones(session_id, revision)`. Every `save` runs in a `BEGIN IMMEDIATE`
/// transaction, so two store instances on the same file conflict exactly like two writers of one
/// store: the second writer with a stale `expected_revision` gets `SessionConflict`. A deleted
/// session's last revision is kept in a tombstone, so a recreated session continues the revision
/// count.
#[derive(Clone)]
pub struct SqliteSessionStore {
    pool: SqlitePool,
}

impl SqliteSessionStore {
    /// Open (creating when needed) the database at `path`.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let pool = sqlite_connect(path.as_ref()).await?;
        let mut tx = pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        sqlx::query("CREATE TABLE IF NOT EXISTS nexura_sessions (session_id TEXT PRIMARY KEY, revision INTEGER NOT NULL, data TEXT NOT NULL, updated_at DOUBLE PRECISION NOT NULL)")
            .execute(&mut *tx)
            .await
            .map_err(db_err)?;
        sqlx::query("CREATE TABLE IF NOT EXISTS nexura_session_tombstones (session_id TEXT PRIMARY KEY, revision INTEGER NOT NULL)").execute(&mut *tx).await.map_err(db_err)?;
        tx.commit().await.map_err(db_err)?;
        Ok(Self { pool })
    }
}

#[async_trait]
impl SessionStore for SqliteSessionStore {
    async fn get(&self, session_id: &str) -> Result<Option<SessionSnapshot>> {
        let row = sqlx::query("SELECT revision, data FROM nexura_sessions WHERE session_id=?").bind(session_id).fetch_optional(&self.pool).await.map_err(db_err)?;
        let Some(row) = row else { return Ok(None) };
        let data: String = row.get("data");
        let (id, _, messages) = deserialize_session(&data)?;
        Ok(Some(SessionSnapshot { session_id: id, messages, revision: row.get("revision"), state: session_state(&data) }))
    }

    async fn save(&self, session_id: &str, messages: &[Message], expected_revision: i64, state: Option<&Map<String, Value>>) -> Result<SessionSnapshot> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        let actual: i64 = sqlx::query("SELECT revision FROM nexura_sessions WHERE session_id=?")
            .bind(session_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(db_err)?
            .map(|r| r.get("revision"))
            .unwrap_or(0);
        if actual != expected_revision {
            return Err(NexuraError::SessionConflict { expected: expected_revision, actual });
        }
        let base = if actual == 0 {
            sqlx::query("SELECT revision FROM nexura_session_tombstones WHERE session_id=?")
                .bind(session_id)
                .fetch_optional(&mut *tx)
                .await
                .map_err(db_err)?
                .map(|r| r.get::<i64, _>("revision"))
                .unwrap_or(0)
        } else {
            actual
        };
        let revision = base + 1;
        let data = serialize_session(session_id, revision, messages, state)?;
        sqlx::query(
            "INSERT INTO nexura_sessions (session_id, revision, data, updated_at) VALUES (?, ?, ?, ?)
             ON CONFLICT (session_id) DO UPDATE SET revision=excluded.revision, data=excluded.data, updated_at=excluded.updated_at",
        )
        .bind(session_id)
        .bind(revision)
        .bind(&data)
        .bind(now_secs())
        .execute(&mut *tx)
        .await
        .map_err(db_err)?;
        sqlx::query("DELETE FROM nexura_session_tombstones WHERE session_id=?").bind(session_id).execute(&mut *tx).await.map_err(db_err)?;
        tx.commit().await.map_err(db_err)?;
        Ok(SessionSnapshot { session_id: session_id.into(), messages: messages.to_vec(), revision, state: state.cloned().unwrap_or_default() })
    }

    async fn delete(&self, session_id: &str) -> Result<bool> {
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await.map_err(db_err)?;
        let row = sqlx::query("SELECT revision FROM nexura_sessions WHERE session_id=?").bind(session_id).fetch_optional(&mut *tx).await.map_err(db_err)?;
        let Some(row) = row else { return Ok(false) };
        let revision: i64 = row.get("revision");
        sqlx::query("INSERT INTO nexura_session_tombstones (session_id, revision) VALUES (?, ?) ON CONFLICT (session_id) DO UPDATE SET revision=excluded.revision")
            .bind(session_id)
            .bind(revision)
            .execute(&mut *tx)
            .await
            .map_err(db_err)?;
        sqlx::query("DELETE FROM nexura_sessions WHERE session_id=?").bind(session_id).execute(&mut *tx).await.map_err(db_err)?;
        tx.commit().await.map_err(db_err)?;
        Ok(true)
    }

    async fn list_sessions(&self) -> Result<Vec<String>> {
        let rows = sqlx::query("SELECT session_id FROM nexura_sessions ORDER BY session_id").fetch_all(&self.pool).await.map_err(db_err)?;
        Ok(rows.iter().map(|r| r.get::<String, _>("session_id")).collect())
    }

    async fn close(&self) -> Result<()> {
        self.pool.close().await;
        Ok(())
    }
}
