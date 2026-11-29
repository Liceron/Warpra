//! Store `batch` and TTL conformance for `InMemoryStore` and `SqliteStore`, plus SQLite migration tests.

use std::sync::Arc;

use warpra::{BaseStore, InMemoryStore, ManualClock, TTLConfig};
use warpra_checkpoint_sqlite::store_conformance::run_store_ttl_conformance;
use warpra_checkpoint_sqlite::{SqliteStore, STORE_MIGRATIONS};

fn mem_store(cfg: Option<TTLConfig>, clock: ManualClock) -> InMemoryStore {
    let s = InMemoryStore::new().with_clock(Arc::new(clock));
    match cfg {
        Some(c) => s.with_ttl(c),
        None => s,
    }
}

fn sqlite_with(s: SqliteStore, cfg: Option<TTLConfig>, clock: ManualClock) -> SqliteStore {
    let s = s.with_clock(Arc::new(clock));
    match cfg {
        Some(c) => s.with_ttl(c),
        None => s,
    }
}

#[tokio::test]
async fn in_memory_store_batch_and_ttl_conform() {
    run_store_ttl_conformance(|cfg, clock| async move { mem_store(cfg, clock) }).await;
}

#[tokio::test]
async fn sqlite_store_batch_and_ttl_conform() {
    run_store_ttl_conformance(|cfg, clock| async move { sqlite_with(SqliteStore::in_memory().await.unwrap(), cfg, clock) }).await;
}

#[tokio::test]
async fn sqlite_file_store_batch_and_ttl_conform() {
    let dir = Arc::new(tempfile::tempdir().unwrap());
    run_store_ttl_conformance(|cfg, clock| {
        let dir = dir.clone();
        async move {
            let path = dir.path().join(format!("{}.db", uuid::Uuid::new_v4()));
            sqlite_with(SqliteStore::from_path(path).await.unwrap(), cfg, clock)
        }
    })
    .await;
}

fn ns(p: &[&str]) -> Vec<String> {
    p.iter().map(|s| (*s).to_string()).collect()
}

#[tokio::test]
async fn sqlite_store_migration_keeps_pre_ttl_databases_readable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.db");
    {
        // a database created by the previous version: no TTL columns, no recorded migrations
        let opts = sqlx::sqlite::SqliteConnectOptions::new().filename(&path).create_if_missing(true);
        let pool = sqlx::sqlite::SqlitePoolOptions::new().connect_with(opts).await.unwrap();
        for stmt in [
            "CREATE TABLE store (prefix TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, PRIMARY KEY (prefix, key))",
            "CREATE TABLE store_migrations (v INTEGER PRIMARY KEY)",
            "INSERT INTO store VALUES ('legacy.ns', 'k', '{\"v\": 1}', '2020-01-01T00:00:00.000000Z', '2020-01-01T00:00:00.000000Z')",
        ] {
            sqlx::query(stmt).execute(&pool).await.unwrap();
        }
        pool.close().await;
    }
    let clock = ManualClock::new(chrono::Utc::now());
    let store = SqliteStore::from_path(&path).await.unwrap().with_ttl(TTLConfig::with_default_ttl(1.0)).with_clock(Arc::new(clock.clone()));
    let old = store.get(&ns(&["legacy", "ns"]), "k").await.unwrap().expect("pre-TTL rows stay readable");
    assert_eq!(old.value, serde_json::json!({"v": 1}));
    clock.advance(chrono::Duration::hours(24));
    assert!(store.get(&ns(&["legacy", "ns"]), "k").await.unwrap().is_some(), "legacy rows have no TTL and never expire");
    assert_eq!(store.sweep_ttl().await.unwrap(), 0);
    store.put(&ns(&["legacy", "ns"]), "new", serde_json::json!({}), None).await.unwrap();
    clock.advance(chrono::Duration::minutes(2));
    assert!(store.get(&ns(&["legacy", "ns"]), "new").await.unwrap().is_none(), "new rows get the default ttl");
    // setup is idempotent and every migration is recorded exactly once
    store.setup().await.unwrap();
    let pool = sqlx::sqlite::SqlitePoolOptions::new().connect_with(sqlx::sqlite::SqliteConnectOptions::new().filename(&path)).await.unwrap();
    let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM store_migrations").fetch_one(&pool).await.unwrap();
    assert_eq!(n as usize, STORE_MIGRATIONS.len());
}

#[tokio::test]
async fn sqlite_ttl_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ttl.db");
    let clock = ManualClock::new(chrono::Utc::now());
    let make = || async { SqliteStore::from_path(&path).await.unwrap().with_clock(Arc::new(clock.clone())).with_ttl(TTLConfig::default()) };
    make().await.put_with_ttl(&ns(&["a"]), "k", serde_json::json!({"v": 1}), None, warpra::PutTtl::Minutes(5.0)).await.unwrap();
    clock.advance(chrono::Duration::minutes(4));
    assert!(make().await.get_with_refresh(&ns(&["a"]), "k", Some(false)).await.unwrap().is_some());
    clock.advance(chrono::Duration::minutes(2));
    let reopened = make().await;
    assert!(reopened.get_with_refresh(&ns(&["a"]), "k", Some(false)).await.unwrap().is_none(), "expiry is persisted");
    assert_eq!(reopened.sweep_ttl().await.unwrap(), 1);
}

#[tokio::test]
async fn stores_without_ttl_support_reject_ttl_puts() {
    use async_trait::async_trait;
    use warpra::{GraphError, Item, ListNamespacesOptions, PutIndex, PutTtl, SearchItem, SearchOptions, StoreOp};
    use serde_json::Value;

    // a minimal third-party store that only implements the five basic methods
    struct Plain(InMemoryStore);
    #[async_trait]
    impl BaseStore for Plain {
        async fn get(&self, n: &[String], k: &str) -> Result<Option<Item>, GraphError> {
            self.0.get(n, k).await
        }
        async fn put(&self, n: &[String], k: &str, v: Value, i: Option<PutIndex>) -> Result<(), GraphError> {
            self.0.put(n, k, v, i).await
        }
        async fn delete(&self, n: &[String], k: &str) -> Result<(), GraphError> {
            self.0.delete(n, k).await
        }
        async fn search(&self, p: &[String], o: SearchOptions) -> Result<Vec<SearchItem>, GraphError> {
            self.0.search(p, o).await
        }
        async fn list_namespaces(&self, o: ListNamespacesOptions) -> Result<Vec<Vec<String>>, GraphError> {
            self.0.list_namespaces(o).await
        }
    }
    let s = Plain(InMemoryStore::new());
    assert!(!s.supports_ttl());
    assert!(s.put_with_ttl(&ns(&["a"]), "k", serde_json::json!({}), None, PutTtl::Minutes(1.0)).await.is_err());
    assert!(s.batch(vec![StoreOp::put_ttl(&ns(&["a"]), "k", serde_json::json!({}), PutTtl::Minutes(1.0))]).await.is_err());
    s.put_with_ttl(&ns(&["a"]), "k", serde_json::json!({"v": 1}), None, PutTtl::Never).await.unwrap();
    assert_eq!(s.sweep_ttl().await.unwrap(), 0);
    // batch works on the default implementation
    let r = s.batch(vec![StoreOp::get(&ns(&["a"]), "k")]).await.unwrap();
    assert!(matches!(&r[0], warpra::StoreResult::Item(Some(_))));
}
