//! Integration tests against a real PostgreSQL server. They are `#[ignore]`d; run with
//! `NEXURA_TEST_POSTGRES_URL=postgres://user:pass@host/db cargo test -p warpra-checkpoint-postgres -- --ignored`.
//! Each test works in its own temporary schema.

use std::sync::{Arc, Mutex};

use warpra::checkpoint::{uuid6, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver, PruneStrategy};
use warpra::types::{ChannelVersions, Version};
use warpra::{BaseStore, ListNamespacesOptions, ManualClock, SearchOptions, TTLConfig};
use warpra_checkpoint_postgres::{store_migrations, PostgresSaver, PostgresStore};
use warpra_checkpoint_sqlite::conformance::run_sql_saver_conformance;
use warpra_checkpoint_sqlite::store_conformance::run_store_ttl_conformance;
use serde_json::json;
use sqlx::postgres::PgPoolOptions;
use sqlx::PgPool;

async fn schema_pool() -> Option<(PgPool, String, PgPool)> {
    let url = std::env::var("NEXURA_TEST_POSTGRES_URL").ok()?;
    let admin = PgPoolOptions::new().max_connections(1).connect(&url).await.expect("connect");
    let schema = format!("nexura_test_{}", uuid_like());
    sqlx::query(&format!("CREATE SCHEMA {schema}")).execute(&admin).await.expect("create schema");
    let s = schema.clone();
    let pool = PgPoolOptions::new()
        .max_connections(4)
        .after_connect(move |conn, _| {
            let s = s.clone();
            Box::pin(async move {
                sqlx::query(&format!("SET search_path TO {s}")).execute(conn).await?;
                Ok(())
            })
        })
        .connect(&url)
        .await
        .expect("connect");
    Some((pool, schema, admin))
}

fn uuid_like() -> String {
    format!("{:x}{:x}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos())
}

#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_saver_conforms() {
    let Some((pool, schema, admin)) = schema_pool().await else { panic!("NEXURA_TEST_POSTGRES_URL is not set") };
    let saver = PostgresSaver::from_pool(pool);
    saver.setup().await.unwrap();
    saver.setup().await.unwrap(); // migrations are idempotent
    run_sql_saver_conformance(&saver).await;
    sqlx::query(&format!("DROP SCHEMA {schema} CASCADE")).execute(&admin).await.unwrap();
}

#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_store_basic() {
    let Some((pool, schema, admin)) = schema_pool().await else { panic!("NEXURA_TEST_POSTGRES_URL is not set") };
    let store = PostgresStore::new(pool);
    store.setup().await.unwrap();
    let ns = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    store.put(&ns(&["users", "a"]), "k1", json!({"age": 30, "c": "x"}), None).await.unwrap();
    store.put(&ns(&["users", "b"]), "k2", json!({"age": 20}), None).await.unwrap();
    store.put(&ns(&["usersx"]), "k3", json!({"age": 99}), None).await.unwrap();
    assert_eq!(store.get(&ns(&["users", "a"]), "k1").await.unwrap().unwrap().value["age"], 30);
    assert_eq!(store.search(&ns(&["users"]), SearchOptions::default()).await.unwrap().len(), 2);
    let r = store.search(&ns(&["users"]), SearchOptions::default().filter(json!({"age": {"$gt": 25}}))).await.unwrap();
    assert_eq!(r.len(), 1);
    let all = store.list_namespaces(ListNamespacesOptions::default()).await.unwrap();
    assert_eq!(all.len(), 3);
    store.delete(&ns(&["users", "a"]), "k1").await.unwrap();
    assert!(store.get(&ns(&["users", "a"]), "k1").await.unwrap().is_none());
    sqlx::query(&format!("DROP SCHEMA {schema} CASCADE")).execute(&admin).await.unwrap();
}

/// `batch` + TTL conformance (the same cases as the in-memory and SQLite stores) against Postgres.
/// Every store the cases build gets its own schema; they are dropped at the end.
#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_store_batch_and_ttl_conform() {
    let schemas: Arc<Mutex<Vec<(String, PgPool)>>> = Arc::new(Mutex::new(Vec::new()));
    let sch = schemas.clone();
    run_store_ttl_conformance(move |cfg: Option<TTLConfig>, clock: ManualClock| {
        let sch = sch.clone();
        async move {
            let Some((pool, schema, admin)) = schema_pool().await else { panic!("NEXURA_TEST_POSTGRES_URL is not set") };
            sch.lock().unwrap().push((schema, admin));
            let mut store = PostgresStore::new(pool).with_clock(Arc::new(clock));
            if let Some(c) = cfg {
                store = store.with_ttl(c);
            }
            store.setup().await.unwrap();
            store.setup().await.unwrap(); // migrations are idempotent
            store
        }
    })
    .await;
    let all: Vec<(String, PgPool)> = schemas.lock().unwrap().drain(..).collect();
    for (schema, admin) in all {
        sqlx::query(&format!("DROP SCHEMA {schema} CASCADE")).execute(&admin).await.unwrap();
    }
}

/// A store table created by the previous migrations (no TTL columns) stays readable and gains TTL support.
#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_store_migration_keeps_pre_ttl_rows_readable() {
    let Some((pool, schema, admin)) = schema_pool().await else { panic!("NEXURA_TEST_POSTGRES_URL is not set") };
    sqlx::query("CREATE TABLE store_migrations (v INTEGER PRIMARY KEY)").execute(&pool).await.unwrap();
    for (v, sql) in store_migrations().iter().take(2).enumerate() {
        sqlx::query(sql).execute(&pool).await.unwrap();
        sqlx::query("INSERT INTO store_migrations (v) VALUES ($1)").bind(v as i32).execute(&pool).await.unwrap();
    }
    sqlx::query("INSERT INTO store (prefix, key, value) VALUES ('legacy.ns', 'k', '{\"v\": 1}')").execute(&pool).await.unwrap();
    let clock = ManualClock::new(chrono::Utc::now());
    let store = PostgresStore::new(pool.clone()).with_ttl(TTLConfig::with_default_ttl(1.0)).with_clock(Arc::new(clock.clone()));
    store.setup().await.unwrap();
    store.setup().await.unwrap();
    let ns = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(store.get(&ns(&["legacy", "ns"]), "k").await.unwrap().unwrap().value, json!({"v": 1}), "pre-TTL rows stay readable");
    clock.advance(chrono::Duration::hours(24));
    assert!(store.get(&ns(&["legacy", "ns"]), "k").await.unwrap().is_some(), "legacy rows never expire");
    assert_eq!(store.sweep_ttl().await.unwrap(), 0);
    let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM store_migrations").fetch_one(&pool).await.unwrap();
    assert_eq!(n as usize, store_migrations().len());
    sqlx::query(&format!("DROP SCHEMA {schema} CASCADE")).execute(&admin).await.unwrap();
}

async fn blob_count(pool: &PgPool, thread: &str) -> i64 {
    sqlx::query_scalar("SELECT COUNT(*) FROM checkpoint_blobs WHERE thread_id = $1").bind(thread).fetch_one(pool).await.unwrap()
}

/// Blobs follow their checkpoints: `copy_thread` duplicates them, `prune` / `delete_for_runs` drop the
/// ones no remaining checkpoint references, `delete` drops all of them.
#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_saver_blob_lifecycle() {
    let Some((pool, schema, admin)) = schema_pool().await else { panic!("NEXURA_TEST_POSTGRES_URL is not set") };
    let saver = PostgresSaver::from_pool(pool.clone());
    saver.setup().await.unwrap();
    let (t, copy) = (format!("blob-{}", uuid_like()), format!("blob-copy-{}", uuid_like()));
    let mut parent = CheckpointConfig::new(&t);
    let mut ids = Vec::new();
    for i in 0..4 {
        let mut cp = Checkpoint::empty();
        cp.id = uuid6(i);
        let ver = Version(format!("{:032}.{:016}", i + 1, 0));
        cp.channel_values.insert("obj".into(), json!({"i": i}));
        cp.channel_versions.insert("obj".into(), ver.clone());
        let nv: ChannelVersions = [("obj".to_string(), ver)].into_iter().collect();
        let mut meta = CheckpointMetadata::default();
        meta.extra.insert("run_id".into(), json!(if i < 2 { "early" } else { "late" }));
        parent = saver.put(&parent, &cp, &meta, &nv).await.unwrap();
        ids.push(parent.clone());
    }
    assert_eq!(blob_count(&pool, &t).await, 4, "one blob per (channel, version)");
    saver.copy_thread(&t, &copy).await.unwrap();
    assert_eq!(blob_count(&pool, &copy).await, 4, "copy_thread copies blobs");

    saver.delete_for_runs(&["early".to_string()]).await.unwrap();
    assert_eq!(blob_count(&pool, &t).await, 2, "delete_for_runs drops blobs no remaining checkpoint references");
    // The copy carries the same run_id metadata, and delete_for_runs matches runs across all threads.
    assert_eq!(blob_count(&pool, &copy).await, 2, "the copy's checkpoints of that run go too; its other blobs stay");
    let tup = saver.get_tuple(&ids[3]).await.unwrap().unwrap();
    assert_eq!(tup.checkpoint.channel_values["obj"], json!({"i": 3}));

    saver.prune(std::slice::from_ref(&copy), PruneStrategy::KeepLatest).await.unwrap();
    assert_eq!(blob_count(&pool, &copy).await, 1, "keep_latest keeps only the blob the latest checkpoint references");
    let latest = saver.get_tuple(&CheckpointConfig::new(&copy)).await.unwrap().unwrap();
    assert_eq!(latest.checkpoint.channel_values["obj"], json!({"i": 3}));
    saver.prune(&[copy.clone(), t.clone()], PruneStrategy::Delete).await.unwrap();
    assert_eq!(blob_count(&pool, &copy).await + blob_count(&pool, &t).await, 0, "delete removes every blob");
    sqlx::query(&format!("DROP SCHEMA {schema} CASCADE")).execute(&admin).await.unwrap();
}
