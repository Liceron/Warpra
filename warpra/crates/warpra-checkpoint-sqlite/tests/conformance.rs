//! Runs the shared saver conformance suite against `InMemorySaver` and `SqliteSaver`.

use warpra::InMemorySaver;
use warpra_checkpoint_sqlite::conformance::{run_saver_conformance, run_sql_saver_conformance};
use warpra_checkpoint_sqlite::SqliteSaver;

#[tokio::test]
async fn in_memory_saver_conforms() {
    run_saver_conformance(&InMemorySaver::new()).await;
}

#[tokio::test]
async fn sqlite_in_memory_conforms() {
    run_sql_saver_conformance(&SqliteSaver::in_memory().await.unwrap()).await;
}

#[tokio::test]
async fn sqlite_file_conforms() {
    let dir = tempfile::tempdir().unwrap();
    run_sql_saver_conformance(&SqliteSaver::from_path(dir.path().join("c.db")).await.unwrap()).await;
}

#[tokio::test]
async fn concurrent_put_writes_from_many_tasks() {
    use warpra::checkpoint::{Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver};
    use warpra::types::ChannelVersions;
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let saver = Arc::new(SqliteSaver::from_path(dir.path().join("c.db")).await.unwrap());
    let cp = Checkpoint::empty();
    let cfg = saver.put(&CheckpointConfig::new("t"), &cp, &CheckpointMetadata::default(), &ChannelVersions::new()).await.unwrap();
    let mut hs = Vec::new();
    for i in 0..16 {
        let (s, c) = (saver.clone(), cfg.clone());
        hs.push(tokio::spawn(async move { s.put_writes(&c, &[("ch".into(), serde_json::json!(i))], &format!("task-{i:02}"), "").await }));
    }
    for h in hs {
        h.await.unwrap().unwrap();
    }
    let t = saver.get_tuple(&cfg).await.unwrap().unwrap();
    assert_eq!(t.pending_writes.len(), 16);
}
