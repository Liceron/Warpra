//! A SQLite database written by Python `langgraph-checkpoint-sqlite` opens in `SqliteSaver` with
//! `PythonCompatSerde`, and a graph resumes from it. The rows come from the real-Python fixtures in
//! `warpra/tests/fixtures/python/` (regenerate with `gen_fixtures.py`).

use std::sync::Arc;

use warpra::{CheckpointSaver, Command, CompileOpts, NodeCtx, NodeError, PythonCompatSerde, RunConfig, StateGraph, START};
use warpra::checkpoint::CheckpointConfig;
use warpra_checkpoint_sqlite::SqliteSaver;
use serde_json::{json, Value};

const FIXTURES: &str = include_str!("../../warpra/tests/fixtures/python/python_checkpoints.json");

/// DDL exactly as `langgraph-checkpoint-sqlite` creates it.
const PYTHON_DDL: [&str; 2] = [
    "CREATE TABLE IF NOT EXISTS checkpoints (thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '', checkpoint_id TEXT NOT NULL, parent_checkpoint_id TEXT, type TEXT, checkpoint BLOB, metadata BLOB, PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id))",
    "CREATE TABLE IF NOT EXISTS writes (thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '', checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL, task_path TEXT NOT NULL DEFAULT '', idx INTEGER NOT NULL, channel TEXT NOT NULL, type TEXT, value BLOB, PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx))",
];

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex")).collect()
}

/// Create a file database with Python's schema and insert the raw Python-written rows of `scenario`.
async fn python_db(path: &std::path::Path, scenario: &str) {
    let pool = sqlx::SqlitePool::connect_with(sqlx::sqlite::SqliteConnectOptions::new().filename(path).create_if_missing(true)).await.unwrap();
    for ddl in PYTHON_DDL {
        sqlx::query(ddl).execute(&pool).await.unwrap();
    }
    let f: Value = serde_json::from_str(FIXTURES).unwrap();
    let sc = &f["sqlite"][scenario];
    for r in sc["checkpoints"].as_array().unwrap() {
        sqlx::query("INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata) VALUES (?,?,?,?,?,?,?)")
            .bind(r["thread_id"].as_str())
            .bind(r["checkpoint_ns"].as_str())
            .bind(r["checkpoint_id"].as_str())
            .bind(r["parent_checkpoint_id"].as_str())
            .bind(r["type"].as_str())
            .bind(unhex(r["checkpoint_hex"].as_str().unwrap()))
            .bind(r["metadata"].as_str().unwrap().as_bytes().to_vec())
            .execute(&pool)
            .await
            .unwrap();
    }
    for w in sc["writes"].as_array().unwrap() {
        sqlx::query("INSERT INTO writes (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, value) VALUES (?,?,?,?,?,?,?,?,?)")
            .bind(w["thread_id"].as_str())
            .bind(w["checkpoint_ns"].as_str())
            .bind(w["checkpoint_id"].as_str())
            .bind(w["task_id"].as_str())
            .bind(w["task_path"].as_str())
            .bind(w["idx"].as_i64())
            .bind(w["channel"].as_str())
            .bind(w["type"].as_str())
            .bind(unhex(w["value_hex"].as_str().unwrap()))
            .execute(&pool)
            .await
            .unwrap();
    }
    pool.close().await;
}

#[tokio::test]
async fn python_written_sqlite_db_is_readable_and_resumable() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("py.db");
    python_db(&path, "chat").await;

    let saver = Arc::new(SqliteSaver::from_path(&path).await.unwrap().with_serde(Arc::new(PythonCompatSerde)));
    let t = saver.get_tuple(&CheckpointConfig::new("chat")).await.unwrap().expect("latest checkpoint");
    assert_eq!(t.checkpoint.v, 4);
    assert_eq!(t.checkpoint.channel_values["count"], 1);
    assert_eq!(t.checkpoint.channel_values["messages"][1]["role"], "assistant");
    assert!(t.parent_config.is_some());
    assert!(t.pending_writes.iter().any(|(_, ch, v)| ch == "__interrupt__" && v[0]["value"] == json!({"question": "approve?"})));
    let all = saver.list(&Default::default(), None, None, None).await.unwrap();
    assert_eq!(all.len(), 3);

    // Without the compat serde the msgpack blob is refused with a clear error, not mis-read.
    let plain = SqliteSaver::from_path(&path).await.unwrap();
    assert!(plain.get_tuple(&CheckpointConfig::new("chat")).await.unwrap_err().to_string().contains("msgpack"));

    let mut g = StateGraph::new().messages("messages").last_value("count");
    g.add_node_fn("agent", |_i: Value, _c: NodeCtx| async move { Ok::<Value, NodeError>(json!({})) }).unwrap();
    g.add_node_fn("human", |_i: Value, ctx: NodeCtx| async move {
        let ans = ctx.interrupt(json!({"question": "approve?"}))?;
        Ok::<Value, NodeError>(json!({"messages": [{"role": "user", "content": format!("answer:{ans}"), "id": "h-2"}], "count": 2}))
    })
    .unwrap();
    g.add_edge(START, "agent").unwrap();
    g.add_edge("agent", "human").unwrap();
    let app = g.compile(CompileOpts::new().checkpointer(saver.clone())).unwrap();
    let out = app.invoke(Command::new().resume("yes"), RunConfig::thread("chat")).await.unwrap();
    assert!(out.interrupts.is_empty());
    assert_eq!(out.value["messages"].as_array().unwrap().len(), 3);
    assert_eq!(out.value["messages"][2]["content"], "answer:\"yes\"");

    // New checkpoints are written as JSON (Python's loader accepts the "json" tag).
    let t = saver.get_tuple(&CheckpointConfig::new("chat")).await.unwrap().unwrap();
    assert_eq!(t.checkpoint.channel_values["count"], 2);
    let row = sqlx::query_scalar::<_, String>("SELECT type FROM checkpoints WHERE checkpoint_id = ?").bind(t.config.checkpoint_id.as_deref()).fetch_one(saver.pool()).await.unwrap();
    assert_eq!(row, "json");
}
