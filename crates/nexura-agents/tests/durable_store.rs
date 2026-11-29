//! The execution journal contract, run against both stores, plus SQLite specifics (migration
//! ledger, file mode, WAL, unique idempotency keys, BEGIN IMMEDIATE contention).

use std::sync::Arc;
use std::time::Duration;

use nexura_agents::durable::*;
use nexura_core::{NexuraError, ToolEffect};
use serde_json::{json, Map, Value};

fn eid(ws: &str, run: &str) -> ExecutionId {
    ExecutionId::new(ws, run).unwrap()
}

fn state() -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("agent".into(), json!("a"));
    m
}

fn intent(ws: &str, run: &str, key: &str) -> StepIntent {
    StepIntent::new(key, "digest", idempotency_key_for(ws, run, key), ToolEffect::NonIdempotent)
}

async fn sleep_ms(ms: u64) {
    tokio::time::sleep(Duration::from_millis(ms)).await;
}

/// The same scenario for every backend.
async fn exercise(s: &dyn ExecutionStore, ws: &str) {
    s.init_db().await.unwrap();
    assert!(s.get(&eid(ws, "missing")).await.unwrap().is_none());

    // create leases the run to its creator with token 1; duplicates are refused
    let run = s.create(CreateRun::agent(eid(ws, "r1"), "owner-a", "d1", state(), Duration::from_millis(300))).await.unwrap();
    assert_eq!((run.fencing_token, run.status, run.revision), (1, ExecutionStatus::Running, 1));
    assert!(s.create(CreateRun::agent(eid(ws, "r1"), "x", "d1", state(), Duration::from_secs(1))).await.is_err());
    let lease_a = run.lease().unwrap();

    // a live competitor gets None, a changed definition is refused, the owner re-claims freely
    assert!(s.claim(&eid(ws, "r1"), "owner-b", Duration::from_secs(5), "d1").await.unwrap().is_none());
    assert!(is_definition_mismatch(&s.claim(&eid(ws, "r1"), "owner-a", Duration::from_secs(5), "other").await.unwrap_err()));
    assert_eq!(s.claim(&eid(ws, "r1"), "owner-a", Duration::from_millis(300), "d1").await.unwrap().unwrap().fencing_token, 1);

    // intents, outcomes and effects in one fenced commit
    let key = "turn:1/call:c1";
    let i = intent(ws, "r1", key);
    let eff = EffectRecord::pending(eid(ws, "r1"), i.clone());
    let mut req = CommitRequest::new(state());
    req.steps = vec![StepRecord::Intent(i.clone())];
    req.effects = vec![eff.clone()];
    req.events = vec![json!({"type": "tool_dispatched", "step_key": key}), json!({"type": "second"})];
    s.commit(&lease_a, req).await.unwrap();
    let snap = s.get(&eid(ws, "r1")).await.unwrap().unwrap();
    assert_eq!(snap.events.iter().map(|e| e.sequence).collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(snap.steps[key].intent.as_ref(), Some(&i));
    assert_eq!(snap.effects[&eff.effect_id()].status, EffectStatus::Pending);

    // immutability and the effect state machine
    let mut other = i.clone();
    other.payload_digest = "changed".into();
    let mut bad = CommitRequest::new(state());
    bad.steps = vec![StepRecord::Intent(other)];
    assert!(is_execution_conflict(&s.commit(&lease_a, bad).await.unwrap_err()));
    let mut done = eff.clone();
    done.status = EffectStatus::Confirmed;
    done.result = json!("ok");
    let mut ok = CommitRequest::new(state());
    ok.steps = vec![StepRecord::Outcome(StepOutcome { step_key: key.into(), status: StepStatus::Completed, output: json!("ok") })];
    ok.effects = vec![done.clone()];
    s.commit(&lease_a, ok).await.unwrap();
    let mut back = done.clone();
    back.status = EffectStatus::Indeterminate;
    let mut bad = CommitRequest::new(state());
    bad.effects = vec![back];
    assert!(is_execution_conflict(&s.commit(&lease_a, bad).await.unwrap_err()));
    // a failed commit changed nothing
    assert_eq!(s.get(&eid(ws, "r1")).await.unwrap().unwrap().effects[&eff.effect_id()].status, EffectStatus::Confirmed);
    // expected_revision is honoured
    let rev = s.get(&eid(ws, "r1")).await.unwrap().unwrap().run.revision;
    let mut stale = CommitRequest::new(state());
    stale.expected_revision = Some(rev - 1);
    assert!(is_execution_conflict(&s.commit(&lease_a, stale).await.unwrap_err()));

    // expiry by the store clock: recoverable, takeover bumps the token and fences the old owner
    assert!(s.list_recoverable(Some(ws)).await.unwrap().is_empty());
    sleep_ms(450).await;
    assert_eq!(s.list_recoverable(Some(ws)).await.unwrap().iter().map(|r| r.execution_id.run_id.clone()).collect::<Vec<_>>(), vec!["r1"]);
    assert!(s.list_recoverable(Some("other-ws")).await.unwrap().is_empty());
    assert!(is_lease_lost(&s.renew(&lease_a, Duration::from_secs(1)).await.unwrap_err()), "an expired lease cannot even renew");
    let lease_b = s.claim(&eid(ws, "r1"), "owner-b", Duration::from_secs(5), "d1").await.unwrap().unwrap();
    assert_eq!(lease_b.fencing_token, 2);
    assert!(is_lease_lost(&s.commit(&lease_a, CommitRequest::new(state())).await.unwrap_err()));
    assert!(is_lease_lost(&s.release(&lease_a).await.unwrap_err()));
    let renewed = s.renew(&lease_b, Duration::from_secs(5)).await.unwrap();
    assert_eq!(renewed.fencing_token, 2);

    // resolve: only indeterminate effects, once
    let j = intent(ws, "r1", "turn:2/call:c2");
    let e2 = EffectRecord::pending(eid(ws, "r1"), j.clone());
    let mut req = CommitRequest::new(state());
    req.steps = vec![StepRecord::Intent(j)];
    req.effects = vec![e2.clone()];
    s.commit(&renewed, req).await.unwrap();
    let id2 = e2.effect_id();
    assert!(is_execution_conflict(&s.resolve_effect(&renewed, &id2, EffectResolution::Confirmed, "me", json!(1), None).await.unwrap_err()));
    let mut ind = e2.clone();
    ind.status = EffectStatus::Indeterminate;
    let mut req = CommitRequest::new(state());
    req.effects = vec![ind];
    s.commit(&renewed, req).await.unwrap();
    let rec = s.resolve_effect(&renewed, &id2, EffectResolution::NotApplied, "ops", json!("why"), Some("checked")).await.unwrap();
    assert_eq!((rec.status, rec.resolution, rec.resolved_by.as_deref()), (EffectStatus::Resolved, Some(EffectResolution::NotApplied), Some("ops")));
    assert!(is_effect_already_resolved(&s.resolve_effect(&renewed, &id2, EffectResolution::Confirmed, "ops", json!(1), None).await.unwrap_err()));
    assert_eq!(s.get(&eid(ws, "r1")).await.unwrap().unwrap().events.last().unwrap().event_type, "effect_resolved");

    // paused and terminal commits release the lease; terminal runs cannot be claimed
    let mut pause = CommitRequest::new(state());
    pause.status = ExecutionStatus::Paused;
    let paused = s.commit(&renewed, pause).await.unwrap();
    assert!(paused.lease_owner.is_none());
    let lease_c = s.claim(&eid(ws, "r1"), "owner-c", Duration::from_secs(5), "d1").await.unwrap().unwrap();
    assert_eq!(lease_c.fencing_token, 3);
    let mut fin = CommitRequest::new(state());
    fin.status = ExecutionStatus::Completed;
    s.commit(&lease_c, fin).await.unwrap();
    assert!(is_execution_conflict(&s.claim(&eid(ws, "r1"), "owner-d", Duration::from_secs(5), "d1").await.unwrap_err()));
    assert!(s.list_recoverable(Some(ws)).await.unwrap().is_empty(), "completed runs are not recoverable");

    // runs are isolated by workspace
    let other_ws = ExecutionId::new(format!("{ws}-2"), "r1").unwrap();
    s.create(CreateRun::agent(other_ws.clone(), "o", "d", state(), Duration::from_secs(5))).await.unwrap();
    assert!(s.get(&other_ws).await.unwrap().unwrap().steps.is_empty());
}

/// Workflow runs and parent links behave like agent runs in every store.
async fn workflow_runs(s: &dyn ExecutionStore, ws: &str) {
    s.init_db().await.unwrap();
    let parent = s.create(CreateRun::agent(eid(ws, "parent"), "o", "d", state(), Duration::from_secs(60))).await.unwrap();
    assert_eq!((parent.kind, parent.parent_run_id.clone()), (ExecutionKind::Agent, None));

    let mut params = CreateRun::agent(eid(ws, "flow-1"), "owner-w", "wf-digest", state(), Duration::from_secs(60));
    params.kind = ExecutionKind::Workflow;
    params.parent_run_id = Some("parent".into());
    params.origin = Some(json!({"source": "workflow"}));
    let run = s.create(params).await.unwrap();
    assert_eq!((run.kind, run.parent_run_id.as_deref()), (ExecutionKind::Workflow, Some("parent")));

    // the kind and the parent are part of the stored row, not just of the create result
    let snap = s.get(&eid(ws, "flow-1")).await.unwrap().unwrap();
    assert_eq!((snap.run.kind, snap.run.parent_run_id.as_deref(), snap.run.origin.clone()), (ExecutionKind::Workflow, Some("parent"), json!({"source": "workflow"})));

    // workflow step keys (`<node>#<n>[.<m>][[<i>]]`) commit; an invalid key is refused
    let lease = run.lease().unwrap();
    let key = "fetch#1.2[0]";
    let i = StepIntent::new(key, "digest", idempotency_key_for(ws, "flow-1", key), ToolEffect::Idempotent);
    let mut req = CommitRequest::new(state());
    req.steps = vec![StepRecord::Intent(i.clone())];
    req.effects = vec![EffectRecord::pending(eid(ws, "flow-1"), i)];
    s.commit(&lease, req).await.unwrap();
    let mut bad = CommitRequest::new(state());
    bad.steps = vec![StepRecord::Intent(StepIntent::new("not a key", "d", "nx-x", ToolEffect::Pure))];
    assert!(s.commit(&lease, bad).await.is_err());

    // claim and takeover keep kind and parent; recoverable lists them
    let again = s.claim(&eid(ws, "flow-1"), "owner-w", Duration::from_secs(60), "wf-digest").await.unwrap().unwrap();
    assert_eq!(again.fencing_token, 1);
    let kinds: Vec<(String, ExecutionKind, Option<String>)> =
        s.list_recoverable(Some(ws)).await.unwrap().into_iter().filter(|r| r.execution_id.run_id == "flow-1").map(|r| (r.execution_id.run_id, r.kind, r.parent_run_id)).collect();
    assert!(kinds.is_empty(), "a live lease is not recoverable");
    let mut fin = CommitRequest::new(state());
    fin.status = ExecutionStatus::Completed;
    let done = s.commit(&again, fin).await.unwrap();
    assert_eq!((done.kind, done.parent_run_id.as_deref()), (ExecutionKind::Workflow, Some("parent")));

    // a parent id must be a real, different run id
    let mut empty = CreateRun::agent(eid(ws, "flow-2"), "o", "d", state(), Duration::from_secs(5));
    empty.parent_run_id = Some(String::new());
    assert!(matches!(s.create(empty).await, Err(nexura_core::NexuraError::Validation(_))));
    let mut selfish = CreateRun::agent(eid(ws, "flow-3"), "o", "d", state(), Duration::from_secs(5));
    selfish.parent_run_id = Some("flow-3".into());
    assert!(matches!(s.create(selfish).await, Err(nexura_core::NexuraError::Validation(_))));
}

#[tokio::test]
async fn in_memory_execution_store_contract() {
    exercise(&InMemoryExecutionStore::new(), "ws").await;
    workflow_runs(&InMemoryExecutionStore::new(), "ws").await;
}

#[tokio::test]
async fn sqlite_execution_store_contract() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteExecutionStore::open(dir.path().join("j.db")).await.unwrap();
    exercise(&store, "ws").await;
    workflow_runs(&store, "ws").await;
}

#[tokio::test]
async fn sqlite_state_survives_reopening_and_the_file_is_private_wal() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("j.db");
    {
        let s = SqliteExecutionStore::open(&path).await.unwrap();
        s.create(CreateRun::agent(eid("ws", "r"), "o", "d", state(), Duration::from_secs(60))).await.unwrap();
        s.close().await.unwrap();
    }
    let s = SqliteExecutionStore::open(&path).await.unwrap();
    let snap = s.get(&eid("ws", "r")).await.unwrap().unwrap();
    assert_eq!((snap.run.lease_owner.as_deref(), snap.run.state["agent"].clone()), (Some("o"), json!("a")));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        // the WAL side files are derived from the main file and must be private too
        for suffix in ["-wal", "-shm"] {
            let side = std::path::PathBuf::from(format!("{}{suffix}", path.display()));
            if side.exists() {
                assert_eq!(std::fs::metadata(&side).unwrap().permissions().mode() & 0o777, 0o600, "{}", side.display());
            }
        }
    }
    let pool = sqlx::sqlite::SqlitePoolOptions::new().connect_with(sqlx::sqlite::SqliteConnectOptions::new().filename(&path)).await.unwrap();
    let mode: String = sqlx::query_scalar("PRAGMA journal_mode").fetch_one(&pool).await.unwrap();
    assert_eq!(mode, "wal");
    let versions: Vec<i64> = sqlx::query_scalar("SELECT version FROM nexura_exec_migrations").fetch_all(&pool).await.unwrap();
    assert_eq!(versions, vec![1]);
    let schema: String = sqlx::query_scalar("SELECT v FROM nexura_meta WHERE k='checkpoint_schema'").fetch_one(&pool).await.unwrap();
    assert_eq!(schema, CHECKPOINT_SCHEMA);
}

#[tokio::test]
async fn databases_from_a_newer_release_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("j.db");
    drop(SqliteExecutionStore::open(&path).await.unwrap());
    let pool = sqlx::sqlite::SqlitePoolOptions::new().connect_with(sqlx::sqlite::SqliteConnectOptions::new().filename(&path)).await.unwrap();
    sqlx::query("INSERT INTO nexura_exec_migrations (version, name, applied_at) VALUES (99, 'future', 0)").execute(&pool).await.unwrap();
    pool.close().await;
    let e = SqliteExecutionStore::open(&path).await.err().expect("refused");
    assert!(e.to_string().contains("Unsupported execution migration version 99"), "{e}");

    let path2 = dir.path().join("c.db");
    drop(SqliteCheckpointStore::open(&path2).await.unwrap());
    let pool = sqlx::sqlite::SqlitePoolOptions::new().connect_with(sqlx::sqlite::SqliteConnectOptions::new().filename(&path2)).await.unwrap();
    sqlx::query("UPDATE nexura_meta SET v='3' WHERE k='checkpoint_schema'").execute(&pool).await.unwrap();
    pool.close().await;
    let e = SqliteCheckpointStore::open(&path2).await.err().expect("refused");
    assert!(e.to_string().contains("Unsupported checkpoint_schema '3'"), "{e}");
}

#[tokio::test]
async fn idempotency_keys_are_unique_per_workspace() {
    let dir = tempfile::tempdir().unwrap();
    let s = SqliteExecutionStore::open(dir.path().join("j.db")).await.unwrap();
    let a = s.create(CreateRun::agent(eid("ws", "a"), "o", "d", state(), Duration::from_secs(60))).await.unwrap();
    let b = s.create(CreateRun::agent(eid("ws", "b"), "o", "d", state(), Duration::from_secs(60))).await.unwrap();
    // the same key under two runs of one workspace is refused by UNIQUE (workspace_id, idempotency_key)
    let shared = intent("ws", "a", "turn:1/call:c");
    let mut req = CommitRequest::new(state());
    req.steps = vec![StepRecord::Intent(shared.clone())];
    req.effects = vec![EffectRecord::pending(eid("ws", "a"), shared.clone())];
    s.commit(&a.lease().unwrap(), req).await.unwrap();
    let mut clash = StepIntent::new("turn:1/call:c", "digest", shared.idempotency_key.clone(), ToolEffect::Idempotent);
    clash.step_key = "turn:1/call:c".into();
    let mut req = CommitRequest::new(state());
    req.steps = vec![StepRecord::Intent(clash.clone())];
    req.effects = vec![EffectRecord::pending(eid("ws", "b"), clash)];
    assert!(is_execution_conflict(&s.commit(&b.lease().unwrap(), req).await.unwrap_err()));
}

#[tokio::test]
async fn concurrent_claims_have_exactly_one_winner() {
    let dir = tempfile::tempdir().unwrap();
    let s = Arc::new(SqliteExecutionStore::open(dir.path().join("j.db")).await.unwrap());
    let run = s.create(CreateRun::agent(eid("ws", "r"), "o", "d", state(), Duration::from_millis(100))).await.unwrap();
    sleep_ms(200).await;
    let mut tasks = Vec::new();
    for n in 0..6 {
        let s = s.clone();
        tasks.push(tokio::spawn(async move { s.claim(&eid("ws", "r"), &format!("w{n}"), Duration::from_secs(10), "d").await.unwrap().is_some() }));
    }
    let mut winners = 0;
    for t in tasks {
        winners += usize::from(t.await.unwrap());
    }
    assert_eq!(winners, 1, "BEGIN IMMEDIATE serializes the takeover");
    assert_eq!(s.get(&eid("ws", "r")).await.unwrap().unwrap().run.fencing_token, run.fencing_token + 1);
}

async fn raw_pool(path: &std::path::Path) -> sqlx::SqlitePool {
    sqlx::sqlite::SqlitePoolOptions::new().connect_with(sqlx::sqlite::SqliteConnectOptions::new().filename(path).create_if_missing(true)).await.unwrap()
}

/// A version 1 file (no `workspace_id`) as the Python SDK wrote it.
async fn write_v1_file(path: &std::path::Path, with_meta: bool) {
    let pool = raw_pool(path).await;
    for ddl in [
        "CREATE TABLE nexura_run_checkpoints (run_id TEXT PRIMARY KEY, data TEXT NOT NULL, updated_at REAL NOT NULL)",
        "CREATE TABLE nexura_run_claims (run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, expires_at REAL NOT NULL)",
        "CREATE TABLE nexura_sdk_approvals (approval_id TEXT PRIMARY KEY, payload TEXT NOT NULL, expires_at REAL NOT NULL, consumed_at REAL)",
        "CREATE TABLE nexura_meta (k TEXT PRIMARY KEY, v TEXT)",
    ] {
        sqlx::query(ddl).execute(&pool).await.unwrap();
    }
    if with_meta {
        sqlx::query("INSERT INTO nexura_meta (k, v) VALUES ('checkpoint_schema', '1')").execute(&pool).await.unwrap();
    }
    let payload = json!({"schema_version": 1, "phase": "model_next", "interruption": "{}"}).to_string();
    sqlx::query("INSERT INTO nexura_run_checkpoints (run_id, data, updated_at) VALUES ('old-run', ?, 5.0)").bind(&payload).execute(&pool).await.unwrap();
    sqlx::query("INSERT INTO nexura_run_claims (run_id, owner, expires_at) VALUES ('old-run', 'dead-owner', 1.0)").execute(&pool).await.unwrap();
    sqlx::query("INSERT INTO nexura_sdk_approvals (approval_id, payload, expires_at, consumed_at) VALUES ('ap-1', 'p', 4102444800.0, NULL)").execute(&pool).await.unwrap();
    pool.close().await;
}

#[tokio::test]
async fn a_version_1_checkpoint_database_is_migrated_on_open() {
    use nexura_agents::{ApprovalStore, CheckpointStore};
    for with_meta in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v1.db");
        write_v1_file(&path, with_meta).await;
        let store = SqliteCheckpointStore::open(&path).await.unwrap();
        // rows now belong to the default workspace
        let (phase, _) = store.load("old-run").await.unwrap().expect("the v1 checkpoint survives");
        assert_eq!(phase, "model_next");
        assert_eq!(store.list_incomplete(10).await.unwrap(), vec!["old-run".to_string()]);
        assert!(store.load_approval("ap-1").await.unwrap().is_some());
        assert!(store.consume_approval("ap-1", "p").await.unwrap());
        // the old claim had no lease_seconds: it got the 30 s default and has long expired
        assert!(store.claim("old-run", "new-owner", Duration::from_secs(5)).await.unwrap());
        // another workspace does not see the migrated rows
        let other = SqliteCheckpointStore::open_in(&path, "other").await.unwrap();
        assert!(other.load("old-run").await.unwrap().is_none());
        store.close().await;
        other.close().await;
        let pool = raw_pool(&path).await;
        let schema: String = sqlx::query_scalar("SELECT v FROM nexura_meta WHERE k='checkpoint_schema'").fetch_one(&pool).await.unwrap();
        assert_eq!(schema, CHECKPOINT_SCHEMA);
        let leftovers: i64 = sqlx::query_scalar("SELECT count(*) FROM sqlite_master WHERE name LIKE '%_v1'").fetch_one(&pool).await.unwrap();
        assert_eq!(leftovers, 0);
        pool.close().await;
        // opening again is a no-op
        SqliteCheckpointStore::open(&path).await.unwrap().close().await;
    }
}

// ------------------------------------------------------------------ Postgres (live, ignored)
//
// Run with a throwaway database:
//   docker run -d --rm --name nexura-test-pg-agents -e POSTGRES_PASSWORD=nexura -e POSTGRES_DB=nexura -p 127.0.0.1:55434:5432 postgres:16
//   NEXURA_TEST_POSTGRES_URL=postgres://postgres:nexura@127.0.0.1:55434/nexura cargo test -p nexura-agents --test durable_store -- --ignored postgres
// Every test uses its own workspace ids, so reruns and parallel tests do not collide.

fn pg_url() -> String {
    std::env::var("NEXURA_TEST_POSTGRES_URL").expect("set NEXURA_TEST_POSTGRES_URL to run the live Postgres tests")
}

fn unique(prefix: &str) -> String {
    format!("{prefix}-{}", uuid::Uuid::new_v4().simple())
}

#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_execution_store_contract() {
    let store = PostgresExecutionStore::connect(&pg_url()).await.unwrap();
    exercise(&store, &unique("pg-contract")).await;
    workflow_runs(&store, &unique("pg-workflow")).await;
    store.close().await.unwrap();
}

#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_concurrent_opens_and_claims_are_serialized() {
    let url = pg_url();
    // several processes opening a fresh database at once: the advisory lock makes the schema setup safe
    let mut opens = Vec::new();
    for _ in 0..4 {
        let url = url.clone();
        opens.push(tokio::spawn(async move { match PostgresCheckpointStore::connect_in(&url, "default", PostgresOptions::default()).await {
                Ok(s) => {
                    s.close().await;
                    true
                }
                Err(_) => false,
            }
        }));
    }
    for o in opens {
        assert!(o.await.unwrap());
    }
    let ws = unique("pg-race");
    let s = Arc::new(PostgresExecutionStore::connect(&url).await.unwrap());
    let run = s.create(CreateRun::agent(eid(&ws, "r"), "o", "d", state(), Duration::from_millis(100))).await.unwrap();
    sleep_ms(300).await;
    let mut tasks = Vec::new();
    for n in 0..6 {
        let s = s.clone();
        let ws = ws.clone();
        tasks.push(tokio::spawn(async move { s.claim(&eid(&ws, "r"), &format!("w{n}"), Duration::from_secs(10), "d").await.unwrap().is_some() }));
    }
    let mut winners = 0;
    for t in tasks {
        winners += usize::from(t.await.unwrap());
    }
    assert_eq!(winners, 1, "the row lock serializes the takeover");
    assert_eq!(s.get(&eid(&ws, "r")).await.unwrap().unwrap().run.fencing_token, run.fencing_token + 1);
}

#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_idempotency_keys_are_unique_per_workspace() {
    let ws = unique("pg-idem");
    let s = PostgresExecutionStore::connect(&pg_url()).await.unwrap();
    let a = s.create(CreateRun::agent(eid(&ws, "a"), "o", "d", state(), Duration::from_secs(60))).await.unwrap();
    let b = s.create(CreateRun::agent(eid(&ws, "b"), "o", "d", state(), Duration::from_secs(60))).await.unwrap();
    let shared = intent(&ws, "a", "turn:1/call:c");
    let mut req = CommitRequest::new(state());
    req.steps = vec![StepRecord::Intent(shared.clone())];
    req.effects = vec![EffectRecord::pending(eid(&ws, "a"), shared.clone())];
    s.commit(&a.lease().unwrap(), req).await.unwrap();
    let clash = StepIntent::new("turn:1/call:c", "digest", shared.idempotency_key.clone(), ToolEffect::Idempotent);
    let mut req = CommitRequest::new(state());
    req.steps = vec![StepRecord::Intent(clash.clone())];
    req.effects = vec![EffectRecord::pending(eid(&ws, "b"), clash)];
    assert!(is_execution_conflict(&s.commit(&b.lease().unwrap(), req).await.unwrap_err()));
    // the refused commit rolled back completely
    assert!(s.get(&eid(&ws, "b")).await.unwrap().unwrap().steps.is_empty());
}

#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_checkpoint_store_claims_fences_and_approvals() {
    use nexura_agents::{ApprovalStore, CheckpointStore};
    let ws = unique("pg-ckpt");
    let store = PostgresCheckpointStore::connect_in(&pg_url(), ws.clone(), PostgresOptions::default()).await.unwrap();
    assert_eq!(store.workspace_id(), ws);
    let payload = json!({"schema_version": 1, "interruption": "{}"});
    // an owner-less save is fine while nobody holds the run
    store.save("r1", "model_next", &payload).await.unwrap();
    assert_eq!(store.load("r1").await.unwrap().unwrap().0, "model_next");
    assert_eq!(store.list_incomplete(10).await.unwrap(), vec!["r1".to_string()]);
    // claims: exclusive while live, renewable by the holder, free after release
    assert!(store.claim("r1", "alice", Duration::from_millis(400)).await.unwrap());
    assert!(!store.claim("r1", "bob", Duration::from_secs(5)).await.unwrap());
    assert!(store.claim("r1", "alice", Duration::from_millis(400)).await.unwrap());
    // fencing: the holder writes (and renews), anybody else is refused
    store.save_fenced("r1", "tools_pending", &payload, Some("alice")).await.unwrap();
    assert!(is_checkpoint_lease_lost(&store.save_fenced("r1", "paused", &payload, Some("bob")).await.unwrap_err()));
    assert!(is_checkpoint_lease_lost(&store.save_fenced("r1", "paused", &payload, None).await.unwrap_err()), "an owner-less writer while a claim is live");
    assert!(is_checkpoint_lease_lost(&store.delete_fenced("r1", Some("bob")).await.unwrap_err()));
    assert_eq!(store.load("r1").await.unwrap().unwrap().0, "tools_pending");
    // expiry by the database clock: the claim is bob's to take, alice is fenced out
    sleep_ms(700).await;
    assert!(is_checkpoint_lease_lost(&store.save_fenced("r1", "paused", &payload, Some("alice")).await.unwrap_err()));
    assert!(store.claim("r1", "bob", Duration::from_secs(5)).await.unwrap());
    store.release("r1", "alice").await.unwrap();
    assert!(!store.claim("r1", "carol", Duration::from_secs(5)).await.unwrap(), "only the holder can release");
    store.delete_fenced("r1", Some("bob")).await.unwrap();
    assert!(store.load("r1").await.unwrap().is_none());
    store.release("r1", "bob").await.unwrap();
    assert!(store.claim("r1", "carol", Duration::from_secs(5)).await.unwrap());

    // approvals: registered once, immutable, consumed once, expiring
    let in_an_hour = nexura_agents::events::now_secs() + 3600.0;
    store.save_approval("ap", "payload", in_an_hour).await.unwrap();
    store.save_approval("ap", "payload", in_an_hour).await.unwrap();
    assert!(matches!(store.save_approval("ap", "other", in_an_hour).await, Err(NexuraError::ApprovalDecision(_))));
    assert_eq!(store.load_approval("ap").await.unwrap().as_deref(), Some("payload"));
    assert!(!store.consume_approval("ap", "tampered").await.unwrap());
    assert!(store.consume_approval("ap", "payload").await.unwrap());
    assert!(!store.consume_approval("ap", "payload").await.unwrap(), "single use");
    assert_eq!(store.load_approval("ap").await.unwrap().as_deref(), Some("payload"), "still loadable after consumption");
    store.save_approval("old", "p", 1.0).await.unwrap();
    assert!(!store.consume_approval("old", "p").await.unwrap(), "expired");

    // another workspace sees none of it
    let other = PostgresCheckpointStore::connect_in(&pg_url(), unique("pg-ckpt-other"), PostgresOptions::default()).await.unwrap();
    assert!(other.load_approval("ap").await.unwrap().is_none());
    assert!(other.claim("r1", "dave", Duration::from_secs(1)).await.unwrap());
    store.close().await;
    other.close().await;
}

#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn postgres_runs_survive_a_crash_and_recover_on_another_connection() {
    use nexura_agents::{Agent, DurableConfig, RunStatus, Runner};
    use nexura_core::{FnTool, ToolOutput, ToolSpec};
    let ws = unique("pg-recover");
    let url = pg_url();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let c = calls.clone();
    let tool: Arc<dyn nexura_core::Tool> = Arc::new(
        FnTool::new(ToolSpec::new("charge", "charge", json!({"type":"object"})), move |_, _| {
            let c = c.clone();
            async move {
                if c.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    futures::future::pending::<()>().await; // the first execution never finishes: the process "crashes"
                }
                Ok(ToolOutput::text("charged"))
            }
        })
        .with_effect(ToolEffect::Idempotent),
    );
    let model = || {
        let tc = nexura_core::ToolCall::new("c1", "charge", json!({}));
        let mut first = nexura_core::ModelResponse::text("");
        first.message = nexura_core::Message::assistant_tool_calls(None, vec![tc]);
        first.finish_reason = Some("tool_calls".into());
        PgScript::new(vec![first, nexura_core::ModelResponse::text("all done")])
    };
    let agent = Agent::builder("billing").model(model()).tool(tool.clone()).build().unwrap();
    let store = Arc::new(PostgresCheckpointStore::connect_in(&url, ws.clone(), PostgresOptions::default()).await.unwrap());
    let runner = Runner::builder().checkpoint_store(store.clone()).lease_ttl(Duration::from_millis(600)).build().unwrap();
    let doomed = runner.run_durable(&agent, "charge", DurableConfig::new("order-1", store.clone()).lease_ttl(Duration::from_millis(600)));
    let _ = tokio::time::timeout(Duration::from_millis(500), doomed).await; // drop the future mid-tool
    drop(runner);
    sleep_ms(900).await; // the lease runs out

    // a fresh pool (another process) recovers: the idempotent call re-runs once and the run completes
    let store2 = Arc::new(PostgresCheckpointStore::connect_in(&url, ws.clone(), PostgresOptions::default()).await.unwrap());
    let agent2 = Agent::builder("billing").model(PgScript::new(vec![nexura_core::ModelResponse::text("all done")])).tool(tool).build().unwrap();
    let runner2 = Runner::builder().checkpoint_store(store2.clone()).lease_ttl(Duration::from_secs(5)).build().unwrap();
    let recovered = runner2.recover(&agent2, "order-1").await.unwrap();
    assert_eq!(recovered.status, RunStatus::Completed);
    assert_eq!(recovered.final_output, "all done");
    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    let snap = store2.execution().get(&eid(&ws, "order-1")).await.unwrap().unwrap();
    assert_eq!(snap.run.status, ExecutionStatus::Completed);
    assert!(snap.run.fencing_token >= 2, "the takeover bumped the fencing token");
    store.close().await;
    store2.close().await;
}

/// A tiny scripted model (this test file has no shared helpers).
struct PgScript(parking_lot::Mutex<std::collections::VecDeque<nexura_core::ModelResponse>>);

impl PgScript {
    fn new(r: Vec<nexura_core::ModelResponse>) -> Arc<Self> {
        Arc::new(Self(parking_lot::Mutex::new(r.into())))
    }
}

#[async_trait::async_trait]
impl nexura_core::ChatModel for PgScript {
    fn model_id(&self) -> &str {
        "scripted:pg"
    }
    fn capabilities(&self) -> nexura_core::ProviderCapabilities {
        nexura_core::ProviderCapabilities { can_tools: true, ..Default::default() }
    }
    async fn generate(&self, _req: nexura_core::GenerationRequest, _ctx: &nexura_core::ExecutionContext) -> nexura_core::Result<nexura_core::ModelResponse> {
        self.0.lock().pop_front().ok_or_else(|| NexuraError::Other("script exhausted".into()))
    }
}
