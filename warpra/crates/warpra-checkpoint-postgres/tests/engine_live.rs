//! Engine-level tests: a real `StateGraph` compiled with `PostgresSaver`, compared against the same graph run with
//! `InMemorySaver`. They are `#[ignore]`d; run with
//! `NEXURA_TEST_POSTGRES_URL=postgres://user:pass@host/db cargo test -p warpra-checkpoint-postgres --test engine_live -- --ignored`.
//!
//! Every checkpoint the engine writes (channel values, channel version numbers, step, source, next tasks, snapshot
//! values) must be identical for both savers. In particular a channel that is emptied by the engine (an
//! `EphemeralValue` or non-accumulating `Topic` that receives no write in a step) gets a new version and must not
//! reappear in later or older checkpoints.

use std::sync::Arc;

use warpra::graph::reducers;
use warpra::*;
use warpra_checkpoint_postgres::PostgresSaver;
use serde_json::{json, Value};
use sqlx::postgres::PgPoolOptions;
use sqlx::PgPool;

type R = Result<(), Box<dyn std::error::Error>>;

async fn schema_pool() -> (PgPool, String, PgPool) {
    let url = std::env::var("NEXURA_TEST_POSTGRES_URL").expect("NEXURA_TEST_POSTGRES_URL is not set");
    let admin = PgPoolOptions::new().max_connections(1).connect(&url).await.expect("connect");
    let schema = format!(
        "nexura_eng_{:x}{:x}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    );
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
    (pool, schema, admin)
}

/// Graph: a -> b -> c -> d. `eph` (EphemeralValue) and `box` (Topic) are written by `a` and `c` only, so the engine
/// empties them in the steps that follow. `c` interrupts once for a human answer.
fn build(saver: Arc<dyn CheckpointSaver>, interrupt_in_c: bool) -> Pregel {
    let mut g = StateGraph::new()
        .last_value("v")
        .last_value("ans")
        .reducer_with_initial("log", reducers::append, json!([]))
        .channel("eph", EphemeralValue::new(false))
        .channel("box", Topic::new(false));
    g.add_node_fn("a", |_i: Value, _c: NodeCtx| async move {
        Ok::<Value, NodeError>(json!({"v": 1, "log": ["a"], "eph": "from-a", "box": ["m1", "m2"]}))
    })
    .unwrap();
    g.add_node_fn("b", |i: Value, _c: NodeCtx| async move {
        Ok::<Value, NodeError>(json!({"v": 2, "log": [format!("b saw eph={} box={}", i["eph"], i["box"])]}))
    })
    .unwrap();
    g.add_node_fn("c", move |i: Value, ctx: NodeCtx| async move {
        let ans = if interrupt_in_c { ctx.interrupt(json!("go?"))? } else { json!("auto") };
        Ok::<Value, NodeError>(json!({"log": [format!("c saw eph={} box={}", i["eph"], i["box"])], "ans": ans, "eph": "from-c"}))
    })
    .unwrap();
    g.add_node_fn("d", |i: Value, _c: NodeCtx| async move {
        Ok::<Value, NodeError>(json!({"log": [format!("d saw eph={} box={}", i["eph"], i["box"])]}))
    })
    .unwrap();
    g.add_edge(START, "a").unwrap();
    g.add_edge("a", "b").unwrap();
    g.add_edge("b", "c").unwrap();
    g.add_edge("c", "d").unwrap();
    g.compile(CompileOpts::new().checkpointer(saver)).unwrap()
}

/// Everything observable about every checkpoint of a thread, newest first, with run-specific ids replaced by indexes.
async fn trace(app: &Pregel, saver: &dyn CheckpointSaver, thread: &str) -> Value {
    let hist = app.get_state_history(&RunConfig::thread(thread), None, None, None).await.expect("history");
    let tuples = saver.list(&ListQuery::from(&CheckpointConfig::new(thread)), None, None, None).await.expect("list");
    assert_eq!(hist.len(), tuples.len());
    let ids: Vec<Option<String>> = tuples.iter().map(|t| t.config.checkpoint_id.clone()).collect();
    let mut out = Vec::new();
    for (snap, t) in hist.iter().zip(&tuples) {
        assert_eq!(snap.config.checkpoint_id, t.config.checkpoint_id);
        // the single-checkpoint read path agrees with the list path
        let got = saver.get_tuple(&t.config).await.expect("get_tuple").expect("exists");
        assert_eq!(got.checkpoint.channel_values, t.checkpoint.channel_values, "get_tuple vs list values");
        assert_eq!(got.checkpoint.channel_versions, t.checkpoint.channel_versions, "get_tuple vs list versions");
        let parent = t.parent_config.as_ref().and_then(|p| ids.iter().position(|i| *i == p.checkpoint_id));
        let versions: serde_json::Map<String, Value> =
            t.checkpoint.channel_versions.iter().map(|(k, v)| (k.clone(), json!(v.int_part()))).collect();
        out.push(json!({
            "step": t.metadata.step,
            "source": format!("{:?}", t.metadata.source),
            "parent_index": parent,
            "channel_values": t.checkpoint.channel_values,
            "version_numbers": versions,
            "updated_channels": t.checkpoint.updated_channels,
            "snapshot_values": snap.values,
            "next": snap.next,
            "task_names": snap.tasks.iter().map(|x| x.name.clone()).collect::<Vec<_>>(),
            "interrupts": snap.interrupts.iter().map(|i| i.value.clone()).collect::<Vec<_>>(),
        }));
    }
    Value::Array(out)
}

fn out_json(o: &GraphOutput) -> Value {
    json!({"value": o.value, "interrupts": o.interrupts.iter().map(|i| i.value.clone()).collect::<Vec<_>>()})
}

/// Run `scenario` against InMemorySaver and PostgresSaver, returning both outputs and traces.
async fn both<F, Fut>(interrupt_in_c: bool, scenario: F) -> Result<((Value, Value), (Value, Value)), Box<dyn std::error::Error>>
where
    F: Fn(Pregel) -> Fut,
    Fut: std::future::Future<Output = Result<Value, Box<dyn std::error::Error>>>,
{
    let mem = Arc::new(InMemorySaver::new());
    let mem_app = build(mem.clone(), interrupt_in_c);
    let mem_out = scenario(mem_app.clone()).await?;
    let mem_trace = trace(&mem_app, mem.as_ref(), "t").await;

    let (pool, schema, admin) = schema_pool().await;
    let pg = Arc::new(PostgresSaver::from_pool(pool));
    pg.setup().await?;
    let pg_app = build(pg.clone(), interrupt_in_c);
    let pg_out = scenario(pg_app.clone()).await?;
    let pg_trace = trace(&pg_app, pg.as_ref(), "t").await;
    sqlx::query(&format!("DROP SCHEMA {schema} CASCADE")).execute(&admin).await?;
    Ok(((mem_out, mem_trace), (pg_out, pg_trace)))
}

fn assert_same(label: &str, mem: &(Value, Value), pg: &(Value, Value)) {
    assert_eq!(mem.0, pg.0, "{label}: outputs differ (left = InMemorySaver, right = PostgresSaver)");
    let (m, p) = (mem.1.as_array().unwrap(), pg.1.as_array().unwrap());
    assert_eq!(m.len(), p.len(), "{label}: number of checkpoints");
    for (i, (a, b)) in m.iter().zip(p).enumerate() {
        assert_eq!(a, b, "{label}: checkpoint #{i} (newest first) differs (left = InMemorySaver, right = PostgresSaver)");
    }
}

/// Sanity: the scenario really exercised "channel emptied by the engine" (so the comparison is meaningful).
fn assert_clearing_happened(trace: &Value) {
    let t = trace.as_array().unwrap();
    // oldest first: find the checkpoint after `a` (eph present) and the one after `b` (eph emptied)
    let after_a = t.iter().find(|c| c["channel_values"].get("eph") == Some(&json!("from-a"))).expect("eph written by a");
    let after_b = t
        .iter()
        .find(|c| c["step"].as_i64() == after_a["step"].as_i64().map(|s| s + 1))
        .expect("checkpoint after b");
    assert!(after_b["channel_values"].get("eph").is_none(), "eph must be gone after b: {after_b}");
    // an emptied Topic checkpoints as `[]` (same as LangGraph), never as the old messages
    assert!(after_b["channel_values"].get("box").is_none_or(|b| b == &json!([])), "box must be emptied after b: {after_b}");
    assert!(
        after_b["version_numbers"]["eph"].as_u64() > after_a["version_numbers"]["eph"].as_u64(),
        "emptying eph must bump its version (a: {}, b: {})",
        after_a["version_numbers"],
        after_b["version_numbers"]
    );
    assert!(after_b["snapshot_values"].get("eph").is_none());
}

/// (a) A node-less step empties `eph` and `box`; no stale value may come back at any later checkpoint.
#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn engine_clears_channels_across_steps() -> R {
    let (mem, pg) = both(false, |app| async move {
        let out = app.invoke(json!({}), RunConfig::thread("t")).await?;
        Ok(out_json(&out))
    })
    .await?;
    assert_clearing_happened(&mem.1);
    assert_clearing_happened(&pg.1);
    assert_same("clear", &mem, &pg);
    let log = mem.0["value"]["log"].as_array().unwrap();
    assert_eq!(log[1], json!("b saw eph=\"from-a\" box=[\"m1\",\"m2\"]"));
    assert_eq!(log[3], json!("d saw eph=\"from-c\" box=null"), "{log:?}");
    Ok(())
}

/// (b) Interrupt inside `c`, inspect the paused state, resume with a Command.
#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn engine_interrupt_and_resume() -> R {
    let (mem, pg) = both(true, |app| async move {
        let cfg = RunConfig::thread("t");
        let first = app.invoke(json!({}), cfg.clone()).await?;
        assert_eq!(first.interrupts.len(), 1);
        let paused = app.get_state(&cfg, false).await?;
        assert_eq!(paused.next, ["c"]);
        assert!(paused.values.get("eph").is_none(), "eph was emptied by b before the interrupt: {}", paused.values);
        let second = app.invoke(Command::new().resume("yes"), cfg.clone()).await?;
        let done = app.get_state(&cfg, false).await?;
        Ok(json!({"first": out_json(&first), "paused": paused.values, "second": out_json(&second), "final": done.values}))
    })
    .await?;
    assert_clearing_happened(&mem.1);
    assert_same("interrupt/resume", &mem, &pg);
    assert_eq!(pg.0["second"]["value"]["ans"], "yes");
    Ok(())
}

/// (c) get_state_history, time-travel replay from every checkpoint, and an update_state fork.
#[tokio::test]
#[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
async fn engine_history_and_time_travel() -> R {
    let (mem, pg) = both(false, |app| async move {
        let cfg = RunConfig::thread("t");
        let first = app.invoke(json!({}), cfg.clone()).await?;
        let hist = app.get_state_history(&cfg, None, None, None).await?;
        let mut replays = Vec::new();
        // replay from every checkpoint, oldest first: each re-runs only the nodes after it
        for snap in hist.iter().rev() {
            let at = app.get_state(&snap.config, false).await?;
            let out = app.invoke((), snap.config.clone()).await?;
            replays.push(json!({"at_values": at.values, "at_next": at.next, "out": out_json(&out)}));
        }
        // fork: pretend `b` returned a different v, replay from there
        let before_c = hist.iter().find(|s| s.next == ["c"]).expect("checkpoint before c");
        let fork = app.update_state(&before_c.config, Some(json!({"v": 100})), Some("b")).await?;
        let forked = app.get_state(&fork, false).await?;
        let fork_out = app.invoke((), fork).await?;
        // limit / before
        let two = app.get_state_history(&cfg, None, None, Some(2)).await?;
        let older = app.get_state_history(&cfg, None, Some(&hist[1].config), None).await?;
        Ok(json!({
            "first": out_json(&first),
            "history_len": hist.len(),
            "replays": replays,
            "forked_values": forked.values,
            "forked_next": forked.next,
            "fork_out": out_json(&fork_out),
            "limit_len": two.len(),
            "before_len": older.len(),
        }))
    })
    .await?;
    assert_clearing_happened(&mem.1);
    assert_same("history/time-travel", &mem, &pg);
    Ok(())
}
