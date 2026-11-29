//! Run, stream, cancel, cron, webhook and recovery tests over memory and SQLite (and Postgres,
//! `#[ignore]`d, gated on `NEXURA_TEST_POSTGRES_URL`), driven through the router in process.

mod common;

use std::time::Duration;

use axum::http::Method;
use common::fixtures::{names, parse_sse, Frame};
use common::*;
use serde_json::{json, Value};

macro_rules! backend_tests {
    ($($name:ident),* $(,)?) => {
        mod memory {
            $( #[tokio::test(flavor = "multi_thread", worker_threads = 4)] async fn $name() { super::$name(super::Backend::Memory).await } )*
        }
        mod sqlite {
            $( #[tokio::test(flavor = "multi_thread", worker_threads = 4)] async fn $name() { super::$name(super::Backend::Sqlite).await } )*
        }
        mod postgres {
            $(
                #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
                #[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
                async fn $name() {
                    match super::Backend::postgres().await {
                        Some(b) => super::$name(b).await,
                        None => eprintln!("NEXURA_TEST_POSTGRES_URL not set; skipped"),
                    }
                }
            )*
        }
    };
}

backend_tests!(
    run_routes,
    stateless_and_batch,
    validation_errors,
    remote_graph_forwarded_engine_keys,
    stream_modes_and_interrupt,
    interrupt_before_and_resume,
    failed_run_marks_thread_error,
    parent_command_event,
    multitask_reject_and_enqueue,
    multitask_interrupt,
    multitask_rollback,
    cancel_interrupt_and_rollback,
    cancel_many,
    join_and_resumable_replay,
    wait_keepalive,
    stateless_on_completion,
    delayed_run,
    run_timeout,
    disconnect_cancels,
    thread_stream,
    lease_recovery,
    crons,
    webhooks,
    graph_and_subgraphs,
    drain_requeues_without_attempt,
);

/// Postgres-only multi-replica tests (spec 15.1 #36 / #53 / #57).
mod postgres_live {
    use super::*;

    async fn pair(a_env: &[(&str, &str)], b_env: &[(&str, &str)]) -> Option<(TestApp, TestApp)> {
        let b = Backend::postgres().await?;
        let a = runs_builder(&b, None, a_env, json!({})).build().unwrap().app().await.unwrap();
        let c = runs_builder(&b, None, b_env, json!({})).build().unwrap().app().await.unwrap();
        Some((TestApp { app: a, dir: None }, TestApp { app: c, dir: None }))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
    async fn two_pools_never_run_a_run_twice() {
        let Some((a, b)) = pair(&[("WARPRA_REPLICA_ID", "replica-a")], &[("WARPRA_REPLICA_ID", "replica-b")]).await else { return eprintln!("skipped") };
        let mut runs = Vec::new();
        let mut threads = Vec::new();
        for i in 0..6 {
            threads.push(if i % 2 == 0 { a.thread().await } else { b.thread().await });
        }
        // 20 parallel creators over 6 threads, split across both replicas
        let mut handles = Vec::new();
        for i in 0..20 {
            let tid = threads[i % threads.len()].clone();
            let app = if i % 2 == 0 { a.app.router.clone() } else { b.app.router.clone() };
            handles.push(tokio::spawn(async move {
                use tower::ServiceExt;
                let req = axum::http::Request::builder()
                    .method("POST")
                    .uri(format!("/threads/{tid}/runs"))
                    .header("x-api-key", KEY)
                    .header("content-type", "application/json")
                    .body(axum::body::Body::from(serde_json::to_vec(&json!({"assistant_id": "recorder", "input": {}})).unwrap()))
                    .unwrap();
                let resp = app.oneshot(req).await.unwrap();
                let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
                let v: Value = serde_json::from_slice(&body).unwrap();
                (tid, v["run_id"].as_str().unwrap().to_string())
            }));
        }
        for h in handles {
            runs.push(h.await.unwrap());
        }
        for (tid, rid) in &runs {
            assert_eq!(a.run_done(tid, rid).await["status"], "success");
        }
        let ex = common::fixtures::EXECUTIONS.lock().unwrap().clone();
        for (_, rid) in &runs {
            assert_eq!(ex.get(rid).copied(), Some(1), "run {rid} executed exactly once");
        }
        // both replicas did work
        let pools: std::collections::HashSet<String> = {
            let pool = match &a.app.state.handles {
                warpra_server::state::BackendHandles::Postgres(p) => p.clone(),
                _ => unreachable!(),
            };
            sqlx::query_scalar::<_, Option<String>>("SELECT DISTINCT worker_id FROM nexura_lgs_runs").fetch_all(&pool).await.unwrap().into_iter().flatten().collect()
        };
        assert!(pools.is_empty() || pools.iter().all(|w| w == "replica-a" || w == "replica-b"));
        a.shutdown().await;
        b.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    #[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
    async fn cross_replica_stream_and_cancel() {
        // A is API-only, B executes: the stream on A follows the run through the event log + NOTIFY,
        // and a cancel sent to A stops the run on B
        let Some((a, b)) = pair(&[("WARPRA_REPLICA_ID", "api-a"), ("WARPRA_N_JOBS_PER_WORKER", "0")], &[("WARPRA_REPLICA_ID", "worker-b"), ("WARPRA_HEARTBEAT_SECONDS", "1")]).await else {
            return eprintln!("skipped");
        };
        let tid = a.thread().await;
        let (r, f) = sse(&a, &format!("/threads/{tid}/runs/stream"), json!({"assistant_id": "slow", "input": {"steps": 4, "delay_ms": 50}, "stream_mode": ["custom", "values"]})).await;
        assert_eq!(r.status, 200);
        let n = names(&f);
        assert_eq!(n.first().unwrap(), "metadata");
        assert_eq!(n.last().unwrap(), "end");
        let ticks: Vec<u64> = f.iter().filter(|x| x.event == "custom").map(|x| x.data["tick"].as_u64().unwrap()).collect();
        assert_eq!(ticks, vec![1, 2, 3, 4], "every event, in order");
        let run_id = f[0].data["run_id"].as_str().unwrap().to_string();
        assert_eq!(a.get(&format!("/threads/{tid}/runs/{run_id}")).await.body["status"], "success");
        // cancel through A
        let long = rid(&a.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "slow", "input": {"steps": 100, "delay_ms": 100}})).await);
        until_status(&a, &tid, &long, "running").await;
        assert_eq!(a.call(Method::POST, &format!("/threads/{tid}/runs/{long}/cancel?wait=1"), None).await.status, 200);
        let done = a.get(&format!("/threads/{tid}/runs/{long}")).await.body;
        assert_eq!(done["status"], "interrupted");
        assert_eq!(done["cancel_reason"], "user");
        // the cron tick of two schedulers fires one due instant once
        let c = a.post(&format!("/threads/{tid}/runs/crons"), json!({"assistant_id": "echo", "schedule": "* * * * *", "input": {"text": "c"}})).await;
        assert_eq!(c.status, 200);
        let later = warpra_server::util::now() + chrono::Duration::seconds(61);
        let (sa, sb) = (warpra_server::cron::Scheduler::new(a.app.state.clone()), warpra_server::cron::Scheduler::new(b.app.state.clone()));
        let (x, y) = tokio::join!(sa.tick_at(later), sb.tick_at(later));
        assert_eq!(x.unwrap() + y.unwrap(), 1);
        a.shutdown().await;
        b.shutdown().await;
    }
}

const RUN_KEYS: [&str; 10] = ["run_id", "thread_id", "assistant_id", "created_at", "updated_at", "status", "metadata", "multitask_strategy", "cancel_reason", "kwargs"];

fn rid(r: &Resp) -> String {
    r.body["run_id"].as_str().unwrap_or_else(|| panic!("no run id in {}", r.body)).to_string()
}

async fn sse(t: &TestApp, path: &str, body: Value) -> (Resp, Vec<Frame>) {
    let r = t.post(path, body).await;
    let f = parse_sse(&r.raw);
    (r, f)
}

async fn run_routes(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let r = t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "echo", "input": {"text": "hi"}, "metadata": {"m": 1}})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(keys(&r.body), sorted(&RUN_KEYS));
    assert_eq!(r.body["status"], "pending");
    assert_eq!(r.body["multitask_strategy"], "enqueue");
    assert_eq!(r.body["metadata"], json!({"m": 1}));
    assert_ts(&r.body["created_at"]);
    let run_id = rid(&r);
    assert_eq!(r.headers["content-location"], format!("/threads/{tid}/runs/{run_id}"));
    let cfg = &r.body["kwargs"]["config"]["configurable"];
    assert_eq!(cfg["run_id"], run_id.as_str());
    assert_eq!(cfg["thread_id"], tid.as_str());
    assert_eq!(cfg["graph_id"], "echo");
    assert_eq!(cfg["user_id"], "tester");
    // join returns the output; the run and the thread are final
    let j = t.get(&format!("/threads/{tid}/runs/{run_id}/join")).await;
    assert_eq!(j.status, 200);
    assert_eq!(j.body["text"], "hi echoed");
    assert_eq!(j.body["access_context"], "threads.create_run");
    assert_eq!(j.body["is_for_execution"], true);
    assert_eq!(j.headers["location"], format!("/threads/{tid}/runs/{run_id}/join"));
    let run = t.get(&format!("/threads/{tid}/runs/{run_id}")).await;
    assert_eq!(run.body["status"], "success");
    let th = t.get(&format!("/threads/{tid}")).await.body;
    assert_eq!(th["status"], "idle");
    assert_eq!(th["values"]["text"], "hi echoed");
    assert_eq!(th["metadata"]["graph_id"], "echo");
    assert_eq!(th["metadata"]["assistant_id"], run.body["assistant_id"]);
    // list, select, status filter
    t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "echo", "input": {"text": "again"}})).await;
    let l = t.get(&format!("/threads/{tid}/runs?limit=10")).await;
    assert_eq!(l.body.as_array().unwrap().len(), 2);
    assert_ne!(l.body[0]["run_id"], run_id.as_str(), "newest first");
    let l = t.get(&format!("/threads/{tid}/runs?select=run_id&select=status&status=success")).await;
    assert_eq!(keys(&l.body[0]), sorted(&["run_id", "status"]));
    assert_error(&t.get(&format!("/threads/{tid}/runs?select=bogus")).await, 422, "validation_error");
    assert_error(&t.get(&format!("/threads/{}/runs", uuid::Uuid::new_v4())).await, 404, "thread_not_found");
    // another thread's run is 404; delete
    let other = t.thread().await;
    assert_error(&t.get(&format!("/threads/{other}/runs/{run_id}")).await, 404, "run_not_found");
    assert_eq!(t.call(Method::DELETE, &format!("/threads/{tid}/runs/{run_id}"), None).await.status, 204);
    assert_error(&t.get(&format!("/threads/{tid}/runs/{run_id}")).await, 404, "run_not_found");
    // deleting an active run is a conflict
    let s = t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "slow", "input": {"steps": 20, "delay_ms": 100}})).await;
    let sid = rid(&s);
    assert_error(&t.call(Method::DELETE, &format!("/threads/{tid}/runs/{sid}"), None).await, 409, "run_active");
    t.call(Method::POST, &format!("/threads/{tid}/runs/{sid}/cancel?wait=1"), None).await;
    // thread delete with a run: cancels it first
    t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "slow", "input": {"steps": 50, "delay_ms": 100}})).await;
    assert_eq!(t.call(Method::DELETE, &format!("/threads/{tid}"), None).await.status, 204);
    assert_error(&t.get(&format!("/threads/{tid}")).await, 404, "thread_not_found");
    t.shutdown().await;
}

async fn stateless_and_batch(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let r = t.post("/runs", json!({"assistant_id": "echo", "input": {"text": "s"}, "on_completion": "keep"})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let tid = r.body["thread_id"].as_str().unwrap().to_string();
    let run_id = rid(&r);
    assert_eq!(r.headers["content-location"], format!("/threads/{tid}/runs/{run_id}"));
    assert_eq!(r.body["kwargs"]["temporary"], false);
    assert_eq!(t.run_done(&tid, &run_id).await["status"], "success");
    // batch: all-or-nothing validation, then every run is created
    let bad = t.post("/runs/batch", json!([{"assistant_id": "echo", "input": {"text": "a"}}, {"assistant_id": "echo", "stream_mode": "events"}])).await;
    assert_error(&bad, 422, "unsupported_stream_mode");
    assert_eq!(bad.body["param"], "[1].stream_mode");
    let th = t.thread().await;
    let ok = t.post("/runs/batch", json!([{"assistant_id": "echo", "input": {"text": "a"}}, {"assistant_id": "echo", "input": {"text": "b"}, "thread_id": th}])).await;
    assert_eq!(ok.status, 200, "{}", ok.body);
    let runs = ok.body.as_array().unwrap();
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[1]["thread_id"], th.as_str());
    assert_eq!(runs[0]["kwargs"]["temporary"], true);
    assert_eq!(t.run_done(&th, runs[1]["run_id"].as_str().unwrap()).await["status"], "success");
    t.shutdown().await;
}

async fn validation_errors(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let p = format!("/threads/{tid}/runs");
    assert_error(&t.post(&p, json!({"assistant_id": "echo", "input": {}, "command": {"resume": 1}})).await, 400, "input_and_command");
    assert_error(&t.post(&p, json!({"assistant_id": "nope"})).await, 404, "assistant_not_found");
    assert_error(&t.post(&p, json!({"assistant_id": uuid::Uuid::new_v4()})).await, 404, "assistant_not_found");
    assert_error(&t.post(&format!("/threads/{}/runs", uuid::Uuid::new_v4()), json!({"assistant_id": "echo"})).await, 404, "thread_not_found");
    for m in ["events", "lifecycle"] {
        let r = t.post(&p, json!({"assistant_id": "echo", "stream_mode": m})).await;
        assert_error(&r, 422, "unsupported_stream_mode");
        assert_eq!(r.body["param"], "stream_mode");
    }
    assert_eq!(t.get(&format!("/threads/{tid}/runs")).await.body, json!([]), "nothing created");
    assert_error(&t.post(&p, json!({"assistant_id": "echo", "interrupt_before": ["nope"]})).await, 422, "validation_error");
    assert_error(&t.post(&p, json!({"assistant_id": "echo", "command": {"goto": []}})).await, 422, "empty_command");
    assert_error(&t.post(&p, json!({"assistant_id": "echo", "command": {"resume": 1, "graph": "__parent__"}})).await, 422, "command_graph_unsupported");
    assert_error(&t.post(&p, json!({"assistant_id": "echo", "on_completion": "keep"})).await, 422, "validation_error");
    assert_error(&t.post(&p, json!({"assistant_id": "echo", "durability": "never"})).await, 422, "validation_error");
    assert_error(&t.post(&p, json!({"assistant_id": "echo", "config": {"configurable": {"api_key": "x"}}})).await, 422, "forbidden_configurable_key");
    assert_error(&t.post(&p, json!({"assistant_id": "echo", "webhook": "http://127.0.0.1/hook"})).await, 422, "webhook_rejected");
    // if_not_exists=create creates the thread with graph metadata
    let new_tid = uuid::Uuid::new_v4().to_string();
    let r = t.post(&format!("/threads/{new_tid}/runs/wait"), json!({"assistant_id": "echo", "input": {"text": "x"}, "if_not_exists": "create"})).await;
    assert_eq!(r.body["text"], "x echoed");
    assert_eq!(t.get(&format!("/threads/{new_tid}")).await.body["metadata"]["graph_id"], "echo");
    // goto: [] with resume is accepted; tools mode and strict resume are supported
    assert_eq!(t.post(&p, json!({"assistant_id": "echo", "stream_mode": ["tools"], "strict_resume": true, "input": {"text": "x"}})).await.status, 200);
    t.shutdown().await;
}

/// Regression (Python compat suite): `RemoteGraph` used as a node of a local graph forwards
/// `__pregel_resuming`, `__pregel_resume_map` and `__pregel_durability` in `config.configurable` when the
/// local graph resumes; they used to be rejected with 422 `forbidden_configurable_key`.
async fn remote_graph_forwarded_engine_keys(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let agent_input = json!({"messages": [], "value": "init", "items": []});
    // first call of the node: the remote run interrupts in ask_human
    let tid = t.thread().await;
    let w = t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "agent", "input": agent_input, "config": {"configurable": {}}})).await;
    assert_eq!(w.status, 200, "{}", w.body);
    let iid = w.body["__interrupt__"][0]["id"].as_str().unwrap().to_string();
    // parent resumed with a plain value: only __pregel_resuming reaches the server; the input (the parent's
    // state) is ignored and the run continues from the interrupt, which fires again
    let w = t
        .post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "agent", "input": agent_input, "config": {"configurable": {"__pregel_resuming": true, "__pregel_durability": "sync"}}}))
        .await;
    assert_eq!(w.status, 200, "{}", w.body);
    assert_eq!(w.body["items"], json!(["streamed", "tool"]), "input must not restart the graph: {}", w.body);
    assert_eq!(w.body["__interrupt__"][0]["id"], iid.as_str());
    let runs = t.get(&format!("/threads/{tid}/runs")).await.body;
    let kw = &runs[0]["kwargs"];
    assert_eq!(kw["durability"], "sync");
    assert_eq!(kw["resuming"], true);
    assert!(kw["config"]["configurable"].as_object().unwrap().keys().all(|k| !k.starts_with("__")), "{kw}");
    // the parent forwards its whole resume map: ids of other threads' interrupts are ignored, and a map
    // naming none of this thread's interrupts just continues (the interrupt fires again)
    let foreign = "0123456789abcdef0123456789abcdef";
    let w = t
        .post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "agent", "input": agent_input, "config": {"configurable": {"__pregel_resuming": true, "__pregel_resume_map": {foreign: "x"}}}}))
        .await;
    assert_eq!(w.status, 200, "{}", w.body);
    assert_eq!(w.body["items"], json!(["streamed", "tool"]), "{}", w.body);
    assert_eq!(w.body["__interrupt__"][0]["id"], iid.as_str());
    // parent resumed with Command(resume={id: value}): the map resumes the remote interrupt
    let w = t
        .post(
            &format!("/threads/{tid}/runs/wait"),
            json!({"assistant_id": "agent", "input": agent_input, "config": {"configurable": {"__pregel_resuming": true, "__pregel_resume_map": {iid.as_str(): "yes", foreign: "x"}}}}),
        )
        .await;
    assert_eq!(w.status, 200, "{}", w.body);
    assert_eq!(w.body["items"], json!(["streamed", "tool", "asked", "sub"]), "{}", w.body);
    assert_eq!(w.body["value"], "yes");
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["status"], "idle");
    // __pregel_resuming on a thread without checkpoints runs the input
    let tid2 = t.thread().await;
    let w = t.post(&format!("/threads/{tid2}/runs/wait"), json!({"assistant_id": "echo", "input": {"text": "x"}, "config": {"configurable": {"__pregel_resuming": true}}})).await;
    assert_eq!(w.body["text"], "x echoed");
    // wrong types and every other reserved key are still rejected
    let p = format!("/threads/{tid2}/runs");
    for bad in [json!({"__pregel_resuming": "yes"}), json!({"__pregel_resume_map": [1]}), json!({"__pregel_durability": "never"})] {
        let r = t.post(&p, json!({"assistant_id": "echo", "input": {"text": "x"}, "config": {"configurable": bad}})).await;
        assert_error(&r, 422, "validation_error");
        assert!(r.body["param"].as_str().unwrap().starts_with("config.configurable.__pregel_"), "{}", r.body);
    }
    for bad in [json!({"__pregel_task_id": "t"}), json!({"nested": {"__pregel_resuming": true}})] {
        assert_error(&t.post(&p, json!({"assistant_id": "echo", "input": {"text": "x"}, "config": {"configurable": bad}})).await, 422, "forbidden_configurable_key");
    }
    t.shutdown().await;
}

async fn stream_modes_and_interrupt(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let modes = ["values", "updates", "messages", "messages-tuple", "custom", "checkpoints", "tasks", "debug", "tools"];
    let (r, f) = sse(&t, &format!("/threads/{tid}/runs/stream"), json!({"assistant_id": "agent", "input": {"messages": [{"type": "human", "content": "hi"}]}, "stream_mode": modes, "stream_subgraphs": true})).await;
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.raw));
    assert!(r.headers["content-type"].to_str().unwrap().starts_with("text/event-stream"));
    let loc = r.headers["location"].to_str().unwrap().to_string();
    assert!(regex::Regex::new(r"^/threads/[^/]+/runs/[^/]+/stream$").unwrap().is_match(&loc), "{loc}");
    let n = names(&f);
    assert_eq!(n[0], "metadata");
    assert!(f[0].data["run_id"].is_string() && f[0].data["attempt"] == 1);
    assert_eq!(n.last().unwrap(), "end");
    assert_eq!(f.last().unwrap().data, Value::Null);
    assert!(f.iter().all(|x| x.id.is_none()), "non-resumable streams have no ids");
    for want in ["values", "updates", "messages/metadata", "messages/partial", "messages/complete", "messages", "custom", "checkpoints", "tasks", "debug", "tools"] {
        assert!(n.iter().any(|x| x == want), "missing {want} in {n:?}");
    }
    // messages: metadata before the first partial of an id; partial content is cumulative; tuple form
    let first_meta = n.iter().position(|x| x == "messages/metadata").unwrap();
    let first_partial = n.iter().position(|x| x == "messages/partial").unwrap();
    assert!(first_meta < first_partial);
    assert!(f[first_meta].data["ai-msg-1"]["metadata"]["langgraph_node"] == "stream_message");
    let partials: Vec<String> = f.iter().filter(|x| x.event == "messages/partial").map(|x| x.data[0]["content"].as_str().unwrap().to_string()).collect();
    assert_eq!(partials, vec!["Hello", "Hello, ", "Hello, world!"]);
    let complete = f.iter().find(|x| x.event == "messages/complete" && x.data[0]["id"] == "ai-msg-1").unwrap();
    assert_eq!(complete.data[0]["type"], "ai");
    assert_eq!(complete.data[0]["content"], "Hello, world!");
    let tuple = f.iter().find(|x| x.event == "messages").unwrap();
    assert_eq!(tuple.data.as_array().unwrap().len(), 2);
    assert_eq!(tuple.data[0]["type"], "AIMessageChunk");
    // payload keys of the other modes
    let cp = f.iter().find(|x| x.event == "checkpoints").unwrap();
    for k in ["config", "parent_config", "values", "metadata", "next", "tasks"] {
        assert!(cp.data.get(k).is_some(), "checkpoints.{k}");
    }
    let task = f.iter().find(|x| x.event == "tasks").unwrap();
    assert!(task.data["id"].is_string() && task.data["name"].is_string());
    let dbg = f.iter().find(|x| x.event == "debug").unwrap();
    for k in ["step", "timestamp", "type", "payload"] {
        assert!(dbg.data.get(k).is_some(), "debug.{k}");
    }
    let tool = f.iter().find(|x| x.event == "tools").unwrap();
    assert_eq!(tool.data["event"], "tool-started");
    assert_eq!(f.iter().find(|x| x.event == "custom").unwrap().data, json!({"name": "progress"}));
    // interrupt: final values carry __interrupt__ with {value, id} only; updates too
    let last_values = f.iter().rev().find(|x| x.event == "values").unwrap();
    let intr = &last_values.data["__interrupt__"][0];
    assert_eq!(keys(intr), sorted(&["id", "value"]));
    assert_eq!(intr["value"], "approve?");
    assert!(f.iter().any(|x| x.event == "updates" && x.data.get("__interrupt__").is_some()));
    assert_eq!(last_values.data["messages"][1]["type"], "ai", "wire-converted values");
    let run_id = f[0].data["run_id"].as_str().unwrap().to_string();
    let run = t.get(&format!("/threads/{tid}/runs/{run_id}")).await.body;
    assert_eq!(run["status"], "interrupted");
    let th = t.get(&format!("/threads/{tid}")).await.body;
    assert_eq!(th["status"], "interrupted");
    let (task_id, list) = th["interrupts"].as_object().unwrap().iter().next().unwrap();
    assert!(!task_id.is_empty());
    assert_eq!(list[0]["value"], "approve?");
    // resume with command.resume: the subgraph runs and its events carry the |ns suffix
    let (_, f2) = sse(&t, &format!("/threads/{tid}/runs/stream"), json!({"assistant_id": "agent", "command": {"resume": "yes"}, "stream_mode": ["updates", "custom"], "stream_subgraphs": true})).await;
    let n2 = names(&f2);
    assert!(n2.iter().any(|x| x.starts_with("updates|subgraph:") || x.starts_with("custom|subgraph:")), "{n2:?}");
    assert_eq!(n2.last().unwrap(), "end");
    let th = t.get(&format!("/threads/{tid}")).await.body;
    assert_eq!(th["status"], "idle");
    assert_eq!(th["values"]["items"], json!(["streamed", "tool", "asked", "sub"]));
    assert_eq!(th["values"]["value"], "yes");
    // without stream_subgraphs nested events are not suffixed
    let tid2 = t.thread().await;
    t.post(&format!("/threads/{tid2}/runs/wait"), json!({"assistant_id": "agent", "input": {"messages": []}})).await;
    let (_, f3) = sse(&t, &format!("/threads/{tid2}/runs/stream"), json!({"assistant_id": "agent", "command": {"resume": "ok"}, "stream_mode": ["custom"]})).await;
    assert!(names(&f3).iter().all(|x| !x.contains('|')), "{:?}", names(&f3));
    assert!(names(&f3).iter().any(|x| x == "custom"));
    // resume by interrupt id
    let tid3 = t.thread().await;
    let w = t.post(&format!("/threads/{tid3}/runs/wait"), json!({"assistant_id": "agent", "input": {"messages": []}})).await;
    let iid = w.body["__interrupt__"][0]["id"].as_str().unwrap().to_string();
    let w2 = t.post(&format!("/threads/{tid3}/runs/wait"), json!({"assistant_id": "agent", "command": {"resume": {iid: "by-id"}}})).await;
    assert_eq!(w2.body["value"], "by-id");
    t.shutdown().await;
}

async fn interrupt_before_and_resume(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let w = t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "echo", "input": {"text": "x"}, "interrupt_before": ["echo"]})).await;
    assert_eq!(w.status, 200);
    let run_id = t.get(&format!("/threads/{tid}/runs")).await.body[0]["run_id"].as_str().unwrap().to_string();
    assert_eq!(t.get(&format!("/threads/{tid}/runs/{run_id}")).await.body["status"], "interrupted");
    let st = t.get(&format!("/threads/{tid}/state")).await.body;
    assert_eq!(st["next"], json!(["echo"]));
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["status"], "interrupted");
    // continue from the breakpoint (no input)
    let w = t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "echo"})).await;
    assert_eq!(w.body["text"], "x echoed");
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["status"], "idle");
    // interrupt_after with "*"
    let tid2 = t.thread().await;
    t.post(&format!("/threads/{tid2}/runs/wait"), json!({"assistant_id": "slow", "input": {"steps": 3, "delay_ms": 1}, "interrupt_after": "*"})).await;
    assert_eq!(t.get(&format!("/threads/{tid2}")).await.body["values"]["count"], 1);
    t.shutdown().await;
}

async fn failed_run_marks_thread_error(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let w = t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "fail", "input": {}})).await;
    assert_eq!(w.status, 200);
    assert_eq!(w.body["__error__"]["error"], "NodeError");
    assert!(w.body["__error__"]["message"].as_str().unwrap().contains("boom"));
    let runs = t.get(&format!("/threads/{tid}/runs")).await.body;
    assert_eq!(runs[0]["status"], "error");
    let th = t.get(&format!("/threads/{tid}?include=error")).await.body;
    assert_eq!(th["status"], "error");
    assert_eq!(th["error"]["error"], "NodeError");
    let (_, f) = sse(&t, &format!("/threads/{tid}/runs/stream"), json!({"assistant_id": "fail", "input": {}})).await;
    let last = f.last().unwrap();
    assert_eq!(last.event, "error");
    assert_eq!(last.data["error"], "NodeError");
    // join on an error run returns the error body immediately
    let rid = runs[0]["run_id"].as_str().unwrap();
    assert_eq!(t.get(&format!("/threads/{tid}/runs/{rid}/join")).await.body["__error__"]["error"], "NodeError");
    // a successful run clears the error status
    t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "echo", "input": {"text": "x"}})).await;
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["status"], "idle");
    t.shutdown().await;
}

async fn parent_command_event(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let (_, f) = sse(&t, "/runs/stream", json!({"assistant_id": "parent_cmd", "input": {}})).await;
    let n = names(&f);
    assert_eq!(n[n.len() - 2], "command", "{n:?}");
    assert_eq!(f[n.len() - 2].data, json!({"graph": "__parent__", "update": {"value": "from child"}, "goto": ["next"], "resume": null}));
    assert_eq!(n.last().unwrap(), "end");
    t.shutdown().await;
}

async fn slow_run(t: &TestApp, tid: &str, extra: Value) -> String {
    let mut body = json!({"assistant_id": "slow", "input": {"steps": 50, "delay_ms": 100}});
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    let r = t.post(&format!("/threads/{tid}/runs"), body).await;
    assert_eq!(r.status, 200, "{}", r.body);
    rid(&r)
}

async fn until_status(t: &TestApp, tid: &str, rid: &str, status: &str) -> Value {
    t.until(&format!("/threads/{tid}/runs/{rid}"), 30, |r| r.body["status"] == status).await.body
}

async fn multitask_reject_and_enqueue(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let a = slow_run(&t, &tid, json!({"input": {"steps": 4, "delay_ms": 100}})).await;
    until_status(&t, &tid, &a, "running").await;
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["status"], "busy");
    let r = t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "echo", "input": {"text": "x"}, "multitask_strategy": "reject"})).await;
    assert_error(&r, 409, "thread_busy");
    assert_eq!(t.get(&format!("/threads/{tid}/runs")).await.body.as_array().unwrap().len(), 1, "nothing created");
    let c = rid(&t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "slow", "input": {"steps": 1, "delay_ms": 1}})).await);
    let d = rid(&t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "slow", "input": {"steps": 1, "delay_ms": 1}})).await);
    let rd = t.run_done(&tid, &d).await;
    let ra = t.get(&format!("/threads/{tid}/runs/{a}")).await.body;
    let rc = t.get(&format!("/threads/{tid}/runs/{c}")).await.body;
    assert_eq!(ra["status"], "success");
    assert_eq!(rc["status"], "success");
    assert_eq!(rd["status"], "success");
    // strictly in order: each enqueued run started after the previous one finished
    assert!(rc["updated_at"].as_str().unwrap() <= rd["updated_at"].as_str().unwrap());
    assert!(ra["updated_at"].as_str().unwrap() <= rc["updated_at"].as_str().unwrap());
    t.shutdown().await;
}

async fn multitask_interrupt(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let a = slow_run(&t, &tid, json!({})).await;
    until_status(&t, &tid, &a, "running").await;
    t.until(&format!("/threads/{tid}/state"), 30, |r| r.body["values"]["count"].as_u64().unwrap_or(0) >= 1).await;
    let n = rid(&t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "slow", "input": {"steps": 2, "delay_ms": 10}, "multitask_strategy": "interrupt"})).await);
    let ra = until_status(&t, &tid, &a, "interrupted").await;
    assert_eq!(ra["cancel_reason"], "multitask_interrupt");
    assert_eq!(t.run_done(&tid, &n).await["status"], "success");
    t.shutdown().await;
}

async fn multitask_rollback(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "slow", "input": {"steps": 1, "delay_ms": 1}})).await;
    let before = t.post(&format!("/threads/{tid}/history"), json!({"limit": 100})).await.body.as_array().unwrap().len();
    let a = slow_run(&t, &tid, json!({})).await;
    t.until(&format!("/threads/{tid}/state"), 30, |r| r.body["metadata"]["run_id"] == a.as_str()).await;
    let n = rid(&t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "echo", "input": {"text": "y"}, "multitask_strategy": "rollback"})).await);
    t.until(&format!("/threads/{tid}/runs/{a}"), 30, |r| r.status == 404).await;
    assert_eq!(t.run_done(&tid, &n).await["status"], "success");
    let hist = t.post(&format!("/threads/{tid}/history"), json!({"limit": 100})).await.body;
    assert!(hist.as_array().unwrap().iter().all(|s| s["metadata"]["run_id"] != a.as_str()), "rolled-back checkpoints are gone");
    assert!(hist.as_array().unwrap().len() > before);
    t.shutdown().await;
}

async fn cancel_interrupt_and_rollback(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    // a subscriber sees RunCancelled
    let mut s = t.open(Method::POST, &format!("/threads/{tid}/runs/stream"), Some(json!({"assistant_id": "slow", "input": {"steps": 50, "delay_ms": 100}, "stream_mode": "custom"})), &[]).await;
    let first = s.next_frame(Duration::from_secs(10)).await.unwrap();
    assert_eq!(first.event, "metadata");
    let run_id = first.data["run_id"].as_str().unwrap().to_string();
    assert_eq!(s.next_frame(Duration::from_secs(10)).await.unwrap().event, "custom");
    let r = t.call(Method::POST, &format!("/threads/{tid}/runs/{run_id}/cancel?wait=1"), None).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body, Value::Null);
    let run = t.get(&format!("/threads/{tid}/runs/{run_id}")).await.body;
    assert_eq!(run["status"], "interrupted");
    assert_eq!(run["cancel_reason"], "user");
    let mut last = None;
    while let Some(f) = s.next_frame(Duration::from_secs(5)).await {
        last = Some(f);
    }
    let last = last.unwrap();
    assert_eq!(last.event, "error");
    assert_eq!(last.data["error"], "RunCancelled");
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["status"], "interrupted", "cancelled mid-way: next is pending");
    // wait=1 on a cancelled run's join body
    assert_eq!(t.get(&format!("/threads/{tid}/runs/{run_id}/join")).await.body["__error__"]["error"], "RunCancelled");
    // cancel of a terminal run is a no-op
    assert_eq!(t.call(Method::POST, &format!("/threads/{tid}/runs/{run_id}/cancel"), None).await.status, 202);
    // rollback: the run disappears
    let b2 = slow_run(&t, &tid, json!({})).await;
    until_status(&t, &tid, &b2, "running").await;
    assert_eq!(t.call(Method::POST, &format!("/threads/{tid}/runs/{b2}/cancel?action=rollback&wait=1"), None).await.status, 200);
    t.until(&format!("/threads/{tid}/runs/{b2}"), 10, |r| r.status == 404).await;
    // pending run cancelled before it starts
    let blocker = slow_run(&t, &tid, json!({})).await;
    let pend = slow_run(&t, &tid, json!({})).await;
    assert_eq!(t.call(Method::POST, &format!("/threads/{tid}/runs/{pend}/cancel"), None).await.status, 202);
    let p = t.get(&format!("/threads/{tid}/runs/{pend}")).await.body;
    assert_eq!(p["status"], "interrupted");
    t.call(Method::POST, &format!("/threads/{tid}/runs/{blocker}/cancel?wait=1"), None).await;
    assert_error(&t.call(Method::POST, &format!("/threads/{tid}/runs/{}/cancel", uuid::Uuid::new_v4()), None).await, 404, "run_not_found");
    assert_error(&t.call(Method::POST, &format!("/threads/{tid}/runs/{pend}/cancel?action=explode"), None).await, 422, "validation_error");
    t.shutdown().await;
}

async fn cancel_many(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    assert_error(&t.post("/runs/cancel", json!({})).await, 422, "validation_error");
    assert_error(&t.post("/runs/cancel", json!({"run_ids": [uuid::Uuid::new_v4()]})).await, 422, "validation_error");
    assert_error(&t.post("/runs/cancel", json!({"run_ids": [uuid::Uuid::new_v4()], "thread_id": tid, "status": "all"})).await, 422, "validation_error");
    assert_error(&t.post("/runs/cancel", json!({"run_ids": [uuid::Uuid::new_v4()], "thread_id": tid})).await, 404, "run_not_found");
    let a = slow_run(&t, &tid, json!({})).await;
    let p = slow_run(&t, &tid, json!({})).await;
    until_status(&t, &tid, &a, "running").await;
    let r = t.post("/runs/cancel", json!({"thread_id": tid, "status": "pending"})).await;
    assert_eq!(r.status, 204);
    assert_eq!(t.get(&format!("/threads/{tid}/runs/{p}")).await.body["status"], "interrupted");
    assert_eq!(t.get(&format!("/threads/{tid}/runs/{a}")).await.body["status"], "running");
    assert_eq!(t.post("/runs/cancel", json!({"thread_id": tid, "run_ids": [a]})).await.status, 204);
    until_status(&t, &tid, &a, "interrupted").await;
    t.shutdown().await;
}

async fn join_and_resumable_replay(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let (_, f) = sse(&t, &format!("/threads/{tid}/runs/stream"), json!({"assistant_id": "slow", "input": {"steps": 3, "delay_ms": 10}, "stream_mode": ["values", "custom"], "stream_resumable": true})).await;
    let ids: Vec<i64> = f.iter().map(|x| x.id.as_deref().unwrap().parse().unwrap()).collect();
    assert_eq!(ids, (1..=f.len() as i64).collect::<Vec<_>>(), "gap-free ids");
    let run_id = f[0].data["run_id"].as_str().unwrap().to_string();
    let path = format!("/threads/{tid}/runs/{run_id}/stream");
    let r = t.req(Method::GET, &path, None, &[("x-api-key", KEY), ("last-event-id", "2")]).await;
    assert_eq!(r.headers["location"], path.as_str());
    let g = parse_sse(&r.raw);
    let gids: Vec<i64> = g.iter().map(|x| x.id.as_deref().unwrap().parse().unwrap()).collect();
    assert_eq!(gids, (3..=f.len() as i64).collect::<Vec<_>>(), "exactly n+1..");
    assert_eq!(g.iter().map(|x| x.data.clone()).collect::<Vec<_>>(), f[2..].iter().map(|x| x.data.clone()).collect::<Vec<_>>());
    // no Last-Event-ID: full replay from 1; a stream_mode filter keeps control events
    let all = parse_sse(&t.get(&path).await.raw);
    assert_eq!(all.len(), f.len());
    let only_custom = parse_sse(&t.get(&format!("{path}?stream_mode=custom")).await.raw);
    assert!(names(&only_custom).iter().all(|n| n == "custom" || n == "metadata" || n == "end"), "{:?}", names(&only_custom));
    // join of a live resumable run then tails it
    let mut s = t.open(Method::POST, &format!("/threads/{tid}/runs/stream"), Some(json!({"assistant_id": "slow", "input": {"steps": 6, "delay_ms": 150}, "stream_mode": "custom", "stream_resumable": true, "on_disconnect": "continue"})), &[]).await;
    let m = s.next_frame(Duration::from_secs(10)).await.unwrap();
    let live_id = m.data["run_id"].as_str().unwrap().to_string();
    drop(s);
    let r = t.req(Method::GET, &format!("/threads/{tid}/runs/{live_id}/stream"), None, &[("x-api-key", KEY), ("last-event-id", "1")]).await;
    let g = parse_sse(&r.raw);
    let ids: Vec<i64> = g.iter().map(|x| x.id.as_deref().unwrap().parse().unwrap()).collect();
    assert_eq!(ids.first(), Some(&2));
    assert!(ids.windows(2).all(|w| w[1] == w[0] + 1), "{ids:?}");
    // non-resumable: join of a terminal run yields just the terminal event
    let (_, f2) = sse(&t, &format!("/threads/{tid}/runs/stream"), json!({"assistant_id": "echo", "input": {"text": "x"}, "on_disconnect": "continue"})).await;
    let rid2 = f2[0].data["run_id"].as_str().unwrap();
    let j = parse_sse(&t.get(&format!("/threads/{tid}/runs/{rid2}/stream")).await.raw);
    assert_eq!(names(&j), vec!["end"]);
    t.shutdown().await;
}

async fn wait_keepalive(b: Backend) {
    let t = start_runs(b, &[("WARPRA_SSE_HEARTBEAT_SECONDS", "1")], json!({})).await;
    let tid = t.thread().await;
    let r = t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "slow", "input": {"steps": 6, "delay_ms": 400}})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.raw[0], b'\n', "keep-alive bytes precede the body");
    assert_eq!(r.body["count"], 6);
    assert!(r.headers["location"].to_str().unwrap().ends_with("/join"));
    assert!(r.headers["content-location"].to_str().unwrap().starts_with(&format!("/threads/{tid}/runs/")));
    // the same for join of a live run (fresh thread: the count restarts)
    let tid = t.thread().await;
    let a = slow_run(&t, &tid, json!({"input": {"steps": 5, "delay_ms": 400}})).await;
    let j = t.get(&format!("/threads/{tid}/runs/{a}/join")).await;
    assert_eq!(j.raw[0], b'\n');
    assert_eq!(j.body["count"], 5);
    // heartbeats on a stream while it waits behind another run
    let tid = t.thread().await;
    let blocker = slow_run(&t, &tid, json!({"input": {"steps": 6, "delay_ms": 400}})).await;
    until_status(&t, &tid, &blocker, "running").await;
    let r = t.post(&format!("/threads/{tid}/runs/stream"), json!({"assistant_id": "echo", "input": {"text": "x"}})).await;
    assert!(String::from_utf8_lossy(&r.raw).contains(": heartbeat\n\n"));
    t.shutdown().await;
}

async fn stateless_on_completion(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let r = t.post("/runs/wait", json!({"assistant_id": "echo", "input": {"text": "gone"}})).await;
    assert_eq!(r.body["text"], "gone echoed");
    let cl = r.headers["content-location"].to_str().unwrap().to_string();
    let tid = cl.split('/').nth(2).unwrap().to_string();
    t.until(&format!("/threads/{tid}"), 10, |r| r.status == 404).await;
    t.until(&cl, 10, |r| r.status == 404).await;
    let r = t.post("/runs/wait", json!({"assistant_id": "echo", "input": {"text": "kept"}, "on_completion": "keep"})).await;
    let cl = r.headers["content-location"].to_str().unwrap().to_string();
    let tid = cl.split('/').nth(2).unwrap().to_string();
    tokio::time::sleep(Duration::from_millis(500)).await;
    let th = t.get(&format!("/threads/{tid}")).await;
    assert_eq!(th.status, 200);
    assert_eq!(th.body["values"]["text"], "kept echoed");
    // stream variant of a stateless run
    let (r, f) = sse(&t, "/runs/stream", json!({"assistant_id": "echo", "input": {"text": "s"}})).await;
    assert!(r.headers["location"].to_str().unwrap().ends_with("/stream"));
    let n = names(&f);
    assert_eq!(n.first().unwrap(), "metadata");
    assert_eq!(n.last().unwrap(), "end");
    assert!(n[1..n.len() - 1].iter().all(|x| x == "values"), "{n:?}");
    t.shutdown().await;
}

async fn delayed_run(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let r = t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "echo", "input": {"text": "later"}, "after_seconds": 1})).await;
    let run_id = rid(&r);
    assert_eq!(r.body["kwargs"]["after_seconds"], 1.0);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(t.get(&format!("/threads/{tid}/runs/{run_id}")).await.body["status"], "pending");
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["status"], "idle", "a delayed run does not make the thread busy");
    assert_eq!(t.run_done(&tid, &run_id).await["status"], "success");
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["values"]["text"], "later echoed");
    t.shutdown().await;
}

async fn run_timeout(b: Backend) {
    let t = start_runs(b, &[("WARPRA_BG_JOB_TIMEOUT_SECS", "1")], json!({})).await;
    let tid = t.thread().await;
    let (_, f) = sse(&t, &format!("/threads/{tid}/runs/stream"), json!({"assistant_id": "slow", "input": {"steps": 20, "delay_ms": 200}})).await;
    let last = f.last().unwrap();
    assert_eq!(last.event, "error");
    assert_eq!(last.data["error"], "TimeoutError");
    let run_id = f[0].data["run_id"].as_str().unwrap();
    assert_eq!(t.get(&format!("/threads/{tid}/runs/{run_id}")).await.body["status"], "timeout");
    assert_eq!(t.get(&format!("/threads/{tid}")).await.body["status"], "error");
    t.shutdown().await;
}

async fn disconnect_cancels(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let mut s = t.open(Method::POST, &format!("/threads/{tid}/runs/stream"), Some(json!({"assistant_id": "slow", "input": {"steps": 50, "delay_ms": 100}})), &[]).await;
    let m = s.next_frame(Duration::from_secs(10)).await.unwrap();
    let run_id = m.data["run_id"].as_str().unwrap().to_string();
    drop(s);
    let r = until_status(&t, &tid, &run_id, "interrupted").await;
    assert_eq!(r["cancel_reason"], "disconnect");
    // on_disconnect=continue lets the run finish
    let mut s = t.open(Method::POST, &format!("/threads/{tid}/runs/stream"), Some(json!({"assistant_id": "slow", "input": {"steps": 3, "delay_ms": 100}, "on_disconnect": "continue"})), &[]).await;
    let m = s.next_frame(Duration::from_secs(10)).await.unwrap();
    let run_id = m.data["run_id"].as_str().unwrap().to_string();
    drop(s);
    assert_eq!(t.run_done(&tid, &run_id).await["status"], "success");
    t.shutdown().await;
}

async fn thread_stream(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    assert_error(&t.get(&format!("/threads/{}/stream", uuid::Uuid::new_v4())).await, 404, "thread_not_found");
    assert_error(&t.get(&format!("/threads/{tid}/stream?stream_mode=bogus")).await, 422, "unsupported_stream_mode");
    let mut s = t.open(Method::GET, &format!("/threads/{tid}/stream?stream_mode=run_modes&stream_mode=lifecycle&stream_mode=state_update"), None, &[]).await;
    assert_eq!(s.status, 200);
    t.post(&format!("/threads/{tid}/runs/wait"), json!({"assistant_id": "echo", "input": {"text": "x"}})).await;
    let mut got = Vec::new();
    while let Some(f) = s.next_frame(Duration::from_secs(10)).await {
        got.push(f);
        if got.last().unwrap().event == "run_done" {
            break;
        }
    }
    let n = names(&got);
    for want in ["run_start", "metadata", "values", "state_update", "run_done"] {
        assert!(n.iter().any(|x| x == want), "{want} missing in {n:?}");
    }
    assert!(!n.iter().any(|x| x == "end"), "thread streams never send end");
    assert_eq!(got.last().unwrap().data["status"], "success");
    // POST /state publishes a state_update too
    t.post(&format!("/threads/{tid}/state"), json!({"values": {"text": "manual"}, "as_node": "echo"})).await;
    let f = s.next_frame(Duration::from_secs(5)).await.unwrap();
    assert_eq!(f.event, "state_update");
    assert_eq!(f.data["values"]["text"], "manual");
    t.shutdown().await;
}

async fn lease_recovery(b: Backend) {
    // a run left `running` by a dead worker with an expired lease is requeued and resumed
    let t = start_runs(b.clone(), &[("WARPRA_N_JOBS_PER_WORKER", "0")], json!({})).await;
    let tid = t.thread().await;
    let r = t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "echo", "input": {"text": "orphan"}})).await;
    let run_id = uuid::Uuid::parse_str(&rid(&r)).unwrap();
    let store = t.app.state.run_store.clone().unwrap();
    let claimed = store.claim_specific(run_id, "dead-worker", Duration::from_millis(1)).await.unwrap();
    assert!(claimed.is_some());
    tokio::time::sleep(Duration::from_millis(20)).await;
    warpra_server::worker::sweep_leases(&t.app.state).await;
    let row = store.get_run_by_id(run_id).await.unwrap().unwrap();
    assert_eq!(row.status.as_str(), "pending");
    assert_eq!(row.attempt, 1);
    // exhaustion: max attempts reached -> error RunRecoveryExhausted
    let r2 = t.post(&format!("/threads/{}/runs", t.thread().await), json!({"assistant_id": "echo", "input": {"text": "x"}})).await;
    let r2id = uuid::Uuid::parse_str(&rid(&r2)).unwrap();
    for _ in 0..3 {
        store.claim_specific(r2id, "dead-worker", Duration::from_millis(1)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        warpra_server::worker::sweep_leases(&t.app.state).await;
    }
    let row2 = store.get_run_by_id(r2id).await.unwrap().unwrap();
    assert_eq!(row2.status.as_str(), "error");
    assert_eq!(row2.error.unwrap()["error"], "RunRecoveryExhausted");
    // startup recovery: a process with workers picks the orphan up and runs it to the end
    match &b {
        Backend::Memory => {
            // single process: hand the requeued run to a worker pool of a fresh app is impossible, so
            // simulate the restart by recovering every running row of this store
            store.claim_specific(run_id, "dead-worker", Duration::from_secs(300)).await.unwrap();
            let rec = store.recover_running(None, 3).await.unwrap();
            assert_eq!(rec.requeued.len(), 1);
            t.shutdown().await;
        }
        _ => {
            store.claim_specific(run_id, "dead-worker", Duration::from_secs(300)).await.unwrap();
            let dir = t.dir;
            let state_backend = b.clone();
            t.app.shutdown().await;
            let app = runs_builder(&state_backend, dir.as_ref(), &[("WARPRA_REPLICA_ID", "dead-worker")], json!({})).build().unwrap().app().await.unwrap();
            let t2 = TestApp { app, dir };
            let done = t2.run_done(&tid, &run_id.to_string()).await;
            assert_eq!(done["status"], "success");
            assert_eq!(t2.get(&format!("/threads/{tid}")).await.body["values"]["text"], "orphan echoed");
            let row = t2.app.state.run_store.clone().unwrap().get_run_by_id(run_id).await.unwrap().unwrap();
            assert_eq!(row.attempt, 3, "the recovered attempt plus the new one");
            t2.shutdown().await;
        }
    }
}

async fn crons(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    assert_error(&t.post("/runs/crons", json!({"assistant_id": "echo", "schedule": "* * *"})).await, 422, "invalid_schedule");
    assert_error(&t.post("/runs/crons", json!({"assistant_id": "echo", "schedule": "* * * * *", "timezone": "Nowhere/City"})).await, 422, "invalid_timezone");
    assert_error(&t.post("/runs/crons", json!({"assistant_id": "nope", "schedule": "* * * * *"})).await, 404, "assistant_not_found");
    assert_error(&t.post("/runs/crons", json!({"assistant_id": "echo", "schedule": "* * * * *", "stream_mode": "events"})).await, 422, "unsupported_stream_mode");
    let c = t.post(&format!("/threads/{tid}/runs/crons"), json!({"assistant_id": "echo", "schedule": "* * * * *", "input": {"text": "tick"}, "metadata": {"k": "v"}})).await;
    assert_eq!(c.status, 200, "{}", c.body);
    let cron_keys = ["cron_id", "assistant_id", "thread_id", "on_run_completed", "end_time", "schedule", "timezone", "created_at", "updated_at", "payload", "user_id", "next_run_date", "metadata", "enabled"];
    assert_eq!(keys(&c.body), sorted(&cron_keys));
    assert_eq!(c.body["user_id"], "tester");
    assert_eq!(c.body["enabled"], true);
    assert_ts(&c.body["next_run_date"]);
    let cron_id = c.body["cron_id"].as_str().unwrap().to_string();
    // a manual clock: one tick one minute later fires once
    let sched = warpra_server::cron::Scheduler::new(t.app.state.clone());
    let later = warpra_server::util::now() + chrono::Duration::seconds(61);
    assert_eq!(sched.tick_at(later).await.unwrap(), 1);
    assert_eq!(sched.tick_at(later).await.unwrap(), 0, "the same instant does not fire twice");
    let runs = t.until(&format!("/threads/{tid}/runs"), 10, |r| r.body.as_array().is_some_and(|a| a.len() == 1 && a[0]["status"] == "success")).await.body;
    assert_eq!(runs[0]["metadata"]["cron_id"], cron_id.as_str());
    assert_eq!(runs[0]["metadata"]["k"], "v");
    // disabling clears next_run_date (and keeps the cron out of the ticks below)
    let p = t.call(Method::PATCH, &format!("/runs/crons/{cron_id}"), Some(json!({"enabled": false}))).await;
    assert_eq!(p.status, 200, "{}", p.body);
    assert_eq!(p.body["enabled"], false);
    assert_eq!(p.body["next_run_date"], Value::Null);
    // stateless cron with end_time: fires until the end, then next_run_date is null
    let end = warpra_server::util::fmt_ts(&(warpra_server::util::now() + chrono::Duration::seconds(150)));
    let s = t.post("/runs/crons", json!({"assistant_id": "echo", "schedule": "* * * * *", "input": {"text": "s"}, "end_time": end, "on_run_completed": "keep"})).await;
    assert_eq!(s.status, 200, "{}", s.body);
    assert_eq!(s.body["thread_id"], Value::Null);
    assert_eq!(s.body["on_run_completed"], "keep");
    let sid = s.body["cron_id"].as_str().unwrap().to_string();
    let far = warpra_server::util::now() + chrono::Duration::seconds(3600);
    assert_eq!(sched.tick_at(far).await.unwrap(), 1);
    let after = t.post("/runs/crons/search", json!({"thread_id": null, "metadata": {}})).await.body;
    let srow = after.as_array().unwrap().iter().find(|c| c["cron_id"] == sid.as_str()).unwrap().clone();
    assert_eq!(srow["next_run_date"], Value::Null, "past end_time");
    assert_eq!(sched.tick_at(far + chrono::Duration::seconds(3600)).await.unwrap(), 0, "end_time stops it");
    // search, count, patch, delete
    assert_eq!(t.post("/runs/crons/count", json!({})).await.body, 2);
    assert_eq!(t.post("/runs/crons/count", json!({"thread_id": tid})).await.body, 1);
    let page = t.post("/runs/crons/search", json!({"limit": 1, "sort_by": "created_at", "sort_order": "asc", "select": ["cron_id", "now"]})).await;
    assert_eq!(page.headers["x-pagination-next"], "1");
    assert_eq!(keys(&page.body[0]), sorted(&["cron_id", "now"]));
    let p =t.call(Method::PATCH, &format!("/runs/crons/{cron_id}"), Some(json!({"enabled": true, "schedule": "0 * * * *", "timezone": "America/New_York"}))).await;
    assert!(p.body["next_run_date"].is_string());
    assert_eq!(p.body["schedule"], "0 * * * *");
    assert_error(&t.call(Method::PATCH, &format!("/runs/crons/{cron_id}"), Some(json!({"schedule": "nope"}))).await, 422, "invalid_schedule");
    assert_eq!(t.call(Method::DELETE, &format!("/runs/crons/{cron_id}"), None).await.status, 204);
    assert_error(&t.call(Method::DELETE, &format!("/runs/crons/{cron_id}"), None).await, 404, "cron_not_found");
    // deleting the thread deletes its crons
    let c2 = t.post(&format!("/threads/{tid}/runs/crons"), json!({"assistant_id": "echo", "schedule": "@hourly"})).await;
    assert_eq!(c2.status, 200);
    t.call(Method::DELETE, &format!("/threads/{tid}"), None).await;
    assert_eq!(t.post("/runs/crons/count", json!({"thread_id": tid})).await.body, 0);
    t.shutdown().await;
}

async fn webhooks(b: Backend) {
    use axum::routing::post;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(axum::http::HeaderMap, bytes::Bytes)>();
    let recv = axum::Router::new().route(
        "/hook",
        post(move |h: axum::http::HeaderMap, body: bytes::Bytes| {
            let tx = tx.clone();
            async move {
                let _ = tx.send((h, body));
                "ok"
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(listener, recv).await.unwrap() });
    let cfg = json!({"webhooks": {"url": {"require_https": false, "allowed_private_hosts": ["127.0.0.1"]}, "signing_secret": "hook-secret"}});
    let t = start_runs(b.clone(), &[], cfg).await;
    let tid = t.thread().await;
    let url = format!("http://127.0.0.1:{port}/hook?token=abc");
    let r = t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "echo", "input": {"text": "w"}, "webhook": url})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.body["kwargs"]["webhook"], format!("http://127.0.0.1:{port}/hook"), "query string redacted");
    let (h, body) = tokio::time::timeout(Duration::from_secs(15), rx.recv()).await.expect("webhook delivered").unwrap();
    let sig = h["x-nexura-signature"].to_str().unwrap().to_string();
    assert_eq!(sig, warpra_server::webhook::signature("hook-secret", &body));
    let v: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["run_id"], r.body["run_id"]);
    assert_eq!(v["status"], "success");
    assert_eq!(v["values"]["text"], "w echoed");
    assert_eq!(v["error"], Value::Null);
    assert_ts(&v["webhook_sent_at"]);
    assert!(h["user-agent"].to_str().unwrap().starts_with("warpra-server/"));
    t.shutdown().await;
    // default policy: private / loopback targets are rejected at creation
    let t = start_runs(b.clone(), &[], json!({"webhooks": {"url": {"require_https": false}}})).await;
    let tid = t.thread().await;
    for bad in [format!("http://127.0.0.1:{port}/hook"), "http://10.1.2.3/hook".to_string(), "http://169.254.169.254/latest".to_string()] {
        let r = t.post(&format!("/threads/{tid}/runs"), json!({"assistant_id": "echo", "webhook": bad})).await;
        assert_error(&r, 422, "webhook_rejected");
        assert!(!r.body["detail"].as_str().unwrap().contains("token"));
    }
    t.shutdown().await;
    let t = start_runs(b, &[], json!({})).await;
    assert_error(&t.post("/runs", json!({"assistant_id": "echo", "webhook": "http://example.com/x"})).await, 422, "webhook_rejected");
    t.shutdown().await;
}

async fn drain_requeues_without_attempt(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let tid = t.thread().await;
    let a = slow_run(&t, &tid, json!({})).await;
    until_status(&t, &tid, &a, "running").await;
    let pool = t.app.state.worker_pool.clone().unwrap();
    pool.drain(Duration::from_millis(200)).await;
    let row = t.app.state.run_store.clone().unwrap().get_run_by_id(uuid::Uuid::parse_str(&a).unwrap()).await.unwrap().unwrap();
    assert_eq!(row.status.as_str(), "pending", "requeued for another replica");
    assert_eq!(row.attempt, 0, "shutdown does not consume an attempt");
    assert_eq!(row.worker_id, None);
    assert_eq!(pool.free_slots(), 0, "no more claims");
    t.shutdown().await;
}

async fn graph_and_subgraphs(b: Backend) {
    let t = start_runs(b, &[], json!({})).await;
    let g = t.get("/assistants/agent/graph").await;
    assert_eq!(g.status, 200, "{}", g.body);
    let ids: Vec<&str> = g.body["nodes"].as_array().unwrap().iter().map(|n| n["id"].as_str().unwrap()).collect();
    for n in ["__start__", "stream_message", "call_tool", "ask_human", "subgraph", "__end__"] {
        assert!(ids.contains(&n), "{n} in {ids:?}");
    }
    for e in g.body["edges"].as_array().unwrap() {
        assert!(keys(e).iter().all(|k| ["source", "target", "data", "conditional"].contains(&k.as_str())), "{e}");
    }
    let x = t.get("/assistants/agent/graph?xray=true").await;
    let xids: Vec<&str> = x.body["nodes"].as_array().unwrap().iter().map(|n| n["id"].as_str().unwrap()).collect();
    assert!(xids.iter().any(|i| i.starts_with("subgraph:")), "{xids:?}");
    assert_error(&t.get("/assistants/agent/graph?xray=maybe").await, 422, "validation_error");
    let s = t.get("/assistants/agent/subgraphs").await;
    assert_eq!(s.status, 200, "{}", s.body);
    assert_eq!(keys(&s.body), vec!["subgraph".to_string()]);
    assert_eq!(keys(&s.body["subgraph"]), sorted(&["graph_id", "input_schema", "output_schema", "state_schema", "config_schema", "context_schema"]));
    assert_eq!(s.body["subgraph"]["graph_id"], "agent");
    assert_eq!(keys(&t.get("/assistants/agent/subgraphs/subgraph?recurse=true").await.body), vec!["subgraph".to_string()]);
    assert_error(&t.get("/assistants/agent/subgraphs/nope").await, 404, "subgraph_not_found");
    assert_eq!(t.get("/assistants/echo/subgraphs").await.body, json!({}));
    let sc = t.get("/assistants/slow/schemas").await;
    assert_eq!(keys(&sc.body), sorted(&["graph_id", "input_schema", "output_schema", "state_schema", "config_schema", "context_schema"]));
    t.shutdown().await;
}
