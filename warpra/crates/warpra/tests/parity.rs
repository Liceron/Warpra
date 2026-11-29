//! Parity with newer Python LangGraph engine features: `tools` stream mode names, `TimeoutPolicy`,
//! error-handler nodes, runtime context, durability modes, strict resume and subgraph replay state.
//! Scenarios follow `libs/langgraph/tests/{test_retry,test_pregel_async,test_strict_resume,test_runtime}.py`.
mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::*;
use futures::StreamExt;
use warpra::*;
use serde_json::{json, Value};

type R = Result<(), Box<dyn std::error::Error>>;

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

async fn collect(app: &Pregel, input: impl Into<GraphInput>, cfg: RunConfig, modes: &[StreamMode], opts: StreamOpts) -> Vec<StreamEvent> {
    let mut s = app.stream(input, cfg, modes, opts);
    let mut out = Vec::new();
    while let Some(e) = s.next().await {
        match e {
            Ok(e) => out.push(e),
            Err(_) => break,
        }
    }
    out
}

fn sleeper(d: Duration, v: Value) -> impl Node + 'static {
    node_fn(move |_i: Value, _c: NodeCtx| {
        let v = v.clone();
        async move {
            tokio::time::sleep(d).await;
            Ok::<Value, NodeError>(v)
        }
    })
}

/// The `NodeTimeoutError` behind a failed run.
fn timeout_of(e: &GraphError) -> &NodeTimeoutError {
    match e {
        GraphError::Node { source, .. } => match &**source {
            NodeError::Timeout(t) => t,
            other => panic!("expected a timeout, got {other:?}"),
        },
        other => panic!("expected a node failure, got {other:?}"),
    }
}

// ---------------------------------------------------------------- stream mode / durability names

#[test]
fn every_python_stream_mode_name_round_trips() {
    let py = ["values", "updates", "checkpoints", "tasks", "debug", "messages", "custom", "tools"];
    assert_eq!(StreamMode::ALL.len(), py.len());
    for (m, name) in StreamMode::ALL.iter().zip(py) {
        assert_eq!(m.as_str(), name);
        assert_eq!(m.to_string(), name);
        assert_eq!(name.parse::<StreamMode>().unwrap(), *m);
        assert_eq!(serde_json::to_value(m).unwrap(), json!(name));
        assert_eq!(serde_json::from_value::<StreamMode>(json!(name)).unwrap(), *m);
    }
    assert!("event".parse::<StreamMode>().unwrap_err().contains("unknown stream mode"));
    assert!(serde_json::from_value::<StreamMode>(json!("Values")).is_err());
    let list: Vec<StreamMode> = serde_json::from_value(json!(["values", "tools", "custom"])).unwrap();
    assert_eq!(list, [StreamMode::Values, StreamMode::Tools, StreamMode::Custom]);
}

#[test]
fn durability_names_match_python() {
    for (d, name) in [(Durability::Sync, "sync"), (Durability::Async, "async"), (Durability::Exit, "exit")] {
        assert_eq!(d.as_str(), name);
        assert_eq!(name.parse::<Durability>().unwrap(), d);
        assert_eq!(serde_json::to_value(d).unwrap(), json!(name));
        assert_eq!(serde_json::from_value::<Durability>(json!(name)).unwrap(), d);
    }
    assert!("later".parse::<Durability>().is_err());
    assert_eq!(Durability::default(), Durability::Async, "Python defaults to \"async\"");
}

#[tokio::test]
async fn tools_stream_events_are_emitted_with_python_shapes_and_namespaces() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node_fn("n", |_i: Value, ctx: NodeCtx| async move {
        ctx.stream_tool_event(ToolEvent::started("c1", "search", Some(json!({"q": "rust"}))));
        ctx.stream_tool_event(ToolEvent::output_delta("c1", json!("par")));
        ctx.stream_tool_event(ToolEvent::finished("c1", json!("done")));
        ctx.stream_tool_event(ToolEvent::error("c2", "boom"));
        Ok::<Value, NodeError>(json!({"x": 1}))
    })?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new())?;
    let ev = collect(&app, json!({}), RunConfig::new(), &[StreamMode::Tools], StreamOpts::default()).await;
    let datas: Vec<Value> = ev.iter().map(|e| e.data()).collect();
    assert_eq!(
        datas,
        [
            json!({"event": "tool-started", "tool_call_id": "c1", "tool_name": "search", "input": {"q": "rust"}}),
            json!({"event": "tool-output-delta", "tool_call_id": "c1", "delta": "par"}),
            json!({"event": "tool-finished", "tool_call_id": "c1", "output": "done"}),
            json!({"event": "tool-error", "tool_call_id": "c2", "message": "boom"}),
        ]
    );
    assert!(ev.iter().all(|e| e.mode() == StreamMode::Tools && e.ns().is_empty()));
    // without the mode the writes are dropped
    let ev = collect(&app, json!({}), RunConfig::new(), &[StreamMode::Updates], StreamOpts::default()).await;
    assert_eq!(ev.len(), 1);
    // `tool-started` without input omits the key
    assert!(ToolEvent::started("c", "t", None).get("input").is_none());
    Ok(())
}

#[tokio::test]
async fn tools_events_of_subgraphs_need_the_subgraphs_option() -> R {
    let mut sg = StateGraph::new().last_value("x");
    sg.add_node_fn("inner", |_i: Value, ctx: NodeCtx| async move {
        ctx.stream_tool_event(ToolEvent::started("c1", "t", None));
        Ok::<Value, NodeError>(json!({"x": 1}))
    })?;
    sg.add_edge(START, "inner")?;
    let sub = sg.compile(CompileOpts::new())?;
    let mut g = StateGraph::new().last_value("x");
    g.add_node("sub", sub)?;
    g.add_edge(START, "sub")?;
    let app = g.compile(CompileOpts::new())?;
    assert!(collect(&app, json!({}), RunConfig::new(), &[StreamMode::Tools], StreamOpts::default()).await.is_empty());
    let ev = collect(&app, json!({}), RunConfig::new(), &[StreamMode::Tools], StreamOpts { subgraphs: true, ..Default::default() }).await;
    assert_eq!(ev.len(), 1);
    assert!(ev[0].ns()[0].starts_with("sub:"));
    Ok(())
}

// ---------------------------------------------------------------------------------- TimeoutPolicy

#[test]
fn timeout_policy_coercion_matches_python() {
    // a bare duration is a hard run timeout
    let p: TimeoutPolicy = ms(250).into();
    assert_eq!(p, TimeoutPolicy { run_timeout: Some(0.25), idle_timeout: None, refresh_on: RefreshOn::Auto });
    assert_eq!(p.coerce().unwrap(), Some(p));
    let idle = TimeoutPolicy::default().with_idle_timeout(Duration::from_millis(1500));
    assert_eq!(idle.coerce().unwrap(), Some(idle));
    // neither timeout set normalises to None
    assert_eq!(TimeoutPolicy::default().coerce().unwrap(), None);
    // validation: "run_timeout must be greater than 0"
    let e = TimeoutPolicy::from(0.0).coerce().unwrap_err();
    assert!(e.to_string().contains("run_timeout must be greater than 0"), "{e}");
    let e = TimeoutPolicy { idle_timeout: Some(-1.0), ..Default::default() }.coerce().unwrap_err();
    assert!(e.to_string().contains("idle_timeout must be greater than 0"), "{e}");
    assert!(TimeoutPolicy::from(f64::NAN).coerce().is_err());
    // serde: refresh_on strings are Python's
    let both = TimeoutPolicy { run_timeout: Some(1.0), idle_timeout: Some(2.0), refresh_on: RefreshOn::Heartbeat };
    let v = serde_json::to_value(both).unwrap();
    assert_eq!(v, json!({"run_timeout": 1.0, "idle_timeout": 2.0, "refresh_on": "heartbeat"}));
    assert_eq!(serde_json::from_value::<TimeoutPolicy>(v).unwrap(), both);
    assert_eq!(serde_json::from_value::<TimeoutPolicy>(json!({"idle_timeout": 3.0})).unwrap().refresh_on, RefreshOn::Auto);
}

#[test]
fn send_timeout_round_trips_and_defaults_to_none() {
    let packet = SendPacket::new("worker", json!({"x": 1})).with_timeout(TimeoutPolicy { run_timeout: Some(1.0), idle_timeout: Some(2.0), ..Default::default() });
    assert_eq!(SendPacket::from_value(&packet.to_value()).unwrap(), packet);
    let plain = SendPacket::new("worker", json!({"x": 1}));
    assert_eq!(plain.to_value(), json!({"node": "worker", "arg": {"x": 1}}));
    assert_eq!(SendPacket::from_value(&plain.to_value()).unwrap(), plain);
    assert_eq!(SendPacket::new("n", Value::Null).with_timeout(ms(250)).timeout, Some(TimeoutPolicy::from(0.25)));
}

#[tokio::test]
async fn invalid_node_timeout_is_rejected_eagerly() {
    let mut g = StateGraph::new().last_value("x");
    let e = g.add_node_with("a", constant(json!({})), NodeOpts::new().timeout(0.0)).err().expect("rejected");
    assert!(e.to_string().contains("run_timeout must be greater than 0"));
    assert!(g.set_default_timeout(TimeoutPolicy::from(-3.0)).is_err());
    assert!(Entrypoint::new("e", |i: Value, _c: NodeCtx| async move { Ok::<Value, NodeError>(i) }).timeout(0.0).is_err());
    assert!(TaskDef::new("t", |a: Value, _c: NodeCtx| async move { Ok::<Value, NodeError>(a) }).timeout(0.0).is_err());
}

#[tokio::test]
async fn run_timeout_fails_the_node_with_node_timeout_error() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with("slow", sleeper(Duration::from_secs(30), json!({"x": 1})), NodeOpts::new().timeout(ms(80)))?;
    g.add_edge(START, "slow")?;
    let app = g.compile(CompileOpts::new())?;
    let e = app.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    let t = timeout_of(&e);
    assert_eq!((t.node.as_str(), t.kind, t.run_timeout, t.idle_timeout, t.timeout), ("slow", TimeoutKind::Run, Some(0.08), None, 0.08));
    assert!(t.elapsed >= 0.08 && t.elapsed < 10.0);
    assert!(t.to_string().starts_with("Node 'slow' exceeded its run timeout of 0.080s (elapsed: "), "{t}");
    assert_eq!(NodeError::Timeout(t.clone()).kind(), ErrorKind::Timeout);
    Ok(())
}

#[tokio::test]
async fn idle_timeout_fires_without_progress_and_reports_both_configured_timeouts() -> R {
    let policy = TimeoutPolicy::default().with_idle_timeout(ms(80)).with_run_timeout(Duration::from_secs(60));
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with("quiet", sleeper(Duration::from_secs(30), json!({"x": 1})), NodeOpts::new().timeout(policy))?;
    g.add_edge(START, "quiet")?;
    let e = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    let t = timeout_of(&e);
    // `timeout` is the one that fired; both configured values are reported
    assert_eq!((t.kind, t.timeout, t.idle_timeout, t.run_timeout), (TimeoutKind::Idle, 0.08, Some(0.08), Some(60.0)));
    assert!(t.to_string().contains("exceeded its idle timeout of 0.080s without making progress (elapsed: "), "{t}");

    // when the run timeout is the shorter one it fires instead
    let policy = TimeoutPolicy::default().with_idle_timeout(Duration::from_secs(60)).with_run_timeout(ms(80));
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with("quiet", sleeper(Duration::from_secs(30), json!({"x": 1})), NodeOpts::new().timeout(policy))?;
    g.add_edge(START, "quiet")?;
    let e = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    let t = timeout_of(&e);
    assert_eq!((t.kind, t.timeout, t.idle_timeout, t.run_timeout), (TimeoutKind::Run, 0.08, Some(60.0), Some(0.08)));
    Ok(())
}

#[tokio::test]
async fn a_fast_node_under_a_timeout_succeeds() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with("fast", constant(json!({"x": 1})), NodeOpts::new().timeout(TimeoutPolicy::default().with_idle_timeout(Duration::from_secs(5))))?;
    g.add_edge(START, "fast")?;
    assert_eq!(g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await?.value["x"], 1);
    Ok(())
}

#[tokio::test]
async fn stream_writes_and_heartbeats_refresh_the_idle_timeout_but_never_the_run_timeout() -> R {
    // custom writes (the runtime stream writer) count as progress under refresh_on = auto
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with(
        "busy",
        node_fn(|_i: Value, ctx: NodeCtx| async move {
            for i in 0..15 {
                tokio::time::sleep(ms(100)).await;
                ctx.writer().write(json!({"tick": i}));
            }
            Ok::<Value, NodeError>(json!({"x": 1}))
        }),
        NodeOpts::new().timeout(TimeoutPolicy::default().with_idle_timeout(Duration::from_secs(1))),
    )?;
    g.add_edge(START, "busy")?;
    let app = g.compile(CompileOpts::new())?;
    assert_eq!(app.invoke(json!({}), RunConfig::new()).await?.value["x"], 1);

    // heartbeat() always counts; under refresh_on = heartbeat nothing else does
    let busy = |refresh: RefreshOn, heartbeat: bool| {
        let mut g = StateGraph::new().last_value("x");
        g.add_node_with(
            "busy",
            node_fn(move |_i: Value, ctx: NodeCtx| async move {
                for _ in 0..15 {
                    tokio::time::sleep(ms(100)).await;
                    if heartbeat {
                        ctx.runtime().heartbeat();
                    } else {
                        ctx.writer().write(json!(1));
                    }
                }
                Ok::<Value, NodeError>(json!({"x": 1}))
            }),
            NodeOpts::new().timeout(TimeoutPolicy::default().with_idle_timeout(Duration::from_secs(1)).with_refresh_on(refresh)),
        )
        .unwrap();
        g.add_edge(START, "busy").unwrap();
        g.compile(CompileOpts::new()).unwrap()
    };
    assert_eq!(busy(RefreshOn::Heartbeat, true).invoke(json!({}), RunConfig::new()).await?.value["x"], 1);
    let e = busy(RefreshOn::Heartbeat, false).invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert_eq!(timeout_of(&e).kind, TimeoutKind::Idle);
    // a stream-writer write under refresh_on=heartbeat is not progress, but under auto it is
    assert_eq!(busy(RefreshOn::Auto, false).invoke(json!({}), RunConfig::new()).await?.value["x"], 1);

    // the run timeout is never refreshed by heartbeats
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with(
        "loop",
        node_fn(|_i: Value, ctx: NodeCtx| async move {
            loop {
                ctx.heartbeat();
                tokio::time::sleep(ms(10)).await;
            }
            #[allow(unreachable_code)]
            Ok::<Value, NodeError>(json!({}))
        }),
        NodeOpts::new().timeout(ms(150)),
    )?;
    g.add_edge(START, "loop")?;
    let e = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    let t = timeout_of(&e);
    assert_eq!((t.kind, t.run_timeout, t.idle_timeout), (TimeoutKind::Run, Some(0.15), None));
    Ok(())
}

#[tokio::test]
async fn timeouts_are_retried_by_the_default_retry_policy_and_each_attempt_gets_a_fresh_clock() -> R {
    let calls = counter();
    let c = calls.clone();
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with(
        "flaky",
        node_fn(move |_i: Value, ctx: NodeCtx| {
            let n = c.fetch_add(1, Ordering::SeqCst) + 1;
            async move {
                assert_eq!(ctx.execution_info().node_attempt, n as u32, "attempt numbers are 1-indexed");
                if n < 2 {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                }
                Ok::<Value, NodeError>(json!({"x": n}))
            }
        }),
        NodeOpts::new()
            .timeout(TimeoutPolicy::default().with_idle_timeout(ms(80)))
            .retry(RetryPolicy { initial_interval: 0.0, jitter: false, max_attempts: 3, ..Default::default() }),
    )?;
    g.add_edge(START, "flaky")?;
    let out = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value["x"], 2);
    assert_eq!(count(&calls), 2);

    // a retry policy that does not match a timeout lets it fail on the first attempt
    let calls = counter();
    let c = calls.clone();
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with(
        "slow",
        node_fn(move |_i: Value, _ctx: NodeCtx| {
            c.fetch_add(1, Ordering::SeqCst);
            async move {
                tokio::time::sleep(Duration::from_secs(30)).await;
                Ok::<Value, NodeError>(json!({}))
            }
        }),
        NodeOpts::new()
            .timeout(ms(60))
            .retry(RetryPolicy { initial_interval: 0.0, jitter: false, retry_on: RetryOn::Kinds(vec![ErrorKind::Validation]), ..Default::default() }),
    )?;
    g.add_edge(START, "slow")?;
    assert!(g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.is_err());
    assert_eq!(count(&calls), 1);
    Ok(())
}

#[tokio::test]
async fn send_timeout_overrides_the_target_nodes_timeout() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with("slow", sleeper(Duration::from_secs(30), json!({"x": 1})), NodeOpts::new().timeout(TimeoutPolicy::default().with_idle_timeout(Duration::from_secs(60))))?;
    g.add_conditional_edges(
        START,
        |_s: &Value| SendPacket::new("slow", json!({})).with_timeout(TimeoutPolicy::default().with_idle_timeout(ms(80))),
        None,
    )?;
    let e = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    let t = timeout_of(&e);
    assert_eq!((t.node.as_str(), t.kind, t.idle_timeout), ("slow", TimeoutKind::Idle, Some(0.08)));
    Ok(())
}

#[tokio::test]
async fn a_timed_out_attempt_cannot_write_late() -> R {
    // work spawned by the node keeps running after the timeout, but its writes are dropped
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with(
        "stubborn",
        node_fn(|_i: Value, ctx: NodeCtx| async move {
            let w = ctx.writer();
            tokio::spawn(async move {
                tokio::time::sleep(ms(250)).await;
                w.write(json!("stale"));
            });
            tokio::time::sleep(Duration::from_secs(30)).await;
            Ok::<Value, NodeError>(json!({}))
        }),
        NodeOpts::new().timeout(ms(60)),
    )?;
    g.add_edge(START, "stubborn")?;
    let app = g.compile(CompileOpts::new())?;
    let mut s = app.stream(json!({}), RunConfig::new(), &[StreamMode::Custom], StreamOpts::default());
    let mut custom = 0;
    while let Some(e) = s.next().await {
        if let Ok(StreamEvent::Custom { .. }) = e {
            custom += 1;
        }
    }
    tokio::time::sleep(ms(400)).await;
    assert_eq!(custom, 0, "the closed attempt's writer is dropped");
    Ok(())
}

#[tokio::test]
async fn subgraph_progress_keeps_the_enclosing_node_alive() -> R {
    let mut sg = StateGraph::new().last_value("x");
    sg.add_node_fn("inner", |_i: Value, ctx: NodeCtx| async move {
        for i in 0..15 {
            tokio::time::sleep(ms(100)).await;
            ctx.writer().write(json!(i));
        }
        Ok::<Value, NodeError>(json!({"x": 1}))
    })?;
    sg.add_edge(START, "inner")?;
    let sub = sg.compile(CompileOpts::new())?;
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with("sub", sub, NodeOpts::new().timeout(TimeoutPolicy::default().with_idle_timeout(Duration::from_secs(1))))?;
    g.add_edge(START, "sub")?;
    let app = g.compile(CompileOpts::new())?;
    assert_eq!(app.invoke(json!({}), RunConfig::new()).await?.value["x"], 1);
    Ok(())
}

#[tokio::test]
async fn graph_default_timeout_applies_to_nodes_without_their_own() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.set_default_timeout(ms(80))?;
    g.add_node("slow", sleeper(Duration::from_secs(30), json!({})))?;
    g.add_node_with("patient", sleeper(ms(200), json!({"x": 2})), NodeOpts::new().timeout(Duration::from_secs(30)))?;
    g.add_edge(START, "patient")?.add_edge("patient", "slow")?;
    let e = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert_eq!(timeout_of(&e).node, "slow", "the node-level timeout wins over the default");
    Ok(())
}

#[tokio::test]
async fn task_and_entrypoint_timeouts() -> R {
    let slow = TaskDef::new("slow_task", |a: Value, _c: NodeCtx| async move {
        tokio::time::sleep(Duration::from_secs(30)).await;
        Ok::<Value, NodeError>(a)
    })
    .timeout(TimeoutPolicy::default().with_idle_timeout(ms(80)))?;
    let app = Entrypoint::new("workflow", move |i: Value, ctx: NodeCtx| {
        let slow = slow.clone();
        async move { slow.call(&ctx, i).await }
    })
    .build();
    let e = app.invoke(json!(1), RunConfig::new()).await.unwrap_err();
    let t = timeout_of(&e);
    assert_eq!((t.node.as_str(), t.kind), ("slow_task", TimeoutKind::Idle));

    let app = Entrypoint::new("workflow", |_i: Value, _c: NodeCtx| async move {
        tokio::time::sleep(Duration::from_secs(30)).await;
        Ok::<Value, NodeError>(json!(1))
    })
    .timeout(TimeoutPolicy::default().with_idle_timeout(ms(80)))?
    .build();
    let e = app.invoke(json!(1), RunConfig::new()).await.unwrap_err();
    assert_eq!(timeout_of(&e).node, "workflow");
    Ok(())
}

// -------------------------------------------------------------------------------- error handlers

fn handler_recovering(value: &'static str) -> impl Node + 'static {
    node_fn(move |_i: Value, _c: NodeCtx| async move { Ok::<_, NodeError>(Command::new().update(json!({"x": value})).goto(END)) })
}

fn failing(calls: Arc<AtomicUsize>, msg: &'static str) -> impl Node + 'static {
    node_fn(move |_i: Value, _c: NodeCtx| {
        calls.fetch_add(1, Ordering::SeqCst);
        async move { Err::<Value, NodeError>(NodeError::failed(msg)) }
    })
}

#[tokio::test]
async fn node_error_handler_recovers_the_run_also_with_a_parallel_sibling() -> R {
    for parallel in [false, true] {
        let calls = counter();
        let mut g = StateGraph::new().last_value("x").last_value("sib");
        g.add_node_with("failing", failing(calls.clone(), "boom"), NodeOpts::new().error_handler(handler_recovering("handled")))?;
        g.add_edge(START, "failing")?;
        if parallel {
            g.add_node("sibling", constant(json!({"sib": "ran"})))?;
            g.add_edge(START, "sibling")?;
        }
        let out = g.compile(CompileOpts::new())?.invoke(json!({"x": ""}), RunConfig::new()).await?;
        assert_eq!(out.value["x"], "handled");
        assert_eq!(out.value["sib"], if parallel { json!("ran") } else { Value::Null }, "siblings keep running and commit");
        assert_eq!(count(&calls), 1);
    }
    Ok(())
}

#[tokio::test]
async fn handler_receives_the_failed_node_and_error_after_retries_are_exhausted() -> R {
    let attempts = counter();
    let seen = Arc::new(parking_lot_free::Slot::default());
    let s = seen.clone();
    let mut g = StateGraph::new().last_value("foo");
    g.add_node_with(
        "always_failing",
        failing(attempts.clone(), "Always fails"),
        NodeOpts::new()
            .retry(RetryPolicy { max_attempts: 2, initial_interval: 0.01, jitter: false, retry_on: RetryOn::Always, ..Default::default() })
            .error_handler(node_fn(move |input: Value, ctx: NodeCtx| {
                let s = s.clone();
                async move {
                    let f = ctx.node_error().expect("handlers receive the failure");
                    s.set(format!("{}|{}", f.node, f.error));
                    assert_eq!(input, json!({"foo": ""}), "the handler gets the failed node's input");
                    Ok::<Value, NodeError>(json!({"foo": "handled_async"}))
                }
            })),
    )?;
    g.add_edge(START, "always_failing")?;
    let out = g.compile(CompileOpts::new())?.invoke(json!({"foo": ""}), RunConfig::new()).await?;
    assert_eq!(count(&attempts), 2, "the handler runs only after the retries");
    assert_eq!(out.value["foo"], "handled_async");
    assert_eq!(seen.get(), "always_failing|Always fails");
    Ok(())
}

/// Tiny shared slot (keeps the test crate free of extra dependencies).
mod parking_lot_free {
    use std::sync::Mutex;
    #[derive(Default)]
    pub struct Slot(Mutex<String>);
    impl Slot {
        pub fn set(&self, v: String) {
            *self.0.lock().unwrap() = v;
        }
        pub fn get(&self) -> String {
            self.0.lock().unwrap().clone()
        }
    }
}

#[tokio::test]
async fn handler_routes_with_goto_and_default_handler_applies_only_to_regular_nodes() -> R {
    let mut g = StateGraph::new().last_value("x").last_value("recovered");
    g.set_default_error_handler(node_fn(|_i: Value, ctx: NodeCtx| async move {
        let node = ctx.node_error().map(|f| f.node.clone()).unwrap_or_default();
        Ok::<_, NodeError>(Command::new().update(json!({"x": format!("default:{node}")})).goto("recover"))
    }));
    g.add_node("a", failing(counter(), "a failed"))?;
    g.add_node_with("b", failing(counter(), "b failed"), NodeOpts::new().error_handler(handler_recovering("own")))?;
    g.add_node("recover", constant(json!({"recovered": true})))?;
    g.add_edge(START, "a")?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!((out.value["x"].clone(), out.value["recovered"].clone()), (json!("default:a"), json!(true)));
    // the generated nodes exist under Python's names
    let names = app.node_names();
    assert!(names.contains(&"__default_error_handler__".to_string()) && names.contains(&"__error_handler__b".to_string()), "{names:?}");

    // `b` has its own handler, which wins over the default
    let mut g = StateGraph::new().last_value("x");
    g.set_default_error_handler(handler_recovering("default"));
    g.add_node_with("b", failing(counter(), "b failed"), NodeOpts::new().error_handler(handler_recovering("own")))?;
    g.add_edge(START, "b")?;
    assert_eq!(g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await?.value["x"], "own");
    Ok(())
}

#[tokio::test]
async fn a_failing_handler_fails_the_run_and_is_never_routed_to_the_default_handler() -> R {
    let default_calls = counter();
    let mut g = StateGraph::new().last_value("x");
    g.set_default_error_handler(counting(default_calls.clone(), json!({"x": "default"})));
    g.add_node_with("a", failing(counter(), "a failed"), NodeOpts::new().error_handler(failing(counter(), "handler failed")))?;
    g.add_edge(START, "a")?;
    let e = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    match &e {
        GraphError::Node { node, source, .. } => {
            assert_eq!(node, "__error_handler__a");
            assert!(source.to_string().contains("handler failed"));
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(count(&default_calls), 0, "handlers never catch themselves");
    Ok(())
}

#[tokio::test]
async fn interrupts_are_not_swallowed_by_error_handlers() -> R {
    let handler_calls = counter();
    let mut g = StateGraph::new().last_value("foo");
    g.add_node_with(
        "node_a",
        node_fn(|_i: Value, ctx: NodeCtx| async move {
            let v = ctx.interrupt(json!("need human input"))?;
            Ok::<Value, NodeError>(json!({"foo": format!("a_{v}")}))
        }),
        NodeOpts::new().error_handler(counting(handler_calls.clone(), json!({"foo": "handled"}))),
    )?;
    g.add_node("node_b", constant(json!({})))?;
    g.add_edge(START, "node_a")?.add_edge(START, "node_b")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let out = app.invoke(json!({"foo": ""}), cfg("t")).await?;
    assert_eq!(out.interrupts.len(), 1);
    assert_eq!(count(&handler_calls), 0);
    let done = app.invoke(Command::new().resume("yes"), cfg("t")).await?;
    assert_eq!(done.value["foo"], "a_\"yes\"");
    assert_eq!(count(&handler_calls), 0);
    Ok(())
}

#[tokio::test]
async fn parent_handler_handles_a_failure_inside_a_subgraph() -> R {
    let mut sg = StateGraph::new().last_value("foo");
    sg.add_node("sub_fail_node", failing(counter(), "async subgraph boom"))?;
    sg.add_edge(START, "sub_fail_node")?;
    let sub = sg.compile(CompileOpts::new())?;
    let captured = Arc::new(parking_lot_free::Slot::default());
    let c = captured.clone();
    let mut g = StateGraph::new().last_value("foo");
    g.add_node_with(
        "subgraph_node",
        sub,
        NodeOpts::new().error_handler(node_fn(move |_i: Value, ctx: NodeCtx| {
            let c = c.clone();
            async move {
                let f = ctx.node_error().unwrap();
                c.set(format!("{}|{}", f.node, f.error));
                Ok::<Value, NodeError>(json!({"foo": "handled_async_subgraph"}))
            }
        })),
    )?;
    g.add_edge(START, "subgraph_node")?;
    let out = g.compile(CompileOpts::new())?.invoke(json!({"foo": ""}), RunConfig::new()).await?;
    assert_eq!(out.value["foo"], "handled_async_subgraph");
    let got = captured.get();
    assert!(got.starts_with("subgraph_node|") && got.contains("async subgraph boom"), "{got}");
    Ok(())
}

#[tokio::test]
async fn a_timeout_is_handed_to_the_handler_as_a_node_timeout_error() -> R {
    let kind = Arc::new(parking_lot_free::Slot::default());
    let k = kind.clone();
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with(
        "slow",
        sleeper(Duration::from_secs(30), json!({})),
        NodeOpts::new().timeout(ms(60)).retry(RetryPolicy { max_attempts: 1, ..Default::default() }).error_handler(node_fn(move |_i: Value, ctx: NodeCtx| {
            let k = k.clone();
            async move {
                match &*ctx.node_error().unwrap().error {
                    NodeError::Timeout(t) => k.set(format!("{}:{}", t.node, t.kind.as_str())),
                    other => k.set(format!("other:{other}")),
                }
                Ok::<Value, NodeError>(json!({"x": "recovered"}))
            }
        })),
    )?;
    g.add_edge(START, "slow")?;
    let out = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value["x"], "recovered");
    assert_eq!(kind.get(), "slow:run");
    Ok(())
}

#[tokio::test]
async fn handler_tasks_are_streamed_and_a_resumed_handler_does_not_rerun_the_failed_node() -> R {
    // the handler interrupts; after the resume the failed node is NOT run again (its error and
    // source node were persisted), only the re-created handler task is
    let calls = counter();
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with(
        "flaky",
        failing(calls.clone(), "boom"),
        NodeOpts::new().error_handler(node_fn(|_i: Value, ctx: NodeCtx| async move {
            let answer = ctx.interrupt(json!(format!("recover {}?", ctx.node_error().unwrap().node)))?;
            Ok::<_, NodeError>(Command::new().update(json!({"x": answer})).goto(END))
        })),
    )?;
    g.add_edge(START, "flaky")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let out = app.invoke(json!({}), cfg("t")).await?;
    assert_eq!(out.interrupts[0].value, "recover flaky?");
    assert_eq!(count(&calls), 1);
    // strict resume addresses the handler's interrupt by the id the run reported
    let wrong = app.invoke(Command::new().resume_map(map(&[(UNKNOWN_ID, "x")])), strict_cfg("t")).await.unwrap_err();
    assert_eq!(unknown(&wrong).0, UnknownInterruptReason::NotPending);
    assert_eq!(unknown(&wrong).2, vec![out.interrupts[0].id.clone()], "the handler's interrupt is the pending one");
    let ev = collect(&app, Command::new().resume_map(map(&[(&out.interrupts[0].id, "fixed")])), strict_cfg("t"), &[StreamMode::Tasks, StreamMode::Updates], StreamOpts::default()).await;
    assert_eq!(count(&calls), 1, "the failed node must not re-run on resume");
    let names: Vec<String> = ev.iter().filter(|e| e.mode() == StreamMode::Tasks).filter_map(|e| e.data()["name"].as_str().map(String::from)).collect();
    assert!(names.contains(&"__error_handler__flaky".to_string()), "{names:?}");
    assert!(!names.contains(&"flaky".to_string()), "{names:?}");
    let st = app.get_state(&cfg("t"), false).await?;
    assert_eq!(st.values["x"], "fixed");
    assert!(st.next.is_empty());
    Ok(())
}

#[tokio::test]
async fn error_handler_name_collisions_are_rejected() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node("__error_handler__a", constant(json!({})))?;
    let e = g.add_node_with("a", constant(json!({})), NodeOpts::new().error_handler(constant(json!({})))).err().expect("collision");
    assert!(e.to_string().contains("Auto-generated error handler node `__error_handler__a` already exists."));
    let mut g = StateGraph::new().last_value("x");
    g.add_node("__default_error_handler__", constant(json!({})))?;
    g.add_node("a", constant(json!({})))?;
    g.add_edge(START, "a")?;
    g.set_default_error_handler(constant(json!({})));
    let e = g.compile(CompileOpts::new()).err().expect("collision");
    assert!(e.to_string().contains("`__default_error_handler__` already exists"));
    Ok(())
}

// ------------------------------------------------------------------------------ runtime context

#[tokio::test]
async fn context_is_available_to_nodes_subgraphs_and_get_runtime() -> R {
    let mut sg = StateGraph::new().last_value("who").last_value("sub_who");
    sg.add_node_fn("inner", |_i: Value, ctx: NodeCtx| async move {
        Ok::<Value, NodeError>(json!({"sub_who": ctx.runtime().context_get("user_id").cloned().unwrap_or(Value::Null)}))
    })?;
    sg.add_edge(START, "inner")?;
    let sub = sg.compile(CompileOpts::new())?;
    let mut g = StateGraph::new().last_value("who").last_value("sub_who").last_value("via_get_runtime");
    g.add_node_fn("greet", |_i: Value, ctx: NodeCtx| async move {
        #[derive(serde::Deserialize)]
        struct Ctx {
            user_id: String,
        }
        let c: Ctx = ctx.runtime().context_as()?;
        let via = get_runtime().map(|r| r.context_get("user_id").cloned().unwrap_or(Value::Null)).unwrap_or(Value::Null);
        Ok::<Value, NodeError>(json!({"who": c.user_id, "via_get_runtime": via}))
    })?;
    g.add_node("sub", sub)?;
    g.add_edge(START, "greet")?.add_edge("greet", "sub")?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(json!({}), RunConfig::new().with_context(json!({"user_id": "user_123"}))).await?;
    assert_eq!(out.value["who"], "user_123");
    assert_eq!(out.value["via_get_runtime"], "user_123");
    assert_eq!(out.value["sub_who"], "user_123", "subgraphs inherit the parent's context");
    // context is also available when streaming, and absent when not supplied
    let ev = collect(&app, json!({}), RunConfig::new().with_context(json!({"user_id": "u"})), &[StreamMode::Values], StreamOpts::default()).await;
    assert_eq!(ev.last().unwrap().data()["who"], "u");
    assert!(get_runtime().is_none(), "no runtime outside a node");
    Ok(())
}

#[tokio::test]
async fn missing_context_is_an_error_for_context_as_and_none_for_context() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node_fn("n", |_i: Value, ctx: NodeCtx| async move {
        assert!(ctx.context().is_none());
        let e = ctx.runtime().context_as::<Value>().unwrap_err();
        Ok::<Value, NodeError>(json!({"x": e.to_string()}))
    })?;
    g.add_edge(START, "n")?;
    let out = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await?;
    assert!(out.value["x"].as_str().unwrap().contains("no context"));
    Ok(())
}

#[tokio::test]
async fn context_schema_rejects_a_context_of_the_wrong_shape_before_any_node_runs() -> R {
    #[derive(serde::Deserialize)]
    #[allow(dead_code)]
    struct Context {
        user_id: String,
    }
    let calls = counter();
    let mut g = StateGraph::new().last_value("x");
    g.set_context_schema::<Context>();
    g.add_node("n", counting(calls.clone(), json!({"x": 1})))?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new())?;
    let e = app.invoke(json!({}), RunConfig::new().with_context(json!({"user": 1}))).await.unwrap_err();
    assert!(matches!(e, GraphError::Validation(_)) && e.to_string().contains("invalid run context"), "{e}");
    assert_eq!(count(&calls), 0);
    app.invoke(json!({}), RunConfig::new().with_context(json!({"user_id": "u"}))).await?;
    app.invoke(json!({}), RunConfig::new()).await?; // no context: fine (None)
    assert_eq!(count(&calls), 2);
    Ok(())
}

#[tokio::test]
async fn execution_info_reports_ids_attempts_and_first_attempt_time() -> R {
    let infos = Arc::new(std::sync::Mutex::new(Vec::<ExecutionInfo>::new()));
    let i2 = infos.clone();
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with(
        "n",
        node_fn(move |_i: Value, ctx: NodeCtx| {
            let infos = i2.clone();
            async move {
                let info = ctx.runtime().execution_info;
                infos.lock().unwrap().push(info.clone());
                assert_eq!(info.task_id, ctx.task_id());
                if info.node_attempt < 2 {
                    return Err(NodeError::transient("try again"));
                }
                Ok::<Value, NodeError>(json!({"x": 1}))
            }
        }),
        NodeOpts::new().retry(RetryPolicy { initial_interval: 0.0, jitter: false, ..Default::default() }),
    )?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    app.invoke(json!({}), RunConfig::thread("th").with_metadata("k", 1)).await?;
    let infos = infos.lock().unwrap();
    assert_eq!(infos.iter().map(|i| i.node_attempt).collect::<Vec<_>>(), [1, 2]);
    assert_eq!(infos[0].thread_id.as_deref(), Some("th"));
    assert_eq!(infos[0].task_id, infos[1].task_id);
    assert!(infos[0].checkpoint_ns.starts_with("n:") && !infos[0].checkpoint_id.is_empty());
    assert_eq!(infos[0].node_first_attempt_time, infos[1].node_first_attempt_time);
    assert!(infos[0].node_first_attempt_time.unwrap() > 1.0e9);
    Ok(())
}

#[tokio::test]
async fn runtime_exposes_store_stream_writer_and_previous() -> R {
    let store = Arc::new(InMemoryStore::new());
    let mut g = StateGraph::new().last_value("x");
    g.add_node_fn("n", |_i: Value, ctx: NodeCtx| async move {
        let rt = ctx.runtime();
        assert!(rt.store.is_some());
        rt.stream_writer.write(json!("from-runtime"));
        assert!(rt.previous.is_none());
        Ok::<Value, NodeError>(json!({"x": 1}))
    })?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new().store(store))?;
    let ev = collect(&app, json!({}), RunConfig::new(), &[StreamMode::Custom], StreamOpts::default()).await;
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data(), json!("from-runtime"));
    Ok(())
}

// ------------------------------------------------------------------------------- strict resume

const UNKNOWN_ID: &str = "00000000000000000000000000000000";

fn strict_cfg(thread: &str) -> RunConfig {
    RunConfig::thread(thread).with_strict_resume(true)
}

fn log_graph() -> StateGraph {
    StateGraph::new().reducer_with_initial("log", warpra::graph::reducers::append, json!([]))
}

fn sorted_log(v: &Value) -> Vec<String> {
    let mut log: Vec<String> = v["log"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
    log.sort();
    log
}

/// Two parallel nodes that each ask a question (`_parallel` of `test_strict_resume.py`).
fn parallel_asks(s: Arc<InMemorySaver>) -> Pregel {
    let mut g = log_graph();
    for name in ["a", "b"] {
        g.add_node_fn(name, move |_i: Value, ctx: NodeCtx| async move {
            let v = ctx.interrupt(json!(format!("{name}?")))?;
            Ok::<Value, NodeError>(json!({"log": [format!("{name}:{}", v.as_str().unwrap_or("?"))]}))
        })
        .unwrap();
        g.add_edge(START, name).unwrap();
    }
    g.compile(CompileOpts::new().checkpointer(s)).unwrap()
}

async fn pending_ids(app: &Pregel, c: &RunConfig) -> Result<std::collections::BTreeMap<String, String>, GraphError> {
    Ok(app.get_state(c, false).await?.interrupts.into_iter().map(|i| (i.value.as_str().unwrap_or_default().to_string(), i.id)).collect())
}

fn unknown(e: &GraphError) -> (UnknownInterruptReason, Vec<String>, Vec<String>, String) {
    match e {
        GraphError::UnknownInterrupt { reason, interrupt_ids, pending_ids, message } => (*reason, interrupt_ids.clone(), pending_ids.clone(), message.clone()),
        other => panic!("expected UnknownInterrupt, got {other:?}"),
    }
}

fn map(pairs: &[(&str, &str)]) -> std::collections::BTreeMap<String, Value> {
    pairs.iter().map(|(k, v)| (k.to_string(), json!(v))).collect()
}

#[tokio::test]
async fn strict_unknown_id_is_refused_before_anything_is_written() -> R {
    let s = saver();
    let app = parallel_asks(s.clone());
    let c = strict_cfg("t");
    app.invoke(json!({"log": []}), c.clone()).await?;
    let before = app.get_state(&c, false).await?;
    let checkpoints = s.list(&ListQuery::thread("t"), None, None, None).await?.len();
    let ids = pending_ids(&app, &c).await?;

    let e = app.invoke(Command::new().resume_map(map(&[(UNKNOWN_ID, "x")])), c.clone()).await.unwrap_err();
    let (reason, interrupt_ids, pending, message) = unknown(&e);
    let mut expected_pending: Vec<String> = ids.values().cloned().collect();
    expected_pending.sort();
    assert_eq!(reason, UnknownInterruptReason::NotPending);
    assert_eq!(reason.as_str(), "not_pending");
    assert_eq!((interrupt_ids, pending), (vec![UNKNOWN_ID.to_string()], expected_pending));
    assert_eq!(message, format!("Unknown or already-consumed interrupt: {UNKNOWN_ID}"));
    let after = app.get_state(&c, false).await?;
    assert_eq!(s.list(&ListQuery::thread("t"), None, None, None).await?.len(), checkpoints, "nothing was written");
    assert_eq!((after.values.clone(), after.next.clone(), after.interrupts.clone()), (before.values.clone(), before.next.clone(), before.interrupts.clone()));
    // the pending interrupts can still be answered
    let out = app.invoke(Command::new().resume_map(map(&[(&ids["a?"], "yes"), (&ids["b?"], "no")])), c).await?;
    assert_eq!(sorted_log(&out.value), ["a:yes", "b:no"]);
    Ok(())
}

#[tokio::test]
async fn strict_an_answered_id_empty_map_and_ambiguous_value_are_refused() -> R {
    let app = parallel_asks(saver());
    let c = strict_cfg("t");
    app.invoke(json!({"log": []}), c.clone()).await?;
    let ids = pending_ids(&app, &c).await?;
    app.invoke(Command::new().resume_map(map(&[(&ids["a?"], "yes")])), c.clone()).await?;

    // an answered id
    let e = app.invoke(Command::new().resume_map(map(&[(&ids["a?"], "again")])), c.clone()).await.unwrap_err();
    let (reason, interrupt_ids, pending, _) = unknown(&e);
    assert_eq!((reason, interrupt_ids, pending), (UnknownInterruptReason::NotPending, vec![ids["a?"].clone()], vec![ids["b?"].clone()]));

    // an empty map
    let e = app.invoke(Command::new().resume_map(Default::default()), c.clone()).await.unwrap_err();
    let (reason, interrupt_ids, pending, message) = unknown(&e);
    assert_eq!((reason, interrupt_ids, pending), (UnknownInterruptReason::EmptyMap, vec![], vec![ids["b?"].clone()]));
    assert!(message.contains("names no interrupt"));

    // a single value is fine with one pending interrupt
    let out = app.invoke(Command::new().resume("no"), c).await?;
    assert_eq!(sorted_log(&out.value), ["a:yes", "b:no"]);

    // several pending: a single value is ambiguous
    let c = strict_cfg("t2");
    app.invoke(json!({"log": []}), c.clone()).await?;
    let ids = pending_ids(&app, &c).await?;
    let e = app.invoke(Command::new().resume("yes"), c.clone()).await.unwrap_err();
    let (reason, _, pending, message) = unknown(&e);
    let mut all: Vec<String> = ids.values().cloned().collect();
    all.sort();
    assert_eq!((reason, pending), (UnknownInterruptReason::Ambiguous, all));
    assert!(message.contains("multiple pending interrupts"));
    app.invoke(Command::new().resume_map(map(&[(&ids["a?"], "yes")])), c.clone()).await?;
    assert!(app.invoke(Command::new().resume("no"), c).await?.interrupts.is_empty());
    Ok(())
}

#[tokio::test]
async fn strict_a_single_value_resumes_a_static_breakpoint_but_an_unknown_id_is_refused() -> R {
    let mut g = log_graph();
    g.add_node("a", constant(json!({"log": ["a"]})))?;
    g.add_edge(START, "a")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()).interrupt_before(["a"]))?;
    let c = strict_cfg("t");
    app.invoke(json!({"log": []}), c.clone()).await?;
    let e = app.invoke(Command::new().resume_map(map(&[(UNKNOWN_ID, "x")])), c.clone()).await.unwrap_err();
    assert_eq!(unknown(&e).0, UnknownInterruptReason::NotPending);
    assert_eq!(app.invoke(Command::new().resume("go"), c).await?.value["log"], json!(["a"]));
    Ok(())
}

#[tokio::test]
async fn without_strict_mode_nothing_changes_and_the_configurable_flag_enables_it() -> R {
    let app = parallel_asks(saver());
    let c = RunConfig::thread("t");
    app.invoke(json!({"log": []}), c.clone()).await?;
    // not strict: the unknown id is silently ignored and the interrupts stay pending
    app.invoke(Command::new().resume_map(map(&[(UNKNOWN_ID, "x")])), c.clone()).await?;
    assert_eq!(pending_ids(&app, &c).await?.len(), 2);
    let e = app.invoke(Command::new().resume("yes"), c.clone()).await.unwrap_err();
    assert!(matches!(e, GraphError::Resume(_)), "plain error without strict mode: {e:?}");
    // `configurable["__pregel_strict_resume"] = true` (how a server turns it on) is the same switch
    let flagged = RunConfig::thread("t").with_configurable("__pregel_strict_resume", true);
    assert!(flagged.is_strict_resume());
    let e = app.invoke(Command::new().resume_map(map(&[(UNKNOWN_ID, "x")])), flagged).await.unwrap_err();
    assert_eq!(unknown(&e).0, UnknownInterruptReason::NotPending);
    Ok(())
}

#[tokio::test]
async fn strict_a_second_interrupt_in_one_node_has_its_own_id_and_a_retried_answer_is_refused() -> R {
    let mut g = log_graph();
    g.add_node_fn("ask", |_i: Value, ctx: NodeCtx| async move {
        let first = ctx.interrupt(json!("first?"))?;
        let second = ctx.interrupt(json!("second?"))?;
        Ok::<Value, NodeError>(json!({"log": [format!("{},{}", first.as_str().unwrap_or("?"), second.as_str().unwrap_or("?"))]}))
    })?;
    g.add_edge(START, "ask")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let c = strict_cfg("t");
    app.invoke(json!({"log": []}), c.clone()).await?;
    let card = app.get_state(&c, false).await?.interrupts[0].clone();
    app.invoke(Command::new().resume_map(map(&[(&card.id, "yes")])), c.clone()).await?;
    let second = app.get_state(&c, false).await?.interrupts[0].clone();
    assert_ne!(second.id, card.id);
    // answering the first card again is refused: it is no longer pending
    let e = app.invoke(Command::new().resume_map(map(&[(&card.id, "yes")])), c.clone()).await.unwrap_err();
    let (reason, ids, pending, _) = unknown(&e);
    assert_eq!((reason, ids, pending), (UnknownInterruptReason::NotPending, vec![card.id.clone()], vec![second.id.clone()]));
    let out = app.invoke(Command::new().resume_map(map(&[(&second.id, "no")])), c).await?;
    assert_eq!(out.value["log"], json!(["yes,no"]));
    Ok(())
}

#[tokio::test]
async fn strict_checks_a_pinned_head_checkpoint_but_not_a_superseded_one() -> R {
    let app = parallel_asks(saver());
    let c = strict_cfg("t");
    app.invoke(json!({"log": []}), c.clone()).await?;
    let head = app.get_state(&c, false).await?.config;
    let ids = pending_ids(&app, &c).await?;
    let pinned = strict_cfg("t").with_checkpoint_id(head.checkpoint_id.clone().unwrap());
    let e = app.invoke(Command::new().resume_map(map(&[(UNKNOWN_ID, "x")])), pinned.clone()).await.unwrap_err();
    assert_eq!(unknown(&e).0, UnknownInterruptReason::NotPending);
    app.invoke(Command::new().resume_map(map(&[(&ids["a?"], "yes"), (&ids["b?"], "no")])), pinned.clone()).await?;
    // the thread has moved past `head`: a resume addressed at it is not checked
    app.invoke(Command::new().resume_map(map(&[(&ids["a?"], "again"), (&ids["b?"], "again")])), pinned).await?;
    Ok(())
}

#[tokio::test]
async fn strict_a_subgraph_interrupt_is_answered_by_its_id() -> R {
    let mut sg = log_graph();
    sg.add_node_fn("ask", |_i: Value, ctx: NodeCtx| async move {
        let v = ctx.interrupt(json!("sub?"))?;
        Ok::<Value, NodeError>(json!({"log": [format!("asked:{}", v.as_str().unwrap_or("?"))]}))
    })?;
    sg.add_edge(START, "ask")?;
    let sub = sg.compile(CompileOpts::new())?;
    let mut g = log_graph();
    g.add_node("sub", sub)?;
    g.add_edge(START, "sub")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let c = strict_cfg("t");
    app.invoke(json!({"log": []}), c.clone()).await?;
    let ids = pending_ids(&app, &c).await?;
    let out = app.invoke(Command::new().resume_map(map(&[(&ids["sub?"], "yes")])), c).await?;
    assert_eq!(out.value["log"], json!(["asked:yes"]));
    Ok(())
}

// ------------------------------------------------------------------------ subgraph replay state

type Observed = Arc<std::sync::Mutex<Vec<Value>>>;

fn counting_sub(observed: Observed, mode: CheckpointerMode) -> Pregel {
    let mut sg = StateGraph::new().reducer_with_initial("trail", warpra::graph::reducers::append, json!([]));
    sg.add_node_fn("sub_step", move |i: Value, _c: NodeCtx| {
        let observed = observed.clone();
        async move {
            observed.lock().unwrap().push(i["trail"].clone());
            Ok::<Value, NodeError>(json!({"trail": ["s"]}))
        }
    })
    .unwrap();
    sg.add_edge(START, "sub_step").unwrap();
    sg.compile(CompileOpts::new().checkpointer_mode(mode)).unwrap()
}

fn history_with_next(h: &[StateSnapshot], next: &str) -> Vec<StateSnapshot> {
    h.iter().filter(|s| s.next == [next]).cloned().collect()
}

#[tokio::test]
async fn stateful_subgraph_loads_its_pre_replay_state_then_the_latest_after_the_replay() -> R {
    // `test_stateful_subgraph_loads_latest_after_replay`
    let observed: Observed = Default::default();
    let sub = counting_sub(observed.clone(), CheckpointerMode::Persistent);
    let mut g = StateGraph::new().reducer_with_initial("results", warpra::graph::reducers::append, json!([]));
    g.add_node("parent_node", constant(json!({"results": ["p"]})))?;
    g.add_node("sub_node", sub)?;
    g.add_edge(START, "parent_node")?.add_edge("parent_node", "sub_node")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let c = cfg("1");
    let last = |o: &Observed| o.lock().unwrap().last().cloned().unwrap();

    app.invoke(json!({"results": []}), c.clone()).await?;
    assert_eq!(last(&observed), json!([]), "1st invocation: the subgraph starts fresh");
    app.invoke(json!({"results": []}), c.clone()).await?;
    assert_eq!(last(&observed), json!(["s"]), "2nd invocation sees the state of the 1st");

    // replay from the checkpoint before parent_node of the 2nd invocation
    let hist = app.get_state_history(&c, None, None, None).await?;
    let before_parent_2nd = history_with_next(&hist, "parent_node").remove(0);
    observed.lock().unwrap().clear();
    app.invoke((), before_parent_2nd.config.clone()).await?;
    assert_eq!(observed.lock().unwrap()[0], json!(["s"]), "the replay loads the subgraph state from the END of the 1st invocation");

    // a 3rd invocation sees the state created by the replay (2 x "s"), not the replayed checkpoint's
    observed.lock().unwrap().clear();
    app.invoke(json!({"results": []}), c).await?;
    assert_eq!(observed.lock().unwrap()[0], json!(["s", "s"]));
    Ok(())
}

#[tokio::test]
async fn subgraph_called_in_a_loop_loads_state_from_the_right_point_on_replay() -> R {
    // `test_subgraph_called_in_loop_loads_state_on_replay`
    let observed: Observed = Default::default();
    let sub = counting_sub(observed.clone(), CheckpointerMode::Persistent);
    let mut g = StateGraph::new().last_value("counter").reducer_with_initial("results", warpra::graph::reducers::append, json!([]));
    g.add_node_fn("inc", |i: Value, _c: NodeCtx| async move {
        let n = i["counter"].as_i64().unwrap_or(0);
        Ok::<Value, NodeError>(json!({"counter": n + 1, "results": [format!("inc:{n}")]}))
    })?;
    g.add_node("sub_node", sub)?;
    g.add_edge(START, "inc")?.add_edge("inc", "sub_node")?;
    g.add_conditional_edges("sub_node", |s: &Value| if s["counter"].as_i64().unwrap_or(0) < 2 { "inc" } else { END }, Some(&[("inc", "inc"), (END, END)]))?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let c = cfg("1");
    let seen = || observed.lock().unwrap().clone();

    app.invoke(json!({"counter": 0, "results": []}), c.clone()).await?;
    assert_eq!(seen(), [json!([]), json!(["s"])]);
    observed.lock().unwrap().clear();
    app.invoke(json!({"counter": 0, "results": []}), c.clone()).await?;
    assert_eq!(seen(), [json!(["s", "s"]), json!(["s", "s", "s"])]);

    let hist = app.get_state_history(&c, None, None, None).await?;
    let incs = history_with_next(&hist, "inc");
    let start_of_loop_2nd = incs.iter().find(|s| s.values["counter"] == 0).unwrap().clone();
    observed.lock().unwrap().clear();
    app.invoke((), start_of_loop_2nd.config.clone()).await?;
    assert_eq!(seen(), [json!(["s", "s"]), json!(["s", "s", "s"])], "the full loop re-runs; the subgraph restarts from the end of the 1st invocation");

    // replay from MID-loop: only one iteration remains and the subgraph has the first iteration's state
    let hist = app.get_state_history(&c, None, None, None).await?;
    let mid = history_with_next(&hist, "inc").into_iter().find(|s| s.values["counter"] == 1).unwrap();
    observed.lock().unwrap().clear();
    app.invoke((), mid.config.clone()).await?;
    assert_eq!(seen(), [json!(["s", "s", "s"])]);
    Ok(())
}

#[tokio::test]
async fn stateless_subgraph_starts_fresh_on_parent_replay() -> R {
    let observed: Observed = Default::default();
    let sub = counting_sub(observed.clone(), CheckpointerMode::Inherit); // one namespace per task id
    let mut g = StateGraph::new().last_value("results");
    g.add_node("parent_node", constant(json!({"results": 1})))?;
    g.add_node("sub_node", sub)?;
    g.add_edge(START, "parent_node")?.add_edge("parent_node", "sub_node")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let c = cfg("1");
    app.invoke(json!({}), c.clone()).await?;
    app.invoke(json!({}), c.clone()).await?;
    let hist = app.get_state_history(&c, None, None, None).await?;
    let before = history_with_next(&hist, "parent_node").remove(0);
    observed.lock().unwrap().clear();
    app.invoke((), before.config.clone()).await?;
    assert_eq!(*observed.lock().unwrap(), [json!([])], "a stateless subgraph starts fresh on replay");
    Ok(())
}

#[tokio::test]
async fn replay_state_loads_the_checkpoint_before_the_replay_point_on_first_visit_only() -> R {
    let s = saver();
    let thread = "r";
    // three subgraph checkpoints in namespace `sub:x`
    let mut ids = Vec::new();
    for step in 0..3 {
        let cp = Checkpoint { id: warpra::checkpoint::uuid6(step), ..Checkpoint::empty() };
        let md = CheckpointMetadata { step, ..Default::default() };
        s.put(&CheckpointConfig::new(thread).with_ns("sub:x"), &cp, &md, &Default::default()).await?;
        ids.push(cp.id);
    }
    let rs = ReplayState::new(ids[2].clone());
    let at = CheckpointConfig::new(thread).with_ns("sub:x");
    // first visit: the newest checkpoint strictly before the replay point
    let first = rs.get_checkpoint("sub:x", s.as_ref(), &at).await?.unwrap();
    assert_eq!(first.checkpoint.id, ids[1]);
    // later visits of the same logical subgraph load the latest one
    let again = rs.get_checkpoint("sub:x", s.as_ref(), &at).await?.unwrap();
    assert_eq!(again.checkpoint.id, ids[2]);
    // nothing before the replay point: nothing to restore
    let none = ReplayState::new(ids[0].clone()).get_checkpoint("sub:x", s.as_ref(), &at).await?;
    assert!(none.is_none());
    Ok(())
}

// -------------------------------------------------------------------------------- durability

use async_trait::async_trait;
use warpra::checkpoint::{CheckpointSaver, CheckpointTuple, ListQuery as LQ};

/// Saver wrapper that records every call and delays `put` (to expose scheduling differences).
struct SpySaver {
    inner: InMemorySaver,
    log: Arc<std::sync::Mutex<Vec<String>>>,
    put_delay: Duration,
    fail_put: bool,
}

impl SpySaver {
    fn new(log: Arc<std::sync::Mutex<Vec<String>>>, put_delay: Duration) -> Arc<Self> {
        Arc::new(SpySaver { inner: InMemorySaver::new(), log, put_delay, fail_put: false })
    }
}

#[async_trait]
impl CheckpointSaver for SpySaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> nexura_core::Result<Option<CheckpointTuple>> {
        self.inner.get_tuple(config).await
    }
    async fn list(&self, query: &LQ, filter: Option<&serde_json::Map<String, Value>>, before: Option<&CheckpointConfig>, limit: Option<usize>) -> nexura_core::Result<Vec<CheckpointTuple>> {
        self.inner.list(query, filter, before, limit).await
    }
    async fn put(&self, config: &CheckpointConfig, checkpoint: &Checkpoint, metadata: &CheckpointMetadata, new_versions: &warpra::types::ChannelVersions) -> nexura_core::Result<CheckpointConfig> {
        self.log.lock().unwrap().push(format!("put_start:{}", metadata.step));
        tokio::time::sleep(self.put_delay).await;
        if self.fail_put {
            return Err(nexura_core::NexuraError::Storage("disk full".into()));
        }
        let r = self.inner.put(config, checkpoint, metadata, new_versions).await?;
        self.log.lock().unwrap().push(format!("put_end:{}", metadata.step));
        Ok(r)
    }
    async fn put_writes(&self, config: &CheckpointConfig, writes: &[(String, Value)], task_id: &str, task_path: &str) -> nexura_core::Result<()> {
        self.log.lock().unwrap().push(format!("writes:{}", writes.iter().map(|(c, _)| c.as_str()).collect::<Vec<_>>().join(",")));
        self.inner.put_writes(config, writes, task_id, task_path).await
    }
    async fn delete_thread(&self, thread_id: &str) -> nexura_core::Result<()> {
        self.inner.delete_thread(thread_id).await
    }
}

fn two_node_graph(log: Arc<std::sync::Mutex<Vec<String>>>, saver: Arc<SpySaver>) -> Pregel {
    let mut g = StateGraph::new().last_value("x");
    for name in ["a", "b"] {
        let log = log.clone();
        g.add_node_fn(name, move |_i: Value, _c: NodeCtx| {
            log.lock().unwrap().push(format!("node:{name}"));
            async move { Ok::<Value, NodeError>(json!({"x": name})) }
        })
        .unwrap();
    }
    g.add_edge(START, "a").unwrap().add_edge("a", "b").unwrap();
    g.compile(CompileOpts::new().checkpointer(saver)).unwrap()
}

fn pos(log: &[String], what: &str) -> usize {
    log.iter().position(|l| l == what).unwrap_or_else(|| panic!("{what} not in {log:?}"))
}

#[tokio::test]
async fn sync_waits_for_each_checkpoint_before_the_next_step_and_async_does_not() -> R {
    let mut orders = Vec::new();
    for mode in [Durability::Sync, Durability::Async] {
        let log: Arc<std::sync::Mutex<Vec<String>>> = Default::default();
        let spy = SpySaver::new(log.clone(), ms(150));
        let app = two_node_graph(log.clone(), spy.clone());
        let out = app.invoke_with(json!({}), cfg("t"), StreamOpts { durability: mode, ..Default::default() }).await?;
        assert_eq!(out.value["x"], "b");
        let l = log.lock().unwrap().clone();
        match mode {
            Durability::Sync => assert!(pos(&l, "put_end:-1") < pos(&l, "node:a"), "sync: the input checkpoint is durable before the first node runs: {l:?}"),
            _ => assert!(pos(&l, "node:a") < pos(&l, "put_end:-1"), "async: nodes run while the previous checkpoint is still being saved: {l:?}"),
        }
        // however it is scheduled, everything is durable when the run returns, in the same order
        let puts: Vec<String> = l.iter().filter(|e| e.starts_with("put_end")).cloned().collect();
        assert_eq!(puts, ["put_end:-1", "put_end:0", "put_end:1", "put_end:2"], "{mode}: {l:?}");
        let ordered: Vec<String> = l.iter().filter(|e| e.starts_with("put_start") || e.starts_with("writes")).cloned().collect();
        orders.push(ordered);
        let st = app.get_state(&cfg("t"), false).await?;
        assert_eq!((st.values["x"].clone(), st.next.is_empty()), (json!("b"), true), "{mode}");
    }
    assert_eq!(orders[0], orders[1], "async persists in the same order as sync (FIFO chain)");
    Ok(())
}

#[tokio::test]
async fn async_persistence_errors_surface_from_the_run() -> R {
    let log: Arc<std::sync::Mutex<Vec<String>>> = Default::default();
    for mode in [Durability::Sync, Durability::Async] {
        let spy = Arc::new(SpySaver { inner: InMemorySaver::new(), log: log.clone(), put_delay: ms(5), fail_put: true });
        let app = two_node_graph(log.clone(), spy);
        let e = app.invoke_with(json!({}), cfg("t"), StreamOpts { durability: mode, ..Default::default() }).await.unwrap_err();
        assert!(e.to_string().contains("disk full"), "{mode}: {e}");
    }
    Ok(())
}

fn ns_set(rows: &[CheckpointTuple]) -> std::collections::BTreeSet<String> {
    rows.iter().map(|r| r.config.checkpoint_ns.split(':').next().unwrap_or("").to_string()).collect()
}

#[tokio::test]
async fn exit_durability_saves_nested_runs_only_when_they_fail_interrupt_or_are_persistent() -> R {
    let build = |mode: CheckpointerMode, ask: bool| {
        let mut sg = StateGraph::new().last_value("v");
        sg.add_node_fn("inner", move |_i: Value, ctx: NodeCtx| async move {
            if ask {
                let a = ctx.interrupt(json!("q?"))?;
                return Ok::<Value, NodeError>(json!({"v": a}));
            }
            Ok::<Value, NodeError>(json!({"v": 1}))
        })
        .unwrap();
        sg.add_edge(START, "inner").unwrap();
        let sub = sg.compile(CompileOpts::new().checkpointer_mode(mode)).unwrap();
        let s = saver();
        let mut g = StateGraph::new().last_value("v");
        g.add_node("sub", sub).unwrap();
        g.add_edge(START, "sub").unwrap();
        (g.compile(CompileOpts::new().checkpointer(s.clone())).unwrap(), s)
    };
    let all = |s: &Arc<InMemorySaver>| {
        let s = s.clone();
        async move { s.list(&ListQuery::thread("t"), None, None, None).await.unwrap() }
    };
    let exit = StreamOpts { durability: Durability::Exit, ..Default::default() };

    // a stateless subgraph that succeeds: nothing is saved for it under Exit, but it is under Sync
    let (app, s) = build(CheckpointerMode::Inherit, false);
    app.invoke_with(json!({}), cfg("t"), exit.clone()).await?;
    assert_eq!(ns_set(&all(&s).await), [""].map(String::from).into(), "only the parent's checkpoint");
    let (app, s) = build(CheckpointerMode::Inherit, false);
    app.invoke_with(json!({}), cfg("t"), StreamOpts { durability: Durability::Sync, ..Default::default() }).await?;
    assert!(ns_set(&all(&s).await).contains("sub"), "sync saves the subgraph too");

    // an interrupted subgraph is saved so it can be resumed
    let (app, s) = build(CheckpointerMode::Inherit, true);
    let o = app.invoke_with(json!({}), cfg("t"), exit.clone()).await?;
    assert_eq!(o.interrupts.len(), 1);
    assert!(ns_set(&all(&s).await).contains("sub"));
    let done = app.invoke_with(Command::new().resume("go"), cfg("t"), exit.clone()).await?;
    assert_eq!(done.value["v"], "go");

    // a persistent subgraph (`checkpointer=True`) is saved
    let (app, s) = build(CheckpointerMode::Persistent, false);
    app.invoke_with(json!({}), cfg("t"), exit).await?;
    assert!(ns_set(&all(&s).await).contains("sub"));
    Ok(())
}

#[tokio::test]
async fn strict_a_card_whose_resumed_task_raised_is_not_refused() -> R {
    // `test_a_card_whose_resumed_task_raised_is_not_refused`
    let failures = Arc::new(std::sync::Mutex::new(vec!["once"]));
    let f = failures.clone();
    let mut g = log_graph();
    g.add_node_fn("ask", move |_i: Value, ctx: NodeCtx| {
        let f = f.clone();
        async move {
            let answer = ctx.interrupt(json!("approve?"))?;
            if f.lock().unwrap().pop().is_some() {
                return Err(NodeError::failed("failed after the answer"));
            }
            Ok::<Value, NodeError>(json!({"log": [format!("answered:{}", answer.as_str().unwrap_or("?"))]}))
        }
    })?;
    g.add_edge(START, "ask")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let c = strict_cfg("t");
    app.invoke(json!({"log": []}), c.clone()).await?;
    let card = app.get_state(&c, false).await?.interrupts[0].clone();
    let e = app.invoke(Command::new().resume_map(map(&[(&card.id, "first")])), c.clone()).await.unwrap_err();
    assert!(e.to_string().contains("failed after the answer"), "{e}");
    // the card is still pending: strict mode must not refuse it as already consumed
    let out = app.invoke(Command::new().resume_map(map(&[(&card.id, "second")])), c.clone()).await?;
    assert_eq!(out.value["log"], json!(["answered:first"]), "the answer consumed before the failure is reused, not asked again");
    assert!(app.get_state(&c, false).await?.next.is_empty());
    Ok(())
}

#[tokio::test]
async fn execution_info_is_populated_in_subgraphs_with_their_own_namespace() -> R {
    // `test_execution_info_inherited_by_subgraph`
    let seen = Arc::new(std::sync::Mutex::new(Vec::<(String, ExecutionInfo)>::new()));
    let (s1, s2) = (seen.clone(), seen.clone());
    let mut sg = StateGraph::new().last_value("x");
    sg.add_node_fn("inner", move |_i: Value, ctx: NodeCtx| {
        let s = s1.clone();
        async move {
            s.lock().unwrap().push(("inner".into(), ctx.runtime().execution_info));
            Ok::<Value, NodeError>(json!({"x": 1}))
        }
    })?;
    sg.add_edge(START, "inner")?;
    let sub = sg.compile(CompileOpts::new())?;
    let mut g = StateGraph::new().last_value("x");
    g.add_node_fn("outer", move |_i: Value, ctx: NodeCtx| {
        let s = s2.clone();
        async move {
            s.lock().unwrap().push(("outer".into(), ctx.runtime().execution_info));
            Ok::<Value, NodeError>(json!({}))
        }
    })?;
    g.add_node("sub", sub)?;
    g.add_edge(START, "outer")?.add_edge("outer", "sub")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let mut c = RunConfig::thread("th");
    c.run_id = Some("run-1".into());
    app.invoke(json!({}), c).await?;
    let seen = seen.lock().unwrap();
    let (outer, inner) = (&seen[0].1, &seen[1].1);
    assert_eq!((outer.thread_id.as_deref(), inner.thread_id.as_deref()), (Some("th"), Some("th")));
    assert_eq!((outer.run_id.as_deref(), inner.run_id.as_deref()), (Some("run-1"), Some("run-1")));
    assert!(outer.checkpoint_ns.starts_with("outer:"), "{outer:?}");
    assert!(inner.checkpoint_ns.starts_with("sub:") && inner.checkpoint_ns.contains("|inner:"), "{inner:?}");
    assert_ne!(outer.task_id, inner.task_id);
    Ok(())
}
