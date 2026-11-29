//! Engine conformance: fan-out/fan-in, routing, Send, cycles, retries, cache, defer, errors.

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::*;
use futures::StreamExt;
use nexura_core::NexuraError;
use warpra::graph::reducers;
use warpra::*;
use serde_json::{json, Value};

type R = Result<(), Box<dyn std::error::Error>>;

fn log_graph() -> StateGraph {
    StateGraph::new().last_value("n").reducer_with_initial("log", reducers::append, json!([]))
}

#[tokio::test]
async fn fan_out_fan_in_with_reducers_matches_trace_a() -> R {
    let mut g = log_graph();
    g.add_node("a", constant(json!({"log": ["a"]})))?;
    g.add_node("b", constant(json!({"log": ["b"], "n": 1})))?;
    g.add_node("c", constant(json!({"log": ["c"]})))?;
    g.add_node("d", constant(json!({"log": ["d"]})))?;
    g.add_edge(START, "a")?.add_edge("a", "b")?.add_edge("a", "c")?;
    g.add_join_edge(["b", "c"], "d")?;
    g.add_edge("d", END)?;
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()))?;
    let out = app.invoke(json!({"n": 0, "log": []}), cfg("t1")).await?;
    assert_eq!(out.value, json!({"n": 1, "log": ["a", "b", "c", "d"]}));
    assert!(out.interrupts.is_empty());

    let hist = s.list(&ListQuery::from(&CheckpointConfig::new("t1")), None, None, None).await?;
    let steps: Vec<i64> = hist.iter().map(|t| t.metadata.step).collect();
    assert_eq!(steps, vec![3, 2, 1, 0, -1]);
    assert_eq!(hist[4].metadata.source, Some(CheckpointSource::Input));
    assert_eq!(hist[0].metadata.source, Some(CheckpointSource::Loop));
    // parent chain
    assert_eq!(hist[0].parent_config.as_ref().unwrap().checkpoint_id, hist[1].config.checkpoint_id);
    assert!(hist[4].parent_config.is_none());
    // the final checkpoint has versions_seen for d on the join channel, and no branch:to:d version
    let last = &hist[0].checkpoint;
    assert!(last.versions_seen["d"].contains_key("join:b+c:d"));
    assert!(!last.channel_versions.contains_key("branch:to:d"));
    // version strings are 32-digit.16-digit
    let v = &last.channel_versions["log"].0;
    assert_eq!(v.len(), 49);
    assert_eq!(&v[32..33], ".");
    Ok(())
}

#[tokio::test]
async fn works_without_a_checkpointer_and_streams_updates_in_order() -> R {
    let mut g = log_graph();
    g.add_node("a", constant(json!({"log": ["a"]})))?;
    g.add_node("b", constant(json!({"log": ["b"]})))?;
    g.add_edge(START, "a")?.add_edge("a", "b")?.add_edge("b", END)?;
    let app = g.compile(CompileOpts::new())?;
    let events: Vec<StreamEvent> = app
        .stream(json!({"n": 0}), RunConfig::new(), &[StreamMode::Updates, StreamMode::Values], StreamOpts::default())
        .map(|e| e.unwrap())
        .collect()
        .await;
    let updates: Vec<Value> = events.iter().filter(|e| e.mode() == StreamMode::Updates).map(|e| e.data()).collect();
    assert_eq!(updates, vec![json!({"a": {"log": ["a"]}}), json!({"b": {"log": ["b"]}})]);
    let values: Vec<Value> = events.iter().filter(|e| e.mode() == StreamMode::Values).map(|e| e.data()).collect();
    assert_eq!(values.last().unwrap(), &json!({"n": 0, "log": ["a", "b"]}));
    assert_eq!(values.len(), 3, "after START, a and b");
    Ok(())
}

#[tokio::test]
async fn conditional_routing_with_path_map_and_end() -> R {
    let mut g = StateGraph::new().last_value("x").last_value("route");
    g.add_node("start", constant(json!({"x": 1})))?;
    g.add_node("left", constant(json!({"route": "left"})))?;
    g.add_node("right", constant(json!({"route": "right"})))?;
    g.add_edge(START, "start")?;
    g.add_conditional_edges(
        "start",
        |s: &Value| if s["x"] == 1 { "go_left" } else { "go_right" },
        Some(&[("go_left", "left"), ("go_right", "right"), ("stop", END)]),
    )?;
    g.add_edge("left", END)?.add_edge("right", END)?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value["route"], "left", "router sees the fresh state written by its source node");

    // unknown label is an error
    let mut g = StateGraph::new().last_value("x");
    g.add_node("a", constant(json!({"x": 1})))?;
    g.add_edge(START, "a")?;
    g.add_conditional_edges("a", |_s: &Value| "nope", Some(&[("yes", END)]))?;
    let app = g.compile(CompileOpts::new())?;
    assert!(app.invoke(json!({}), RunConfig::new()).await.is_err());
    Ok(())
}

#[tokio::test]
async fn send_map_reduce() -> R {
    let mut g = StateGraph::new().last_value("subjects").reducer_with_initial("results", reducers::append, json!([])).last_value("summary");
    g.add_node("generate", constant(json!({"subjects": ["a", "bb", "ccc"]})))?;
    g.add_node_fn("worker", |input: Value, _c: NodeCtx| async move {
        // Send args are the whole node input
        let s = input["subject"].as_str().unwrap().to_string();
        Ok::<Value, NodeError>(json!({"results": [s.len()]}))
    })?;
    g.add_node_fn("collect", |input: Value, _c: NodeCtx| async move {
        let total: u64 = input["results"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).sum();
        Ok::<Value, NodeError>(json!({"summary": total}))
    })?;
    g.add_edge(START, "generate")?;
    g.add_conditional_edges(
        "generate",
        |s: &Value| s["subjects"].as_array().unwrap().iter().map(|x| SendPacket::new("worker", json!({"subject": x}))).collect::<Vec<_>>(),
        None,
    )?;
    g.add_edge("worker", "collect")?.add_edge("collect", END)?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value["results"], json!([1, 2, 3]), "merge order follows the Send index");
    assert_eq!(out.value["summary"], 6);
    Ok(())
}

#[tokio::test]
async fn command_goto_and_update() -> R {
    let mut g = StateGraph::new().last_value("a").last_value("b");
    g.add_node_fn("router", |_i: Value, _c: NodeCtx| async move { Ok::<_, NodeError>(Command::new().update(json!({"a": 1})).goto("target")) })?;
    g.add_node("target", constant(json!({"b": 2})))?;
    g.add_node("skipped", constant(json!({"b": 99})))?;
    g.add_edge(START, "router")?.add_edge("target", END)?.add_edge("skipped", END)?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value, json!({"a": 1, "b": 2}));
    Ok(())
}

fn counter_graph(until: i64) -> Pregel {
    let mut g = StateGraph::new().reducer_with_initial("n", reducers::add_numbers, json!(0));
    g.add_node("inc", constant(json!({"n": 1}))).unwrap();
    g.add_edge(START, "inc").unwrap();
    g.add_conditional_edges("inc", move |s: &Value| if s["n"].as_i64().unwrap_or(0) < until { "inc" } else { END }, None).unwrap();
    g.compile(CompileOpts::new()).unwrap()
}

#[tokio::test]
async fn cycle_hits_recursion_limit_exactly() -> R {
    // START runs at step 0, user supersteps at steps 1..; the loop raises as soon as step > limit,
    // so a run that needs `limit` user supersteps is already out of budget (spec 1.3).
    let out = counter_graph(4).invoke(json!({}), RunConfig::new().with_recursion_limit(5)).await?;
    assert_eq!(out.value["n"], 4);
    let err = counter_graph(5).invoke(json!({}), RunConfig::new().with_recursion_limit(5)).await.unwrap_err();
    assert!(matches!(err, GraphError::Recursion { limit: 5 }));
    assert!(err.to_string().starts_with("Recursion limit of 5 reached without hitting a stop condition."));
    // maps to the shared NexuraError
    let n: NexuraError = err.into();
    assert!(matches!(n, NexuraError::RecursionLimit(5)));
    // an infinite loop hits the default limit of 25
    let mut g = StateGraph::new();
    g.add_node("loop", constant(json!({})))?;
    g.add_edge(START, "loop")?.add_edge("loop", "loop")?;
    let app = g.compile(CompileOpts::new())?;
    let err = app.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(matches!(err, GraphError::Recursion { limit: 25 }));
    Ok(())
}

#[tokio::test]
async fn recursion_limit_is_per_invocation_on_a_thread() -> R {
    let mut g = StateGraph::new().reducer_with_initial("n", reducers::add_numbers, json!(0));
    g.add_node("inc", constant(json!({"n": 1})))?;
    g.add_edge(START, "inc")?;
    g.add_conditional_edges("inc", |s: &Value| if s["n"].as_i64().unwrap_or(0) < 6 { "inc" } else { END }, None)?;
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s))?;
    let err = app.invoke(json!({}), cfg("t").with_recursion_limit(3)).await.unwrap_err();
    assert!(matches!(err, GraphError::Recursion { .. }));
    // continuing the same thread gets a fresh budget
    let out = app.invoke((), cfg("t").with_recursion_limit(10)).await?;
    assert_eq!(out.value["n"], 6);
    Ok(())
}

fn fast_retry(max_attempts: u32, retry_on: RetryOn) -> RetryPolicy {
    RetryPolicy { initial_interval: 0.001, backoff_factor: 1.0, max_interval: 0.01, max_attempts, jitter: false, retry_on }
}

fn flaky_graph(attempts: Arc<AtomicUsize>, fail_times: usize, err: fn() -> NodeError, policy: Vec<RetryPolicy>) -> Pregel {
    let mut g = StateGraph::new().last_value("ok");
    let mut opts = NodeOpts::new();
    for p in policy {
        opts = opts.retry(p);
    }
    g.add_node_with(
        "flaky",
        node_fn(move |_i: Value, _c: NodeCtx| {
            let n = attempts.fetch_add(1, Ordering::SeqCst);
            async move { if n < fail_times { Err(err()) } else { Ok::<Value, NodeError>(json!({"ok": true})) } }
        }),
        opts,
    )
    .unwrap();
    g.add_edge(START, "flaky").unwrap();
    g.compile(CompileOpts::new()).unwrap()
}

#[tokio::test]
async fn retry_policy_retries_transient_errors_then_succeeds() -> R {
    let attempts = counter();
    let app = flaky_graph(attempts.clone(), 2, || NodeError::transient("boom"), vec![fast_retry(3, RetryOn::Default)]);
    let out = app.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value["ok"], true);
    assert_eq!(count(&attempts), 3);
    Ok(())
}

#[tokio::test]
async fn retry_gives_up_after_max_attempts() -> R {
    let attempts = counter();
    let app = flaky_graph(attempts.clone(), 100, || NodeError::transient("boom"), vec![fast_retry(3, RetryOn::Default)]);
    let err = app.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(matches!(err, GraphError::Node { ref node, .. } if node == "flaky"));
    assert_eq!(count(&attempts), 3);
    Ok(())
}

#[tokio::test]
async fn default_retry_on_skips_logic_errors_but_always_and_predicates_work() -> R {
    let a1 = counter();
    let app = flaky_graph(a1.clone(), 100, || NodeError::failed("logic"), vec![fast_retry(3, RetryOn::Default)]);
    assert!(app.invoke(json!({}), RunConfig::new()).await.is_err());
    assert_eq!(count(&a1), 1, "logic errors are not retried by default");

    let a2 = counter();
    let app = flaky_graph(a2.clone(), 2, || NodeError::failed("logic"), vec![fast_retry(3, RetryOn::Always)]);
    assert!(app.invoke(json!({}), RunConfig::new()).await.is_ok());
    assert_eq!(count(&a2), 3);

    let a3 = counter();
    let pred = RetryOn::Predicate(Arc::new(|e: &NodeError| e.to_string().contains("retry-me")));
    let app = flaky_graph(a3.clone(), 1, || NodeError::failed("please retry-me"), vec![fast_retry(3, pred)]);
    assert!(app.invoke(json!({}), RunConfig::new()).await.is_ok());
    assert_eq!(count(&a3), 2);

    // first matching policy wins: the first policy never retries
    let a4 = counter();
    let app = flaky_graph(a4.clone(), 1, || NodeError::transient("x"), vec![fast_retry(5, RetryOn::Never), fast_retry(5, RetryOn::Always)]);
    // `Never` matches nothing, so the second policy is the first that matches
    assert!(app.invoke(json!({}), RunConfig::new()).await.is_ok());
    assert_eq!(count(&a4), 2);
    Ok(())
}

#[test]
fn retry_policy_interval_math() {
    let p = RetryPolicy { initial_interval: 0.5, backoff_factor: 2.0, max_interval: 3.0, max_attempts: 5, jitter: false, retry_on: RetryOn::Default };
    assert_eq!(p.interval(1), 0.5);
    assert_eq!(p.interval(2), 1.0);
    assert_eq!(p.interval(3), 2.0);
    assert_eq!(p.interval(4), 3.0, "capped at max_interval");
    let d = RetryPolicy::default();
    assert_eq!((d.initial_interval, d.backoff_factor, d.max_interval, d.max_attempts, d.jitter), (0.5, 2.0, 128.0, 3, true));
    assert!(d.matches(&NodeError::transient("x")));
    assert!(!d.matches(&NodeError::failed("x")));
    assert!(!d.matches(&NodeError::Bubble(GraphBubbleUp::Interrupt(vec![]))));
}

#[tokio::test]
async fn node_cache_hits_skip_execution_and_failures_are_not_cached() -> R {
    let runs = counter();
    let mut g = StateGraph::new().last_value("q").last_value("out");
    let runs2 = runs.clone();
    g.add_node_with(
        "slow",
        node_fn(move |i: Value, _c: NodeCtx| {
            runs2.fetch_add(1, Ordering::SeqCst);
            async move { Ok::<Value, NodeError>(json!({"out": i["q"].as_i64().unwrap_or(0) * 10})) }
        }),
        NodeOpts::new().cache(CachePolicy::ttl(60)),
    )?;
    g.add_edge(START, "slow")?;
    let cache = Arc::new(InMemoryCache::new());
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()).cache(cache.clone()))?;
    let o1 = app.invoke(json!({"q": 1}), cfg("t1")).await?;
    assert_eq!(o1.value["out"], 10);
    assert_eq!(count(&runs), 1);
    let o2 = app.invoke(json!({"q": 1}), cfg("t2")).await?;
    assert_eq!(o2.value["out"], 10);
    assert_eq!(count(&runs), 1, "same input on another thread is a cache hit");
    let o3 = app.invoke(json!({"q": 2}), cfg("t3")).await?;
    assert_eq!(o3.value["out"], 20);
    assert_eq!(count(&runs), 2);
    assert_eq!(cache.len(), 2);
    // a cache hit still persists its writes as pending writes of the checkpoint it ran from
    let t = s.list(&ListQuery::from(&CheckpointConfig::new("t2")), None, None, None).await?;
    let with_writes = t.iter().find(|x| !x.pending_writes.is_empty()).expect("writes persisted");
    assert!(with_writes.pending_writes.iter().any(|(_, c, v)| c == "out" && v == &json!(10)));

    // failing node: not cached
    let fails = counter();
    let f2 = fails.clone();
    let mut g = StateGraph::new().last_value("out");
    g.add_node_with(
        "bad",
        node_fn(move |_i: Value, _c: NodeCtx| {
            f2.fetch_add(1, Ordering::SeqCst);
            async move { Err::<Value, _>(NodeError::failed("no")) }
        }),
        NodeOpts::new().cache(CachePolicy::ttl(60)),
    )?;
    g.add_edge(START, "bad")?;
    let cache = Arc::new(InMemoryCache::new());
    let app = g.compile(CompileOpts::new().cache(cache.clone()))?;
    assert!(app.invoke(json!({}), RunConfig::new()).await.is_err());
    assert!(app.invoke(json!({}), RunConfig::new()).await.is_err());
    assert_eq!(count(&fails), 2);
    assert!(cache.is_empty());
    Ok(())
}

#[tokio::test]
async fn cache_hit_is_reported_in_updates_stream() -> R {
    let mut g = StateGraph::new().last_value("out");
    g.add_node_with("n", constant(json!({"out": 1})), NodeOpts::new().cache(CachePolicy::ttl(60)))?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new().cache(Arc::new(InMemoryCache::new())))?;
    app.invoke(json!({}), RunConfig::new()).await?;
    let ev: Vec<StreamEvent> = app.stream(json!({}), RunConfig::new(), &[StreamMode::Updates], StreamOpts::default()).map(|e| e.unwrap()).collect().await;
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data(), json!({"n": {"out": 1}, "__metadata__": {"cached": true}}));
    Ok(())
}

#[tokio::test]
async fn deferred_node_runs_once_after_all_branches_settle() -> R {
    async fn run(defer: bool) -> Vec<String> {
        let mut g = StateGraph::new().reducer_with_initial("log", reducers::append, json!([]));
        for n in ["a", "b", "c", "c2", "c3"] {
            g.add_node(n, constant(json!({"log": [n]}))).unwrap();
        }
        g.add_node_with("d", constant(json!({"log": ["d"]})), NodeOpts::new().defer(defer)).unwrap();
        g.add_edge(START, "a").unwrap();
        g.add_edge("a", "b").unwrap();
        g.add_edge("a", "c").unwrap();
        g.add_edge("c", "c2").unwrap();
        g.add_edge("c2", "c3").unwrap();
        g.add_edge("b", "d").unwrap();
        g.add_edge("c3", "d").unwrap();
        let app = g.compile(CompileOpts::new()).unwrap();
        let out = app.invoke(json!({}), RunConfig::new()).await.unwrap();
        out.value["log"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect()
    }
    assert_eq!(run(false).await, ["a", "b", "c", "c2", "d", "c3", "d"], "without defer d runs once per trigger");
    assert_eq!(run(true).await, ["a", "b", "c", "c2", "c3", "d"], "deferred d runs once, last");
    Ok(())
}

#[tokio::test]
async fn failing_node_keeps_sibling_writes_and_resume_reruns_only_the_failed_one() -> R {
    let ok_runs = counter();
    let fail_once = Arc::new(AtomicBool::new(true));
    let mut g = StateGraph::new().last_value("ok_out").last_value("bad_out");
    g.add_node("ok", counting(ok_runs.clone(), json!({"ok_out": 1})))?;
    let f = fail_once.clone();
    g.add_node_fn("bad", move |_i: Value, _c: NodeCtx| {
        let f = f.clone();
        async move {
            tokio::task::yield_now().await;
            if f.swap(false, Ordering::SeqCst) { Err(NodeError::failed("boom")) } else { Ok(json!({"bad_out": 2})) }
        }
    })?;
    g.add_node("start", constant(json!({})))?;
    g.add_edge(START, "start")?.add_edge("start", "ok")?.add_edge("start", "bad")?;
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()))?;
    let err = app.invoke(json!({}), cfg("t")).await.unwrap_err();
    assert!(matches!(err, GraphError::Node { ref node, .. } if node == "bad"));
    assert_eq!(count(&ok_runs), 1);
    // the sibling's successful write is persisted as a pending write of the head checkpoint
    let head = s.get_tuple(&CheckpointConfig::new("t")).await?.unwrap();
    assert!(head.pending_writes.iter().any(|(_, c, v)| c == "ok_out" && v == &json!(1)));
    assert!(head.pending_writes.iter().any(|(_, c, _)| c == "__error__"));
    // retry the thread: only the failed task runs
    let out = app.invoke((), cfg("t")).await?;
    assert_eq!(out.value, json!({"ok_out": 1, "bad_out": 2}));
    assert_eq!(count(&ok_runs), 1, "completed sibling must not re-run");
    Ok(())
}

#[tokio::test]
async fn invalid_node_returns_and_concurrent_writes_are_errors() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node("bad", constant(json!(42)))?;
    g.add_edge(START, "bad")?;
    let app = g.compile(CompileOpts::new())?;
    let err = app.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(err.to_string().contains("Expected dict, got 42"), "{err}");

    // two parallel writers to a LastValue key
    let mut g = StateGraph::new().last_value("x");
    g.add_node("a", constant(json!({"x": 1})))?;
    g.add_node("b", constant(json!({"x": 2})))?;
    g.add_edge(START, "a")?.add_edge(START, "b")?;
    let app = g.compile(CompileOpts::new())?;
    let err = app.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(err.to_string().contains("At key 'x': Can receive only one value per step"), "{err}");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn merge_order_is_independent_of_completion_order() -> R {
    let mut g = StateGraph::new().reducer_with_initial("log", reducers::append, json!([]));
    let delays = [("n3", 5u64), ("n1", 25), ("n5", 0), ("n2", 15), ("n4", 10)];
    for (name, ms) in delays {
        g.add_node_fn(name, move |_i: Value, _c: NodeCtx| async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            Ok::<Value, NodeError>(json!({"log": [name]}))
        })?;
        g.add_edge(START, name)?;
    }
    let app = g.compile(CompileOpts::new())?;
    for _ in 0..3 {
        let out = app.invoke(json!({}), RunConfig::new()).await?;
        assert_eq!(out.value["log"], json!(["n1", "n2", "n3", "n4", "n5"]));
    }
    Ok(())
}

#[tokio::test]
async fn nodes_can_use_the_store_and_context() -> R {
    let store: Arc<dyn BaseStore> = Arc::new(InMemoryStore::new());
    let mut g = StateGraph::new().last_value("seen");
    g.add_node_fn("n", |_i: Value, ctx: NodeCtx| async move {
        let st = ctx.store().expect("store injected");
        let ns = vec!["memories".to_string(), "u1".to_string()];
        st.put(&ns, "k", json!({"fact": "likes tea"}), None).await?;
        let got = st.get(&ns, "k").await?.expect("stored");
        assert_eq!(ctx.node_name(), "n");
        assert!(ctx.remaining_steps() > 0);
        Ok::<Value, NodeError>(json!({"seen": got.value["fact"]}))
    })?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new().store(store.clone()))?;
    let out = app.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value["seen"], "likes tea");
    let found = store.search(&["memories".to_string()], SearchOptions::default()).await?;
    assert_eq!(found.len(), 1);
    Ok(())
}

#[tokio::test]
async fn typed_state_graph_round_trips_through_serde() -> R {
    #[derive(serde::Serialize, serde::Deserialize, Default, Clone, Debug)]
    struct St {
        #[serde(default)]
        count: i64,
        #[serde(default)]
        log: Vec<String>,
    }
    let mut g = StateGraph::<St>::typed().reducer("log", reducers::append);
    g.add_typed_node("inc", |s: St, _c: NodeCtx| async move { Ok::<Value, NodeError>(json!({"count": s.count + 1, "log": ["inc"]})) })?;
    g.add_edge(START, "inc")?;
    g.add_typed_conditional_edges("inc", |s: &St| if s.count < 3 { "inc" } else { END }, None)?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(serde_json::to_value(St::default())?, RunConfig::new()).await?;
    let st: St = serde_json::from_value(out.value)?;
    assert_eq!(st.count, 3);
    assert_eq!(st.log, ["inc", "inc", "inc"]);
    Ok(())
}

#[tokio::test]
async fn single_root_state_graph() -> R {
    let mut g = StateGraph::root(BinaryOperatorAggregate::from_fn(reducers::add_numbers).with_initial(json!(0)));
    g.add_node("add", constant(json!(5)))?;
    g.add_edge(START, "add")?.add_edge("add", END)?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(json!(1), RunConfig::new()).await?;
    assert_eq!(out.value, json!(6));
    Ok(())
}

#[tokio::test]
async fn messages_state_assigns_ids_replaces_and_removes() -> R {
    let mut g = StateGraph::new().messages("messages");
    g.add_node("bot", constant(json!({"messages": [{"role": "assistant", "content": "hi"}]})))?;
    g.add_node_fn("prune", |s: Value, _c: NodeCtx| async move {
        let first = s["messages"][0]["id"].as_str().unwrap().to_string();
        Ok::<Value, NodeError>(json!({"messages": [remove_message(first)]}))
    })?;
    g.add_edge(START, "bot")?.add_edge("bot", "prune")?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(json!({"messages": [{"role": "user", "content": "yo"}]}), RunConfig::new()).await?;
    let msgs = out.value["messages"].as_array().unwrap();
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0]["role"], "assistant");
    assert!(msgs[0]["id"].is_string());
    // messages use the nexura_core::Message JSON shape
    let m: nexura_core::Message = serde_json::from_value(msgs[0].clone())?;
    assert_eq!(m.text(), "hi");
    Ok(())
}

#[tokio::test]
async fn builder_validation_errors() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node("a", constant(json!({})))?;
    assert_eq!(g.add_node("a", constant(json!({}))).err().unwrap().to_string(), "Node `a` already present.");
    assert_eq!(g.add_node(START, constant(json!({}))).err().unwrap().to_string(), "Node `__start__` is reserved.");
    assert_eq!(g.add_node(END, constant(json!({}))).err().unwrap().to_string(), "Node `__end__` is reserved.");
    assert!(g.add_node("a|b", constant(json!({}))).err().unwrap().to_string().contains("'|' is a reserved character"));
    assert!(g.add_node("a:b", constant(json!({}))).is_err());
    assert_eq!(g.add_edge(END, "a").err().unwrap().to_string(), "END cannot be a start node");
    assert_eq!(g.add_edge("a", START).err().unwrap().to_string(), "START cannot be an end node");
    assert_eq!(g.add_join_edge(["a", "zz"], "a").err().unwrap().to_string(), "Need to add_node `zz` first");

    // no entrypoint
    let err = g.compile(CompileOpts::new()).err().unwrap();
    assert_eq!(err.to_string(), "Graph must have an entrypoint: add at least one edge from START to another node");
    g.add_edge(START, "a")?;
    // unknown edge source / target
    g.add_edge("ghost", "a")?;
    assert_eq!(g.compile(CompileOpts::new()).err().unwrap().to_string(), "Found edge starting at unknown node 'ghost'");

    let mut g = StateGraph::new();
    g.add_node("a", constant(json!({})))?;
    g.add_edge(START, "a")?.add_edge("a", "nowhere")?;
    assert_eq!(g.compile(CompileOpts::new()).err().unwrap().to_string(), "Found edge ending at unknown node `nowhere`");

    let mut g = StateGraph::new();
    g.add_node("a", constant(json!({})))?;
    g.add_edge(START, "a")?;
    g.add_conditional_edges("a", |_s: &Value| "x", Some(&[("x", "missing")]))?;
    assert_eq!(g.compile(CompileOpts::new()).err().unwrap().to_string(), "At 'a' node, 'condition' branch found unknown target 'missing'");
    assert!(g.add_conditional_edges("a", |_s: &Value| "x", None).err().unwrap().to_string().contains("Branch with name `condition` already exists for node `a`"));

    let mut g = StateGraph::new();
    g.add_node("a", constant(json!({})))?;
    g.add_edge(START, "a")?;
    assert_eq!(g.compile(CompileOpts::new().interrupt_before(["nope"])).err().unwrap().to_string(), "Interrupt node `nope` not found");
    Ok(())
}

#[tokio::test]
async fn compile_produces_expected_channels_and_triggers() -> R {
    let mut g = log_graph();
    g.add_node("a", constant(json!({})))?;
    g.add_node("b", constant(json!({})))?;
    g.add_node("c", constant(json!({})))?;
    g.add_node("d", constant(json!({})))?;
    g.add_edge(START, "a")?.add_edge("a", "b")?.add_edge("a", "c")?;
    g.add_join_edge(["b", "c"], "d")?;
    let app = g.compile(CompileOpts::new())?;
    let mut ch = app.channel_names();
    ch.sort();
    assert_eq!(
        ch,
        ["__pregel_tasks", "__start__", "branch:to:a", "branch:to:b", "branch:to:c", "branch:to:d", "join:b+c:d", "log", "n"]
    );
    assert_eq!(app.node_triggers("__start__").unwrap(), ["__start__"]);
    assert_eq!(app.node_triggers("d").unwrap(), ["branch:to:d", "join:b+c:d"]);
    assert_eq!(app.node_names()[0], "__start__");
    let m = app.draw_mermaid();
    assert!(m.contains("a --> b;") && m.contains("__start__ --> a;") && m.contains("b --> d;"));
    Ok(())
}

#[tokio::test]
async fn untracked_channel_is_not_persisted() -> R {
    let mut g = StateGraph::new().last_value("x").channel("handle", UntrackedValue::new(true));
    g.add_node_fn("n", |i: Value, _c: NodeCtx| async move {
        // the handle written by START is visible in memory
        assert_eq!(i["handle"], "conn");
        Ok::<Value, NodeError>(json!({"x": 1}))
    })?;
    g.add_edge(START, "n")?;
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()))?;
    app.invoke(json!({"handle": "conn"}), cfg("t")).await?;
    let all = s.list(&ListQuery::from(&CheckpointConfig::new("t")), None, None, None).await?;
    for t in &all {
        assert!(!t.checkpoint.channel_values.contains_key("handle"));
        assert!(t.pending_writes.iter().all(|(_, c, _)| c != "handle"));
    }
    Ok(())
}

#[tokio::test]
async fn step_timeout_aborts_slow_steps() -> R {
    let mut g = StateGraph::new();
    g.add_node_fn("slow", |_i: Value, _c: NodeCtx| async move {
        tokio::time::sleep(Duration::from_secs(30)).await;
        Ok::<Value, NodeError>(json!({}))
    })?;
    g.add_edge(START, "slow")?;
    let app = g.compile(CompileOpts::new().step_timeout(Duration::from_millis(30)))?;
    let err = app.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(matches!(err, GraphError::Timeout));
    Ok(())
}

#[tokio::test]
async fn no_input_on_fresh_thread_and_missing_thread_id_are_errors() -> R {
    let mut g = StateGraph::new();
    g.add_node("a", constant(json!({})))?;
    g.add_edge(START, "a")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let err = app.invoke((), cfg("fresh")).await.unwrap_err();
    assert!(matches!(err, GraphError::EmptyInput(_)), "{err}");
    let err = app.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(matches!(err, GraphError::Config(_)));
    // Command(resume) needs a checkpointer
    let app2 = {
        let mut g = StateGraph::new();
        g.add_node("a", constant(json!({})))?;
        g.add_edge(START, "a")?;
        g.compile(CompileOpts::new())?
    };
    let err = app2.invoke(Command::new().resume("x"), RunConfig::new()).await.unwrap_err();
    assert!(err.to_string().contains("Cannot use Command(resume=...) without checkpointer"));
    Ok(())
}
