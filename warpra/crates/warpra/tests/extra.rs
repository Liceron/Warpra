//! Regression and surface-coverage tests: panics, resume bookkeeping, builder helpers, reducers.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use common::*;
use warpra::graph::reducers;
use warpra::*;
use serde_json::{json, Value};

type R = Result<(), Box<dyn std::error::Error>>;

#[tokio::test]
async fn a_panicking_node_fails_the_run_instead_of_being_a_no_op() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node_fn("boom", |_i: Value, _c: NodeCtx| async move {
        if true {
            panic!("kaboom");
        }
        Ok::<Value, NodeError>(json!({}))
    })?;
    g.add_edge(START, "boom")?;
    let app = g.compile(CompileOpts::new())?;
    let err = app.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(matches!(&err, GraphError::Node { node, .. } if node == "boom"), "{err}");
    assert!(err.to_string().contains("kaboom"));
    Ok(())
}

#[tokio::test]
async fn interrupt_inside_a_functional_task_resumes_with_a_plain_command() -> R {
    let asker = TaskDef::new("asker", |_a: Value, ctx: NodeCtx| async move {
        let v = ctx.interrupt(json!("inside task"))?;
        Ok(v)
    });
    let wf = Entrypoint::new("wf", move |_i: Value, ctx: NodeCtx| {
        let asker = asker.clone();
        async move {
            let answer = asker.call(&ctx, json!(null)).await?;
            Ok(json!({"got": answer}))
        }
    })
    .checkpointer(saver())
    .build();
    let o = wf.invoke(json!(null), cfg("t")).await?;
    assert_eq!(o.interrupts.len(), 1, "{o:?}");
    let o = wf.invoke(Command::new().resume("hello"), cfg("t")).await?;
    assert!(o.interrupts.is_empty(), "{o:?}");
    assert_eq!(o.value, json!({"got": "hello"}));
    Ok(())
}

#[tokio::test]
async fn an_answer_consumed_before_a_failure_is_not_asked_again() -> R {
    let fail = Arc::new(AtomicBool::new(true));
    let asks = counter();
    let mut g = StateGraph::new().last_value("answer");
    let (f2, a2) = (fail.clone(), asks.clone());
    g.add_node_fn("n", move |_i: Value, ctx: NodeCtx| {
        let (f, a) = (f2.clone(), a2.clone());
        async move {
            let v = ctx.interrupt_as::<String>(json!("name?"))?;
            a.fetch_add(1, Ordering::SeqCst);
            if f.swap(false, Ordering::SeqCst) {
                return Err(NodeError::failed("flaky after the human answered"));
            }
            Ok(json!({"answer": v}))
        }
    })?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    assert_eq!(app.invoke(json!({}), cfg("t")).await?.interrupts.len(), 1);
    assert!(app.invoke(Command::new().resume("Ann"), cfg("t")).await.is_err());
    let out = app.invoke((), cfg("t")).await?;
    assert!(out.interrupts.is_empty(), "the saved answer must be replayed, not asked again: {out:?}");
    assert_eq!(out.value["answer"], "Ann");
    Ok(())
}

#[tokio::test]
async fn builder_helpers_sequence_entry_finish_defaults_and_schemas() -> R {
    // add_sequence + set_entry_point + set_finish_point
    let mut g = StateGraph::new().reducer_with_initial("log", reducers::append, json!([]));
    g.add_sequence(vec![
        ("one".to_string(), boxed(constant(json!({"log": ["1"]})))),
        ("two".to_string(), boxed(constant(json!({"log": ["2"]})))),
        ("three".to_string(), boxed(constant(json!({"log": ["3"]})))),
    ])?;
    g.set_entry_point("one")?.set_finish_point("three")?;
    let app = g.compile(CompileOpts::new())?;
    assert_eq!(app.invoke(json!({}), RunConfig::new()).await?.value["log"], json!(["1", "2", "3"]));

    // set_conditional_entry_point
    let mut g = StateGraph::new().last_value("go").last_value("hit");
    g.add_node("left", constant(json!({"hit": "left"})))?;
    g.add_node("right", constant(json!({"hit": "right"})))?;
    g.set_conditional_entry_point(|s: &Value| if s["go"] == "l" { "left" } else { "right" }, None)?;
    let app = g.compile(CompileOpts::new())?;
    assert_eq!(app.invoke(json!({"go": "r"}), RunConfig::new()).await?.value["hit"], "right");

    // set_node_defaults: default retry policy applies to nodes without their own
    let attempts = counter();
    let a2 = attempts.clone();
    let mut g = StateGraph::new().last_value("ok");
    g.set_node_defaults(
        vec![RetryPolicy { initial_interval: 0.001, backoff_factor: 1.0, max_interval: 0.01, max_attempts: 3, jitter: false, retry_on: RetryOn::Always }],
        None,
    );
    g.add_node_fn("flaky", move |_i: Value, _c: NodeCtx| {
        let n = a2.fetch_add(1, Ordering::SeqCst);
        async move { if n < 2 { Err(NodeError::failed("x")) } else { Ok(json!({"ok": true})) } }
    })?;
    g.add_edge(START, "flaky")?;
    assert!(g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.is_ok());
    assert_eq!(count(&attempts), 3);

    // input schema keys filter START; node input keys filter the node input; output keys filter the result
    let mut g = StateGraph::new().last_value("a").last_value("b").last_value("secret").input_keys(["a", "b"]).output_keys(["a", "seen"]).last_value("seen");
    g.add_node_with(
        "n",
        node_fn(|i: Value, _c: NodeCtx| async move { Ok::<Value, NodeError>(json!({"seen": i})) }),
        NodeOpts::new().input_keys(["a"]),
    )?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new())?;
    let out = app.invoke(json!({"a": 1, "b": 2, "secret": 3}), RunConfig::new()).await?;
    assert_eq!(out.value, json!({"a": 1, "seen": {"a": 1}}), "secret was not copied by START, b filtered by output keys");
    // per-call output override
    let out = app.invoke_with(json!({"a": 1, "b": 2}), RunConfig::new(), StreamOpts { output_keys: Some(Keys::One("b".into())), ..Default::default() }).await?;
    assert_eq!(out.value, json!(2));
    // metadata is attached to tasks
    let mut g = StateGraph::new().last_value("m");
    g.add_node_with(
        "n",
        node_fn(|_i: Value, ctx: NodeCtx| async move { Ok::<Value, NodeError>(json!({"m": [ctx.metadata()["team"].clone(), ctx.metadata()["langgraph_node"].clone()]})) }),
        NodeOpts::new().metadata("team", "blue"),
    )?;
    g.add_edge(START, "n")?;
    let out = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value["m"], json!(["blue", "n"]));
    Ok(())
}

#[test]
fn builtin_reducers() {
    assert_eq!(reducers::merge_objects(json!({"a": 1, "b": 2}), json!({"b": 3, "c": 4})).unwrap(), json!({"a": 1, "b": 3, "c": 4}));
    assert!(reducers::merge_objects(json!(1), json!({})).is_err());
    assert_eq!(reducers::max_value(json!(3), json!(5)).unwrap(), json!(5));
    assert_eq!(reducers::min_value(json!(3), json!(5)).unwrap(), json!(3));
    assert!(reducers::max_value(json!("a"), json!(1)).is_err());
    assert_eq!(reducers::add_numbers(json!(1), json!(2)).unwrap(), json!(3));
    assert_eq!(reducers::add_numbers(json!(1.5), json!(2)).unwrap(), json!(3.5));
    assert!(reducers::add_numbers(json!("x"), json!(2)).is_err());
    assert_eq!(reducers::append(json!([1]), json!(2)).unwrap(), json!([1, 2]));
    assert_eq!(reducers::extend(json!([1]), json!([2, 3])).unwrap(), json!([1, 2, 3]));
    assert_eq!(reducers::replace(json!(1), json!(2)).unwrap(), json!(2));
}

#[tokio::test]
async fn overwrite_bypasses_the_reducer_through_a_graph() -> R {
    let mut g = StateGraph::new().reducer_with_initial("log", reducers::append, json!([]));
    g.add_node("a", constant(json!({"log": ["a"]})))?;
    g.add_node("reset", constant(json!({"log": Overwrite(json!(["fresh"])).to_value()})))?;
    g.add_node("b", constant(json!({"log": ["b"]})))?;
    g.add_edge(START, "a")?.add_edge("a", "reset")?.add_edge("reset", "b")?;
    let out = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(out.value["log"], json!(["fresh", "b"]));

    // two overwrites in one superstep are an error
    let mut g = StateGraph::new().reducer_with_initial("log", reducers::append, json!([]));
    g.add_node("x", constant(json!({"log": Overwrite(json!([1])).to_value()})))?;
    g.add_node("y", constant(json!({"log": Overwrite(json!([2])).to_value()})))?;
    g.add_edge(START, "x")?.add_edge(START, "y")?;
    let err = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(err.to_string().contains("Can receive only one Overwrite value per super-step"));

    // message channels leave overwrite markers untouched
    let mut v = Overwrite(json!([{"role": "user", "content": "x"}])).to_value();
    ensure_ids(&mut v);
    assert_eq!(Overwrite::detect(&v), Some(json!([{"role": "user", "content": "x"}])));
    Ok(())
}

fn ensure_ids(v: &mut Value) {
    warpra::graph::ensure_message_ids(v);
}

#[tokio::test]
async fn retry_on_kinds_and_node_error_classification() -> R {
    let attempts = counter();
    let a2 = attempts.clone();
    let mut g = StateGraph::new().last_value("ok");
    g.add_node_with(
        "n",
        node_fn(move |_i: Value, _c: NodeCtx| {
            let n = a2.fetch_add(1, Ordering::SeqCst);
            async move { if n < 1 { Err(NodeError::validation("bad")) } else { Ok(json!({"ok": 1})) } }
        }),
        NodeOpts::new().retry(RetryPolicy {
            initial_interval: 0.001,
            backoff_factor: 1.0,
            max_interval: 0.01,
            max_attempts: 3,
            jitter: false,
            retry_on: RetryOn::Kinds(vec![ErrorKind::Validation]),
        }),
    )?;
    g.add_edge(START, "n")?;
    g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await?;
    assert_eq!(count(&attempts), 2);
    assert_eq!(NodeError::transient("x").kind(), ErrorKind::Transient);
    // nexura-core errors map: retryable provider errors are transient, others are logic failures
    let e: NodeError = nexura_core::NexuraError::Http("down".into()).into();
    assert_eq!(e.kind(), ErrorKind::Transient);
    let e: NodeError = nexura_core::NexuraError::NotFound("x".into()).into();
    assert_eq!(e.kind(), ErrorKind::Failed);
    Ok(())
}

#[tokio::test]
async fn multibyte_invalid_returns_do_not_panic_in_error_messages() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node("bad", constant(json!("é".repeat(200))))?;
    g.add_edge(START, "bad")?;
    let err = g.compile(CompileOpts::new())?.invoke(json!({}), RunConfig::new()).await.unwrap_err();
    assert!(err.to_string().contains("Expected dict"));
    Ok(())
}

#[tokio::test]
async fn exit_durability_persists_on_interrupt_too() -> R {
    let s = saver();
    let mut g = StateGraph::new().last_value("answer");
    g.add_node_fn("ask", |_i: Value, ctx: NodeCtx| async move {
        let a = ctx.interrupt(json!("q"))?;
        Ok::<Value, NodeError>(json!({"answer": a}))
    })?;
    g.add_edge(START, "ask")?;
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()))?;
    let opts = StreamOpts { durability: Durability::Exit, ..Default::default() };
    let o = app.invoke_with(json!({}), cfg("t"), opts.clone()).await?;
    assert_eq!(o.interrupts.len(), 1);
    let rows = s.list(&ListQuery::thread("t"), None, None, None).await?;
    assert_eq!(rows.len(), 1);
    assert!(rows[0].pending_writes.iter().any(|(_, c, _)| c == "__interrupt__"));
    let o = app.invoke_with(Command::new().resume("A"), cfg("t"), opts).await?;
    assert_eq!(o.value["answer"], "A");
    Ok(())
}

#[tokio::test]
async fn persistent_subgraph_accumulates_state_across_calls() -> R {
    let mut sg = StateGraph::new().reducer_with_initial("hist", reducers::append, json!([]));
    sg.add_node_fn("rec", |i: Value, _c: NodeCtx| async move {
        let n = i["hist"].as_array().map_or(0, Vec::len);
        Ok::<Value, NodeError>(json!({"hist": [n]}))
    })?;
    sg.add_edge(START, "rec")?;
    let sub = sg.compile(CompileOpts::new().checkpointer_mode(CheckpointerMode::Persistent))?;
    let mut g = StateGraph::new().last_value("seen");
    g.add_node("sub", sub)?;
    g.add_edge(START, "sub")?;
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()))?;
    app.invoke(json!({}), cfg("t")).await?;
    let sub_cfg = cfg("t").with_checkpoint_ns("sub");
    assert_eq!(app.get_state(&sub_cfg, false).await?.values["hist"], json!([0]));
    app.invoke(json!({}), cfg("t")).await?;
    assert_eq!(app.get_state(&sub_cfg, false).await?.values["hist"], json!([0, 1]), "second call sees the first call's state");
    // all namespaces of a thread are listed when no namespace is given
    let all = s.list(&ListQuery::thread("t"), None, None, None).await?;
    assert!(all.iter().any(|t| t.config.checkpoint_ns.is_empty()));
    assert!(all.iter().any(|t| t.config.checkpoint_ns == "sub"));
    let root_only = s.list(&ListQuery::thread("t").with_ns(""), None, None, None).await?;
    assert!(root_only.iter().all(|t| t.config.checkpoint_ns.is_empty()));
    assert!(root_only.len() < all.len());
    Ok(())
}

#[tokio::test]
async fn task_clear_cache_and_stream_namespaces_of_calls() -> R {
    let runs = counter();
    let r2 = runs.clone();
    let t = TaskDef::new("t", move |_a: Value, _c: NodeCtx| {
        r2.fetch_add(1, Ordering::SeqCst);
        async move { Ok(json!(1)) }
    })
    .cache(CachePolicy::ttl(60));
    let cache = Arc::new(InMemoryCache::new());
    let t2 = t.clone();
    let wf = Entrypoint::new("wf", move |_i: Value, ctx: NodeCtx| {
        let t = t2.clone();
        async move { t.call(&ctx, json!({"k": 1})).await }
    })
    .cache(cache.clone())
    .build();
    wf.invoke(json!(null), RunConfig::new()).await?;
    wf.invoke(json!(null), RunConfig::new()).await?;
    assert_eq!(count(&runs), 1);
    t.clear_cache(cache.as_ref()).await;
    assert!(cache.is_empty());
    wf.invoke(json!(null), RunConfig::new()).await?;
    assert_eq!(count(&runs), 2);
    Ok(())
}

#[tokio::test]
async fn entrypoint_nested_ns_and_task_ids_are_deterministic_across_replays() -> R {
    // the same task, called at the same index from the same checkpoint, gets the same id
    let ids = Arc::new(parking_lot_free::Ids::default());
    let ids2 = ids.clone();
    let t = TaskDef::new("t", move |_a: Value, ctx: NodeCtx| {
        ids2.push(ctx.task_id().to_string(), ctx.checkpoint_ns().to_string());
        async move { Ok(json!(1)) }
    });
    let wf = Entrypoint::new("wf", move |_i: Value, ctx: NodeCtx| {
        let t = t.clone();
        async move {
            t.call(&ctx, json!(1)).await?;
            let _ = ctx.interrupt(json!("pause"))?;
            Ok(json!("done"))
        }
    })
    .checkpointer(saver())
    .build();
    wf.invoke(json!(null), cfg("t")).await?;
    let first = ids.take();
    assert_eq!(first.len(), 1);
    assert!(first[0].1.contains("|t:"), "call task ns is `<caller ns>|name:id`: {}", first[0].1);
    wf.invoke(Command::new().resume(1), cfg("t")).await?;
    assert!(ids.take().is_empty(), "the task id from the first run was found in the saved writes");
    Ok(())
}

mod parking_lot_free {
    use std::sync::Mutex;
    #[derive(Default)]
    pub struct Ids(Mutex<Vec<(String, String)>>);
    impl Ids {
        pub fn push(&self, a: String, b: String) {
            self.0.lock().unwrap().push((a, b));
        }
        pub fn take(&self) -> Vec<(String, String)> {
            std::mem::take(&mut *self.0.lock().unwrap())
        }
    }
}
