//! Streaming, the functional API, checkpoint savers, durability.

mod common;

use std::sync::atomic::Ordering;
use std::sync::Arc;

use common::*;
use futures::StreamExt;
use warpra::checkpoint::{uuid6, write_idx};
use warpra::graph::reducers;
use warpra::*;
use serde_json::{json, Map, Value};

type R = Result<(), Box<dyn std::error::Error>>;

async fn collect(app: &Pregel, input: impl Into<GraphInput>, cfg: RunConfig, modes: &[StreamMode], opts: StreamOpts) -> Vec<StreamEvent> {
    app.stream(input, cfg, modes, opts).map(|e| e.unwrap()).collect().await
}

fn two_step() -> StateGraph {
    let mut g = StateGraph::new().last_value("n").reducer_with_initial("log", reducers::append, json!([]));
    g.add_node("a", constant(json!({"log": ["a"]}))).unwrap();
    g.add_node("b", constant(json!({"log": ["b"]}))).unwrap();
    g.add_edge(START, "a").unwrap();
    g.add_edge("a", "b").unwrap();
    g
}

#[tokio::test]
async fn stream_mode_ordering_matches_trace() -> R {
    let app = two_step().compile(CompileOpts::new().checkpointer(saver()))?;
    let ev = collect(&app, json!({"n": 0}), cfg("t"), &[StreamMode::Checkpoints, StreamMode::Tasks, StreamMode::Updates, StreamMode::Values], StreamOpts::default()).await;
    let seq: Vec<String> = ev
        .iter()
        .map(|e| match e {
            StreamEvent::Checkpoints { data, .. } => format!("checkpoint:{}", data["next"]),
            StreamEvent::Tasks { data, .. } => {
                if data.get("result").is_some() { format!("task_result:{}", data["name"]) } else { format!("task:{}", data["name"]) }
            }
            StreamEvent::Updates { data, .. } => format!("updates:{}", data.as_object().unwrap().keys().next().unwrap()),
            StreamEvent::Values { .. } => "values".to_string(),
            other => panic!("unexpected {other:?}"),
        })
        .collect();
    assert_eq!(
        seq,
        [
            "checkpoint:[\"__start__\"]",
            "values", // after START applied
            "checkpoint:[\"a\"]",
            "task:\"a\"",
            "updates:a",
            "task_result:\"a\"",
            "values",
            "checkpoint:[\"b\"]",
            "task:\"b\"",
            "updates:b",
            "task_result:\"b\"",
            "values",
            "checkpoint:[]",
        ]
    );
    // payload shapes
    let first = &ev[0].data();
    assert_eq!(first["metadata"]["step"], -1);
    assert_eq!(first["config"]["configurable"]["thread_id"], "t");
    assert!(first["config"]["configurable"]["checkpoint_id"].is_string());
    let task = ev.iter().find(|e| e.mode() == StreamMode::Tasks).unwrap().data();
    assert_eq!(task["triggers"], json!(["branch:to:a"]));
    assert!(task["id"].as_str().unwrap().len() == 36);
    Ok(())
}

#[tokio::test]
async fn debug_mode_wraps_checkpoints_and_tasks() -> R {
    let app = two_step().compile(CompileOpts::new().checkpointer(saver()))?;
    let ev = collect(&app, json!({"n": 0}), cfg("t"), &[StreamMode::Debug], StreamOpts::default()).await;
    let types: Vec<String> = ev.iter().map(|e| e.data()["type"].as_str().unwrap().to_string()).collect();
    assert!(types.contains(&"checkpoint".to_string()) && types.contains(&"task".to_string()) && types.contains(&"task_result".to_string()));
    assert!(ev[0].data()["timestamp"].is_string());
    Ok(())
}

#[tokio::test]
async fn custom_and_messages_streams_from_nodes() -> R {
    let mut g = StateGraph::new().messages("messages");
    g.add_node_fn("llm", |_i: Value, ctx: NodeCtx| async move {
        let w = ctx.writer();
        w.write(json!({"progress": 0.5}));
        for (i, tok) in ["Hel", "lo"].iter().enumerate() {
            ctx.stream_message(json!({"role": "assistant", "content": tok, "id": "run-1", "chunk": true, "index": i}));
        }
        Ok::<Value, NodeError>(json!({"messages": [{"role": "assistant", "content": "Hello", "id": "m-final"}]}))
    })?;
    g.add_edge(START, "llm")?;
    let app = g.compile(CompileOpts::new())?;
    let ev = collect(&app, json!({"messages": []}), RunConfig::new(), &[StreamMode::Custom, StreamMode::Messages], StreamOpts::default()).await;
    assert!(ev.iter().any(|e| matches!(e, StreamEvent::Custom { data, .. } if data["progress"] == 0.5)));
    let msgs: Vec<&StreamEvent> = ev.iter().filter(|e| e.mode() == StreamMode::Messages).collect();
    assert_eq!(msgs.len(), 3, "two token chunks plus the final message returned by the node");
    let StreamEvent::Messages { message, metadata, .. } = msgs[0] else { unreachable!() };
    assert_eq!(message["content"], "Hel");
    assert_eq!(metadata["langgraph_node"], "llm");
    assert_eq!(metadata["langgraph_step"], 1);
    let StreamEvent::Messages { message, .. } = msgs[2] else { unreachable!() };
    assert_eq!(message["content"], "Hello");
    // custom events are a no-op when the mode is not requested
    let ev = collect(&app, json!({"messages": []}), RunConfig::new(), &[StreamMode::Updates], StreamOpts::default()).await;
    assert_eq!(ev.len(), 1);
    Ok(())
}

#[tokio::test]
async fn interrupt_is_streamed_as_updates_and_values_carry_it() -> R {
    let mut g = StateGraph::new().last_value("answer");
    g.add_node_fn("ask", |_i: Value, ctx: NodeCtx| async move {
        let a = ctx.interrupt(json!("q"))?;
        Ok::<Value, NodeError>(json!({"answer": a}))
    })?;
    g.add_edge(START, "ask")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let ev = collect(&app, json!({}), cfg("t"), &[StreamMode::Updates, StreamMode::Values], StreamOpts::default()).await;
    let upd = ev.iter().find(|e| e.mode() == StreamMode::Updates).unwrap().data();
    assert_eq!(upd["__interrupt__"][0]["value"], "q");
    let last = ev.last().unwrap();
    assert_eq!(last.mode(), StreamMode::Values);
    assert_eq!(last.data()["__interrupt__"][0]["value"], "q");
    Ok(())
}

#[tokio::test]
async fn subgraph_events_carry_namespaces_only_when_requested() -> R {
    let mut sg = StateGraph::new().last_value("v");
    sg.add_node("inner", constant(json!({"v": 1})))?;
    sg.add_edge(START, "inner")?;
    let sub = sg.compile(CompileOpts::new())?;
    let mut g = StateGraph::new().last_value("v");
    g.add_node("sub", sub)?;
    g.add_edge(START, "sub")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;

    let ev = collect(&app, json!({}), cfg("a"), &[StreamMode::Updates], StreamOpts::default()).await;
    assert!(ev.iter().all(|e| e.ns().is_empty()), "no subgraph events without subgraphs=true");

    let ev = collect(&app, json!({}), cfg("b"), &[StreamMode::Updates], StreamOpts { subgraphs: true, ..Default::default() }).await;
    let nested: Vec<&StreamEvent> = ev.iter().filter(|e| !e.ns().is_empty()).collect();
    assert_eq!(nested.len(), 1);
    assert!(nested[0].ns()[0].starts_with("sub:"));
    assert_eq!(nested[0].data(), json!({"inner": {"v": 1}}));
    assert!(ev.iter().any(|e| e.ns().is_empty() && e.data().get("sub").is_some()));
    Ok(())
}

#[tokio::test]
async fn dropping_the_stream_cancels_the_run() -> R {
    let started = counter();
    let mut g = StateGraph::new();
    let s2 = started.clone();
    g.add_node_fn("slow", move |_i: Value, _c: NodeCtx| {
        s2.fetch_add(1, Ordering::SeqCst);
        async move {
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
            Ok::<Value, NodeError>(json!({}))
        }
    })?;
    g.add_edge(START, "slow")?;
    let app = g.compile(CompileOpts::new())?;
    {
        let mut s = app.stream(json!({}), RunConfig::new(), &[StreamMode::Tasks], StreamOpts::default());
        let first = s.next().await.unwrap().unwrap();
        assert_eq!(first.mode(), StreamMode::Tasks);
    } // dropped here -> aborted, the test would hang on shutdown otherwise
    assert_eq!(count(&started), 1);
    Ok(())
}

// ------------------------------------------------------------ durability

#[tokio::test]
async fn durability_exit_persists_a_single_checkpoint() -> R {
    let s = saver();
    let app = two_step().compile(CompileOpts::new().checkpointer(s.clone()))?;
    let out = app.invoke_with(json!({"n": 0}), cfg("t"), StreamOpts { durability: Durability::Exit, ..Default::default() }).await?;
    assert_eq!(out.value["log"], json!(["a", "b"]));
    let rows = s.list(&ListQuery::from(&CheckpointConfig::new("t")), None, None, None).await?;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].checkpoint.channel_values["log"], json!(["a", "b"]));
    // default durability persists every superstep
    let out = app.invoke(json!({"n": 0}), cfg("t2")).await?;
    assert_eq!(out.value["log"], json!(["a", "b"]));
    assert_eq!(s.list(&ListQuery::from(&CheckpointConfig::new("t2")), None, None, None).await?.len(), 4);
    Ok(())
}

// ------------------------------------------------------------ functional API

fn tasks(fetch_runs: Arc<std::sync::atomic::AtomicUsize>, score_runs: Arc<std::sync::atomic::AtomicUsize>) -> (TaskDef, TaskDef) {
    let fetch = TaskDef::new("fetch", move |args: Value, _c: NodeCtx| {
        fetch_runs.fetch_add(1, Ordering::SeqCst);
        async move { Ok(json!({"doc": format!("doc-{}", args["u"].as_str().unwrap_or(""))})) }
    });
    let score = TaskDef::new("score", move |args: Value, _c: NodeCtx| {
        score_runs.fetch_add(1, Ordering::SeqCst);
        async move { Ok(json!(args["doc"].as_str().unwrap_or("").len())) }
    });
    (fetch, score)
}

#[tokio::test]
async fn functional_api_resumes_without_re_executing_completed_tasks() -> R {
    let (fr, sr) = (counter(), counter());
    let (fetch, score) = tasks(fr.clone(), sr.clone());
    let wf = Entrypoint::new("wf", move |input: Value, ctx: NodeCtx| {
        let (fetch, score) = (fetch.clone(), score.clone());
        async move {
            let doc = fetch.call(&ctx, json!({"u": input["u"]})).await?;
            let ok = ctx.interrupt(json!({"doc": doc}))?;
            let s = score.call(&ctx, doc.clone()).await?;
            Ok(EntryResult::final_(json!({"score": s, "approved": ok}), ok))
        }
    })
    .checkpointer(saver())
    .build();

    let o1 = wf.invoke(json!({"u": "x"}), cfg("t")).await?;
    assert_eq!(o1.interrupts.len(), 1);
    assert_eq!(o1.interrupts[0].value["doc"]["doc"], "doc-x");
    assert_eq!(count(&fr), 1);

    let o2 = wf.invoke(Command::new().resume(true), cfg("t")).await?;
    assert!(o2.interrupts.is_empty(), "{o2:?}");
    assert_eq!(o2.value, json!({"score": 5, "approved": true}));
    assert_eq!(count(&fr), 1, "fetch finished before the interrupt and must not run again");
    assert_eq!(count(&sr), 1);
    // state: values is the __end__ value
    let st = wf.get_state(&cfg("t"), false).await?;
    assert_eq!(st.values, json!({"score": 5, "approved": true}));
    Ok(())
}

#[tokio::test]
async fn functional_api_previous_and_final_save() -> R {
    let wf = Entrypoint::new("counter", |input: Value, ctx: NodeCtx| async move {
        let prev = ctx.previous().and_then(|v| v.as_i64()).unwrap_or(0);
        let total = prev + input.as_i64().unwrap_or(0);
        Ok::<_, NodeError>(EntryResult::final_(json!(format!("total={total}")), json!(total)))
    })
    .checkpointer(saver())
    .build();
    assert_eq!(wf.invoke(json!(5), cfg("t")).await?.value, json!("total=5"));
    assert_eq!(wf.invoke(json!(3), cfg("t")).await?.value, json!("total=8"));
    // a different thread starts fresh
    assert_eq!(wf.invoke(json!(1), cfg("other")).await?.value, json!("total=1"));
    Ok(())
}

#[tokio::test]
async fn functional_tasks_run_concurrently_and_stream_updates() -> R {
    let (fr, sr) = (counter(), counter());
    let (fetch, _) = tasks(fr.clone(), sr);
    let wf = Entrypoint::new("wf", move |_input: Value, ctx: NodeCtx| {
        let fetch = fetch.clone();
        async move {
            let f1 = fetch.call(&ctx, json!({"u": "a"}));
            let f2 = fetch.call(&ctx, json!({"u": "b"}));
            let (a, b) = (f1.await?, f2.await?);
            Ok(json!([a, b]))
        }
    })
    .build();
    let ev = collect(&wf, json!(null), RunConfig::new(), &[StreamMode::Updates], StreamOpts::default()).await;
    let names: Vec<String> = ev.iter().map(|e| e.data().as_object().unwrap().keys().next().unwrap().clone()).collect();
    assert_eq!(names.iter().filter(|n| *n == "fetch").count(), 2);
    assert_eq!(names.last().unwrap(), "wf");
    let last = ev.last().unwrap().data();
    assert_eq!(last["wf"], json!([{"doc": "doc-a"}, {"doc": "doc-b"}]));
    Ok(())
}

#[tokio::test]
async fn functional_task_retry_and_cache() -> R {
    let attempts = counter();
    let a2 = attempts.clone();
    let flaky = TaskDef::new("flaky", move |_a: Value, _c: NodeCtx| {
        let n = a2.fetch_add(1, Ordering::SeqCst);
        async move { if n < 1 { Err(NodeError::transient("t")) } else { Ok(json!("ok")) } }
    })
    .retry(RetryPolicy { initial_interval: 0.001, backoff_factor: 1.0, max_interval: 0.01, max_attempts: 3, jitter: false, retry_on: RetryOn::Default })
    .cache(CachePolicy::ttl(60));
    let wf = Entrypoint::new("wf", move |_i: Value, ctx: NodeCtx| {
        let t = flaky.clone();
        async move { t.call(&ctx, json!({"k": 1})).await }
    })
    .cache(Arc::new(InMemoryCache::new()))
    .build();
    assert_eq!(wf.invoke(json!(null), RunConfig::new()).await?.value, json!("ok"));
    assert_eq!(count(&attempts), 2);
    // second invocation hits the cache
    assert_eq!(wf.invoke(json!(null), RunConfig::new()).await?.value, json!("ok"));
    assert_eq!(count(&attempts), 2);
    Ok(())
}

// ------------------------------------------------------------ savers

fn meta(step: i64, source: CheckpointSource, extra: &[(&str, Value)]) -> CheckpointMetadata {
    let mut m = Map::new();
    for (k, v) in extra {
        m.insert((*k).to_string(), v.clone());
    }
    CheckpointMetadata { source: Some(source), step, parents: Default::default(), extra: m }
}

fn cp(step: i64) -> Checkpoint {
    let mut c = Checkpoint::empty();
    c.id = uuid6(step);
    c.channel_values.insert("n".into(), json!(step));
    c.channel_versions.insert("n".into(), Version::next(None));
    c
}

#[tokio::test]
async fn saver_put_get_list_filter_before_limit() -> R {
    let s = InMemorySaver::new();
    let base = CheckpointConfig::new("t1");
    let mut parent: Option<String> = None;
    let mut ids = Vec::new();
    for step in 0..5 {
        let c = cp(step);
        let src = if step == 0 { CheckpointSource::Input } else { CheckpointSource::Loop };
        let put_cfg = CheckpointConfig { checkpoint_id: parent.clone(), ..base.clone() };
        let out = s.put(&put_cfg, &c, &meta(step, src, &[("user", json!(if step % 2 == 0 { "even" } else { "odd" }))]), &Default::default()).await?;
        assert_eq!(out.checkpoint_id.as_deref(), Some(c.id.as_str()));
        parent = Some(c.id.clone());
        ids.push(c.id);
    }
    // other thread and other namespace
    s.put(&CheckpointConfig::new("t2"), &cp(0), &meta(0, CheckpointSource::Input, &[]), &Default::default()).await?;
    s.put(&base.clone().with_ns("child:1"), &cp(0), &meta(0, CheckpointSource::Loop, &[]), &Default::default()).await?;

    // get_tuple: latest by default, specific id, missing -> None
    let latest = s.get_tuple(&base).await?.unwrap();
    assert_eq!(latest.config.checkpoint_id.as_deref(), Some(ids[4].as_str()));
    assert_eq!(latest.parent_config.unwrap().checkpoint_id.as_deref(), Some(ids[3].as_str()));
    let first = s.get_tuple(&base.clone().with_id(ids[0].clone())).await?.unwrap();
    assert!(first.parent_config.is_none());
    assert_eq!(first.checkpoint.channel_values["n"], 0);
    assert!(s.get_tuple(&base.clone().with_id("nope")).await?.is_none());
    assert!(s.get_tuple(&CheckpointConfig::new("ghost")).await?.is_none());
    assert!(s.get_tuple(&base.clone().with_ns("other")).await?.is_none());

    // list: newest first, namespace pinned
    let all = s.list(&ListQuery::from(&base), None, None, None).await?;
    assert_eq!(all.iter().map(|t| t.metadata.step).collect::<Vec<_>>(), [4, 3, 2, 1, 0]);
    // across threads/namespaces when no config is given
    assert_eq!(s.list(&ListQuery::default(), None, None, None).await?.len(), 7);
    // filter on metadata keys
    let mut f = Map::new();
    f.insert("step".into(), json!(2));
    assert_eq!(s.list(&ListQuery::from(&base), Some(&f), None, None).await?.len(), 1);
    let mut f = Map::new();
    f.insert("source".into(), json!("input"));
    assert_eq!(s.list(&ListQuery::from(&base), Some(&f), None, None).await?.len(), 1);
    let mut f = Map::new();
    f.insert("user".into(), json!("even"));
    f.insert("source".into(), json!("loop"));
    assert_eq!(s.list(&ListQuery::from(&base), Some(&f), None, None).await?.iter().map(|t| t.metadata.step).collect::<Vec<_>>(), [4, 2]);
    let mut f = Map::new();
    f.insert("user".into(), json!("nobody"));
    assert!(s.list(&ListQuery::from(&base), Some(&f), None, None).await?.is_empty());
    // before / limit / both
    let before = base.clone().with_id(ids[3].clone());
    assert_eq!(s.list(&ListQuery::from(&base), None, Some(&before), None).await?.iter().map(|t| t.metadata.step).collect::<Vec<_>>(), [2, 1, 0]);
    assert_eq!(s.list(&ListQuery::from(&base), None, None, Some(2)).await?.len(), 2);
    assert_eq!(s.list(&ListQuery::from(&base), None, Some(&before), Some(1)).await?.len(), 1);
    // checkpoint_id in config restricts to that id
    assert_eq!(s.list(&ListQuery::from(&base.clone().with_id(ids[1].clone())), None, None, None).await?.len(), 1);

    // delete_thread removes every namespace of the thread only
    s.delete_thread("t1").await?;
    assert!(s.list(&ListQuery::from(&base), None, None, None).await?.is_empty());
    assert!(s.list(&ListQuery::from(&base.clone().with_ns("child:1")), None, None, None).await?.is_empty());
    assert_eq!(s.list(&ListQuery::from(&CheckpointConfig::new("t2")), None, None, None).await?.len(), 1);
    s.delete_thread("never-existed").await?;
    Ok(())
}

#[tokio::test]
async fn saver_put_writes_semantics() -> R {
    let s = InMemorySaver::new();
    let base = CheckpointConfig::new("t");
    let c = cp(0);
    s.put(&base, &c, &meta(0, CheckpointSource::Input, &[]), &Default::default()).await?;
    let at = base.clone().with_id(c.id.clone());

    // regular writes are insert-or-ignore (idempotent)
    s.put_writes(&at, &[("a".into(), json!(1)), ("b".into(), json!(2))], "task-1", "~__pregel_pull, x").await?;
    s.put_writes(&at, &[("a".into(), json!("changed"))], "task-1", "~__pregel_pull, x").await?;
    // special channels replace
    s.put_writes(&at, &[("__interrupt__".into(), json!(["first"]))], "task-1", "~__pregel_pull, x").await?;
    s.put_writes(&at, &[("__interrupt__".into(), json!(["second"]))], "task-1", "~__pregel_pull, x").await?;
    // ordering: by (task_path, task_id, idx); pathless writes sort first
    s.put_writes(&at, &[("z".into(), json!(0))], "task-0", "~__pregel_pull, a").await?;
    s.put_writes(&at, &[("early".into(), json!(0))], "task-9", "").await?;
    let t = s.get_tuple(&at).await?.unwrap();
    let order: Vec<(String, String)> = t.pending_writes.iter().map(|(task, ch, _)| (task.clone(), ch.clone())).collect();
    assert_eq!(order[0], ("task-9".to_string(), "early".to_string()));
    assert_eq!(order[1], ("task-0".to_string(), "z".to_string()));
    let task1: Vec<&(String, String, Value)> = t.pending_writes.iter().filter(|w| w.0 == "task-1").collect();
    assert_eq!(task1.len(), 3);
    assert_eq!(task1.iter().find(|w| w.1 == "a").unwrap().2, json!(1));
    assert_eq!(task1.iter().find(|w| w.1 == "__interrupt__").unwrap().2, json!(["second"]));
    // writes belong to their checkpoint id
    let c2 = cp(1);
    s.put(&at, &c2, &meta(1, CheckpointSource::Loop, &[]), &Default::default()).await?;
    assert!(s.get_tuple(&base).await?.unwrap().pending_writes.is_empty());
    assert!(s.put_writes(&base, &[("a".into(), json!(1))], "t", "").await.is_err(), "needs checkpoint_id");
    // the fixed indexes
    assert_eq!(write_idx("__error__", 5), -1);
    assert_eq!(write_idx("__interrupt__", 5), -3);
    assert_eq!(write_idx("__resume__", 5), -4);
    assert_eq!(write_idx("x", 5), 5);
    Ok(())
}

#[test]
fn uuid6_ids_sort_chronologically_and_parse() {
    let ids: Vec<String> = (0..200).map(uuid6).collect();
    let mut sorted = ids.clone();
    sorted.sort();
    assert_eq!(ids, sorted, "strictly increasing as strings");
    let u = uuid::Uuid::parse_str(&ids[0]).unwrap();
    assert_eq!(u.get_version_num(), 6);
}

#[test]
fn serde_tags_round_trip() {
    let s = JsonSerde;
    for v in [json!(null), json!({"a": [1, 2, {"b": null}]}), json!("x"), json!({"$bytes": "AQID"})] {
        let (tag, bytes) = s.dumps_typed(&v).unwrap();
        assert_eq!(s.loads_typed(&tag, &bytes).unwrap(), v);
    }
    assert_eq!(s.dumps_typed(&json!(null)).unwrap().0, "null");
    assert_eq!(s.dumps_typed(&json!({"$bytes": "AQID"})).unwrap(), ("bytes".to_string(), vec![1, 2, 3]));
    assert_eq!(s.dumps_typed(&json!(1)).unwrap().0, "json");
    assert!(s.loads_typed("pickle", b"x").is_err());
}

#[test]
fn version_ordering_and_checkpoint_metadata_filtering() {
    let v1 = Version::next(None);
    let v2 = Version::next(Some(&v1));
    assert!(v2 > v1 && v1 > Version::null());
    assert_eq!(v2.int_part(), 2);
    let m = meta(3, CheckpointSource::Loop, &[("k", json!("v"))]);
    let mut f = Map::new();
    f.insert("k".into(), json!("v"));
    f.insert("step".into(), json!(3));
    assert!(m.matches(&f));
    f.insert("source".into(), json!("update"));
    assert!(!m.matches(&f));
}
