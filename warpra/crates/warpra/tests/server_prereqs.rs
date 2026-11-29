//! Engine prerequisites of the LangGraph server: drawing JSON, subgraph access, schemas, cooperative cancellation.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::*;
use futures::StreamExt;
use warpra::*;
use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;

type R = Result<(), Box<dyn std::error::Error>>;

fn ids(g: &GraphJson) -> Vec<&str> {
    g.nodes.iter().map(|n| n.id.as_str()).collect()
}

fn edges(g: &GraphJson) -> Vec<(&str, &str, bool, Option<&str>)> {
    g.edges.iter().map(|e| (e.source.as_str(), e.target.as_str(), e.conditional, e.data.as_deref())).collect()
}

fn linear() -> Result<Pregel, GraphError> {
    let mut g = StateGraph::new().last_value("x");
    g.add_node("a", constant(json!({"x": 1})))?;
    g.add_node("b", constant(json!({"x": 2})))?;
    g.add_edge(START, "a")?.add_edge("a", "b")?.add_edge("b", END)?;
    g.compile(CompileOpts::new())
}

fn with_subgraph() -> Result<Pregel, GraphError> {
    let mut inner = StateGraph::new().last_value("x");
    inner.add_node("x1", constant(json!({"x": 1})))?;
    inner.add_node("x2", constant(json!({"x": 2})))?;
    inner.add_edge(START, "x1")?.add_edge("x1", "x2")?.add_edge("x2", END)?;
    let mut mid = StateGraph::new().last_value("x");
    mid.add_node("deep", inner.compile(CompileOpts::new())?)?;
    mid.add_edge(START, "deep")?.add_edge("deep", END)?;
    let mut outer = StateGraph::new().last_value("x");
    outer.add_node("pre", constant(json!({"x": 0})))?;
    outer.add_node("sub", mid.compile(CompileOpts::new())?)?;
    outer.add_edge(START, "pre")?.add_edge("pre", "sub")?.add_edge("sub", END)?;
    outer.compile(CompileOpts::new())
}

#[test]
fn graph_json_linear() -> R {
    let app = linear()?;
    let g = app.get_graph(None);
    assert_eq!(ids(&g), ["__start__", "a", "b", "__end__"]);
    assert_eq!(edges(&g), [("__start__", "a", false, None), ("a", "b", false, None), ("b", "__end__", false, None)]);
    let v = g.to_value();
    assert_eq!(v["nodes"][0], json!({"id": "__start__", "type": "schema", "data": "__start__"}));
    assert_eq!(v["nodes"][1], json!({"id": "a", "type": "runnable", "data": {"id": ["nexura", "graph", "node"], "name": "a"}}));
    assert_eq!(v["edges"][0], json!({"source": "__start__", "target": "a", "conditional": false}));
    assert_eq!(app.graph_def().nodes, ["a", "b"]);
    assert_eq!(app.get_graph(Some(0)), g, "xray 0 is the plain drawing");
    Ok(())
}

#[test]
fn graph_json_conditional_and_interrupt_markers() -> R {
    let mut g = StateGraph::new().last_value("x");
    g.add_node_with("start", constant(json!({"x": 1})), NodeOpts::new().metadata("k", "v"))?;
    g.add_node("left", constant(json!({})))?;
    g.add_node("right", constant(json!({})))?;
    g.add_edge(START, "start")?;
    g.add_conditional_edges("start", |_s: &Value| "go_left", Some(&[("go_left", "left"), ("right", "right"), ("stop", END)]))?;
    g.add_edge("left", END)?.add_edge("right", END)?;
    let app = g.compile(CompileOpts::new().interrupt_before(["left"]).interrupt_after(["left"]))?;
    let d = app.get_graph(None);
    assert_eq!(ids(&d), ["__start__", "start", "left", "right", "__end__"]);
    let e = edges(&d);
    assert!(e.contains(&("start", "left", true, Some("go_left"))));
    assert!(e.contains(&("start", "right", true, None)), "label equal to the target carries no data: {e:?}");
    assert!(e.contains(&("start", "__end__", true, Some("stop"))));
    assert!(e.contains(&("left", "__end__", false, None)));
    let v = d.to_value();
    assert_eq!(v["nodes"][1]["metadata"], json!({"k": "v"}));
    assert_eq!(v["nodes"][2]["metadata"], json!({"__interrupt": "before,after"}));
    assert!(v["nodes"][3].get("metadata").is_none());
    Ok(())
}

#[test]
fn graph_json_xray_expands_subgraphs() -> R {
    let app = with_subgraph()?;
    let flat = app.get_graph(None);
    assert_eq!(ids(&flat), ["__start__", "pre", "sub", "__end__"]);

    let x1 = app.get_graph(Some(1));
    assert_eq!(ids(&x1), ["__start__", "pre", "sub:deep", "__end__"], "depth 1 expands `sub` once, `deep` stays a node");
    assert_eq!(edges(&x1), [("__start__", "pre", false, None), ("pre", "sub:deep", false, None), ("sub:deep", "__end__", false, None)]);

    let x2 = app.get_graph(Some(2));
    assert_eq!(ids(&x2), ["__start__", "pre", "sub:deep:x1", "sub:deep:x2", "__end__"]);
    assert_eq!(
        edges(&x2),
        [("__start__", "pre", false, None), ("pre", "sub:deep:x1", false, None), ("sub:deep:x2", "__end__", false, None), ("sub:deep:x1", "sub:deep:x2", false, None)]
    );
    assert_eq!(app.get_graph(Some(u32::MAX)), x2, "unlimited depth");
    Ok(())
}

#[test]
fn subgraph_lookup() -> R {
    let app = with_subgraph()?;
    let names = |v: Vec<(String, Pregel)>| v.into_iter().map(|(n, _)| n).collect::<Vec<_>>();
    assert_eq!(names(app.get_subgraphs(None, false)), ["sub"]);
    assert_eq!(names(app.get_subgraphs(None, true)), ["sub", "sub|deep"]);
    assert_eq!(names(app.get_subgraphs(Some("sub"), false)), ["sub"]);
    assert!(app.get_subgraphs(Some("sub|deep"), false).is_empty(), "a nested namespace needs recurse");
    let deep = app.get_subgraphs(Some("sub|deep"), true);
    assert_eq!(names(deep.clone()), ["sub|deep"]);
    assert!(deep[0].1.node_names().contains(&"x1".to_string()));
    assert!(app.get_subgraphs(Some("pre"), true).is_empty());
    assert!(app.get_subgraphs(Some("nope"), true).is_empty());
    assert!(app.find_subgraph("sub|deep").is_some());
    assert!(app.find_subgraph("pre").is_none());
    Ok(())
}

#[test]
fn schemas_round_trip() -> R {
    assert_eq!(linear()?.schemas(), GraphSchemas::default());
    let mut g = StateGraph::new().last_value("x");
    g.add_node("a", constant(json!({"x": 1})))?;
    g.add_edge(START, "a")?.add_edge("a", END)?;
    g.set_input_schema(json!({"type": "object", "properties": {"x": {"type": "integer"}}}))
        .set_output_schema(json!({"title": "Out"}))
        .set_state_schema(json!({"title": "State"}))
        .set_config_schema_json(json!({"title": "Config"}))
        .set_context_schema_json(json!({"title": "Context"}));
    let s = g.compile(CompileOpts::new())?.schemas();
    assert_eq!(s.input, Some(json!({"type": "object", "properties": {"x": {"type": "integer"}}})));
    assert_eq!(s.output, Some(json!({"title": "Out"})));
    assert_eq!(s.state, Some(json!({"title": "State"})));
    assert_eq!(s.config, Some(json!({"title": "Config"})));
    assert_eq!(s.context, Some(json!({"title": "Context"})));
    Ok(())
}

/// `a -> b -> c`; `b` cancels the token while it runs.
fn cancelling(token: CancellationToken) -> Result<Pregel, GraphError> {
    let mut g = StateGraph::new().last_value("x").reducer_with_initial("log", warpra::graph::reducers::append, json!([]));
    g.add_node("a", constant(json!({"log": ["a"]})))?;
    let t = token.clone();
    g.add_node_fn("b", move |_s: Value, _c: NodeCtx| {
        let t = t.clone();
        async move {
            t.cancel();
            Ok::<Value, NodeError>(json!({"log": ["b"]}))
        }
    })?;
    g.add_node("c", constant(json!({"log": ["c"]})))?;
    g.add_edge(START, "a")?.add_edge("a", "b")?.add_edge("b", "c")?.add_edge("c", END)?;
    g.compile(CompileOpts::new().checkpointer(saver()))
}

#[tokio::test]
async fn cancel_stops_between_supersteps_and_resumes() -> R {
    let token = CancellationToken::new();
    let app = cancelling(token.clone())?;
    let opts = StreamOpts { cancel: Some(token.clone()), ..Default::default() };
    let err = app.invoke_with(json!({}), cfg("t"), opts).await.unwrap_err();
    assert!(matches!(err, GraphError::Cancelled), "{err:?}");

    // the superstep that was running when the token fired committed; `c` has not started
    let snap = app.get_state(&cfg("t"), false).await?;
    assert_eq!(snap.values["log"], json!(["a", "b"]));
    assert_eq!(snap.next, ["c"]);

    // the thread resumes afterwards (without the spent token)
    let out = app.invoke(GraphInput::Resume, cfg("t")).await?;
    assert_eq!(out.value["log"], json!(["a", "b", "c"]));
    assert!(app.get_state(&cfg("t"), false).await?.next.is_empty());
    Ok(())
}

#[tokio::test]
async fn cancel_via_stream_ends_with_cancelled_error() -> R {
    let token = CancellationToken::new();
    let app = cancelling(token.clone())?;
    let opts = StreamOpts { cancel: Some(token), ..Default::default() };
    let events: Vec<_> = app.stream(json!({}), cfg("s"), &[StreamMode::Updates], opts).collect().await;
    let (last, rest) = events.split_last().expect("events");
    assert!(matches!(last, Err(GraphError::Cancelled)), "{last:?}");
    assert!(rest.iter().all(Result::is_ok));
    let nodes: Vec<String> = rest.iter().filter_map(|e| e.as_ref().ok()).flat_map(|e| e.data().as_object().unwrap().keys().cloned().collect::<Vec<_>>()).collect();
    assert_eq!(nodes, ["a", "b"], "no update from `c`");
    Ok(())
}

#[tokio::test]
async fn pre_cancelled_token_stops_before_first_task() -> R {
    let token = CancellationToken::new();
    token.cancel();
    let app = cancelling(CancellationToken::new())?;
    let opts = StreamOpts { cancel: Some(token), ..Default::default() };
    let err = app.invoke_with(json!({"x": 5}), cfg("p"), opts).await.unwrap_err();
    assert!(matches!(err, GraphError::Cancelled));
    let snap = app.get_state(&cfg("p"), false).await?;
    assert!(snap.values.get("log").is_none_or(|l| l == &json!([])), "no node ran");
    assert_eq!(snap.metadata.as_ref().map(|m| m.step), Some(-1), "the input checkpoint was written");
    assert!(!snap.next.is_empty());
    let out = app.invoke(GraphInput::Resume, cfg("p")).await?;
    assert_eq!(out.value["log"], json!(["a", "b", "c"]));
    Ok(())
}

#[tokio::test]
async fn dropping_the_stream_still_aborts() -> R {
    let finished = Arc::new(AtomicBool::new(false));
    let f = finished.clone();
    let mut g = StateGraph::new().last_value("x");
    g.add_node("fast", constant(json!({"x": 1})))?;
    g.add_node_fn("slow", move |_s: Value, _c: NodeCtx| {
        let f = f.clone();
        async move {
            tokio::time::sleep(Duration::from_millis(300)).await;
            f.store(true, Ordering::SeqCst);
            Ok::<Value, NodeError>(json!({"x": 2}))
        }
    })?;
    g.add_edge(START, "fast")?.add_edge("fast", "slow")?.add_edge("slow", END)?;
    let app = g.compile(CompileOpts::new())?;
    let opts = StreamOpts { cancel: Some(CancellationToken::new()), ..Default::default() };
    let mut s = app.stream(json!({}), RunConfig::new(), &[StreamMode::Updates], opts);
    assert!(s.next().await.expect("first event").is_ok());
    drop(s);
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(!finished.load(Ordering::SeqCst), "the run was aborted with the stream");
    Ok(())
}
