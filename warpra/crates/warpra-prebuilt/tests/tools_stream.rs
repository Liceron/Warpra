//! `tools` stream mode (`StreamMode::Tools`): tool-started / tool-output-delta / tool-finished /
//! tool-error events emitted by `ToolNode`. Scenarios follow
//! `libs/langgraph/tests/test_tool_stream_handler.py`.

use std::sync::Arc;

use futures::StreamExt;
use nexura_core::{FnTool, NexuraError, Tool, ToolOutput, ToolSpec};
use warpra::{CompileOpts, Command, InMemorySaver, NodeCtx, NodeError, Pregel, RunConfig, StateGraph, StreamEvent, StreamMode, StreamOpts, END, START};
use warpra_prebuilt::{emit_output_delta, HandleToolErrors, ToolNode};
use serde_json::{json, Value};

type R = Result<(), Box<dyn std::error::Error>>;

fn tool_fn<F, Fut>(name: &str, f: F) -> Arc<dyn Tool>
where
    F: Fn(Value) -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<ToolOutput, NexuraError>> + Send + 'static,
{
    let spec = ToolSpec::new(name, "test tool", json!({"type": "object", "properties": {"text": {"type": "string"}}}));
    Arc::new(FnTool::new(spec, move |args, _ctx| f(args)))
}

fn caller(calls: Vec<(&'static str, &'static str, Value)>) -> impl Fn(Value, NodeCtx) -> std::future::Ready<Result<Value, NodeError>> + Send + Sync + 'static {
    move |_i: Value, _c: NodeCtx| {
        let tool_calls: Vec<Value> = calls.iter().map(|(id, name, args)| json!({"id": id, "name": name, "arguments": args})).collect();
        std::future::ready(Ok::<Value, NodeError>(json!({"messages": [{"role": "assistant", "content": "", "tool_calls": tool_calls}]})))
    }
}

fn build(calls: Vec<(&'static str, &'static str, Value)>, node: ToolNode, saver: Option<Arc<InMemorySaver>>) -> Pregel {
    let mut g = StateGraph::new().messages("messages");
    g.add_node_fn("caller", caller(calls)).unwrap();
    g.add_node("tools", node).unwrap();
    g.add_edge(START, "caller").unwrap().add_edge("caller", "tools").unwrap().add_edge("tools", END).unwrap();
    g.compile(match saver {
        Some(s) => CompileOpts::new().checkpointer(s),
        None => CompileOpts::new(),
    })
    .unwrap()
}

/// `(ns, payload)` of every `tools` event of a run; `Err` carries the run error.
async fn tool_events(app: &Pregel, input: impl Into<warpra::GraphInput>, cfg: RunConfig, subgraphs: bool) -> (Vec<(Vec<String>, Value)>, Option<String>) {
    let mut s = app.stream(input, cfg, &[StreamMode::Tools], StreamOpts { subgraphs, ..Default::default() });
    let mut out = Vec::new();
    let mut err = None;
    while let Some(e) = s.next().await {
        match e {
            Ok(StreamEvent::Tools { ns, data }) => out.push((ns, data)),
            Ok(_) => {}
            Err(e) => err = Some(e.to_string()),
        }
    }
    (out, err)
}

fn kinds(ev: &[(Vec<String>, Value)]) -> Vec<String> {
    ev.iter().map(|(_, p)| p["event"].as_str().unwrap().to_string()).collect()
}

#[tokio::test]
async fn started_then_finished_with_the_tool_message_as_output() -> R {
    let echo = tool_fn("echo", |a| async move { Ok(ToolOutput::text(format!("echoed:{}", a["text"].as_str().unwrap_or("")))) });
    let app = build(vec![("tc1", "echo", json!({"text": "hi"}))], ToolNode::new(vec![echo]), None);
    let (ev, err) = tool_events(&app, json!({"messages": []}), RunConfig::new(), true).await;
    assert!(err.is_none());
    assert_eq!(kinds(&ev), ["tool-started", "tool-finished"]);
    assert_eq!(ev[0].1, json!({"event": "tool-started", "tool_call_id": "tc1", "tool_name": "echo", "input": {"text": "hi"}}));
    assert_eq!(ev[1].1["tool_call_id"], "tc1");
    // the output is the tool message the node writes to the state
    assert_eq!(ev[1].1["output"]["role"], "tool");
    assert_eq!(ev[1].1["output"]["content"], "echoed:hi");
    assert_eq!(ev[1].1["output"]["tool_call_id"], "tc1");
    Ok(())
}

#[tokio::test]
async fn emit_output_delta_streams_partial_output_bracketed_by_started_and_finished() -> R {
    let t = tool_fn("streaming_echo", |a| async move {
        for chunk in ["a", "b", "c"] {
            emit_output_delta(chunk);
        }
        Ok(ToolOutput::text(a["text"].as_str().unwrap_or("").to_string()))
    });
    let app = build(vec![("tc1", "streaming_echo", json!({"text": "x"}))], ToolNode::new(vec![t]), None);
    let (ev, _) = tool_events(&app, json!({"messages": []}), RunConfig::new(), true).await;
    let deltas: Vec<&Value> = ev.iter().filter(|(_, p)| p["event"] == "tool-output-delta").map(|(_, p)| &p["delta"]).collect();
    assert_eq!(deltas, [&json!("a"), &json!("b"), &json!("c")]);
    assert!(ev.iter().filter(|(_, p)| p["event"] == "tool-output-delta").all(|(_, p)| p["tool_call_id"] == "tc1"));
    let k = kinds(&ev);
    assert_eq!((k.first().unwrap().as_str(), k.last().unwrap().as_str()), ("tool-started", "tool-finished"));
    // a delta can be any JSON value
    emit_output_delta(json!({"progress": 0.5})); // outside a tool call: a silent no-op
    Ok(())
}

#[tokio::test]
async fn a_failing_tool_emits_tool_error_and_the_run_error_still_surfaces() -> R {
    let boom = tool_fn("boom", |_| async move { Err(NexuraError::ToolExecution { tool: "boom".into(), message: "nope".into() }) });
    let app = build(vec![("tc1", "boom", json!({}))], ToolNode::new(vec![boom]), None);
    let (ev, err) = tool_events(&app, json!({"messages": []}), RunConfig::new(), true).await;
    assert_eq!(kinds(&ev), ["tool-started", "tool-error"]);
    assert!(ev[1].1["message"].as_str().unwrap().contains("nope"));
    assert_eq!(ev[1].1["tool_call_id"], "tc1");
    assert!(err.unwrap().contains("nope"));
    Ok(())
}

#[tokio::test]
async fn an_error_the_node_turns_into_a_tool_message_is_still_a_tool_error_event() -> R {
    // the failure happens inside the tool run, before ToolNode converts it into an error message
    let boom = tool_fn("boom", |_| async move { Err(NexuraError::ToolExecution { tool: "boom".into(), message: "nope".into() }) });
    let app = build(vec![("tc1", "boom", json!({}))], ToolNode::new(vec![boom]).handle_errors(HandleToolErrors::All), None);
    let (ev, err) = tool_events(&app, json!({"messages": []}), RunConfig::new(), true).await;
    assert!(err.is_none(), "handled: the run completes");
    assert_eq!(kinds(&ev), ["tool-started", "tool-error"]);
    Ok(())
}

#[tokio::test]
async fn invalid_arguments_emit_started_and_error_but_an_unknown_tool_emits_nothing() -> R {
    let strict = ToolSpec::new("strict", "needs n", json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}));
    let t: Arc<dyn Tool> = Arc::new(FnTool::new(strict, |_a, _c| async move { Ok(ToolOutput::text("ok")) }));
    let app = build(vec![("tc1", "strict", json!({"n": "not-a-number"}))], ToolNode::new(vec![t.clone()]), None);
    let (ev, err) = tool_events(&app, json!({"messages": []}), RunConfig::new(), true).await;
    assert!(err.is_none(), "validation errors become error tool messages by default");
    assert_eq!(kinds(&ev), ["tool-started", "tool-error"]);

    let app = build(vec![("tc1", "missing", json!({}))], ToolNode::new(vec![t]), None);
    let (ev, err) = tool_events(&app, json!({"messages": []}), RunConfig::new(), true).await;
    assert!(err.is_none());
    assert!(ev.is_empty(), "an unknown tool never runs: {ev:?}");
    Ok(())
}

#[tokio::test]
async fn an_interrupted_tool_is_not_a_tool_error_and_reports_again_after_the_resume() -> R {
    // the tool pauses the run through an interrupt; on resume it runs again and finishes
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let c = calls.clone();
    let ask = tool_fn("ask", move |_| {
        let n = c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        async move {
            if n == 0 {
                Err(NexuraError::Interrupted(json!("ok?")))
            } else {
                Ok(ToolOutput::text("yes"))
            }
        }
    });
    let app = build(vec![("tc1", "ask", json!({}))], ToolNode::new(vec![ask]), Some(Arc::new(InMemorySaver::new())));
    let cfg = RunConfig::thread("1");
    let (paused, _) = tool_events(&app, json!({"messages": []}), cfg.clone(), true).await;
    assert_eq!(kinds(&paused), ["tool-started"], "a paused tool is not failed");
    let (resumed, err) = tool_events(&app, Command::new().resume("yes"), cfg, true).await;
    assert!(err.is_none());
    assert_eq!(kinds(&resumed), ["tool-started", "tool-finished"]);
    assert!(resumed.iter().all(|(_, p)| p["tool_call_id"] == "tc1"));
    Ok(())
}

#[tokio::test]
async fn no_events_without_tools_mode_and_deltas_are_a_no_op() -> R {
    let t = tool_fn("t", |_| async move {
        emit_output_delta("ignored");
        Ok(ToolOutput::text("done"))
    });
    let app = build(vec![("tc1", "t", json!({}))], ToolNode::new(vec![t]), None);
    let mut s = app.stream(json!({"messages": []}), RunConfig::new(), &[StreamMode::Updates, StreamMode::Values], StreamOpts::default());
    while let Some(e) = s.next().await {
        let e = e?;
        assert_ne!(e.mode(), StreamMode::Tools);
    }
    Ok(())
}

#[tokio::test]
async fn parallel_tool_calls_do_not_bleed_their_deltas() -> R {
    let slow = tool_fn("slow", |_| async move {
        emit_output_delta("slow-1");
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        emit_output_delta("slow-2");
        Ok(ToolOutput::text("slow"))
    });
    let fast = tool_fn("fast", |_| async move {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        emit_output_delta("fast-1");
        Ok(ToolOutput::text("fast"))
    });
    let app = build(vec![("a", "slow", json!({})), ("b", "fast", json!({}))], ToolNode::new(vec![slow, fast]), None);
    let (ev, _) = tool_events(&app, json!({"messages": []}), RunConfig::new(), true).await;
    for (id, expected) in [("a", vec!["slow-1", "slow-2"]), ("b", vec!["fast-1"])] {
        let got: Vec<String> = ev.iter().filter(|(_, p)| p["event"] == "tool-output-delta" && p["tool_call_id"] == id).map(|(_, p)| p["delta"].as_str().unwrap().to_string()).collect();
        assert_eq!(got, expected, "call {id}");
    }
    assert_eq!(kinds(&ev).iter().filter(|k| *k == "tool-started").count(), 2);
    assert_eq!(kinds(&ev).iter().filter(|k| *k == "tool-finished").count(), 2);
    Ok(())
}

#[tokio::test]
async fn a_tool_inside_a_subgraph_emits_with_the_subgraph_namespace() -> R {
    let echo = tool_fn("echo", |_| async move { Ok(ToolOutput::text("hi")) });
    let sub = build(vec![("tc1", "echo", json!({}))], ToolNode::new(vec![echo]), None);
    let mut g = StateGraph::new().messages("messages");
    g.add_node("sub", sub).unwrap();
    g.add_edge(START, "sub").unwrap();
    let app = g.compile(CompileOpts::new())?;
    let (ev, _) = tool_events(&app, json!({"messages": []}), RunConfig::new(), true).await;
    assert_eq!(kinds(&ev), ["tool-started", "tool-finished"]);
    assert!(ev.iter().all(|(ns, _)| ns.len() == 1 && ns[0].starts_with("sub:")), "{ev:?}");
    // without `subgraphs` the nested tool events are not streamed
    let (ev, _) = tool_events(&app, json!({"messages": []}), RunConfig::new(), false).await;
    assert!(ev.is_empty());
    Ok(())
}
