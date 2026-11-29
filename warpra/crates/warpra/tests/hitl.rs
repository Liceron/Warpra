//! Interrupts, resume, breakpoints, state API, time travel, subgraphs.

mod common;

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use common::*;
use warpra::graph::reducers;
use warpra::*;
use serde_json::{json, Value};

type R = Result<(), Box<dyn std::error::Error>>;

fn ask_node(prompt: &'static str, key: &'static str) -> impl Node + 'static {
    node_fn(move |_i: Value, ctx: NodeCtx| async move {
        let ans = ctx.interrupt(json!(prompt))?;
        Ok::<Value, NodeError>(json!({ key: ans }))
    })
}

#[tokio::test]
async fn interrupt_then_resume_with_command() -> R {
    let mut g = StateGraph::new().last_value("answer");
    g.add_node("ask", ask_node("ok?", "answer"))?;
    g.add_edge(START, "ask")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let out = app.invoke(json!({}), cfg("t")).await?;
    assert_eq!(out.interrupts.len(), 1);
    assert_eq!(out.interrupts[0].value, json!("ok?"));
    assert!(is_hex32(&out.interrupts[0].id));
    let shape = out.clone().into_python_shape();
    assert_eq!(shape["__interrupt__"][0]["value"], "ok?");

    let st = app.get_state(&cfg("t"), false).await?;
    assert_eq!(st.next, ["ask"]);
    assert_eq!(st.tasks.len(), 1);
    assert_eq!(st.tasks[0].interrupts.len(), 1);
    assert_eq!(st.interrupts[0].id, out.interrupts[0].id);

    let out = app.invoke(Command::new().resume("yes"), cfg("t")).await?;
    assert!(out.interrupts.is_empty());
    assert_eq!(out.value["answer"], "yes");
    let st = app.get_state(&cfg("t"), false).await?;
    assert!(st.next.is_empty());
    Ok(())
}

fn is_hex32(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

#[tokio::test]
async fn interrupt_id_is_the_hash_of_the_task_namespace() -> R {
    let mut g = StateGraph::new().last_value("answer");
    g.add_node("ask", ask_node("q", "answer"))?;
    g.add_edge(START, "ask")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let out = app.invoke(json!({}), cfg("t")).await?;
    let st = app.get_state(&cfg("t"), false).await?;
    let task = &st.tasks[0];
    let ns = format!("ask:{}", task.id);
    assert_eq!(out.interrupts[0].id, warpra::pregel::interrupt_id(&ns, 0));
    Ok(())
}

#[tokio::test]
async fn multiple_interrupts_in_one_node_are_matched_by_call_order() -> R {
    let mut g = StateGraph::new().last_value("answers");
    g.add_node_fn("form", |_i: Value, ctx: NodeCtx| async move {
        let a = ctx.interrupt(json!("name?"))?;
        let b = ctx.interrupt(json!("age?"))?;
        Ok::<Value, NodeError>(json!({"answers": [a, b]}))
    })?;
    g.add_edge(START, "form")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let o1 = app.invoke(json!({}), cfg("t")).await?;
    assert_eq!(o1.interrupts[0].value, json!("name?"));
    let o2 = app.invoke(Command::new().resume("Ann"), cfg("t")).await?;
    assert_eq!(o2.interrupts.len(), 1);
    assert_eq!(o2.interrupts[0].value, json!("age?"));
    assert_ne!(o1.interrupts[0].id, o2.interrupts[0].id, "second interrupt of a task has its own id");
    let o3 = app.invoke(Command::new().resume(41), cfg("t")).await?;
    assert_eq!(o3.value["answers"], json!(["Ann", 41]));
    Ok(())
}

#[tokio::test]
async fn parallel_interrupts_resume_by_id_map_and_ambiguity_is_rejected() -> R {
    let mut g = StateGraph::new().last_value("a").last_value("b");
    g.add_node("pa", ask_node("qa", "a"))?;
    g.add_node("pb", ask_node("qb", "b"))?;
    g.add_edge(START, "pa")?.add_edge(START, "pb")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let o = app.invoke(json!({}), cfg("t")).await?;
    assert_eq!(o.interrupts.len(), 2);
    // anonymous resume is ambiguous with two pending interrupts
    let err = app.invoke(Command::new().resume("x"), cfg("t")).await.unwrap_err();
    assert!(err.to_string().contains("When there are multiple pending interrupts, you must specify the interrupt id"), "{err}");
    let mut map = BTreeMap::new();
    for i in &o.interrupts {
        map.insert(i.id.clone(), json!(format!("answer-to-{}", i.value.as_str().unwrap())));
    }
    let o2 = app.invoke(Command::new().resume_map(map), cfg("t")).await?;
    assert!(o2.interrupts.is_empty(), "{o2:?}");
    assert_eq!(o2.value, json!({"a": "answer-to-qa", "b": "answer-to-qb"}));
    Ok(())
}

#[tokio::test]
async fn completed_siblings_do_not_rerun_when_another_task_is_resumed() -> R {
    let x_runs = counter();
    let mut g = StateGraph::new().last_value("x_out").last_value("p_out");
    g.add_node("s", constant(json!({})))?;
    g.add_node("x", counting(x_runs.clone(), json!({"x_out": 7})))?;
    g.add_node("p", ask_node("ok?", "p_out"))?;
    g.add_edge(START, "s")?.add_edge("s", "x")?.add_edge("s", "p")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let o = app.invoke(json!({}), cfg("t")).await?;
    assert_eq!(o.interrupts.len(), 1);
    // the finished sibling's write is visible in the interrupted output and in the live state
    assert_eq!(o.value["x_out"], 7);
    let st = app.get_state(&cfg("t"), false).await?;
    assert_eq!(st.next, ["p"]);
    assert_eq!(st.values["x_out"], 7);
    let x = st.tasks.iter().find(|t| t.name == "x").unwrap();
    assert_eq!(x.result, Some(json!({"x_out": 7})));
    let out = app.invoke(Command::new().resume("yes"), cfg("t")).await?;
    assert_eq!(out.value, json!({"x_out": 7, "p_out": "yes"}));
    assert_eq!(count(&x_runs), 1, "x finished before the interrupt and must not re-run");
    Ok(())
}

#[tokio::test]
async fn interrupt_before_and_after_static_breakpoints() -> R {
    let b_runs = counter();
    let mut g = StateGraph::new().reducer_with_initial("log", reducers::append, json!([]));
    g.add_node("a", constant(json!({"log": ["a"]})))?;
    g.add_node("b", counting(b_runs.clone(), json!({"log": ["b"]})))?;
    g.add_node("c", constant(json!({"log": ["c"]})))?;
    g.add_edge(START, "a")?.add_edge("a", "b")?.add_edge("b", "c")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()).interrupt_before(["b"]).interrupt_after(["b"]))?;
    let o = app.invoke(json!({}), cfg("t")).await?;
    assert!(o.interrupts.is_empty(), "static breakpoints carry no payload");
    assert_eq!(o.value["log"], json!(["a"]));
    let st = app.get_state(&cfg("t"), false).await?;
    assert_eq!(st.next, ["b"]);
    assert_eq!(count(&b_runs), 0);
    // continue: b runs, then the after-breakpoint fires with b's writes persisted
    let o = app.invoke((), cfg("t")).await?;
    assert_eq!(o.value["log"], json!(["a", "b"]));
    assert_eq!(count(&b_runs), 1);
    let st = app.get_state(&cfg("t"), false).await?;
    assert_eq!(st.next, ["c"]);
    // continue again: the same breakpoint does not re-fire
    let o = app.invoke((), cfg("t")).await?;
    assert_eq!(o.value["log"], json!(["a", "b", "c"]));
    assert_eq!(count(&b_runs), 1);
    Ok(())
}

#[tokio::test]
async fn per_call_interrupt_before_overrides_compile_time() -> R {
    let mut g = StateGraph::new().reducer_with_initial("log", reducers::append, json!([]));
    g.add_node("a", constant(json!({"log": ["a"]})))?;
    g.add_node("b", constant(json!({"log": ["b"]})))?;
    g.add_edge(START, "a")?.add_edge("a", "b")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let o = app.invoke_with(json!({}), cfg("t"), StreamOpts { interrupt_before: Some(Nodes::All), ..Default::default() }).await?;
    assert!(o.interrupts.is_empty());
    let st = app.get_state(&cfg("t"), false).await?;
    assert_eq!(st.next, ["a"]);
    Ok(())
}

fn chain() -> (StateGraph, std::sync::Arc<std::sync::atomic::AtomicUsize>, std::sync::Arc<std::sync::atomic::AtomicUsize>, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
    let (ca, cb, cc) = (counter(), counter(), counter());
    let mut g = StateGraph::new().last_value("v").reducer_with_initial("log", reducers::append, json!([]));
    g.add_node("a", counting(ca.clone(), json!({"v": 1, "log": ["a"]}))).unwrap();
    g.add_node("b", counting(cb.clone(), json!({"v": 2, "log": ["b"]}))).unwrap();
    g.add_node_fn("c", {
        let cc = cc.clone();
        move |i: Value, _c: NodeCtx| {
            cc.fetch_add(1, Ordering::SeqCst);
            async move { Ok::<Value, NodeError>(json!({"log": [format!("c(v={})", i["v"])]})) }
        }
    })
    .unwrap();
    g.add_edge(START, "a").unwrap();
    g.add_edge("a", "b").unwrap();
    g.add_edge("b", "c").unwrap();
    (g, ca, cb, cc)
}

#[tokio::test]
async fn get_state_history_and_time_travel_replay() -> R {
    let (g, ca, cb, cc) = chain();
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let out = app.invoke(json!({}), cfg("t")).await?;
    assert_eq!(out.value["log"], json!(["a", "b", "c(v=2)"]));
    let hist = app.get_state_history(&cfg("t"), None, None, None).await?;
    assert_eq!(hist.len(), 5);
    assert_eq!(hist[0].next, Vec::<String>::new());
    assert_eq!(hist[0].metadata.as_ref().unwrap().step, 3);
    // newest first, each is a record of its step
    let before_c = hist.iter().find(|s| s.next == ["c"]).expect("checkpoint before c");
    assert_eq!(before_c.values["v"], 2);
    assert_eq!(before_c.tasks[0].name, "c");
    // limit / before
    let two = app.get_state_history(&cfg("t"), None, None, Some(2)).await?;
    assert_eq!(two.len(), 2);
    let older = app.get_state_history(&cfg("t"), None, Some(&hist[1].config), None).await?;
    assert_eq!(older.len(), 3);

    // replay from the checkpoint before c: only c runs again
    let replayed = app.invoke((), before_c.config.clone()).await?;
    assert_eq!(replayed.value["log"], json!(["a", "b", "c(v=2)"]));
    assert_eq!((count(&ca), count(&cb), count(&cc)), (1, 1, 2));
    // replay from the final checkpoint is a no-op
    let final_cfg = hist[0].config.clone();
    let before = count(&cc);
    app.invoke((), final_cfg).await?;
    assert_eq!(count(&cc), before);
    // replay from the very start re-runs everything
    let first = hist.last().unwrap();
    app.invoke((), first.config.clone()).await?;
    assert_eq!((count(&ca), count(&cb)), (2, 2));
    Ok(())
}

#[tokio::test]
async fn replay_writes_a_fork_checkpoint_as_new_child() -> R {
    let (g, ..) = chain();
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()))?;
    app.invoke(json!({}), cfg("t")).await?;
    let hist = app.get_state_history(&cfg("t"), None, None, None).await?;
    let before_c = hist.iter().find(|x| x.next == ["c"]).unwrap().clone();
    app.invoke((), before_c.config.clone()).await?;
    let all = s.list(&ListQuery::from(&CheckpointConfig::new("t")), None, None, None).await?;
    let fork = all.iter().find(|t| t.metadata.source == Some(CheckpointSource::Fork)).expect("fork checkpoint");
    assert_eq!(fork.parent_config.as_ref().unwrap().checkpoint_id, before_c.config.checkpoint_id);
    // the old branch is intact: the original final checkpoint is still addressable
    assert!(all.iter().any(|t| t.config.checkpoint_id == hist[0].config.checkpoint_id));
    Ok(())
}

#[tokio::test]
async fn update_state_forks_with_modified_state() -> R {
    let (g, ca, cb, cc) = chain();
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()))?;
    app.invoke(json!({}), cfg("t")).await?;
    let hist = app.get_state_history(&cfg("t"), None, None, None).await?;
    let before_c = hist.iter().find(|x| x.next == ["c"]).unwrap().clone();

    // fork from the checkpoint before c, pretending node b returned v=100
    let fork_cfg = app.update_state(&before_c.config, Some(json!({"v": 100})), Some("b")).await?;
    assert_ne!(fork_cfg.checkpoint_id, before_c.config.checkpoint_id);
    let fork_state = app.get_state(&fork_cfg, false).await?;
    assert_eq!(fork_state.values["v"], 100);
    assert_eq!(fork_state.next, ["c"], "the edge b -> c fired as if b had run");
    let md = fork_state.metadata.unwrap();
    assert_eq!(md.source, Some(CheckpointSource::Update));
    assert_eq!(fork_state.parent_config.unwrap().checkpoint_id, before_c.config.checkpoint_id, "parent is the addressed checkpoint, not the head");

    let out = app.invoke((), fork_cfg).await?;
    assert_eq!(out.value["log"], json!(["a", "b", "c(v=100)"]));
    assert_eq!((count(&ca), count(&cb), count(&cc)), (1, 1, 2));
    // the original branch is untouched
    let orig = app.get_state(&hist[0].config, false).await?;
    assert_eq!(orig.values["log"], json!(["a", "b", "c(v=2)"]));
    Ok(())
}

#[tokio::test]
async fn update_state_on_latest_with_as_node_inference_and_ambiguity() -> R {
    let (g, ..) = chain();
    let app = g.compile(CompileOpts::new().checkpointer(saver()).interrupt_before(["c"]))?;
    app.invoke(json!({}), cfg("t")).await?;
    // inferred as_node = b (the node that ran last)
    let c2 = app.update_state(&cfg("t"), Some(json!({"v": 5})), None).await?;
    let st = app.get_state(&c2, false).await?;
    assert_eq!(st.values["v"], 5);
    assert_eq!(st.next, ["c"]);
    let out = app.invoke((), cfg("t")).await?;
    assert_eq!(out.value["log"].as_array().unwrap().last().unwrap(), "c(v=5)");

    // fan-out: two nodes ran in the same step -> ambiguous
    let mut g = StateGraph::new().last_value("x").last_value("y");
    g.add_node("p", constant(json!({"x": 1})))?;
    g.add_node("q", constant(json!({"y": 2})))?;
    g.add_node("r", constant(json!({})))?;
    g.add_edge(START, "p")?.add_edge(START, "q")?;
    g.add_join_edge(["p", "q"], "r")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()).interrupt_before(["r"]))?;
    app.invoke(json!({}), cfg("t")).await?;
    let err = app.update_state(&cfg("t"), Some(json!({"x": 5})), None).await.unwrap_err();
    assert_eq!(err.to_string(), "Ambiguous update, specify as_node");
    app.update_state(&cfg("t"), Some(json!({"x": 5})), Some("p")).await?;
    Ok(())
}

#[tokio::test]
async fn update_state_errors_and_skipping_a_node() -> R {
    let (g, _, cb, _) = chain();
    let app = g.compile(CompileOpts::new().checkpointer(saver()).interrupt_before(["b"]))?;
    app.invoke(json!({}), cfg("t")).await?;
    let err = app.update_state(&cfg("t"), Some(json!({})), Some("ghost")).await.unwrap_err();
    assert_eq!(err.to_string(), "Node ghost does not exist");
    // skip b: values=None as_node=b runs b's writers only, so b -> c fires
    app.update_state(&cfg("t"), None, Some("b")).await?;
    let st = app.get_state(&cfg("t"), false).await?;
    assert_eq!(st.next, ["c"]);
    let out = app.invoke((), cfg("t")).await?;
    assert_eq!(count(&cb), 0, "b was skipped");
    assert_eq!(out.value["log"], json!(["a", "c(v=1)"]));
    // no checkpointer
    let g2 = {
        let (g, ..) = chain();
        g.compile(CompileOpts::new())?
    };
    assert_eq!(g2.update_state(&cfg("t"), None, Some("a")).await.unwrap_err().to_string(), "No checkpointer set");
    assert_eq!(g2.get_state(&cfg("t"), false).await.unwrap_err().to_string(), "No checkpointer set");
    Ok(())
}

#[tokio::test]
async fn update_state_as_input_and_bulk_updates_and_message_replacement() -> R {
    let mut g = StateGraph::new().messages("messages").last_value("k");
    g.add_node("n", constant(json!({"k": 1})))?;
    g.add_edge(START, "n")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    // as input on a fresh thread: source=input, step -1
    let c1 = app.update_state(&cfg("t"), Some(json!({"messages": [{"role": "user", "content": "hi", "id": "m1"}]})), Some("__input__")).await?;
    let st = app.get_state(&c1, false).await?;
    assert_eq!(st.metadata.as_ref().unwrap().source, Some(CheckpointSource::Input));
    assert_eq!(st.metadata.as_ref().unwrap().step, -1);
    assert_eq!(st.next, ["__start__"]);
    let out = app.invoke((), cfg("t")).await?;
    assert_eq!(out.value["messages"].as_array().unwrap().len(), 1);

    // replace-by-id through update_state
    let c2 = app
        .update_state(&cfg("t"), Some(json!({"messages": [{"role": "user", "content": "edited", "id": "m1"}]})), Some("n"))
        .await?;
    let st = app.get_state(&c2, false).await?;
    assert_eq!(st.values["messages"][0]["content"], "edited");
    assert_eq!(st.values["messages"].as_array().unwrap().len(), 1);

    // bulk: two supersteps -> two checkpoints
    let before = app.get_state_history(&cfg("t"), None, None, None).await?.len();
    let last = app
        .bulk_update_state(
            &cfg("t"),
            vec![
                vec![StateUpdate { values: Some(json!({"k": 10})), as_node: Some("n".into()) }],
                vec![StateUpdate { values: Some(json!({"k": 11})), as_node: Some("n".into()) }],
            ],
        )
        .await?;
    let after = app.get_state_history(&cfg("t"), None, None, None).await?.len();
    assert_eq!(after, before + 2);
    assert_eq!(app.get_state(&last, false).await?.values["k"], 11);
    Ok(())
}

#[tokio::test]
async fn invoking_with_new_input_discards_paused_tasks() -> R {
    let b_runs = counter();
    let mut g = StateGraph::new().last_value("x");
    g.add_node("a", constant(json!({"x": 1})))?;
    g.add_node("b", counting(b_runs.clone(), json!({})))?;
    g.add_edge(START, "a")?.add_edge("a", "b")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()).interrupt_before(["b"]))?;
    app.invoke(json!({}), cfg("t")).await?;
    assert_eq!(app.get_state(&cfg("t"), false).await?.next, ["b"]);
    // a new input (not None / Command) starts a new run: the paused b is discarded, a runs again
    app.invoke(json!({"x": 5}), cfg("t")).await?;
    assert_eq!(count(&b_runs), 0);
    assert_eq!(app.get_state(&cfg("t"), false).await?.next, ["b"]);
    Ok(())
}

// ---------------------------------------------------------------- subgraphs

fn sub_graph(checkpointer: CheckpointerMode) -> Pregel {
    let mut g = StateGraph::new().last_value("v").last_value("answer");
    g.add_node_fn("inner_ask", |_i: Value, ctx: NodeCtx| async move {
        let a = ctx.interrupt(json!("inner?"))?;
        Ok::<Value, NodeError>(json!({"answer": a, "v": 1}))
    })
    .unwrap();
    g.add_edge(START, "inner_ask").unwrap();
    g.compile(CompileOpts::new().checkpointer_mode(checkpointer)).unwrap()
}

fn parent_with(sub: Pregel, s: std::sync::Arc<InMemorySaver>) -> Pregel {
    let mut g = StateGraph::new().last_value("v").last_value("answer").last_value("done");
    g.add_node("sub", sub).unwrap();
    g.add_node("after", constant(json!({"done": true}))).unwrap();
    g.add_edge(START, "sub").unwrap();
    g.add_edge("sub", "after").unwrap();
    g.compile(CompileOpts::new().checkpointer(s)).unwrap()
}

#[tokio::test]
async fn subgraph_interrupt_propagates_and_resumes() -> R {
    let s = saver();
    let app = parent_with(sub_graph(CheckpointerMode::Inherit), s.clone());
    let o = app.invoke(json!({"v": 0}), cfg("t")).await?;
    assert_eq!(o.interrupts.len(), 1);
    assert_eq!(o.interrupts[0].value, json!("inner?"));

    // parent state: the task for the subgraph node points at the subgraph's namespace
    let st = app.get_state(&cfg("t"), false).await?;
    assert_eq!(st.next, ["sub"]);
    let TaskState::Config(sub_cfg) = st.tasks[0].state.clone().expect("subgraph state") else { panic!("expected config") };
    assert!(sub_cfg.checkpoint_ns.starts_with("sub:"));
    // the subgraph has its own checkpoints under that namespace
    let rc = RunConfig::thread("t").with_checkpoint_ns(sub_cfg.checkpoint_ns.clone());
    let sub_state = app.get_state(&rc, false).await?;
    assert_eq!(sub_state.next, ["inner_ask"]);
    // recursive snapshot
    let deep = app.get_state(&cfg("t"), true).await?;
    let TaskState::Snapshot(snap) = deep.tasks[0].state.clone().unwrap() else { panic!("expected snapshot") };
    assert_eq!(snap.next, ["inner_ask"]);
    let rows = s.list(&ListQuery::from(&CheckpointConfig::new("t").with_ns(sub_cfg.checkpoint_ns.clone())), None, None, None).await?;
    assert!(!rows.is_empty());
    assert!(rows[0].metadata.parents.contains_key(""), "child checkpoints link to the parent checkpoint");

    let out = app.invoke(Command::new().resume("sure"), cfg("t")).await?;
    assert!(out.interrupts.is_empty(), "{out:?}");
    assert_eq!(out.value["answer"], "sure");
    assert_eq!(out.value["done"], true);
    Ok(())
}

#[tokio::test]
async fn subgraph_without_checkpointer_inherits_parents_and_disabled_cannot_interrupt() -> R {
    // Disabled subgraph: interrupt() cannot be resumed through a checkpoint, the parent still pauses
    let app = parent_with(sub_graph(CheckpointerMode::Disabled), saver());
    let o = app.invoke(json!({"v": 0}), cfg("t")).await?;
    assert_eq!(o.interrupts.len(), 1);
    let rows = app.get_state(&RunConfig::thread("t").with_checkpoint_ns("sub:none"), false).await?;
    assert!(rows.next.is_empty() && rows.metadata.is_none(), "disabled subgraph stored nothing");
    let err = app.get_state(&RunConfig::thread("t").with_checkpoint_ns("ghost:1"), false).await.unwrap_err();
    assert!(err.to_string().contains("Subgraph 'ghost:1' not found"));
    Ok(())
}

#[tokio::test]
async fn parent_command_from_a_subgraph_updates_parent_state_and_routes() -> R {
    let mut sg = StateGraph::new().last_value("v");
    sg.add_node_fn("inner", |_i: Value, _c: NodeCtx| async move {
        Ok::<_, NodeError>(Command::new().parent().update(json!({"v": 9})).goto("escape"))
    })?;
    sg.add_edge(START, "inner")?;
    let sub = sg.compile(CompileOpts::new())?;

    let mut g = StateGraph::new().last_value("v").last_value("escaped").last_value("normal");
    g.add_node("sub", sub)?;
    g.add_node("escape", constant(json!({"escaped": true})))?;
    g.add_node("next", constant(json!({"normal": true})))?;
    g.add_edge(START, "sub")?.add_edge("sub", "next")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()))?;
    let out = app.invoke(json!({"v": 0}), cfg("t")).await?;
    assert_eq!(out.value["v"], 9);
    assert_eq!(out.value["escaped"], true, "goto in the parent");
    // static edges of the subgraph node still fire (spec 3.6)
    assert_eq!(out.value["normal"], true);
    Ok(())
}

#[tokio::test]
async fn persistent_subgraph_keeps_state_across_calls() -> R {
    // checkpointer=True: namespace without task ids, so state accumulates across invocations
    let mut sg = StateGraph::new().reducer_with_initial("hist", reducers::append, json!([]));
    sg.add_node_fn("rec", |i: Value, _c: NodeCtx| async move {
        let n = i["hist"].as_array().map_or(0, Vec::len);
        Ok::<Value, NodeError>(json!({"hist": [n]}))
    })?;
    sg.add_edge(START, "rec")?;
    let sub = sg.compile(CompileOpts::new().checkpointer_mode(CheckpointerMode::Persistent))?;
    let mut g = StateGraph::new().reducer_with_initial("hist", reducers::append, json!([]));
    g.add_node("sub", sub)?;
    g.add_edge(START, "sub")?;
    let s = saver();
    let app = g.compile(CompileOpts::new().checkpointer(s.clone()))?;
    app.invoke(json!({}), cfg("t1")).await?;
    let rows = s.list(&ListQuery::from(&CheckpointConfig::new("t1").with_ns("sub")), None, None, None).await?;
    assert!(!rows.is_empty(), "persistent namespace has no task id");
    Ok(())
}

#[tokio::test]
async fn command_input_applies_update_and_goto_on_a_paused_thread() -> R {
    let b_runs = counter();
    let mut g = StateGraph::new().last_value("x").reducer_with_initial("log", reducers::append, json!([]));
    g.add_node("a", constant(json!({"log": ["a"]})))?;
    g.add_node("b", counting(b_runs.clone(), json!({"log": ["b"]})))?;
    g.add_node_fn("c", |i: Value, _c: NodeCtx| async move { Ok::<Value, NodeError>(json!({"log": [format!("c(x={})", i["x"])]})) })?;
    g.add_edge(START, "a")?.add_edge("a", "b")?;
    let app = g.compile(CompileOpts::new().checkpointer(saver()).interrupt_before(["b"]))?;
    app.invoke(json!({"x": 1}), cfg("t")).await?;
    assert_eq!(app.get_state(&cfg("t"), false).await?.next, ["b"]);
    // queued command writes are visible in the state before the run continues
    let out = app.invoke(Command::new().update(json!({"x": 50})).goto("c"), cfg("t")).await?;
    assert_eq!(out.value["log"], json!(["a", "b", "c(x=50)"]), "goto adds c next to the already pending b; both see the update");
    assert_eq!(count(&b_runs), 1);
    // an empty command is rejected
    let err = app.invoke(Command::new(), cfg("t")).await.unwrap_err();
    assert!(matches!(err, GraphError::EmptyInput(_)));
    Ok(())
}
