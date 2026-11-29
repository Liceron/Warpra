use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use nexura_core::{ChatModel, FnTool, NexuraError, Tool, ToolCall, ToolOutput, ToolSpec};
use warpra::{Command, InMemorySaver, RunConfig};
use warpra_checkpoint_sqlite::SqliteSaver;
use warpra_prebuilt::*;
use nexura_llm::fake::{FakeChatModel, Response};
use serde_json::{json, Value};

type R = Result<(), Box<dyn std::error::Error>>;

fn weather_schema() -> Value {
    json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
}

fn weather_tool(counter: Arc<AtomicUsize>) -> Arc<dyn Tool> {
    Arc::new(FnTool::new(ToolSpec::new("weather", "get weather", weather_schema()), move |args, _| {
        counter.fetch_add(1, Ordering::SeqCst);
        async move { Ok(ToolOutput::text(format!("sunny in {}", args["city"].as_str().unwrap_or("?")))) }
    }))
}

fn call(id: &str, name: &str, args: Value) -> ToolCall {
    ToolCall::new(id, name, args)
}

fn user(text: &str) -> Value {
    json!({"messages": [{"role": "user", "content": text}]})
}

fn roles(out: &Value) -> Vec<String> {
    out["messages"].as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap().to_string()).collect()
}

fn last_text(out: &Value) -> String {
    out["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap_or("").to_string()
}

#[tokio::test]
async fn multi_step_tool_loop_v2() -> R {
    let n = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(FakeChatModel::new(vec![
        Response::tool_calls(vec![call("c1", "weather", json!({"city": "Paris"}))]),
        Response::tool_calls(vec![call("c2", "weather", json!({"city": "Rome"}))]),
        Response::text("Paris and Rome are sunny"),
    ]));
    let agent = create_react_agent(model.clone(), vec![weather_tool(n.clone())], AgentOptions::new().prompt("You are helpful"))?;
    let out = agent.invoke(user("weather?"), RunConfig::new()).await?;
    assert!(out.interrupts.is_empty());
    assert_eq!(roles(&out.value), ["user", "assistant", "tool", "assistant", "tool", "assistant"]);
    assert_eq!(last_text(&out.value), "Paris and Rome are sunny");
    assert_eq!(n.load(Ordering::SeqCst), 2);
    let msgs = out.value["messages"].as_array().unwrap();
    assert_eq!(msgs[2]["content"], "sunny in Paris");
    assert_eq!(msgs[2]["tool_call_id"], "c1");
    assert_eq!(msgs[2]["name"], "weather");
    // the model saw the system prompt first, the tool specs, and the tool result on turn 2
    let reqs = model.requests();
    assert_eq!(reqs.len(), 3);
    assert_eq!(reqs[0].messages[0].text(), "You are helpful");
    assert_eq!(reqs[0].tools[0].name, "weather");
    assert!(reqs[1].messages.iter().any(|m| m.text() == "sunny in Paris"));
    // every message got an id from add_messages
    assert!(msgs.iter().all(|m| m["id"].is_string()));
    Ok(())
}

#[tokio::test]
async fn v1_runs_all_calls_in_one_tools_task() -> R {
    let n = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(FakeChatModel::new(vec![
        Response::tool_calls(vec![call("a", "weather", json!({"city": "A"})), call("b", "weather", json!({"city": "B"}))]),
        Response::text("done"),
    ]));
    let agent = create_react_agent(model, vec![weather_tool(n.clone())], AgentOptions::new().version(AgentVersion::V1))?;
    let out = agent.invoke(user("hi"), RunConfig::new()).await?;
    assert_eq!(roles(&out.value), ["user", "assistant", "tool", "tool", "assistant"]);
    assert_eq!(n.load(Ordering::SeqCst), 2);
    Ok(())
}

#[tokio::test]
async fn parallel_tool_calls_run_concurrently_and_keep_call_order() -> R {
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let mk = |name: &'static str| -> Arc<dyn Tool> {
        let b = barrier.clone();
        Arc::new(FnTool::new(ToolSpec::new(name, name, json!({"type": "object"})), move |_, _| {
            let b = b.clone();
            async move {
                b.wait().await; // deadlocks unless both tools run at the same time
                Ok(ToolOutput::text(format!("{name} done")))
            }
        }))
    };
    for version in [AgentVersion::V1, AgentVersion::V2] {
        let model = Arc::new(FakeChatModel::new(vec![
            Response::tool_calls(vec![call("1", "slow_a", json!({})), call("2", "slow_b", json!({}))]),
            Response::text("ok"),
        ]));
        let agent = create_react_agent(model, vec![mk("slow_a"), mk("slow_b")], AgentOptions::new().version(version))?;
        let out = tokio::time::timeout(std::time::Duration::from_secs(10), agent.invoke(user("go"), RunConfig::new())).await??;
        let tool_msgs: Vec<&Value> = out.value["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "tool").collect();
        assert_eq!(tool_msgs.len(), 2, "{version:?}");
        assert_eq!(tool_msgs[0]["content"], "slow_a done");
        assert_eq!(tool_msgs[1]["content"], "slow_b done");
    }
    Ok(())
}

fn failing_tool() -> Arc<dyn Tool> {
    Arc::new(FnTool::new(ToolSpec::new("boom", "fails", json!({"type": "object"})), |_, _| async move {
        Err::<ToolOutput, _>(NexuraError::ToolExecution { tool: "boom".into(), message: "kaput".into() })
    }))
}

#[tokio::test]
async fn tool_errors_default_raises_but_validation_errors_go_to_the_model() -> R {
    let model = Arc::new(FakeChatModel::new(vec![Response::tool_calls(vec![call("1", "boom", json!({}))])]));
    let agent = create_react_agent(model, vec![failing_tool()], AgentOptions::new())?;
    let err = agent.invoke(user("x"), RunConfig::new()).await.unwrap_err();
    assert!(err.to_string().contains("kaput"), "{err}");

    // bad arguments: converted to an error message the model can react to
    let n = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(FakeChatModel::new(vec![
        Response::tool_calls(vec![call("1", "weather", json!({"city": 5}))]),
        Response::text("sorry"),
    ]));
    let agent = create_react_agent(model.clone(), vec![weather_tool(n.clone())], AgentOptions::new())?;
    let out = agent.invoke(user("x"), RunConfig::new()).await?;
    let tm = &out.value["messages"][2];
    assert_eq!(tm["role"], "tool");
    assert_eq!(tm["is_error"], true);
    assert!(tm["content"].as_str().unwrap().contains("/city: expected string"), "{tm}");
    assert_eq!(n.load(Ordering::SeqCst), 0, "tool must not run with invalid args");
    assert_eq!(last_text(&out.value), "sorry");
    Ok(())
}

#[tokio::test]
async fn handle_all_errors_and_unknown_tools_become_error_messages() -> R {
    let model = Arc::new(FakeChatModel::new(vec![
        Response::tool_calls(vec![call("1", "boom", json!({})), call("2", "nope", json!({}))]),
        Response::text("recovered"),
    ]));
    let agent = create_react_agent(model, vec![failing_tool()], AgentOptions::new().handle_tool_errors(HandleToolErrors::All))?;
    let out = agent.invoke(user("x"), RunConfig::new()).await?;
    let msgs = out.value["messages"].as_array().unwrap();
    assert!(msgs[2]["content"].as_str().unwrap().starts_with("Error: tool 'boom' failed: kaput"), "{}", msgs[2]);
    assert_eq!(msgs[2]["is_error"], true);
    assert_eq!(msgs[3]["content"], "Error: nope is not a valid tool, try one of [boom].");
    assert_eq!(last_text(&out.value), "recovered");
    Ok(())
}

#[tokio::test]
async fn structured_response_step() -> R {
    let schema = json!({"type": "object", "properties": {"city": {"type": "string"}, "temp": {"type": "integer"}}, "required": ["city", "temp"]});
    let model = Arc::new(FakeChatModel::new(vec![
        Response::tool_calls(vec![call("1", "weather", json!({"city": "Oslo"}))]),
        Response::text("It is sunny in Oslo."),
        Response::text(r#"{"city": "Oslo", "temp": 21}"#),
    ]));
    let n = Arc::new(AtomicUsize::new(0));
    let agent = create_react_agent(model.clone(), vec![weather_tool(n)], AgentOptions::new().response_format(ResponseFormat::new("Weather", schema.clone()).with_system_prompt("Extract")))?;
    let out = agent.invoke(user("weather in Oslo"), RunConfig::new()).await?;
    assert_eq!(out.value["structured_response"], json!({"city": "Oslo", "temp": 21}));
    let last = model.last_request().unwrap();
    assert_eq!(last.schema, Some(schema));
    assert_eq!(last.schema_name.as_deref(), Some("Weather"));
    assert!(last.tools.is_empty());
    assert_eq!(last.messages[0].text(), "Extract");

    // schema violation is an error
    let bad = Arc::new(FakeChatModel::new(vec![Response::text("plain"), Response::text(r#"{"city": 1}"#)]));
    let agent = create_react_agent(bad, vec![], AgentOptions::new().response_format(ResponseFormat::new("W", json!({"type": "object", "properties": {"city": {"type": "string"}}}))))?;
    let err = agent.invoke(user("x"), RunConfig::new()).await.unwrap_err();
    assert!(err.to_string().contains("does not match the schema"), "{err}");
    Ok(())
}

#[tokio::test]
async fn hitl_interrupt_before_tools_then_resume_with_in_memory_saver() -> R {
    let n = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(FakeChatModel::new(vec![
        Response::tool_calls(vec![call("c1", "weather", json!({"city": "Paris"})), call("c2", "weather", json!({"city": "Rome"}))]),
        Response::text("all good"),
    ]));
    let agent = create_react_agent(model, vec![weather_tool(n.clone())], AgentOptions::new().checkpointer(Arc::new(InMemorySaver::new())).interrupt_before_tools())?;
    let cfg = RunConfig::thread("hitl");
    let out = agent.invoke(user("go"), cfg.clone()).await?;
    assert_eq!(n.load(Ordering::SeqCst), 0, "tools must not run before approval");
    assert_eq!(roles(&out.value), ["user", "assistant"]);
    let st = agent.get_state(&cfg, false).await?;
    assert_eq!(st.next, ["tools", "tools"], "one pending tools task per call (V2)");
    let out = agent.invoke((), cfg.clone()).await?;
    assert_eq!(n.load(Ordering::SeqCst), 2);
    assert_eq!(roles(&out.value), ["user", "assistant", "tool", "tool", "assistant"]);
    assert_eq!(last_text(&out.value), "all good");
    Ok(())
}

#[tokio::test]
async fn approval_interrupt_for_tools_requiring_approval() -> R {
    let ran = Arc::new(AtomicUsize::new(0));
    let r = ran.clone();
    let dangerous: Arc<dyn Tool> = Arc::new(
        FnTool::new(ToolSpec::new("wipe", "wipe", json!({"type": "object"})), move |_, ctx| {
            r.fetch_add(1, Ordering::SeqCst);
            async move { Ok(ToolOutput::text(format!("wiped (approved={})", ctx.approval_granted))) }
        })
        .requiring_approval(),
    );
    for (answer, expect_ran, expect_text) in [(json!(true), 1, "wiped (approved=true)"), (json!({"approved": false, "reason": "too risky"}), 0, "rejected by the user. too risky")] {
        ran.store(0, Ordering::SeqCst);
        let model = Arc::new(FakeChatModel::new(vec![Response::tool_calls(vec![call("w", "wipe", json!({}))]), Response::text("end")]));
        let agent = create_react_agent(model, vec![dangerous.clone()], AgentOptions::new().checkpointer(Arc::new(InMemorySaver::new())))?;
        let cfg = RunConfig::thread("appr");
        let out = agent.invoke(user("wipe it"), cfg.clone()).await?;
        assert_eq!(out.interrupts.len(), 1);
        assert_eq!(out.interrupts[0].value["type"], "tool_approval");
        assert_eq!(out.interrupts[0].value["tool_call"]["name"], "wipe");
        assert_eq!(ran.load(Ordering::SeqCst), 0);
        let out = agent.invoke(Command::new().resume(answer), cfg).await?;
        assert_eq!(ran.load(Ordering::SeqCst), expect_ran);
        let tm = &out.value["messages"][2];
        assert!(tm["content"].as_str().unwrap().contains(expect_text), "{tm}");
    }
    Ok(())
}

#[tokio::test]
async fn checkpoints_persist_in_sqlite_across_agent_instances() -> R {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("agent.db");
    let n = Arc::new(AtomicUsize::new(0));
    let cfg = RunConfig::thread("persist");
    {
        let saver = Arc::new(SqliteSaver::from_path(&path).await?);
        let model = Arc::new(FakeChatModel::new(vec![Response::tool_calls(vec![call("c1", "weather", json!({"city": "Paris"}))])]));
        let agent = create_react_agent(model, vec![weather_tool(n.clone())], AgentOptions::new().checkpointer(saver).interrupt_before_tools())?;
        agent.invoke(user("go"), cfg.clone()).await?;
        assert_eq!(n.load(Ordering::SeqCst), 0);
    }
    // a brand-new saver + agent (as after a process restart) resumes the same thread
    let saver = Arc::new(SqliteSaver::from_path(&path).await?);
    let model = Arc::new(FakeChatModel::new(vec![Response::text("resumed answer")]));
    let agent = create_react_agent(model.clone(), vec![weather_tool(n.clone())], AgentOptions::new().checkpointer(saver.clone()).interrupt_before_tools())?;
    let st = agent.get_state(&cfg, false).await?;
    assert_eq!(st.next, ["tools"]);
    let out = agent.invoke((), cfg.clone()).await?;
    assert_eq!(n.load(Ordering::SeqCst), 1);
    assert_eq!(last_text(&out.value), "resumed answer");
    assert!(model.last_request().unwrap().messages.iter().any(|m| m.text() == "sunny in Paris"));
    let hist = agent.get_state_history(&cfg, None, None, None).await?;
    assert!(hist.len() >= 4, "history is stored in sqlite: {}", hist.len());
    Ok(())
}

#[tokio::test]
async fn pre_and_post_model_hooks() -> R {
    let seen_by_post = Arc::new(parking_lot_free::Cell::default());
    let sp = seen_by_post.clone();
    let pre = hook(|state, _| async move {
        let n = state["messages"].as_array().map(Vec::len).unwrap_or(0);
        Ok(json!({"llm_input_messages": [{"role": "user", "content": format!("trimmed view of {n} messages")}]}))
    });
    let post = hook(move |state, _| {
        let sp = sp.clone();
        async move {
            sp.push(state["messages"].as_array().unwrap().last().unwrap()["role"].as_str().unwrap().to_string());
            Ok(json!({}))
        }
    });
    let n = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(FakeChatModel::new(vec![Response::tool_calls(vec![call("c", "weather", json!({"city": "X"}))]), Response::text("fin")]));
    let agent = create_react_agent(model.clone(), vec![weather_tool(n.clone())], AgentOptions::new().pre_model_hook(pre).post_model_hook(post))?;
    let out = agent.invoke(user("hello"), RunConfig::new()).await?;
    assert_eq!(last_text(&out.value), "fin");
    assert_eq!(n.load(Ordering::SeqCst), 1);
    let reqs = model.requests();
    assert_eq!(reqs[0].messages.len(), 1);
    assert_eq!(reqs[0].messages[0].text(), "trimmed view of 1 messages");
    assert_eq!(reqs[1].messages[0].text(), "trimmed view of 3 messages");
    assert_eq!(seen_by_post.take(), vec!["assistant", "assistant"]);
    // the stored history is untouched
    assert_eq!(roles(&out.value), ["user", "assistant", "tool", "assistant"]);
    Ok(())
}

mod parking_lot_free {
    use std::sync::Mutex;
    #[derive(Default)]
    pub struct Cell(Mutex<Vec<String>>);
    impl Cell {
        pub fn push(&self, s: String) {
            self.0.lock().unwrap().push(s);
        }
        pub fn take(&self) -> Vec<String> {
            std::mem::take(&mut self.0.lock().unwrap())
        }
    }
}

#[tokio::test]
async fn return_direct_tools_end_the_run() -> R {
    let t: Arc<dyn Tool> = Arc::new(Direct);
    for version in [AgentVersion::V1, AgentVersion::V2] {
        let model = Arc::new(FakeChatModel::new(vec![Response::tool_calls(vec![call("c", "answer", json!({}))]), Response::text("must not be asked")]));
        let agent = create_react_agent(model.clone(), vec![t.clone()], AgentOptions::new().version(version))?;
        let out = agent.invoke(user("q"), RunConfig::new()).await?;
        assert_eq!(roles(&out.value), ["user", "assistant", "tool"], "{version:?}");
        assert_eq!(model.call_count(), 1);
    }
    Ok(())
}

#[tokio::test]
async fn step_guard_answers_sorry_instead_of_recursion_error() -> R {
    let n = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(FakeChatModel::endless_tool_calls("weather", json!({"city": "Loop"})));
    let agent = create_react_agent(model, vec![weather_tool(n)], AgentOptions::new())?;
    let out = agent.invoke(user("loop"), RunConfig::new().with_recursion_limit(6)).await?;
    assert_eq!(last_text(&out.value), "Sorry, need more steps to process this request.");
    assert!(out.value["messages"].as_array().unwrap().last().unwrap()["tool_calls"].is_null());
    Ok(())
}

#[tokio::test]
async fn invalid_chat_history_is_rejected() -> R {
    let model = Arc::new(FakeChatModel::always("x"));
    let agent = create_react_agent(model.clone(), vec![], AgentOptions::new())?;
    let input = json!({"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"id": "dangling", "name": "t", "arguments": {}}]}
    ]});
    let err = agent.invoke(input, RunConfig::new()).await.unwrap_err();
    assert!(err.to_string().contains("INVALID_CHAT_HISTORY"), "{err}");
    assert_eq!(model.call_count(), 0);
    Ok(())
}

#[tokio::test]
async fn tool_command_updates_state_and_store_is_injected() -> R {
    use warpra::{BaseStore, InMemoryStore};
    let store: Arc<dyn BaseStore> = Arc::new(InMemoryStore::new());
    let setter: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("remember", "save", json!({"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]})), |args, ctx| async move {
        let st = injected_store().expect("store injected");
        st.put(&["facts".to_string()], "last", json!({"fact": args["fact"]}), None).await.map_err(|e| NexuraError::Other(e.to_string()))?;
        let seen_msgs = ctx.state.as_ref().and_then(|s| s["messages"].as_array()).map(Vec::len).unwrap_or(0);
        Ok(command_output(format!("saved (state had {seen_msgs} messages)"), &Command::new().update(json!({"fact": args["fact"]}))))
    }));
    let model = Arc::new(FakeChatModel::new(vec![Response::tool_calls(vec![call("r", "remember", json!({"fact": "sky is blue"}))]), Response::text("noted")]));
    // the agent graph has no `fact` channel, so drive the ToolNode in a custom graph
    let mut g = warpra::StateGraph::new().messages("messages").last_value("fact");
    g.add_node_fn("model", {
        let model = model.clone();
        move |state: Value, _| {
            let model = model.clone();
            async move {
                let msgs: Vec<nexura_core::Message> = serde_json::from_value(state["messages"].clone())?;
                let r = model.generate(nexura_core::GenerationRequest::new(msgs), &nexura_core::ExecutionContext::new()).await?;
                Ok::<Value, warpra::NodeError>(json!({"messages": [r.message]}))
            }
        }
    })?;
    g.add_node("tools", ToolNode::new(vec![setter]))?;
    g.add_edge(warpra::START, "model")?;
    g.add_conditional_edges("model", |s: &Value| tools_condition(s), None)?;
    g.add_edge("tools", "model")?;
    let app = g.compile(warpra::CompileOpts::new().store(store.clone()))?;
    let out = app.invoke(user("remember"), RunConfig::new()).await?;
    assert_eq!(out.value["fact"], "sky is blue");
    let msgs = out.value["messages"].as_array().unwrap();
    assert_eq!(msgs[2]["role"], "tool");
    assert_eq!(msgs[2]["content"], "saved (state had 2 messages)");
    assert_eq!(msgs[3]["content"], "noted");
    assert_eq!(store.get(&["facts".to_string()], "last").await?.unwrap().value, json!({"fact": "sky is blue"}));
    Ok(())
}

struct Direct;

#[async_trait::async_trait]
impl Tool for Direct {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new("answer", "final", json!({"type": "object"}))
    }
    fn tags(&self) -> Vec<String> {
        vec![RETURN_DIRECT_TAG.to_string()]
    }
    async fn call(&self, _a: Value, _c: &nexura_core::ToolContext) -> nexura_core::Result<ToolOutput> {
        Ok(ToolOutput::text("42"))
    }
}

#[tokio::test]
async fn prompt_variants() -> R {
    use nexura_core::Message;
    let model = Arc::new(FakeChatModel::always("ok"));
    let a = create_react_agent(model.clone(), vec![], AgentOptions::new().with_prompt(Prompt::Message(Message::system("custom"))))?;
    a.invoke(user("hi"), RunConfig::new()).await?;
    assert_eq!(model.last_request().unwrap().messages[0].text(), "custom");
    let f: PromptFn = Arc::new(|state, _| {
        let n = state["messages"].as_array().map(Vec::len).unwrap_or(0);
        vec![Message::system(format!("history has {n}")), Message::user("rewritten")]
    });
    let a = create_react_agent(model.clone(), vec![], AgentOptions::new().with_prompt(Prompt::Func(f)).name("bot"))?;
    let out = a.invoke(user("hi"), RunConfig::new()).await?;
    let req = model.last_request().unwrap();
    assert_eq!((req.messages[0].text(), req.messages[1].text()), ("history has 1", "rewritten"));
    assert_eq!(out.value["messages"][1]["name"], "bot");
    // no prompt, no tools: just the history
    let a = create_react_agent(model.clone(), vec![], AgentOptions::new())?;
    a.invoke(user("plain"), RunConfig::new()).await?;
    assert_eq!(model.last_request().unwrap().messages.len(), 1);
    Ok(())
}

fn streaming_model() -> Arc<FakeChatModel> {
    Arc::new(
        FakeChatModel::new(vec![
            Response::tool_calls(vec![call("c1", "weather", json!({"city": "Paris", "units": "metric"}))]),
            Response::text("Paris is sunny today"),
        ])
        .with_chunk_size(5),
    )
}

fn strip_ids(mut v: Value) -> Value {
    for m in v["messages"].as_array_mut().unwrap() {
        m.as_object_mut().unwrap().remove("id");
    }
    v
}

#[tokio::test]
async fn streamed_agent_emits_chunks_then_the_same_complete_message() -> R {
    use futures::StreamExt;
    use warpra::{StreamMode, StreamOpts};

    // reference: no `messages` mode -> `generate`
    let n = Arc::new(AtomicUsize::new(0));
    let plain_model = streaming_model();
    let plain = create_react_agent(plain_model.clone(), vec![weather_tool(n.clone())], AgentOptions::new())?;
    let reference = plain.invoke(user("weather?"), RunConfig::new()).await?.value;
    assert!(plain_model.calls().iter().all(|c| !c.streamed), "no messages mode: generate is used");

    // streamed run
    let model = streaming_model();
    let agent = create_react_agent(model.clone(), vec![weather_tool(n.clone())], AgentOptions::new())?;
    let events: Vec<_> = agent.stream(user("weather?"), RunConfig::new(), &[StreamMode::Messages, StreamMode::Values], StreamOpts::default()).collect().await;
    assert!(model.calls().iter().all(|c| c.streamed), "messages mode: stream is used");
    let mut msgs: Vec<Value> = Vec::new();
    let mut last_values = Value::Null;
    for e in events {
        let e = e?;
        match e.mode() {
            StreamMode::Messages => msgs.push(e.data()),
            StreamMode::Values => last_values = e.data(),
            _ => {}
        }
    }
    assert_eq!(strip_ids(last_values.clone()), strip_ids(reference.clone()), "final state equals the non-streamed one");

    let chunks: Vec<&Value> = msgs.iter().map(|m| &m[0]).filter(|m| m["chunk"] == true).collect();
    let complete: Vec<&Value> = msgs.iter().map(|m| &m[0]).filter(|m| m["chunk"] != true && m["role"] == "assistant").collect();
    // text chunks of the second turn: "Paris is sunny today" in pieces of 5 bytes
    let text: String = chunks.iter().filter_map(|c| c["content"].as_str()).collect();
    assert_eq!(text, "Paris is sunny today");
    assert!(chunks.iter().filter(|c| c["content"].is_string()).count() > 2);
    // tool-call fragments of the first turn reassemble to the arguments
    let frags: Vec<&Value> = chunks.iter().copied().filter(|c| c["tool_calls"].is_array()).collect();
    assert!(frags.len() > 2);
    assert_eq!(frags[0]["tool_calls"][0]["id"], "c1");
    assert_eq!(frags[0]["tool_calls"][0]["name"], "weather");
    let args: String = frags.iter().filter_map(|c| c["tool_calls"][0]["arguments"].as_str()).collect();
    assert_eq!(serde_json::from_str::<Value>(&args)?, json!({"city": "Paris", "units": "metric"}));

    // every chunk sequence is followed by one complete message with the same id
    assert_eq!(complete.len(), 2);
    let ai: Vec<&Value> = last_values["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "assistant").collect();
    for (c, a) in complete.iter().zip(&ai) {
        assert_eq!(c, a, "streamed complete message equals the state message");
    }
    assert_eq!(complete[0]["tool_calls"][0]["name"], "weather");
    assert_eq!(complete[0]["tool_calls"][0]["arguments"], json!({"city": "Paris", "units": "metric"}));
    assert_eq!(complete[1]["content"], "Paris is sunny today");
    assert_eq!(chunks.iter().find(|c| c["content"].is_string()).unwrap()["id"], complete[1]["id"]);
    // chunks precede their complete message
    let pos = |f: &dyn Fn(&Value) -> bool| msgs.iter().position(|m| f(&m[0])).unwrap();
    assert!(pos(&|m| m["chunk"] == true && m["content"].is_string()) < pos(&|m| m["chunk"] != true && m["content"] == "Paris is sunny today"));
    Ok(())
}

#[tokio::test]
async fn messages_mode_falls_back_to_generate_for_non_streaming_models() -> R {
    use futures::StreamExt;
    use nexura_core::ProviderCapabilities;
    use warpra::{StreamMode, StreamOpts};
    let model = Arc::new(FakeChatModel::new(vec![Response::text("hello")]).with_capabilities(ProviderCapabilities { can_stream: false, ..ProviderCapabilities::full_chat() }));
    let agent = create_react_agent(model.clone(), vec![], AgentOptions::new())?;
    let events: Vec<_> = agent.stream(user("hi"), RunConfig::new(), &[StreamMode::Messages], StreamOpts::default()).collect().await;
    let msgs: Vec<Value> = events.into_iter().map(|e| e.map(|e| e.data())).collect::<Result<_, _>>()?;
    assert_eq!(msgs.len(), 1);
    assert_eq!(msgs[0][0]["content"], "hello");
    assert!(msgs[0][0]["chunk"].is_null());
    Ok(())
}
