mod common;

use std::sync::Arc;

use common::*;
use nexura_agents::teams::{RouterAgent, SequentialAgent, Selector, Supervisor, TeamStatus};
use nexura_agents::{Agent, AgentBuilder, Decisions, InMemorySessionStore, JsonFileSessionStore, RunConfig, RunEventType, RunStatus, Runner, SessionStore};
use nexura_core::{FnTool, NexuraError, Role, Tool, ToolOutput, ToolSpec};
use serde_json::json;

fn agent(model: Arc<ScriptedModel>) -> AgentBuilder {
    Agent::builder("s").instructions("sys prompt").model(model)
}

#[tokio::test]
async fn session_is_required_and_exclusive_with_history() {
    let a = agent(ScriptedModel::responses(vec![text("x")])).build().unwrap();
    let runner = Runner::builder().session_store(Arc::new(InMemorySessionStore::new())).build().unwrap();
    let e = runner.run(&a, "hi").await.unwrap_err();
    assert!(e.to_string().contains("Explicit session_id is required when using a session store."), "{e}");
    let e = runner.run_with(&a, "hi", RunConfig::default().with_session("s").with_history(vec![])).await.unwrap_err();
    assert!(e.to_string().contains("Cannot provide both explicit history and a session store."), "{e}");
}

#[tokio::test]
async fn sessions_carry_history_state_and_never_duplicate_the_system_prompt() {
    let store = InMemorySessionStore::new();
    let model = ScriptedModel::endless(|n| text(&format!("answer {n}")));
    let a = agent(model.clone()).build().unwrap();
    let runner = Runner::builder().session_store(Arc::new(store.clone())).build().unwrap();
    runner.run_with(&a, "first", RunConfig::default().with_session("s").with_state("k", json!(1))).await.unwrap();
    let r2 = runner.run_with(&a, "second", RunConfig::default().with_session("s")).await.unwrap();
    let texts: Vec<&str> = r2.messages.iter().map(|m| m.text()).collect();
    assert_eq!(texts, vec!["sys prompt", "first", "answer 1", "second", "answer 2"]);
    assert_eq!(r2.state["k"], 1, "state is restored from the session");
    let snap = store.get("s").await.unwrap().unwrap();
    assert_eq!(snap.revision, 2);
    assert_eq!(snap.messages.len(), 5);
    assert_eq!(snap.state["k"], 1);
    // the model saw the whole history on turn 2
    assert_eq!(model.requests.lock()[1].messages.len(), 4);
}

#[tokio::test]
async fn a_failed_run_leaves_the_session_unchanged() {
    let store = InMemorySessionStore::new();
    let ok = agent(ScriptedModel::responses(vec![text("fine")])).build().unwrap();
    let bad = agent(ScriptedModel::new(vec![Turn::Err(NexuraError::Other("down".into()))])).build().unwrap();
    let runner = Runner::builder().session_store(Arc::new(store.clone())).build().unwrap();
    runner.run_with(&ok, "hello", RunConfig::default().with_session("s")).await.unwrap();
    assert!(runner.run_with(&bad, "boom", RunConfig::default().with_session("s")).await.is_err());
    let snap = store.get("s").await.unwrap().unwrap();
    assert_eq!(snap.revision, 1);
    assert_eq!(snap.messages.len(), 3);
}

#[tokio::test]
async fn concurrent_modification_surfaces_as_failure_before_run_completed() {
    let store = InMemorySessionStore::new();
    let s2 = store.clone();
    let meddle: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("meddle", "", json!({"type":"object"})), move |_, _| {
        let s2 = s2.clone();
        async move {
            // another writer bumps the session while this run is in flight
            let snap = s2.get("s").await.unwrap();
            let rev = snap.as_ref().map(|s| s.revision).unwrap_or(0);
            s2.save("s", &[nexura_core::Message::user("intruder")], rev, None).await.unwrap();
            Ok(ToolOutput::text("ok"))
        }
    }));
    let a = agent(ScriptedModel::responses(vec![call("1", "meddle", json!({})), text("done")])).tool(meddle).build().unwrap();
    let runner = Runner::builder().session_store(Arc::new(store.clone())).build().unwrap();
    let mut events = Vec::new();
    let mut err = None;
    let mut stream = runner.run_streamed_with(&a, "go", RunConfig::default().with_session("s"));
    use futures::StreamExt;
    while let Some(i) = stream.next().await {
        match i {
            Ok(e) => events.push(e),
            Err(e) => err = Some(e),
        }
    }
    assert!(matches!(err, Some(NexuraError::SessionConflict { .. })), "{err:?}");
    let ks = event_kinds(&events);
    assert!(!ks.contains(&RunEventType::RunCompleted));
    assert_eq!(*ks.last().unwrap(), RunEventType::RunFailed);
    assert!(ks.contains(&RunEventType::FinalOutput), "the conflict is found when saving, after the answer");
}

#[tokio::test]
async fn file_store_persists_across_store_instances() {
    let dir = tempfile::tempdir().unwrap();
    let model = ScriptedModel::endless(|n| text(&format!("r{n}")));
    let a = agent(model).build().unwrap();
    let r1 = Runner::builder().session_store(Arc::new(JsonFileSessionStore::open(dir.path()).unwrap())).build().unwrap();
    r1.run_with(&a, "one", RunConfig::default().with_session("user:1/chat")).await.unwrap();
    let r2 = Runner::builder().session_store(Arc::new(JsonFileSessionStore::open(dir.path()).unwrap())).build().unwrap();
    let r = r2.run_with(&a, "two", RunConfig::default().with_session("user:1/chat")).await.unwrap();
    assert_eq!(r.messages.len(), 5);
    let reopened = JsonFileSessionStore::open(dir.path()).unwrap();
    assert_eq!(reopened.get("user:1/chat").await.unwrap().unwrap().revision, 2);
}

#[tokio::test]
async fn paused_run_in_a_session_saves_nothing_until_completion() {
    let store = InMemorySessionStore::new();
    let gated: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("act", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("acted")) }).requiring_approval());
    let a = agent(ScriptedModel::responses(vec![call("1", "act", json!({})), text("finished")])).tool(gated).build().unwrap();
    let runner = Runner::builder().session_store(Arc::new(store.clone())).build().unwrap();
    let r = runner.run_with(&a, "go", RunConfig::default().with_session("s")).await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    assert!(store.get("s").await.unwrap().is_none());
    let i = r.interruption.unwrap();
    let done = runner.resume(&a, &i, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.final_output, "finished");
    assert_eq!(store.get("s").await.unwrap().unwrap().revision, 1);
}

fn member(name: &str, replies: Vec<&str>) -> Agent {
    Agent::builder(name).description(format!("{name} member")).model(ScriptedModel::responses(replies.into_iter().map(text).collect())).build().unwrap()
}

#[tokio::test]
async fn sequential_team_pipes_outputs_and_sums_usage() {
    let m1 = Agent::builder("draft").model(ScriptedModel::responses(vec![text_usage("rough draft", 5, 5)])).build().unwrap();
    let m1_model = ScriptedModel::responses(vec![text_usage("rough draft", 5, 5)]);
    let _ = m1;
    let writer = Agent::builder("writer").model(m1_model).build().unwrap();
    let editor_model = ScriptedModel::responses(vec![text_usage("polished", 7, 3)]);
    let editor = Agent::builder("editor").model(editor_model.clone()).build().unwrap();
    let team = SequentialAgent::new("pipeline", vec![writer, editor]).unwrap();
    let r = team.run("write about rust").await.unwrap();
    assert_eq!(r.status, TeamStatus::Completed);
    assert_eq!(r.final_output(), "polished");
    assert_eq!(r.steps.iter().map(|s| s.path.as_str()).collect::<Vec<_>>(), vec!["0", "1"]);
    assert_eq!(r.usage.total_tokens, Some(20));
    let editor_input = editor_model.requests.lock()[0].messages.iter().find(|m| m.role == Role::User).unwrap().text().to_string();
    assert_eq!(editor_input, "rough draft");
    let kinds = event_kinds(&r.events);
    assert_eq!(kinds.first(), Some(&RunEventType::TeamStarted));
    assert_eq!(kinds.last(), Some(&RunEventType::TeamCompleted));
    assert_eq!(kinds.iter().filter(|k| **k == RunEventType::MemberCompleted).count(), 2);
    assert!(SequentialAgent::new("x", vec![]).is_err());
}

#[tokio::test]
async fn sequential_team_custom_handoff_and_failure_propagation() {
    let a = member("a", vec!["first"]);
    let b_model = ScriptedModel::responses(vec![text("second")]);
    let b = Agent::builder("b").model(b_model.clone()).build().unwrap();
    let team = SequentialAgent::new("t", vec![a, b]).unwrap().handoff(|orig, prev| format!("{orig} / {}", prev.final_output));
    team.run("task").await.unwrap();
    assert_eq!(b_model.requests.lock()[0].messages.iter().find(|m| m.role == Role::User).unwrap().text(), "task / first");

    let bad = Agent::builder("bad").model(ScriptedModel::new(vec![Turn::Err(NexuraError::Other("member down".into()))])).build().unwrap();
    let never = member("never", vec!["x"]);
    let team = SequentialAgent::new("t", vec![bad, never]).unwrap();
    assert!(team.run("task").await.unwrap_err().to_string().contains("member down"));
}

#[tokio::test]
async fn router_with_function_and_manager_selectors() {
    let billing = member("billing", vec!["billing says hi"]);
    let support = member("support", vec!["support says hi"]);
    let router = RouterAgent::new("r", Selector::Function(Arc::new(|p| if p.contains("invoice") { "Billing".into() } else { "support".into() })), vec![billing.clone(), support.clone()]).unwrap();
    let r = router.run("where is my invoice").await.unwrap();
    assert_eq!(r.final_output(), "billing says hi");
    assert_eq!(r.stop_reason.as_deref(), Some("routed:billing"));

    let manager_model = ScriptedModel::responses(vec![text("  \"support\".  ")]);
    let manager = Agent::builder("manager").model(manager_model.clone()).build().unwrap();
    let router = RouterAgent::new("r", Selector::Manager(manager), vec![member("billing", vec!["b"]), support]).unwrap();
    let r = router.run("help me").await.unwrap();
    assert_eq!(r.final_output(), "support says hi");
    assert_eq!(r.steps[0].path, "select-1");
    let prompt = manager_model.requests.lock()[0].messages.iter().find(|m| m.role == Role::User).unwrap().text().to_string();
    assert!(prompt.contains("- billing: billing member") && prompt.contains("Task:\nhelp me"), "{prompt}");

    // an answer that is not a member is an error
    let router = RouterAgent::new("r", Selector::Function(Arc::new(|_| "nobody".into())), vec![billing]).unwrap();
    assert!(router.run("x").await.is_err());
    assert!(RouterAgent::new("r", Selector::Function(Arc::new(|_| "a".into())), vec![member("a", vec![]), member("A", vec![])]).is_err());
}

#[tokio::test]
async fn supervisor_loops_until_finish_or_max_turns() {
    let researcher_model = ScriptedModel::responses(vec![text("fact: sky is blue")]);
    let researcher = Agent::builder("researcher").model(researcher_model).build().unwrap();
    let writer_model = ScriptedModel::responses(vec![text("Final: the sky is blue")]);
    let writer = Agent::builder("writer").model(writer_model.clone()).build().unwrap();
    let manager = Agent::builder("manager").model(ScriptedModel::responses(vec![text("researcher"), text("writer"), text("FINISH")])).build().unwrap();
    let sup = Supervisor::new("sup", Selector::Manager(manager), vec![researcher, writer], 5).unwrap();
    let r = sup.run("why is the sky blue").await.unwrap();
    assert_eq!(r.final_output(), "Final: the sky is blue");
    assert_eq!(r.stop_reason.as_deref(), Some("finish"));
    assert_eq!(r.steps.iter().map(|s| s.path.as_str()).collect::<Vec<_>>(), vec!["select-1", "turn-1:researcher", "select-2", "turn-2:writer", "select-3"]);
    let writer_prompt = writer_model.requests.lock()[0].messages.iter().find(|m| m.role == Role::User).unwrap().text().to_string();
    assert!(writer_prompt.contains("Conversation so far:\nresearcher: fact: sky is blue"), "{writer_prompt}");

    let endless = Agent::builder("e").model(ScriptedModel::endless(|n| text(&format!("e{n}")))).build().unwrap();
    let sup = Supervisor::new("sup", Selector::Function(Arc::new(|_| "e".into())), vec![endless], 3).unwrap();
    let r = sup.run("loop").await.unwrap();
    assert_eq!(r.stop_reason.as_deref(), Some("max_turns(3)"));
    assert_eq!(r.steps.len(), 3);
}

#[tokio::test]
async fn a_paused_member_pauses_the_team_with_its_interruption() {
    let gated: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("act", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("acted")) }).requiring_approval());
    let a = Agent::builder("acts").model(ScriptedModel::responses(vec![call("1", "act", json!({})), text("done")])).tool(gated).build().unwrap();
    let after = member("after", vec!["never"]);
    let team = SequentialAgent::new("t", vec![a.clone(), after]).unwrap();
    let r = team.run("go").await.unwrap();
    assert_eq!(r.status, TeamStatus::Paused);
    assert_eq!(r.steps.len(), 1, "later members are not started");
    assert_eq!(r.pending.len(), 1);
    assert_eq!(r.pending[0].0, "0");
    assert_eq!(*event_kinds(&r.events).last().unwrap(), RunEventType::TeamPaused);
    // the member can be resumed with the normal runner API
    let done = Runner::new().resume(&a, &r.pending[0].1, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.final_output, "done");
}
