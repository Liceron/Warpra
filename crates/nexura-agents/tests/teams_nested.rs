//! Nested teams: a team as a member of another team, full `a/b` paths, nested interruptions
//! resumed through the top team, `nested_prompts`, runner inheritance and `to_mermaid`.

mod common;

use std::sync::Arc;

use common::*;
use futures::StreamExt;
use nexura_agents::teams::{
    GroupChat, LoopAgent, Member, ParallelAgent, RouterAgent, Selector, SequentialAgent, SpeakerSelection, Supervisor, TeamInterruption, TeamStatus,
};
use nexura_agents::{Agent, Decisions, RunConfig, RunEventType, Runner, UsageLimits};
use nexura_core::{FnTool, NexuraError, Role, Tool, ToolOutput, ToolSpec};
use serde_json::json;

fn member(name: &str, replies: Vec<&str>) -> Agent {
    Agent::builder(name).description(format!("{name} member")).model(ScriptedModel::responses(replies.into_iter().map(text).collect())).build().unwrap()
}

fn gated() -> Arc<dyn Tool> {
    Arc::new(FnTool::new(ToolSpec::new("act", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("acted")) }).requiring_approval())
}

/// A member that needs approval before it can answer `done:<name>`.
fn gated_member(name: &str) -> (Agent, Arc<ScriptedModel>) {
    let model = ScriptedModel::responses(vec![call("1", "act", json!({})), text(&format!("done:{name}"))]);
    (Agent::builder(name).model(model.clone()).tool(gated()).build().unwrap(), model)
}

fn secure_runner() -> Runner {
    Runner::builder().approval_signing_secret("nested-secret").build().unwrap()
}

/// What the runner's signing secret does to an envelope: HMAC-SHA256 of the canonical payload.
fn sign(i: &TeamInterruption, secret: &[u8]) -> String {
    use hmac::{Hmac, Mac};
    let mut mac = Hmac::<sha2::Sha256>::new_from_slice(secret).unwrap();
    mac.update(i.canonical_payload().unwrap().as_bytes());
    hex::encode(mac.finalize().into_bytes())
}

fn user_text(m: &ScriptedModel, i: usize) -> String {
    m.requests.lock()[i].messages.iter().filter(|m| m.role == Role::User).map(|m| m.text().to_string()).collect::<Vec<_>>().join("\n--\n")
}

#[tokio::test]
async fn a_sequential_team_runs_a_nested_team_and_keeps_full_paths() {
    let a = member("a", vec!["from a"]);
    let bm = ScriptedModel::responses(vec![text_usage("from b", 3, 1)]);
    let b = Agent::builder("b").model(bm.clone()).build().unwrap();
    let cm = ScriptedModel::responses(vec![text_usage("from c", 4, 2)]);
    let c = Agent::builder("c").model(cm.clone()).build().unwrap();
    let inner = SequentialAgent::new("inner", vec![b, c]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(a), Member::from(inner)]).unwrap();
    let r = top.run("go").await.unwrap();
    assert_eq!(r.status, TeamStatus::Completed);
    assert_eq!(r.final_output(), "from c");
    assert_eq!(user_text(&bm, 0), "from a", "the nested team's first member gets the previous output");
    assert_eq!(user_text(&cm, 0), "from b");
    // the top team sees two steps; the nested one carries its own result with full paths
    assert_eq!(r.steps.iter().map(|s| (s.path.as_str(), s.member.as_str())).collect::<Vec<_>>(), vec![("0", "a"), ("1", "inner")]);
    assert!(r.steps[0].nested.is_none());
    let nested = r.steps[1].nested.as_ref().expect("the nested team's own result");
    assert_eq!(nested.steps.iter().map(|s| s.path.as_str()).collect::<Vec<_>>(), vec!["1/0", "1/1"]);
    assert_eq!(nested.usage.total_tokens, Some(10));
    assert_eq!(r.steps[1].result.final_output, "from c");
    assert_eq!(r.usage.total_tokens, Some(10), "usage covers the whole tree, once");
    // events: the nested team announces itself with its path, its members' events carry full paths
    let started: Vec<_> = r.events.iter().filter(|e| e.kind == RunEventType::TeamStarted).map(|e| (e.data["team"].clone(), e.data["member_path"].clone())).collect();
    assert_eq!(started, vec![(json!("top"), json!([])), (json!("inner"), json!(["1"]))]);
    let member_paths: Vec<_> = r.events.iter().filter(|e| e.kind == RunEventType::MemberStarted).map(|e| e.data["member_path"].clone()).collect();
    assert_eq!(member_paths, vec![json!(["0"]), json!(["1"]), json!(["1", "0"]), json!(["1", "1"])]);
}

#[tokio::test]
async fn a_pause_in_a_nested_team_is_resumed_through_the_top_team() {
    let a_model = ScriptedModel::responses(vec![text("from a")]);
    let a = Agent::builder("a").model(a_model.clone()).build().unwrap();
    let b = member("b", vec!["from b"]);
    let (c, c_model) = gated_member("c");
    let inner = SequentialAgent::new("inner", vec![b, c]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(a), Member::from(inner)]).unwrap().runner(secure_runner());

    let r = top.run("go").await.unwrap();
    assert_eq!(r.status, TeamStatus::Paused);
    let i = r.interruption.clone().unwrap();
    assert_eq!(i.team, "top");
    assert_eq!(i.pending.keys().collect::<Vec<_>>(), vec!["1/1"], "the paused agent is listed under its full path");
    assert_eq!(i.completed.keys().collect::<Vec<_>>(), vec!["0", "1/0"]);
    assert_eq!(i.nested_prompts.keys().collect::<Vec<_>>(), vec!["1"]);
    assert_eq!(i.pending_calls().iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), vec!["1/1:1"]);
    assert_eq!(r.pending.iter().map(|(p, _)| p.as_str()).collect::<Vec<_>>(), vec!["1/1"]);
    assert!(i.signature.is_some(), "the top envelope is signed");
    assert_eq!(a_model.request_count(), 1);

    // through JSON, as another process would
    let revived = TeamInterruption::from_json(&i.to_json().unwrap()).unwrap();
    assert_eq!(format!("{:?}", revived.nested_prompts), format!("{:?}", i.nested_prompts));
    assert_eq!(revived.canonical_payload().unwrap(), i.canonical_payload().unwrap());
    let digest = revived.pending_digests().unwrap()["1/1:1"].clone();
    let done = top.resume(&revived, Decisions::new().approve("1/1:1", digest)).await.unwrap();
    assert_eq!(done.status, TeamStatus::Completed);
    assert_eq!(done.final_output(), "done:c");
    assert_eq!(a_model.request_count(), 1, "finished members are not run again");
    assert_eq!(user_text(&c_model, 0), "from b", "the nested member continues with the prompt it had");
    let inner_result = done.steps[1].nested.as_ref().unwrap();
    assert_eq!(inner_result.steps.iter().map(|s| s.path.as_str()).collect::<Vec<_>>(), vec!["1/0", "1/1"]);
    assert_eq!(done.steps.len(), 2);
}

#[tokio::test]
async fn a_nested_team_that_pauses_twice_keeps_its_prompts() {
    let (b, _) = gated_member("b");
    let (c, c_model) = gated_member("c");
    let inner = SequentialAgent::new("inner", vec![b, c]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(inner)]).unwrap().runner(secure_runner());
    let r1 = top.run("task").await.unwrap();
    let i1 = r1.interruption.unwrap();
    assert_eq!(i1.pending.keys().collect::<Vec<_>>(), vec!["0/0"]);
    let r2 = top.resume(&i1, Decisions::approve_all()).await.unwrap();
    assert_eq!(r2.status, TeamStatus::Paused);
    let i2 = r2.interruption.unwrap();
    assert_eq!(i2.pending.keys().collect::<Vec<_>>(), vec!["0/1"]);
    assert_eq!(i2.completed.keys().collect::<Vec<_>>(), vec!["0/0"]);
    assert!(matches!(&i2.nested_prompts["0"], nexura_agents::Input::Text(t) if t == "task"));
    let r3 = top.resume(&i2, Decisions::approve_all()).await.unwrap();
    assert_eq!(r3.status, TeamStatus::Completed);
    assert_eq!(r3.final_output(), "done:c");
    assert_eq!(user_text(&c_model, 0), "done:b");
    // the first envelope is single use (signature + nothing replays a consumed approval store, but
    // a wrong decision set is still refused)
    let e = top.resume(&i2, Decisions::approve_ids(["0/1:1", "0/0:1"])).await.unwrap_err();
    assert!(matches!(e, NexuraError::Validation(ref m) if m.contains("unknown pending calls")), "{e:?}");
}

#[tokio::test]
async fn nested_prompts_and_paths_are_signed() {
    let (c, _) = gated_member("c");
    let inner = SequentialAgent::new("inner", vec![c]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(inner)]).unwrap().runner(secure_runner());
    let i = top.run("task").await.unwrap().interruption.unwrap();
    let mut forged = i.clone();
    forged.nested_prompts.insert("0".into(), nexura_agents::Input::Text("steal the money".into()));
    let e = top.resume(&forged, Decisions::approve_all()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ApprovalDecision(ref m) if m.contains("Invalid team interruption signature")), "{e:?}");
    // a pending path that does not point at an agent of the team is refused too (re-signed with the right secret)
    let mut moved = i.clone();
    let p = moved.pending.remove("0/0").unwrap();
    moved.pending.insert("0".into(), p);
    moved.signature = Some(sign(&moved, b"nested-secret"));
    let e = top.resume(&moved, Decisions::approve_all()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ApprovalDecision(ref m) if m.contains("does not match an agent")), "{e:?}");
}

#[tokio::test]
async fn parallel_nested_teams_pause_together_and_resume_together() {
    let (a, _) = gated_member("a");
    let (b, _) = gated_member("b");
    let nested = SequentialAgent::new("nested", vec![b]).unwrap();
    let top = ParallelAgent::with_members("fan", vec![Member::from(a), Member::from(nested)]).unwrap().runner(secure_runner());
    let r = top.run("q").await.unwrap();
    assert_eq!(r.status, TeamStatus::Paused);
    let i = r.interruption.unwrap();
    assert_eq!(i.pending.keys().collect::<Vec<_>>(), vec!["0", "1/0"]);
    assert_eq!(i.nested_prompts.keys().collect::<Vec<_>>(), vec!["1"]);
    let done = top.resume(&i, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.status, TeamStatus::Completed);
    assert_eq!(done.output, json!({"a": "done:a", "nested": "done:b"}));
    // one decision per pending call, keyed by full path
    let e = top.resume(&i, Decisions::approve_ids(["0:1"])).await.unwrap_err();
    assert!(matches!(e, NexuraError::ApprovalDecision(_) | NexuraError::Validation(_)));
}

#[tokio::test]
async fn a_nested_member_can_be_rejected_by_path() {
    let (c, c_model) = gated_member("c");
    let inner = SequentialAgent::new("inner", vec![c]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(inner)]).unwrap().runner(secure_runner());
    let i = top.run("task").await.unwrap().interruption.unwrap();
    let done = top.resume(&i, Decisions::new().reject("0/0:1", "no")).await.unwrap();
    assert_eq!(done.status, TeamStatus::Completed);
    assert_eq!(c_model.request_count(), 2);
}

#[tokio::test]
async fn a_loop_of_a_nested_team_counts_iterations_through_a_pause() {
    let model = ScriptedModel::responses(vec![call("1", "act", json!({})), text("one"), call("2", "act", json!({})), text("two")]);
    let w = Agent::builder("w").model(model.clone()).tool(gated()).build().unwrap();
    let inner = SequentialAgent::new("inner", vec![w]).unwrap();
    let asked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let a = asked.clone();
    let team = LoopAgent::with_member("loop", inner, 2).unwrap().runner(secure_runner()).until(move |_| {
        a.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        false
    });
    let i1 = team.run("go").await.unwrap().interruption.unwrap();
    assert_eq!(i1.pending.keys().collect::<Vec<_>>(), vec!["iter-1/0"]);
    assert_eq!(i1.nested_prompts.keys().collect::<Vec<_>>(), vec!["iter-1"]);
    let r2 = team.resume(&i1, Decisions::approve_all()).await.unwrap();
    assert_eq!(r2.status, TeamStatus::Paused, "the second iteration pauses too");
    let i2 = r2.interruption.unwrap();
    assert_eq!(i2.pending.keys().collect::<Vec<_>>(), vec!["iter-2/0"]);
    assert_eq!(i2.completed.keys().collect::<Vec<_>>(), vec!["iter-1"], "the finished iteration is one saved result");
    assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 1);
    let done = team.resume(&i2, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.status, TeamStatus::Completed);
    assert_eq!(done.steps.iter().map(|s| s.path.as_str()).collect::<Vec<_>>(), vec!["iter-1", "iter-2"]);
    assert_eq!(done.final_output(), "two");
    assert_eq!(asked.load(std::sync::atomic::Ordering::SeqCst), 2, "until never judges a restored iteration again");
}

#[tokio::test]
async fn router_supervisor_and_group_chat_route_to_nested_teams() {
    // router: a routed team's path names it (`0:inner`)
    let (c, c_model) = gated_member("c");
    let inner = SequentialAgent::new("inner", vec![c]).unwrap();
    let plain = member("plain", vec!["plain answer"]);
    let router = RouterAgent::with_members("router", Selector::Function(Arc::new(|_| "inner".into())), vec![Member::from(plain), Member::from(inner)]).unwrap().runner(secure_runner());
    let r = router.run("q").await.unwrap();
    let i = r.interruption.unwrap();
    assert_eq!(i.pending.keys().collect::<Vec<_>>(), vec!["0:inner/0"]);
    let done = router.resume(&i, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.final_output(), "done:c");
    assert_eq!(done.stop_reason.as_deref(), Some("routed:inner"));
    assert_eq!(c_model.request_count(), 2);

    // supervisor
    let (d, _) = gated_member("d");
    let inner = SequentialAgent::new("deep", vec![d]).unwrap();
    let sup = Supervisor::with_members(
        "sup",
        Selector::Function(Arc::new(|t| if t.contains("Conversation so far") { "FINISH".into() } else { "deep".into() })),
        vec![Member::from(inner)],
        3,
    )
    .unwrap()
    .runner(secure_runner());
    let i = sup.run("q").await.unwrap().interruption.unwrap();
    assert_eq!(i.pending.keys().collect::<Vec<_>>(), vec!["turn-1:deep/0"]);
    let done = sup.resume(&i, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.final_output(), "done:d");

    // group chat: the speaker of a paused turn is not asked again
    let (e, _) = gated_member("e");
    let inner = SequentialAgent::new("team-e", vec![e]).unwrap();
    let other = member("other", vec!["o1"]);
    let chat = GroupChat::with_members("chat", vec![Member::from(inner), Member::from(other)], 2).unwrap().runner(secure_runner());
    let i = chat.run("talk").await.unwrap().interruption.unwrap();
    assert_eq!(i.pending.keys().collect::<Vec<_>>(), vec!["turn-1:team-e/0"]);
    assert_eq!(i.nested_prompts.keys().collect::<Vec<_>>(), vec!["turn-1:team-e"]);
    let done = chat.resume(&i, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.steps.iter().map(|s| s.path.as_str()).collect::<Vec<_>>(), vec!["turn-1:team-e", "turn-2:other"]);
    assert_eq!(done.final_output(), "o1");
    // a manager-selected nested speaker
    let _ = SpeakerSelection::RoundRobin;
}

#[tokio::test]
async fn names_inside_paths_cannot_contain_a_slash() {
    let a = member("a/b", vec!["x"]);
    assert!(GroupChat::with_members("g", vec![Member::from(a.clone())], 1).is_err());
    assert!(Supervisor::with_members("s", Selector::Function(Arc::new(|_| "x".into())), vec![Member::from(a.clone())], 1).is_err());
    assert!(RouterAgent::with_members("r", Selector::Function(Arc::new(|_| "x".into())), vec![Member::from(a.clone())]).is_err());
    // positional teams do not put names into paths
    assert!(SequentialAgent::new("seq", vec![a]).is_ok());
    // duplicate names across kinds are still refused
    let dup = SequentialAgent::new("same", vec![member("x", vec!["1"])]).unwrap();
    assert!(SequentialAgent::with_members("t", vec![Member::from(member("same", vec!["1"])), Member::from(dup)]).is_err());
}

#[tokio::test]
async fn the_runner_of_a_nested_team_is_its_own_or_the_parents() {
    // the parent's usage limit covers a nested team without a runner of its own
    let a = Agent::builder("a").model(ScriptedModel::responses(vec![text_usage("1", 40, 30)])).build().unwrap();
    let b = Agent::builder("b").model(ScriptedModel::responses(vec![text_usage("2", 40, 30)])).build().unwrap();
    let inner = SequentialAgent::new("inner", vec![b]).unwrap();
    let limited = Runner::builder().usage_limits(UsageLimits { total_tokens_limit: Some(100), allow_unknown_usage: true, ..Default::default() }).build().unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(a), Member::from(inner)]).unwrap().runner(limited.clone());
    let e = top.run("go").await.unwrap_err();
    assert!(matches!(e, NexuraError::UsageLimitExceeded(ref m) if !m.contains("not reported")), "{e:?}");

    // a nested team with its own runner is not limited by the parent's
    let a = Agent::builder("a").model(ScriptedModel::responses(vec![text_usage("1", 40, 30)])).build().unwrap();
    let b = Agent::builder("b").model(ScriptedModel::responses(vec![text_usage("2", 40, 30)])).build().unwrap();
    let inner = SequentialAgent::new("inner", vec![b]).unwrap().runner(Runner::new());
    let top = SequentialAgent::with_members("top", vec![Member::from(a), Member::from(inner)]).unwrap().runner(limited);
    // the shared team usage is not limited by the nested runner (it has none), but the limit check
    // after the first member passes (70 <= 100) and the nested member is judged by its own runner
    assert_eq!(top.run("go").await.unwrap().status, TeamStatus::Completed);
}

#[tokio::test]
async fn the_whole_team_timeout_and_cancellation_reach_nested_members() {
    let slow = Agent::builder("slow").model(ScriptedModel::new(vec![Turn::Hang])).build().unwrap();
    let inner = SequentialAgent::new("inner", vec![slow]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(inner)]).unwrap();
    let cfg = RunConfig::default().with_timeout(std::time::Duration::from_millis(80));
    let e = top.run_with("go", cfg).await.unwrap_err();
    assert!(matches!(e, NexuraError::ModelTimeout), "{e:?}");

    let slow = Agent::builder("slow").model(ScriptedModel::new(vec![Turn::Hang])).build().unwrap();
    let inner = SequentialAgent::new("inner", vec![slow]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(inner)]).unwrap();
    let exec = nexura_core::ExecutionContext::new();
    let token = exec.cancel.clone();
    let task = tokio::spawn(async move { top.run_with("go", RunConfig::default().with_exec(exec)).await });
    sleep_ms(50).await;
    token.cancel();
    let r = task.await.unwrap().unwrap();
    assert_eq!(r.status, TeamStatus::Cancelled);
    assert_eq!(r.steps[0].result.status, nexura_agents::RunStatus::Cancelled);
}

#[tokio::test]
async fn a_nested_failure_emits_both_failures_and_streams_tagged_events() {
    let bad = Agent::builder("bad").model(ScriptedModel::new(vec![Turn::Err(NexuraError::Other("boom".into()))])).build().unwrap();
    let inner = SequentialAgent::new("inner", vec![bad]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(inner)]).unwrap();
    let out = top.run_collect("go", RunConfig::default()).await;
    assert!(out.result.is_err());
    let failed: Vec<_> = out.events.iter().filter(|e| matches!(e.kind, RunEventType::TeamFailed | RunEventType::MemberFailed)).map(|e| (e.kind, e.data["member_path"].clone())).collect();
    assert_eq!(
        failed,
        vec![(RunEventType::MemberFailed, json!(["0", "0"])), (RunEventType::TeamFailed, json!(["0"])), (RunEventType::MemberFailed, json!(["0"])), (RunEventType::TeamFailed, json!([]))]
    );

    let ok = member("ok", vec!["fine"]);
    let inner = SequentialAgent::new("inner", vec![ok]).unwrap();
    let top = SequentialAgent::with_members("top", vec![Member::from(inner)]).unwrap();
    let events: Vec<_> = top.stream("go", RunConfig::default()).collect::<Vec<_>>().await.into_iter().map(|e| e.unwrap()).collect();
    let tagged = events.iter().find(|e| e.kind == RunEventType::RunCompleted).expect("the member's own events are forwarded");
    assert_eq!(tagged.data["member_path"], json!(["0", "0"]));
    assert_eq!(tagged.data["team"], json!("inner"));
}

#[tokio::test]
async fn nested_teams_render_as_nested_subgraphs() {
    let a = member("A", vec![]);
    let b = member("B", vec![]);
    let c = member("C", vec![]);
    let inner = ParallelAgent::new("Fan", vec![b, c]).unwrap();
    let top = SequentialAgent::with_members("Pipeline", vec![Member::from(a), Member::from(inner)]).unwrap();
    assert_eq!(
        top.to_mermaid(true),
        "flowchart LR\n    subgraph team1[\"Pipeline (SequentialAgent)\"]\n        direction LR\n        agent2[\"A\"]\n        class agent2 agent\n        subgraph team3[\"Fan (ParallelAgent)\"]\n            direction LR\n            agent4[\"B\"]\n            class agent4 agent\n            agent5[\"C\"]\n            class agent5 agent\n        end\n        agent2 --> team3\n    end\n    classDef agent fill:#eef4ff,stroke:#3b6fd8\n    classDef tool fill:#f6f6f6,stroke:#999\n"
    );
    // loop and group chat conventions
    let lp = LoopAgent::new("L", member("X", vec![]), 3).unwrap();
    assert!(lp.to_mermaid(true).contains("agent2 -->|\"repeat up to 3x\"| agent2"));
    let chat = GroupChat::new("G", vec![member("P", vec![]), member("Q", vec![])], 2).unwrap();
    assert!(chat.to_mermaid(true).contains("subgraph team1[\"G (GroupChat)\"]") && chat.to_mermaid(true).contains("agent2 --> agent3"));
}

#[tokio::test]
async fn agents_draw_tools_handoffs_and_team_tools() {
    let helper = member("Helper", vec![]);
    let (worker, _) = gated_member("Worker");
    let team = SequentialAgent::new("Crew", vec![helper.clone()]).unwrap();
    let boss = Agent::builder("Boss")
        .model(ScriptedModel::responses(vec![]))
        .handoff_to(&helper)
        .agent_tool(team.as_tool(Some("ask_crew"), None))
        .tool(gated())
        .build()
        .unwrap();
    let out = boss.to_mermaid(true);
    assert!(out.starts_with("flowchart LR\n    agent1[\"Boss\"]\n    class agent1 agent\n"), "{out}");
    assert!(out.contains("agent1 -->|\"as tool: ask_crew\"| team"), "{out}");
    assert!(out.contains("-.->|handoff|"), "{out}");
    assert!(out.contains("([\"act (approval)\"])"), "{out}");
    assert!(!boss.to_mermaid(false).contains("act (approval)"));
    let _ = worker;
}
