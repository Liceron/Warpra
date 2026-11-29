mod common;

use std::sync::Arc;
use std::time::Duration;

use common::*;
use nexura_agents::{
    Agent, AgentBuilder, AgentTool, Decisions, Hooks, InMemoryCheckpointStore, InMemorySessionStore, PolicyRules, RunConfig, RunContext, RunEventType,
    RunInterruption, RunStatus, Runner, SessionStore, ToolInfo, ToolUseBehavior,
};
use nexura_core::{FnTool, NexuraError, Role, Tool, ToolEffect, ToolOutput, ToolSpec};
use parking_lot::Mutex;
use serde_json::{json, Value};

type Log = Arc<Mutex<Vec<(Value, bool)>>>;

fn refund_tool(log: Log) -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new(
            ToolSpec::new(
                "refund",
                "Refund money",
                json!({"type":"object","required":["amount"],"properties":{"amount":{"type":"integer"},"note":{"type":"string"}},"additionalProperties":false}),
            ),
            move |args, ctx| {
                let log = log.clone();
                async move {
                    log.lock().push((args.clone(), ctx.approval_granted));
                    Ok(ToolOutput::text(format!("refunded {}", args["amount"])))
                }
            },
        )
        .requiring_approval(),
    )
}

fn build(model: Arc<ScriptedModel>, log: Log) -> AgentBuilder {
    Agent::builder("support").instructions("Help.").model(model).tool(refund_tool(log)).tool(pure_tool("lookup", "found"))
}

fn two_call_model() -> Arc<ScriptedModel> {
    ScriptedModel::responses(vec![calls(vec![("c1", "refund", json!({"amount": 10})), ("c2", "lookup", json!({}))]), text("all done")])
}

async fn paused(runner: &Runner, agent: &Agent) -> RunInterruption {
    let r = runner.run(agent, "refund me").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    r.interruption.unwrap()
}

fn err_text(e: NexuraError) -> String {
    assert!(matches!(e, NexuraError::ApprovalDecision(_)), "expected ApprovalDecision, got {e:?}");
    e.to_string()
}

#[tokio::test]
async fn pause_lists_pending_whole_batch_waits_and_resume_completes() {
    let log: Log = Default::default();
    let a = build(two_call_model(), log.clone()).build().unwrap();
    let runner = Runner::new();
    let r = runner.run(&a, "refund me").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    assert_eq!(r.final_output, "");
    let ks = kinds(&r);
    assert_eq!(*ks.last().unwrap(), RunEventType::RunPaused);
    assert!(!ks.contains(&RunEventType::ToolStarted), "nothing runs before approval, the whole batch waits");
    assert!(log.lock().is_empty());
    let i = r.interruption.clone().unwrap();
    assert_eq!(i.pending.len(), 1, "only the call that needs approval is pending");
    assert_eq!(i.pending[0].name, "refund");
    assert_eq!(i.agent_name, "support");
    assert_eq!(i.agent_path, vec!["support"]);
    assert_eq!(i.turn, 1);
    let paused_ev = &r.events_of(RunEventType::RunPaused)[0].data;
    assert_eq!(paused_ev["pending"][0]["id"], "c1");
    assert!(paused_ev["interruption"].is_object());
    assert_eq!(r.messages.last().unwrap().tool_calls.len(), 2);

    let digests = i.pending_digests().unwrap();
    let resumed = runner.resume(&a, &i, Decisions::new().approve("c1", digests["c1"].clone())).await.unwrap();
    assert_eq!(resumed.status, RunStatus::Completed);
    assert_eq!(resumed.final_output, "all done");
    assert_eq!(*log.lock(), vec![(json!({"amount": 10}), true)], "approval_granted reaches the tool");
    // the non-pending call ran after resume together with the approved one
    let tool_msgs: Vec<&str> = resumed.messages.iter().filter(|m| m.role == Role::Tool).map(|m| m.text()).collect();
    assert_eq!(tool_msgs, vec!["refunded 10", "found"]);
    assert_eq!(resumed.run_id, r.run_id);
    assert_eq!(resumed.tool_calls_count, 2);
    assert_eq!(resumed.turns_count, 2);
    assert_eq!(*kinds(&resumed).last().unwrap(), RunEventType::RunCompleted);
    assert!(!kinds(&resumed).contains(&RunEventType::RunStarted), "resume does not re-announce the run");
}

#[tokio::test]
async fn resume_twice_is_independent_without_a_store() {
    let log: Log = Default::default();
    let model = ScriptedModel::responses(vec![call("c1", "refund", json!({"amount": 1})), text("one"), text("two")]);
    let a = build(model, log.clone()).build().unwrap();
    let runner = Runner::new();
    let i = paused(&runner, &a).await;
    let d = i.pending_digests().unwrap()["c1"].clone();
    assert_eq!(runner.resume(&a, &i, Decisions::new().approve("c1", d.clone())).await.unwrap().final_output, "one");
    assert_eq!(runner.resume(&a, &i, Decisions::new().approve("c1", d)).await.unwrap().final_output, "two");
    assert_eq!(log.lock().len(), 2);
}

#[tokio::test]
async fn json_roundtrip_resumes_in_a_new_runner_with_reviewed_digests() {
    let log: Log = Default::default();
    let a = build(two_call_model(), log.clone()).build().unwrap();
    let i = paused(&Runner::new(), &a).await;
    let json = i.to_json().unwrap();
    let back = RunInterruption::from_json(&json).unwrap();
    assert_eq!(back, i);
    let digest = back.pending_digests().unwrap()["c1"].clone();
    let r = Runner::new().resume(&a, &back, Decisions::new().approve("c1", digest)).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
}

#[tokio::test]
async fn exactly_one_decision_per_pending_call() {
    let log: Log = Default::default();
    let a = build(two_call_model(), log.clone()).build().unwrap();
    let runner = Runner::new();
    let i = paused(&runner, &a).await;
    let d = i.pending_digests().unwrap()["c1"].clone();
    for (label, decisions) in [
        ("none", Decisions::new()),
        ("unknown id", Decisions::new().approve("c1", d.clone()).approve("zzz", "x")),
        ("both approve and reject", Decisions::new().approve("c1", d.clone()).reject("c1", "no")),
        ("only unknown", Decisions::new().reject("zzz", "no")),
    ] {
        let e = runner.resume(&a, &i, decisions).await.unwrap_err();
        let m = err_text(e);
        assert!(m.contains("Approve, reject or answer every pending tool call exactly once") || m.contains("does not match"), "{label}: {m}");
    }
    assert!(log.lock().is_empty());
}

#[tokio::test]
async fn digest_binding_refuses_changed_arguments_and_foreign_pauses() {
    let log: Log = Default::default();
    let model = ScriptedModel::responses(vec![call("c1", "refund", json!({"amount": 10})), call("c1", "refund", json!({"amount": 10})), text("done")]);
    let a = build(model, log.clone()).build().unwrap();
    let runner = Runner::new();
    let first = paused(&runner, &a).await;
    // same tool, same arguments, same call id, different pause: the digest must not transfer
    let second = runner.run(&a, "again").await.unwrap().interruption.unwrap();
    assert_ne!(first.pending_digests().unwrap()["c1"], second.pending_digests().unwrap()["c1"]);
    let e = runner.resume(&a, &second, Decisions::new().approve("c1", first.pending_digests().unwrap()["c1"].clone())).await.unwrap_err();
    assert!(err_text(e).contains("Approval for 'c1' does not match the pending action"));
    let e = runner.resume(&a, &second, Decisions::new().approve("c1", "deadbeef")).await.unwrap_err();
    assert!(err_text(e).contains("does not match the pending action"));
    assert!(log.lock().is_empty());
}

#[tokio::test]
async fn tampered_interruption_is_refused() {
    let log: Log = Default::default();
    let calls_ = || calls(vec![("c1", "refund", json!({"amount": 10})), ("c2", "lookup", json!({}))]);
    let a = build(ScriptedModel::responses(vec![calls_(), calls_(), text("all done")]), log.clone()).build().unwrap();
    let plain = Runner::new();
    let i = plain.run(&a, "x").await.unwrap().interruption.unwrap();
    let reviewed = i.pending_digests().unwrap()["c1"].clone();

    // 1. pending arguments edited after review (digests recomputed by an attacker don't help):
    let mut t = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    t.pending[0].arguments = json!({"amount": 9999});
    let e = plain.resume(&a, &t, Decisions::new().approve("c1", reviewed.clone())).await.unwrap_err();
    assert!(err_text(e).contains("action digest differs"));

    // 2. everything consistent but different from what the reviewer saw: the reviewed digest no longer matches
    let mut t = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    t.pending[0].arguments = json!({"amount": 9999});
    t.messages.last_mut().unwrap().tool_calls[0].arguments = json!({"amount": 9999});
    t.action_digests = t.pending_digests().unwrap();
    let e = plain.resume(&a, &t, Decisions::new().approve("c1", reviewed.clone())).await.unwrap_err();
    assert!(err_text(e).contains("does not match the pending action"));

    // 3. transcript edited but pending left alone
    let mut t = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    t.messages.last_mut().unwrap().tool_calls[0].arguments = json!({"amount": 9999});
    assert!(plain.resume(&a, &t, Decisions::new().approve("c1", reviewed)).await.is_err());

    // 4. with a signing secret, any edit to the envelope breaks the signature, even a "consistent" one
    let signed = Runner::builder().approval_signing_secret("s3cret").build().unwrap();
    let si = signed.run(&a, "x").await.unwrap().interruption.unwrap();
    assert_eq!(si.signature.as_ref().unwrap().len(), 64);
    let good = RunInterruption::from_json(&si.to_json().unwrap()).unwrap();
    let digest = good.pending_digests().unwrap()["c1"].clone();
    let mut t = good.clone();
    t.pending[0].arguments = json!({"amount": 9999});
    t.messages.last_mut().unwrap().tool_calls[0].arguments = json!({"amount": 9999});
    t.action_digests = t.pending_digests().unwrap();
    let forged = t.pending_digests().unwrap()["c1"].clone();
    let e = signed.resume(&a, &t, Decisions::new().approve("c1", forged)).await.unwrap_err();
    assert!(err_text(e).contains("Invalid interruption signature"));
    let mut t = good.clone();
    t.signature = None;
    assert!(err_text(signed.resume(&a, &t, Decisions::new().approve("c1", digest.clone())).await.unwrap_err()).contains("signature"));
    // a runner with another secret refuses it too
    let other = Runner::builder().approval_signing_secret("different").build().unwrap();
    assert!(err_text(other.resume(&a, &good, Decisions::new().approve("c1", digest.clone())).await.unwrap_err()).contains("Invalid interruption signature"));
    // the untampered, JSON-round-tripped envelope is accepted and approve_all works because it is authenticated
    let ok = signed.resume(&a, &good, Decisions::approve_all()).await.unwrap();
    assert_eq!(ok.status, RunStatus::Completed);
    assert!(log.lock().len() == 1);
}

#[tokio::test]
async fn approve_all_needs_an_authenticated_interruption() {
    let log: Log = Default::default();
    let model = ScriptedModel::responses(vec![call("c1", "refund", json!({"amount": 5})), text("done"), text("unused")]);
    let a = build(model, log.clone()).build().unwrap();
    let runner = Runner::new();
    let i = paused(&runner, &a).await;
    // an object still carrying in-process provenance counts as authenticated
    assert_eq!(runner.resume(&a, &i, Decisions::approve_all()).await.unwrap().status, RunStatus::Completed);
    // parsed from JSON, provenance is gone and nothing else authenticates it
    let parsed = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    let e = runner.resume(&a, &parsed, Decisions::approve_all()).await.unwrap_err();
    assert!(err_text(e).contains("approve=True requires a signed/stored interruption"));
    let e = runner.resume(&a, &parsed, Decisions::approve_ids(["c1"])).await.unwrap_err();
    assert!(err_text(e).contains("Pass approve={call_id: reviewed_digest}"));
    // mutating the in-process object removes the trust as well
    let mut mutated = i.clone();
    mutated.tags.push("x".into());
    assert!(runner.resume(&a, &mutated, Decisions::approve_all()).await.is_err());
}

#[tokio::test]
async fn expired_interruptions_are_refused() {
    let log: Log = Default::default();
    let a = build(two_call_model(), log.clone()).build().unwrap();
    let runner = Runner::builder().approval_ttl(Duration::from_millis(40)).build().unwrap();
    let i = paused(&runner, &a).await;
    let d = i.pending_digests().unwrap()["c1"].clone();
    assert!(i.expires_at > nexura_agents::events::now_secs() - 1.0);
    sleep_ms(80).await;
    let e = runner.resume(&a, &i, Decisions::new().approve("c1", d)).await.unwrap_err();
    assert!(err_text(e).contains("Interruption expired; obtain a fresh approval before resuming."));
    assert!(log.lock().is_empty());
}

#[tokio::test]
async fn approval_store_makes_resume_single_use_and_authenticates() {
    let log: Log = Default::default();
    let model = ScriptedModel::responses(vec![call("c1", "refund", json!({"amount": 5})), text("done"), text("never")]);
    let a = build(model, log.clone()).build().unwrap();
    let store = Arc::new(InMemoryCheckpointStore::new());
    let runner = Runner::builder().approval_store(store.clone()).build().unwrap();
    let i = paused(&runner, &a).await;
    // stored envelopes authenticate JSON round trips, so approve_all works
    let parsed = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    assert_eq!(runner.resume(&a, &parsed, Decisions::approve_all()).await.unwrap().status, RunStatus::Completed);
    let e = runner.resume(&a, &parsed, Decisions::approve_all()).await.unwrap_err();
    assert!(err_text(e).contains("already consumed or expired; refusing replay"));
    assert_eq!(log.lock().len(), 1, "the replay never ran the tool");
    // an interruption the store never saw is refused
    let mut foreign = parsed.clone();
    foreign.interruption_id = "someone-else".into();
    let e = runner.resume(&a, &foreign, Decisions::approve_all()).await.unwrap_err();
    assert!(err_text(e).contains("Stored interruption differs or is missing"));
}

#[tokio::test]
async fn approve_with_edits_arguments_validates_and_rewrites_the_transcript() {
    let log: Log = Default::default();
    let model = ScriptedModel::responses(vec![call("c1", "refund", json!({"amount": 500})), text("done")]);
    let a = build(model, log.clone()).build().unwrap();
    let runner = Runner::new();
    let i = paused(&runner, &a).await;
    let d = i.pending_digests().unwrap()["c1"].clone();
    // invalid edits are refused before anything runs
    for bad in [json!({"amount": "ten"}), json!({"amount": 10, "bogus": 1}), json!({"note": "x"}), json!([1])] {
        let e = runner.resume(&a, &i, Decisions::new().approve_with("c1", bad, Some(d.clone()))).await.unwrap_err();
        assert!(err_text(e).contains("Edited arguments for 'c1'"));
    }
    let e = runner.resume(&a, &i, Decisions::new().approve_with("c1", json!({"amount": 5}), Some("wrong".into()))).await.unwrap_err();
    assert!(err_text(e).contains("does not match the pending action"));
    let parsed = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    let e = runner.resume(&a, &parsed, Decisions::new().approve_with("c1", json!({"amount": 5}), None)).await.unwrap_err();
    assert!(err_text(e).contains("needs the reviewed digest"));
    assert!(log.lock().is_empty());

    let r = runner.resume(&a, &i, Decisions::new().approve_with("c1", json!({"amount": 5, "note": "partial"}), Some(d))).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(*log.lock(), vec![(json!({"amount": 5, "note": "partial"}), true)]);
    let assistant = r.messages.iter().find(|m| m.has_tool_calls()).unwrap();
    assert_eq!(assistant.tool_calls[0].arguments, json!({"amount": 5, "note": "partial"}), "history shows what ran");
    assert!(assistant.tool_calls[0].raw_arguments.is_none());
}

#[tokio::test]
async fn rejection_tells_the_model_and_the_run_continues() {
    let log: Log = Default::default();
    let a = build(two_call_model(), log.clone()).build().unwrap();
    let runner = Runner::new();
    let i = paused(&runner, &a).await;
    let r = runner.resume(&a, &i, Decisions::new().reject("c1", "too risky")).await.unwrap();
    assert!(log.lock().is_empty());
    let msg = r.messages.iter().find(|m| m.tool_call_id.as_deref() == Some("c1")).unwrap();
    assert_eq!(msg.text(), "Tool call rejected by a human reviewer: too risky");
    assert_eq!(r.events_of(RunEventType::Retry)[0].data["reason"], "rejected");
    assert_eq!(r.final_output, "all done");
}

#[tokio::test]
async fn ask_user_pauses_with_questions_and_answers_become_results() {
    let model = ScriptedModel::responses(vec![call("q1", "ask_user", json!({"question": "Which city?"})), text("Booked Pune")]);
    let a = Agent::builder("planner").model(model).ask_user(true).tool(pure_tool("lookup", "x")).build().unwrap();
    let runner = Runner::new();
    let i = runner.run(&a, "book a flight").await.unwrap().interruption.unwrap();
    assert_eq!(i.questions(), vec![("q1".to_string(), "Which city?".to_string())]);
    assert_eq!(i.question_ids, vec!["q1"]);
    // approve=all never approves questions: an answer or rejection is required
    let e = runner.resume(&a, &i, Decisions::approve_all()).await.unwrap_err();
    assert!(err_text(e).contains("exactly once"));
    // answers can't target ordinary tools / unknown ids
    let e = runner.resume(&a, &i, Decisions::new().answer("nope", "x")).await.unwrap_err();
    assert!(err_text(e).contains("only accepted for ask_user"));
    // explicit approval of a question is refused
    let d = i.pending_digests().unwrap()["q1"].clone();
    assert!(runner.resume(&a, &i, Decisions::new().approve("q1", d)).await.is_err());
    // across a JSON round trip (another process)
    let parsed = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    let r = runner.resume(&a, &parsed, Decisions::new().answer("q1", "Pune")).await.unwrap();
    assert_eq!(r.final_output, "Booked Pune");
    assert!(r.messages.iter().any(|m| m.role == Role::Tool && m.text() == "Pune"));
}

#[tokio::test]
async fn pause_inside_a_handoff_target_roundtrips_with_signing_and_sessions() {
    let log: Log = Default::default();
    let billing_model = ScriptedModel::responses(vec![call("c1", "refund", json!({"amount": 20})), text("Refunded 20")]);
    let billing = Agent::builder("billing").instructions("You do billing.").model(billing_model).tool(refund_tool(log.clone())).build().unwrap();
    let triage_model = ScriptedModel::responses(vec![call("h", "transfer_to_billing", json!({"reason": "refund"}))]);
    let triage = Agent::builder("triage").instructions("Route.").model(triage_model).handoff_to(&billing).build().unwrap();
    let store = InMemorySessionStore::new();
    let mk_runner = || Runner::builder().approval_signing_secret(b"k".to_vec()).session_store(Arc::new(store.clone())).build().unwrap();
    let runner = mk_runner();
    let r = runner.run_with(&triage, "refund please", RunConfig::default().with_session("s1")).await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    let i = r.interruption.unwrap();
    assert_eq!(i.agent_name, "triage", "agent_name is the root agent");
    assert_eq!(i.active_agent.as_deref(), Some("billing"));
    assert_eq!(i.agent_path, vec!["triage", "billing"]);
    assert_eq!(i.handoffs_count, 1);
    assert_eq!(i.root_system.as_ref().unwrap().text(), "Route.");
    assert!(store.get("s1").await.unwrap().is_none(), "nothing is saved while paused");

    let parsed = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    let resumed = mk_runner().resume(&triage, &parsed, Decisions::approve_all()).await.unwrap();
    assert_eq!(resumed.status, RunStatus::Completed);
    assert_eq!(resumed.final_output, "Refunded 20");
    assert_eq!(resumed.last_agent.unwrap().name(), "billing");
    assert_eq!(resumed.agent_path, vec!["triage", "billing"]);
    assert_eq!(log.lock().len(), 1);
    let saved = store.get("s1").await.unwrap().unwrap();
    assert_eq!(saved.messages[0].role, Role::System);
    assert_eq!(saved.messages[0].text(), "Route.", "the session starts with the first agent's system message");
    assert_eq!(saved.messages.iter().filter(|m| m.role == Role::System).count(), 1);

    // resuming with the wrong root agent is refused
    let e = mk_runner().resume(&billing, &parsed, Decisions::approve_all()).await;
    assert!(e.is_err());
}

#[tokio::test]
async fn stop_on_first_tool_ends_the_run_when_the_approved_call_finishes() {
    let log: Log = Default::default();
    let model = ScriptedModel::responses(vec![call("c1", "refund", json!({"amount": 3}))]);
    let a = build(model.clone(), log).tool_use_behavior(ToolUseBehavior::StopOnFirstTool).build().unwrap();
    let runner = Runner::new();
    let i = paused(&runner, &a).await;
    let d = i.pending_digests().unwrap()["c1"].clone();
    let r = runner.resume(&a, &i, Decisions::new().approve("c1", d)).await.unwrap();
    assert_eq!(r.final_output, "refunded 3");
    assert_eq!(model.request_count(), 1);
}

#[tokio::test]
async fn usage_and_request_limits_survive_the_pause() {
    use nexura_agents::UsageLimits;
    let log: Log = Default::default();
    let model = ScriptedModel::responses(vec![with_usage(call("c1", "refund", json!({"amount": 1})), 10, 5), text_usage("done", 20, 5)]);
    let a = build(model, log).build().unwrap();
    let runner = Runner::builder().usage_limits(UsageLimits { request_limit: Some(2), ..Default::default() }).build().unwrap();
    let i = paused(&runner, &a).await;
    assert_eq!(i.requests, 1);
    assert_eq!(i.usage.total_tokens, Some(15));
    assert_eq!(i.usage_by_agent["support"].total_tokens, Some(15));
    let d = i.pending_digests().unwrap()["c1"].clone();
    let r = runner.resume(&a, &i, Decisions::new().approve("c1", d)).await.unwrap();
    assert_eq!(r.usage.total_tokens, Some(40));
    assert_eq!(r.usage_by_model["scripted:test"].total_tokens, Some(40));
    // a request limit of 1 trips on the second request after resume
    let model = ScriptedModel::responses(vec![call("c1", "refund", json!({"amount": 1})), text("done")]);
    let a = build(model, Default::default()).build().unwrap();
    let strict = Runner::builder().usage_limits(UsageLimits { request_limit: Some(1), allow_unknown_usage: true, ..Default::default() }).build().unwrap();
    let i = paused(&strict, &a).await;
    let d = i.pending_digests().unwrap()["c1"].clone();
    let e = strict.resume(&a, &i, Decisions::new().approve("c1", d)).await.unwrap_err();
    assert!(matches!(e, NexuraError::UsageLimitExceeded(_)));
}

#[tokio::test]
async fn state_and_metadata_survive_pause_and_json() {
    let log: Log = Default::default();
    struct W;
    #[async_trait::async_trait]
    impl nexura_agents::RunTool for W {
        fn spec(&self) -> ToolSpec {
            ToolSpec::new("note", "", json!({"type":"object"}))
        }
        fn effect(&self) -> ToolEffect {
            ToolEffect::Pure
        }
        async fn call(&self, _a: Value, ctx: &RunContext) -> nexura_core::Result<ToolOutput> {
            ctx.state_set("noted", json!(["a"]));
            Ok(ToolOutput::text("ok"))
        }
    }
    let model = ScriptedModel::responses(vec![calls(vec![("n", "note", json!({})), ("c1", "refund", json!({"amount": 2}))]), text("done")]);
    let a = build(model, log).run_tool(Arc::new(W)).build().unwrap();
    let runner = Runner::builder().approval_signing_secret("k").build().unwrap();
    let cfg = RunConfig::default().with_state("seed", json!(1)).with_tag("billing");
    let i = runner.run_with(&a, "go", cfg).await.unwrap().interruption.unwrap();
    assert_eq!(i.state["seed"], 1);
    assert_eq!(i.tags, vec!["billing"]);
    let parsed = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    let r = runner.resume(&a, &parsed, Decisions::approve_all()).await.unwrap();
    assert_eq!(r.state["seed"], 1);
    assert_eq!(r.state["noted"], json!(["a"]));
    assert_eq!(r.tags, vec!["billing"]);
}

#[tokio::test]
async fn approval_rules_hook_votes_and_policy_gates() {
    let log: Log = Default::default();
    // a rule closure on the tool
    let t = AgentTool::from_core(Arc::new(
        FnTool::new(ToolSpec::new("pay", "", json!({"type":"object","properties":{"amount":{"type":"integer"}}})), |_, _| async { Ok(ToolOutput::text("paid")) }),
    ))
    .requires_approval_if(|_, args| args["amount"].as_i64().unwrap_or(0) > 100);
    let model = ScriptedModel::responses(vec![call("1", "pay", json!({"amount": 5})), call("2", "pay", json!({"amount": 500})), text("end")]);
    let a = Agent::builder("p").model(model).agent_tool(t).build().unwrap();
    let runner = Runner::new();
    let r = runner.run(&a, "x").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused, "the 500 call needs approval, the 5 call ran");
    assert_eq!(r.interruption.unwrap().pending[0].id, "2");

    // a hook vote adds a gate
    struct Gate;
    impl Hooks for Gate {
        fn tool_needs_approval(&self, _c: &RunContext, tool: &ToolInfo, _a: &Value) -> Option<bool> {
            (tool.name == "lookup").then_some(true)
        }
    }
    let a = build(ScriptedModel::responses(vec![call("1", "lookup", json!({}))]), log.clone()).build().unwrap();
    let runner = Runner::builder().hooks(Arc::new(Gate)).build().unwrap();
    let r = runner.run(&a, "x").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);

    // policy: require approval by tag, deny by name
    let tagged = AgentTool::from_core(pure_tool("wire", "sent")).tag("toolset:payments");
    let model = ScriptedModel::responses(vec![call("1", "wire", json!({})), text("x")]);
    let a = Agent::builder("p").model(model).agent_tool(tagged).build().unwrap();
    let runner = Runner::builder().hooks(Arc::new(PolicyRules::new().require_approval_tag("toolset:payments"))).build().unwrap();
    assert_eq!(runner.run(&a, "x").await.unwrap().status, RunStatus::Paused);

    let model = ScriptedModel::responses(vec![call("1", "shell_exec", json!({})), text("ok")]);
    let a = Agent::builder("p").model(model).tool(pure_tool("shell_exec", "ran")).build().unwrap();
    let runner = Runner::builder().hooks(Arc::new(PolicyRules::new().deny_tool("shell*", "no shells"))).build().unwrap();
    let r = runner.run(&a, "x").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let m = r.messages.iter().find(|m| m.role == Role::Tool).unwrap();
    assert!(m.text().starts_with("Tool call blocked by policy: 'shell_exec' is not allowed (no shells)"), "{}", m.text());
}

#[tokio::test]
async fn a_hook_vote_never_gates_a_call_that_cannot_run() {
    struct Gate;
    impl Hooks for Gate {
        fn tool_needs_approval(&self, _c: &RunContext, _t: &ToolInfo, _a: &Value) -> Option<bool> {
            Some(true)
        }
    }
    let strict: Arc<dyn Tool> = Arc::new(FnTool::new(
        ToolSpec::new("strict", "", json!({"type":"object","required":["a"],"properties":{"a":{"type":"integer"}}})),
        |_, _| async { Ok(ToolOutput::text("never")) },
    ));
    // "a" is required; the call is invalid so nobody is asked to approve it
    let model = ScriptedModel::responses(vec![call("c1", "strict", json!({})), text("gave up")]);
    let a = Agent::builder("p").model(model).tool(strict).build().unwrap();
    let runner = Runner::builder().hooks(Arc::new(Gate)).build().unwrap();
    let r = runner.run(&a, "x").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert!(r.messages.iter().any(|m| m.text().starts_with("Invalid arguments for 'strict'")));
}

#[tokio::test]
async fn unused() {
    let _ = ToolEffect::Pure;
}
