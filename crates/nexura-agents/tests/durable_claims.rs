//! Journaled approval claims, hook gates and verdict journaling: crash simulation on a SQLite
//! file (a run future is dropped at a chosen point; a new runner and store recover it).

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use common::*;
use nexura_agents::durable::{ExecutionId, ExecutionStatus, ExecutionStore, SqliteCheckpointStore, SqliteExecutionStore, DEFAULT_WORKSPACE};
use nexura_agents::guardrails::{guardrail_sync, GuardrailResult};
use nexura_agents::verdict_journal::{journaled_guardrail, JournalSpec, GUARD_VERDICTS_KEY};
use nexura_agents::{
    Agent, AgentTool, ApprovalStore, Decisions, DurableConfig, Hooks, RunContext, RunEventType, RunStatus, Runner, ToolInfo,
};
use nexura_core::{FnTool, NexuraError, Result, Role, Tool, ToolCall, ToolEffect, ToolOutput, ToolSpec};
use serde_json::{json, Value};
use tokio::sync::Notify;

const TTL: Duration = Duration::from_millis(700);

fn db(dir: &tempfile::TempDir) -> std::path::PathBuf {
    dir.path().join("runs.db")
}

async fn store(dir: &tempfile::TempDir) -> Arc<SqliteCheckpointStore> {
    Arc::new(SqliteCheckpointStore::open(db(dir)).await.unwrap())
}

async fn journal(dir: &tempfile::TempDir, run_id: &str) -> nexura_agents::durable::ExecutionSnapshot {
    let exec = SqliteExecutionStore::open(db(dir)).await.unwrap();
    exec.get(&ExecutionId::new(DEFAULT_WORKSPACE, run_id).unwrap()).await.unwrap().expect("journal row")
}

async fn expiry() {
    sleep_ms(TTL.as_millis() as u64 + 400).await;
}

/// Counts runs; the first run of a hanging tool never returns (the test drops the future there).
#[derive(Default)]
struct Probe {
    runs: AtomicUsize,
    started: Notify,
}

impl Probe {
    fn runs(&self) -> usize {
        self.runs.load(Ordering::SeqCst)
    }
}

fn tool(name: &str, effect: ToolEffect, probe: Arc<Probe>, hang_first: bool, gated: bool, answer: &'static str) -> Arc<dyn Tool> {
    let t = FnTool::new(ToolSpec::new(name, "t", json!({"type":"object"})), move |_, _| {
        let probe = probe.clone();
        async move {
            let n = probe.runs.fetch_add(1, Ordering::SeqCst);
            if hang_first && n == 0 {
                probe.started.notify_one();
                futures::future::pending::<()>().await;
            }
            Ok(ToolOutput::text(answer))
        }
    })
    .with_effect(effect);
    if gated {
        Arc::new(t.requiring_approval())
    } else {
        Arc::new(t)
    }
}

/// `before_tool` hangs once when armed (a crash between claiming the approval and dispatching).
#[derive(Default)]
struct HangBeforeTool {
    armed: AtomicBool,
    started: Notify,
}

#[async_trait]
impl Hooks for HangBeforeTool {
    async fn before_tool(&self, _ctx: &RunContext, _call: &ToolCall) -> Result<Option<String>> {
        if self.armed.swap(false, Ordering::SeqCst) {
            self.started.notify_one();
            futures::future::pending::<()>().await;
        }
        Ok(None)
    }
}

/// A hook (not the tool) that gates one tool for approval.
struct GateHook(&'static str);

#[async_trait]
impl Hooks for GateHook {
    fn tool_needs_approval(&self, _ctx: &RunContext, tool: &ToolInfo, _arguments: &Value) -> Option<bool> {
        (tool.name == self.0).then_some(true)
    }
}

fn runner(store: Arc<SqliteCheckpointStore>) -> nexura_agents::RunnerBuilder {
    Runner::builder().checkpoint_store(store).approval_signing_secret("claims-secret").lease_ttl(TTL)
}

// ------------------------------------------------------------------ claim before dispatch

#[tokio::test]
async fn a_claimed_approval_survives_a_crash_before_dispatch_and_is_neither_lost_nor_replayed() {
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (Arc::new(Probe::default()), Arc::new(Probe::default()));
    let model = ScriptedModel::responses(vec![calls(vec![("c1", "first", json!({})), ("c2", "second", json!({}))]), text("fin")]);
    let build = || {
        Agent::builder("claims")
            .model(model.clone())
            .tool(tool("first", ToolEffect::Idempotent, first.clone(), false, true, "one"))
            .tool(tool("second", ToolEffect::NonIdempotent, second.clone(), false, true, "two"))
            .build()
            .unwrap()
    };
    let hang = Arc::new(HangBeforeTool::default());
    let s1 = store(&dir).await;
    let runner1 = runner(s1.clone()).hooks(hang.clone()).build().unwrap();
    let paused = runner1.run_durable(&build(), "go", DurableConfig::new("run-claim", s1.clone()).lease_ttl(TTL)).await.unwrap();
    assert_eq!(paused.status, RunStatus::Paused);
    let i = paused.interruption.unwrap();
    let digest = i.pending_digests().unwrap()["c1"].clone();
    // the reviewer approves c1 and rejects c2; the process dies after the claim, before any dispatch
    hang.armed.store(true, Ordering::SeqCst);
    {
        let agent = build();
        let fut = runner1.resume(&agent, &i, Decisions::new().approve("c1", digest).reject("c2", "not allowed"));
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = hang.started.notified() => {} }
    }
    assert_eq!((first.runs(), second.runs()), (0, 0), "nothing was dispatched yet");
    let snap = journal(&dir, "run-claim").await;
    let claim = &snap.run.state["approval_claim"];
    assert_eq!(claim["approval_id"], json!(i.interruption_id));
    assert_eq!(claim["reject"]["c2"], json!("not allowed"));
    assert!(claim["approve"]["c1"]["digest"].is_string());
    assert!(snap.events.iter().any(|e| e.event_type == "approval_claimed"));
    expiry().await;

    // another process cannot use the same approval again: it was claimed and nothing ran under it
    let s2 = store(&dir).await;
    let runner2 = runner(s2.clone()).build().unwrap();
    let again = runner2.resume(&build(), &i, Decisions::approve_all()).await.unwrap_err();
    assert!(matches!(&again, NexuraError::ApprovalDecision(m) if m.contains("recover()")), "{again}");

    // recovery (without the hook) continues with the decisions that were recorded
    let r = runner2.recover(&build(), "run-claim").await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "fin"));
    assert_eq!((first.runs(), second.runs()), (1, 0), "the approved call ran once; the rejected one never");
    assert!(r.messages.iter().any(|m| m.role == Role::Tool && m.text() == "one"));
    assert!(r.messages.iter().any(|m| m.role == Role::Tool && m.text().contains("rejected by a human reviewer: not allowed")));
    let done = journal(&dir, "run-claim").await;
    assert_eq!(done.run.status, ExecutionStatus::Completed);
    let intent = done.steps.values().filter_map(|s| s.intent.as_ref()).find(|i| i.step_key.contains("c1")).unwrap();
    assert_eq!(intent.approval_id.as_deref(), Some(i.interruption_id.as_str()), "the dispatch is recorded under the approval it consumed");
    // and the spent approval cannot be replayed once the run is over
    let replay = runner2.resume(&build(), &i, Decisions::approve_all()).await.unwrap_err();
    assert!(matches!(replay, NexuraError::ApprovalDecision(_) | NexuraError::RunRecovery(_)), "{replay}");
}

// ------------------------------------------------------------------ hook gates

#[tokio::test]
async fn a_hook_gate_is_recorded_with_the_run_and_survives_losing_the_hook() {
    let dir = tempfile::tempdir().unwrap();
    let (a, b) = (Arc::new(Probe::default()), Arc::new(Probe::default()));
    let model = ScriptedModel::responses(vec![calls(vec![("c1", "a", json!({})), ("c2", "b", json!({}))]), text("fin")]);
    let build = |hang_a: bool| {
        Agent::builder("gates")
            .model(model.clone())
            .tool(tool("a", ToolEffect::Idempotent, a.clone(), hang_a, false, "A"))
            .tool(tool("b", ToolEffect::NonIdempotent, b.clone(), false, false, "B"))
            .build()
            .unwrap()
    };
    let s1 = store(&dir).await;
    // a short approval lifetime: by the time of the recovery the claim has expired
    let runner1 = runner(s1.clone()).approval_ttl(Duration::from_millis(1000)).hooks(Arc::new(GateHook("b"))).build().unwrap();
    let paused = runner1.run_durable(&build(true), "go", DurableConfig::new("run-gate", s1.clone()).lease_ttl(TTL)).await.unwrap();
    assert_eq!(paused.status, RunStatus::Paused);
    let i = paused.interruption.unwrap();
    assert_eq!(i.pending.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), vec!["c2"], "only the hook-gated call waits");
    let gates = journal(&dir, "run-gate").await.run.state["hook_gates"].clone();
    assert_eq!(gates, json!(["turn:1/call:c2"]), "the gate is persisted by the pause commit");
    // approve it; the process dies while the ungated sibling `a` runs
    {
        let agent = build(true);
        let fut = runner1.resume(&agent, &i, Decisions::approve_all());
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = a.started.notified() => {} }
    }
    expiry().await;
    // recovery without the hook: the call was approved, but that approval expired, and nothing
    // else says it needs a person; the recorded gate does
    let s2 = store(&dir).await;
    let runner2 = runner(s2.clone()).build().unwrap();
    let r = runner2.recover(&build(false), "run-gate").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    let again = r.interruption.unwrap();
    assert_eq!(again.reason.as_deref(), Some("effect_not_applied"));
    assert_eq!(again.pending.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), vec!["c2"]);
    assert_eq!(b.runs(), 0, "the gated call did not run without a fresh decision");
    // a fresh approval lets it through
    let done = runner2.resume(&build(false), &again, Decisions::approve_all()).await.unwrap();
    assert_eq!((done.status, done.final_output.as_str()), (RunStatus::Completed, "fin"));
    assert_eq!((a.runs(), b.runs()), (2, 1));
}

#[tokio::test]
async fn a_pause_from_a_hook_is_recovered_without_the_hook() {
    let dir = tempfile::tempdir().unwrap();
    let b = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "b", json!({})), text("fin")]);
    let build = || Agent::builder("gates").model(model.clone()).tool(tool("b", ToolEffect::NonIdempotent, b.clone(), false, false, "B")).build().unwrap();
    let s1 = store(&dir).await;
    let runner1 = runner(s1.clone()).hooks(Arc::new(GateHook("b"))).build().unwrap();
    let paused = runner1.run_durable(&build(), "go", DurableConfig::new("run-hp", s1.clone()).lease_ttl(TTL)).await.unwrap();
    let i = paused.interruption.unwrap();
    drop((runner1, s1));
    // another process, no hook installed: recover hands the pending approval back
    let s2 = store(&dir).await;
    let runner2 = runner(s2.clone()).build().unwrap();
    let r = runner2.recover(&build(), "run-hp").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    assert_eq!(r.interruption.as_ref().unwrap().interruption_id, i.interruption_id);
    assert_eq!(b.runs(), 0);
    assert_eq!(journal(&dir, "run-hp").await.run.state["hook_gates"], json!(["turn:1/call:c1"]), "the gate is re-recorded with the pause");
    let done = runner2.resume(&build(), r.interruption.as_ref().unwrap(), Decisions::approve_all()).await.unwrap();
    assert_eq!((done.status, b.runs()), (RunStatus::Completed, 1));
}

// ------------------------------------------------------------------ a refused consume

/// An approval store that loads and saves normally but refuses to consume (another resume won).
struct RefusingStore(Arc<SqliteCheckpointStore>);

#[async_trait]
impl ApprovalStore for RefusingStore {
    async fn save_approval(&self, id: &str, payload: &str, expires_at: f64) -> Result<()> {
        self.0.save_approval(id, payload, expires_at).await
    }
    async fn load_approval(&self, id: &str) -> Result<Option<String>> {
        self.0.load_approval(id).await
    }
    async fn consume_approval(&self, _id: &str, _payload: &str) -> Result<bool> {
        Ok(false)
    }
}

#[tokio::test]
async fn a_refused_consume_restores_the_claim_and_the_run_waits_again() {
    let dir = tempfile::tempdir().unwrap();
    let b = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "b", json!({})), text("fin")]);
    let build = || Agent::builder("refused").model(model.clone()).tool(tool("b", ToolEffect::NonIdempotent, b.clone(), false, true, "B")).build().unwrap();
    let s1 = store(&dir).await;
    let flaky = Arc::new(RefusingStore(s1.clone()));
    let runner1 = Runner::builder().checkpoint_store(s1.clone()).approval_store(flaky).lease_ttl(TTL).build().unwrap();
    let paused = runner1.run_durable(&build(), "go", DurableConfig::new("run-ref", s1.clone()).lease_ttl(TTL)).await.unwrap();
    let i = paused.interruption.unwrap();
    let err = runner1.resume(&build(), &i, Decisions::approve_all()).await.unwrap_err();
    assert!(matches!(err, NexuraError::ApprovalDecision(_)), "{err}");
    let snap = journal(&dir, "run-ref").await;
    assert_eq!(snap.run.status, ExecutionStatus::Paused, "a run that was waiting for a person waits again");
    assert!(snap.run.state["approval_claim"].is_null(), "the refused claim was taken back");
    assert_eq!(b.runs(), 0);
    // recovery hands back the same pause, and a good approval store lets it continue
    let s2 = store(&dir).await;
    let good = Runner::builder().checkpoint_store(s2.clone()).approval_store(s2.clone()).lease_ttl(TTL).build().unwrap();
    let r = good.recover(&build(), "run-ref").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    let again = r.interruption.unwrap();
    assert_eq!(again.interruption_id, i.interruption_id);
    let done = good.resume(&build(), &again, Decisions::approve_all()).await.unwrap();
    assert_eq!((done.status, b.runs()), (RunStatus::Completed, 1));
}

// ------------------------------------------------------------------ a claim the stopped resume never consumed

/// An approval store whose `consume` hangs once when armed (the process dies after the claim).
struct HangOnConsume {
    inner: Arc<SqliteCheckpointStore>,
    armed: AtomicBool,
    started: Notify,
}

#[async_trait]
impl ApprovalStore for HangOnConsume {
    async fn save_approval(&self, id: &str, payload: &str, expires_at: f64) -> Result<()> {
        self.inner.save_approval(id, payload, expires_at).await
    }
    async fn load_approval(&self, id: &str) -> Result<Option<String>> {
        self.inner.load_approval(id).await
    }
    async fn consume_approval(&self, id: &str, payload: &str) -> Result<bool> {
        if self.armed.swap(false, Ordering::SeqCst) {
            self.started.notify_one();
            futures::future::pending::<()>().await;
        }
        self.inner.consume_approval(id, payload).await
    }
}

async fn paused_then_crashed_after_claim(dir: &tempfile::TempDir, approval_ttl: Duration, b: Arc<Probe>, model: Arc<ScriptedModel>, run_id: &str) -> nexura_agents::RunInterruption {
    let build = || Agent::builder("replay").model(model.clone()).tool(tool("b", ToolEffect::NonIdempotent, b.clone(), false, true, "B")).build().unwrap();
    let s1 = store(dir).await;
    let hang = Arc::new(HangOnConsume { inner: s1.clone(), armed: AtomicBool::new(false), started: Notify::new() });
    let runner1 = Runner::builder().checkpoint_store(s1.clone()).approval_store(hang.clone()).approval_ttl(approval_ttl).lease_ttl(TTL).build().unwrap();
    let paused = runner1.run_durable(&build(), "go", DurableConfig::new(run_id, s1.clone()).lease_ttl(TTL)).await.unwrap();
    let i = paused.interruption.unwrap();
    hang.armed.store(true, Ordering::SeqCst);
    {
        let agent = build();
        let fut = runner1.resume(&agent, &i, Decisions::approve_all());
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = hang.started.notified() => {} }
    }
    assert_eq!(b.runs(), 0);
    i
}

#[tokio::test]
async fn recovery_replays_a_claim_whose_approval_was_never_consumed() {
    let dir = tempfile::tempdir().unwrap();
    let b = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "b", json!({})), text("fin")]);
    let i = paused_then_crashed_after_claim(&dir, Duration::from_secs(3600), b.clone(), model.clone(), "run-replay").await;
    expiry().await;
    let build = || Agent::builder("replay").model(model.clone()).tool(tool("b", ToolEffect::NonIdempotent, b.clone(), false, true, "B")).build().unwrap();
    let s2 = store(&dir).await;
    let runner2 = Runner::builder().checkpoint_store(s2.clone()).approval_store(s2.clone()).lease_ttl(TTL).build().unwrap();
    // resuming again is refused: the approval was claimed
    let refused = runner2.resume(&build(), &i, Decisions::approve_all()).await.unwrap_err();
    assert!(matches!(&refused, NexuraError::ApprovalDecision(m) if m.contains("recover()")), "{refused}");
    let r = runner2.recover(&build(), "run-replay").await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "fin"));
    assert_eq!(b.runs(), 1, "the recorded approval was used exactly once");
    // the approval is spent now
    assert!(!s2.consume_approval(&i.interruption_id, &i.canonical_payload().unwrap()).await.unwrap());
}

#[tokio::test]
async fn an_expired_claim_is_asked_for_again_with_a_fresh_interruption() {
    let dir = tempfile::tempdir().unwrap();
    let b = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "b", json!({})), text("fin")]);
    let i = paused_then_crashed_after_claim(&dir, Duration::from_millis(1000), b.clone(), model.clone(), "run-expired").await;
    expiry().await;
    let build = || Agent::builder("replay").model(model.clone()).tool(tool("b", ToolEffect::NonIdempotent, b.clone(), false, true, "B")).build().unwrap();
    let s2 = store(&dir).await;
    let runner2 = Runner::builder().checkpoint_store(s2.clone()).approval_store(s2.clone()).lease_ttl(TTL).build().unwrap();
    let r = runner2.recover(&build(), "run-expired").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    let fresh = r.interruption.unwrap();
    assert_ne!(fresh.interruption_id, i.interruption_id, "a fresh approval for the same calls");
    assert_eq!(fresh.pending.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), vec!["c1"]);
    assert_eq!(b.runs(), 0);
    assert!(journal(&dir, "run-expired").await.run.state["approval_claim"].is_null());
    // the old approval cannot be used any more; the fresh one can
    assert!(runner2.resume(&build(), &i, Decisions::approve_all()).await.is_err());
    let done = runner2.resume(&build(), &fresh, Decisions::approve_all()).await.unwrap();
    assert_eq!((done.status, done.final_output.as_str(), b.runs()), (RunStatus::Completed, "fin", 1));
}

// ------------------------------------------------------------------ the definition changed

#[tokio::test]
async fn recovering_with_a_changed_definition_warns_and_continues() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "t", json!({})), text("fin")]);
    let original = Agent::builder("def").instructions("v1").model(model.clone()).tool(tool("t", ToolEffect::Idempotent, probe.clone(), true, false, "ok")).build().unwrap();
    let s1 = store(&dir).await;
    let runner1 = runner(s1.clone()).build().unwrap();
    {
        let fut = runner1.run_durable(&original, "go", DurableConfig::new("run-def", s1.clone()).lease_ttl(TTL));
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = probe.started.notified() => {} }
    }
    expiry().await;
    let changed = Agent::builder("def").instructions("v2, changed").model(model.clone()).tool(tool("t", ToolEffect::Idempotent, probe.clone(), false, false, "ok")).build().unwrap();
    let s2 = store(&dir).await;
    let r = runner(s2.clone()).build().unwrap().recover(&changed, "run-def").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed, "a changed definition is a warning, not an error");
    let warning = r.events.iter().find(|e| e.kind == RunEventType::Custom && e.data["name"] == json!("definition_changed")).expect("a definition_changed event");
    assert_ne!(warning.data["data"]["stored_digest"], warning.data["data"]["digest"]);
    assert_eq!(warning.data["data"]["run_id"], json!("run-def"));
    assert!(warning.data["data"]["message"].as_str().unwrap().contains("differs from the definition"));
    // an unchanged definition says nothing
    let probe2 = Arc::new(Probe::default());
    let model2 = ScriptedModel::responses(vec![call("c1", "t", json!({})), text("fin")]);
    let build = |hang: bool| Agent::builder("same").model(model2.clone()).tool(tool("t", ToolEffect::Idempotent, probe2.clone(), hang, false, "ok")).build().unwrap();
    let s3 = store(&dir).await;
    {
        let agent = build(true);
        let runner3 = runner(s3.clone()).build().unwrap();
        let fut = runner3.run_durable(&agent, "go", DurableConfig::new("run-same", s3.clone()).lease_ttl(TTL));
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = probe2.started.notified() => {} }
    }
    expiry().await;
    let r = runner(store(&dir).await).build().unwrap().recover(&build(false), "run-same").await.unwrap();
    assert!(r.events.iter().all(|e| e.data.get("name") != Some(&json!("definition_changed"))));
}

// ------------------------------------------------------------------ verdict journaling

#[tokio::test]
async fn a_recovered_run_reuses_the_journaled_guardrail_verdict_instead_of_judging_again() {
    let dir = tempfile::tempdir().unwrap();
    let (t1, t2) = (Arc::new(Probe::default()), Arc::new(Probe::default()));
    let judged = Arc::new(AtomicUsize::new(0));
    let j = judged.clone();
    let judge = guardrail_sync("judge", move |_, _| {
        j.fetch_add(1, Ordering::SeqCst);
        GuardrailResult::passed(json!({"rule": "judge"}))
    });
    let guard = journaled_guardrail(judge, JournalSpec { policy_digest: "p1".into(), rule_id: "r".into(), check: "llm".into(), stage: "tool_input".into() });
    let model = ScriptedModel::responses(vec![calls(vec![("c1", "t1", json!({})), ("c2", "t2", json!({}))]), text("fin")]);
    let build = |hang: bool| {
        Agent::builder("verdicts")
            .model(model.clone())
            .agent_tool(AgentTool::from(tool("t1", ToolEffect::Idempotent, t1.clone(), false, false, "one")))
            .agent_tool(AgentTool::from(tool("t2", ToolEffect::Idempotent, t2.clone(), hang, false, "two")).input_guardrail(guard.clone()))
            .build()
            .unwrap()
    };
    let s1 = store(&dir).await;
    let runner1 = runner(s1.clone()).build().unwrap();
    {
        let agent = build(true);
        let fut = runner1.run_durable(&agent, "go", DurableConfig::new("run-verdict", s1.clone()).lease_ttl(TTL));
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = t2.started.notified() => {} }
    }
    assert_eq!(judged.load(Ordering::SeqCst), 1);
    let snap = journal(&dir, "run-verdict").await;
    let verdicts = snap.run.state[GUARD_VERDICTS_KEY].as_object().expect("verdicts are journaled");
    assert_eq!(verdicts.len(), 1);
    let record = verdicts.values().next().unwrap();
    assert_eq!(record["identity"]["step"], json!("turn:1/call:c2"));
    assert_eq!(record["identity"]["tool"], json!("t2"));
    assert_eq!(record["identity"]["stage"], json!("tool_input"));
    assert_eq!(record["result"]["tripwire"], json!(false));
    expiry().await;
    let r = runner(store(&dir).await).build().unwrap().recover(&build(false), "run-verdict").await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "fin"));
    assert_eq!((t1.runs(), t2.runs()), (1, 2), "the interrupted tool ran again after the crash");
    assert_eq!(judged.load(Ordering::SeqCst), 1, "the verdict came from the journal: the expensive check did not run again");
    let decisions = r.events_of(RunEventType::GuardrailDecision);
    assert!(decisions.iter().any(|d| d.data["guardrail"] == json!("judge") && d.data["cached"] == json!(true)), "the reused verdict is reported as cached: {decisions:?}");
}
