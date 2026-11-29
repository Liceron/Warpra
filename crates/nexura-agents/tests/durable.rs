//! Durable runs: crash simulation on a SQLite file, idempotency keys, leases and fencing,
//! effect-unknown pauses and outcome resolution, reconcile hooks, replay of a completed run.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use common::*;
use nexura_agents::durable::{
    call_step_key, idempotency_key_for, is_any_lease_lost, is_checkpoint_lease_lost, is_lease_lost, new_lease_owner, ExecutionId, ExecutionLease, ExecutionStatus,
    ExecutionStore, ReconcileResult, SqliteCheckpointStore, SqliteExecutionStore, DEFAULT_WORKSPACE,
};
use nexura_agents::{
    Agent, AgentTool, CheckpointStore, Decisions, DurableConfig, InMemoryCheckpointStore, OnUncertain, RecoverOptions, ResolvedOutcome, RunEventType, RunStatus, Runner,
};
use nexura_core::{FnTool, NexuraError, Result, Role, Tool, ToolEffect, ToolOutput, ToolSpec};
use parking_lot::Mutex;
use serde_json::{json, Value};
use tokio::sync::Notify;

const TTL: Duration = Duration::from_millis(700);

/// Observes tool executions: how often a tool ran and under which idempotency keys.
#[derive(Default)]
struct Probe {
    runs: AtomicUsize,
    keys: Mutex<Vec<String>>,
    started: Notify,
}

impl Probe {
    fn keys(&self) -> Vec<String> {
        self.keys.lock().clone()
    }
    fn runs(&self) -> usize {
        self.runs.load(Ordering::SeqCst)
    }
}

/// A tool that records its idempotency key (read from the execution metadata, the way a plain
/// `nexura_core::Tool` sees it). The first execution hangs forever when `hang_first` is set: the
/// test drops the run future there to simulate a crash.
fn probe_tool(name: &str, effect: ToolEffect, probe: Arc<Probe>, hang_first: bool, answer: &'static str) -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new(ToolSpec::new(name, "test tool", json!({"type":"object","properties":{"x":{"type":"integer"}}})), move |_, ctx| {
            let probe = probe.clone();
            async move {
                let key = ctx.exec.metadata.get("idempotency_key").and_then(Value::as_str).expect("idempotency key in metadata").to_string();
                let n = probe.runs.fetch_add(1, Ordering::SeqCst);
                probe.keys.lock().push(key);
                if hang_first && n == 0 {
                    probe.started.notify_one();
                    futures::future::pending::<()>().await;
                }
                Ok(ToolOutput::text(answer))
            }
        })
        .with_effect(effect),
    )
}

fn agent_with(model: Arc<ScriptedModel>, tool: Arc<dyn Tool>) -> Agent {
    Agent::builder("durable").instructions("Be durable.").model(model).tool(tool).build().unwrap()
}

fn runner_for(store: Arc<dyn CheckpointStore>) -> Runner {
    Runner::builder().checkpoint_store(store).lease_ttl(TTL).build().unwrap()
}

/// Start a durable run and drop its future while the first tool call is in flight.
async fn crash_mid_tool(runner: &Runner, agent: &Agent, store: Arc<dyn CheckpointStore>, run_id: &str, probe: &Probe) {
    let fut = runner.run_durable(agent, "go", DurableConfig::new(run_id, store).lease_ttl(TTL));
    tokio::pin!(fut);
    tokio::select! {
        r = &mut fut => panic!("the run finished instead of hanging: {:?}", r.map(|x| x.status)),
        _ = probe.started.notified() => {}
    }
    // `fut` is dropped when the function returns: the process "dies" with the call in flight
}

async fn wait_for_lease_expiry() {
    sleep_ms(TTL.as_millis() as u64 + 300).await;
}

fn db_path(dir: &tempfile::TempDir) -> std::path::PathBuf {
    dir.path().join("runs.db")
}

async fn journal_of(path: &std::path::Path, run_id: &str) -> nexura_agents::durable::ExecutionSnapshot {
    let exec = SqliteExecutionStore::open(path).await.unwrap();
    exec.get(&ExecutionId::new(DEFAULT_WORKSPACE, run_id).unwrap()).await.unwrap().expect("journal row")
}

// ------------------------------------------------------------------------------- crash + recover

#[tokio::test]
async fn crash_mid_idempotent_tool_recovers_with_the_same_key_and_no_extra_model_turn() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "sync_user", json!({"x": 1})), text("all done")]);
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let agent1 = agent_with(model.clone(), probe_tool("sync_user", ToolEffect::Idempotent, probe.clone(), true, "synced"));
    crash_mid_tool(&runner_for(store1.clone()), &agent1, store1.clone(), "run-1", &probe).await;
    assert_eq!(model.request_count(), 1);
    drop((agent1, store1));

    // A new runner on the same file: the dead worker's lease is still live, so recovery is refused.
    let store2: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let runner2 = runner_for(store2.clone());
    let agent2 = agent_with(model.clone(), probe_tool("sync_user", ToolEffect::Idempotent, probe.clone(), false, "synced"));
    let busy = runner2.recover(&agent2, "run-1").await.unwrap_err();
    assert!(matches!(&busy, NexuraError::RunRecovery(m) if m.contains("being executed by another caller")), "{busy}");

    wait_for_lease_expiry().await;
    let r = runner2.recover(&agent2, "run-1").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(r.run_id, "run-1");
    assert_eq!(r.final_output, "all done");
    assert!(r.messages.iter().any(|m| m.role == Role::Tool && m.text() == "synced"));

    // the tool ran twice under the SAME idempotency key, and the model was asked exactly once more
    let keys = probe.keys();
    assert_eq!(keys.len(), 2);
    assert_eq!(keys[0], keys[1]);
    assert_eq!(keys[0], idempotency_key_for(DEFAULT_WORKSPACE, "run-1", &call_step_key(1, "c1", 1)));
    assert!(keys[0].starts_with("nx-") && keys[0].len() == 35);
    assert_eq!(model.request_count(), 2, "the completed model turn is not requested again");

    // the journal records one dispatch, a takeover after expiry (token 2) and a completed run
    let snap = journal_of(&db_path(&dir), "run-1").await;
    assert_eq!(snap.run.status, ExecutionStatus::Completed);
    assert_eq!(snap.run.fencing_token, 2);
    let step = &snap.steps[&call_step_key(1, "c1", 1)];
    assert_eq!(step.intent.as_ref().unwrap().idempotency_key, keys[0]);
    assert_eq!(step.outcome.as_ref().unwrap().output, json!("synced"));
    assert!(snap.events.iter().any(|e| e.event_type == "tool_dispatched"));
    assert!(snap.events.iter().any(|e| e.event_type == "run_completed"));
    // finished runs leave no checkpoint behind
    assert!(store2.load("run-1").await.unwrap().is_none());
    assert!(store2.list_incomplete(10).await.unwrap().is_empty());
}

#[tokio::test]
async fn recover_errors_for_unknown_runs_missing_store_and_other_agents() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let runner = runner_for(store.clone());
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "t", json!({})), text("x")]);
    let agent = agent_with(model.clone(), probe_tool("t", ToolEffect::Idempotent, probe.clone(), true, "r"));
    let e = runner.recover(&agent, "nope").await.unwrap_err();
    assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains("No checkpoint found for run 'nope'")), "{e}");
    let e = Runner::new().recover(&agent, "nope").await.unwrap_err();
    assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains("needs a checkpoint store")), "{e}");

    crash_mid_tool(&runner, &agent, store.clone(), "run-x", &probe).await;
    wait_for_lease_expiry().await;
    let other = Agent::builder("someone else").model(model).build().unwrap();
    let e = runner.recover(&other, "run-x").await.unwrap_err();
    assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains("belongs to agent 'durable', not 'someone else'")), "{e}");
    // a refused recovery leaves the run recoverable; an existing id cannot start a second run
    let e = runner.run_durable(&agent, "again", DurableConfig::new("run-x", store.clone())).await.unwrap_err();
    assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains("already exists")), "{e}");
    let e = runner.run_durable(&agent, "again", DurableConfig::new("r", Arc::new(InMemoryCheckpointStore::new()))).await.unwrap_err();
    assert!(matches!(e, NexuraError::Validation(_)), "a store without a journal is refused");
}

#[tokio::test]
async fn in_memory_durable_store_recovers_within_the_process() {
    let store = Arc::new(InMemoryCheckpointStore::durable());
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "t", json!({})), text("fin")]);
    let agent = agent_with(model.clone(), probe_tool("t", ToolEffect::Pure, probe.clone(), true, "r"));
    let dynstore: Arc<dyn CheckpointStore> = store.clone();
    let runner = runner_for(dynstore.clone());
    crash_mid_tool(&runner, &agent, dynstore.clone(), "mem-1", &probe).await;
    wait_for_lease_expiry().await;
    let r = runner.recover(&agent, "mem-1").await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "fin"));
    assert_eq!(probe.runs(), 2, "a pure tool simply runs again");
    assert_eq!(model.request_count(), 2);
}

// ------------------------------------------------------------------------------- effect unknown

async fn crash_then_recover_to_pause(dir: &tempfile::TempDir, model: Arc<ScriptedModel>, probe: Arc<Probe>, effect: ToolEffect) -> (Runner, Agent, nexura_agents::RunInterruption) {
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(dir)).await.unwrap());
    let agent1 = agent_with(model.clone(), probe_tool("charge", effect, probe.clone(), true, "charged"));
    crash_mid_tool(&runner_for(store1.clone()), &agent1, store1, "run-c", &probe).await;
    wait_for_lease_expiry().await;
    let store2: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(dir)).await.unwrap());
    let runner = runner_for(store2);
    let agent = agent_with(model, probe_tool("charge", effect, probe, false, "charged"));
    let r = runner.recover(&agent, "run-c").await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    let i = r.interruption.clone().expect("interruption");
    assert!(r.events_of(RunEventType::RunPaused).len() == 1);
    (runner, agent, i)
}

#[tokio::test]
async fn non_idempotent_crash_pauses_with_effect_unknown_and_outcome_confirms() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "charge", json!({"x": 5})), text("receipt sent")]);
    let (runner, agent, i) = crash_then_recover_to_pause(&dir, model.clone(), probe.clone(), ToolEffect::NonIdempotent).await;

    assert_eq!(i.reason.as_deref(), Some("outcome_unknown_after_crash"));
    assert_eq!(i.pause_reason(), "effect_unknown");
    assert_eq!(i.pending.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), vec!["c1"]);
    assert_eq!(probe.runs(), 1, "a non-idempotent call is never re-run on its own");
    let snap = journal_of(&db_path(&dir), "run-c").await;
    assert_eq!(snap.run.status, ExecutionStatus::Paused);
    assert!(snap.run.lease_owner.is_none(), "a paused run holds no lease");
    assert_eq!(snap.run.state["pause_reason"], json!("effect_unknown"));
    let effect = snap.effects.values().next().unwrap();
    assert_eq!(effect.status, nexura_agents::durable::EffectStatus::Indeterminate);

    // the human knows the charge went through
    let r = runner.resume(&agent, &i, Decisions::new().outcome("c1", ResolvedOutcome::confirmed("charged #42")).actor("ops@example")).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(r.final_output, "receipt sent");
    assert_eq!(probe.runs(), 1, "the confirmed call is not run again");
    let req = model.requests.lock().last().cloned().unwrap();
    assert!(req.messages.iter().any(|m| m.role == Role::Tool && m.text() == "charged #42"));
    let snap = journal_of(&db_path(&dir), "run-c").await;
    assert_eq!(snap.run.status, ExecutionStatus::Completed);
    let effect = snap.effects.values().next().unwrap();
    assert_eq!(effect.status, nexura_agents::durable::EffectStatus::Resolved);
    assert_eq!(effect.resolution, Some(nexura_agents::durable::EffectResolution::Confirmed));
    assert_eq!(effect.resolved_by.as_deref(), Some("ops@example"));
    // an outcome cannot be replayed on a finished run
    assert!(runner.resume(&agent, &i, Decisions::new().outcome("c1", ResolvedOutcome::confirmed("x"))).await.is_err());
}

#[tokio::test]
async fn outcome_not_applied_sends_the_call_again_under_a_new_idempotency_key() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "charge", json!({})), text("ok")]);
    let (runner, agent, i) = crash_then_recover_to_pause(&dir, model.clone(), probe.clone(), ToolEffect::NonIdempotent).await;
    let r = runner.resume(&agent, &i, Decisions::new().outcome("c1", ResolvedOutcome::not_applied())).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let keys = probe.keys();
    assert_eq!(keys.len(), 2);
    assert_ne!(keys[0], keys[1], "a new attempt gets a new key");
    assert_eq!(keys[0], idempotency_key_for(DEFAULT_WORKSPACE, "run-c", "turn:1/call:c1"));
    assert_eq!(keys[1], idempotency_key_for(DEFAULT_WORKSPACE, "run-c", "turn:1/call:c1#2"));
    let snap = journal_of(&db_path(&dir), "run-c").await;
    assert!(snap.steps.contains_key("turn:1/call:c1#2"));
    assert_eq!(snap.effects.len(), 2);
}

#[tokio::test]
async fn approving_an_unknown_call_means_send_it_again_and_rejecting_tells_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "charge", json!({})), text("ok")]);
    let (runner, agent, i) = crash_then_recover_to_pause(&dir, model.clone(), probe.clone(), ToolEffect::NonIdempotent).await;
    let digest = i.pending_digests().unwrap()["c1"].clone();
    // rejecting: the model is told a human refused and the tool does not run
    let rejected = runner.resume(&agent, &i, Decisions::new().reject("c1", "do not charge twice")).await.unwrap();
    assert_eq!(rejected.status, RunStatus::Completed);
    assert_eq!(probe.runs(), 1);
    assert!(rejected.messages.iter().any(|m| m.text().contains("rejected by a human reviewer: do not charge twice")));
    drop(digest);
}

#[tokio::test]
async fn approving_an_unknown_call_runs_it_again() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "charge", json!({})), text("ok")]);
    let (runner, agent, i) = crash_then_recover_to_pause(&dir, model.clone(), probe.clone(), ToolEffect::NonIdempotent).await;
    let digest = i.pending_digests().unwrap()["c1"].clone();
    let r = runner.resume(&agent, &i, Decisions::new().approve("c1", digest)).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(probe.runs(), 2);
    assert_ne!(probe.keys()[0], probe.keys()[1]);
}

#[tokio::test]
async fn outcome_failed_fails_the_run_and_outcomes_need_the_unknown_reason() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "charge", json!({})), text("never")]);
    let (runner, agent, i) = crash_then_recover_to_pause(&dir, model.clone(), probe.clone(), ToolEffect::NonIdempotent).await;
    // every pending call needs exactly one decision
    let e = runner.resume(&agent, &i, Decisions::new()).await.unwrap_err();
    assert!(e.to_string().contains("exactly once"), "{e}");
    let e = runner.resume(&agent, &i, Decisions::new().outcome("c1", ResolvedOutcome::failed("card declined"))).await.unwrap_err();
    assert!(matches!(&e, NexuraError::ToolExecution { message, .. } if message.contains("resolved as failed: card declined")), "{e}");
    let snap = journal_of(&db_path(&dir), "run-c").await;
    assert_eq!(snap.run.status, ExecutionStatus::Failed);
    assert_eq!(snap.effects.values().next().unwrap().resolution, Some(nexura_agents::durable::EffectResolution::Failed));
    assert_eq!(model.request_count(), 1, "no model turn after a failed effect");
}

#[tokio::test]
async fn outcomes_are_refused_for_approval_pauses() {
    let store = Arc::new(InMemoryCheckpointStore::new());
    let model = ScriptedModel::responses(vec![call("c1", "gated", json!({})), text("done")]);
    let gated: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("gated", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("x")) }).requiring_approval());
    let agent = agent_with(model, gated);
    let runner = Runner::builder().approval_store(store).build().unwrap();
    let r = runner.run(&agent, "go").await.unwrap();
    let i = r.interruption.unwrap();
    let e = runner.resume(&agent, &i, Decisions::new().outcome("c1", ResolvedOutcome::confirmed("x"))).await.unwrap_err();
    assert!(e.to_string().contains("waiting for approval"), "{e}");
}

// ------------------------------------------------------------------------------- reconcile

#[derive(Clone, Copy)]
enum Verdict {
    Applied,
    NotApplied,
    Unknown,
}

async fn reconcile_case(verdict: Verdict) -> (RunStatus, Arc<Probe>, Arc<ScriptedModel>, Arc<Mutex<Vec<Option<String>>>>) {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let seen_keys: Arc<Mutex<Vec<Option<String>>>> = Arc::default();
    let model = ScriptedModel::responses(vec![call("c1", "ship", json!({})), text("shipped")]);
    let build = |hang: bool| -> Agent {
        let seen = seen_keys.clone();
        let tool = AgentTool::from_core(probe_tool("ship", ToolEffect::Reconcilable, probe.clone(), hang, "label printed")).reconciler(move |ctx, intent| {
            let seen = seen.clone();
            async move {
                // the hook sees the key the call was originally sent under
                assert_eq!(Some(intent.idempotency_key.clone()), ctx.idempotency_key);
                seen.lock().push(ctx.idempotency_key.clone());
                Ok(match verdict {
                    Verdict::Applied => ReconcileResult::Applied { result: json!("label from carrier") },
                    Verdict::NotApplied => ReconcileResult::NotApplied,
                    Verdict::Unknown => ReconcileResult::Unknown,
                })
            }
        });
        Agent::builder("durable").model(model.clone()).agent_tool(tool).build().unwrap()
    };
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let agent1 = build(true);
    crash_mid_tool(&runner_for(store1.clone()), &agent1, store1, "run-r", &probe).await;
    wait_for_lease_expiry().await;
    let store2: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let r = runner_for(store2).recover(&build(false), "run-r").await.unwrap();
    (r.status, probe, model, seen_keys)
}

#[tokio::test]
async fn reconcile_applied_answers_the_call_without_running_it_again() {
    let (status, probe, model, seen) = reconcile_case(Verdict::Applied).await;
    assert_eq!(status, RunStatus::Completed);
    assert_eq!(probe.runs(), 1);
    assert_eq!(seen.lock().len(), 1);
    assert_eq!(seen.lock()[0].as_deref(), Some(probe.keys()[0].as_str()));
    let req = model.requests.lock().last().cloned().unwrap();
    assert!(req.messages.iter().any(|m| m.role == Role::Tool && m.text() == "label from carrier"));
}

#[tokio::test]
async fn reconcile_not_applied_runs_the_call_again() {
    let (status, probe, _model, seen) = reconcile_case(Verdict::NotApplied).await;
    assert_eq!(status, RunStatus::Completed);
    assert_eq!(probe.runs(), 2);
    assert_eq!(seen.lock().len(), 1);
}

#[tokio::test]
async fn reconcile_unknown_pauses_for_a_human() {
    let (status, probe, _model, _seen) = reconcile_case(Verdict::Unknown).await;
    assert_eq!(status, RunStatus::Paused);
    assert_eq!(probe.runs(), 1);
}

#[tokio::test]
async fn on_uncertain_fail_and_tell_model() {
    // fail: an error, and the run stays recoverable (nothing is deleted)
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "charge", json!({})), text("model was told")]);
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let agent = agent_with(model.clone(), probe_tool("charge", ToolEffect::NonIdempotent, probe.clone(), true, "charged"));
    crash_mid_tool(&runner_for(store1.clone()), &agent, store1, "run-u", &probe).await;
    wait_for_lease_expiry().await;
    let store2: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let runner = runner_for(store2.clone());
    let opts = |p: OnUncertain| RecoverOptions { on_uncertain: p, ..Default::default() };
    let e = runner.recover_with(&agent, "run-u", opts(OnUncertain::Fail)).await.unwrap_err();
    assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains("may have executed: charge(c1)") && m.contains("outcome is unknown")), "{e}");
    assert!(store2.load("run-u").await.unwrap().is_some(), "a refused recovery keeps the checkpoint");
    // tell_model: the model gets the unknown-outcome result and decides what to do
    let r = runner.recover_with(&agent, "run-u", opts(OnUncertain::TellModel)).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(probe.runs(), 1);
    let req = model.requests.lock().last().cloned().unwrap();
    assert!(req.messages.iter().any(|m| m.role == Role::Tool && m.text().contains("outcome of this action is unknown")));
}

// ------------------------------------------------------------------------------- leases

#[tokio::test]
async fn heartbeat_keeps_the_lease_alive_during_a_tool_longer_than_the_ttl() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let slow: Arc<dyn Tool> = Arc::new(
        FnTool::new(ToolSpec::new("slow", "", json!({"type":"object"})), |_, _| async {
            sleep_ms(1800).await;
            Ok(ToolOutput::text("slept"))
        })
        .with_effect(ToolEffect::Idempotent),
    );
    let model = ScriptedModel::responses(vec![call("c1", "slow", json!({})), text("done")]);
    let agent = agent_with(model, slow);
    let r = runner_for(store).run_durable(&agent, "go", DurableConfig::new("run-h", Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap())).lease_ttl(TTL)).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let snap = journal_of(&db_path(&dir), "run-h").await;
    assert_eq!(snap.run.fencing_token, 1, "renewals keep the token; the lease never lapsed");
    assert!(snap.run.revision > 4);
}

#[tokio::test]
async fn stale_checkpoint_writer_is_fenced_and_the_new_owner_survives() {
    let dir = tempfile::tempdir().unwrap();
    let store = SqliteCheckpointStore::open(db_path(&dir)).await.unwrap();
    let ttl = Duration::from_millis(250);
    let (a, b) = (new_lease_owner(), new_lease_owner());
    assert!(store.claim("r", &a, ttl).await.unwrap());
    assert!(!store.claim("r", &b, ttl).await.unwrap(), "a live claim blocks competitors");
    store.save_fenced("r", "model_next", &json!({"by": "a"}), Some(&a)).await.unwrap();
    // an owner-less writer cannot write under a live claim
    assert!(is_checkpoint_lease_lost(&store.save("r", "model_next", &json!({"by": "nobody"})).await.unwrap_err()));
    sleep_ms(400).await;
    assert!(store.claim("r", &b, ttl).await.unwrap(), "the claim expired and is taken over");
    store.save_fenced("r", "tools_pending", &json!({"by": "b"}), Some(&b)).await.unwrap();
    // the old owner can neither write nor delete
    let e = store.save_fenced("r", "tools_pending", &json!({"by": "a-again"}), Some(&a)).await.unwrap_err();
    assert!(is_checkpoint_lease_lost(&e) && e.to_string().contains("being recovered by another caller"), "{e}");
    assert!(is_checkpoint_lease_lost(&store.delete_fenced("r", Some(&a)).await.unwrap_err()));
    let (phase, payload) = store.load("r").await.unwrap().unwrap();
    assert_eq!((phase.as_str(), payload["by"].as_str()), ("tools_pending", Some("b")));
    // a holder whose claim expired with nobody else around is also refused (its lease is gone)
    sleep_ms(400).await;
    let e = store.save_fenced("r", "tools_pending", &json!({"by": "b-late"}), Some(&b)).await.unwrap_err();
    assert!(is_checkpoint_lease_lost(&e) && e.to_string().contains("is gone"), "{e}");
    // releasing and listing
    store.release("r", &a).await.unwrap();
    assert_eq!(store.list_incomplete(5).await.unwrap(), vec!["r".to_string()]);
    store.delete("r").await.unwrap();
    assert!(store.list_incomplete(5).await.unwrap().is_empty());
}

#[tokio::test]
async fn a_run_whose_journal_lease_was_taken_stops_without_writing() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let release_tool = Arc::new(Notify::new());
    let gate = release_tool.clone();
    let probe = Arc::new(Probe::default());
    let p2 = probe.clone();
    let blocking: Arc<dyn Tool> = Arc::new(
        FnTool::new(ToolSpec::new("wait", "", json!({"type":"object"})), move |_, _| {
            let gate = gate.clone();
            let p = p2.clone();
            async move {
                p.started.notify_one();
                gate.notified().await;
                Ok(ToolOutput::text("late result"))
            }
        })
        .with_effect(ToolEffect::Idempotent),
    );
    let model = ScriptedModel::responses(vec![call("c1", "wait", json!({})), text("never")]);
    let agent = agent_with(model.clone(), blocking);
    let dynstore: Arc<dyn CheckpointStore> = store.clone();
    let runner = runner_for(dynstore.clone());
    let run = tokio::spawn({
        let (runner, agent, dynstore) = (runner.clone(), agent.clone(), dynstore.clone());
        async move { runner.run_durable(&agent, "go", DurableConfig::new("run-l", dynstore).lease_ttl(Duration::from_millis(400))).await }
    });
    probe.started.notified().await;

    // an operator releases the worker's lease and another worker claims the run: token 2
    let exec = store.execution();
    let id = ExecutionId::new(DEFAULT_WORKSPACE, "run-l").unwrap();
    let snap = exec.get(&id).await.unwrap().unwrap();
    let held = ExecutionLease { execution_id: id.clone(), owner: snap.run.lease_owner.clone().unwrap(), fencing_token: snap.run.fencing_token, expires_at: snap.run.lease_expires_at.unwrap() };
    exec.release(&held).await.unwrap();
    let thief = exec.claim(&id, "thief", Duration::from_secs(30), &snap.run.definition_digest).await.unwrap().unwrap();
    assert_eq!(thief.fencing_token, 2);
    release_tool.notify_one();

    let e = run.await.unwrap().unwrap_err();
    assert!(is_any_lease_lost(&e), "{e}");
    assert_eq!(model.request_count(), 1, "the stale worker asked the model for nothing more");
    // the new owner's row is untouched and the checkpoint was neither deleted nor rewritten as complete
    let snap = exec.get(&id).await.unwrap().unwrap();
    assert_eq!((snap.run.lease_owner.as_deref(), snap.run.fencing_token, snap.run.status), (Some("thief"), 2, ExecutionStatus::Running));
    let (phase, _) = store.load("run-l").await.unwrap().expect("checkpoint kept for the new owner");
    assert_ne!(phase, "completed");
    // the stale handle is refused by the journal itself
    assert!(is_lease_lost(&exec.renew(&held, Duration::from_secs(1)).await.unwrap_err()));
}

// ------------------------------------------------------------------------------- completed replay

/// Delegates to a SQLite store but its `delete_fenced` can hang forever (the process dies between
/// the `completed` checkpoint and its deletion).
struct HangingDelete {
    inner: SqliteCheckpointStore,
    hang: std::sync::atomic::AtomicBool,
    hit: Notify,
}

#[async_trait]
impl CheckpointStore for HangingDelete {
    async fn save(&self, run_id: &str, phase: &str, payload: &Value) -> Result<()> {
        self.inner.save(run_id, phase, payload).await
    }
    async fn load(&self, run_id: &str) -> Result<Option<(String, Value)>> {
        self.inner.load(run_id).await
    }
    async fn delete(&self, run_id: &str) -> Result<()> {
        self.inner.delete(run_id).await
    }
    async fn save_fenced(&self, run_id: &str, phase: &str, payload: &Value, owner: Option<&str>) -> Result<()> {
        self.inner.save_fenced(run_id, phase, payload, owner).await
    }
    async fn delete_fenced(&self, run_id: &str, owner: Option<&str>) -> Result<()> {
        if self.hang.load(Ordering::SeqCst) {
            self.hit.notify_one();
            futures::future::pending::<()>().await;
        }
        self.inner.delete_fenced(run_id, owner).await
    }
    async fn claim(&self, run_id: &str, owner: &str, lease: Duration) -> Result<bool> {
        self.inner.claim(run_id, owner, lease).await
    }
    async fn release(&self, run_id: &str, owner: &str) -> Result<()> {
        self.inner.release(run_id, owner).await
    }
    async fn list_incomplete(&self, limit: usize) -> Result<Vec<String>> {
        self.inner.list_incomplete(limit).await
    }
    fn execution_store(&self) -> Option<nexura_agents::durable::DynExecutionStore> {
        self.inner.execution_store()
    }
    fn workspace_id(&self) -> String {
        self.inner.workspace_id()
    }
}

#[tokio::test]
async fn completed_checkpoint_is_replayed_without_a_model_call_or_second_session_save() {
    use nexura_agents::{RunConfig, SessionStore, SqliteSessionStore};
    let dir = tempfile::tempdir().unwrap();
    let hanging = Arc::new(HangingDelete { inner: SqliteCheckpointStore::open(db_path(&dir)).await.unwrap(), hang: true.into(), hit: Notify::new() });
    let sessions = Arc::new(SqliteSessionStore::open(dir.path().join("sessions.db")).await.unwrap());
    let model = ScriptedModel::responses(vec![text("final answer")]);
    let agent = Agent::builder("durable").model(model.clone()).build().unwrap();
    let dynstore: Arc<dyn CheckpointStore> = hanging.clone();
    let runner = Runner::builder().checkpoint_store(dynstore.clone()).session_store(sessions.clone()).lease_ttl(TTL).build().unwrap();
    let cfg = || RunConfig::default().with_session("s1");
    {
        let fut = runner.run_durable_with(&agent, "hello", DurableConfig::new("run-d", dynstore.clone()).lease_ttl(TTL), cfg());
        tokio::pin!(fut);
        tokio::select! { r = &mut fut => panic!("finished: {:?}", r.map(|x| x.status)), _ = hanging.hit.notified() => {} }
    }
    let (phase, _) = hanging.load("run-d").await.unwrap().unwrap();
    assert_eq!(phase, "completed");
    assert_eq!(journal_of(&db_path(&dir), "run-d").await.run.status, ExecutionStatus::Completed);
    assert_eq!(sessions.get("s1").await.unwrap().unwrap().revision, 1);

    hanging.hang.store(false, Ordering::SeqCst);
    wait_for_lease_expiry().await; // the dead worker still holds the checkpoint claim
    let r = runner.recover_with(&agent, "run-d", RecoverOptions { config: cfg(), ..Default::default() }).await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "final answer"));
    assert_eq!(model.request_count(), 1, "no model call on replay");
    assert_eq!(sessions.get("s1").await.unwrap().unwrap().revision, 1, "no second session save");
    assert!(r.events_of(RunEventType::FinalOutput).len() == 1 && r.events_of(RunEventType::RunCompleted).len() == 1);
    assert!(hanging.load("run-d").await.unwrap().is_none(), "the lost cleanup was finished");
}

// ------------------------------------------------------------------------------- pause + resume

#[tokio::test]
async fn approval_pause_releases_the_lease_and_a_new_runner_resumes_the_journaled_run() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let gated: Arc<dyn Tool> = {
        let probe = probe.clone();
        Arc::new(
            FnTool::new(ToolSpec::new("gated", "", json!({"type":"object"})), move |_, _| {
                let probe = probe.clone();
                async move {
                    probe.runs.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolOutput::text("approved action done"))
                }
            })
            .requiring_approval(),
        )
    };
    let model = ScriptedModel::responses(vec![call("c1", "gated", json!({})), text("finished")]);
    let agent = agent_with(model, gated);
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let runner1 = Runner::builder().checkpoint_store(store1.clone()).approval_store(Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap())).lease_ttl(TTL).build().unwrap();
    let paused = runner1.run_durable(&agent, "go", DurableConfig::new("run-p", store1.clone()).lease_ttl(TTL)).await.unwrap();
    assert_eq!(paused.status, RunStatus::Paused);
    let i = paused.interruption.unwrap();
    assert_eq!(i.pause_reason(), "approval");
    let snap = journal_of(&db_path(&dir), "run-p").await;
    assert_eq!((snap.run.status, snap.run.lease_owner.clone()), (ExecutionStatus::Paused, None), "a paused run holds no lease");
    let (phase, _) = store1.load("run-p").await.unwrap().unwrap();
    assert_eq!(phase, "paused");
    assert!(store1.claim("run-p", "someone", TTL).await.unwrap(), "the checkpoint claim was released too");
    store1.release("run-p", "someone").await.unwrap();
    drop((runner1, store1));

    // another process picks the paused run up from the store and approves it
    let store2: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let runner2 = Runner::builder().checkpoint_store(store2.clone()).approval_store(Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap())).lease_ttl(TTL).build().unwrap();
    let (_, payload) = store2.load("run-p").await.unwrap().unwrap();
    let loaded = nexura_agents::durable::decode_checkpoint("run-p", &payload).unwrap();
    assert_eq!(loaded.phase, "paused");
    let r = runner2.resume(&agent, &loaded.interruption, Decisions::approve_all()).await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "finished"));
    assert_eq!(probe.runs(), 1);
    let snap = journal_of(&db_path(&dir), "run-p").await;
    assert_eq!(snap.run.status, ExecutionStatus::Completed);
    assert!(snap.events.iter().any(|e| e.event_type == "run_paused") && snap.events.iter().any(|e| e.event_type == "run_resumed"));
    assert!(store2.load("run-p").await.unwrap().is_none());
}

#[tokio::test]
async fn plain_run_with_a_journal_capable_store_is_leased_journaled_and_cleaned_up() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "w", json!({})), text("ok")]);
    let agent = agent_with(model, probe_tool("w", ToolEffect::NonIdempotent, probe.clone(), false, "wrote"));
    let r = runner_for(store.clone()).run(&agent, "go").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let snap = journal_of(&db_path(&dir), &r.run_id).await;
    assert_eq!(snap.run.status, ExecutionStatus::Completed);
    let step_key = call_step_key(1, "c1", 1);
    assert_eq!(snap.steps[&step_key].intent.as_ref().unwrap().idempotency_key, probe.keys()[0]);
    assert_eq!(snap.steps[&step_key].outcome.as_ref().unwrap().output, json!("wrote"));
    assert_eq!(snap.events.iter().map(|e| e.event_type.as_str()).collect::<Vec<_>>(), vec!["tool_dispatched", "tool_completed", "run_completed"]);
    assert!(store.load(&r.run_id).await.unwrap().is_none());
    // pure tools leave no step in the journal
    let model = ScriptedModel::responses(vec![call("c1", "p", json!({})), text("ok")]);
    let agent = agent_with(model, probe_tool("p", ToolEffect::Pure, probe, false, "read"));
    let r = runner_for(store).run(&agent, "go").await.unwrap();
    assert!(journal_of(&db_path(&dir), &r.run_id).await.steps.is_empty());
}

#[tokio::test]
async fn a_failed_run_is_terminal_and_not_recoverable() {
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let boom: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("boom", "", json!({"type":"object"})), |_, _| async { Err(NexuraError::ToolExecution { tool: "boom".into(), message: "kaput".into() }) }));
    let model = ScriptedModel::responses(vec![call("c1", "boom", json!({})), text("never")]);
    let agent = agent_with(model, boom);
    let runner = runner_for(store.clone());
    let e = runner.run_durable(&agent, "go", DurableConfig::new("run-f", store.clone()).lease_ttl(TTL)).await.unwrap_err();
    assert!(matches!(e, NexuraError::ToolExecution { .. }));
    let snap = journal_of(&db_path(&dir), "run-f").await;
    assert_eq!(snap.run.status, ExecutionStatus::Failed);
    assert_eq!(snap.effects.values().next().unwrap().status, nexura_agents::durable::EffectStatus::Indeterminate, "the dispatched effect's outcome is unknown");
    let e = runner.recover(&agent, "run-f").await.unwrap_err();
    assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains("No checkpoint found")), "{e}");
}

// ------------------------------------------------------------------------------- more crash points

fn gated_tool(name: &str, effect: ToolEffect, probe: Arc<Probe>, hang_first: bool, answer: &'static str) -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new(ToolSpec::new(name, "gated", json!({"type":"object"})), move |_, _| {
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
        .with_effect(effect)
        .requiring_approval(),
    )
}

/// Drop a run future after `ms` (a crash at a point the test cannot signal from inside).
async fn crash_after(ms: u64, fut: impl std::future::Future<Output = Result<nexura_agents::RunResult>>) {
    assert!(tokio::time::timeout(Duration::from_millis(ms), fut).await.is_err(), "the run was expected to hang");
}

#[tokio::test]
async fn crash_before_the_model_answers_requests_it_again_without_running_tools() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::new(vec![Turn::Hang, Turn::Resp(call("c1", "t", json!({}))), Turn::Resp(text("fin"))]);
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let agent = agent_with(model.clone(), probe_tool("t", ToolEffect::NonIdempotent, probe.clone(), false, "r"));
    let runner = runner_for(store1.clone());
    crash_after(300, runner.run_durable(&agent, "go", DurableConfig::new("run-m", store1.clone()).lease_ttl(TTL))).await;
    assert_eq!((probe.runs(), model.request_count()), (0, 1));
    assert_eq!(store1.load("run-m").await.unwrap().unwrap().0, "model_next");
    wait_for_lease_expiry().await;
    let r = runner.recover(&agent, "run-m").await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "fin"));
    assert_eq!((probe.runs(), model.request_count()), (1, 3), "at most the one in-flight model call is repeated");
}

#[tokio::test]
async fn crash_before_a_non_idempotent_dispatch_runs_it_exactly_once_without_pausing() {
    use nexura_agents::{Hooks, RunContext};
    struct HangOnce(AtomicUsize, Notify);
    #[async_trait]
    impl Hooks for HangOnce {
        async fn before_tool(&self, _ctx: &RunContext, _call: &nexura_core::ToolCall) -> Result<Option<String>> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                self.1.notify_one();
                futures::future::pending::<()>().await;
            }
            Ok(None)
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let hook = Arc::new(HangOnce(AtomicUsize::new(0), Notify::new()));
    let model = ScriptedModel::responses(vec![call("c1", "charge", json!({})), text("done")]);
    let store: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let agent = Agent::builder("durable").model(model).tool(probe_tool("charge", ToolEffect::NonIdempotent, probe.clone(), false, "charged")).build().unwrap();
    let runner = Runner::builder().checkpoint_store(store.clone()).lease_ttl(TTL).hooks(hook.clone()).build().unwrap();
    {
        let fut = runner.run_durable(&agent, "go", DurableConfig::new("run-b", store.clone()).lease_ttl(TTL));
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = hook.1.notified() => {} }
    }
    assert_eq!(probe.runs(), 0);
    assert!(journal_of(&db_path(&dir), "run-b").await.steps.is_empty(), "no intent was recorded before the dispatch");
    wait_for_lease_expiry().await;
    let r = runner.recover(&agent, "run-b").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(probe.runs(), 1);
}

#[tokio::test]
async fn crash_after_a_result_commit_continues_without_repeating_that_call() {
    let dir = tempfile::tempdir().unwrap();
    let first = Arc::new(Probe::default());
    let second = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![with_usage(calls(vec![("c1", "first", json!({})), ("c2", "second", json!({}))]), 10, 5), text_usage("both done", 7, 3)]);
    let build = |hang: bool| {
        Agent::builder("durable")
            .model(model.clone())
            .tool(probe_tool("first", ToolEffect::NonIdempotent, first.clone(), false, "one"))
            .tool(probe_tool("second", ToolEffect::Pure, second.clone(), hang, "two"))
            .build()
            .unwrap()
    };
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    crash_mid_tool(&runner_for(store1.clone()), &build(true), store1, "run-k", &second).await;
    wait_for_lease_expiry().await;
    let store2: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let r = runner_for(store2).recover(&build(false), "run-k").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!((first.runs(), second.runs()), (1, 2), "the finished call is not repeated, the in-flight pure call is");
    assert_eq!(r.tool_calls_count, 2);
    assert_eq!((r.usage.prompt_tokens, r.usage.completion_tokens), (Some(17), Some(8)), "usage carries over the crash");
    assert_eq!(r.messages.iter().filter(|m| m.role == Role::Tool).map(|m| m.text().to_string()).collect::<Vec<_>>(), vec!["one", "two"]);
}

#[tokio::test]
async fn two_recoverers_race_and_exactly_one_wins() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "t", json!({})), text("fin"), text("never")]);
    let build = |hang: bool| agent_with(model.clone(), probe_tool("t", ToolEffect::Idempotent, probe.clone(), hang, "r"));
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    crash_mid_tool(&runner_for(store1.clone()), &build(true), store1, "run-race", &probe).await;
    wait_for_lease_expiry().await;
    let mut tasks = Vec::new();
    for _ in 0..3 {
        let store: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
        let (runner, agent) = (runner_for(store), build(false));
        tasks.push(tokio::spawn(async move { runner.recover(&agent, "run-race").await }));
    }
    let mut wins = 0;
    for t in tasks {
        match t.await.unwrap() {
            Ok(r) => {
                assert_eq!(r.status, RunStatus::Completed);
                wins += 1;
            }
            Err(e) => assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains("being executed by another caller") || m.contains("No checkpoint found") || m.contains("already completed")), "{e}"),
        }
    }
    assert_eq!(wins, 1);
    assert_eq!(probe.runs(), 2, "the tool was re-run once, by the winner");
}

#[tokio::test]
async fn effects_resolved_in_the_journal_let_recover_continue() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let model = ScriptedModel::responses(vec![call("c1", "charge", json!({})), text("thanks")]);
    let (runner, agent, i) = crash_then_recover_to_pause(&dir, model.clone(), probe.clone(), ToolEffect::NonIdempotent).await;
    assert_eq!(i.pending.len(), 1);
    // an operator resolves the effect through the journal API instead of `resume`
    let exec = SqliteExecutionStore::open(db_path(&dir)).await.unwrap();
    let id = ExecutionId::new(DEFAULT_WORKSPACE, "run-c").unwrap();
    let snap = exec.get(&id).await.unwrap().unwrap();
    let lease = exec.claim(&id, "operator", Duration::from_secs(5), &snap.run.definition_digest).await.unwrap().unwrap();
    let effect_id = snap.effects.keys().next().unwrap().clone();
    exec.resolve_effect(&lease, &effect_id, nexura_agents::durable::EffectResolution::Confirmed, "operator", json!("charged #7"), None).await.unwrap();
    exec.release(&lease).await.ok(); // a paused run's lease is already gone
    let r = runner.recover(&agent, "run-c").await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "thanks"));
    assert_eq!(probe.runs(), 1);
    let req = model.requests.lock().last().cloned().unwrap();
    assert!(req.messages.iter().any(|m| m.role == Role::Tool && m.text() == "charged #7"));
}

#[tokio::test]
async fn approved_gated_calls_without_a_journaled_dispatch_run_under_the_recorded_claim() {
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (Arc::new(Probe::default()), Arc::new(Probe::default()));
    let model = ScriptedModel::responses(vec![calls(vec![("c1", "first", json!({})), ("c2", "second", json!({}))]), text("fin")]);
    let build = |hang: bool| {
        Agent::builder("durable")
            .model(model.clone())
            .tool(gated_tool("first", ToolEffect::Idempotent, first.clone(), false, "one"))
            .tool(gated_tool("second", ToolEffect::Pure, second.clone(), hang, "two"))
            .build()
            .unwrap()
    };
    let mk_runner = |store: Arc<dyn CheckpointStore>, approvals: Arc<SqliteCheckpointStore>| Runner::builder().checkpoint_store(store).approval_store(approvals).lease_ttl(TTL).build().unwrap();
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let runner1 = mk_runner(store1.clone(), Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap()));
    let paused = runner1.run_durable(&build(true), "go", DurableConfig::new("run-g", store1.clone()).lease_ttl(TTL)).await.unwrap();
    assert_eq!(paused.status, RunStatus::Paused);
    let i = paused.interruption.unwrap();
    // approve both, then the process dies while the second (pure, unjournaled) gated call runs
    {
        let doomed = build(true);
        let fut = runner1.resume(&doomed, &i, Decisions::approve_all());
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = second.started.notified() => {} }
    }
    assert_eq!((first.runs(), second.runs()), (1, 1));
    wait_for_lease_expiry().await;
    let store2: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let runner2 = mk_runner(store2.clone(), Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap()));
    let agent = build(false);
    let r = runner2.recover(&agent, "run-g").await.unwrap();
    // the approval of the crashed attempt was claimed in the journal: the gated, unjournaled (pure)
    // call that was approved runs again under that approval and nobody is asked a second time
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "fin"));
    assert_eq!((first.runs(), second.runs()), (1, 2), "the sibling that finished is not run again");
}

#[tokio::test]
async fn rejected_calls_are_never_run_by_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (Arc::new(Probe::default()), Arc::new(Probe::default()));
    let model = ScriptedModel::responses(vec![calls(vec![("c1", "first", json!({})), ("c2", "second", json!({}))]), text("fin")]);
    let build = |hang: bool| {
        Agent::builder("durable")
            .model(model.clone())
            .tool(gated_tool("first", ToolEffect::Idempotent, first.clone(), hang, "one"))
            .tool(gated_tool("second", ToolEffect::NonIdempotent, second.clone(), false, "two"))
            .build()
            .unwrap()
    };
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let approvals = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let runner1 = Runner::builder().checkpoint_store(store1.clone()).approval_store(approvals.clone()).lease_ttl(TTL).build().unwrap();
    let paused = runner1.run_durable(&build(true), "go", DurableConfig::new("run-j", store1.clone()).lease_ttl(TTL)).await.unwrap();
    let i = paused.interruption.unwrap();
    let digest = i.pending_digests().unwrap()["c1"].clone();
    {
        let doomed = build(true);
        let fut = runner1.resume(&doomed, &i, Decisions::new().approve("c1", digest).reject("c2", "no"));
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = first.started.notified() => {} }
    }
    wait_for_lease_expiry().await;
    let runner2 = Runner::builder().checkpoint_store(Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap())).lease_ttl(TTL).build().unwrap();
    let r = runner2.recover(&build(false), "run-j").await.unwrap();
    assert_eq!(second.runs(), 0, "a call the human rejected is not executed by recovery");
    // the claim keeps the rejection: nobody is asked about it again, the model is told
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "fin"));
    assert_eq!(first.runs(), 2, "the approved idempotent call that was in flight runs again with its key");
    assert!(r.messages.iter().any(|m| m.role == Role::Tool && m.text().contains("rejected by a human reviewer: no")));
}

#[tokio::test]
async fn handoff_chosen_before_the_crash_is_applied_after_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let probe = Arc::new(Probe::default());
    let a_model = ScriptedModel::responses(vec![calls(vec![("h1", "transfer_to_billing", json!({})), ("t1", "slow", json!({}))])]);
    let b_model = ScriptedModel::responses(vec![text("billing here")]);
    let build = |hang: bool| {
        let billing = Agent::builder("billing").model(b_model.clone()).build().unwrap();
        let triage = Agent::builder("triage").model(a_model.clone()).tool(probe_tool("slow", ToolEffect::Pure, probe.clone(), hang, "slept")).build().unwrap();
        triage.add_handoffs([nexura_agents::Handoff::to(&billing)]).unwrap();
        triage
    };
    let store1: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    crash_mid_tool(&runner_for(store1.clone()), &build(true), store1, "run-h2", &probe).await;
    wait_for_lease_expiry().await;
    let store2: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let r = runner_for(store2).recover(&build(false), "run-h2").await.unwrap();
    assert_eq!((r.status, r.final_output.as_str()), (RunStatus::Completed, "billing here"));
    assert_eq!(r.agent_path, vec!["triage", "billing"]);
    assert_eq!((a_model.request_count(), b_model.request_count()), (1, 1));
}

#[tokio::test]
async fn lease_ttl_is_validated_and_corrupt_checkpoints_are_refused() {
    assert!(Runner::builder().lease_ttl(Duration::ZERO).build().is_err());
    let dir = tempfile::tempdir().unwrap();
    let store: Arc<dyn CheckpointStore> = Arc::new(SqliteCheckpointStore::open(db_path(&dir)).await.unwrap());
    let model = ScriptedModel::responses(vec![text("x")]);
    let agent = Agent::builder("durable").model(model).build().unwrap();
    let e = Runner::new().run_durable(&agent, "go", DurableConfig::new("r", store.clone()).lease_ttl(Duration::ZERO)).await.unwrap_err();
    assert!(matches!(e, NexuraError::Validation(_)));
    let e = Runner::new().run_durable(&agent, "go", DurableConfig::new(" ", store.clone())).await.unwrap_err();
    assert!(matches!(e, NexuraError::Validation(_)));
    let runner = runner_for(store.clone());
    for (payload, needle) in [
        (json!({"schema_version": 9, "interruption": "{}"}), "unsupported schema_version"),
        (json!({"schema_version": 1, "interruption": "not json"}), "interruption does not load"),
        (json!({"schema_version": 1, "interruption": "{}"}), "interruption does not load"),
    ] {
        store.save("bad", "model_next", &payload).await.unwrap();
        let e = runner.recover(&agent, "bad").await.unwrap_err();
        assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains(needle)), "{e}");
    }
    // a store without a journal cannot recover anything
    let plain = Runner::builder().checkpoint_store(Arc::new(InMemoryCheckpointStore::new())).build().unwrap();
    let e = plain.recover(&agent, "bad").await.unwrap_err();
    assert!(matches!(&e, NexuraError::RunRecovery(m) if m.contains("journal-capable")), "{e}");
}
