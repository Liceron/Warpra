//! RunBudget scope integration with durable runs: linkage of reservations to steps, settlement of
//! the reservations a dead owner left open on takeover and at the end of a run, the budget scope
//! recorded in the journal and the fail-closed check on resume / recover.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::*;
use nexura_agents::durable::{ExecutionId, ExecutionStore, SqliteCheckpointStore};
use nexura_agents::run_budget::{frames_of, ReservationState};
use nexura_agents::{Agent, CheckpointStore, Decisions, DurableConfig, InMemoryRunBudget, RunEventType, RunStatus, Runner};
use nexura_core::{FnTool, NexuraError, Tool, ToolEffect, ToolOutput, ToolSpec};
use serde_json::{json, Value};

const TTL: Duration = Duration::from_millis(600);

fn budget_for(run: &str) -> Arc<InMemoryRunBudget> {
    InMemoryRunBudget::new("default", run, None)
}

/// A tool that admits a reservation of 50 tokens through the run's budget (the way a sub-agent
/// would) and, when `leak` is set, never settles it. The first execution hangs when `hang_first`:
/// the test drops the run future there to simulate a crash.
fn spending_tool(effect: ToolEffect, hang_first: bool, runs: Arc<AtomicUsize>) -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new(ToolSpec::new("spend", "spends tokens", json!({"type":"object"})), move |_, ctx| {
            let runs = runs.clone();
            async move {
                let n = runs.fetch_add(1, Ordering::SeqCst);
                let budget = ctx.exec.budget.clone().expect("the run's budget reaches the tool");
                let id = budget.admit("tool-model", 50, "tool.work").await?;
                if hang_first && n == 0 {
                    futures::future::pending::<()>().await;
                }
                // a tool that settles its own reservation, once, when it finishes normally
                if n > 0 || !hang_first {
                    budget.settle(id, "tool-model", None, false).await?;
                }
                Ok(ToolOutput::text("spent"))
            }
        })
        .with_effect(effect),
    )
}

fn leaking_tool() -> Arc<dyn Tool> {
    Arc::new(
        FnTool::new(ToolSpec::new("leak", "admits and forgets", json!({"type":"object"})), move |_, ctx| async move {
            let budget = ctx.exec.budget.clone().expect("budget");
            budget.admit("tool-model", 70, "tool.work").await?;
            Ok(ToolOutput::text("leaked"))
        })
        .with_effect(ToolEffect::NonIdempotent),
    )
}

fn agent(model: Arc<ScriptedModel>, tool: Arc<dyn Tool>) -> Agent {
    Agent::builder("worker").model(model).tool(tool).build().unwrap()
}

async fn store_at(path: &std::path::Path) -> Arc<SqliteCheckpointStore> {
    Arc::new(SqliteCheckpointStore::open(path).await.unwrap())
}

fn runner(store: Arc<dyn CheckpointStore>, budget: Option<Arc<InMemoryRunBudget>>) -> Runner {
    let mut b = Runner::builder().checkpoint_store(store).lease_ttl(TTL);
    if let Some(budget) = budget {
        b = b.run_budget(budget);
    }
    b.build().unwrap()
}

fn custom_events<'a>(r: &'a nexura_agents::RunResult, name: &str) -> Vec<&'a Value> {
    r.events.iter().filter(|e| e.kind == RunEventType::Custom && e.data.get("name").and_then(Value::as_str) == Some(name)).filter_map(|e| e.data.get("data")).collect()
}

#[tokio::test]
async fn a_durable_run_records_its_scope_and_links_every_reservation_to_a_step() {
    let dir = tempfile::tempdir().unwrap();
    let store = store_at(&dir.path().join("b.db")).await;
    let budget = budget_for("order-1");
    let runs = Arc::new(AtomicUsize::new(0));
    let model = ScriptedModel::responses(vec![call("c1", "spend", json!({})), text("done")]);
    let a = agent(model, spending_tool(ToolEffect::NonIdempotent, false, runs));
    let r = runner(store.clone(), Some(budget.clone())).run_durable(&a, "go", DurableConfig::new("order-1", store.clone()).lease_ttl(TTL)).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);

    // the journal remembers the scope the run started under
    let snap = store.execution().get(&ExecutionId::new("default", "order-1").unwrap()).await.unwrap().unwrap();
    assert_eq!(snap.run.state["budget_scope"], json!({"workspace_id": "default", "run_id": "order-1"}));

    // two model calls and one tool reservation, each linked to its step; nothing is left open
    let recs = budget.reservations();
    assert_eq!(recs.len(), 3);
    let mut steps: Vec<(String, bool)> = recs.iter().map(|r| {
        let f = frames_of(&r.metadata);
        assert_eq!(f.len(), 1);
        assert_eq!((f[0].workspace_id.as_str(), f[0].run_id.as_str()), ("default", "order-1"));
        assert_eq!(f[0].fencing_token, Some(1));
        (f[0].step_key.clone(), f[0].tracked)
    }).collect();
    steps.sort();
    assert_eq!(steps, vec![("turn:1/call:c1".to_string(), true), ("turn:1/model".to_string(), false), ("turn:2/model".to_string(), false)]);
    assert!(recs.iter().all(|r| r.state == ReservationState::Committed));
    assert_eq!(budget.reserved_tokens(), 0);
    assert!(custom_events(&r, "budget_reservations_settled").is_empty(), "nothing needed settling");
}

#[tokio::test]
async fn a_takeover_settles_the_reservation_a_crashed_owner_left_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("b.db");
    let store = store_at(&path).await;
    let budget = budget_for("order-2");
    let runs = Arc::new(AtomicUsize::new(0));
    let tool = spending_tool(ToolEffect::Idempotent, true, runs.clone());
    let a = agent(ScriptedModel::responses(vec![call("c1", "spend", json!({}))]), tool.clone());
    let r1 = runner(store.clone(), Some(budget.clone()));
    let started = tokio::time::timeout(Duration::from_millis(400), r1.run_durable(&a, "go", DurableConfig::new("order-2", store.clone()).lease_ttl(TTL))).await;
    assert!(started.is_err(), "the tool hangs: the process 'crashes' here");
    drop(r1);
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    let open_before: Vec<_> = budget.reservations().into_iter().filter(|r| r.state == ReservationState::Active).collect();
    assert_eq!(open_before.len(), 1, "the tool's reservation is open, the model call's was settled");
    assert_eq!(frames_of(&open_before[0].metadata)[0].step_key, "turn:1/call:c1");
    sleep_ms(900).await; // the lease runs out

    // another process takes the run over: the open reservation is settled before any step runs
    let store2 = store_at(&path).await;
    let a2 = agent(ScriptedModel::responses(vec![text("all done")]), tool);
    let recovered = runner(store2.clone(), Some(budget.clone())).recover(&a2, "order-2").await.unwrap();
    assert_eq!(recovered.status, RunStatus::Completed);
    let settled = custom_events(&recovered, "budget_reservations_settled");
    assert_eq!(settled.len(), 1);
    assert_eq!(settled[0]["context"], json!("takeover"));
    assert_eq!(settled[0]["settlements"][0]["action"], json!("settled_unknown"));
    assert_eq!(settled[0]["settlements"][0]["step_key"], json!("turn:1/call:c1"));
    assert_eq!(settled[0]["settlements"][0]["reason"], json!("intent dispatched without an outcome"));
    let old = budget.reservation(&open_before[0].id).unwrap();
    assert_eq!((old.state, old.charged_tokens, old.usage_unknown), (ReservationState::Committed, 50, true), "charged at its estimate, as unknown usage");
    assert_eq!(old.metadata["settled_by"], json!("execution_takeover"));
    assert_eq!(old.metadata["execution_run_id"], json!("order-2"));
    assert_eq!(budget.reserved_tokens(), 0);
    // the idempotent call ran again under the new owner (its own reservation settled normally)
    assert_eq!(runs.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_run_that_ends_settles_what_its_tools_left_open() {
    // durable: the leaked reservation of a finished step ("its settlement was lost") is committed at its estimate
    let dir = tempfile::tempdir().unwrap();
    let store = store_at(&dir.path().join("b.db")).await;
    let budget = budget_for("other-scope");
    let a = agent(ScriptedModel::responses(vec![call("c1", "leak", json!({})), text("done")]), leaking_tool());
    let r = runner(store.clone(), Some(budget.clone())).run_durable(&a, "go", DurableConfig::new("leaky", store.clone()).lease_ttl(TTL)).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let settled = custom_events(&r, "budget_reservations_settled");
    assert_eq!(settled.len(), 1);
    assert_eq!(settled[0]["context"], json!("terminal"));
    assert_eq!(settled[0]["settlements"][0]["reason"], json!("step finished but its settlement was lost"));
    assert_eq!(budget.reserved_tokens(), 0);
    let leaked: Vec<_> = budget.reservations().into_iter().filter(|r| r.estimated_tokens == 70).collect();
    assert_eq!((leaked.len(), leaked[0].state, leaked[0].charged_tokens, leaked[0].usage_unknown), (1, ReservationState::Committed, 70, true));

    // without a checkpoint store the same sweep runs when the run finishes (no journal: settled as unknown)
    let budget = budget_for("plain");
    let a = agent(ScriptedModel::responses(vec![call("c1", "leak", json!({})), text("done")]), leaking_tool());
    let r = Runner::builder().run_budget(budget.clone()).build().unwrap().run(&a, "go").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(budget.reserved_tokens(), 0);
    let leaked: Vec<_> = budget.reservations().into_iter().filter(|r| r.estimated_tokens == 70).collect();
    assert_eq!((leaked[0].state, leaked[0].charged_tokens), (ReservationState::Committed, 70));
    assert_eq!(custom_events(&r, "budget_reservations_settled")[0]["settlements"][0]["reason"], json!("taken at admission right before dispatch (model call or pure step, no intent)"));

    // a failed run settles too
    let budget = budget_for("failing");
    let failing = Agent::builder("failer")
        .model(ScriptedModel::new(vec![Turn::Resp(call("c1", "leak", json!({}))), Turn::Err(NexuraError::Other("model down".into()))]))
        .tool(leaking_tool())
        .build()
        .unwrap();
    let err = Runner::builder().run_budget(budget.clone()).build().unwrap().run(&failing, "go").await;
    assert!(err.is_err());
    assert_eq!(budget.reserved_tokens(), 0, "nothing stays reserved after a failed run");
}

#[tokio::test]
async fn a_run_started_under_a_budget_scope_is_continued_only_under_a_budget() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("b.db");
    let store = store_at(&path).await;
    let budget = budget_for("order-3");
    let runs = Arc::new(AtomicUsize::new(0));
    let tool = spending_tool(ToolEffect::Idempotent, true, runs.clone());
    let a = agent(ScriptedModel::responses(vec![call("c1", "spend", json!({}))]), tool.clone());
    let r1 = runner(store.clone(), Some(budget.clone()));
    let _ = tokio::time::timeout(Duration::from_millis(400), r1.run_durable(&a, "go", DurableConfig::new("order-3", store.clone()).lease_ttl(TTL))).await;
    drop(r1);
    sleep_ms(900).await;

    // no budget: refused before the takeover writes anything
    let store2 = store_at(&path).await;
    let a2 = agent(ScriptedModel::responses(vec![text("done")]), tool.clone());
    let e = runner(store2.clone(), None).recover(&a2, "order-3").await.unwrap_err();
    assert!(matches!(e, NexuraError::BudgetExceeded(ref m) if m.contains("Budget admission refused") && m.contains("'order-3'")), "{e:?}");
    let snap = store2.execution().get(&ExecutionId::new("default", "order-3").unwrap()).await.unwrap().unwrap();
    assert_eq!(snap.run.fencing_token, 1, "the refusal did not take the run over");
    assert_eq!(runs.load(Ordering::SeqCst), 1);

    // another scope: allowed, reported
    let other = InMemoryRunBudget::new("default", "some-other-run", None);
    let a3 = agent(ScriptedModel::responses(vec![text("done")]), tool);
    let r = runner(store2.clone(), Some(other)).recover(&a3, "order-3").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let warned = custom_events(&r, "budget_scope_changed");
    assert_eq!(warned.len(), 1);
    assert_eq!(warned[0]["recorded_scope"], json!({"workspace_id": "default", "run_id": "order-3"}));
    assert_eq!(warned[0]["current_scope"]["run_id"], json!("some-other-run"));
}

#[tokio::test]
async fn resume_also_needs_the_budget_the_run_started_under() {
    let dir = tempfile::tempdir().unwrap();
    let store = store_at(&dir.path().join("b.db")).await;
    let budget = budget_for("approve-me");
    let gated: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("act", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("acted")) }).requiring_approval());
    let a = Agent::builder("approver").model(ScriptedModel::responses(vec![call("c1", "act", json!({})), text("finished")])).tool(gated.clone()).build().unwrap();
    let paused = runner(store.clone(), Some(budget.clone())).run_durable(&a, "go", DurableConfig::new("approve-me", store.clone()).lease_ttl(TTL)).await.unwrap();
    assert_eq!(paused.status, RunStatus::Paused);
    let interruption = paused.interruption.clone().unwrap();

    // a runner without the budget cannot continue the run (and does not consume the approval)
    let a_resumed = Agent::builder("approver").model(ScriptedModel::responses(vec![text("finished")])).tool(gated).build().unwrap();
    let e = runner(store.clone(), None).resume(&a_resumed, &interruption, Decisions::approve_all()).await.unwrap_err();
    assert!(matches!(e, NexuraError::BudgetExceeded(ref m) if m.contains("Budget admission refused")), "{e:?}");
    let done = runner(store.clone(), Some(budget.clone())).resume(&a_resumed, &interruption, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.status, RunStatus::Completed);
    assert_eq!(done.final_output, "finished");
}

#[tokio::test]
async fn a_plain_budget_in_the_run_config_and_a_run_budget_both_admit() {
    let run_budget = budget_for("both");
    let plain = InMemoryRunBudget::new("default", "plain", Some(1));
    let cfg = nexura_agents::RunConfig::default().with_exec(nexura_core::ExecutionContext::new().with_budget(plain.clone()));
    let a = Agent::builder("a").model(ScriptedModel::responses(vec![text("x")])).build().unwrap();
    // the plain budget refuses (1 token allowed): the call is not made and the run budget is not charged
    let e = Runner::builder().run_budget(run_budget.clone()).build().unwrap().run_with(&a, "hello there", cfg).await.unwrap_err();
    assert!(matches!(e, NexuraError::BudgetExceeded(_)), "{e:?}");
    assert_eq!(run_budget.spent_tokens() + run_budget.reserved_tokens(), 0);
    assert!(run_budget.reservations().iter().all(|r| r.state == ReservationState::Released));

    // with room in both, both are charged
    let plain = InMemoryRunBudget::new("default", "plain", None);
    let cfg = nexura_agents::RunConfig::default().with_exec(nexura_core::ExecutionContext::new().with_budget(plain.clone()));
    let a = Agent::builder("a").model(ScriptedModel::responses(vec![text("x")])).build().unwrap();
    let r = Runner::builder().run_budget(run_budget.clone()).build().unwrap().run_with(&a, "hello", cfg).await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert!(plain.spent_tokens() > 0 && run_budget.spent_tokens() > 0);
}
