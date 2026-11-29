mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use common::*;
use futures::StreamExt;
use nexura_agents::{
    output_validator_fn, Agent, AgentBuilder, AgentTool, Decisions, Hooks, RunConfig, RunContext, RunEventType, RunStatus, Runner, ToolUseBehavior,
};
use nexura_core::{Budget, ExecutionContext, FnTool, NexuraError, ReservationId, Role, Tool, ToolOutput, ToolSpec, Usage};
use nexura_macros::tool;
use parking_lot::Mutex;
use serde_json::{json, Value};

fn agent(model: Arc<ScriptedModel>) -> AgentBuilder {
    Agent::builder("x").instructions("sys").model(model)
}

#[tokio::test]
async fn output_validators_chain_rewrite_text_and_retry_with_model_retry() {
    // chain: each validator sees the previous one's return value; a text answer is rewritten
    let up = output_validator_fn(|_, v| async move { Ok(Value::String(v.as_str().unwrap().to_uppercase())) });
    let exclaim = output_validator_fn(|_, v| async move { Ok(Value::String(format!("{}!", v.as_str().unwrap()))) });
    let a = agent(ScriptedModel::responses(vec![text("hello")])).output_validator(up).output_validator(exclaim).build().unwrap();
    let r = Runner::new().run(&a, "hi").await.unwrap();
    assert_eq!(r.final_output, "HELLO!");
    assert_eq!(r.messages.last().unwrap().text(), "HELLO!", "the stored message is rewritten too");

    // ModelRetry within output_retries: exact feedback text and retry event
    let calls_seen = Arc::new(AtomicUsize::new(0));
    let c2 = calls_seen.clone();
    let strict = output_validator_fn(move |_, v| {
        let c2 = c2.clone();
        async move {
            if c2.fetch_add(1, Ordering::SeqCst) == 0 {
                Err(NexuraError::ModelRetry("be more polite".into()))
            } else {
                Ok(v)
            }
        }
    });
    let a = agent(ScriptedModel::responses(vec![text("rude"), text("kind")])).output_validator(strict).build().unwrap();
    let r = Runner::new().run(&a, "hi").await.unwrap();
    assert_eq!(r.final_output, "kind");
    let fb = r.messages.iter().filter(|m| m.role == Role::User).nth(1).unwrap();
    assert_eq!(fb.text(), "Your answer was not accepted: be more polite\nPlease answer again.");
    assert_eq!(r.events_of(RunEventType::Retry)[0].data["reason"], "output_validator");
    assert_eq!(r.turns_count, 2);

    // exhausted retries -> OutputValidation; other errors propagate unchanged
    let always = output_validator_fn(|_, _| async { Err(NexuraError::ModelRetry("never".into())) });
    let a = agent(ScriptedModel::responses(vec![text("a"), text("b")])).output_validator(always).output_retries(1).build().unwrap();
    let e = Runner::new().run(&a, "hi").await.unwrap_err();
    assert!(matches!(&e, NexuraError::OutputValidation(m) if m == "Output validator rejected the answer: never"), "{e}");
    let boom = output_validator_fn(|_, _| async { Err(NexuraError::Other("validator bug".into())) });
    let a = agent(ScriptedModel::responses(vec![text("a")])).output_validator(boom).build().unwrap();
    assert!(matches!(Runner::new().run(&a, "hi").await.unwrap_err(), NexuraError::Other(_)));

    // a validator that rejects a tool-result final output cannot retry
    let reject = output_validator_fn(|_, _| async { Err(NexuraError::ModelRetry("no".into())) });
    let a = agent(ScriptedModel::responses(vec![call("1", "t", json!({}))])).tool(pure_tool("t", "RES")).tool_use_behavior(ToolUseBehavior::StopOnFirstTool).output_validator(reject).build().unwrap();
    let e = Runner::new().run(&a, "hi").await.unwrap_err();
    assert!(e.to_string().contains("Output validator rejected the tool result: no"), "{e}");
}

#[tokio::test]
async fn disabled_and_filtered_tools_are_hidden_and_calling_them_fails_the_whole_batch() {
    let ran = Arc::new(AtomicUsize::new(0));
    let r2 = ran.clone();
    let visible: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("visible", "", json!({"type":"object"})), move |_, _| {
        let r2 = r2.clone();
        async move {
            r2.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("v"))
        }
    }));
    let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let f2 = flag.clone();
    let hidden = AgentTool::from_core(pure_tool("secret", "s")).enabled_if(move |_| f2.load(Ordering::SeqCst));
    let model = ScriptedModel::responses(vec![calls(vec![("a", "visible", json!({})), ("b", "secret", json!({}))])]);
    let a = agent(model.clone()).tool(visible.clone()).agent_tool(hidden.clone()).build().unwrap();
    let e = Runner::new().run(&a, "go").await.unwrap_err();
    assert!(matches!(e, NexuraError::UnknownTool { ref name } if name == "secret"), "{e}");
    assert_eq!(ran.load(Ordering::SeqCst), 0, "nothing runs when any call in the batch is hidden");
    let offered: Vec<String> = model.requests.lock()[0].tools.iter().map(|t| t.name.clone()).collect();
    assert_eq!(offered, vec!["visible"], "the disabled tool is not offered to the model");

    // enabling flips visibility per call
    flag.store(true, Ordering::SeqCst);
    let model = ScriptedModel::responses(vec![call("b", "secret", json!({})), text("ok")]);
    let a = agent(model.clone()).tool(visible.clone()).agent_tool(hidden).build().unwrap();
    Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(model.requests.lock()[0].tools.len(), 2);

    // prepare_tools may drop tools for a call; adding a tool that is not enabled is refused
    let model = ScriptedModel::responses(vec![call("a", "visible", json!({}))]);
    let a = agent(model.clone()).tool(visible.clone()).tool(pure_tool("other", "o")).prepare_tools(|_, tools| tools.into_iter().filter(|t| t.name() != "visible").collect()).build().unwrap();
    assert!(matches!(Runner::new().run(&a, "go").await.unwrap_err(), NexuraError::UnknownTool { .. }));
    assert_eq!(model.requests.lock()[0].tools.iter().map(|t| t.name.clone()).collect::<Vec<_>>(), vec!["other"]);
    let a = agent(ScriptedModel::responses(vec![text("x")])).tool(visible).prepare_tools(|_, mut tools| {
        tools.push(AgentTool::from_core(pure_tool("smuggled", "x")));
        tools
    }).build().unwrap();
    assert!(Runner::new().run(&a, "go").await.unwrap_err().to_string().contains("prepare_tools failed"));
}

struct RecordingBudget {
    log: Mutex<Vec<String>>,
    refuse: bool,
}

#[async_trait::async_trait]
impl Budget for RecordingBudget {
    async fn admit(&self, model_id: &str, estimated: u64, operation: &str) -> nexura_core::Result<ReservationId> {
        self.log.lock().push(format!("admit:{model_id}:{operation}:{}", estimated > 0));
        if self.refuse {
            return Err(NexuraError::BudgetExceeded("over cap".into()));
        }
        Ok(ReservationId("r1".into()))
    }
    async fn settle(&self, reservation: ReservationId, model_id: &str, usage: Option<&Usage>, failed: bool) -> nexura_core::Result<()> {
        self.log.lock().push(format!("settle:{}:{model_id}:{}:{failed}", reservation.0, usage.and_then(|u| u.total_tokens).map(|t| t.to_string()).unwrap_or("none".into())));
        Ok(())
    }
}

#[tokio::test]
async fn budget_admits_before_and_settles_after_each_model_call() {
    let budget = Arc::new(RecordingBudget { log: Default::default(), refuse: false });
    let exec = ExecutionContext::new().with_budget(budget.clone());
    let a = agent(ScriptedModel::responses(vec![text_usage("ok", 3, 4)])).build().unwrap();
    Runner::new().run_with(&a, "hi", RunConfig::default().with_exec(exec.clone())).await.unwrap();
    assert_eq!(*budget.log.lock(), vec!["admit:scripted:test:agent.model:true", "settle:r1:scripted:test:7:false"]);

    // a failing provider call is settled as failed
    let budget = Arc::new(RecordingBudget { log: Default::default(), refuse: false });
    let exec = ExecutionContext::new().with_budget(budget.clone());
    let a = agent(ScriptedModel::new(vec![Turn::Err(NexuraError::Other("provider down".into()))])).build().unwrap();
    assert!(Runner::new().run_with(&a, "hi", RunConfig::default().with_exec(exec)).await.is_err());
    assert_eq!(budget.log.lock()[1], "settle:r1:scripted:test:none:true");

    // a refused admission stops the run before the model is called
    let budget = Arc::new(RecordingBudget { log: Default::default(), refuse: true });
    let exec = ExecutionContext::new().with_budget(budget);
    let model = ScriptedModel::responses(vec![text("never")]);
    let a = agent(model.clone()).build().unwrap();
    let e = Runner::new().run_with(&a, "hi", RunConfig::default().with_exec(exec)).await.unwrap_err();
    assert!(matches!(e, NexuraError::BudgetExceeded(_)));
    assert_eq!(model.request_count(), 0);
}

#[tokio::test]
async fn on_handoff_callback_runs_once_with_the_reason() {
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let s2 = seen.clone();
    let b = Agent::builder("b").model(ScriptedModel::responses(vec![text("ok")])).build().unwrap();
    let h = nexura_agents::Handoff::to(&b).on_handoff(move |ctx: RunContext, input: Value| {
        let s2 = s2.clone();
        async move {
            s2.lock().push(json!({"input": input, "agent": ctx.agent_name, "tool": ctx.tool_name}));
            Ok(())
        }
    });
    let a = agent(ScriptedModel::responses(vec![call("h", "transfer_to_b", json!({"reason": "billing question"}))])).handoff(h).build().unwrap();
    Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(*seen.lock(), vec![json!({"input": "billing question", "agent": "x", "tool": "transfer_to_b"})]);

    // a failing callback becomes a tool execution error
    let h = nexura_agents::Handoff::to(&b).on_handoff(|_, _| async { Err(NexuraError::Other("callback broke".into())) });
    let a = agent(ScriptedModel::responses(vec![call("h", "transfer_to_b", json!({}))])).handoff(h).build().unwrap();
    assert!(matches!(Runner::new().run(&a, "go").await.unwrap_err(), NexuraError::ToolExecution { .. }));
}

#[tokio::test]
async fn resume_streamed_yields_events_ending_in_run_completed() {
    let gated: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("act", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("acted")) }).requiring_approval());
    let a = agent(ScriptedModel::responses(vec![call("1", "act", json!({})), text("finished")])).tool(gated).build().unwrap();
    let runner = Runner::new();
    let paused = runner.run(&a, "go").await.unwrap();
    assert_eq!(paused.status, RunStatus::Paused);
    let i = paused.interruption.unwrap();
    let events: Vec<_> = runner.resume_streamed(&a, &i, Decisions::approve_all(), RunConfig::default()).map(|e| e.unwrap()).collect().await;
    let ks = event_kinds(&events);
    assert_eq!(ks, vec![
        RunEventType::ToolStarted, RunEventType::ToolCompleted, RunEventType::ModelStarted, RunEventType::ModelCompleted, RunEventType::FinalOutput, RunEventType::RunCompleted
    ]);
    // a refused resume surfaces as an Err item
    let mut s = runner.resume_streamed(&a, &i, Decisions::new(), RunConfig::default());
    assert!(matches!(s.next().await, Some(Err(NexuraError::ApprovalDecision(_)))));
}

#[tokio::test]
async fn agent_level_hooks_run_after_runner_hooks_and_only_for_the_active_agent() {
    struct Tag(&'static str, Arc<Mutex<Vec<String>>>);
    #[async_trait::async_trait]
    impl Hooks for Tag {
        async fn on_agent_start(&self, _c: &RunContext, agent: &Agent) -> nexura_core::Result<()> {
            self.1.lock().push(format!("{}:start:{}", self.0, agent.name()));
            Ok(())
        }
        async fn on_agent_end(&self, _c: &RunContext, agent: &Agent, output: Option<&Value>) -> nexura_core::Result<()> {
            self.1.lock().push(format!("{}:end:{}:{}", self.0, agent.name(), output.is_some()));
            Ok(())
        }
        async fn on_handoff(&self, _c: &RunContext, s: &Agent, t: &Agent) -> nexura_core::Result<()> {
            self.1.lock().push(format!("{}:handoff:{}->{}", self.0, s.name(), t.name()));
            Ok(())
        }
    }
    let log = Arc::new(Mutex::new(Vec::new()));
    let b = Agent::builder("b").model(ScriptedModel::responses(vec![text("done")])).hooks(Arc::new(Tag("B", log.clone()))).build().unwrap();
    let a = Agent::builder("a")
        .model(ScriptedModel::responses(vec![call("h", "transfer_to_b", json!({}))]))
        .hooks(Arc::new(Tag("A", log.clone())))
        .handoff_to(&b)
        .build()
        .unwrap();
    let runner = Runner::builder().hooks(Arc::new(Tag("R", log.clone()))).build().unwrap();
    runner.run(&a, "go").await.unwrap();
    assert_eq!(
        *log.lock(),
        vec![
            "R:start:a", "A:start:a", // runner hooks first, then the active agent's
            "A:end:a:false", "R:end:a:false", // end hooks run in reverse order, output is None on handoff
            "R:handoff:a->b", "B:handoff:a->b", "R:start:b", "B:start:b", // after the switch the new agent's hooks apply
            "B:end:b:true", "R:end:b:true",
        ]
    );
}

#[tool(effect = "pure")]
/// Look up an order.
///
/// # Arguments
/// * `order_id` - The order identifier.
/// * `verbose` - Include history.
async fn lookup_order(order_id: String, verbose: Option<bool>) -> nexura_core::Result<Value> {
    Ok(json!({"order_id": order_id, "verbose": verbose}))
}

#[tokio::test]
async fn optional_tool_parameters_accept_explicit_null_from_the_model() {
    let model = ScriptedModel::responses(vec![call("1", "lookup_order", json!({"order_id": "A", "verbose": null})), call("2", "lookup_order", json!({"order_id": "B", "verbose": null})), text("ok")]);
    let a = agent(model).tool(Arc::new(lookup_order())).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(r.final_output, "ok");
    assert!(r.events_of(RunEventType::Retry).is_empty(), "null for an optional parameter is not an invalid call");
    assert_eq!(r.tool_calls_count, 2);
    // a required parameter set to null is still invalid
    let model = ScriptedModel::responses(vec![call("1", "lookup_order", json!({"order_id": null})), text("ok")]);
    let a = agent(model).tool(Arc::new(lookup_order())).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    assert!(r.messages.iter().any(|m| m.text().starts_with("Invalid arguments for 'lookup_order'")));
}
