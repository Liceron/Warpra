mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::*;
use futures::StreamExt;
use nexura_agents::{
    guardrail_sync, Agent, GuardrailResult, Handoff, Hooks, ModelSettings, OnTimeout, RunConfig, RunContext, RunEventType, RunStatus, Runner, ToolRetry,
    ToolUseBehavior, UnknownToolPolicy, UsageLimits, AgentTool, AgentBuilder,
};
use nexura_core::{ExecutionContext, FnTool, Message, NexuraError, Role, Tool, ToolEffect, ToolOutput, ToolSpec, Usage};
use serde_json::{json, Value};
use RunEventType::*;

fn agent(model: Arc<ScriptedModel>) -> AgentBuilder {
    Agent::builder("helper").instructions("Be brief.").model(model)
}

#[tokio::test]
async fn canonical_event_order_for_one_tool_turn() {
    let model = ScriptedModel::responses(vec![call("c1", "lookup", json!({"x": 1})), text("done")]);
    let a = agent(model).tool(pure_tool("lookup", "42")).build().unwrap();
    let r = Runner::new().run(&a, "hi").await.unwrap();
    assert_eq!(
        kinds(&r),
        vec![RunStarted, AgentStarted, ModelStarted, ModelCompleted, ToolStarted, ToolCompleted, ModelStarted, ModelCompleted, FinalOutput, RunCompleted]
    );
    assert_eq!(r.events.iter().filter(|e| e.is_terminal()).count(), 1);
    let roles: Vec<Role> = r.messages.iter().map(|m| m.role).collect();
    assert_eq!(roles, vec![Role::System, Role::User, Role::Assistant, Role::Tool, Role::Assistant]);
    assert_eq!((r.turns_count, r.tool_calls_count), (2, 1));
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(r.final_output, "done");
    // payload keys
    let started = &r.events[0].data;
    for k in ["session_id", "agent_name", "max_turns", "max_tool_calls", "tags", "timeout", "prompt"] {
        assert!(started.contains_key(k), "run_started misses {k}");
    }
    let ts = &r.events_of(ToolStarted)[0].data;
    assert_eq!((ts["tool_call_id"].as_str(), ts["tool_name"].as_str()), (Some("c1"), Some("lookup")));
    assert_eq!(ts["arguments"], json!({"x": 1}));
    assert_eq!(r.events_of(ToolCompleted)[0].data["result"], "42");
    let mc = &r.events_of(ModelCompleted)[0].data;
    assert_eq!((mc["turn"].as_u64(), mc["has_tool_calls"].as_bool(), mc["from_hook"].as_bool()), (Some(1), Some(true), Some(false)));
    let done = &r.events_of(RunCompleted)[0].data;
    for k in ["output", "output_value", "turns", "tool_calls_count", "usage", "messages", "last_agent", "agent_path", "state", "usage_by_agent", "usage_by_model", "tags"] {
        assert!(done.contains_key(k), "run_completed misses {k}");
    }
}

#[tokio::test]
async fn usage_accumulates_without_fabricated_zeros() {
    // Turn 1 reports nothing, turn 2 reports a prompt count only.
    let mut partial = text("ok");
    partial.usage = Some(Usage { prompt_tokens: Some(7), ..Default::default() });
    let a = agent(ScriptedModel::responses(vec![call("c", "lookup", json!({})), partial])).tool(pure_tool("lookup", "r")).build().unwrap();
    let r = Runner::new().run(&a, "hi").await.unwrap();
    assert_eq!(r.usage.prompt_tokens, Some(7));
    assert_eq!(r.usage.completion_tokens, None);
    assert_eq!(r.usage.total_tokens, None);
    assert!(!r.usage.is_complete);
    assert!(!r.usage_by_agent["helper"].is_complete);
    assert!(r.usage_by_model.contains_key("scripted:test"));

    // Fully reported usage adds up and stays complete.
    let a = agent(ScriptedModel::responses(vec![with_usage(call("c", "lookup", json!({})), 10, 5), text_usage("ok", 20, 3)]))
        .tool(pure_tool("lookup", "r"))
        .build()
        .unwrap();
    let r = Runner::new().run(&a, "hi").await.unwrap();
    assert_eq!((r.usage.prompt_tokens, r.usage.completion_tokens, r.usage.total_tokens), (Some(30), Some(8), Some(38)));
    assert!(r.usage.is_complete);
    assert_eq!(r.usage_by_model["scripted:test"].total_tokens, Some(38));
}

#[tokio::test]
async fn usage_limits_fail_closed_and_count_requests() {
    let a = agent(ScriptedModel::responses(vec![call("c", "lookup", json!({})), text("ok")])).tool(pure_tool("lookup", "r")).build().unwrap();
    let runner = Runner::builder().usage_limits(UsageLimits { request_limit: Some(1), allow_unknown_usage: true, ..Default::default() }).build().unwrap();
    let e = runner.run(&a, "hi").await.unwrap_err();
    assert!(matches!(e, NexuraError::UsageLimitExceeded(_)), "{e}");

    let a = agent(ScriptedModel::responses(vec![text("ok")])).build().unwrap();
    let runner = Runner::builder().usage_limits(UsageLimits { total_tokens_limit: Some(100), ..Default::default() }).build().unwrap();
    let e = runner.run(&a, "hi").await.unwrap_err();
    assert!(e.to_string().contains("usage not reported"), "{e}");
}

#[tokio::test]
async fn parallel_tools_run_concurrently_commit_in_call_order_and_forward_events_live() {
    let order = Arc::new(parking_lot::Mutex::new(Vec::<String>::new()));
    struct Slow {
        name: &'static str,
        ms: u64,
        order: Arc<parking_lot::Mutex<Vec<String>>>,
    }
    #[async_trait::async_trait]
    impl nexura_agents::RunTool for Slow {
        fn spec(&self) -> ToolSpec {
            ToolSpec::new(self.name, "slow", json!({"type":"object"}))
        }
        fn effect(&self) -> ToolEffect {
            ToolEffect::Pure
        }
        async fn call(&self, _a: Value, ctx: &RunContext) -> nexura_core::Result<ToolOutput> {
            ctx.emit("progress", json!({"tool": self.name}))?;
            sleep_ms(self.ms).await;
            self.order.lock().push(self.name.to_string());
            ctx.state_set(self.name, json!(true));
            Ok(ToolOutput::text(format!("{} done", self.name)))
        }
    }
    let model = ScriptedModel::responses(vec![calls(vec![("a", "slow_a", json!({})), ("b", "slow_b", json!({}))]), text("both")]);
    let a = agent(model)
        .run_tool(Arc::new(Slow { name: "slow_a", ms: 150, order: order.clone() }))
        .run_tool(Arc::new(Slow { name: "slow_b", ms: 10, order: order.clone() }))
        .parallel_tool_calls(true)
        .build()
        .unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    // b (10ms) finishing before a (150ms) proves the calls overlapped; sequential runs finish a first.
    assert_eq!(*order.lock(), vec!["slow_b", "slow_a"], "b finished first in wall-clock time");
    // ... but events and messages are committed in call order.
    let completed: Vec<&str> = r.events_of(ToolCompleted).iter().map(|e| e.data["tool_call_id"].as_str().unwrap()).collect();
    assert_eq!(completed, vec!["a", "b"]);
    let tool_msgs: Vec<&str> = r.messages.iter().filter(|m| m.role == Role::Tool).map(|m| m.tool_call_id.as_deref().unwrap()).collect();
    assert_eq!(tool_msgs, vec!["a", "b"]);
    // Both tool_started events precede any tool_completed (batched), custom events arrive in between.
    let ks = kinds(&r);
    let first_completed = ks.iter().position(|k| *k == ToolCompleted).unwrap();
    assert_eq!(ks.iter().take(first_completed).filter(|k| **k == ToolStarted).count(), 2);
    assert_eq!(ks.iter().take(first_completed).filter(|k| **k == Custom).count(), 2, "custom events forwarded live, before completion");
    assert_eq!(r.state["slow_a"], true);
    assert_eq!(r.state["slow_b"], true);
}

#[tokio::test]
async fn sequential_tools_interleave_started_and_completed() {
    let model = ScriptedModel::responses(vec![calls(vec![("a", "t1", json!({})), ("b", "t2", json!({}))]), text("ok")]);
    let a = agent(model).tool(pure_tool("t1", "1")).tool(pure_tool("t2", "2")).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    let tool_events: Vec<RunEventType> = kinds(&r).into_iter().filter(|k| matches!(k, ToolStarted | ToolCompleted)).collect();
    assert_eq!(tool_events, vec![ToolStarted, ToolCompleted, ToolStarted, ToolCompleted]);
}

#[tokio::test]
async fn failing_sibling_is_recorded_after_finished_sibling() {
    let boom: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("boom", "", json!({"type":"object"})), |_, _| async {
        Err(NexuraError::Other("exploded".into()))
    }));
    let model = ScriptedModel::responses(vec![calls(vec![("a", "ok_tool", json!({})), ("b", "boom", json!({}))])]);
    let a = agent(model).tool(pure_tool("ok_tool", "fine")).tool(boom).parallel_tool_calls(true).build().unwrap();
    let mut events = Vec::new();
    let mut stream = Runner::new().run_streamed(&a, "go");
    let mut err = None;
    while let Some(item) = stream.next().await {
        match item {
            Ok(e) => events.push(e),
            Err(e) => err = Some(e),
        }
    }
    let ks = event_kinds(&events);
    assert!(ks.contains(&ToolCompleted), "finished sibling is reported");
    assert_eq!(*ks.last().unwrap(), RunFailed);
    assert!(matches!(err, Some(NexuraError::ToolExecution { .. })));
    assert_eq!(events.last().unwrap().data["error_type"], "ToolExecutionError");
}

#[tokio::test]
async fn unknown_tool_fails_whole_batch_before_anything_runs() {
    let ran = Arc::new(AtomicUsize::new(0));
    let r2 = ran.clone();
    let t: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("real", "", json!({"type":"object"})), move |_, _| {
        let r2 = r2.clone();
        async move {
            r2.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("x"))
        }
    }));
    let model = ScriptedModel::responses(vec![calls(vec![("a", "real", json!({})), ("b", "ghost", json!({}))])]);
    let a = agent(model).tool(t).build().unwrap();
    let e = Runner::new().run(&a, "go").await.unwrap_err();
    assert!(matches!(e, NexuraError::UnknownTool { ref name } if name == "ghost"), "{e}");
    assert_eq!(ran.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn unknown_tool_can_be_fed_back_to_the_model() {
    let model = ScriptedModel::responses(vec![call("a", "ghost", json!({})), text("recovered")]);
    let a = agent(model).tool(pure_tool("real", "x")).build().unwrap();
    let runner = Runner::builder().unknown_tools(UnknownToolPolicy::TellModel).build().unwrap();
    let r = runner.run(&a, "go").await.unwrap();
    assert_eq!(r.final_output, "recovered");
    let tool_msg = r.messages.iter().find(|m| m.role == Role::Tool).unwrap();
    assert!(tool_msg.text().starts_with("Unknown tool 'ghost'. Available tools: real"));
    assert!(tool_msg.is_error);
    assert_eq!(r.events_of(Retry)[0].data["reason"], "unknown_tool");
}

#[tokio::test]
async fn invalid_arguments_are_fed_back_then_fail_after_max_retries() {
    let t: Arc<dyn Tool> = Arc::new(
        FnTool::new(
            ToolSpec::new("add", "", json!({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})),
            |_, _| async { Ok(ToolOutput::text("3")) },
        )
        .with_effect(ToolEffect::Pure),
    );
    let model = ScriptedModel::responses(vec![call("1", "add", json!({"a": "x"})), call("2", "add", json!({"a": 1})), text("fixed")]);
    let a = agent(model.clone()).tool(t.clone()).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(r.final_output, "fixed");
    let first_tool = r.messages.iter().find(|m| m.role == Role::Tool).unwrap();
    assert_eq!(first_tool.text(), "Invalid arguments for 'add': $.a: expected integer, got string");
    assert_eq!(r.events_of(Retry)[0].data["reason"], "invalid_arguments");
    assert_eq!(r.tool_calls_count, 2);

    // max_retries = 1 by default: a second invalid call is fatal.
    let model = ScriptedModel::responses(vec![call("1", "add", json!({})), call("2", "add", json!({}))]);
    let a = agent(model).tool(t).build().unwrap();
    let e = Runner::new().run(&a, "go").await.unwrap_err();
    assert!(matches!(e, NexuraError::ToolValidation { .. }), "{e}");
}

#[tokio::test]
async fn model_retry_is_fed_back_and_bounded() {
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    let t: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("flaky", "", json!({"type":"object"})), move |_, _| {
        let n2 = n2.clone();
        async move {
            if n2.fetch_add(1, Ordering::SeqCst) == 0 {
                Err(NexuraError::ModelRetry("use a smaller number".into()))
            } else {
                Ok(ToolOutput::text("fine"))
            }
        }
    }));
    let model = ScriptedModel::responses(vec![call("1", "flaky", json!({})), call("2", "flaky", json!({})), text("ok")]);
    let a = agent(model).tool(t).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    let msg = r.messages.iter().find(|m| m.role == Role::Tool).unwrap();
    assert_eq!(msg.text(), "Retry requested by tool 'flaky': use a smaller number");
    assert_eq!(r.events_of(Retry)[0].data["reason"], "model_retry");
}

#[tokio::test]
async fn tool_timeout_tell_model_and_fail() {
    let slow: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("slow", "", json!({"type":"object"})), |_, _| async {
        sleep_ms(500).await;
        Ok(ToolOutput::text("late"))
    }));
    let model = ScriptedModel::responses(vec![call("1", "slow", json!({})), text("moved on")]);
    let a = agent(model).agent_tool(AgentTool::from_core(slow.clone()).timeout(Duration::from_millis(30))).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(r.final_output, "moved on");
    let msg = r.messages.iter().find(|m| m.role == Role::Tool).unwrap();
    assert_eq!(msg.text(), "Tool call timed out: 'slow' did not finish within 0.03s.");
    assert_eq!(r.events_of(Retry)[0].data["reason"], "tool_timeout");

    let model = ScriptedModel::responses(vec![call("1", "slow", json!({}))]);
    let a = agent(model).agent_tool(AgentTool::from_core(slow).timeout(Duration::from_millis(30)).on_timeout(OnTimeout::Fail)).build().unwrap();
    assert!(matches!(Runner::new().run(&a, "go").await.unwrap_err(), NexuraError::ToolExecution { .. }));
}

#[tokio::test]
async fn tool_retry_policy_retries_transient_errors_only_for_pure_tools() {
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    let flaky = FnTool::new(ToolSpec::new("net", "", json!({"type":"object"})), move |_, _| {
        let n2 = n2.clone();
        async move {
            if n2.fetch_add(1, Ordering::SeqCst) < 2 {
                Err(NexuraError::Http("connection reset".into()))
            } else {
                Ok(ToolOutput::text("ok"))
            }
        }
    })
    .with_effect(ToolEffect::Idempotent);
    let retry = ToolRetry { initial_delay: Duration::from_millis(1), max_delay: Duration::from_millis(2), ..Default::default() };
    let model = ScriptedModel::responses(vec![call("1", "net", json!({})), text("done")]);
    let a = agent(model).agent_tool(AgentTool::from_core(Arc::new(flaky)).retry(retry.clone())).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(r.final_output, "done");
    assert_eq!(n.load(Ordering::SeqCst), 3);

    // A side-effecting tool can never be configured with automatic retry.
    let effectful: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("pay", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("")) }));
    let err = agent(ScriptedModel::responses(vec![])).agent_tool(AgentTool::from_core(effectful).retry(retry)).build().expect_err("must fail");
    assert!(err.to_string().contains("retry and cache require"), "{err}");

    // Non-transient errors are not retried.
    let n3 = Arc::new(AtomicUsize::new(0));
    let n4 = n3.clone();
    let broken = FnTool::new(ToolSpec::new("bad", "", json!({"type":"object"})), move |_, _| {
        let n4 = n4.clone();
        async move {
            n4.fetch_add(1, Ordering::SeqCst);
            Err(NexuraError::Other("logic bug".into()))
        }
    })
    .with_effect(ToolEffect::Pure);
    let a = agent(ScriptedModel::responses(vec![call("1", "bad", json!({}))]))
        .agent_tool(AgentTool::from_core(Arc::new(broken)).retry(ToolRetry::default()))
        .build()
        .unwrap();
    assert!(Runner::new().run(&a, "go").await.is_err());
    assert_eq!(n3.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn cache_hits_within_a_run() {
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    let t = FnTool::new(ToolSpec::new("price", "", json!({"type":"object","properties":{"sku":{"type":"string"}}})), move |_, _| {
        let n2 = n2.clone();
        async move {
            n2.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("9.99"))
        }
    })
    .with_effect(ToolEffect::Pure);
    let model = ScriptedModel::responses(vec![call("1", "price", json!({"sku": "a"})), call("2", "price", json!({"sku": "a"})), call("3", "price", json!({"sku": "b"})), text("ok")]);
    let a = agent(model).agent_tool(AgentTool::from_core(Arc::new(t)).cache()).build().unwrap();
    Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(n.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn max_turns_and_max_tool_calls() {
    let model = ScriptedModel::endless(|n| call(&format!("c{n}"), "lookup", json!({})));
    let a = agent(model.clone()).tool(pure_tool("lookup", "r")).max_turns(3).max_tool_calls(100).build().unwrap();
    let e = Runner::new().run(&a, "go").await.unwrap_err();
    assert!(matches!(e, NexuraError::MaxTurnsExceeded(3)), "{e}");
    assert_eq!(model.request_count(), 3);

    let model = ScriptedModel::endless(|n| call(&format!("c{n}"), "lookup", json!({})));
    let a = agent(model).tool(pure_tool("lookup", "r")).max_tool_calls(5).max_turns(50).build().unwrap();
    let mut stream = Runner::new().run_streamed(&a, "go");
    let mut completed = 0;
    let mut err = None;
    while let Some(i) = stream.next().await {
        match i {
            Ok(e) if e.kind == ToolCompleted => completed += 1,
            Ok(_) => {}
            Err(e) => err = Some(e),
        }
    }
    assert_eq!(completed, 5, "exactly five calls execute");
    assert!(matches!(err, Some(NexuraError::MaxToolCallsExceeded(6))), "{err:?}");
}

#[tokio::test]
async fn structured_output_retry_with_exact_feedback() {
    let schema = json!({"type":"object","required":["answer"],"properties":{"answer":{"type":"integer"}},"additionalProperties":false});
    let model = ScriptedModel::responses(vec![text("sorry, forty-two"), text("```json\n{\"answer\": \"42\"}\n```"), text("{\"answer\": 42}")]);
    let a = agent(model.clone()).output_schema(schema.clone()).output_retries(2).build().unwrap();
    let r = Runner::new().run(&a, "q").await.unwrap();
    assert_eq!(r.output, json!({"answer": 42}));
    assert_eq!(r.turns_count, 3);
    let feedback: Vec<&str> = r.messages.iter().filter(|m| m.role == Role::User).skip(1).map(Message::text).collect();
    assert_eq!(feedback[0], "Your response did not match the required JSON schema: the reply is not valid JSON (expected value at line 1 column 1)\nRespond again with only the JSON object.");
    assert_eq!(feedback[1], "Your response did not match the required JSON schema: $.answer: expected integer, got string\nRespond again with only the JSON object.");
    assert_eq!(r.events_of(Retry).len(), 2);
    assert_eq!(r.events_of(Retry)[0].data["reason"], "output_validation");
    // The schema is in the prompt for a model without native structured output.
    let sys = model.requests.lock()[0].messages[0].text().to_string();
    assert!(sys.contains("Respond with only a JSON object (no prose, no code fences) matching this JSON schema:\n{\"type\": \"object\""), "{sys}");
    assert!(model.requests.lock()[0].schema.is_none());

    // Retries exhausted: OutputValidation with attempts = retries + 1.
    let a = agent(ScriptedModel::responses(vec![text("nope"), text("still nope")])).output_schema(schema).output_retries(1).build().unwrap();
    let e = Runner::new().run(&a, "q").await.unwrap_err();
    assert!(matches!(&e, NexuraError::OutputValidation(m) if m.starts_with("Output failed validation after 2 attempt(s):")), "{e}");
}

#[tokio::test]
async fn native_schema_only_for_capable_models_without_tools() {
    let schema = json!({"type":"object","properties":{"a":{"type":"string"}}});
    let model = ScriptedModel::native_schema(vec![text("{\"a\":\"x\"}")]);
    let a = agent(model.clone()).output_schema(schema.clone()).build().unwrap();
    Runner::new().run(&a, "q").await.unwrap();
    assert_eq!(model.requests.lock()[0].schema, Some(schema.clone()));
    assert!(model.requests.lock()[0].messages[0].text().contains("conforms to the required output schema"));
    // with tools the schema goes into the prompt only
    let model = ScriptedModel::native_schema(vec![text("{\"a\":\"x\"}")]);
    let a = agent(model.clone()).output_schema(schema).tool(pure_tool("t", "x")).build().unwrap();
    Runner::new().run(&a, "q").await.unwrap();
    assert!(model.requests.lock()[0].schema.is_none());
}

#[tokio::test]
async fn typed_output_helper() {
    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct Weather {
        city: String,
        temp: i64,
    }
    let schema = json!({"type":"object","required":["city","temp"],"properties":{"city":{"type":"string"},"temp":{"type":"integer"}}});
    let a = agent(ScriptedModel::responses(vec![text("{\"city\":\"Pune\",\"temp\":31}")])).output::<Weather>(schema).build().unwrap();
    let r = Runner::new().run(&a, "weather?").await.unwrap();
    assert_eq!(r.output_as::<Weather>().unwrap(), Weather { city: "Pune".into(), temp: 31 });
}

#[tokio::test]
async fn invalid_output_schema_rejected_at_build() {
    let e = agent(ScriptedModel::responses(vec![])).output_schema(json!({"type":"object","oneOf":[]})).build().err().unwrap();
    assert!(e.to_string().contains("Invalid output_type JSON schema"), "{e}");
}

#[tokio::test]
async fn handoff_switches_agent_and_tracks_path() {
    let billing_model = ScriptedModel::responses(vec![text_usage("Refund processed.", 5, 5)]);
    let billing = Agent::builder("Billing Agent").description("Handles money.").instructions("You do billing.").model(billing_model.clone()).build().unwrap();
    let triage_model = ScriptedModel::responses(vec![with_usage(call("h1", "transfer_to_billing_agent", json!({"reason": "refund"})), 10, 2)]);
    let triage = Agent::builder("Triage").instructions("Route.").model(triage_model.clone()).handoff_to(&billing).build().unwrap();
    let r = Runner::new().run(&triage, "I want a refund").await.unwrap();
    assert_eq!(r.final_output, "Refund processed.");
    assert_eq!(r.agent_path, vec!["Triage", "Billing Agent"]);
    assert_eq!(r.last_agent.as_ref().unwrap().name(), "Billing Agent");
    let h = &r.events_of(Handoff)[0].data;
    assert_eq!((h["from"].as_str(), h["to"].as_str(), h["reason"].as_str(), h["tool_call_id"].as_str()), (Some("Triage"), Some("Billing Agent"), Some("refund"), Some("h1")));
    assert_eq!(h["path"], json!(["Triage", "Billing Agent"]));
    let ks = kinds(&r);
    let hi = ks.iter().position(|k| *k == Handoff).unwrap();
    assert_eq!(ks[hi + 1], AgentStarted);
    // target's system prompt took over; the handoff tool is offered with the right spec
    let req = &billing_model.requests.lock()[0];
    assert_eq!(req.messages[0].text(), "You do billing.");
    assert!(req.messages.iter().any(|m| m.role == Role::Tool && m.text() == "Transferred to Billing Agent."));
    let spec = &triage_model.requests.lock()[0].tools[0];
    assert_eq!(spec.name, "transfer_to_billing_agent");
    assert_eq!(spec.description, "Transfer the conversation to Billing Agent: Handles money.");
    // usage summed once and split per agent; tool call count excludes handoffs
    assert_eq!(r.usage.total_tokens, Some(22));
    assert_eq!(r.usage_by_agent["Triage"].total_tokens, Some(12));
    assert_eq!(r.usage_by_agent["Billing Agent"].total_tokens, Some(10));
    assert_eq!(r.tool_calls_count, 0);
    assert_eq!(r.turns_count, 2);
}

#[tokio::test]
async fn first_handoff_wins_and_other_tools_still_run_with_source_agent() {
    let b = Agent::builder("b").model(ScriptedModel::responses(vec![text("from b")])).build().unwrap();
    let c = Agent::builder("c").model(ScriptedModel::responses(vec![text("from c")])).build().unwrap();
    let model = ScriptedModel::responses(vec![calls(vec![("t", "lookup", json!({})), ("h1", "transfer_to_b", json!({})), ("h2", "transfer_to_c", json!({}))])]);
    let a = agent(model).tool(pure_tool("lookup", "r")).handoff_to(&b).handoff_to(&c).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(r.final_output, "from b");
    assert!(r.messages.iter().any(|m| m.text() == "Ignored: only one handoff per turn; already transferring to b."));
    assert_eq!(r.tool_calls_count, 1);
}

#[tokio::test]
async fn max_handoffs_ping_pong_and_name_collisions() {
    let a_model = ScriptedModel::endless(|n| call(&format!("a{n}"), "transfer_to_b", json!({})));
    let b_model = ScriptedModel::endless(|n| call(&format!("b{n}"), "transfer_to_a", json!({})));
    let a = Agent::builder("a").model(a_model).max_handoffs(3).max_turns(50).build().unwrap();
    let b = Agent::builder("b").model(b_model).build().unwrap();
    a.add_handoffs([Handoff::to(&b)]).unwrap();
    b.add_handoffs([Handoff::to(&a)]).unwrap();
    let e = Runner::new().run(&a, "go").await.unwrap_err();
    assert!(matches!(e, NexuraError::MaxHandoffsExceeded(4)), "{e}");

    // collisions are rejected atomically
    let dup = Agent::builder("b").model(ScriptedModel::responses(vec![])).build().unwrap();
    assert!(a.add_handoffs([Handoff::to(&dup)]).is_err());
    assert!(a.add_handoffs([Handoff::to(&b)]).is_err());
    assert_eq!(a.handoffs().len(), 1);
}

#[tokio::test]
async fn handoff_input_filter_cannot_break_tool_pairing() {
    let b = Agent::builder("b").model(ScriptedModel::responses(vec![text("ok")])).build().unwrap();
    let model = ScriptedModel::responses(vec![call("h", "transfer_to_b", json!({}))]);
    let bad = Handoff::to(&b).input_filter(|m| m.into_iter().filter(|x| x.role != Role::Tool).collect());
    let a = agent(model).handoff(bad).build().unwrap();
    let e = Runner::new().run(&a, "go").await.unwrap_err();
    assert!(e.to_string().contains("broke the transcript"), "{e}");
}

#[tokio::test]
async fn handoff_input_schema_sets_metadata() {
    let seen = Arc::new(parking_lot::Mutex::new(None::<Value>));
    let s2 = seen.clone();
    let b = Agent::builder("b")
        .instructions_fn(move |ctx| {
            *s2.lock() = ctx.metadata_get("handoff_input");
            "b instructions".into()
        })
        .model(ScriptedModel::responses(vec![text("ok")]))
        .build()
        .unwrap();
    let h = Handoff::to(&b).input_schema(json!({"type":"object","required":["topic"],"properties":{"topic":{"type":"string"}}}));
    let a = agent(ScriptedModel::responses(vec![call("h", "transfer_to_b", json!({"topic": "tax"}))])).handoff(h).build().unwrap();
    Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(*seen.lock(), Some(json!({"topic": "tax"})));
}

#[tokio::test]
async fn cancellation_before_start_during_model_call_and_during_tool() {
    // before the run starts
    let exec = ExecutionContext::new();
    exec.cancel.cancel();
    let a = agent(ScriptedModel::responses(vec![text("never")])).build().unwrap();
    let r = Runner::new().run_with(&a, "hi", RunConfig::default().with_exec(exec)).await.unwrap();
    assert_eq!(r.status, RunStatus::Cancelled);
    assert_eq!(*kinds(&r).last().unwrap(), RunCancelled);
    assert_eq!(r.final_output, "");

    // while the model call hangs
    let exec = ExecutionContext::new();
    let token = exec.cancel.clone();
    let model = ScriptedModel::new(vec![Turn::Hang]);
    let a = agent(model).build().unwrap();
    tokio::spawn(async move {
        sleep_ms(30).await;
        token.cancel();
    });
    let t0 = Instant::now();
    let r = Runner::new().run_with(&a, "hi", RunConfig::default().with_exec(exec)).await.unwrap();
    assert_eq!(r.status, RunStatus::Cancelled);
    assert!(t0.elapsed() < Duration::from_secs(2));
    assert_eq!(kinds(&r).iter().filter(|k| k.eq(&&RunCancelled)).count(), 1);

    // while an async tool hangs; one token can stop several runs
    let exec = ExecutionContext::new();
    let hang: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("hang", "", json!({"type":"object"})), |_, _| async {
        futures::future::pending::<()>().await;
        Ok(ToolOutput::text("never"))
    }));
    let a = agent(ScriptedModel::responses(vec![call("1", "hang", json!({}))])).tool(hang).build().unwrap();
    let a2 = agent(ScriptedModel::new(vec![Turn::Hang])).build().unwrap();
    let token = exec.cancel.clone();
    tokio::spawn(async move {
        sleep_ms(30).await;
        token.cancel();
    });
    let runner = Runner::new();
    let (r1, r2) = tokio::join!(
        runner.run_with(&a, "hi", RunConfig::default().with_exec(exec.clone())),
        runner.run_with(&a2, "hi", RunConfig::default().with_exec(exec.clone()))
    );
    assert_eq!(r1.unwrap().status, RunStatus::Cancelled);
    assert_eq!(r2.unwrap().status, RunStatus::Cancelled);
}

#[tokio::test]
async fn overall_timeout_bounds_a_hanging_model() {
    let a = agent(ScriptedModel::new(vec![Turn::Hang])).build().unwrap();
    let e = Runner::new().run_with(&a, "hi", RunConfig::default().with_timeout(Duration::from_millis(50))).await.unwrap_err();
    assert!(matches!(e, NexuraError::ModelTimeout), "{e}");
    let a = agent(ScriptedModel::new(vec![Turn::Hang])).timeout(Duration::from_millis(50)).build().unwrap();
    assert!(matches!(Runner::new().run(&a, "hi").await.unwrap_err(), NexuraError::ModelTimeout));
}

#[tokio::test]
async fn streaming_text_and_tool_call_deltas() {
    let model = ScriptedModel::responses(vec![call("c1", "lookup", json!({"x": 12})), text("Hello world")]);
    let a = agent(model).tool(pure_tool("lookup", "r")).build().unwrap();
    let events: Vec<_> = Runner::new().run_streamed(&a, "hi").map(|e| e.unwrap()).collect().await;
    let deltas: Vec<_> = events.iter().filter(|e| e.kind == ToolCallDelta).collect();
    assert_eq!(deltas.len(), 2);
    assert_eq!(deltas[0].data["id"], "c1");
    assert_eq!(deltas[0].data["name"], "lookup");
    assert_eq!(deltas[1].data["id"], "c1", "id carried once known");
    let joined: String = deltas.iter().map(|d| d.data["arguments_delta"].as_str().unwrap()).collect();
    assert_eq!(joined, "{\"x\":12}");
    let streamed: String = events.iter().filter(|e| e.kind == TextDelta).map(|e| e.data["text"].as_str().unwrap()).collect();
    assert_eq!(streamed, "Hello world");
    assert!(events.iter().filter(|e| e.kind == TextDelta).count() > 1, "text arrives in several deltas");
    assert_eq!(events.iter().filter(|e| e.kind == TextDelta).map(|e| e.data["turn"].as_u64().unwrap()).collect::<Vec<_>>(), vec![2, 2, 2]);
    assert_eq!(events.last().unwrap().kind, RunCompleted);
    // Non-streaming runs emit no deltas.
    let model = ScriptedModel::responses(vec![text("Hello")]);
    let r = Runner::new().run(&agent(model).build().unwrap(), "hi").await.unwrap();
    assert!(!kinds(&r).contains(&TextDelta));
}

#[tokio::test]
async fn streamed_usage_and_malformed_tool_arguments_never_execute() {
    let ran = Arc::new(AtomicUsize::new(0));
    let r2 = ran.clone();
    let t: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("t", "", json!({"type":"object"})), move |_, _| {
        let r2 = r2.clone();
        async move {
            r2.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("x"))
        }
    }));
    use nexura_core::StreamDelta as D;
    let bad = Turn::Stream(vec![
        D::ToolCallDelta { index: 0, id: Some("c".into()), name: Some("t".into()), arguments_delta: Some("{\"a\": ".into()) },
        D::Finish { reason: Some("tool_calls".into()), response_id: None, response_model: None },
    ]);
    let a = agent(ScriptedModel::new(vec![bad])).tool(t).build().unwrap();
    let mut s = Runner::new().run_streamed(&a, "go");
    let mut err = None;
    while let Some(i) = s.next().await {
        if let Err(e) = i {
            err = Some(e);
        }
    }
    assert!(matches!(err, Some(NexuraError::MalformedToolCallArguments { .. })), "{err:?}");
    assert_eq!(ran.load(Ordering::SeqCst), 0);

    let ok = Turn::Stream(vec![
        D::TextDelta { text: "hi".into() },
        D::Usage { usage: Usage::new(3, 4) },
        D::Finish { reason: Some("stop".into()), response_id: None, response_model: None },
    ]);
    let a = agent(ScriptedModel::new(vec![ok])).build().unwrap();
    let r = Runner::new().run_with(&a, "x", RunConfig::default().streaming()).await.unwrap();
    assert_eq!(r.usage.total_tokens, Some(7));
    assert_eq!(r.events_of(ModelCompleted)[0].data["finish_reason"], "stop");
}

#[tokio::test]
async fn stream_text_hold_mode_never_streams_text_when_output_guardrails_exist() {
    let g = guardrail_sync("noop", |_, _| GuardrailResult::passed(Value::Null));
    let a = agent(ScriptedModel::responses(vec![text("secret reply")])).output_guardrail(g).build().unwrap();
    let events: Vec<_> = Runner::new().run_streamed(&a, "hi").map(|e| e.unwrap()).collect().await;
    assert!(!events.iter().any(|e| e.kind == TextDelta), "checked text arrives only in final_output");
    let started = events.iter().find(|e| e.kind == ModelStarted).unwrap();
    assert_eq!(started.data["stream_guard"], "hold");
    assert_eq!(events.iter().find(|e| e.kind == FinalOutput).unwrap().data["output"], "secret reply");
}

#[tokio::test]
async fn partial_output_grows_while_streaming_a_typed_answer() {
    let schema = json!({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}}});
    let a = agent(ScriptedModel::responses(vec![text("{\"a\": \"hello\", \"b\": 12}")])).output_schema(schema).build().unwrap();
    let events: Vec<_> = Runner::new().run_streamed(&a, "hi").map(|e| e.unwrap()).collect().await;
    let partials: Vec<&Value> = events.iter().filter(|e| e.kind == PartialOutput).map(|e| &e.data["output"]).collect();
    assert!(partials.len() >= 2);
    assert_eq!(*partials.last().unwrap(), &json!({"a": "hello", "b": 12}));
    for w in partials.windows(2) {
        assert_ne!(w[0], w[1], "unchanged values are not repeated");
    }
}

#[tokio::test]
async fn tool_use_behavior_stop_on_first_tool_and_stop_at_tools() {
    let model = ScriptedModel::responses(vec![calls(vec![("a", "first", json!({})), ("b", "second", json!({}))])]);
    let a = agent(model.clone()).tool(pure_tool("first", "ONE")).tool(pure_tool("second", "TWO")).tool_use_behavior(ToolUseBehavior::StopOnFirstTool).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(r.final_output, "ONE");
    assert_eq!(model.request_count(), 1);
    assert_eq!(*kinds(&r).last().unwrap(), RunCompleted);

    let model = ScriptedModel::responses(vec![calls(vec![("a", "first", json!({})), ("b", "second", json!({}))])]);
    let a = agent(model).tool(pure_tool("first", "ONE")).tool(pure_tool("second", "TWO")).tool_use_behavior(ToolUseBehavior::StopAtTools(vec!["second".into()])).build().unwrap();
    assert_eq!(Runner::new().run(&a, "go").await.unwrap().final_output, "TWO");

    // failed / invalid results never end a run
    let strict: Arc<dyn Tool> = Arc::new(FnTool::new(
        ToolSpec::new("strict", "", json!({"type":"object","required":["a"],"properties":{"a":{"type":"integer"}}})),
        |_, _| async { Ok(ToolOutput::text("GOOD")) },
    ));
    let model = ScriptedModel::responses(vec![call("1", "strict", json!({})), call("2", "strict", json!({"a": 1}))]);
    let a = agent(model.clone()).tool(strict).tool_use_behavior(ToolUseBehavior::StopOnFirstTool).build().unwrap();
    let r = Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(r.final_output, "GOOD");
    assert_eq!(model.request_count(), 2);

    // unknown names in StopAtTools are rejected at build time
    assert!(agent(ScriptedModel::responses(vec![])).tool_use_behavior(ToolUseBehavior::StopAtTools(vec!["nope".into()])).build().is_err());
}

#[tokio::test]
async fn tool_choice_required_resets_after_a_tool_call() {
    let model = ScriptedModel::responses(vec![call("1", "lookup", json!({})), text("done")]);
    let a = agent(model.clone())
        .tool(pure_tool("lookup", "r"))
        .model_settings(ModelSettings { tool_choice: Some("required".into()), ..Default::default() })
        .build()
        .unwrap();
    Runner::new().run(&a, "go").await.unwrap();
    {
        let reqs = model.requests.lock();
        assert_eq!(reqs[0].tool_choice, Some(nexura_core::ToolChoice::Required));
        assert_eq!(reqs[1].tool_choice, None, "reset to auto after the tool call");
    }

    let model = ScriptedModel::responses(vec![call("1", "lookup", json!({})), text("done")]);
    let a = agent(model.clone())
        .tool(pure_tool("lookup", "r"))
        .reset_tool_choice(false)
        .model_settings(ModelSettings { tool_choice: Some("required".into()), ..Default::default() })
        .build()
        .unwrap();
    Runner::new().run(&a, "go").await.unwrap();
    assert_eq!(model.requests.lock()[1].tool_choice, Some(nexura_core::ToolChoice::Required));

    // naming a tool that is not offered, or any choice with no tools, is an error
    let a = agent(ScriptedModel::responses(vec![text("x")])).model_settings(ModelSettings { tool_choice: Some("required".into()), ..Default::default() }).build().unwrap();
    assert!(Runner::new().run(&a, "go").await.unwrap_err().to_string().contains("offers no tools"));
    let a = agent(ScriptedModel::responses(vec![text("x")])).tool(pure_tool("t", "x")).model_settings(ModelSettings { tool_choice: Some("other".into()), ..Default::default() }).build().unwrap();
    assert!(Runner::new().run(&a, "go").await.unwrap_err().to_string().contains("does not offer on this call (offered: t)"));
}

#[tokio::test]
async fn model_settings_are_merged_runner_then_agent_and_sent() {
    let model = ScriptedModel::responses(vec![text("x")]);
    let a = agent(model.clone()).model_settings(ModelSettings { temperature: Some(0.9), top_p: Some(0.5), ..Default::default() }).build().unwrap();
    let runner = Runner::builder().model_settings(ModelSettings { temperature: Some(0.1), max_tokens: Some(77), reasoning_effort: Some("low".into()), ..Default::default() }).build().unwrap();
    runner.run(&a, "x").await.unwrap();
    let req = &model.requests.lock()[0];
    assert_eq!((req.temperature, req.top_p, req.max_tokens), (Some(0.9), Some(0.5), Some(77)));
    assert_eq!(req.reasoning_effort.as_deref(), Some("low"));
}

#[tokio::test]
async fn hooks_before_model_skips_billing_and_after_tool_rewrites() {
    struct H(AtomicUsize);
    #[async_trait::async_trait]
    impl Hooks for H {
        async fn before_model(&self, _c: &RunContext, _m: &[Message]) -> nexura_core::Result<Option<nexura_core::ModelResponse>> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                return Ok(Some(call("h", "lookup", json!({}))));
            }
            Ok(None)
        }
        async fn after_tool(&self, _c: &RunContext, _call: &nexura_core::ToolCall, result: &str) -> nexura_core::Result<Option<String>> {
            Ok(Some(format!("rewritten:{result}")))
        }
    }
    let model = ScriptedModel::responses(vec![text_usage("final", 4, 4)]);
    let a = agent(model.clone()).tool(pure_tool("lookup", "raw")).build().unwrap();
    let runner = Runner::builder().hooks(Arc::new(H(AtomicUsize::new(0)))).usage_limits(UsageLimits { request_limit: Some(1), ..Default::default() }).build().unwrap();
    let r = runner.run(&a, "go").await.unwrap();
    assert_eq!(model.request_count(), 1, "the hook answered turn 1 without a model call");
    let mc = r.events_of(ModelCompleted);
    assert_eq!(mc[0].data["from_hook"], true);
    assert_eq!(mc[0].data["usage"], Value::Null);
    assert_eq!(r.usage.total_tokens, Some(8));
    assert!(r.messages.iter().any(|m| m.role == Role::Tool && m.text() == "rewritten:raw"));
}

#[tokio::test]
async fn composed_hooks_follow_ordering_rules() {
    use parking_lot::Mutex;
    struct H(&'static str, Arc<Mutex<Vec<String>>>);
    #[async_trait::async_trait]
    impl Hooks for H {
        async fn on_run_start(&self, _c: &RunContext) -> nexura_core::Result<()> {
            self.1.lock().push(format!("start:{}", self.0));
            Ok(())
        }
        async fn on_run_end(&self, _c: &RunContext, _o: &Value) -> nexura_core::Result<()> {
            self.1.lock().push(format!("end:{}", self.0));
            Ok(())
        }
        async fn before_tool(&self, _c: &RunContext, _t: &nexura_core::ToolCall) -> nexura_core::Result<Option<String>> {
            self.1.lock().push(format!("before_tool:{}", self.0));
            Ok(if self.0 == "A" { Some("A answered".into()) } else { None })
        }
        async fn after_tool(&self, _c: &RunContext, _t: &nexura_core::ToolCall, r: &str) -> nexura_core::Result<Option<String>> {
            self.1.lock().push(format!("after_tool:{}", self.0));
            Ok(Some(format!("{}+{}", r, self.0)))
        }
    }
    let log = Arc::new(Mutex::new(Vec::new()));
    let model = ScriptedModel::responses(vec![call("1", "lookup", json!({})), text("ok")]);
    let a = agent(model).tool(pure_tool("lookup", "raw")).build().unwrap();
    let runner = Runner::builder().hooks(Arc::new(H("A", log.clone()))).hooks(Arc::new(H("B", log.clone()))).build().unwrap();
    let r = runner.run(&a, "go").await.unwrap();
    assert_eq!(*log.lock(), vec!["start:A", "start:B", "before_tool:A", "after_tool:B", "after_tool:A", "end:B", "end:A"]);
    assert!(r.messages.iter().any(|m| m.role == Role::Tool && m.text() == "A answered+B+A"));
}

#[tokio::test]
async fn history_processors_shape_the_request_but_not_the_transcript() {
    let model = ScriptedModel::responses(vec![text("ok")]);
    let a = agent(model.clone()).history_processor(nexura_agents::keep_last_turns(1).unwrap()).build().unwrap();
    let history = vec![Message::user("old question"), Message::assistant("old answer")];
    let r = Runner::new().run_with(&a, "new question", RunConfig::default().with_history(history)).await.unwrap();
    let reqs = model.requests.lock();
    let sent: Vec<&str> = reqs[0].messages.iter().map(Message::text).collect();
    assert!(!sent.contains(&"old question"));
    assert!(sent.contains(&"new question"));
    assert!(r.messages.iter().any(|m| m.text() == "old question"), "stored transcript keeps everything");
}

#[tokio::test]
async fn dynamic_instructions_and_system_prompt_not_duplicated_with_history() {
    let model = ScriptedModel::endless(|n| text(&format!("ok {n}")));
    let a = agent(model.clone()).instructions_fn(|ctx| format!("run {}", ctx.agent_name)).build().unwrap();
    let r = Runner::new().run(&a, "hi").await.unwrap();
    assert_eq!(r.messages[0].text(), "run helper");
    let r2 = Runner::new().run_with(&a, "again", RunConfig::default().with_history(r.messages.clone())).await.unwrap();
    assert_eq!(r2.messages.iter().filter(|m| m.role == Role::System).count(), 1);
}

#[tokio::test]
async fn tools_see_deps_state_and_idempotency_key() {
    struct Deps {
        tenant: &'static str,
    }
    struct T;
    #[async_trait::async_trait]
    impl nexura_agents::RunTool for T {
        fn spec(&self) -> ToolSpec {
            ToolSpec::new("whoami", "", json!({"type":"object"}))
        }
        async fn call(&self, _a: Value, ctx: &RunContext) -> nexura_core::Result<ToolOutput> {
            let d = ctx.deps::<Deps>().unwrap();
            ctx.state_update(|s| {
                let n = s.get("n").and_then(Value::as_i64).unwrap_or(0);
                s.insert("n".into(), json!(n + 1));
            });
            let key = ctx.idempotency_key.clone().unwrap();
            assert!(key.starts_with("nx-") && key.len() == 35);
            Ok(ToolOutput::text(format!("{}:{}", d.tenant, ctx.tool_call_id.clone().unwrap())))
        }
    }
    let a = agent(ScriptedModel::responses(vec![call("c9", "whoami", json!({})), text("ok")])).run_tool(Arc::new(T)).build().unwrap();
    let r = Runner::new().run_with(&a, "x", RunConfig::default().with_deps(Deps { tenant: "acme" }).with_state("seed", json!(1))).await.unwrap();
    assert!(r.messages.iter().any(|m| m.text() == "acme:c9"));
    assert_eq!(r.state["n"], 1);
    assert_eq!(r.state["seed"], 1);
}

#[tokio::test]
async fn agent_as_tool_runs_a_sub_run_and_adds_usage() {
    let inner = Agent::builder("Researcher").description("Finds facts.").model(ScriptedModel::responses(vec![text_usage("The answer is 7", 3, 2)])).build().unwrap();
    let tool = inner.as_tool(None, None, None);
    assert_eq!(tool.name(), "researcher");
    assert_eq!(tool.spec().description, "Finds facts.");
    let outer_model = ScriptedModel::responses(vec![with_usage(call("c", "researcher", json!({"request": "7?"})), 10, 1), text_usage("7", 20, 1)]);
    let outer = agent(outer_model).agent_tool(tool).build().unwrap();
    let r = Runner::new().run(&outer, "what?").await.unwrap();
    assert!(r.messages.iter().any(|m| m.role == Role::Tool && m.text() == "The answer is 7"));
    assert_eq!(r.usage.total_tokens, Some(11 + 21 + 5), "sub-agent usage is added to the caller");
    let custom = r.events_of(Custom);
    assert_eq!(custom[0].data["name"], "nexura.subagent_tools");
}

#[tokio::test]
async fn definition_digest_is_stable_and_tracks_tools() {
    let m = ScriptedModel::responses(vec![]);
    let build = |tool_desc: &'static str, instr: &str| {
        let t: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("t", tool_desc, json!({"type":"object","properties":{"a":{"type":"string"}}})), |_, _| async { Ok(ToolOutput::text("")) }));
        Agent::builder("d").instructions(instr).model(m.clone()).tool(t).build().unwrap()
    };
    let a = build("x", "one");
    let d1 = a.definition_digest().unwrap();
    assert!(d1.starts_with("sha256:") && d1.len() == 7 + 64);
    assert_eq!(d1, build("different description is excluded", "one").definition_digest().unwrap());
    assert_ne!(d1, build("x", "two").definition_digest().unwrap());
    let with_handoff = a.clone_with(|b| b.handoff_to(&build("x", "z"))).unwrap();
    assert_ne!(d1, with_handoff.definition_digest().unwrap());
    let schema_changed = Agent::builder("d").instructions("one").model(m.clone()).output_schema(json!({"type":"object"})).build().unwrap();
    assert_ne!(schema_changed.definition_digest().unwrap(), Agent::builder("d").instructions("one").model(m).build().unwrap().definition_digest().unwrap());
}

#[tokio::test]
async fn agent_validation_and_clone() {
    let m = ScriptedModel::responses(vec![]);
    assert!(Agent::builder("  ").model(m.clone()).build().is_err());
    assert!(Agent::builder("a").build().is_err(), "model required");
    assert!(Agent::builder("a").model(m.clone()).max_turns(0).build().is_err());
    assert!(Agent::builder("a").model(m.clone()).timeout(Duration::ZERO).build().is_err());
    assert!(Agent::builder("a").model(m.clone()).tool(pure_tool("x", "1")).tool(pure_tool("x", "2")).build().unwrap_err().to_string().contains("Duplicate tool name"));
    assert!(Agent::builder("a").model(m.clone()).model_settings(ModelSettings { temperature: Some(-1.0), ..Default::default() }).build().is_err());
    let target = Agent::builder("t").model(m.clone()).build().unwrap();
    let a = Agent::builder("a").model(m.clone()).handoff_to(&target).build().unwrap();
    a.add_handoffs([]).unwrap();
    let c = a.clone_with(|b| b.max_turns(2)).unwrap();
    assert_eq!(c.handoffs().len(), 1, "clone keeps handoffs");
    assert_eq!(c.cfg_max_turns(), 2);
    let clash = Agent::builder("a2").model(m.clone()).tool(pure_tool("transfer_to_t", "x")).handoff_to(&target).build();
    assert!(clash.is_err(), "handoff tool name collides with a tool");
}

trait MaxTurns {
    fn cfg_max_turns(&self) -> u32;
}
impl MaxTurns for Agent {
    fn cfg_max_turns(&self) -> u32 {
        // observable through behaviour: an endless model stops after this many requests
        let model = ScriptedModel::endless(|n| call(&format!("c{n}"), "t", json!({})));
        let probe = self.clone_with(|b| b.model(model.clone()).tool(pure_tool("t", "r")).max_tool_calls(1000)).unwrap();
        let _ = futures::executor::block_on(Runner::new().run(&probe, "x"));
        model.request_count() as u32
    }
}

#[tokio::test]
async fn concurrent_runs_of_one_agent_keep_histories_isolated() {
    let a = agent(ScriptedModel::endless(|n| text(&format!("reply {n}")))).build().unwrap();
    let runner = Runner::new();
    let (r1, r2) = tokio::join!(runner.run(&a, "first"), runner.run(&a, "second"));
    let (r1, r2) = (r1.unwrap(), r2.unwrap());
    assert_ne!(r1.run_id, r2.run_id);
    assert!(r1.messages.iter().any(|m| m.text() == "first") && !r1.messages.iter().any(|m| m.text() == "second"));
    assert!(r2.messages.iter().any(|m| m.text() == "second") && !r2.messages.iter().any(|m| m.text() == "first"));
}

#[tokio::test]
async fn failed_run_masks_credentials_in_event_but_not_in_error() {
    let model = ScriptedModel::new(vec![Turn::Err(NexuraError::Other("upstream rejected key sk-abcdefghijklmnop12345".into()))]);
    let a = agent(model).build().unwrap();
    let mut s = Runner::new().run_streamed(&a, "x");
    let mut failed = None;
    let mut err = None;
    while let Some(i) = s.next().await {
        match i {
            Ok(e) if e.kind == RunFailed => failed = Some(e),
            Ok(_) => {}
            Err(e) => err = Some(e),
        }
    }
    let failed = failed.expect("run_failed event");
    assert!(!failed.data["error"].as_str().unwrap().contains("abcdefghijklmnop"));
    assert!(failed.data["error"].as_str().unwrap().contains("sk-***"));
    assert!(err.unwrap().to_string().contains("sk-abcdefghijklmnop12345"));
}

#[tokio::test]
async fn dropping_the_stream_cancels_the_run() {
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    let slow: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("slow", "", json!({"type":"object"})), move |_, _| {
        let n2 = n2.clone();
        async move {
            sleep_ms(200).await;
            n2.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::text("x"))
        }
    }));
    let a = agent(ScriptedModel::responses(vec![call("1", "slow", json!({})), text("done")])).tool(slow).build().unwrap();
    let mut s = Runner::new().run_streamed(&a, "go");
    while let Some(i) = s.next().await {
        if i.unwrap().kind == ToolStarted {
            break;
        }
    }
    drop(s);
    sleep_ms(300).await;
    assert_eq!(n.load(Ordering::SeqCst), 0, "the in-flight tool was dropped with the stream");
}

#[tokio::test]
async fn checkpoint_store_sees_pause_points_and_is_cleared_on_completion() {
    use nexura_agents::{CheckpointStore, InMemoryCheckpointStore};
    struct Recording(InMemoryCheckpointStore, parking_lot::Mutex<Vec<String>>);
    #[async_trait::async_trait]
    impl CheckpointStore for Recording {
        async fn save(&self, run_id: &str, phase: &str, payload: &Value) -> nexura_core::Result<()> {
            self.1.lock().push(phase.to_string());
            self.0.save(run_id, phase, payload).await
        }
        async fn load(&self, run_id: &str) -> nexura_core::Result<Option<(String, Value)>> {
            self.0.load(run_id).await
        }
        async fn delete(&self, run_id: &str) -> nexura_core::Result<()> {
            self.1.lock().push("delete".into());
            self.0.delete(run_id).await
        }
    }
    let store = Arc::new(Recording(InMemoryCheckpointStore::new(), Default::default()));
    let a = agent(ScriptedModel::responses(vec![call("1", "lookup", json!({})), text("done")])).tool(pure_tool("lookup", "r")).build().unwrap();
    let runner = Runner::builder().checkpoint_store(store.clone()).build().unwrap();
    let r = runner.run(&a, "go").await.unwrap();
    let phases = store.1.lock().clone();
    assert_eq!(phases[0], "model_next");
    assert!(phases.contains(&"tools_pending".to_string()));
    assert!(phases.ends_with(&["completed".to_string(), "delete".to_string()]));
    assert!(store.0.load(&r.run_id).await.unwrap().is_none());
}

#[tokio::test]
async fn parts_input_builds_one_user_message_with_attachments() {
    use nexura_agents::{Input, InputPart};
    let model = ScriptedModel::responses(vec![text("ok")]);
    let a = agent(model.clone()).build().unwrap();
    let input = Input::Parts(vec![
        InputPart::Text("look".into()),
        InputPart::Attachment(nexura_core::Attachment::url("image/png", "https://example.com/a.png")),
        InputPart::Text("closely".into()),
    ]);
    Runner::new().run(&a, input).await.unwrap();
    let req = &model.requests.lock()[0];
    let user = req.messages.iter().find(|m| m.role == Role::User).unwrap();
    assert_eq!(user.text(), "look\n\ncloser".replace("closer", "closely"));
    assert_eq!(user.attachments.len(), 1);
}

