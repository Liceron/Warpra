mod common;

use std::sync::Arc;

use common::*;
use futures::StreamExt;
use nexura_agents::history::apply_processors;
use nexura_agents::{
    compact_context, summarize_older_turns, Agent, AgentBuilder, CompactOptions, ContextPolicy, Decisions, OnSummaryError, RunConfig,
    RunContext, RunEventType, RunInterruption, RunStatus, Runner, SummarizeOptions,
};
use nexura_core::{FnTool, Message, NexuraError, Role, ToolEffect, ToolOutput, ToolResult, ToolSpec};
use serde_json::{json, Value};

fn agent(model: Arc<ScriptedModel>) -> AgentBuilder {
    Agent::builder("helper").instructions("Be brief.").model(model)
}

fn decisions(r: &nexura_agents::RunResult) -> Vec<Value> {
    r.events_of(RunEventType::Custom).iter().filter(|e| e.data["name"] == "context_decision").map(|e| e.data["data"].clone()).collect()
}

fn big() -> String {
    "lorem ".repeat(80)
}

fn enabled(max: usize, threshold: usize) -> ContextPolicy {
    ContextPolicy { enabled: true, max_context_tokens: max, short_context_threshold_tokens: threshold, ..ContextPolicy::default() }
}

// ------------------------------------------------------------------ engine integration

#[tokio::test]
async fn policy_shapes_each_request_and_records_the_decision_but_not_the_transcript() {
    let model = ScriptedModel::responses(vec![text("ok")]);
    let a = agent(model.clone()).context_policy(enabled(60, 5)).build().unwrap();
    let history = vec![Message::user("first question"), Message::assistant(big())];
    let r = Runner::new().run_with(&a, "second question", RunConfig::default().with_history(history)).await.unwrap();

    let sent: Vec<String> = model.requests.lock()[0].messages.iter().map(|m| m.text().to_string()).collect();
    assert_eq!(sent, vec!["Be brief.", "first question", "second question"]);
    assert!(r.messages.iter().any(|m| m.text() == big()), "stored transcript keeps everything");

    let d = decisions(&r);
    assert_eq!(d.len(), 1);
    assert_eq!(d[0]["status"], "applied");
    assert_eq!(d[0]["node_id"], "helper:turn-1");
    assert_eq!(d[0]["run_id"], json!(r.run_id));
    let dropped: Vec<&Value> = d[0]["items"].as_array().unwrap().iter().filter(|i| i["decision"] == "omitted").collect();
    assert_eq!(dropped.len(), 1);
    assert_eq!(dropped[0]["reason"], "exceeded_capacity");
    assert_eq!(dropped[0]["item_id"], "msg_2_assistant");
    // the event sits between model_started and model_completed
    let ks = kinds(&r);
    let ci = r.events.iter().position(|e| e.kind == RunEventType::Custom).unwrap();
    assert!(ks[..ci].contains(&RunEventType::ModelStarted) && ks[ci..].contains(&RunEventType::ModelCompleted));
}

#[tokio::test]
async fn short_contexts_and_disabled_policies_bypass_and_keep_the_system_message() {
    for (policy, status) in [(ContextPolicy::default(), "bypassed_disabled"), (ContextPolicy { enabled: true, ..ContextPolicy::default() }, "bypassed_short_context")] {
        let model = ScriptedModel::responses(vec![text("ok")]);
        let a = agent(model.clone()).context_policy(policy).build().unwrap();
        let r = Runner::new().run(&a, "hello").await.unwrap();
        let sent: Vec<String> = model.requests.lock()[0].messages.iter().map(|m| m.text().to_string()).collect();
        assert_eq!(sent, vec!["Be brief.", "hello"]);
        assert_eq!(decisions(&r)[0]["status"], status);
    }
}

#[tokio::test]
async fn no_policy_means_no_events_at_all() {
    let model = ScriptedModel::responses(vec![text("ok")]);
    let r = Runner::new().run(&agent(model).build().unwrap(), "hello").await.unwrap();
    assert!(decisions(&r).is_empty());
    assert!(r.events_of(RunEventType::Custom).is_empty());
}

#[tokio::test]
async fn runner_default_policy_applies_unless_the_agent_has_its_own() {
    let hist = || RunConfig::default().with_history(vec![Message::user("old"), Message::assistant(big())]);
    let runner = Runner::builder().context_policy(enabled(60, 5)).build().unwrap();

    let m1 = ScriptedModel::responses(vec![text("ok")]);
    let r1 = runner.run_with(&agent(m1.clone()).build().unwrap(), "new", hist()).await.unwrap();
    assert_eq!(decisions(&r1)[0]["status"], "applied");
    assert_eq!(m1.requests.lock()[0].messages.len(), 3);

    let m2 = ScriptedModel::responses(vec![text("ok")]);
    let own = agent(m2.clone()).context_policy(ContextPolicy::default()).build().unwrap();
    let r2 = runner.run_with(&own, "new", hist()).await.unwrap();
    assert_eq!(decisions(&r2)[0]["status"], "bypassed_disabled");
    assert_eq!(m2.requests.lock()[0].messages.len(), 4);
}

#[tokio::test]
async fn protected_overflow_fails_the_run_after_recording_the_decision() {
    let model = ScriptedModel::responses(vec![text("never")]);
    let a = agent(model.clone()).context_policy(enabled(10, 1)).build().unwrap();
    let input = "Do not transfer funds. ".repeat(20);
    let err = Runner::new().run(&a, input.as_str()).await.unwrap_err();
    assert!(matches!(err, NexuraError::Validation(_)));
    assert!(err.to_string().contains("Mandatory instructions and evidence cannot be silently discarded"), "{err}");
    assert_eq!(model.request_count(), 0, "the model is never called");

    let events: Vec<_> = Runner::new().run_streamed(&a, input.as_str()).collect().await;
    let ok: Vec<_> = events.iter().filter_map(|e| e.as_ref().ok()).collect();
    let rec = ok.iter().find(|e| e.kind == RunEventType::Custom && e.data["name"] == "context_decision").expect("decision recorded before failing");
    assert_eq!(rec.data["data"]["status"], "overflow_failed");
    assert!(rec.data["data"]["overflow_error"].as_str().unwrap().contains("Protected context"));
    assert_eq!(ok.last().unwrap().kind, RunEventType::RunFailed);
}

#[tokio::test]
async fn selection_that_leaves_no_conversation_message_fails_instead_of_sending() {
    // the only user message does not fit the capacity, so nothing but the system prompt is left
    let model = ScriptedModel::responses(vec![text("never")]);
    let a = agent(model.clone()).context_policy(enabled(20, 1)).build().unwrap();
    let e = Runner::new().run(&a, big().as_str()).await.unwrap_err();
    assert!(matches!(e, NexuraError::Validation(_)));
    assert!(e.to_string().contains("removed every conversation message"), "{e}");
    assert_eq!(model.request_count(), 0);
}

#[tokio::test]
async fn tool_exchanges_stay_paired_across_turns() {
    let model = ScriptedModel::responses(vec![call("call_1", "lookup", json!({})), text("done")]);
    let a = agent(model.clone()).tool(pure_tool("lookup", "balance is $5.00")).context_policy(enabled(400, 1)).build().unwrap();
    let r = Runner::new().run(&a, "check the balance please").await.unwrap();
    assert_eq!(r.final_output, "done");
    let second = &model.requests.lock()[1];
    assert!(second.messages.iter().any(|m| m.role == Role::Tool));
    assert!(second.messages.iter().any(|m| !m.tool_calls.is_empty()));
    assert_eq!(decisions(&r).len(), 2, "one decision per model call");
}

// ------------------------------------------------------------------ summarize_older_turns

fn convo(turns: usize) -> Vec<Message> {
    let mut v = vec![Message::system("sys")];
    for i in 1..=turns {
        v.push(Message::user(format!("question {i}")));
        v.push(Message::assistant(format!("answer {i}")));
    }
    v
}

fn texts(m: &[Message]) -> Vec<String> {
    m.iter().map(|m| m.text().to_string()).collect()
}

fn opts(keep: usize) -> SummarizeOptions {
    SummarizeOptions { keep_last_turns: keep, ..SummarizeOptions::default() }
}

fn request_text(model: &ScriptedModel, i: usize) -> String {
    model.requests.lock()[i].messages.iter().map(|m| m.text().to_string()).collect::<Vec<_>>().join("\n---\n")
}

#[tokio::test]
async fn summarize_replaces_old_turns_with_a_labelled_system_note() {
    let summarizer = ScriptedModel::responses(vec![text("S1 <b>bold</b>")]);
    let p = summarize_older_turns(summarizer.clone(), opts(2)).unwrap();
    let ctx = RunContext::new("r", "a");
    let out = apply_processors(&[p], &ctx, convo(4)).await.unwrap();
    assert_eq!(out.len(), 1 + 1 + 4);
    assert_eq!(out[0].text(), "sys");
    assert_eq!(out[1].role, Role::System);
    assert!(out[1].text().starts_with("Summary of the earlier conversation. It was written automatically by a model, not by the user."));
    assert!(out[1].text().ends_with("<conversation_summary>\nS1 &lt;b&gt;bold&lt;/b&gt;\n</conversation_summary>"));
    assert_eq!(texts(&out[2..]), vec!["question 3", "answer 3", "question 4", "answer 4"]);
    let req = request_text(&summarizer, 0);
    assert!(req.contains("User: question 1") && req.contains("Assistant: answer 2") && !req.contains("question 3"), "{req}");
    assert!(req.contains("Keep the summary under 2000 characters."));
}

#[tokio::test]
async fn summarize_caches_and_extends_the_prefix() {
    let summarizer = ScriptedModel::responses(vec![text("S1"), text("S2")]);
    let p = summarize_older_turns(summarizer.clone(), opts(2)).unwrap();
    let ctx = RunContext::new("r", "a");
    apply_processors(std::slice::from_ref(&p), &ctx, convo(4)).await.unwrap();
    apply_processors(std::slice::from_ref(&p), &ctx, convo(4)).await.unwrap();
    assert_eq!(summarizer.request_count(), 1, "same prefix is summarized once");
    let out = apply_processors(std::slice::from_ref(&p), &ctx, convo(5)).await.unwrap();
    assert_eq!(summarizer.request_count(), 2);
    let req = request_text(&summarizer, 1);
    assert!(req.contains("Summary so far:\n<summary>\nS1\n</summary>"), "{req}");
    assert!(req.contains("question 3") && !req.contains("question 1") && !req.contains("question 4"), "{req}");
    assert!(out[1].text().contains("S2"));
}

#[tokio::test]
async fn summarize_is_a_no_op_when_there_is_nothing_old_and_skips_retry_feedback() {
    let summarizer = ScriptedModel::responses(vec![text("S")]);
    let p = summarize_older_turns(summarizer.clone(), opts(4)).unwrap();
    let ctx = RunContext::new("r", "a");
    let msgs = convo(3);
    assert_eq!(apply_processors(&[p], &ctx, msgs.clone()).await.unwrap(), msgs);
    assert_eq!(summarizer.request_count(), 0);

    let p = summarize_older_turns(summarizer.clone(), opts(1)).unwrap();
    let mut with_feedback = convo(2);
    with_feedback.insert(3, Message::user(format!("{}x{}", nexura_agents::history::OUTPUT_RETRY_PREFIX, nexura_agents::history::OUTPUT_RETRY_SUFFIX)));
    apply_processors(&[p], &ctx, with_feedback).await.unwrap();
    assert!(!request_text(&summarizer, 0).contains("did not match"));
}

#[tokio::test]
async fn summarize_error_policies() {
    let failing = || ScriptedModel::new(vec![Turn::Err(NexuraError::Other("boom".into()))]);
    let ctx = RunContext::new("r", "a");
    let trim = summarize_older_turns(failing(), opts(1)).unwrap();
    let out = apply_processors(&[trim], &ctx, convo(3)).await.unwrap();
    assert_eq!(texts(&out), vec!["sys", "question 3", "answer 3"]);

    let raise = summarize_older_turns(failing(), SummarizeOptions { on_error: OnSummaryError::Raise, ..opts(1) }).unwrap();
    let e = apply_processors(&[raise], &ctx, convo(3)).await.unwrap_err().to_string();
    assert!(e.contains("Summarizing older turns failed"), "{e}");

    // an empty summary is a failure too, and failures are not cached (second call retries)
    let empty = ScriptedModel::responses(vec![text("  "), text("fine")]);
    let p = summarize_older_turns(empty.clone(), opts(1)).unwrap();
    let first = apply_processors(std::slice::from_ref(&p), &ctx, convo(3)).await.unwrap();
    assert_eq!(first.len(), 3);
    let second = apply_processors(std::slice::from_ref(&p), &ctx, convo(3)).await.unwrap();
    assert!(second[1].text().contains("fine"));
}

#[test]
fn summarize_and_compact_validate_options() {
    let m = ScriptedModel::responses(vec![]);
    assert!(summarize_older_turns(m.clone(), opts(0)).is_err());
    assert!(summarize_older_turns(m.clone(), SummarizeOptions { max_summary_chars: 10, ..opts(1) }).is_err());
    assert!(summarize_older_turns(m.clone(), SummarizeOptions { max_cache_entries: 0, ..opts(1) }).is_err());
    assert!(compact_context(0, CompactOptions::default()).is_err());
    assert!(compact_context(100, CompactOptions { target_ratio: 0.95, trigger_ratio: 0.9, ..Default::default() }).is_err());
    assert!(compact_context(100, CompactOptions { trigger_ratio: 1.5, ..Default::default() }).is_err());
    assert!(compact_context(100, CompactOptions { max_summary_chars: 0, ..Default::default() }).is_err());
    assert!(compact_context(100, CompactOptions::default()).is_ok());
}

#[tokio::test]
async fn summarize_usage_is_counted_in_the_run() {
    let summarizer = ScriptedModel::responses(vec![text_usage("S", 40, 2)]);
    let model = ScriptedModel::responses(vec![text_usage("ok", 10, 1)]);
    let a = agent(model).history_processor(summarize_older_turns(summarizer, opts(1)).unwrap()).build().unwrap();
    let hist: Vec<Message> = convo(3).into_iter().skip(1).collect();
    let r = Runner::new().run_with(&a, "now", RunConfig::default().with_history(hist)).await.unwrap();
    assert_eq!(r.usage.prompt_tokens, Some(50));
}

// ------------------------------------------------------------------ compact_context

fn call_msg(id: &str) -> Message {
    Message::assistant_tool_calls(None, vec![nexura_core::ToolCall::new(id, "f", json!({"a": 1}))])
}

fn result_msg(id: &str, text: &str) -> Message {
    Message::tool(&ToolResult { tool_call_id: id.into(), name: "f".into(), content: text.into(), is_error: false })
}

fn heavy_convo() -> Vec<Message> {
    vec![
        Message::system("sys"),
        Message::user(format!("u1 {}", big())),
        call_msg("c1"),
        result_msg("c1", &big()),
        Message::assistant("a1"),
        Message::user("u2 short"),
        Message::assistant("a2 short"),
        Message::user("u3 latest"),
    ]
}

#[tokio::test]
async fn compact_below_the_trigger_is_a_no_op() {
    let p = compact_context(100_000, CompactOptions::default()).unwrap();
    let msgs = heavy_convo();
    assert_eq!(apply_processors(&[p], &RunContext::new("r", "a"), msgs.clone()).await.unwrap(), msgs);
}

#[tokio::test]
async fn compact_without_a_model_trims_whole_exchanges_and_pins_the_latest_turn() {
    let p = compact_context(300, CompactOptions::default()).unwrap();
    let out = apply_processors(&[p], &RunContext::new("r", "a"), heavy_convo()).await.unwrap();
    // the first group (user + tool exchange + answer) is removed as one unit
    assert_eq!(texts(&out), vec!["sys", "u2 short", "a2 short", "u3 latest"]);
    assert!(out.iter().all(|m| m.role != Role::Tool));
}

#[tokio::test]
async fn compact_pins_unanswered_calls_and_the_latest_turn_even_over_target() {
    let mut msgs = vec![Message::system("sys"), Message::user(format!("u1 {}", big())), call_msg("pending")];
    msgs.push(Message::user(format!("u2 {}", big())));
    let p = compact_context(100, CompactOptions::default()).unwrap();
    let out = apply_processors(&[p], &RunContext::new("r", "a"), msgs.clone()).await.unwrap();
    assert_eq!(out, msgs, "nothing may be removed: the open call and the latest turn are pinned");
}

#[tokio::test]
async fn compact_with_a_model_adds_a_cached_summary_note() {
    let summarizer = ScriptedModel::responses(vec![text("they discussed <x>")]);
    let p = compact_context(300, CompactOptions::default().with_model(summarizer.clone())).unwrap();
    let ctx = RunContext::new("run-1", "a");
    let out = apply_processors(std::slice::from_ref(&p), &ctx, heavy_convo()).await.unwrap();
    assert_eq!(out[0].text(), "sys");
    assert_eq!(out[1].role, Role::Assistant);
    assert!(out[1].text().starts_with("Summary of the earlier conversation."));
    assert!(out[1].text().ends_with("they discussed &lt;x&gt;"));
    assert_eq!(texts(&out[2..]), vec!["u2 short", "a2 short", "u3 latest"]);
    assert!(request_text(&summarizer, 0).contains("Tool result:"));
    // cached in the processor and stored on the run context
    let again = apply_processors(std::slice::from_ref(&p), &ctx, heavy_convo()).await.unwrap();
    assert_eq!(again, out);
    assert_eq!(summarizer.request_count(), 1);
    let saved = ctx.compaction_summaries();
    assert_eq!(saved.len(), 1);
    assert_eq!(saved.values().next().unwrap(), out[1].text());
}

#[tokio::test]
async fn compact_reuses_checkpointed_summaries_without_calling_the_model() {
    let first = ScriptedModel::responses(vec![text("saved summary")]);
    let ctx = RunContext::new("run-1", "a");
    let p1 = compact_context(300, CompactOptions::default().with_model(first)).unwrap();
    let out1 = apply_processors(&[p1], &ctx, heavy_convo()).await.unwrap();

    // a recovered run: new processor, new context loaded from the saved summaries, empty model
    let second = ScriptedModel::responses(vec![]);
    let ctx2 = RunContext::new("run-1", "a");
    for (k, v) in ctx.compaction_summaries() {
        ctx2.store_compaction_summary(k, v);
    }
    let p2 = compact_context(300, CompactOptions::default().with_model(second.clone())).unwrap();
    let out2 = apply_processors(&[p2], &ctx2, heavy_convo()).await.unwrap();
    assert_eq!(second.request_count(), 0);
    assert_eq!(out2, out1);
}

#[tokio::test]
async fn compact_rejects_tool_results_without_their_call_and_empty_or_tool_call_summaries() {
    let ctx = RunContext::new("r", "a");
    let p = compact_context(10, CompactOptions::default()).unwrap();
    let bad = vec![Message::user("q"), result_msg("zz", "orphan"), Message::user("again")];
    // orphan result is rejected by the input check
    assert!(apply_processors(&[p], &ctx, bad).await.unwrap_err().to_string().contains("kept the result of tool call 'zz'"));

    let tool_summary = ScriptedModel::responses(vec![call("x", "f", json!({}))]);
    let p = compact_context(300, CompactOptions::default().with_model(tool_summary)).unwrap();
    let e = apply_processors(&[p], &ctx, heavy_convo()).await.unwrap_err().to_string();
    assert!(e.contains("non-empty text summary"), "{e}");
}

#[tokio::test]
async fn compact_emits_its_event_and_persists_summaries_in_the_interruption() {
    let log_tool = Arc::new(
        FnTool::new(ToolSpec::new("refund", "Refund", json!({"type":"object","properties":{}})), |_, _| async { Ok(ToolOutput::text("done")) })
            .with_effect(ToolEffect::NonIdempotent)
            .requiring_approval(),
    );
    let summarizer = ScriptedModel::responses(vec![text("earlier chat summary")]);
    let model = ScriptedModel::responses(vec![call("c9", "refund", json!({})), text("finished")]);
    let a = agent(model.clone())
        .tool(log_tool)
        .history_processor(compact_context(300, CompactOptions::default().with_model(summarizer.clone())).unwrap())
        .build()
        .unwrap();
    let hist = vec![Message::user(format!("old {}", big())), Message::assistant(big()), Message::user("older short"), Message::assistant("ok")];
    let runner = Runner::new();
    let r = runner.run_with(&a, "please refund", RunConfig::default().with_history(hist)).await.unwrap();
    assert_eq!(r.status, RunStatus::Paused);
    let ev: Vec<_> = r.events_of(RunEventType::Custom).into_iter().filter(|e| e.data["name"] == "nexura.context_compacted").collect();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data["data"]["summarized"], true);
    assert_eq!(ev[0].data["data"]["overflow"], false);
    assert!(ev[0].data["data"]["dropped_messages"].as_u64().unwrap() >= 2);

    let i = r.interruption.clone().unwrap();
    assert_eq!(i.compaction_summaries.len(), 1);
    let back = RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    assert_eq!(back.compaction_summaries, i.compaction_summaries);

    // resuming reuses the stored summary: the summary model is not called again
    let digest = back.pending_digests().unwrap()["c9"].clone();
    let done = runner.resume(&a, &back, Decisions::new().approve("c9", digest)).await.unwrap();
    assert_eq!(done.status, RunStatus::Completed);
    assert_eq!(summarizer.request_count(), 1);
    assert_eq!(model.request_count(), 2);
}
