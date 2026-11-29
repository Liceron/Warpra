//! The stream guard: `hold`, `chunked` and `passthrough` modes, conflict detection and
//! `guardrail_tripped.shown`.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use async_trait::async_trait;
use common::*;
use futures::StreamExt;
use nexura_agents::stream_guard::{StreamGuard, StreamGuardMode};
use nexura_agents::{Agent, DynGuardrail, GuardValue, Guardrail, GuardrailResult, Hooks, RunConfig, RunContext, RunEvent, RunEventType, Runner};
use nexura_core::{Message, ModelResponse, NexuraError, Result, StreamDelta, ToolCall};
use serde_json::{json, Value};

/// Replaces `from` by `to`; flags and counters for the stream guard.
struct Scrub {
    from: &'static str,
    to: &'static str,
    chunk_safe: bool,
    no_passthrough: bool,
    calls: AtomicUsize,
}

impl Scrub {
    fn new(from: &'static str, to: &'static str) -> Self {
        Self { from, to, chunk_safe: false, no_passthrough: false, calls: AtomicUsize::new(0) }
    }
}

#[async_trait]
impl Guardrail for Scrub {
    fn name(&self) -> String {
        "scrub".into()
    }
    async fn check(&self, _ctx: &RunContext, value: &GuardValue) -> Result<GuardrailResult> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let text = value.as_text();
        if text.contains(self.from) {
            Ok(GuardrailResult::rewritten(text.replace(self.from, self.to), json!({"rule": "scrub"})))
        } else {
            Ok(GuardrailResult::passed(json!({})))
        }
    }
    fn chunk_safe(&self) -> bool {
        self.chunk_safe
    }
    fn no_passthrough(&self) -> bool {
        self.no_passthrough
    }
}

/// Trips when the text contains `word`.
struct Trip(&'static str);

#[async_trait]
impl Guardrail for Trip {
    fn name(&self) -> String {
        "trip".into()
    }
    async fn check(&self, _ctx: &RunContext, value: &GuardValue) -> Result<GuardrailResult> {
        Ok(if value.as_text().contains(self.0) { GuardrailResult::tripped(json!({"rule": "trip"})) } else { GuardrailResult::passed(json!({})) })
    }
}

/// Rewrites every `x` to `y` once the text is long (so a window and the whole answer disagree).
struct Contradict;

#[async_trait]
impl Guardrail for Contradict {
    fn name(&self) -> String {
        "contradict".into()
    }
    async fn check(&self, _ctx: &RunContext, value: &GuardValue) -> Result<GuardrailResult> {
        let t = value.as_text();
        Ok(if t.chars().count() > 50 { GuardrailResult::rewritten(t.replace('x', "y"), json!({})) } else { GuardrailResult::passed(json!({})) })
    }
}

fn stream_of(text: &str, piece: usize) -> Turn {
    let chars: Vec<char> = text.chars().collect();
    let mut d: Vec<StreamDelta> = chars.chunks(piece).map(|c| StreamDelta::TextDelta { text: c.iter().collect() }).collect();
    d.push(StreamDelta::Finish { reason: Some("stop".into()), response_id: None, response_model: None });
    Turn::Stream(d)
}

fn agent(turns: Vec<Turn>, guard: impl Into<StreamGuard>, g: DynGuardrail) -> Agent {
    Agent::builder("guarded").model(ScriptedModel::new(turns)).stream_guard(guard).output_guardrail(g).build().unwrap()
}

fn streamed() -> RunConfig {
    RunConfig::default().streaming()
}

fn deltas(events: &[RunEvent]) -> Vec<String> {
    events.iter().filter(|e| e.kind == RunEventType::TextDelta).map(|e| e.data["text"].as_str().unwrap().to_string()).collect()
}

fn small() -> StreamGuard {
    StreamGuard::new(StreamGuardMode::Chunked).chunk_chars(40).overlap_chars(32)
}

async fn collect(runner: &Runner, agent: &Agent) -> (Vec<RunEvent>, Option<NexuraError>) {
    let mut events = Vec::new();
    let mut err = None;
    let mut s = runner.run_streamed_with(agent, "go", streamed());
    while let Some(item) = s.next().await {
        match item {
            Ok(e) => events.push(e),
            Err(e) => err = Some(e),
        }
    }
    (events, err)
}

fn started(events: &[RunEvent]) -> &RunEvent {
    events.iter().find(|e| e.kind == RunEventType::ModelStarted).unwrap()
}

// ------------------------------------------------------------------ hold and passthrough

#[tokio::test]
async fn hold_shows_no_unchecked_text_and_the_checked_answer_arrives_in_final_output() {
    let g: DynGuardrail = Arc::new(Scrub::new("secret", "[R]"));
    let a = agent(vec![stream_of("the secret is out", 5)], StreamGuardMode::Auto, g);
    let r = Runner::new().run_with(&a, "go", streamed()).await.unwrap();
    assert!(deltas(&r.events).is_empty());
    assert_eq!(started(&r.events).data["stream_guard"], json!("hold"));
    assert_eq!(r.final_output, "the [R] is out");
    assert_eq!(r.events_of(RunEventType::FinalOutput)[0].data["output"], json!("the [R] is out"));
}

#[tokio::test]
async fn passthrough_streams_then_checks_and_a_trip_says_text_was_shown() {
    let a = agent(vec![stream_of("this has BAD stuff", 6)], StreamGuardMode::Passthrough, Arc::new(Trip("BAD")));
    let (events, err) = collect(&Runner::new(), &a).await;
    assert!(matches!(err, Some(NexuraError::GuardrailTripwire { .. })));
    assert_eq!(deltas(&events).concat(), "this has BAD stuff", "passthrough shows the text first");
    assert!(started(&events).data.get("stream_guard").is_none(), "passthrough is not a gated mode");
    let tripped = events.iter().find(|e| e.kind == RunEventType::GuardrailTripped).unwrap();
    assert_eq!(tripped.data["stream_guard"], json!("passthrough"));
    assert_eq!(tripped.data["shown"], json!(true));
    assert_eq!(tripped.data["phase"], json!("final"));
    assert_eq!(events.last().unwrap().kind, RunEventType::RunFailed);
}

#[tokio::test]
async fn a_hold_trip_reports_that_nothing_was_shown() {
    let a = agent(vec![stream_of("this has BAD stuff", 6)], StreamGuardMode::Hold, Arc::new(Trip("BAD")));
    let (events, err) = collect(&Runner::new(), &a).await;
    assert!(err.is_some());
    assert!(deltas(&events).is_empty());
    let tripped = events.iter().find(|e| e.kind == RunEventType::GuardrailTripped).unwrap();
    assert_eq!((tripped.data["stream_guard"].clone(), tripped.data["shown"].clone()), (json!("hold"), json!(false)));
    // and a run that does not stream reports no mode
    let a = agent(vec![Turn::Resp(text("this has BAD stuff"))], StreamGuardMode::Hold, Arc::new(Trip("BAD")));
    let r = Runner::new().run(&a, "go").await;
    assert!(r.is_err());
}

struct PolicyHook(DynGuardrail);

#[async_trait]
impl Hooks for PolicyHook {
    fn output_guardrails(&self, _ctx: &RunContext, _agent: &Agent) -> Vec<DynGuardrail> {
        vec![self.0.clone()]
    }
}

#[tokio::test]
async fn guardrails_from_hooks_always_hold_even_when_the_agent_asks_for_passthrough() {
    let a = Agent::builder("plain").model(ScriptedModel::new(vec![stream_of("a policy checks this", 4)])).stream_guard(StreamGuardMode::Passthrough).build().unwrap();
    let runner = Runner::builder().hooks(Arc::new(PolicyHook(Arc::new(Scrub::new("policy", "[P]"))))).build().unwrap();
    let r = runner.run_with(&a, "go", streamed()).await.unwrap();
    assert!(deltas(&r.events).is_empty(), "a policy's guardrails are never streamed past");
    assert_eq!(started(&r.events).data["stream_guard"], json!("hold"));
    assert_eq!(r.final_output, "a [P] checks this");
}

#[tokio::test]
async fn a_guardrail_that_must_check_streamed_text_refuses_passthrough() {
    let g = Scrub { no_passthrough: true, ..Scrub::new("x", "y") };
    let a = agent(vec![stream_of("text", 2)], StreamGuardMode::Passthrough, Arc::new(g));
    let e = Runner::new().run_with(&a, "go", streamed()).await.unwrap_err();
    assert!(matches!(&e, NexuraError::Validation(m) if m.contains("stream_guard='passthrough'") && m.contains("'scrub'")), "{e}");
}

#[tokio::test]
async fn text_that_streamed_before_a_guardrail_appeared_fails_closed() {
    // a hook that contributes a guardrail only after the turn started
    struct Late(AtomicUsize, DynGuardrail);
    #[async_trait]
    impl Hooks for Late {
        fn output_guardrails(&self, _ctx: &RunContext, _agent: &Agent) -> Vec<DynGuardrail> {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                Vec::new()
            } else {
                vec![self.1.clone()]
            }
        }
    }
    let a = Agent::builder("plain").model(ScriptedModel::new(vec![stream_of("unchecked words", 4)])).build().unwrap();
    let runner = Runner::builder().hooks(Arc::new(Late(AtomicUsize::new(0), Arc::new(Scrub::new("a", "b"))))).build().unwrap();
    let (events, err) = collect(&runner, &a).await;
    assert!(matches!(&err, Some(NexuraError::GuardrailTripwire { guardrail, .. }) if guardrail == "stream_guard"), "{err:?}");
    assert_eq!(deltas(&events).concat(), "unchecked words");
    let tripped = events.iter().find(|e| e.kind == RunEventType::GuardrailTripped).unwrap();
    assert_eq!((tripped.data["guardrail"].clone(), tripped.data["stream_guard"].clone(), tripped.data["shown"].clone()), (json!("stream_guard"), json!("passthrough"), json!(true)));
    assert!(events.iter().any(|e| e.kind == RunEventType::GuardrailDecision && e.data["guardrail"] == json!("stream_guard") && e.data["action"] == json!("fail")));
}

// ------------------------------------------------------------------ chunked

#[tokio::test]
async fn chunked_scrubs_across_window_edges_and_shows_only_checked_text() {
    let raw = format!("{}SECRET{}", "A".repeat(70), "B".repeat(100));
    let g = Arc::new(Scrub::new("SECRET", "[R]"));
    let a = agent(vec![stream_of(&raw, 7)], small(), g.clone());
    let r = Runner::new().run_with(&a, "go", streamed()).await.unwrap();
    let expected = format!("{}[R]{}", "A".repeat(70), "B".repeat(100));
    assert_eq!(r.final_output, expected);
    let shown = deltas(&r.events);
    assert!(shown.len() >= 3, "text arrived in several checked pieces: {shown:?}");
    assert_eq!(shown.concat(), expected, "the shown text is the checked text, in order");
    assert!(!shown.concat().contains("SECRET"));
    assert!(r.events.iter().filter(|e| e.kind == RunEventType::TextDelta).all(|e| e.data["checked"] == json!(true)));
    assert_eq!(started(&r.events).data["stream_guard"], json!("chunked"));
    // the text deltas come before the final output, which repeats the whole checked answer
    let last_delta = r.events.iter().rposition(|e| e.kind == RunEventType::TextDelta).unwrap();
    let final_at = r.events.iter().position(|e| e.kind == RunEventType::FinalOutput).unwrap();
    assert!(last_delta < final_at);
    assert!(g.calls.load(Ordering::SeqCst) > 3, "windows plus the final check: {}", g.calls.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_chunked_trip_never_shows_the_blocked_window() {
    let raw = format!("{}BADWORD{}", "a".repeat(100), "z".repeat(100));
    let a = agent(vec![stream_of(&raw, 9)], small(), Arc::new(Trip("BADWORD")));
    let (events, err) = collect(&Runner::new(), &a).await;
    assert!(matches!(&err, Some(NexuraError::GuardrailTripwire { guardrail, .. }) if guardrail == "trip"), "{err:?}");
    let shown = deltas(&events).concat();
    assert!(!shown.is_empty() && shown.chars().all(|c| c == 'a'), "earlier windows were shown: {shown:?}");
    assert!(!shown.contains("BAD"));
    let tripped = events.iter().find(|e| e.kind == RunEventType::GuardrailTripped).unwrap();
    assert_eq!(tripped.data["phase"], json!("chunk"));
    assert_eq!(tripped.data["stream_guard"], json!("chunked"));
    assert_eq!(tripped.data["shown"], json!(true));
    assert!(tripped.data.values().all(|v| !v.to_string().contains("BADWORD")), "no content in the event");
    let kinds = event_kinds(&events);
    assert!(kinds.iter().position(|k| *k == RunEventType::GuardrailDecision).unwrap() < kinds.iter().position(|k| *k == RunEventType::GuardrailTripped).unwrap());
    assert_eq!(kinds.last(), Some(&RunEventType::RunFailed));
}

#[tokio::test]
async fn a_final_check_that_contradicts_shown_text_fails_closed() {
    let raw = "x".repeat(100);
    let a = agent(vec![stream_of(&raw, 10)], small(), Arc::new(Contradict));
    let (events, err) = collect(&Runner::new(), &a).await;
    assert!(matches!(&err, Some(NexuraError::GuardrailTripwire { guardrail, .. }) if guardrail == "stream_guard"), "{err:?}");
    assert_eq!(deltas(&events).concat(), "x".repeat(8), "only the first window's unchanged head was shown");
    let tripped = events.iter().find(|e| e.kind == RunEventType::GuardrailTripped).unwrap();
    assert_eq!((tripped.data["guardrail"].clone(), tripped.data["phase"].clone(), tripped.data["shown"].clone()), (json!("stream_guard"), json!("final"), json!(true)));
    let decision = events.iter().find(|e| e.kind == RunEventType::GuardrailDecision && e.data["guardrail"] == json!("stream_guard")).unwrap();
    assert_eq!(decision.data["action"], json!("fail"));
}

#[tokio::test]
async fn auto_chunks_when_every_guardrail_is_chunk_safe_and_holds_typed_output() {
    let g = Scrub { chunk_safe: true, ..Scrub::new("a", "b") };
    let a = agent(vec![stream_of("hello there", 3)], StreamGuardMode::Auto, Arc::new(g));
    let r = Runner::new().run_with(&a, "go", streamed()).await.unwrap();
    assert_eq!(started(&r.events).data["stream_guard"], json!("chunked"));
    assert_eq!(deltas(&r.events).concat(), "hello there", "the short reply is shown after the whole answer passed");
    // an output schema always holds
    let g = Scrub { chunk_safe: true, ..Scrub::new("zzz", "b") };
    let typed = Agent::builder("typed")
        .model(ScriptedModel::new(vec![stream_of("{\"n\": 1}", 3)]))
        .output_schema(json!({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}))
        .stream_guard(StreamGuardMode::Chunked)
        .output_guardrail(Arc::new(g))
        .build()
        .unwrap();
    let r = Runner::new().run_with(&typed, "go", streamed()).await.unwrap();
    assert_eq!(started(&r.events).data["stream_guard"], json!("hold"));
    assert!(deltas(&r.events).is_empty());
    assert_eq!(r.output, json!({"n": 1}));
}

#[tokio::test]
async fn after_max_windows_the_rest_is_held_until_the_final_check() {
    let raw = "q".repeat(200);
    let guard = small().max_windows(1);
    let a = agent(vec![stream_of(&raw, 10)], guard, Arc::new(Scrub::new("zzz", "b")));
    let r = Runner::new().run_with(&a, "go", streamed()).await.unwrap();
    let shown = deltas(&r.events);
    assert_eq!(shown.first().map(|s| s.chars().count()), Some(8), "one checked window, then nothing until the end");
    assert_eq!(shown.concat(), raw);
    assert_eq!(shown.len(), 2, "the held rest is shown once, after the final check: {shown:?}");
    let last_delta = r.events.iter().rposition(|e| e.kind == RunEventType::TextDelta).unwrap();
    let final_at = r.events.iter().position(|e| e.kind == RunEventType::FinalOutput).unwrap();
    assert!(last_delta < final_at);
}

#[tokio::test]
async fn chunked_offsets_are_characters_not_bytes() {
    let raw = format!("{}\u{1f600}{}", "\u{e9}".repeat(60), "\u{fb01}".repeat(60));
    let a = agent(vec![stream_of(&raw, 5)], small(), Arc::new(Scrub::new("zzz", "b")));
    let r = Runner::new().run_with(&a, "go", streamed()).await.unwrap();
    assert_eq!(deltas(&r.events).concat(), raw);
    assert_eq!(r.final_output, raw);
}

#[tokio::test]
async fn text_written_before_tool_calls_is_checked_and_shown_after_the_check() {
    let call = ToolCall::new("1", "lookup", json!({}));
    let first = ModelResponse { message: Message::assistant_tool_calls(Some("let me look up the secret value".into()), vec![call]), usage: None, finish_reason: Some("tool_calls".into()), response_id: None, response_model: None };
    let model = ScriptedModel::new(vec![Turn::Resp(first), stream_of("all done", 4)]);
    let a = Agent::builder("g").model(model).tool(pure_tool("lookup", "found")).stream_guard(small()).output_guardrail(Arc::new(Scrub::new("secret", "[R]"))).build().unwrap();
    let r = Runner::new().run_with(&a, "go", streamed()).await.unwrap();
    assert_eq!(r.final_output, "all done");
    let shown = deltas(&r.events).concat();
    assert!(shown.contains("let me look up the [R] value"), "{shown}");
    assert!(!shown.contains("secret"));
    // what is kept in the transcript is the checked text
    assert!(r.messages.iter().any(|m| m.text() == "let me look up the [R] value"));
}

#[test]
fn the_agent_validates_its_stream_guard() {
    let model = ScriptedModel::new(vec![]);
    assert!(Agent::builder("a").model(model.clone()).stream_guard(StreamGuard::new(StreamGuardMode::Chunked).chunk_chars(0)).build().is_err());
    assert!(Agent::builder("a").model(model.clone()).stream_guard(StreamGuard::default().overlap_chars(10)).build().is_err());
    let ok = Agent::builder("a").model(model).stream_guard(StreamGuardMode::Hold).build().unwrap();
    assert_eq!(ok.stream_guard().mode, StreamGuardMode::Hold);
    let _ = Value::Null;
}
