//! Journaled guardrail verdicts and policy decision events.
//!
//! A model-based guardrail verdict (an LLM judge, a safety model) is not deterministic: asking
//! again after a crash could allow a call that was blocked before, and it costs money again. A
//! guardrail therefore records every model-based verdict under a key made of the policy digest,
//! the rule, the check, the stage, the agent, the tool (name and origin), the step it belongs to
//! with the call's occurrence in the model's reply, and a digest of the exact text judged
//! ([`verdict_key`]), and looks the key up before it asks the model again. The record keeps those
//! parts too: a stored verdict is reused only when every part matches exactly
//! ([`recorded_verdict`]); otherwise the check runs again.
//!
//! Inside a [`Runner`](crate::Runner) the verdicts live in the run ([`RunContext::verdicts`]) and,
//! for a durable run with a journal-capable checkpoint store, in the run's execution journal:
//! [`record_verdict`] commits the verdict (a fenced journal write, like every other one)
//! *before* the caller acts on it, so a recovered or resumed run finds it and does not call the
//! model again. A changed text is a different key and is checked afresh. Outside a `Runner` both
//! functions do nothing.
//!
//! [`journaled_guardrail`] wraps any guardrail with this protocol. [`emit_decision`] sends a
//! `guardrail_decision` run event from a hook or guardrail, so a policy's decisions show up next to
//! the agent's own guardrail decisions; the record must already be redacted
//! ([`decision_record`](crate::guardrails::decision_record)).

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use nexura_core::canonical::sha256_hex;
use nexura_core::{Result, Role};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};

use crate::context::RunContext;
use crate::durable::{call_step_key, AgentJournal};
use crate::guardrails::{DynGuardrail, GuardValue, Guardrail, GuardrailResult};

/// Where the verdicts live in the journal's run state.
pub const GUARD_VERDICTS_KEY: &str = "guard_verdicts";
/// Insertion order of the verdicts (oldest is dropped first).
const ORDER_KEY: &str = "guard_verdict_order";
/// Verdicts kept per run (oldest dropped first); recovery only replays the current batch.
pub const MAX_VERDICTS: usize = 256;
/// Name of the custom event that carries a decision record (turned into `guardrail_decision`).
pub(crate) const DECISION_EVENT: &str = "__nexura_guardrail_decision__";

/// Every part a journaled verdict is bound to.
#[derive(Debug, Clone, Default)]
pub struct VerdictParts {
    /// Digest of the policy (or guardrail configuration) that judges.
    pub policy_digest: String,
    /// Rule id inside the policy.
    pub rule_id: String,
    /// Which check of the rule.
    pub check: String,
    /// `input`, `output`, `tool_input` or `tool_output` (or a model stage name).
    pub stage: String,
    /// The step the check belongs to ([`step_ref`]).
    pub step: String,
    /// The exact text judged.
    pub text: String,
    /// Active agent name.
    pub agent: Option<String>,
    /// Tool name for tool stages.
    pub tool: Option<String>,
    /// Tool origin for tool stages.
    pub origin: Option<String>,
    /// Which of several same-id calls of one reply this is ([`occurrence`]).
    pub occurrence: usize,
}

fn py_ascii_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                        let mut buf = [0u16; 2];
                        for unit in c.encode_utf16(&mut buf) {
                            out.push_str(&format!("\\u{unit:04x}"));
                        }
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Value::Array(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_ascii_json(x, out);
            }
            out.push(']');
        }
        Value::Object(m) => {
            let sorted: BTreeMap<&String, &Value> = m.iter().collect();
            out.push('{');
            for (i, (k, x)) in sorted.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_ascii_json(&Value::String(k.clone()), out);
                out.push_str(": ");
                py_ascii_json(x, out);
            }
            out.push('}');
        }
    }
}

/// Every part a journaled verdict is bound to, as JSON (stored with the verdict, compared on
/// reuse). The text is represented by its SHA-256.
pub fn verdict_identity(p: &VerdictParts) -> Value {
    json!({
        "policy_digest": p.policy_digest,
        "rule_id": p.rule_id,
        "check": p.check,
        "stage": p.stage,
        "step": p.step,
        "occurrence": p.occurrence,
        "agent": p.agent,
        "tool": p.tool,
        "origin": p.origin,
        "text_sha256": sha256_hex(p.text.as_bytes()),
    })
}

/// SHA-256 (hex) of the identity serialized like Python's `json.dumps(identity, sort_keys=True)`.
pub fn verdict_key(p: &VerdictParts) -> String {
    let mut s = String::new();
    py_ascii_json(&verdict_identity(p), &mut s);
    sha256_hex(s.as_bytes())
}

/// The step a check belongs to: `input`, `final`, `turn:<n>/model` for model stages, or the tool
/// call's first step key `turn:<n>/call:<id>` for tool stages.
pub fn step_ref(ctx: &RunContext, stage: &str) -> String {
    match stage {
        "input" => "input".into(),
        "output" => "final".into(),
        "tool_input" | "tool_output" if ctx.tool_call_id.is_some() => call_step_key(ctx.turn, ctx.tool_call_id.as_deref().unwrap_or_default(), 1),
        _ => format!("turn:{}/model", ctx.turn),
    }
}

/// Inside a tool call: how many earlier calls of the latest model reply share this call's id (the
/// model chooses ids and may repeat one), else 0.
pub fn occurrence(ctx: &RunContext) -> usize {
    let (Some(id), Some(name)) = (&ctx.tool_call_id, &ctx.tool_name) else { return 0 };
    for m in ctx.messages.iter().rev() {
        if m.role != Role::Assistant || m.tool_calls.is_empty() {
            continue;
        }
        let same: Vec<_> = m.tool_calls.iter().filter(|c| c.id == *id).collect();
        return same.iter().position(|c| c.name == *name).unwrap_or(0);
    }
    0
}

/// The verdicts of one run: in memory, and in the run's journal when it has one.
#[derive(Default)]
pub struct RunVerdicts {
    local: Mutex<Vec<(String, Value)>>,
    journal: Mutex<Option<Arc<AgentJournal>>>,
}

impl std::fmt::Debug for RunVerdicts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunVerdicts").field("local", &self.local.lock().len()).finish()
    }
}

impl RunVerdicts {
    /// An empty store with no journal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach the run's journal. Verdicts recorded before it existed are written with its next
    /// commit.
    pub async fn set_journal(&self, journal: Arc<AgentJournal>) {
        *self.journal.lock() = Some(journal.clone());
        let pending = self.pending();
        if !pending.is_empty() {
            merge_into_journal(&journal, &pending).await;
        }
    }

    fn journal(&self) -> Option<Arc<AgentJournal>> {
        self.journal.lock().clone()
    }

    /// The recorded verdict for `key` (a copy), or `None`.
    pub async fn get(&self, key: &str) -> Option<Value> {
        if let Some((_, v)) = self.local.lock().iter().find(|(k, _)| k == key) {
            return Some(v.clone());
        }
        let journal = self.journal()?;
        journal.state_get(GUARD_VERDICTS_KEY).await?.get(key).filter(|v| v.is_object()).cloned()
    }

    /// Verdicts recorded in this process, oldest first.
    pub fn pending(&self) -> Vec<(String, Value)> {
        self.local.lock().clone()
    }

    /// Keep `record`; with a journal, commit it before returning (fenced). A lost lease is an
    /// error: the caller must not act on an unrecorded verdict of a run it no longer owns.
    pub async fn put(&self, key: &str, record: Value) -> Result<()> {
        {
            let mut local = self.local.lock();
            local.retain(|(k, _)| k != key);
            local.push((key.to_string(), record.clone()));
            while local.len() > MAX_VERDICTS {
                local.remove(0);
            }
        }
        let Some(journal) = self.journal() else { return Ok(()) };
        merge_into_journal(&journal, &[(key.to_string(), record)]).await;
        journal.commit_state(json!({"type": "guard_verdict", "key": key})).await
    }
}

/// Put verdicts in the journal's state (written with its next commit).
async fn merge_into_journal(journal: &AgentJournal, verdicts: &[(String, Value)]) {
    let mut map: Map<String, Value> = journal.state_get(GUARD_VERDICTS_KEY).await.and_then(|v| v.as_object().cloned()).unwrap_or_default();
    let mut order: Vec<String> = journal.state_get(ORDER_KEY).await.and_then(|v| v.as_array().cloned()).map(|a| a.into_iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    for (k, v) in verdicts {
        map.insert(k.clone(), v.clone());
        order.retain(|o| o != k);
        order.push(k.clone());
    }
    while order.len() > MAX_VERDICTS {
        let oldest = order.remove(0);
        map.remove(&oldest);
    }
    journal.state_set(GUARD_VERDICTS_KEY, Value::Object(map)).await;
    journal.state_set(ORDER_KEY, json!(order)).await;
}

/// The verdict recorded for `key` in this run (or its journal), else `None`. With `identity`
/// ([`verdict_identity`]) a record is returned only when the identity stored with it is exactly
/// equal: anything else (a missing, older or different identity) counts as no record.
pub async fn recorded_verdict(ctx: &RunContext, key: &str, identity: Option<&Value>) -> Option<Value> {
    let found = ctx.verdicts().get(key).await?;
    match identity {
        None => Some(found),
        Some(id) => (found.get("identity") == Some(id)).then_some(found),
    }
}

/// Record a verdict for `key`; `true` when the run keeps it. With a durable journal the verdict is
/// committed before this returns.
pub async fn record_verdict(ctx: &RunContext, key: &str, record: Value) -> Result<bool> {
    ctx.verdicts().put(key, record).await?;
    Ok(true)
}

/// Send a redacted decision record as a `guardrail_decision` run event (at the run's next step,
/// or while a tool batch runs). Outside a run nothing is sent.
pub fn emit_decision(ctx: &RunContext, record: Map<String, Value>) {
    let _ = ctx.emit(DECISION_EVENT, Value::Object(record));
}

/// How a [`journaled_guardrail`] is identified in the journal.
#[derive(Debug, Clone)]
pub struct JournalSpec {
    /// Digest of the policy or guardrail configuration; changing it makes old verdicts unusable.
    pub policy_digest: String,
    /// Rule id.
    pub rule_id: String,
    /// Check name.
    pub check: String,
    /// `input`, `output`, `tool_input` or `tool_output`: the stage the guardrail is installed at.
    pub stage: String,
}

struct Journaled {
    inner: DynGuardrail,
    spec: JournalSpec,
}

/// Wrap `inner` so that its verdict is journaled: the first check records the result before the
/// run acts on it, and a resumed or recovered run that meets the same text at the same step reuses
/// it without calling `inner` again. Errors are never recorded.
pub fn journaled_guardrail(inner: DynGuardrail, spec: JournalSpec) -> DynGuardrail {
    Arc::new(Journaled { inner, spec })
}

fn result_to_value(r: &GuardrailResult) -> Value {
    json!({"tripwire": r.tripwire, "info": r.info, "replacement": r.replacement, "rejection": r.rejection})
}

fn result_from_value(v: &Value) -> GuardrailResult {
    let mut info = v.get("info").cloned().unwrap_or(Value::Null);
    if let Some(o) = info.as_object_mut() {
        o.insert("cached".into(), Value::Bool(true));
    } else if info.is_null() {
        info = json!({"cached": true});
    }
    GuardrailResult {
        tripwire: v.get("tripwire").and_then(Value::as_bool).unwrap_or(false),
        info,
        replacement: v.get("replacement").and_then(Value::as_str).map(str::to_string),
        rejection: v.get("rejection").and_then(Value::as_str).map(str::to_string),
    }
}

#[async_trait]
impl Guardrail for Journaled {
    fn name(&self) -> String {
        self.inner.name()
    }
    fn chunk_safe(&self) -> bool {
        self.inner.chunk_safe()
    }
    fn no_passthrough(&self) -> bool {
        self.inner.no_passthrough()
    }
    async fn check(&self, ctx: &RunContext, value: &GuardValue) -> Result<GuardrailResult> {
        let parts = VerdictParts {
            policy_digest: self.spec.policy_digest.clone(),
            rule_id: self.spec.rule_id.clone(),
            check: self.spec.check.clone(),
            stage: self.spec.stage.clone(),
            step: step_ref(ctx, &self.spec.stage),
            text: value.as_text(),
            agent: Some(ctx.agent_name.clone()),
            tool: ctx.tool_name.clone(),
            origin: ctx.tool.as_ref().map(|t| t.origin.clone()),
            occurrence: occurrence(ctx),
        };
        let identity = verdict_identity(&parts);
        let key = verdict_key(&parts);
        if let Some(found) = recorded_verdict(ctx, &key, Some(&identity)).await {
            if let Some(r) = found.get("result") {
                return Ok(result_from_value(r));
            }
        }
        let result = self.inner.check(ctx, value).await?;
        record_verdict(ctx, &key, json!({"identity": identity, "result": result_to_value(&result)})).await?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> VerdictParts {
        VerdictParts {
            policy_digest: "d".into(),
            rule_id: "r".into(),
            check: "c".into(),
            stage: "input".into(),
            step: "input".into(),
            text: "hello".into(),
            agent: Some("a".into()),
            ..Default::default()
        }
    }

    #[test]
    fn the_key_binds_every_part() {
        let base = verdict_key(&parts());
        assert_eq!(base.len(), 64);
        assert_eq!(base, verdict_key(&parts()), "deterministic");
        let mut p = parts();
        p.text = "hello!".into();
        assert_ne!(base, verdict_key(&p), "a changed text is a different key");
        for tweak in [
            |p: &mut VerdictParts| p.policy_digest = "d2".into(),
            |p: &mut VerdictParts| p.rule_id = "r2".into(),
            |p: &mut VerdictParts| p.check = "c2".into(),
            |p: &mut VerdictParts| p.stage = "output".into(),
            |p: &mut VerdictParts| p.step = "final".into(),
            |p: &mut VerdictParts| p.agent = Some("b".into()),
            |p: &mut VerdictParts| p.tool = Some("t".into()),
            |p: &mut VerdictParts| p.origin = Some("o".into()),
            |p: &mut VerdictParts| p.occurrence = 1,
        ] {
            let mut p = parts();
            tweak(&mut p);
            assert_ne!(base, verdict_key(&p));
        }
    }

    #[test]
    fn the_identity_serialization_is_python_compatible() {
        let mut s = String::new();
        py_ascii_json(&json!({"b": "caf\u{e9}", "a": [1, null, true], "c": "\u{1f600}"}), &mut s);
        assert_eq!(s, "{\"a\": [1, null, true], \"b\": \"caf\\u00e9\", \"c\": \"\\ud83d\\ude00\"}");
    }

    #[test]
    fn step_and_occurrence() {
        let mut ctx = RunContext::new("r", "a");
        ctx.turn = 3;
        assert_eq!(step_ref(&ctx, "input"), "input");
        assert_eq!(step_ref(&ctx, "output"), "final");
        assert_eq!(step_ref(&ctx, "model_input"), "turn:3/model");
        let tool_ctx = ctx.for_tool("c1", "t", 0, "k".into(), vec![], None);
        assert_eq!(step_ref(&tool_ctx, "tool_input"), "turn:3/call:c1");
        assert_eq!(occurrence(&ctx), 0);
    }

    #[tokio::test]
    async fn verdicts_are_kept_in_the_run_and_pruned() {
        let v = RunVerdicts::new();
        assert!(v.get("k").await.is_none());
        v.put("k", json!({"identity": 1})).await.unwrap();
        assert_eq!(v.get("k").await, Some(json!({"identity": 1})));
        for i in 0..MAX_VERDICTS + 5 {
            v.put(&format!("n{i}"), json!({})).await.unwrap();
        }
        assert!(v.get("k").await.is_none(), "the oldest verdicts are dropped first");
        assert!(v.get(&format!("n{}", MAX_VERDICTS + 4)).await.is_some());
        assert_eq!(v.pending().len(), MAX_VERDICTS);
    }

    #[tokio::test]
    async fn recorded_verdict_requires_the_exact_identity() {
        let ctx = RunContext::new("r", "a");
        let id = verdict_identity(&parts());
        let key = verdict_key(&parts());
        assert!(record_verdict(&ctx, &key, json!({"identity": id, "result": {}})).await.unwrap());
        assert!(recorded_verdict(&ctx, &key, Some(&id)).await.is_some());
        assert!(recorded_verdict(&ctx, &key, None).await.is_some());
        let mut other = parts();
        other.agent = Some("b".into());
        assert!(recorded_verdict(&ctx, &key, Some(&verdict_identity(&other))).await.is_none(), "a different identity is no record");
    }

    #[tokio::test]
    async fn a_wrapped_guardrail_is_asked_once_per_key() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = Arc::new(AtomicUsize::new(0));
        let c = calls.clone();
        let judge = crate::guardrails::guardrail_sync("judge", move |_, v| {
            c.fetch_add(1, Ordering::SeqCst);
            if v.as_text().contains("bad") {
                GuardrailResult::tripped(json!({"rule": "judge"}))
            } else {
                GuardrailResult::passed(json!({}))
            }
        });
        let g = journaled_guardrail(judge, JournalSpec { policy_digest: "d".into(), rule_id: "r".into(), check: "c".into(), stage: "input".into() });
        let ctx = RunContext::new("r", "a");
        assert!(!g.check(&ctx, &GuardValue::Text("fine".into())).await.unwrap().tripwire);
        let again = g.check(&ctx, &GuardValue::Text("fine".into())).await.unwrap();
        assert!(!again.tripwire);
        assert_eq!(again.info["cached"], json!(true));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(g.check(&ctx, &GuardValue::Text("bad text".into())).await.unwrap().tripwire);
        assert!(g.check(&ctx, &GuardValue::Text("bad text".into())).await.unwrap().tripwire, "a blocked text stays blocked");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
}
