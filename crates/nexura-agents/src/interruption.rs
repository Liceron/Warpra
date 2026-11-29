//! Human-in-the-loop: [`RunInterruption`] (a paused run as portable JSON), digests, HMAC
//! signing, and the [`Decisions`] a reviewer passes to `Runner::resume`.

use std::collections::BTreeMap;

use hmac::{Hmac, Mac};
use nexura_core::canonical::{canonical_digest, canonical_json};
use nexura_core::{Message, NexuraError, Result, ToolCall, Usage};
use serde_json::{json, Map, Value};
use sha2::Sha256;

use crate::durable::ResolvedOutcome;
use crate::events::now_secs;
use crate::session::{deserialize_session, message_to_value, serialize_session};

type HmacSha256 = Hmac<Sha256>;

/// A run paused before tool calls that need approval (or an `ask_user` question).
///
/// Persist with [`to_json`](Self::to_json) and continue later (even in another process) with
/// `Runner::resume`. Unsigned JSON belongs in trusted server-side storage; configure a signing
/// secret on the runner to authenticate interruptions that travel through untrusted hands.
#[derive(Debug, Clone, PartialEq)]
pub struct RunInterruption {
    /// Run id.
    pub run_id: String,
    /// Name of the agent that *started* the run.
    pub agent_name: String,
    /// Transcript at the pause (ends with the assistant message holding the tool calls).
    pub messages: Vec<Message>,
    /// Calls that wait for a decision.
    pub pending: Vec<ToolCall>,
    /// Usage so far.
    pub usage: Usage,
    /// Model turns so far.
    pub turn: u32,
    /// Completed tool calls so far.
    pub tool_calls_count: u32,
    /// Session id, when the run uses a session store.
    pub session_id: Option<String>,
    /// Session revision observed at run start.
    pub expected_revision: i64,
    /// Model requests so far (so `request_limit` survives resume).
    pub requests: u64,
    /// Recalled memory block (reserved for the memory subsystem).
    pub memory_block: String,
    /// Agent waiting for the decision (`None` = the starting agent).
    pub active_agent: Option<String>,
    /// Agents that have been active, in order.
    pub agent_path: Vec<String>,
    /// Handoffs so far.
    pub handoffs_count: u32,
    /// The starting agent's system message (kept for storage).
    pub root_system: Option<Message>,
    /// `None`, `"outcome_unknown_after_crash"` or `"effect_not_applied"` (durable recovery).
    pub reason: Option<String>,
    /// A handoff chosen but not yet applied (`{"tool_call_id", "reason"}`).
    pub pending_handoff: Option<Value>,
    /// `RunContext.state` at the pause.
    pub state: Map<String, Value>,
    /// Pending calls that are `ask_user` questions.
    pub question_ids: Vec<String>,
    /// Usage per agent.
    pub usage_by_agent: BTreeMap<String, Usage>,
    /// Usage per model.
    pub usage_by_model: BTreeMap<String, Usage>,
    /// Run tags.
    pub tags: Vec<String>,
    /// Run metadata.
    pub metadata: Map<String, Value>,
    /// Output-retry attempts used.
    pub output_attempts: u32,
    /// Index in the transcript where the active agent took over.
    pub agent_started_at: usize,
    /// Unique id of this pause.
    pub interruption_id: String,
    /// Expiry (unix seconds).
    pub expires_at: f64,
    /// Hex HMAC-SHA256 of the canonical envelope, when the runner has a signing secret.
    pub signature: Option<String>,
    /// `{call_id: action_digest}` at pause time.
    pub action_digests: BTreeMap<String, String>,
    /// Trusted effect targets for scoped tools, bound into digests.
    pub tool_scopes: BTreeMap<String, String>,
    /// Summaries cached by `compact_context` (`digest -> summary note`), so a resumed or
    /// recovered run reuses them instead of calling the summary model again.
    pub compaction_summaries: BTreeMap<String, String>,
    /// Process-local provenance (never serialized): the canonical envelope when this object was
    /// produced by a runner in this process.
    pub(crate) trusted_payload: Provenance,
}

/// Process-local provenance marker; ignored by equality and `Debug` so round-tripped copies
/// compare equal and the envelope text never leaks into logs.
#[derive(Clone, Default)]
pub(crate) struct Provenance(pub Option<String>);

impl PartialEq for Provenance {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for Provenance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() { "<trusted>" } else { "<none>" })
    }
}

fn usage_value(u: &Usage) -> Value {
    serde_json::to_value(u).unwrap_or(Value::Null)
}

fn usage_from(v: &Value) -> Usage {
    serde_json::from_value(v.clone()).unwrap_or_default()
}

impl RunInterruption {
    /// A fresh interruption with default bookkeeping (new id, 1 hour expiry).
    pub fn new(run_id: impl Into<String>, agent_name: impl Into<String>, messages: Vec<Message>, pending: Vec<ToolCall>) -> Self {
        Self {
            run_id: run_id.into(),
            agent_name: agent_name.into(),
            messages,
            pending,
            usage: Usage::default(),
            turn: 0,
            tool_calls_count: 0,
            session_id: None,
            expected_revision: 0,
            requests: 0,
            memory_block: String::new(),
            active_agent: None,
            agent_path: Vec::new(),
            handoffs_count: 0,
            root_system: None,
            reason: None,
            pending_handoff: None,
            state: Map::new(),
            question_ids: Vec::new(),
            usage_by_agent: BTreeMap::new(),
            usage_by_model: BTreeMap::new(),
            tags: Vec::new(),
            metadata: Map::new(),
            output_attempts: 0,
            agent_started_at: 0,
            interruption_id: uuid::Uuid::new_v4().to_string(),
            expires_at: ((now_secs() + 3600.0) * 1000.0).round() / 1000.0,
            signature: None,
            action_digests: BTreeMap::new(),
            tool_scopes: BTreeMap::new(),
            compaction_summaries: BTreeMap::new(),
            trusted_payload: Provenance(None),
        }
    }

    /// `sha256(canonical_json({"tool", "arguments", ["scope"]}))`: the effect hash.
    pub fn action_digest(call: &ToolCall, scope: Option<&str>) -> Result<String> {
        let mut m = Map::new();
        m.insert("tool".into(), call.name.clone().into());
        m.insert("arguments".into(), call.arguments.clone());
        if let Some(s) = scope {
            m.insert("scope".into(), s.into());
        }
        canonical_digest(&Value::Object(m))
    }

    /// Occurrence-bound digest a reviewer returns: binds run id, this interruption id and the
    /// action. A decision for another pause is refused even for identical arguments.
    pub fn decision_digest(&self, call: &ToolCall) -> Result<String> {
        let action = Self::action_digest(call, self.tool_scopes.get(&call.id).map(String::as_str))?;
        canonical_digest(&json!({"run_id": self.run_id, "approval_id": self.interruption_id, "action_digest": action}))
    }

    /// `{call_id: decision_digest}` for every pending call. Review these and return them in
    /// [`Decisions::approve`].
    pub fn pending_digests(&self) -> Result<BTreeMap<String, String>> {
        self.pending.iter().map(|c| Ok((c.id.clone(), self.decision_digest(c)?))).collect()
    }

    /// Pending `ask_user` questions: `[{"id": call_id, "question": text}]`.
    pub fn questions(&self) -> Vec<(String, String)> {
        self.pending
            .iter()
            .filter(|c| self.question_ids.contains(&c.id))
            .map(|c| (c.id.clone(), c.arguments.get("question").and_then(Value::as_str).unwrap_or_default().to_string()))
            .collect()
    }

    /// `"effect_unknown"` after a crash that may have executed the calls, else `"approval"`.
    pub fn pause_reason(&self) -> &'static str {
        if self.reason.as_deref() == Some("outcome_unknown_after_crash") {
            "effect_unknown"
        } else {
            "approval"
        }
    }

    /// The JSON object form (`schema_version = 1`).
    pub fn to_value(&self) -> Result<Value> {
        let mut m = Map::new();
        m.insert("schema_version".into(), 1.into());
        m.insert("interruption_id".into(), self.interruption_id.clone().into());
        m.insert("expires_at".into(), json!(self.expires_at));
        m.insert("signature".into(), self.signature.clone().map(Value::from).unwrap_or(Value::Null));
        m.insert("action_digests".into(), json!(self.action_digests));
        if !self.tool_scopes.is_empty() {
            m.insert("tool_scopes".into(), json!(self.tool_scopes));
        }
        if !self.compaction_summaries.is_empty() {
            m.insert("compaction_summaries".into(), json!(self.compaction_summaries));
        }
        m.insert("run_id".into(), self.run_id.clone().into());
        m.insert("agent_name".into(), self.agent_name.clone().into());
        m.insert("transcript".into(), serialize_session(&self.run_id, 0, &self.messages, None)?.into());
        m.insert(
            "pending".into(),
            Value::Array(self.pending.iter().map(|c| json!({"id": c.id, "name": c.name, "arguments": c.arguments})).collect()),
        );
        m.insert("usage".into(), usage_value(&self.usage));
        m.insert("turn".into(), self.turn.into());
        m.insert("tool_calls_count".into(), self.tool_calls_count.into());
        m.insert("session_id".into(), self.session_id.clone().map(Value::from).unwrap_or(Value::Null));
        m.insert("expected_revision".into(), self.expected_revision.into());
        m.insert("requests".into(), self.requests.into());
        m.insert("memory_block".into(), self.memory_block.clone().into());
        m.insert("active_agent".into(), self.active_agent.clone().map(Value::from).unwrap_or(Value::Null));
        m.insert("agent_path".into(), json!(self.agent_path));
        m.insert("handoffs_count".into(), self.handoffs_count.into());
        m.insert("reason".into(), self.reason.clone().map(Value::from).unwrap_or(Value::Null));
        m.insert("pending_handoff".into(), self.pending_handoff.clone().unwrap_or(Value::Null));
        m.insert("state".into(), Value::Object(self.state.clone()));
        m.insert("question_ids".into(), json!(self.question_ids));
        m.insert("usage_by_agent".into(), Value::Object(self.usage_by_agent.iter().map(|(k, v)| (k.clone(), usage_value(v))).collect()));
        m.insert("usage_by_model".into(), Value::Object(self.usage_by_model.iter().map(|(k, v)| (k.clone(), usage_value(v))).collect()));
        m.insert("tags".into(), json!(self.tags));
        m.insert("metadata".into(), Value::Object(self.metadata.clone()));
        m.insert("output_attempts".into(), self.output_attempts.into());
        m.insert("agent_started_at".into(), self.agent_started_at.into());
        m.insert(
            "root_system".into(),
            match &self.root_system {
                Some(s) => serialize_session(&self.run_id, 0, std::slice::from_ref(s), None)?.into(),
                None => Value::Null,
            },
        );
        Ok(Value::Object(m))
    }

    /// Serialize to JSON text.
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(&self.to_value()?).map_err(|e| NexuraError::Serialization(e.to_string()))
    }

    /// Rebuild from [`to_json`](Self::to_json) output. Rejects other schema versions. Missing
    /// optional fields take defaults (old payloads still load). The result carries no process
    /// provenance, so approving it needs a signature, a store, or explicit digests.
    pub fn from_json(data: &str) -> Result<Self> {
        let raw: Value = serde_json::from_str(data).map_err(|e| NexuraError::Serialization(format!("invalid interruption JSON: {e}")))?;
        Self::from_value(&raw)
    }

    /// Rebuild from the JSON object form.
    pub fn from_value(raw: &Value) -> Result<Self> {
        let bad = |m: &str| NexuraError::Serialization(m.to_string());
        if raw.get("schema_version").and_then(Value::as_i64) != Some(1) {
            let shown = raw.get("schema_version").map(crate::json_schema::py_repr).unwrap_or_else(|| "None".into());
            return Err(NexuraError::Validation(format!("Unsupported interruption schema {shown}.")));
        }
        let s = |k: &str| raw.get(k).and_then(Value::as_str).map(str::to_string);
        let req = |k: &str| s(k).ok_or_else(|| bad(&format!("interruption is missing '{k}'")));
        let (_, _, messages) = deserialize_session(&req("transcript")?)?;
        let pending = raw
            .get("pending")
            .and_then(Value::as_array)
            .ok_or_else(|| bad("interruption is missing 'pending'"))?
            .iter()
            .map(|c| {
                Ok(ToolCall::new(
                    c.get("id").and_then(Value::as_str).ok_or_else(|| bad("pending call without id"))?,
                    c.get("name").and_then(Value::as_str).ok_or_else(|| bad("pending call without name"))?,
                    c.get("arguments").cloned().unwrap_or_else(|| json!({})),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let strs = |k: &str| -> Vec<String> {
            raw.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default()
        };
        let smap = |k: &str| -> BTreeMap<String, String> {
            raw.get(k)
                .and_then(Value::as_object)
                .map(|o| o.iter().filter_map(|(a, b)| b.as_str().map(|b| (a.clone(), b.to_string()))).collect())
                .unwrap_or_default()
        };
        let umap = |k: &str| -> BTreeMap<String, Usage> {
            raw.get(k).and_then(Value::as_object).map(|o| o.iter().map(|(a, b)| (a.clone(), usage_from(b))).collect()).unwrap_or_default()
        };
        let num = |k: &str| raw.get(k).and_then(Value::as_i64).unwrap_or(0);
        let root_system = match s("root_system") {
            Some(t) => deserialize_session(&t)?.2.into_iter().next(),
            None => None,
        };
        Ok(Self {
            run_id: req("run_id")?,
            agent_name: req("agent_name")?,
            messages,
            pending,
            usage: raw.get("usage").map(usage_from).unwrap_or_default(),
            turn: num("turn") as u32,
            tool_calls_count: num("tool_calls_count") as u32,
            session_id: s("session_id"),
            expected_revision: num("expected_revision"),
            requests: num("requests") as u64,
            memory_block: s("memory_block").unwrap_or_default(),
            active_agent: s("active_agent"),
            agent_path: strs("agent_path"),
            handoffs_count: num("handoffs_count") as u32,
            root_system,
            reason: s("reason"),
            pending_handoff: raw.get("pending_handoff").filter(|v| !v.is_null()).cloned(),
            state: raw.get("state").and_then(Value::as_object).cloned().unwrap_or_default(),
            question_ids: strs("question_ids"),
            usage_by_agent: umap("usage_by_agent"),
            usage_by_model: umap("usage_by_model"),
            tags: strs("tags"),
            metadata: raw.get("metadata").and_then(Value::as_object).cloned().unwrap_or_default(),
            output_attempts: num("output_attempts") as u32,
            agent_started_at: num("agent_started_at") as usize,
            interruption_id: s("interruption_id").unwrap_or_default(),
            expires_at: raw.get("expires_at").and_then(Value::as_f64).unwrap_or(0.0),
            signature: s("signature"),
            action_digests: smap("action_digests"),
            tool_scopes: smap("tool_scopes"),
            compaction_summaries: smap("compaction_summaries"),
            trusted_payload: Provenance(None),
        })
    }

    /// Canonical envelope (the JSON without `signature`): what is signed and what stores compare.
    pub fn canonical_payload(&self) -> Result<String> {
        let mut v = self.to_value()?;
        if let Some(o) = v.as_object_mut() {
            o.remove("signature");
        }
        canonical_json(&v).map_err(|_| NexuraError::ApprovalDecision("Interruption cannot be canonicalized; refusing resume.".into()))
    }

    /// Hex HMAC-SHA256 of the canonical envelope.
    pub fn sign_with(&self, secret: &[u8]) -> Result<String> {
        let mut mac = HmacSha256::new_from_slice(secret).map_err(|e| NexuraError::Validation(e.to_string()))?;
        mac.update(self.canonical_payload()?.as_bytes());
        Ok(hex::encode(mac.finalize().into_bytes()))
    }

    /// Verify `signature` in constant time. False when absent, malformed or wrong.
    pub fn verify_signature(&self, secret: &[u8]) -> bool {
        let Some(sig) = &self.signature else { return false };
        if sig.len() != 64 || !sig.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)) {
            return false;
        }
        let Ok(bytes) = hex::decode(sig) else { return false };
        let Ok(payload) = self.canonical_payload() else { return false };
        let Ok(mut mac) = HmacSha256::new_from_slice(secret) else { return false };
        mac.update(payload.as_bytes());
        mac.verify_slice(&bytes).is_ok()
    }

    /// Error unless `expires_at` is finite and in the future.
    pub fn check_expiry(&self) -> Result<()> {
        if !self.expires_at.is_finite() || self.expires_at <= now_secs() {
            return Err(NexuraError::ApprovalDecision("Interruption expired; obtain a fresh approval before resuming.".into()));
        }
        Ok(())
    }

    /// The transcript as JSON values (for tests and UIs).
    pub fn transcript_values(&self) -> Vec<Value> {
        self.messages.iter().map(message_to_value).collect()
    }
}

/// One approval decision.
#[derive(Debug, Clone, PartialEq)]
pub enum Approval {
    /// Approve the reviewed action (the digest from [`RunInterruption::pending_digests`]).
    Digest(String),
    /// Approve with edited arguments (validated against the tool schema; the transcript is
    /// rewritten so history shows what ran). The digest is of the *original* pending action.
    With {
        /// Replacement arguments.
        arguments: Value,
        /// Reviewed digest; may be omitted only for authenticated interruptions.
        digest: Option<String>,
    },
}

/// Which pending calls to approve.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ApproveSpec {
    /// Approve nothing.
    #[default]
    None,
    /// Approve every pending call that is not rejected/answered (authenticated interruptions only).
    All,
    /// Approve these ids (authenticated interruptions only).
    Ids(Vec<String>),
    /// Approve by reviewed digest, optionally with edits.
    Map(BTreeMap<String, Approval>),
}

/// Reviewer decisions: every pending call needs exactly one of approve / reject / answer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Decisions {
    /// Approvals.
    pub approve: ApproveSpec,
    /// `{call_id: reason}`.
    pub reject: BTreeMap<String, String>,
    /// `{call_id: answer}` for `ask_user` questions only.
    pub answers: BTreeMap<String, String>,
    /// Who decided (audit label; default `"sdk:resume"`).
    pub actor: Option<String>,
    /// `{call_id: outcome}` for calls whose outcome is unknown after a crash; only valid for an
    /// interruption whose `reason` is `outcome_unknown_after_crash`.
    pub outcomes: BTreeMap<String, ResolvedOutcome>,
}

impl Decisions {
    /// No decisions yet.
    pub fn new() -> Self {
        Self::default()
    }
    /// Approve every pending call except rejected and answered ones (needs a signed/stored/
    /// in-process interruption).
    pub fn approve_all() -> Self {
        Self { approve: ApproveSpec::All, ..Default::default() }
    }
    /// Approve the listed ids (authenticated interruptions only).
    pub fn approve_ids(ids: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self { approve: ApproveSpec::Ids(ids.into_iter().map(Into::into).collect()), ..Default::default() }
    }
    fn map_mut(&mut self) -> &mut BTreeMap<String, Approval> {
        if !matches!(self.approve, ApproveSpec::Map(_)) {
            self.approve = ApproveSpec::Map(BTreeMap::new());
        }
        match &mut self.approve {
            ApproveSpec::Map(m) => m,
            _ => unreachable!("just set to Map"),
        }
    }
    /// Approve `id` with its reviewed digest (switches `approve` to the digest-map form).
    pub fn approve(mut self, id: impl Into<String>, digest: impl Into<String>) -> Self {
        self.map_mut().insert(id.into(), Approval::Digest(digest.into()));
        self
    }
    /// Approve `id` with edited arguments.
    pub fn approve_with(mut self, id: impl Into<String>, arguments: Value, digest: Option<String>) -> Self {
        self.map_mut().insert(id.into(), Approval::With { arguments, digest });
        self
    }
    /// Reject `id`; the model is told a human refused.
    pub fn reject(mut self, id: impl Into<String>, reason: impl Into<String>) -> Self {
        self.reject.insert(id.into(), reason.into());
        self
    }
    /// Answer an `ask_user` question.
    pub fn answer(mut self, id: impl Into<String>, text: impl Into<String>) -> Self {
        self.answers.insert(id.into(), text.into());
        self
    }
    /// Resolve a call whose outcome is unknown after a crash (`pause_reason() == "effect_unknown"`):
    /// the action happened ([`ResolvedOutcome::confirmed`]), did not happen
    /// ([`ResolvedOutcome::not_applied`], the call is sent again) or failed
    /// ([`ResolvedOutcome::failed`], the run fails). Approving such a call instead means "send
    /// it again"; rejecting it tells the model a human refused.
    pub fn outcome(mut self, id: impl Into<String>, outcome: ResolvedOutcome) -> Self {
        self.outcomes.insert(id.into(), outcome);
        self
    }
    /// Audit label for who decided.
    pub fn actor(mut self, a: impl Into<String>) -> Self {
        self.actor = Some(a.into());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> RunInterruption {
        let call = ToolCall::new("c1", "refund", json!({"amount": 10, "note": "é"}));
        let mut i = RunInterruption::new(
            "run-1",
            "agent",
            vec![Message::system("s"), Message::user("u"), Message::assistant_tool_calls(None, vec![call.clone()])],
            vec![call],
        );
        i.usage = Usage::new(3, 4);
        i.agent_path = vec!["agent".into()];
        i.state.insert("k".into(), json!({"n": [1, 2]}));
        i.tags = vec!["t".into()];
        i.usage_by_agent.insert("agent".into(), Usage::new(3, 4));
        i.root_system = Some(Message::system("s"));
        i.action_digests = i.pending_digests().unwrap();
        i
    }

    #[test]
    fn json_roundtrip_preserves_everything() {
        let mut i = sample();
        i.signature = Some(i.sign_with(b"secret").unwrap());
        let j = i.to_json().unwrap();
        let v: Value = serde_json::from_str(&j).unwrap();
        for k in [
            "schema_version", "interruption_id", "expires_at", "signature", "action_digests", "run_id", "agent_name", "transcript", "pending", "usage",
            "turn", "tool_calls_count", "session_id", "expected_revision", "requests", "memory_block", "active_agent", "agent_path", "handoffs_count",
            "reason", "pending_handoff", "state", "question_ids", "usage_by_agent", "usage_by_model", "tags", "metadata", "output_attempts",
            "agent_started_at", "root_system",
        ] {
            assert!(v.get(k).is_some(), "missing {k}");
        }
        assert!(v.get("tool_scopes").is_none() && v.get("compaction_summaries").is_none());
        assert!(v["transcript"].is_string());
        let back = RunInterruption::from_json(&j).unwrap();
        assert_eq!(back, i);
        assert!(back.verify_signature(b"secret"));
        assert!(!back.verify_signature(b"other"));
    }

    #[test]
    fn rejects_unknown_schema_and_loads_old_payloads() {
        let i = sample();
        let mut v = i.to_value().unwrap();
        v["schema_version"] = json!(2);
        assert!(RunInterruption::from_value(&v).unwrap_err().to_string().contains("Unsupported interruption schema 2"));
        let mut v = i.to_value().unwrap();
        for k in ["requests", "reason", "tags", "usage_by_agent", "root_system", "agent_started_at", "metadata", "question_ids", "output_attempts"] {
            v.as_object_mut().unwrap().remove(k);
        }
        let old = RunInterruption::from_value(&v).unwrap();
        assert_eq!(old.requests, 0);
        assert!(old.root_system.is_none() && old.tags.is_empty());
    }

    #[test]
    fn digests_bind_run_occurrence_and_arguments() {
        let i = sample();
        let d1 = i.pending_digests().unwrap()["c1"].clone();
        let mut other = sample();
        other.interruption_id = "other".into();
        assert_ne!(other.pending_digests().unwrap()["c1"], d1);
        let mut edited = sample();
        edited.interruption_id = i.interruption_id.clone();
        edited.pending[0].arguments = json!({"amount": 11});
        assert_ne!(edited.pending_digests().unwrap()["c1"], d1);
        let a = RunInterruption::action_digest(&i.pending[0], None).unwrap();
        assert_eq!(a, nexura_core::canonical::sha256_hex(r#"{"arguments":{"amount":10,"note":"é"},"tool":"refund"}"#.as_bytes()));
        assert_ne!(a, RunInterruption::action_digest(&i.pending[0], Some("acct-1")).unwrap());
    }

    #[test]
    fn tampering_breaks_signature_and_expiry_checked() {
        let mut i = sample();
        i.signature = Some(i.sign_with(b"k").unwrap());
        assert!(i.verify_signature(b"k"));
        i.pending[0].arguments = json!({"amount": 9999});
        assert!(!i.verify_signature(b"k"));
        let mut s = sample();
        s.signature = Some("zz".into());
        assert!(!s.verify_signature(b"k"));
        s.signature = Some("A".repeat(64));
        assert!(!s.verify_signature(b"k"));
        assert!(sample().check_expiry().is_ok());
        let mut e = sample();
        e.expires_at = now_secs() - 1.0;
        assert!(e.check_expiry().is_err());
        e.expires_at = f64::NAN;
        assert!(e.check_expiry().is_err());
    }

    #[test]
    fn questions_and_reason() {
        let mut i = sample();
        i.pending = vec![ToolCall::new("q", "ask_user", json!({"question": "Which?"}))];
        i.question_ids = vec!["q".into()];
        assert_eq!(i.questions(), vec![("q".to_string(), "Which?".to_string())]);
        assert_eq!(i.pause_reason(), "approval");
        i.reason = Some("outcome_unknown_after_crash".into());
        assert_eq!(i.pause_reason(), "effect_unknown");
    }
}
