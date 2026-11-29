//! [`TeamInterruption`]: a team paused because one or more members need human approval.

use std::collections::BTreeMap;

use hmac::{Hmac, Mac};
use nexura_core::canonical::canonical_json;
use nexura_core::{Attachment, NexuraError, Result, ToolCall, Usage};
use serde_json::{json, Map, Value};
use sha2::Sha256;

use crate::events::now_secs;
use crate::interruption::{Provenance, RunInterruption};
use crate::runner::{Input, InputPart};
use crate::session::{deserialize_session, serialize_session};

type HmacSha256 = Hmac<Sha256>;

/// What is kept of a finished member so a resume never has to run it again.
#[derive(Debug, Clone, PartialEq)]
pub struct TeamDone {
    /// Member agent name.
    pub member: String,
    /// The member's output (a JSON string for text agents).
    pub output: Value,
    /// The output as text (what the next member gets).
    pub text: String,
    /// The member's usage.
    pub usage: Usage,
}

/// A team paused because one or more members need human approval.
///
/// `pending` maps the path of each paused member to its [`RunInterruption`]; `completed` keeps the
/// output and usage of finished members so `resume` continues without running them again. Persist
/// it with [`to_json`](Self::to_json) and rebuild it, even in another process, with
/// [`from_json`](Self::from_json). Outputs of finished members come back as plain JSON values.
///
/// The whole envelope is authenticated, including the prompt and the finished members' usage: a
/// fresh process must share the issuing runner's signing secret or approval store (reviewed action
/// digests alone do not authenticate team state). `expires_at` is the earliest pending member
/// deadline. Without an approval or checkpoint store, single use is the caller's responsibility.
#[derive(Debug, Clone)]
pub struct TeamInterruption {
    /// Team name.
    pub team: String,
    /// The team's original prompt.
    pub prompt: Input,
    /// Finished members by path.
    pub completed: BTreeMap<String, TeamDone>,
    /// Paused members by path. A paused agent inside a nested team is listed under its full
    /// path (`"1/0"`); a nested team is never an entry itself.
    pub pending: BTreeMap<String, RunInterruption>,
    /// The prompts of paused nested teams by path (`"1"`), so they continue with their own input.
    pub nested_prompts: BTreeMap<String, Input>,
    /// `team:<uuid>`.
    pub interruption_id: String,
    /// Earliest expiry of the pending member interruptions (unix seconds).
    pub expires_at: f64,
    /// Hex HMAC-SHA256 of the canonical envelope, when the runner has a signing secret.
    pub signature: Option<String>,
    /// Process-local provenance (never serialized).
    pub(crate) trusted_payload: Provenance,
}

fn bad(msg: impl Into<String>) -> NexuraError {
    NexuraError::Serialization(msg.into())
}

fn encode_prompt(prompt: &Input) -> Result<Value> {
    Ok(match prompt {
        Input::Text(t) => json!({"text": t}),
        Input::Messages(m) => json!({"messages": serialize_session("team", 0, m, None)?}),
        Input::Parts(parts) => json!({
            "parts": parts.iter().map(|p| match p {
                InputPart::Text(t) => Ok(json!({"text": t})),
                InputPart::Attachment(a) => serde_json::to_value(a).map(|v| json!({"attachment": v})).map_err(|e| bad(e.to_string())),
            }).collect::<Result<Vec<_>>>()?
        }),
    })
}

fn decode_prompt(raw: &Value) -> Result<Input> {
    if let Some(t) = raw.get("text").and_then(Value::as_str) {
        return Ok(Input::Text(t.to_string()));
    }
    if let Some(m) = raw.get("messages").and_then(Value::as_str) {
        return Ok(Input::Messages(deserialize_session(m)?.2));
    }
    let parts = raw.get("parts").and_then(Value::as_array).ok_or_else(|| bad("Malformed team interruption: the prompt is missing."))?;
    parts
        .iter()
        .map(|p| {
            if let Some(t) = p.get("text").and_then(Value::as_str) {
                Ok(InputPart::Text(t.to_string()))
            } else if let Some(a) = p.get("attachment") {
                serde_json::from_value::<Attachment>(a.clone()).map(InputPart::Attachment).map_err(|e| bad(format!("Malformed attachment in a team interruption: {e}")))
            } else {
                Err(bad("Malformed prompt part in a team interruption."))
            }
        })
        .collect::<Result<Vec<_>>>()
        .map(Input::Parts)
}

impl TeamInterruption {
    /// Every tool call waiting for a decision as `(key, call)`; the key is `path:call_id`.
    pub fn pending_calls(&self) -> Vec<(String, ToolCall)> {
        self.pending.iter().flat_map(|(path, i)| i.pending.iter().map(move |c| (format!("{path}:{}", c.id), c.clone()))).collect()
    }

    /// Show these to the reviewer; pass them back as `Decisions::approve(key, digest)`.
    pub fn pending_digests(&self) -> Result<BTreeMap<String, String>> {
        let mut out = BTreeMap::new();
        for (path, i) in &self.pending {
            for (id, digest) in i.pending_digests()? {
                out.insert(format!("{path}:{id}"), digest);
            }
        }
        Ok(out)
    }

    /// The envelope as JSON (`schema_version` 1).
    pub fn to_value(&self) -> Result<Value> {
        let mut completed = Map::new();
        for (path, d) in &self.completed {
            completed.insert(path.clone(), json!({"member": d.member, "output": d.output, "text": d.text, "usage": serde_json::to_value(&d.usage).map_err(|e| bad(e.to_string()))?}));
        }
        let mut pending = Map::new();
        for (path, i) in &self.pending {
            pending.insert(path.clone(), i.to_value()?);
        }
        let mut nested_prompts = Map::new();
        for (path, p) in &self.nested_prompts {
            nested_prompts.insert(path.clone(), encode_prompt(p)?);
        }
        Ok(json!({
            "schema_version": 1,
            "team": self.team,
            "interruption_id": self.interruption_id,
            "expires_at": self.expires_at,
            "signature": self.signature,
            "prompt": encode_prompt(&self.prompt)?,
            "nested_prompts": nested_prompts,
            "completed": completed,
            "pending": pending,
        }))
    }

    /// Serialize the paused team (prompt, finished outputs and usage, paused runs).
    pub fn to_json(&self) -> Result<String> {
        Ok(self.to_value()?.to_string())
    }

    /// Rebuild an interruption from [`to_json`](Self::to_json) output; unknown schema versions are
    /// rejected.
    pub fn from_json(data: &str) -> Result<Self> {
        let raw: Value = serde_json::from_str(data).map_err(|e| bad(format!("Failed to decode team interruption JSON: {e}")))?;
        Self::from_value(&raw)
    }

    /// Rebuild an interruption from its JSON value.
    pub fn from_value(raw: &Value) -> Result<Self> {
        if raw.get("schema_version").and_then(Value::as_i64) != Some(1) {
            let shown = raw.get("schema_version").map(crate::json_schema::py_repr).unwrap_or_else(|| "None".into());
            return Err(bad(format!("Unsupported team interruption schema {shown}.")));
        }
        let field = |k: &str| raw.get(k).ok_or_else(|| bad(format!("Malformed team interruption: '{k}' is missing.")));
        let mut completed = BTreeMap::new();
        for (path, d) in field("completed")?.as_object().ok_or_else(|| bad("Malformed team interruption: 'completed' is not an object."))? {
            completed.insert(
                path.clone(),
                TeamDone {
                    member: d.get("member").and_then(Value::as_str).unwrap_or_default().to_string(),
                    output: d.get("output").cloned().unwrap_or(Value::Null),
                    text: d.get("text").and_then(Value::as_str).unwrap_or_default().to_string(),
                    usage: serde_json::from_value(d.get("usage").cloned().unwrap_or(Value::Null)).unwrap_or_default(),
                },
            );
        }
        let mut pending = BTreeMap::new();
        for (path, i) in field("pending")?.as_object().ok_or_else(|| bad("Malformed team interruption: 'pending' is not an object."))? {
            pending.insert(path.clone(), RunInterruption::from_value(i)?);
        }
        let mut nested_prompts = BTreeMap::new();
        if let Some(v) = raw.get("nested_prompts") {
            for (path, p) in v.as_object().ok_or_else(|| bad("Malformed team interruption: 'nested_prompts' is not an object."))? {
                nested_prompts.insert(path.clone(), decode_prompt(p)?);
            }
        }
        Ok(Self {
            team: field("team")?.as_str().unwrap_or_default().to_string(),
            prompt: decode_prompt(field("prompt")?)?,
            completed,
            pending,
            nested_prompts,
            interruption_id: raw.get("interruption_id").and_then(Value::as_str).unwrap_or_default().to_string(),
            expires_at: raw.get("expires_at").and_then(Value::as_f64).unwrap_or(0.0),
            signature: raw.get("signature").and_then(Value::as_str).map(str::to_string),
            trusted_payload: Provenance(None),
        })
    }

    /// The canonical envelope (the JSON without `signature`): what is signed and what stores compare.
    pub fn canonical_payload(&self) -> Result<String> {
        let mut v = self.to_value()?;
        if let Some(o) = v.as_object_mut() {
            o.remove("signature");
        }
        canonical_json(&v).map_err(|_| NexuraError::ApprovalDecision("Team interruption cannot be canonicalized; refusing resume.".into()))
    }

    pub(crate) fn sign_with(&self, secret: &[u8]) -> Result<String> {
        let mut mac = HmacSha256::new_from_slice(secret).map_err(|e| NexuraError::Validation(e.to_string()))?;
        mac.update(self.canonical_payload()?.as_bytes());
        Ok(hex::encode(mac.finalize().into_bytes()))
    }

    pub(crate) fn verify_signature(&self, secret: &[u8]) -> bool {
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

    pub(crate) fn check_expiry(&self) -> Result<()> {
        if !self.expires_at.is_finite() || self.expires_at <= now_secs() {
            return Err(NexuraError::ApprovalDecision("Team interruption expired; obtain a fresh approval before resuming.".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::Message;

    fn sample(prompt: Input) -> TeamInterruption {
        let call = ToolCall::new("c1", "act", json!({"x": 1}));
        let inner = RunInterruption::new("r", "member", vec![Message::user("u"), Message::assistant_tool_calls(None, vec![call.clone()])], vec![call]);
        let mut completed = BTreeMap::new();
        completed.insert("0".to_string(), TeamDone { member: "a".into(), output: json!({"k": [1, 2]}), text: "{\"k\": [1, 2]}".into(), usage: Usage::new(1, 2) });
        let mut pending = BTreeMap::new();
        pending.insert("1".to_string(), inner);
        TeamInterruption { team: "t".into(), prompt, completed, pending, nested_prompts: BTreeMap::new(), interruption_id: "team:1".into(), expires_at: now_secs() + 60.0, signature: None, trusted_payload: Provenance(None) }
    }

    #[test]
    fn json_round_trip_for_every_prompt_kind() {
        for prompt in [Input::Text("hi".into()), Input::Messages(vec![Message::user("a"), Message::assistant("b")]), Input::Parts(vec![InputPart::Text("p".into())])] {
            let t = sample(prompt);
            let back = TeamInterruption::from_json(&t.to_json().unwrap()).unwrap();
            assert_eq!(back.team, "t");
            assert_eq!(back.completed, t.completed);
            assert_eq!(back.pending.keys().collect::<Vec<_>>(), vec!["1"]);
            assert_eq!(back.canonical_payload().unwrap(), t.canonical_payload().unwrap());
            assert_eq!(back.pending_digests().unwrap(), t.pending_digests().unwrap());
        }
    }

    #[test]
    fn keys_digests_and_schema() {
        let t = sample(Input::Text("x".into()));
        assert_eq!(t.pending_calls().iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), vec!["1:c1"]);
        assert_eq!(t.pending_digests().unwrap().keys().collect::<Vec<_>>(), vec!["1:c1"]);
        let mut v = t.to_value().unwrap();
        v["schema_version"] = json!(2);
        assert!(matches!(TeamInterruption::from_value(&v), Err(NexuraError::Serialization(m)) if m.contains("Unsupported team interruption schema 2")));
        assert!(TeamInterruption::from_json("not json").is_err());
    }

    #[test]
    fn signature_covers_prompt_and_usage() {
        let secret = b"s3cret";
        let mut t = sample(Input::Text("x".into()));
        t.signature = Some(t.sign_with(secret).unwrap());
        assert!(t.verify_signature(secret));
        assert!(!t.verify_signature(b"other"));
        let mut tampered = t.clone();
        tampered.prompt = Input::Text("y".into());
        assert!(!tampered.verify_signature(secret), "the prompt is signed");
        let mut tampered = t.clone();
        tampered.completed.get_mut("0").unwrap().usage = Usage::new(0, 0);
        assert!(!tampered.verify_signature(secret), "completed usage is signed");
        let mut unsigned = t.clone();
        unsigned.signature = None;
        assert!(!unsigned.verify_signature(secret));
    }

    #[test]
    fn expiry_is_checked() {
        let mut t = sample(Input::Text("x".into()));
        assert!(t.check_expiry().is_ok());
        t.expires_at = 1.0;
        assert!(t.check_expiry().is_err());
    }
}
