//! Guardrails: checks that can stop a run (tripwire), rewrite text, or reject a tool call.

use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::BoxFuture;
use nexura_core::Result;
use regex::Regex;
use serde_json::{Map, Value};

use crate::context::RunContext;

/// Outcome of one guardrail check.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GuardrailResult {
    /// True stops the run.
    pub tripwire: bool,
    /// Free-form evidence (never put raw sensitive values in here).
    pub info: Value,
    /// Output + text agents only: replace the final text.
    pub replacement: Option<String>,
    /// Tool guardrails only: do not run the call / withhold the result, tell the model.
    pub rejection: Option<String>,
}

impl GuardrailResult {
    /// Let the run continue.
    pub fn passed(info: Value) -> Self {
        Self { info, ..Default::default() }
    }
    /// Stop the run.
    pub fn tripped(info: Value) -> Self {
        Self { tripwire: true, info, ..Default::default() }
    }
    /// Replace the final text output (output guardrails of text agents only).
    pub fn rewritten(text: impl Into<String>, info: Value) -> Self {
        Self { replacement: Some(text.into()), info, ..Default::default() }
    }
    /// Reject a tool call or result (tool guardrails only).
    pub fn rejected(message: impl Into<String>, info: Value) -> Self {
        Self { rejection: Some(message.into()), info, ..Default::default() }
    }

    /// `fail | reject | scrub | allow`.
    pub fn action(&self) -> &'static str {
        if self.tripwire {
            "fail"
        } else if self.rejection.is_some() {
            "reject"
        } else if self.replacement.is_some() {
            "scrub"
        } else {
            "allow"
        }
    }
}

/// What a guardrail inspects: text, or a structured value (typed output, tool arguments).
#[derive(Debug, Clone, PartialEq)]
pub enum GuardValue {
    /// Plain text.
    Text(String),
    /// A JSON value.
    Json(Value),
}

impl GuardValue {
    /// Text form (JSON values are serialized compactly without escaping non-ASCII).
    pub fn as_text(&self) -> String {
        match self {
            GuardValue::Text(s) => s.clone(),
            GuardValue::Json(Value::String(s)) => s.clone(),
            GuardValue::Json(v) => v.to_string(),
        }
    }
}

/// A guardrail. Exceptions are not trips: an `Err` fails the run (decision action `fail`).
#[async_trait]
pub trait Guardrail: Send + Sync {
    /// Identifier used in decision events and tripwire errors.
    fn name(&self) -> String;
    /// Inspect `value`.
    async fn check(&self, ctx: &RunContext, value: &GuardValue) -> Result<GuardrailResult>;
    /// True when this output guardrail may run on a window of a streamed reply (a regex scrub):
    /// with `stream_guard = auto`, text is then checked in windows instead of being held.
    fn chunk_safe(&self) -> bool {
        false
    }
    /// True when this output guardrail must check streamed text before it is shown; an agent
    /// that asks for `stream_guard = passthrough` is then refused instead of silently downgraded.
    fn no_passthrough(&self) -> bool {
        false
    }
}

/// Shared guardrail handle.
pub type DynGuardrail = Arc<dyn Guardrail>;

struct FnGuardrail<F> {
    name: String,
    f: F,
}

#[async_trait]
impl<F> Guardrail for FnGuardrail<F>
where
    F: Fn(RunContext, GuardValue) -> BoxFuture<'static, Result<GuardrailResult>> + Send + Sync,
{
    fn name(&self) -> String {
        self.name.clone()
    }
    async fn check(&self, ctx: &RunContext, value: &GuardValue) -> Result<GuardrailResult> {
        (self.f)(ctx.clone(), value.clone()).await
    }
}

/// Build a guardrail from an async closure `(RunContext, GuardValue) -> Result<GuardrailResult>`.
pub fn guardrail_fn<F, Fut>(name: impl Into<String>, f: F) -> DynGuardrail
where
    F: Fn(RunContext, GuardValue) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<GuardrailResult>> + Send + 'static,
{
    Arc::new(FnGuardrail { name: name.into(), f: move |c, v| Box::pin(f(c, v)) as BoxFuture<'static, _> })
}

/// Build a guardrail from a synchronous closure.
pub fn guardrail_sync<F>(name: impl Into<String>, f: F) -> DynGuardrail
where
    F: Fn(&RunContext, &GuardValue) -> GuardrailResult + Send + Sync + 'static,
{
    let f = Arc::new(f);
    guardrail_fn(name, move |c, v| {
        let f = f.clone();
        async move { Ok(f(&c, &v)) }
    })
}

fn token_ok(s: &str) -> bool {
    use std::sync::OnceLock;
    static RES: OnceLock<[Regex; 5]> = OnceLock::new();
    let res = RES.get_or_init(|| {
        [
            Regex::new(r"^[A-Za-z0-9_.:/+-]{1,128}$").expect("static regex"),
            Regex::new(r"\d{6,}").expect("static regex"),
            Regex::new(r"\d(?:[-. ]?\d){8,}").expect("static regex"),
            Regex::new(r"[A-Za-z0-9]{33,}").expect("static regex"),
            Regex::new(r"(?i)(?:^|[^a-z0-9])(?:sk|pk|rk|ghp|gho|ghu|ghs|ghr|github_pat|xox[abpr]|akia|asia)[-_]?[a-z0-9]{8,}")
                .expect("static regex"),
        ]
    });
    res[0].is_match(s) && !res[1..].iter().any(|r| r.is_match(s))
}

/// Redacted decision record for a `guardrail_decision` event: never carries content, only
/// identifier-like tokens copied from `info`.
#[allow(clippy::too_many_arguments)]
pub fn decision_record(
    stage: &str,
    guardrail: &str,
    action: &str,
    info: &Value,
    latency_ms: f64,
    agent: &str,
    tool_name: Option<&str>,
    tool_call_id: Option<&str>,
    error_type: Option<&str>,
) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("stage".into(), stage.into());
    m.insert("guardrail".into(), guardrail.into());
    m.insert("action".into(), action.into());
    m.insert("agent".into(), agent.into());
    m.insert("latency_ms".into(), serde_json::json!(latency_ms));
    if let Some(t) = tool_name {
        m.insert("tool_name".into(), t.into());
    }
    if let Some(t) = tool_call_id {
        m.insert("tool_call_id".into(), t.into());
    }
    if let Some(t) = error_type {
        m.insert("error_type".into(), t.into());
    }
    if let Some(obj) = info.as_object() {
        for key in ["backend", "rule", "check", "error_type", "source", "skipped"] {
            if let Some(s) = obj.get(key).and_then(Value::as_str).filter(|s| token_ok(s)) {
                m.entry(key.to_string()).or_insert_with(|| s.into());
            }
        }
        if let Some(d) = obj.get("decision").and_then(Value::as_str).filter(|d| ["allow", "block", "review", "error", "rewrite"].contains(d)) {
            m.insert("decision".into(), d.into());
        }
        if let Some(d) = obj.get("mode").and_then(Value::as_str).filter(|d| ["enforce", "shadow"].contains(d)) {
            m.insert("mode".into(), d.into());
        }
        if let Some(c) = obj.get("categories").and_then(Value::as_array) {
            let cats: Vec<Value> = c.iter().filter_map(Value::as_str).filter(|s| token_ok(s)).take(32).map(Value::from).collect();
            m.insert("categories".into(), Value::Array(cats));
        }
        if let Some(s) = obj.get("score").filter(|s| s.is_number()) {
            m.insert("score".into(), s.clone());
        }
        for key in ["cached", "applied"] {
            if let Some(b) = obj.get(key).filter(|b| b.is_boolean()) {
                m.insert(key.into(), b.clone());
            }
        }
        if let Some(t) = obj.get("tokens").filter(|t| t.is_u64()) {
            m.insert("tokens".into(), t.clone());
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn actions() {
        assert_eq!(GuardrailResult::passed(Value::Null).action(), "allow");
        assert_eq!(GuardrailResult::tripped(Value::Null).action(), "fail");
        assert_eq!(GuardrailResult::rewritten("x", Value::Null).action(), "scrub");
        assert_eq!(GuardrailResult::rejected("no", Value::Null).action(), "reject");
    }

    #[test]
    fn decision_record_never_copies_content() {
        let info = json!({"backend": "regex", "rule": "sk-abcdefghijklmnop1234", "leak": "alice@example.com",
            "check": "has@sign", "categories": ["pii", "4111111111111111"], "score": 0.9, "mode": "bogus"});
        let r = decision_record("input", "g", "fail", &info, 1.0, "a", None, None, None);
        assert_eq!(r["backend"], "regex");
        assert!(!r.contains_key("rule"));
        assert!(!r.contains_key("check"));
        assert!(!r.contains_key("leak"));
        assert!(!r.contains_key("mode"));
        assert_eq!(r["categories"], json!(["pii"]));
        assert!(!serde_json::to_string(&r).unwrap().contains("alice"));
    }
}
