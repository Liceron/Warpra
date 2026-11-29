//! Tools: JSON-schema specs and the executable [`Tool`] trait.

use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::context::ExecutionContext;
use crate::error::Result;

/// Tool definition as sent to a model (OpenAI "function" shape, provider-neutral).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// JSON Schema of the arguments object.
    pub parameters: Value,
    /// Request strict schema adherence where supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

impl ToolSpec {
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: Value) -> Self {
        Self { name: name.into(), description: description.into(), parameters, strict: None }
    }

    /// OpenAI chat-completions tool JSON.
    pub fn to_openai(&self) -> Value {
        let mut f = serde_json::json!({
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        });
        if let Some(s) = self.strict {
            f["strict"] = Value::Bool(s);
        }
        serde_json::json!({"type": "function", "function": f})
    }
}

/// What a durable run may do with a call after a crash (Nexura Execution Contract v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToolEffect {
    /// No side effects: re-run freely.
    Pure,
    /// Safe to re-run with the same idempotency key.
    Idempotent,
    /// Unknown outcome after a crash pauses the run for a human (the default).
    #[default]
    NonIdempotent,
    /// A reconcile function decides whether the effect was applied.
    Reconcilable,
}

/// Context given to a tool invocation.
#[derive(Debug, Clone, Default)]
pub struct ToolContext {
    pub exec: ExecutionContext,
    pub tool_call_id: Option<String>,
    /// Shared run state (agent `RunContext.state`, graph state snapshot, ...).
    pub state: Option<Value>,
    /// True when a human already approved this exact action.
    pub approval_granted: bool,
}

/// What a tool returns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolOutput {
    /// Text sent back to the model.
    pub content: String,
    /// Structured value (kept for workflows/graphs; not sent to the model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    #[serde(default)]
    pub is_error: bool,
}

impl ToolOutput {
    pub fn text(s: impl Into<String>) -> Self {
        Self { content: s.into(), value: None, is_error: false }
    }

    /// Serialize a JSON value as the content (strings are passed through unquoted).
    pub fn json(v: Value) -> Self {
        let content = match &v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        Self { content, value: Some(v), is_error: false }
    }

    pub fn error(s: impl Into<String>) -> Self {
        Self { content: s.into(), value: None, is_error: true }
    }
}

/// An executable tool.
#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;

    fn name(&self) -> String {
        self.spec().name
    }

    /// Requires a human approval before execution.
    fn requires_approval(&self) -> bool {
        false
    }

    /// Recovery class after a crash. Undeclared tools are `NonIdempotent`.
    fn effect(&self) -> ToolEffect {
        ToolEffect::NonIdempotent
    }

    /// Has side effects outside the process (never retried automatically).
    fn side_effecting(&self) -> bool {
        !matches!(self.effect(), ToolEffect::Pure | ToolEffect::Idempotent)
    }

    /// Free-form labels (e.g. `toolset:<name>`).
    fn tags(&self) -> Vec<String> {
        Vec::new()
    }

    async fn call(&self, arguments: Value, ctx: &ToolContext) -> Result<ToolOutput>;
}

/// Shared tool handle.
pub type DynTool = Arc<dyn Tool>;

type ToolFn = dyn Fn(Value, ToolContext) -> futures::future::BoxFuture<'static, Result<ToolOutput>> + Send + Sync;

/// A tool built from a closure.
pub struct FnTool {
    spec: ToolSpec,
    f: Arc<ToolFn>,
    requires_approval: bool,
    effect: ToolEffect,
}

impl FnTool {
    pub fn new<F, Fut>(spec: ToolSpec, f: F) -> Self
    where
        F: Fn(Value, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<ToolOutput>> + Send + 'static,
    {
        Self {
            spec,
            f: Arc::new(move |v, c| Box::pin(f(v, c))),
            requires_approval: false,
            effect: ToolEffect::NonIdempotent,
        }
    }

    pub fn requiring_approval(mut self) -> Self {
        self.requires_approval = true;
        self
    }

    pub fn with_effect(mut self, effect: ToolEffect) -> Self {
        self.effect = effect;
        self
    }
}

#[async_trait]
impl Tool for FnTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }
    fn requires_approval(&self) -> bool {
        self.requires_approval
    }
    fn effect(&self) -> ToolEffect {
        self.effect
    }
    async fn call(&self, arguments: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        (self.f)(arguments, ctx.clone()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fn_tool_runs() {
        let t = FnTool::new(
            ToolSpec::new("add", "add", serde_json::json!({"type":"object"})),
            |v, _| async move { Ok(ToolOutput::json(serde_json::json!(v["a"].as_i64().unwrap() + 1))) },
        );
        let out = t.call(serde_json::json!({"a": 1}), &ToolContext::default()).await.unwrap();
        assert_eq!(out.content, "2");
        assert_eq!(t.spec().to_openai()["function"]["name"], "add");
    }
}
