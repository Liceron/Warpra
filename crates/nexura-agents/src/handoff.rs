//! Handoffs: transfer the conversation to another agent (exposed to the model as a tool).

use std::sync::Arc;

use futures::future::BoxFuture;
use nexura_core::{Message, NexuraError, Result, ToolSpec};
use serde_json::{json, Value};

use crate::agent::Agent;
use crate::context::RunContext;
use crate::json_schema::validate_instance;
use crate::tool::EnabledRule;

/// Filter applied to the transcript (without system messages) handed to the target. It must
/// keep every tool call paired with its result.
pub type InputFilter = Arc<dyn Fn(Vec<Message>) -> Vec<Message> + Send + Sync>;
/// Callback run once when the handoff is chosen, with the validated handoff input.
pub type OnHandoff = Arc<dyn Fn(RunContext, Value) -> BoxFuture<'static, Result<()>> + Send + Sync>;

/// `re.sub("[^a-z0-9]+", "_", name.lower()).strip("_")`.
pub fn snake(name: &str) -> String {
    let mut out = String::new();
    let mut sep = false;
    for c in name.to_lowercase().chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() {
            if sep && !out.is_empty() {
                out.push('_');
            }
            sep = false;
            out.push(c);
        } else {
            sep = true;
        }
    }
    out
}

/// A handoff to `agent`.
#[derive(Clone)]
pub struct Handoff {
    /// Target agent.
    pub agent: Agent,
    pub(crate) tool_name: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) input_filter: Option<InputFilter>,
    pub(crate) on_handoff: Option<OnHandoff>,
    pub(crate) input_schema: Option<Value>,
    pub(crate) enabled: Option<EnabledRule>,
}

impl Handoff {
    /// Handoff to `agent` with default naming (`transfer_to_<snake name>`).
    pub fn to(agent: &Agent) -> Self {
        Self { agent: agent.clone(), tool_name: None, description: None, input_filter: None, on_handoff: None, input_schema: None, enabled: None }
    }
    /// Override the tool name.
    pub fn tool_name(mut self, n: impl Into<String>) -> Self {
        self.tool_name = Some(n.into());
        self
    }
    /// Override the tool description.
    pub fn description(mut self, d: impl Into<String>) -> Self {
        self.description = Some(d.into());
        self
    }
    /// Shape the transcript given to the target.
    pub fn input_filter(mut self, f: impl Fn(Vec<Message>) -> Vec<Message> + Send + Sync + 'static) -> Self {
        self.input_filter = Some(Arc::new(f));
        self
    }
    /// Callback invoked once with the handoff input.
    pub fn on_handoff<F, Fut>(mut self, f: F) -> Self
    where
        F: Fn(RunContext, Value) -> Fut + Send + Sync + 'static,
        Fut: std::future::Future<Output = Result<()>> + Send + 'static,
    {
        self.on_handoff = Some(Arc::new(move |c, v| Box::pin(f(c, v))));
        self
    }
    /// Structured handoff input schema (replaces the free-text `reason`).
    pub fn input_schema(mut self, schema: Value) -> Self {
        self.input_schema = Some(schema);
        self
    }
    /// Offer the handoff only when the rule is true.
    pub fn enabled_if(mut self, rule: impl Fn(&RunContext) -> bool + Send + Sync + 'static) -> Self {
        self.enabled = Some(Arc::new(rule));
        self
    }

    /// The tool name offered to the model.
    pub fn name(&self) -> String {
        self.tool_name.clone().unwrap_or_else(|| format!("transfer_to_{}", snake(&self.agent.name())))
    }

    /// Tool description.
    pub fn describe(&self) -> String {
        if let Some(d) = &self.description {
            return d.clone();
        }
        let n = self.agent.name();
        let desc = self.agent.description();
        if desc.is_empty() {
            format!("Transfer the conversation to the {n} agent.")
        } else {
            format!("Transfer the conversation to {n}: {desc}")
        }
    }

    /// Spec offered to the model.
    pub fn spec(&self) -> ToolSpec {
        let params = self.input_schema.clone().unwrap_or_else(|| {
            json!({"type":"object","properties":{"reason":{"type":"string","description":"Why the conversation is being transferred.","default":""}}})
        });
        ToolSpec::new(self.name(), self.describe(), params)
    }

    pub(crate) fn is_enabled(&self, ctx: &RunContext) -> bool {
        self.enabled.as_ref().is_none_or(|r| r(ctx))
    }

    /// Validated reason text (a JSON string of the input when `input_schema` is set).
    pub fn reason(&self, arguments: &Value) -> Result<String> {
        let bad = |m: String| NexuraError::ToolValidation { tool: self.name(), message: m };
        if let Some(schema) = &self.input_schema {
            let errors = validate_instance(schema, arguments, true);
            if !errors.is_empty() {
                return Err(bad(errors.join("; ")));
            }
            return Ok(arguments.to_string());
        }
        match arguments.get("reason") {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(_) => Err(bad("$.reason: expected string".into())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snake_names() {
        assert_eq!(snake("Billing Agent"), "billing_agent");
        assert_eq!(snake("  --Café 2!! "), "caf_2");
        assert_eq!(snake("Refunds"), "refunds");
    }
}
