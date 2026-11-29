//! Declarative tool policy as a [`Hooks`] implementation: allow, deny or require approval by
//! tool name (glob with `*`) or tag. First matching rule wins; unmatched calls follow the
//! default action. Denied calls are answered with a refusal text instead of running (the model
//! is told, the run continues); `RequireApproval` adds an approval gate that developer hooks
//! cannot lift.

use async_trait::async_trait;
use nexura_core::{Result, ToolCall};
use serde_json::Value;

use crate::context::RunContext;
use crate::hooks::{Hooks, ToolInfo};

/// What a matching rule does.
#[derive(Debug, Clone, PartialEq)]
pub enum PolicyAction {
    /// Run normally.
    Allow,
    /// Do not run; tell the model why.
    Deny(String),
    /// Pause the run for a human decision before the call runs.
    RequireApproval,
}

/// Which tools a rule applies to.
#[derive(Debug, Clone, PartialEq)]
pub enum PolicyMatch {
    /// Tool name, `*` matches any run of characters.
    Name(String),
    /// A tag the tool carries (for example `toolset:payments`).
    Tag(String),
    /// Every tool.
    Any,
}

/// One policy rule.
#[derive(Debug, Clone, PartialEq)]
pub struct PolicyRule {
    /// Which tools.
    pub matcher: PolicyMatch,
    /// What to do.
    pub action: PolicyAction,
}

fn glob(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut rest = text;
    for (i, part) in parts.iter().enumerate() {
        if i == 0 {
            match rest.strip_prefix(part) {
                Some(r) => rest = r,
                None => return false,
            }
        } else if i == parts.len() - 1 {
            return rest.ends_with(part) && rest.len() >= part.len();
        } else {
            match rest.find(part) {
                Some(p) => rest = &rest[p + part.len()..],
                None => return false,
            }
        }
    }
    true
}

impl PolicyRule {
    fn matches(&self, tool: &ToolInfo) -> bool {
        match &self.matcher {
            PolicyMatch::Name(p) => glob(p, &tool.name),
            PolicyMatch::Tag(t) => tool.tags.iter().any(|x| x == t),
            PolicyMatch::Any => true,
        }
    }
}

/// An ordered rule list usable as hooks (`Runner::builder().hooks(Arc::new(rules))`).
#[derive(Debug, Clone)]
pub struct PolicyRules {
    rules: Vec<PolicyRule>,
    default_action: PolicyAction,
}

impl Default for PolicyRules {
    fn default() -> Self {
        Self { rules: Vec::new(), default_action: PolicyAction::Allow }
    }
}

impl PolicyRules {
    /// Empty policy (everything allowed).
    pub fn new() -> Self {
        Self::default()
    }
    /// Action for calls no rule matches (default allow).
    pub fn default_action(mut self, a: PolicyAction) -> Self {
        self.default_action = a;
        self
    }
    /// Add a rule at the end.
    pub fn rule(mut self, matcher: PolicyMatch, action: PolicyAction) -> Self {
        self.rules.push(PolicyRule { matcher, action });
        self
    }
    /// Allow tools matching the name glob.
    pub fn allow_tool(self, pattern: impl Into<String>) -> Self {
        self.rule(PolicyMatch::Name(pattern.into()), PolicyAction::Allow)
    }
    /// Deny tools matching the name glob.
    pub fn deny_tool(self, pattern: impl Into<String>, reason: impl Into<String>) -> Self {
        self.rule(PolicyMatch::Name(pattern.into()), PolicyAction::Deny(reason.into()))
    }
    /// Require approval for tools matching the name glob.
    pub fn require_approval_tool(self, pattern: impl Into<String>) -> Self {
        self.rule(PolicyMatch::Name(pattern.into()), PolicyAction::RequireApproval)
    }
    /// Deny tools carrying `tag`.
    pub fn deny_tag(self, tag: impl Into<String>, reason: impl Into<String>) -> Self {
        self.rule(PolicyMatch::Tag(tag.into()), PolicyAction::Deny(reason.into()))
    }
    /// Require approval for tools carrying `tag`.
    pub fn require_approval_tag(self, tag: impl Into<String>) -> Self {
        self.rule(PolicyMatch::Tag(tag.into()), PolicyAction::RequireApproval)
    }

    /// The action for `tool`.
    pub fn decide(&self, tool: &ToolInfo) -> &PolicyAction {
        self.rules.iter().find(|r| r.matches(tool)).map(|r| &r.action).unwrap_or(&self.default_action)
    }
}

#[async_trait]
impl Hooks for PolicyRules {
    fn tool_needs_approval(&self, _ctx: &RunContext, tool: &ToolInfo, _arguments: &Value) -> Option<bool> {
        matches!(self.decide(tool), PolicyAction::RequireApproval).then_some(true)
    }

    async fn before_tool(&self, ctx: &RunContext, call: &ToolCall) -> Result<Option<String>> {
        // Handoffs never reach here; tools carry their info on the context.
        let Some(info) = &ctx.tool else { return Ok(None) };
        match self.decide(info) {
            PolicyAction::Deny(reason) => Ok(Some(format!("Tool call blocked by policy: '{}' is not allowed ({reason}).", call.name))),
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::ToolEffect;

    fn info(name: &str, tags: &[&str]) -> ToolInfo {
        ToolInfo { name: name.into(), origin: "t".into(), effect: ToolEffect::Pure, requires_approval: false, tags: tags.iter().map(|s| s.to_string()).collect() }
    }

    #[test]
    fn globs() {
        assert!(glob("shell*", "shell_exec"));
        assert!(glob("*_exec", "shell_exec"));
        assert!(glob("a*c*e", "abcde"));
        assert!(!glob("shell*", "bash"));
        assert!(glob("exact", "exact"));
        assert!(!glob("exact", "exactly"));
        assert!(glob("*", "anything"));
    }

    #[test]
    fn first_match_wins_and_tags() {
        let p = PolicyRules::new()
            .allow_tool("shell_read")
            .deny_tool("shell*", "no shells")
            .require_approval_tag("toolset:payments")
            .default_action(PolicyAction::Allow);
        assert_eq!(p.decide(&info("shell_read", &[])), &PolicyAction::Allow);
        assert_eq!(p.decide(&info("shell_exec", &[])), &PolicyAction::Deny("no shells".into()));
        assert_eq!(p.decide(&info("refund", &["toolset:payments"])), &PolicyAction::RequireApproval);
        assert_eq!(p.decide(&info("other", &[])), &PolicyAction::Allow);
        let d = PolicyRules::new().default_action(PolicyAction::RequireApproval);
        assert_eq!(d.tool_needs_approval(&RunContext::new("r", "a"), &info("x", &[]), &Value::Null), Some(true));
    }
}
