//! Detection of protected invariants (Python `context/protection.py`).
//!
//! Instructions, corrections, negations, identifiers, amounts, approval arguments, tool
//! associations and required evidence are never dropped by the selector. Unreferenced fields
//! are never deemed irrelevant.

use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;

use super::models::{ContextContent, ContextItem, ContextPolicy, ItemType};
use super::pyfmt::truthy;

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("static regex"))
}

fn negation() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(do\s+not|don't|never|cannot|can't|must\s+not|mustn't|reject|rejected|denied|deny|prohibit|prohibited|forbidden|exclude|excluded|refrain|stop)\b")
}

fn correction() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(wait|actually|scratch that|correction|instead of|revised instruction|changed my mind|never mind|disregard|ignore previous|updated request)\b")
}

fn uuid() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
}

fn id_prefix() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b(?:call|tool|node|run|user|doc|chunk|account|acc|txn|tx|app|req|wf)_[A-Za-z0-9_-]+\b")
}

fn currency_symbol() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"[$€£¥₹]\s*\d+(?:,\d{3})*(?:\.\d+)?")
}

fn currency_code() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)\b\d+(?:,\d{3})*(?:\.\d+)?\s*(?:USD|EUR|GBP|INR|JPY|CAD|AUD|cents|dollars|rupees|euros)\b")
}

/// Inspect `item` for protected invariants under `policy`. Returns `(is_protected, reasons)`;
/// reasons come in the fixed order `protected_system_instruction`, `protected_correction`,
/// `protected_negation`, `protected_identifier`, `protected_financial_amount`,
/// `protected_approval_args`, `protected_tool_association`, `protected_required_evidence`.
pub fn inspect_item_invariants(item: &ContextItem, policy: &ContextPolicy) -> (bool, Vec<String>) {
    let mut reasons: Vec<String> = Vec::new();
    let text = item.content.extract_text();
    let dict = match &item.content {
        ContextContent::Json(Value::Object(m)) => Some(m),
        _ => None,
    };
    let has_call_id = item.tool_call_id.as_deref().is_some_and(|s| !s.is_empty());

    if policy.protect_instructions && (item.role.as_deref() == Some("system") || item.item_type == ItemType::SystemPrompt) {
        reasons.push("protected_system_instruction".into());
    }
    if policy.protect_corrections && correction().is_match(&text) {
        reasons.push("protected_correction".into());
    }
    if policy.protect_negations && negation().is_match(&text) {
        reasons.push("protected_negation".into());
    }
    if policy.protect_identifiers
        && (has_call_id || uuid().is_match(&text) || id_prefix().is_match(&text) || dict.is_some_and(|m| m.keys().any(|k| k.ends_with("_id") || k == "id")))
    {
        reasons.push("protected_identifier".into());
    }
    if policy.protect_financial_amounts && (currency_symbol().is_match(&text) || currency_code().is_match(&text)) {
        reasons.push("protected_financial_amount".into());
    }
    if policy.protect_approval_arguments
        && (item.item_type == ItemType::Approval
            || dict.is_some_and(|m| ["approval_id", "state_update", "action", "effect_id"].iter().any(|k| m.contains_key(*k))))
    {
        reasons.push("protected_approval_args".into());
    }
    let has_tool_calls = matches!(&item.content, ContextContent::Message(m) if !m.tool_calls.is_empty());
    if policy.protect_tool_associations
        && (has_call_id || item.role.as_deref() == Some("tool") || item.item_type == ItemType::ToolDefinition || has_tool_calls)
    {
        reasons.push("protected_tool_association".into());
    }
    if policy.protect_required_evidence && (item.is_required_evidence || item.metadata.get("required_evidence").is_some_and(truthy)) {
        reasons.push("protected_required_evidence".into());
    }
    (!reasons.is_empty(), reasons)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pol() -> ContextPolicy {
        ContextPolicy::enabled(4096)
    }

    #[test]
    fn system_instruction() {
        let item = ContextItem::new("sys_1", "Always enforce dual-key authorization.").item_type(ItemType::SystemPrompt).role("system");
        let (p, r) = inspect_item_invariants(&item, &pol());
        assert!(p);
        assert!(r.contains(&"protected_system_instruction".to_string()));
    }

    #[test]
    fn negations_and_corrections() {
        let neg = ContextItem::new("n", "Under no circumstance approve this. Do not transfer funds.").role("user");
        let (p, r) = inspect_item_invariants(&neg, &pol());
        assert!(p && r.contains(&"protected_negation".to_string()));
        let corr = ContextItem::new("c", "Wait, scratch that, cancel earlier request and disregard previous amount.").role("user");
        let (p, r) = inspect_item_invariants(&corr, &pol());
        assert!(p && r.contains(&"protected_correction".to_string()));
    }

    #[test]
    fn identifiers_and_amounts() {
        let item = ContextItem::new("f", "Pay $12,500.50 for user_9876 (123e4567-e89b-12d3-a456-426614174000).").role("user");
        let (_, r) = inspect_item_invariants(&item, &pol());
        assert!(r.contains(&"protected_identifier".to_string()));
        assert!(r.contains(&"protected_financial_amount".to_string()));
        let code = ContextItem::new("g", "send 40 EUR now");
        assert!(inspect_item_invariants(&code, &pol()).1.contains(&"protected_financial_amount".to_string()));
    }

    #[test]
    fn approval_args_and_dict_keys() {
        let item = ContextItem::new("a", json!({"approval_id": "x", "action": "wire", "state_update": {"amount": 5}})).item_type(ItemType::Approval);
        assert!(inspect_item_invariants(&item, &pol()).1.contains(&"protected_approval_args".to_string()));
        let keyed = ContextItem::new("k", json!({"account_id": "z"}));
        assert!(inspect_item_invariants(&keyed, &pol()).1.contains(&"protected_identifier".to_string()));
    }

    #[test]
    fn tools_evidence_and_plain_items() {
        let tool = ContextItem::new("t", "ok").role("tool");
        assert_eq!(inspect_item_invariants(&tool, &pol()).1, vec!["protected_tool_association".to_string()]);
        let mut ev = ContextItem::new("e", "plain");
        ev.metadata.insert("required_evidence".into(), json!(true));
        assert_eq!(inspect_item_invariants(&ev, &pol()).1, vec!["protected_required_evidence".to_string()]);
        let plain = ContextItem::new("p", "hello there");
        assert_eq!(inspect_item_invariants(&plain, &pol()), (false, vec![]));
        let off = ContextPolicy { protect_negations: false, ..pol() };
        assert!(!inspect_item_invariants(&ContextItem::new("x", "never do that"), &off).0);
    }
}
