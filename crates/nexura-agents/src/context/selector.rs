//! The conservative context selector (Python `context/selector.py`).

use std::collections::{BTreeSet, HashSet};
use std::sync::{Arc, OnceLock};

use nexura_core::Message;
use regex::Regex;
use serde_json::{Map, Value};

use super::errors::{ContextError, ContextOverflowError};
use super::estimator::{HeuristicTokenEstimator, TokenEstimator};
use super::models::{
    ContextBundle, ContextContent, ContextDecisionRecord, ContextItem, ContextItemRecord, ContextPolicy, Decision, ItemType, OverflowStrategy,
    SelectionStatus,
};
use super::projector::{bound_logs, compact_table, project_json};
use super::protection::inspect_item_invariants;
use super::pyfmt::{py_repr, take_chars};

fn secret_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)(api[_-]?key|password|secret|access_token|cookie|auth[_-]?token)(\s*[=:]\s*)[^\s,;]+").expect("static regex"))
}

fn bearer_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    R.get_or_init(|| Regex::new(r"(?i)Bearer\s+[^\s,;]+").expect("static regex"))
}

/// Scrub credentials (`api_key=...`, `password: ...`, `Bearer ...`) and cut to 200 characters.
pub fn scrub_preview(text: &str) -> String {
    let s = bearer_re().replace_all(text, "Bearer [REDACTED]");
    let s = secret_re().replace_all(&s, "${1}${2}[REDACTED]");
    if s.chars().count() > 200 {
        format!("{}...", take_chars(&s, 200))
    } else {
        s.into_owned()
    }
}

/// Scoping and audit identifiers for one selection.
#[derive(Debug, Clone, Default)]
pub struct SelectScope {
    /// Items from another workspace are omitted (`unauthorized_workspace`).
    pub current_workspace_id: Option<String>,
    /// Items whose `source_provenance` is not in the set are omitted (`unauthorized_source`).
    pub allowed_document_ids: Option<BTreeSet<String>>,
    /// Run id recorded in the decision record.
    pub run_id: Option<String>,
    /// Node id recorded in the decision record.
    pub node_id: Option<String>,
}

/// Selects and projects context at the assembly-to-model boundary.
///
/// Guarantees: the input is never mutated; protected invariants are kept exactly; protected
/// overflow fails with [`ContextError::Overflow`]; short contexts bypass selection; workspace
/// scoping, deletion and revocation are enforced.
#[derive(Clone)]
pub struct ContextSelector {
    policy: ContextPolicy,
    estimator: Arc<dyn TokenEstimator>,
}

impl std::fmt::Debug for ContextSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContextSelector").field("policy", &self.policy).finish()
    }
}

struct Rec(ContextItemRecord);

impl Rec {
    fn new(it: &ContextItem, decision: Decision, reason: &str, original: usize, projected: usize, preview: &str) -> Self {
        Rec(ContextItemRecord {
            item_id: it.item_id.clone(),
            item_type: it.item_type.as_str().to_string(),
            role: it.role.clone(),
            tool_call_id: it.tool_call_id.clone(),
            source_provenance: it.source_provenance.clone(),
            decision,
            reason: reason.to_string(),
            is_protected: false,
            protected_reasons: Vec::new(),
            original_tokens: original,
            projected_tokens: projected,
            content_preview: Some(scrub_preview(preview)),
        })
    }
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

impl ContextSelector {
    /// Selector with the default (Python heuristic) token estimator.
    pub fn new(policy: ContextPolicy) -> Self {
        Self { policy, estimator: Arc::new(HeuristicTokenEstimator) }
    }

    /// Use another token estimator.
    pub fn with_estimator(mut self, estimator: Arc<dyn TokenEstimator>) -> Self {
        self.estimator = estimator;
        self
    }

    /// The policy in force.
    pub fn policy(&self) -> &ContextPolicy {
        &self.policy
    }

    fn item_tokens(&self, it: &ContextItem) -> usize {
        self.estimator.estimate_tokens(&it.content.text()).max(1)
    }

    fn record(&self, scope: &SelectScope, status: SelectionStatus, initial: usize, projected: usize, ratio: f64, items: Vec<ContextItemRecord>) -> ContextDecisionRecord {
        ContextDecisionRecord {
            record_id: format!("ctx_dec_{}", &uuid::Uuid::new_v4().simple().to_string()[..12]),
            run_id: scope.run_id.clone(),
            node_id: scope.node_id.clone(),
            policy_version: self.policy.version.clone(),
            status,
            initial_tokens: initial,
            projected_tokens: projected,
            reduction_ratio: ratio,
            items,
            overflow_error: None,
            timestamp: now(),
            metadata: Map::new(),
        }
    }

    fn bundle(&self, messages: Vec<Message>, record: ContextDecisionRecord, total: usize, reduced: bool) -> ContextBundle {
        ContextBundle {
            messages,
            tools: None,
            decision_record: record,
            total_tokens: total,
            is_reduced: reduced,
            capacity_limit: self.policy.max_context_tokens,
            remaining_tokens: self.policy.max_context_tokens.saturating_sub(total),
        }
    }

    /// Bypass: every message item is passed through unchanged (system prompts included).
    fn bypass(&self, items: &[ContextItem], scope: &SelectScope, status: SelectionStatus, reason: &str) -> ContextBundle {
        let mut total = 0;
        let mut recs = Vec::with_capacity(items.len());
        for it in items {
            let t = self.item_tokens(it);
            total += t;
            recs.push(Rec::new(it, Decision::Included, reason, t, t, &it.content.preview_text()).0);
        }
        let messages = items
            .iter()
            .filter_map(|i| match &i.content {
                ContextContent::Message(m) => Some((**m).clone()),
                _ => None,
            })
            .collect();
        let record = self.record(scope, status, total, total, 0.0, recs);
        self.bundle(messages, record, total, false)
    }

    /// Select, project and bound candidate items. Decision records list omitted items first,
    /// then protected items (promoted tool partners last), then unprotected ones, like the
    /// Python selector; `bundle.messages` is returned in the order the items were given.
    pub fn select(&self, items: &[ContextItem], scope: &SelectScope) -> Result<ContextBundle, ContextError> {
        let policy = &self.policy;
        if !policy.enabled {
            return Ok(self.bypass(items, scope, SelectionStatus::BypassedDisabled, "policy_disabled"));
        }
        let initial: usize = items.iter().map(|i| self.item_tokens(i)).sum();
        if initial <= policy.short_context_threshold_tokens {
            return Ok(self.bypass(items, scope, SelectionStatus::BypassedShortContext, "bypassed_short_context"));
        }

        // 3. workspace scoping, deletion, revocation, document authorization
        let mut records: Vec<ContextItemRecord> = Vec::new();
        let mut eligible: Vec<(usize, &ContextItem, usize)> = Vec::new();
        for (idx, it) in items.iter().enumerate() {
            let orig = self.item_tokens(it);
            let preview = it.content.preview_text();
            let omit = |reason: &str| Rec::new(it, Decision::Omitted, reason, orig, 0, &preview).0;
            if matches!((&scope.current_workspace_id, &it.workspace_id), (Some(cur), Some(w)) if w != cur) {
                records.push(omit("unauthorized_workspace"));
            } else if it.is_deleted {
                records.push(omit("source_deleted"));
            } else if it.is_revoked {
                records.push(omit("source_revoked"));
            } else if matches!((&scope.allowed_document_ids, &it.source_provenance), (Some(allowed), Some(src)) if !allowed.contains(src)) {
                records.push(omit("unauthorized_source"));
            } else {
                eligible.push((idx, it, orig));
            }
        }

        // 4. invariants
        let mut protected: Vec<(usize, ContextContent, &ContextItem, usize, Vec<String>)> = Vec::new();
        let mut unprotected: Vec<(usize, &ContextItem, usize)> = Vec::new();
        for (idx, it, toks) in eligible {
            let (is_prot, reasons) = inspect_item_invariants(it, policy);
            if is_prot {
                protected.push((idx, it.content.clone(), it, toks, reasons));
            } else {
                unprotected.push((idx, it, toks));
            }
        }

        // 5. tool association: a partner of a protected tool item is protected too
        let tool_ids: HashSet<&str> = protected.iter().filter_map(|(_, _, it, _, _)| it.tool_call_id.as_deref()).filter(|s| !s.is_empty()).collect();
        let promoted: Vec<usize> = unprotected
            .iter()
            .enumerate()
            .filter(|(_, (_, it, _))| it.tool_call_id.as_deref().is_some_and(|id| tool_ids.contains(id)))
            .map(|(i, _)| i)
            .collect();
        for i in promoted.into_iter().rev() {
            let (idx, it, toks) = unprotected.remove(i);
            protected.push((idx, it.content.clone(), it, toks, vec!["protected_tool_association".into()]));
        }

        // 6. overflow of protected material
        let mut protected_tokens: usize = protected.iter().map(|p| p.3).sum();
        if protected_tokens > policy.max_context_tokens {
            if policy.overflow_strategy == OverflowStrategy::CompactTables {
                for p in &mut protected {
                    match p.2.item_type {
                        ItemType::Table => {
                            let (text, _, _) = compact_table(p.1.clone(), policy.max_table_rows);
                            p.3 = self.estimator.estimate_tokens(&text);
                            p.1 = ContextContent::Text(text);
                        }
                        ItemType::Log => {
                            let (text, _, _) = bound_logs(&p.1.text(), policy.max_log_lines);
                            p.3 = self.estimator.estimate_tokens(&text);
                            p.1 = ContextContent::Text(text);
                        }
                        _ => {}
                    }
                }
                protected_tokens = protected.iter().map(|p| p.3).sum();
            }
            if protected_tokens > policy.max_context_tokens {
                let ids: Vec<String> = protected.iter().map(|p| p.2.item_id.clone()).collect();
                let id_list = py_repr(&Value::Array(ids.iter().cloned().map(Value::String).collect()));
                let message = format!(
                    "Protected context ({protected_tokens} tokens) exceeds maximum capacity ({} tokens). Required protected items: {id_list}. Mandatory instructions and evidence cannot be silently discarded.",
                    policy.max_context_tokens
                );
                let mut record = self.record(scope, SelectionStatus::OverflowFailed, initial, protected_tokens, 0.0, records);
                record.overflow_error = Some(message.clone());
                return Err(ContextError::Overflow(ContextOverflowError {
                    message,
                    required_tokens: protected_tokens,
                    max_context_tokens: policy.max_context_tokens,
                    protected_tokens,
                    overflow_items: ids,
                    decision_record: Box::new(record),
                }));
            }
        }

        // 7. protected items are always included
        let mut included: Vec<(usize, ContextContent)> = Vec::new();
        let mut used = 0usize;
        for (idx, content, it, toks, reasons) in protected {
            used += toks;
            let preview = content.preview_text();
            let mut r = Rec::new(it, Decision::Included, reasons.first().map_or("protected", String::as_str), toks, toks, &preview).0;
            r.is_protected = true;
            r.protected_reasons = reasons;
            records.push(r);
            included.push((idx, content));
        }

        // 8. unprotected items fill the remaining capacity, in the order given
        for (idx, it, toks) in unprotected {
            let mut content = it.content.clone();
            let mut decision = Decision::Included;
            let mut reason = "within_budget";
            if !policy.json_projections.is_empty()
                && (it.item_type == ItemType::StructuredJson || matches!(&it.content, ContextContent::Text(_) | ContextContent::Json(Value::Object(_))))
            {
                if let Some(spec) = policy.json_projections.get(it.item_type.as_str()).filter(|s| !s.is_empty()) {
                    let projected = match &it.content {
                        ContextContent::Text(s) => project_json(&Value::String(s.clone()), Some(spec), None, true).ok().map(|v| match v {
                            Value::String(s) => ContextContent::Text(s),
                            other => ContextContent::Json(other),
                        }),
                        ContextContent::Json(v) => project_json(v, Some(spec), None, true).ok().map(ContextContent::Json),
                        ContextContent::Message(_) => None,
                    };
                    if let Some(p) = projected {
                        content = p;
                        decision = Decision::Projected;
                        reason = "json_projection_applied";
                    }
                }
            }
            if it.item_type == ItemType::Table {
                let (text, _, omitted) = compact_table(content.clone(), policy.max_table_rows);
                if omitted > 0 {
                    content = ContextContent::Text(text);
                    decision = Decision::Compacted;
                    reason = "table_rows_bounded";
                }
            }
            if it.item_type == ItemType::Log {
                let (text, _, omitted) = bound_logs(&content.text(), policy.max_log_lines);
                if omitted > 0 {
                    content = ContextContent::Text(text);
                    decision = Decision::Compacted;
                    reason = "log_lines_bounded";
                }
            }
            let item_toks = self.estimator.estimate_tokens(&content.text());
            if used + item_toks <= policy.max_context_tokens {
                used += item_toks;
                records.push(Rec::new(it, decision, reason, toks, item_toks, &content.preview_text()).0);
                included.push((idx, content));
            } else {
                records.push(Rec::new(it, Decision::Omitted, "exceeded_capacity", toks, 0, &it.content.preview_text()).0);
            }
        }

        let ratio = if initial > 0 { ((1.0 - used as f64 / initial as f64).max(0.0) * 10_000.0).round() / 10_000.0 } else { 0.0 };
        included.sort_by_key(|(idx, _)| *idx);
        let messages = included
            .into_iter()
            .filter_map(|(_, c)| match c {
                ContextContent::Message(m) => Some(*m),
                _ => None,
            })
            .collect();
        let record = self.record(scope, SelectionStatus::Applied, initial, used, ratio, records);
        Ok(self.bundle(messages, record, used, used < initial))
    }

    /// Run selection directly on conversation messages (ids `msg_<index>_<role>`; system
    /// messages are `system_prompt` items; the tool call id is the message's `tool_call_id`, or
    /// the id of its first tool call). `tools` are passed through to the bundle unchanged.
    pub fn select_messages(&self, messages: &[Message], tools: Option<Vec<Value>>, scope: &SelectScope) -> Result<ContextBundle, ContextError> {
        let items: Vec<ContextItem> = messages
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                let role = m.role.as_str();
                let call_id = m.tool_call_id.clone().filter(|s| !s.is_empty()).or_else(|| m.tool_calls.first().map(|c| c.id.clone()));
                let mut item = ContextItem::new(format!("msg_{idx}_{role}"), m.clone()).role(role);
                item.item_type = if role == "system" { ItemType::SystemPrompt } else { ItemType::Message };
                item.tool_call_id = call_id;
                item
            })
            .collect();
        let mut bundle = self.select(&items, scope)?;
        bundle.tools = tools;
        Ok(bundle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::{ToolCall, ToolResult};
    use serde_json::json;

    fn policy(max: usize, threshold: usize) -> ContextPolicy {
        ContextPolicy { enabled: true, max_context_tokens: max, short_context_threshold_tokens: threshold, ..ContextPolicy::default() }
    }

    fn sel(p: ContextPolicy) -> ContextSelector {
        ContextSelector::new(p)
    }

    fn rec<'a>(b: &'a ContextBundle, id: &str) -> &'a ContextItemRecord {
        b.decision_record.items.iter().find(|r| r.item_id == id).unwrap_or_else(|| panic!("no record {id}"))
    }

    #[test]
    fn input_is_never_mutated_and_default_policy_is_opt_in() {
        let msgs = vec![
            Message::system("You are a strict compliance auditor."),
            Message::user("Audit transfer txn_1001 for $5,000 to acc_9999."),
            Message::assistant("Preparing audit report with extensive logs..."),
        ];
        let snapshot = msgs.clone();
        let b = sel(policy(100, 10)).select_messages(&msgs, None, &SelectScope::default()).unwrap();
        assert_eq!(msgs, snapshot);
        assert_eq!(b.decision_record.status, SelectionStatus::Applied);

        let off = sel(ContextPolicy::default()).select_messages(&[Message::user("Hello there!")], None, &SelectScope::default()).unwrap();
        assert_eq!(off.decision_record.status, SelectionStatus::BypassedDisabled);
        assert!(!off.is_reduced);
        assert_eq!(off.messages.len(), 1);
        assert_eq!(off.decision_record.items[0].reason, "policy_disabled");
    }

    #[test]
    fn bypass_keeps_system_messages() {
        let msgs = vec![Message::system("Be careful."), Message::user("Ping")];
        for p in [ContextPolicy::default(), ContextPolicy { enabled: true, ..ContextPolicy::default() }] {
            let b = sel(p).select_messages(&msgs, None, &SelectScope::default()).unwrap();
            assert_eq!(b.messages, msgs);
        }
    }

    #[test]
    fn short_context_bypasses_selection() {
        let p = ContextPolicy { enabled: true, short_context_threshold_tokens: 500, ..ContextPolicy::default() };
        let b = sel(p).select_messages(&[Message::user("Ping")], None, &SelectScope::default()).unwrap();
        assert_eq!(b.decision_record.status, SelectionStatus::BypassedShortContext);
        assert!(!b.is_reduced);
        assert_eq!(b.decision_record.items[0].reason, "bypassed_short_context");
        assert_eq!(b.total_tokens, b.decision_record.initial_tokens);
    }

    #[test]
    fn protected_overflow_fails_explicitly_with_the_record() {
        let items = vec![
            ContextItem::new("sys_prompt", "Mandatory base instruction ".repeat(50)).item_type(ItemType::SystemPrompt).role("system"),
            ContextItem::new("mandatory_negation", "Do not proceed! ".repeat(50)).role("user"),
        ];
        let err = sel(policy(100, 20)).select(&items, &SelectScope::default()).unwrap_err();
        let ContextError::Overflow(o) = err else { panic!("expected overflow") };
        assert!(o.required_tokens > 100);
        assert_eq!(o.max_context_tokens, 100);
        assert_eq!(o.overflow_items, vec!["sys_prompt".to_string(), "mandatory_negation".to_string()]);
        assert!(o.message.contains("Mandatory instructions and evidence cannot be silently discarded"));
        assert!(o.message.contains("['sys_prompt', 'mandatory_negation']"));
        assert_eq!(o.decision_record.status, SelectionStatus::OverflowFailed);
        assert_eq!(o.decision_record.overflow_error.as_deref(), Some(o.message.as_str()));
        let as_nexura: nexura_core::NexuraError = ContextError::Overflow(o).into();
        assert!(as_nexura.to_string().contains("Protected context"));
    }

    #[test]
    fn compact_tables_overflow_strategy() {
        let rows = Value::Array((0..100).map(|i| json!({"id": format!("row_{i}"), "val": format!("data_{i}")})).collect());
        // unprotected tables are compacted while packing, whatever the strategy
        let plain = vec![ContextItem::new("table_0", rows.clone()).item_type(ItemType::Table)];
        let b = sel(policy(200, 10)).select(&plain, &SelectScope::default()).unwrap();
        assert_eq!(b.decision_record.status, SelectionStatus::Applied);
        let items = vec![ContextItem::new("table_1", rows).item_type(ItemType::Table).required_evidence()];
        let p = ContextPolicy { overflow_strategy: OverflowStrategy::CompactTables, max_table_rows: 5, ..policy(200, 10) };
        let b = sel(p).select(&items, &SelectScope::default()).unwrap();
        assert_eq!(b.decision_record.status, SelectionStatus::Applied);
        assert!(b.is_reduced);
        // the same table with the default strategy cannot fit
        assert!(matches!(sel(policy(200, 10)).select(&items, &SelectScope::default()), Err(ContextError::Overflow(_))));
    }

    #[test]
    fn revoked_and_deleted_sources_are_omitted() {
        let items = vec![
            ContextItem::new("chunk_valid", "Valid policy terms.").item_type(ItemType::RetrievalChunk).source("doc_1"),
            ContextItem::new("chunk_deleted", "Deleted sensitive policy terms.").item_type(ItemType::RetrievalChunk).source("doc_2").deleted(),
            ContextItem::new("chunk_revoked", "Revoked compliance terms.").item_type(ItemType::RetrievalChunk).source("doc_3").revoked(),
        ];
        let b = sel(policy(1000, 5)).select(&items, &SelectScope::default()).unwrap();
        assert_eq!(rec(&b, "chunk_valid").decision, Decision::Included);
        assert_eq!((rec(&b, "chunk_deleted").decision, rec(&b, "chunk_deleted").reason.as_str()), (Decision::Omitted, "source_deleted"));
        assert_eq!((rec(&b, "chunk_revoked").decision, rec(&b, "chunk_revoked").reason.as_str()), (Decision::Omitted, "source_revoked"));
        assert_eq!(rec(&b, "chunk_deleted").projected_tokens, 0);
    }

    #[test]
    fn workspace_and_document_scoping() {
        let items = vec![
            ContextItem::new("ws_current", "Finance workspace document.").workspace("ws_finance").source("doc_ok"),
            ContextItem::new("ws_foreign", "HR confidential payroll data.").workspace("ws_hr"),
            ContextItem::new("doc_foreign", "Some other document text.").source("doc_nope"),
            ContextItem::new("no_scope", "Unscoped note stays."),
        ];
        let scope = SelectScope {
            current_workspace_id: Some("ws_finance".into()),
            allowed_document_ids: Some(["doc_ok".to_string()].into()),
            ..SelectScope::default()
        };
        let b = sel(policy(1000, 5)).select(&items, &scope).unwrap();
        assert_eq!(rec(&b, "ws_current").decision, Decision::Included);
        assert_eq!(rec(&b, "ws_foreign").reason, "unauthorized_workspace");
        assert_eq!(rec(&b, "doc_foreign").reason, "unauthorized_source");
        assert_eq!(rec(&b, "no_scope").decision, Decision::Included);
    }

    #[test]
    fn tool_association_is_preserved() {
        let call = ToolCall::new("call_99", "query_ledger", json!({"account": "acc_123"}));
        let result = ToolResult {
            tool_call_id: "call_99".into(),
            name: "query_ledger".into(),
            content: "Account balance: $1,000,000 (protected financial invariant)".into(),
            is_error: false,
        };
        let msgs = vec![Message::assistant_tool_calls(None, vec![call]), Message::tool(&result)];
        let b = sel(policy(500, 10)).select_messages(&msgs, None, &SelectScope::default()).unwrap();
        let included: Vec<_> = b.decision_record.items.iter().filter(|i| i.decision == Decision::Included).map(|i| i.tool_call_id.clone()).collect();
        assert!(included.contains(&Some("call_99".to_string())));
        assert_eq!(b.messages, msgs);
    }

    #[test]
    fn promotion_rescues_the_call_when_tool_protection_is_off() {
        let call = ToolCall::new("call_7", "f", json!({}));
        let msgs = vec![
            Message::assistant_tool_calls(Some("calling".into()), vec![call]),
            Message::tool(&ToolResult { tool_call_id: "call_7".into(), name: "f".into(), content: "Balance is $5.00".into(), is_error: false }),
        ];
        let p = ContextPolicy { protect_tool_associations: false, protect_identifiers: false, ..policy(500, 1) };
        let b = sel(p).select_messages(&msgs, None, &SelectScope::default()).unwrap();
        let call_rec = rec(&b, "msg_0_assistant");
        assert!(call_rec.is_protected);
        assert_eq!(call_rec.protected_reasons, vec!["protected_tool_association".to_string()]);
        assert_eq!(b.messages.len(), 2);
    }

    #[test]
    fn unprotected_items_fill_capacity_in_order_and_output_keeps_transcript_order() {
        let msgs = vec![
            Message::system("Be brief."),
            Message::user("first plain question about the weather today please"),
            Message::assistant("first plain answer about sunshine and gentle breezes"),
            Message::user("second plain question about the weather tomorrow please"),
            Message::assistant("second plain answer about clouds and light drizzle"),
        ];
        let b = sel(policy(60, 5)).select_messages(&msgs, None, &SelectScope::default()).unwrap();
        // the system prompt is protected, the rest packs oldest-first until the capacity is used
        assert!(rec(&b, "msg_0_system").is_protected);
        let kept: Vec<&str> = b.messages.iter().map(Message::text).collect();
        assert_eq!(kept.first(), Some(&"Be brief."));
        assert!(b.is_reduced);
        assert!(b.total_tokens <= 60);
        assert_eq!(b.remaining_tokens, 60 - b.total_tokens);
        // transcript order is kept
        let positions: Vec<usize> = kept.iter().map(|t| msgs.iter().position(|m| m.text() == *t).unwrap()).collect();
        assert!(positions.windows(2).all(|w| w[0] < w[1]));
        // decision-record order follows the Python selector: protected before unprotected
        let ids: Vec<&str> = b.decision_record.items.iter().map(|r| r.item_id.as_str()).collect();
        assert_eq!(ids[0], "msg_0_system");
        assert!(b.decision_record.items.iter().any(|r| r.reason == "exceeded_capacity"));
        let ratio = (1.0 - b.total_tokens as f64 / b.decision_record.initial_tokens as f64) * 10_000.0;
        assert!((b.decision_record.reduction_ratio * 10_000.0 - ratio.round()).abs() < 1e-6);
    }

    #[test]
    fn json_projection_compaction_and_log_bounding_in_packing() {
        let mut p = policy(5000, 5);
        p.json_projections.insert("structured_json".into(), vec!["keep".into()]);
        p.max_table_rows = 2;
        p.max_log_lines = 3;
        let table = "h\n1\n2\n3\n4";
        let logs = "l1\nl2\nl3\nl4\nl5";
        let items = vec![
            ContextItem::new("j", json!({"keep": "yes", "drop": "no", "status": "ok"})).item_type(ItemType::StructuredJson),
            ContextItem::new("t", table).item_type(ItemType::Table),
            ContextItem::new("l", logs).item_type(ItemType::Log),
        ];
        let b = sel(p).select(&items, &SelectScope::default()).unwrap();
        assert_eq!((rec(&b, "j").decision, rec(&b, "j").reason.as_str()), (Decision::Projected, "json_projection_applied"));
        assert!(!rec(&b, "j").content_preview.as_deref().unwrap().contains("drop"));
        assert_eq!((rec(&b, "t").decision, rec(&b, "t").reason.as_str()), (Decision::Compacted, "table_rows_bounded"));
        assert_eq!((rec(&b, "l").decision, rec(&b, "l").reason.as_str()), (Decision::Compacted, "log_lines_bounded"));
        assert!(rec(&b, "l").projected_tokens > 0);
    }

    #[test]
    fn credentials_are_scrubbed_from_previews() {
        let item = ContextItem::new("sec_1", "Authorization: Bearer sk-live-secret-key-12345; password=supersecret");
        let b = sel(policy(1000, 5)).select(&[item], &SelectScope::default()).unwrap();
        let preview = b.decision_record.items[0].content_preview.clone().unwrap();
        assert!(!preview.contains("sk-live-secret-key-12345") && !preview.contains("supersecret"));
        assert!(preview.contains("[REDACTED]"));
        // disabled policies scrub too, and previews are cut at 200 characters
        let long = ContextItem::new("long", "é".repeat(300));
        let b = sel(ContextPolicy::default()).select(&[long], &SelectScope::default()).unwrap();
        let p = b.decision_record.items[0].content_preview.clone().unwrap();
        assert_eq!(p.chars().count(), 203);
        assert!(p.ends_with("..."));
        assert_eq!(scrub_preview("api_key = abc, x"), "api_key = [REDACTED], x");
    }

    #[test]
    fn records_serialize_like_python_and_pass_tools_through() {
        let tools = vec![json!({"type": "function", "function": {"name": "f"}})];
        let b = sel(policy(1000, 5)).select_messages(&[Message::user("hello there world")], Some(tools.clone()), &SelectScope { run_id: Some("run-1".into()), node_id: Some("a:turn-1".into()), ..SelectScope::default() }).unwrap();
        assert_eq!(b.tools, Some(tools));
        let d = b.decision_record.to_dict();
        assert_eq!(d["run_id"], "run-1");
        assert_eq!(d["node_id"], "a:turn-1");
        assert_eq!(d["policy_version"], "2026.10");
        assert_eq!(d["status"], "applied");
        assert!(d["record_id"].as_str().unwrap().starts_with("ctx_dec_") && d["record_id"].as_str().unwrap().len() == 20);
        assert_eq!(d["items"][0]["decision"], "included");
        assert_eq!(d["items"][0]["item_id"], "msg_0_user");
        assert!(d["timestamp"].as_f64().unwrap() > 1.0e9);
    }
}
