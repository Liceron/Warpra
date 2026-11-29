//! Policy, item, record and bundle types of context selection (Python `context/models.py`).

use std::collections::BTreeMap;

use nexura_core::Message;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use super::pyfmt::{py_repr, py_str};

/// Configuration for inspectable conservative context selection. Opt-in: `enabled` is false by
/// default, and contexts under `short_context_threshold_tokens` bypass selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextPolicy {
    /// Policy identifier.
    pub policy_id: String,
    /// Policy version (copied into every decision record).
    pub version: String,
    /// Selection runs only when true.
    pub enabled: bool,
    /// Capacity of the selected context in estimated tokens.
    pub max_context_tokens: usize,
    /// Contexts up to this many tokens bypass selection.
    pub short_context_threshold_tokens: usize,
    /// What to do when protected items exceed the capacity.
    pub overflow_strategy: OverflowStrategy,
    /// Protect system prompts.
    pub protect_instructions: bool,
    /// Protect user corrections ("scratch that", "actually").
    pub protect_corrections: bool,
    /// Protect negations ("do not", "never").
    pub protect_negations: bool,
    /// Protect identifiers (UUIDs, `call_`/`acc_`/... ids, items with a tool call id).
    pub protect_identifiers: bool,
    /// Protect currency amounts.
    pub protect_financial_amounts: bool,
    /// Protect approval items and gated-effect payloads.
    pub protect_approval_arguments: bool,
    /// Protect tool calls, tool results and tool definitions.
    pub protect_tool_associations: bool,
    /// Protect items flagged as required evidence.
    pub protect_required_evidence: bool,
    /// Explicit field projections by item type (`item_type -> allowed keys`).
    pub json_projections: BTreeMap<String, Vec<String>>,
    /// Maximum rows kept when compacting a table.
    pub max_table_rows: usize,
    /// Maximum lines kept when bounding a log.
    pub max_log_lines: usize,
    /// Free-form metadata.
    pub metadata: Map<String, Value>,
}

impl Default for ContextPolicy {
    fn default() -> Self {
        Self {
            policy_id: "conservative_context_selection".into(),
            version: "2026.10".into(),
            enabled: false,
            max_context_tokens: 4096,
            short_context_threshold_tokens: 1024,
            overflow_strategy: OverflowStrategy::Fail,
            protect_instructions: true,
            protect_corrections: true,
            protect_negations: true,
            protect_identifiers: true,
            protect_financial_amounts: true,
            protect_approval_arguments: true,
            protect_tool_associations: true,
            protect_required_evidence: true,
            json_projections: BTreeMap::new(),
            max_table_rows: 50,
            max_log_lines: 100,
            metadata: Map::new(),
        }
    }
}

impl ContextPolicy {
    /// An enabled policy with the given capacity and the default threshold.
    pub fn enabled(max_context_tokens: usize) -> Self {
        Self { enabled: true, max_context_tokens, ..Self::default() }
    }
}

/// Overflow handling when protected items exceed `max_context_tokens`.
///
/// The Python selector only acts on `CompactTables`; `TruncateUnprotected` is accepted for
/// configuration compatibility and behaves exactly like `Fail` (unprotected items are always
/// dropped first anyway).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverflowStrategy {
    /// Raise a [`ContextOverflowError`](super::ContextOverflowError).
    #[default]
    Fail,
    /// Compact protected tables and bound protected logs first, fail if still too big.
    CompactTables,
    /// Accepted for compatibility; same as `Fail`.
    TruncateUnprotected,
}

/// Kind of a context item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemType {
    /// A conversation message.
    #[default]
    Message,
    /// A system prompt.
    SystemPrompt,
    /// A tool definition.
    ToolDefinition,
    /// A retrieved document chunk.
    RetrievalChunk,
    /// Structured JSON.
    StructuredJson,
    /// A table (JSON rows, markdown or delimited text).
    Table,
    /// Log text.
    Log,
    /// An approval record.
    Approval,
}

impl ItemType {
    /// The snake_case name used in decision records.
    pub fn as_str(&self) -> &'static str {
        match self {
            ItemType::Message => "message",
            ItemType::SystemPrompt => "system_prompt",
            ItemType::ToolDefinition => "tool_definition",
            ItemType::RetrievalChunk => "retrieval_chunk",
            ItemType::StructuredJson => "structured_json",
            ItemType::Table => "table",
            ItemType::Log => "log",
            ItemType::Approval => "approval",
        }
    }
}

/// Content of a candidate item.
#[derive(Debug, Clone, PartialEq)]
pub enum ContextContent {
    /// Plain text.
    Text(String),
    /// A JSON value (dict, list, ...).
    Json(Value),
    /// A conversation message (the only content that ends up in [`ContextBundle::messages`]).
    Message(Box<Message>),
}

impl Default for ContextContent {
    fn default() -> Self {
        ContextContent::Text(String::new())
    }
}

impl From<&str> for ContextContent {
    fn from(s: &str) -> Self {
        ContextContent::Text(s.into())
    }
}
impl From<String> for ContextContent {
    fn from(s: String) -> Self {
        ContextContent::Text(s)
    }
}
impl From<Value> for ContextContent {
    fn from(v: Value) -> Self {
        ContextContent::Json(v)
    }
}
impl From<Message> for ContextContent {
    fn from(m: Message) -> Self {
        ContextContent::Message(Box::new(m))
    }
}

impl ContextContent {
    /// The text the estimator and the protection regexes see (Python `str(content)` for text and
    /// dicts, the message text for messages; a message without text is rendered as its JSON).
    pub fn text(&self) -> String {
        match self {
            ContextContent::Text(s) => s.clone(),
            ContextContent::Json(v) => py_str(v),
            ContextContent::Message(m) => match m.content.as_deref() {
                Some(t) if !t.is_empty() => t.to_string(),
                _ => serde_json::to_string(m.as_ref()).unwrap_or_default(),
            },
        }
    }

    /// Text for protection checks: dicts are `"key: value"` pairs joined by spaces.
    pub(crate) fn extract_text(&self) -> String {
        match self {
            ContextContent::Json(Value::Object(m)) => m.iter().map(|(k, v)| format!("{k}: {}", py_str(v))).collect::<Vec<_>>().join(" "),
            other => other.text(),
        }
    }

    /// `repr`-like rendering used for previews of non-text content.
    pub(crate) fn preview_text(&self) -> String {
        match self {
            ContextContent::Json(v) => py_repr(v),
            other => other.text(),
        }
    }
}

/// An individual candidate unit evaluated for context assembly.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ContextItem {
    /// Stable id used in decision records.
    pub item_id: String,
    /// Kind of item.
    pub item_type: ItemType,
    /// The content.
    pub content: ContextContent,
    /// Message role, when known.
    pub role: Option<String>,
    /// Tool call this item belongs to.
    pub tool_call_id: Option<String>,
    /// Tool this item belongs to.
    pub tool_name: Option<String>,
    /// Source document id (checked against `allowed_document_ids`).
    pub source_provenance: Option<String>,
    /// Workspace the item belongs to (checked against `current_workspace_id`).
    pub workspace_id: Option<String>,
    /// The source was deleted.
    pub is_deleted: bool,
    /// Access to the source was revoked.
    pub is_revoked: bool,
    /// The item is required evidence.
    pub is_required_evidence: bool,
    /// Free-form metadata (`required_evidence: true` also marks required evidence).
    pub metadata: Map<String, Value>,
}

impl ContextItem {
    /// A message-type item with the given id and content.
    pub fn new(item_id: impl Into<String>, content: impl Into<ContextContent>) -> Self {
        Self { item_id: item_id.into(), content: content.into(), ..Self::default() }
    }
    /// Set the item type.
    pub fn item_type(mut self, t: ItemType) -> Self {
        self.item_type = t;
        self
    }
    /// Set the role.
    pub fn role(mut self, r: impl Into<String>) -> Self {
        self.role = Some(r.into());
        self
    }
    /// Set the tool call id.
    pub fn tool_call_id(mut self, id: impl Into<String>) -> Self {
        self.tool_call_id = Some(id.into());
        self
    }
    /// Set the source document id.
    pub fn source(mut self, s: impl Into<String>) -> Self {
        self.source_provenance = Some(s.into());
        self
    }
    /// Set the workspace id.
    pub fn workspace(mut self, w: impl Into<String>) -> Self {
        self.workspace_id = Some(w.into());
        self
    }
    /// Mark the source deleted.
    pub fn deleted(mut self) -> Self {
        self.is_deleted = true;
        self
    }
    /// Mark the source revoked.
    pub fn revoked(mut self) -> Self {
        self.is_revoked = true;
        self
    }
    /// Mark as required evidence.
    pub fn required_evidence(mut self) -> Self {
        self.is_required_evidence = true;
        self
    }
}

/// What happened to one item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// Kept as is.
    Included,
    /// Dropped.
    Omitted,
    /// Kept after a JSON projection.
    Projected,
    /// Kept after table / log compaction.
    Compacted,
}

impl Decision {
    /// Wire name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Decision::Included => "included",
            Decision::Omitted => "omitted",
            Decision::Projected => "projected",
            Decision::Compacted => "compacted",
        }
    }
}

/// Persisted decision record for an individual context item.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextItemRecord {
    /// Item id.
    pub item_id: String,
    /// Item type name.
    pub item_type: String,
    /// Role, when known.
    pub role: Option<String>,
    /// Tool call id, when any.
    pub tool_call_id: Option<String>,
    /// Source document id, when any.
    pub source_provenance: Option<String>,
    /// Outcome.
    pub decision: Decision,
    /// Why (`policy_disabled`, `bypassed_short_context`, `unauthorized_workspace`, `source_deleted`,
    /// `source_revoked`, `unauthorized_source`, `within_budget`, `exceeded_capacity`,
    /// `json_projection_applied`, `table_rows_bounded`, `log_lines_bounded` or the first
    /// protection reason).
    pub reason: String,
    /// The item was protected.
    pub is_protected: bool,
    /// All protection reasons.
    pub protected_reasons: Vec<String>,
    /// Estimated tokens before selection.
    pub original_tokens: usize,
    /// Estimated tokens after selection (0 when omitted).
    pub projected_tokens: usize,
    /// Secret-scrubbed preview, at most 200 characters.
    pub content_preview: Option<String>,
}

impl ContextItemRecord {
    /// JSON form (same keys as Python `to_dict`).
    pub fn to_dict(&self) -> Value {
        json!({
            "item_id": self.item_id,
            "item_type": self.item_type,
            "role": self.role,
            "tool_call_id": self.tool_call_id,
            "source_provenance": self.source_provenance,
            "decision": self.decision.as_str(),
            "reason": self.reason,
            "is_protected": self.is_protected,
            "protected_reasons": self.protected_reasons,
            "original_tokens": self.original_tokens,
            "projected_tokens": self.projected_tokens,
            "content_preview": self.content_preview,
        })
    }
}

/// Overall outcome of one selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionStatus {
    /// Selection ran.
    Applied,
    /// The context was short enough to skip selection.
    BypassedShortContext,
    /// The policy is disabled.
    BypassedDisabled,
    /// Protected items did not fit.
    OverflowFailed,
}

impl SelectionStatus {
    /// Wire name.
    pub fn as_str(&self) -> &'static str {
        match self {
            SelectionStatus::Applied => "applied",
            SelectionStatus::BypassedShortContext => "bypassed_short_context",
            SelectionStatus::BypassedDisabled => "bypassed_disabled",
            SelectionStatus::OverflowFailed => "overflow_failed",
        }
    }
}

/// Audit record of all decisions made for one model invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextDecisionRecord {
    /// `ctx_dec_<12 hex>`.
    pub record_id: String,
    /// Run id, when known.
    pub run_id: Option<String>,
    /// Node id, when known.
    pub node_id: Option<String>,
    /// Policy version.
    pub policy_version: String,
    /// Outcome.
    pub status: SelectionStatus,
    /// Estimated tokens of all candidates.
    pub initial_tokens: usize,
    /// Estimated tokens kept.
    pub projected_tokens: usize,
    /// `1 - projected / initial`, rounded to 4 places.
    pub reduction_ratio: f64,
    /// Per-item decisions.
    pub items: Vec<ContextItemRecord>,
    /// The overflow message when `status` is `OverflowFailed`.
    pub overflow_error: Option<String>,
    /// Unix timestamp in seconds.
    pub timestamp: f64,
    /// Free-form metadata.
    pub metadata: Map<String, Value>,
}

impl ContextDecisionRecord {
    /// JSON form (same keys as Python `to_dict`).
    pub fn to_dict(&self) -> Value {
        json!({
            "record_id": self.record_id,
            "run_id": self.run_id,
            "node_id": self.node_id,
            "policy_version": self.policy_version,
            "status": self.status.as_str(),
            "initial_tokens": self.initial_tokens,
            "projected_tokens": self.projected_tokens,
            "reduction_ratio": self.reduction_ratio,
            "items": self.items.iter().map(ContextItemRecord::to_dict).collect::<Vec<_>>(),
            "overflow_error": self.overflow_error,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        })
    }
}

/// Final assembled context ready for the model call.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextBundle {
    /// The selected messages, in transcript order.
    pub messages: Vec<Message>,
    /// Tool definitions passed through unchanged.
    pub tools: Option<Vec<Value>>,
    /// What was kept, dropped or shrunk, and why.
    pub decision_record: ContextDecisionRecord,
    /// Estimated tokens of the selection.
    pub total_tokens: usize,
    /// True when fewer tokens than the candidates.
    pub is_reduced: bool,
    /// The policy's capacity.
    pub capacity_limit: usize,
    /// `capacity_limit - total_tokens`, floored at 0.
    pub remaining_tokens: usize,
}
