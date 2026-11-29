//! Run events: the ordered contract between the runner and its consumers.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Event type tags (snake_case on the wire).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum RunEventType {
    RunStarted,
    ModelStarted,
    ModelCompleted,
    ToolStarted,
    ToolCompleted,
    FinalOutput,
    RunCompleted,
    RunFailed,
    RunCancelled,
    TextDelta,
    Retry,
    Handoff,
    RunPaused,
    AgentStarted,
    PartialOutput,
    ToolCallDelta,
    Custom,
    GuardrailDecision,
    GuardrailTripped,
    TeamStarted,
    TeamCompleted,
    TeamPaused,
    TeamFailed,
    MemberStarted,
    MemberCompleted,
    MemberFailed,
    WorkflowStarted,
    WorkflowCompleted,
    WorkflowPaused,
    WorkflowFailed,
    NodeStarted,
    NodeCompleted,
    NodePaused,
    NodeFailed,
}

impl RunEventType {
    /// The snake_case wire name.
    pub fn as_str(&self) -> String {
        serde_json::to_value(self).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
    }
}

/// One event of a run. `data` payload keys are listed in the spec (section 1.4).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunEvent {
    /// Event type (`"type"` on the wire).
    #[serde(rename = "type")]
    pub kind: RunEventType,
    /// Id of the run that produced the event.
    pub run_id: String,
    /// Unix timestamp in seconds.
    pub timestamp: f64,
    /// Payload.
    #[serde(default)]
    pub data: Map<String, Value>,
}

impl RunEvent {
    /// Build an event stamped with the current time.
    pub fn new(kind: RunEventType, run_id: impl Into<String>, data: Map<String, Value>) -> Self {
        Self { kind, run_id: run_id.into(), timestamp: now_secs(), data }
    }

    /// True for the final event of a top-level run or team (no `member_path`).
    pub fn is_terminal(&self) -> bool {
        use RunEventType::*;
        let has_path = match self.data.get("member_path") {
            None | Some(Value::Null) => false,
            Some(Value::Array(a)) => !a.is_empty(),
            Some(Value::String(s)) => !s.is_empty(),
            Some(_) => true,
        };
        !has_path && matches!(
                self.kind,
                RunCompleted | RunFailed | RunCancelled | RunPaused | TeamCompleted | TeamPaused | TeamFailed | WorkflowCompleted | WorkflowPaused | WorkflowFailed
            )
    }
}

/// Current unix time in seconds.
pub fn now_secs() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Build a JSON object from `(key, value)` pairs.
#[macro_export]
macro_rules! data {
    ($($k:expr => $v:expr),* $(,)?) => {{
        #[allow(unused_mut)]
        let mut m = serde_json::Map::new();
        $( m.insert($k.to_string(), serde_json::json!($v)); )*
        m
    }};
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_names_and_terminal() {
        assert_eq!(RunEventType::ToolCallDelta.as_str(), "tool_call_delta");
        let e = RunEvent::new(RunEventType::RunCompleted, "r", Map::new());
        assert!(e.is_terminal());
        let mut d = Map::new();
        d.insert("member_path".into(), serde_json::json!(["a"]));
        assert!(!RunEvent::new(RunEventType::RunCompleted, "r", d).is_terminal());
        assert!(!RunEvent::new(RunEventType::FinalOutput, "r", Map::new()).is_terminal());
        let j = serde_json::to_value(&e).unwrap();
        assert_eq!(j["type"], "run_completed");
    }
}
