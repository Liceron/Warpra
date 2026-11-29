//! Optional agent harness assembled from normal tools: skills, filesystem and a todo list.
//!
//! Port of the Python `Harness`. Every capability is separately opt-in. No shell is installed,
//! and skill `tools` metadata grants no permissions.

use std::sync::Arc;

use async_trait::async_trait;
use nexura_agents::{AgentTool, RunContext, RunTool};
use nexura_core::{NexuraError, ToolEffect, ToolOutput, ToolSpec};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::filesystem::ScopedFilesystem;
use crate::integration::to_agent_tool;
use crate::skills::SkillLibrary;

/// State key holding the todo list.
pub const TODO_STATE_KEY: &str = "nexura.todos";
/// State key holding the todo revision counter.
pub const TODO_REVISION_KEY: &str = "nexura.todos.revision";

/// Status of a todo item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    /// Not started.
    Pending,
    /// Being worked on.
    InProgress,
    /// Done.
    Completed,
}

/// One task, identified across plan replacements by its unique id.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct TodoItem {
    /// 1..64 characters.
    pub id: String,
    /// 1..1000 characters.
    pub text: String,
    /// Defaults to pending.
    #[serde(default = "pending")]
    pub status: TodoStatus,
}

fn pending() -> TodoStatus {
    TodoStatus::Pending
}

struct WriteTodos {
    approval: bool,
}

struct ReadTodos;

fn invalid(tool: &str, message: impl Into<String>) -> NexuraError {
    NexuraError::ToolValidation { tool: tool.into(), message: message.into() }
}

#[async_trait]
impl RunTool for WriteTodos {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            "write_todos",
            "Replace the task list (at most 100 unique items); use [] to clear it.",
            json!({"type":"object","properties":{"items":{"type":"array","maxItems":100,"items":{"type":"object","properties":{
                "id":{"type":"string","minLength":1,"maxLength":64},
                "text":{"type":"string","minLength":1,"maxLength":1000},
                "status":{"type":"string","enum":["pending","in_progress","completed"]}
            },"required":["id","text"],"additionalProperties":false}}},"required":["items"]}),
        )
    }
    fn effect(&self) -> ToolEffect {
        ToolEffect::Idempotent
    }
    fn requires_approval(&self) -> bool {
        self.approval
    }
    fn origin(&self) -> String {
        "harness:todo".into()
    }
    async fn call(&self, arguments: Value, ctx: &RunContext) -> nexura_core::Result<ToolOutput> {
        let items: Vec<TodoItem> = serde_json::from_value(arguments.get("items").cloned().unwrap_or(Value::Null)).map_err(|e| invalid("write_todos", e.to_string()))?;
        let unique: std::collections::BTreeSet<&String> = items.iter().map(|i| &i.id).collect();
        if items.len() > 100 || unique.len() != items.len() {
            return Err(invalid("write_todos", "todos require at most 100 items with unique ids"));
        }
        if items.iter().any(|i| i.id.is_empty() || i.id.chars().count() > 64 || i.text.is_empty() || i.text.chars().count() > 1000) {
            return Err(invalid("write_todos", "todo ids need 1-64 characters and texts 1-1000 characters"));
        }
        let plan = serde_json::to_value(&items).map_err(|e| NexuraError::Serialization(e.to_string()))?;
        let version = ctx.state_update(|m| {
            let version = m.get(TODO_REVISION_KEY).and_then(|r| r.get("version")).and_then(Value::as_u64).unwrap_or(0) + 1;
            m.insert(TODO_STATE_KEY.into(), plan.clone());
            m.insert(TODO_REVISION_KEY.into(), json!({"version": version}));
            version
        });
        let count = |s: TodoStatus| items.iter().filter(|i| i.status == s).count();
        // only counts leave the process: never model-supplied strings
        ctx.emit(
            "nexura.todos_updated",
            json!({"version": version, "count": items.len(), "status_counts": {
                "pending": count(TodoStatus::Pending), "in_progress": count(TodoStatus::InProgress), "completed": count(TodoStatus::Completed)}}),
        )?;
        Ok(ToolOutput::json(plan))
    }
}

#[async_trait]
impl RunTool for ReadTodos {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new("read_todos", "Read the current run's task list.", json!({"type":"object","properties":{}}))
    }
    fn effect(&self) -> ToolEffect {
        ToolEffect::Pure
    }
    fn origin(&self) -> String {
        "harness:todo".into()
    }
    async fn call(&self, _arguments: Value, ctx: &RunContext) -> nexura_core::Result<ToolOutput> {
        Ok(ToolOutput::json(ctx.state_get(TODO_STATE_KEY).unwrap_or_else(|| json!([]))))
    }
}

/// `write_todos` and `read_todos` as agent tools.
pub fn todo_tools(requires_approval: bool) -> Vec<AgentTool> {
    vec![AgentTool::from_run_tool(Arc::new(WriteTodos { approval: requires_approval })), AgentTool::from_run_tool(Arc::new(ReadTodos))]
}

/// Which harness capabilities an agent gets.
#[derive(Clone, Default)]
pub struct Harness {
    /// Skills: catalog in the prompt, `load_skill` and `read_skill_resource` tools.
    pub skills: Option<SkillLibrary>,
    /// Filesystem tools over a shared workspace.
    pub filesystem: Option<ScopedFilesystem>,
    /// `write_todos` / `read_todos`.
    pub todo: bool,
    /// Gate every write (filesystem writes and todo replacement) behind approval.
    pub require_write_approval: bool,
}

impl Harness {
    /// Empty harness.
    pub fn new() -> Self {
        Self::default()
    }

    /// Build normal agent tools for the enabled capabilities. `existing_tool_names` are the
    /// tools the agent already has (a skill's `tools` are reported against them plus these).
    pub fn build_tools(&self, existing_tool_names: &[String]) -> Vec<AgentTool> {
        let mut tools: Vec<AgentTool> = Vec::new();
        if self.todo {
            tools.extend(todo_tools(self.require_write_approval));
        }
        if let Some(fs) = &self.filesystem {
            tools.extend(fs.tools(self.require_write_approval).into_iter().map(to_agent_tool));
        }
        if let Some(lib) = self.skills.as_ref().filter(|l| !l.names().is_empty()) {
            let mut available: Vec<String> = existing_tool_names.to_vec();
            available.extend(tools.iter().map(AgentTool::name));
            tools.push(to_agent_tool(lib.loader_tool(None, available, None, true)));
            tools.push(to_agent_tool(lib.resource_tool(None)));
        }
        tools
    }

    /// Only skill names and descriptions enter the system prompt (empty without skills).
    pub fn catalog(&self) -> String {
        match &self.skills {
            Some(l) if !l.names().is_empty() => l.catalog(None, None),
            _ => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filesystem::FsLimits;
    use crate::skills::{Skill, SkillSpec};

    fn lib() -> SkillLibrary {
        let l = SkillLibrary::new();
        l.add(Skill::new(SkillSpec { name: "refunds".into(), description: "Refund policy.".into(), instructions: "Do it.".into(), tools: vec!["issue_refund".into(), "fs_read".into()], ..Default::default() }).unwrap(), &[]).unwrap();
        l
    }

    #[test]
    fn tool_assembly_and_catalog() {
        assert!(Harness::new().build_tools(&[]).is_empty());
        assert_eq!(Harness::new().catalog(), "");
        let h = Harness { skills: Some(lib()), filesystem: Some(ScopedFilesystem::memory(FsLimits::default()).unwrap()), todo: true, require_write_approval: true };
        let tools = h.build_tools(&["issue_refund".to_string()]);
        let names: Vec<String> = tools.iter().map(AgentTool::name).collect();
        assert_eq!(names, ["write_todos", "read_todos", "fs_read", "fs_list", "fs_search", "fs_write", "fs_edit", "load_skill", "read_skill_resource"]);
        let by = |n: &str| tools.iter().find(|t| t.name() == n).unwrap();
        assert!(by("write_todos").info().requires_approval && !by("read_todos").info().requires_approval);
        assert!(by("fs_write").info().requires_approval && by("fs_edit").info().requires_approval && !by("fs_read").info().requires_approval);
        assert_eq!(by("fs_read").origin_label(), "harness:filesystem");
        assert_eq!(by("load_skill").origin_label(), "harness:skills");
        assert_eq!(by("write_todos").origin_label(), "harness:todo");
        assert_eq!(by("read_todos").effect(), ToolEffect::Pure);
        assert_eq!(h.catalog(), "Available skills (call load_skill(name) to read one before using it):\n- refunds: Refund policy.");
        let no_approval = Harness { filesystem: h.filesystem.clone(), ..Default::default() }.build_tools(&[]);
        assert!(no_approval.iter().all(|t| !t.info().requires_approval));
    }

    #[tokio::test]
    async fn skill_loader_knows_available_tools() {
        let h = Harness { skills: Some(lib()), filesystem: Some(ScopedFilesystem::memory(FsLimits::default()).unwrap()), ..Default::default() };
        let tools = h.build_tools(&["issue_refund".to_string()]);
        let loader = tools.iter().find(|t| t.name() == "load_skill").unwrap();
        let _ = loader; // executed through the core tool below to avoid needing a runner
        let core = h.skills.as_ref().unwrap().loader_tool(None, vec!["issue_refund".into(), "fs_read".into()], None, true);
        let out = nexura_core::Tool::call(core.as_ref(), json!({"skill": "refunds"}), &Default::default()).await.unwrap();
        assert!(out.content.contains("Tools this skill uses: issue_refund, fs_read."), "{}", out.content);
    }

    #[tokio::test]
    async fn todo_tools_replace_validate_and_emit() {
        let ctx = RunContext::new("r", "A");
        let w = WriteTodos { approval: false };
        let out = w.call(json!({"items": [{"id": "1", "text": "write", "status": "in_progress"}, {"id": "2", "text": "test"}]}), &ctx).await.unwrap();
        assert_eq!(out.value.unwrap(), json!([{"id": "1", "text": "write", "status": "in_progress"}, {"id": "2", "text": "test", "status": "pending"}]));
        assert_eq!(ctx.state_get(TODO_REVISION_KEY).unwrap(), json!({"version": 1}));
        let read = ReadTodos.call(json!({}), &ctx).await.unwrap();
        assert_eq!(read.value.unwrap().as_array().unwrap().len(), 2);
        // replacement, then clearing
        w.call(json!({"items": []}), &ctx).await.unwrap();
        assert_eq!(ctx.state_get(TODO_REVISION_KEY).unwrap(), json!({"version": 2}));
        assert_eq!(ReadTodos.call(json!({}), &ctx).await.unwrap().value.unwrap(), json!([]));
        // validation
        for bad in [
            json!({"items": [{"id": "1", "text": "a"}, {"id": "1", "text": "b"}]}),
            json!({"items": [{"id": "", "text": "a"}]}),
            json!({"items": [{"id": "x", "text": ""}]}),
            json!({"items": [{"id": "x", "text": "a", "status": "done"}]}),
            json!({"items": [{"id": "x", "text": "a", "extra": 1}]}),
            json!({"items": (0..101).map(|i| json!({"id": i.to_string(), "text": "t"})).collect::<Vec<_>>()}),
            json!({"items": "nope"}),
            json!({}),
        ] {
            assert!(w.call(bad.clone(), &ctx).await.is_err(), "{bad}");
        }
        assert_eq!(ctx.state_get(TODO_REVISION_KEY).unwrap(), json!({"version": 2}), "failed calls change nothing");
    }
}
