//! Glue to `nexura-agents`: turn core tools into [`AgentTool`]s (keeping their `origin:` tag as
//! the tool origin) and install toolkits, harnesses and prompt providers on an
//! [`AgentBuilder`].

use std::sync::Arc;

use nexura_agents::{AgentBuilder, AgentTool};
use nexura_core::Tool;

use crate::harness::Harness;
use crate::prompts::PromptInstructions;

/// Wrap a core tool; an `origin:<label>` tag becomes the tool's origin (the remaining tags are
/// kept as tags).
pub fn to_agent_tool(tool: Arc<dyn Tool>) -> AgentTool {
    let origin = tool.tags().into_iter().find_map(|t| t.strip_prefix("origin:").map(str::to_string));
    let wrapped = AgentTool::from_core(tool);
    match origin {
        Some(o) => wrapped.origin(o),
        None => wrapped,
    }
}

/// Wrap many core tools.
pub fn to_agent_tools(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Vec<AgentTool> {
    tools.into_iter().map(to_agent_tool).collect()
}

/// Builder helpers for [`AgentBuilder`].
pub trait AgentBuilderExt: Sized {
    /// Add toolkit tools ([`OpenApiToolset::tools`](crate::OpenApiToolset::tools), web tools,
    /// filesystem tools, ...) keeping their origin labels.
    fn toolkit(self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self;
    /// Add the harness tools and set instructions to `base` followed by the skills catalog
    /// (evaluated on every run, so skills added later show up). `existing_tool_names` lets the
    /// skill loader report which of a skill's tools the agent has. This replaces any earlier
    /// `instructions` / `instructions_fn` on the builder.
    fn harness(self, harness: &Harness, base: &str, existing_tool_names: &[String]) -> Self;
    /// Use a prompt registry entry as the instructions (see [`PromptInstructions::into_fn`]).
    fn prompt(self, instructions: PromptInstructions) -> Self;
}

impl AgentBuilderExt for AgentBuilder {
    fn toolkit(self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        tools.into_iter().fold(self, |b, t| b.agent_tool(to_agent_tool(t)))
    }

    fn harness(self, harness: &Harness, base: &str, existing_tool_names: &[String]) -> Self {
        let b = harness.build_tools(existing_tool_names).into_iter().fold(self, |b, t| b.agent_tool(t));
        let (base, harness) = (base.to_string(), harness.clone());
        b.instructions_fn(move |_| {
            let catalog = harness.catalog();
            if catalog.is_empty() {
                base.clone()
            } else {
                format!("{base}\n\n{catalog}")
            }
        })
    }

    fn prompt(self, instructions: PromptInstructions) -> Self {
        self.instructions_fn(instructions.into_fn())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filesystem::{FsLimits, ScopedFilesystem};
    use crate::openapi::{OpenApiOptions, OpenApiToolset};
    use crate::prompts::PromptRegistry;
    use crate::skills::{Skill, SkillLibrary, SkillSpec};
    use async_trait::async_trait;
    use nexura_agents::{Agent, RunContext};
    use nexura_core::http::MockTransport;
    use nexura_core::{ChatModel, ExecutionContext, GenerationRequest, ModelResponse, ProviderCapabilities};
    use serde_json::json;

    struct NoModel;
    #[async_trait]
    impl ChatModel for NoModel {
        fn model_id(&self) -> &str {
            "none"
        }
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }
        async fn generate(&self, _r: GenerationRequest, _c: &ExecutionContext) -> nexura_core::Result<ModelResponse> {
            Err(nexura_core::NexuraError::Config("not used".into()))
        }
    }

    #[test]
    fn toolkits_harness_and_prompt_install_on_an_agent() {
        let spec = json!({"openapi":"3.0.0","servers":[{"url":"https://api.example.com"}],"paths":{
            "/a":{"get":{"operationId":"getA"}},"/b":{"post":{"operationId":"postB"}}}});
        let api = OpenApiToolset::from_value(spec, OpenApiOptions { transport: Some(MockTransport::new().arc()), ..Default::default() }).unwrap();
        let skills = SkillLibrary::new();
        skills.add(Skill::new(SkillSpec { name: "s1".into(), description: "First skill.".into(), instructions: "Do.".into(), ..Default::default() }).unwrap(), &[]).unwrap();
        let harness = Harness { skills: Some(skills.clone()), filesystem: Some(ScopedFilesystem::memory(FsLimits::default()).unwrap()), todo: false, require_write_approval: true };
        let agent = Agent::builder("Ops").model(Arc::new(NoModel)).toolkit(api.tools()).harness(&harness, "Base.", &["getA".to_string()]).build().unwrap();
        let tools = agent.tools();
        let by = |n: &str| tools.iter().find(|t| t.name() == n).unwrap_or_else(|| panic!("missing {n}"));
        assert_eq!(by("getA").origin_label(), "openapi:GET:/a");
        assert!(!by("getA").info().requires_approval);
        assert!(by("postB").info().requires_approval, "write operations are approval-gated");
        assert!(by("getA").tags().contains(&"toolset:openapi".to_string()));
        assert!(by("fs_write").info().requires_approval);
        assert_eq!(by("load_skill").origin_label(), "harness:skills");
        let ctx = RunContext::new("r", "Ops");
        assert_eq!(agent.render_instructions(&ctx), "Base.\n\nAvailable skills (call load_skill(name) to read one before using it):\n- s1: First skill.");
        // the catalog is evaluated per run
        skills.add(Skill::new(SkillSpec { name: "s2".into(), description: "Second.".into(), instructions: "Do.".into(), ..Default::default() }).unwrap(), &[]).unwrap();
        assert!(agent.render_instructions(&ctx).contains("- s2: Second."));

        let reg = PromptRegistry::default();
        reg.register("ops", "You run {{ team }}.", &["production"], serde_json::Value::Null).unwrap();
        let p = Agent::builder("P").model(Arc::new(NoModel)).prompt(reg.instructions("ops").variables(json!({"team": "ops"})).build().unwrap()).build().unwrap();
        assert_eq!(p.render_instructions(&ctx), "You run ops.");
        assert_eq!(ctx.metadata_get(crate::prompts::PROMPT_METADATA_KEY).unwrap()["version"], 1);
    }

    #[test]
    fn openapi_schemas_pass_agent_validation() {
        let spec = json!({"openapi":"3.1.0","servers":[{"url":"https://api.example.com"}],
          "components":{"schemas":{"Node":{"type":"object","properties":{"next":{"$ref":"#/components/schemas/Node"}}}}},
          "paths":{"/items/{id}":{"post":{"operationId":"upd",
            "parameters":[
              {"name":"id","in":"path","required":true,"schema":{"type":"string","format":"uuid","pattern":"^[a-f0-9-]+$"}},
              {"name":"mode","in":"query","schema":{"type":"string","enum":["a","b"],"default":"a"}},
              {"name":"opt","in":"query","schema":{"type":"integer","nullable":true,"minimum":1}},
              {"name":"either","in":"query","schema":{"oneOf":[{"type":"string"},{"type":"integer"}]}},
              {"name":"any","in":"query","schema":{"anyOf":[{"type":"string"},{"type":"null"}],"example":"x"}},
              {"name":"X-Mix","in":"header","schema":{"allOf":[{"type":"string"}]}}],
            "requestBody":{"required":true,"content":{"application/json":{"schema":{"$ref":"#/components/schemas/Node"}}}}}}}});
        let api = OpenApiToolset::from_value(spec, OpenApiOptions { transport: Some(MockTransport::new().arc()), ..Default::default() }).unwrap();
        let agent = Agent::builder("A").model(Arc::new(NoModel)).toolkit(api.tools()).build().expect("agent build accepts generated schemas");
        let tool = agent.tool_named("upd").unwrap();
        let ok = json!({"id": "abc-123", "mode": "b", "opt": 3, "either": 7, "any": null, "X-Mix": "m", "body": {"next": {"next": {"anything": 1}}}});
        assert_eq!(tool.validate_arguments(&ok), Ok(()));
        assert_eq!(tool.validate_arguments(&json!({"id": "x", "body": {}})), Ok(()));
        // required parameters and types are still enforced
        assert!(tool.validate_arguments(&json!({"body": {}})).unwrap_err().contains("id"));
        assert!(tool.validate_arguments(&json!({"id": "x"})).unwrap_err().contains("body"));
        assert!(tool.validate_arguments(&json!({"id": "x", "body": {}, "mode": "z"})).is_err());
        assert!(tool.validate_arguments(&json!({"id": 5, "body": {}})).is_err());
        assert!(tool.validate_arguments(&json!({"id": "x", "body": {}, "opt": 0})).is_err());
    }
}
