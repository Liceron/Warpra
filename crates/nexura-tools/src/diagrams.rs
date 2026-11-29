//! Mermaid diagrams of agents, their tools, handoffs and simple teams.
//!
//! `agent_mermaid(&agent, true)` returns a `flowchart LR` that GitHub, GitLab and most Markdown
//! viewers render: agents are rectangles, tools are rounded nodes (`(approval)` is appended for
//! approval-gated tools), handoffs are dotted arrows labelled `handoff`, agents used as tools get
//! an `as tool: <name>` edge. Agents are identified by name, so cycles stop expanding.
//!
//! Gap: `AgentTool::as_tool` hides the wrapped agent, so a tool whose origin is `agent:<name>` is
//! drawn as an edge to a node for that name that is not expanded further.

use std::collections::{HashMap, HashSet};

use nexura_agents::Agent;

/// Quote text for a Mermaid node or edge label (quotes, brackets and backticks escaped; line
/// breaks and control characters become spaces so a label can never start a new statement).
pub fn mermaid_label(text: &str) -> String {
    let escaped = text.replace('&', "#amp;").replace('"', "#quot;").replace('<', "#lt;").replace('>', "#gt;").replace('`', "#96;");
    let cleaned: String = escaped.chars().map(|c| if (c.is_whitespace() && c != ' ') || (c as u32) < 32 { ' ' } else { c }).collect();
    format!("\"{cleaned}\"")
}

/// How the members of a team are arranged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TeamKind {
    /// Members run one after another.
    Sequential,
    /// Members run side by side.
    Parallel,
    /// The first member repeats up to `max_iterations` times.
    Loop {
        /// Iteration cap.
        max_iterations: u32,
    },
}

impl TeamKind {
    fn type_name(self) -> &'static str {
        match self {
            TeamKind::Sequential => "SequentialAgent",
            TeamKind::Parallel => "ParallelAgent",
            TeamKind::Loop { .. } => "LoopAgent",
        }
    }
}

struct Builder {
    include_tools: bool,
    lines: Vec<String>,
    ids: HashMap<String, String>,
    /// Agents whose tools and handoffs were drawn (a node can exist before it is expanded).
    expanded: HashSet<String>,
    count: usize,
}

impl Builder {
    fn new_id(&mut self, prefix: &str) -> String {
        self.count += 1;
        format!("{prefix}{}", self.count)
    }

    fn add(&mut self, line: String, depth: usize) {
        self.lines.push(format!("{}{line}", "    ".repeat(depth)));
    }

    fn agent(&mut self, agent: &Agent, depth: usize) -> String {
        let name = agent.name();
        if self.expanded.contains(&name) {
            return self.ids[&name].clone();
        }
        let id = self.agent_by_name(&name, depth);
        self.expanded.insert(name);
        if self.include_tools {
            for tool in agent.tools() {
                let tool_name = tool.name();
                if let Some(inner) = tool.origin_label().strip_prefix("agent:") {
                    let target = self.agent_by_name(inner, depth);
                    self.add(format!("{id} -->|{}| {target}", mermaid_label(&format!("as tool: {tool_name}"))), depth);
                    continue;
                }
                let label = if tool.info().requires_approval { format!("{tool_name} (approval)") } else { tool_name };
                let tool_id = self.new_id("tool");
                self.add(format!("{tool_id}([{}])", mermaid_label(&label)), depth);
                self.add(format!("class {tool_id} tool"), depth);
                self.add(format!("{id} --> {tool_id}"), depth);
            }
        }
        for handoff in agent.handoffs() {
            let target = self.agent(&handoff.agent, depth);
            self.add(format!("{id} -.->|handoff| {target}"), depth);
        }
        id
    }

    fn agent_by_name(&mut self, name: &str, depth: usize) -> String {
        if let Some(id) = self.ids.get(name) {
            return id.clone();
        }
        let id = self.new_id("agent");
        self.ids.insert(name.to_string(), id.clone());
        self.add(format!("{id}[{}]", mermaid_label(name)), depth);
        self.add(format!("class {id} agent"), depth);
        id
    }

    fn finish(mut self) -> String {
        self.add("classDef agent fill:#eef4ff,stroke:#3b6fd8".into(), 1);
        self.add("classDef tool fill:#f6f6f6,stroke:#999".into(), 1);
        self.lines.join("\n") + "\n"
    }
}

fn start(include_tools: bool) -> Builder {
    Builder { include_tools, lines: vec!["flowchart LR".to_string()], ids: HashMap::new(), expanded: HashSet::new(), count: 0 }
}

/// A Mermaid `flowchart` of `root`, everything it hands off to, and its tools.
pub fn agent_mermaid(root: &Agent, include_tools: bool) -> String {
    let mut b = start(include_tools);
    b.agent(root, 1);
    b.finish()
}

/// A Mermaid `flowchart` of a team: a subgraph with its members (and their tools / handoffs).
pub fn team_mermaid(name: &str, kind: TeamKind, members: &[Agent], include_tools: bool) -> String {
    let mut b = start(include_tools);
    let id = b.new_id("team");
    b.add(format!("subgraph {id}[{}]", mermaid_label(&format!("{name} ({})", kind.type_name()))), 1);
    b.add("direction LR".into(), 2);
    let ids: Vec<String> = members.iter().map(|m| b.agent(m, 2)).collect();
    match kind {
        TeamKind::Parallel => {}
        TeamKind::Loop { max_iterations } => {
            if let Some(first) = ids.first() {
                b.add(format!("{first} -->|{}| {first}", mermaid_label(&format!("repeat up to {max_iterations}x"))), 2);
            }
        }
        TeamKind::Sequential => {
            for pair in ids.windows(2) {
                b.add(format!("{} --> {}", pair[0], pair[1]), 2);
            }
        }
    }
    b.add("end".into(), 1);
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use async_trait::async_trait;
    use nexura_agents::Handoff;
    use nexura_core::{ChatModel, GenerationRequest, ModelResponse, ProviderCapabilities, Tool, ToolContext, ToolOutput, ToolSpec};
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
        async fn generate(&self, _req: GenerationRequest, _ctx: &nexura_core::ExecutionContext) -> nexura_core::Result<ModelResponse> {
            Err(nexura_core::NexuraError::Config("diagram tests never call the model".into()))
        }
    }

    struct T(&'static str, bool);
    #[async_trait]
    impl Tool for T {
        fn spec(&self) -> ToolSpec {
            ToolSpec::new(self.0, "t", json!({"type":"object","properties":{}}))
        }
        fn requires_approval(&self) -> bool {
            self.1
        }
        async fn call(&self, _a: serde_json::Value, _c: &ToolContext) -> nexura_core::Result<ToolOutput> {
            Ok(ToolOutput::text("x"))
        }
    }

    fn agent(name: &str, tools: Vec<Arc<dyn Tool>>) -> Agent {
        Agent::builder(name).instructions("x").model(Arc::new(NoModel)).tools(tools).build().unwrap()
    }

    #[test]
    fn labels_are_escaped() {
        assert_eq!(mermaid_label("a \"b\" <c> & `d`"), "\"a #quot;b#quot; #lt;c#gt; #amp; #96;d#96;\"");
        assert_eq!(mermaid_label("x\ny\r\tz\u{2028}w"), "\"x y  z w\"");
    }

    #[test]
    fn single_agent_with_tools() {
        let a = agent("Support", vec![Arc::new(T("lookup", false)), Arc::new(T("refund", true))]);
        let out = agent_mermaid(&a, true);
        assert_eq!(
            out,
            "flowchart LR\n    agent1[\"Support\"]\n    class agent1 agent\n    tool2([\"lookup\"])\n    class tool2 tool\n    agent1 --> tool2\n    tool3([\"refund (approval)\"])\n    class tool3 tool\n    agent1 --> tool3\n    classDef agent fill:#eef4ff,stroke:#3b6fd8\n    classDef tool fill:#f6f6f6,stroke:#999\n"
        );
        let bare = agent_mermaid(&a, false);
        assert!(!bare.contains("tool2") && bare.contains("agent1[\"Support\"]"));
    }

    #[test]
    fn handoffs_cycles_and_agent_tools() {
        let billing = agent("Billing", vec![Arc::new(T("refund", false))]);
        let triage = Agent::builder("Triage")
            .instructions("x")
            .model(Arc::new(NoModel))
            .handoff(Handoff::to(&billing))
            .agent_tool(billing.as_tool(Some("ask_billing"), None, None))
            .build()
            .unwrap();
        // a handoff back to the root: the cycle must stop at the existing node
        billing.add_handoffs([Handoff::to(&triage)]).unwrap();
        let out = agent_mermaid(&triage, true);
        assert_eq!(
            out,
            "flowchart LR\n    agent1[\"Triage\"]\n    class agent1 agent\n    agent2[\"Billing\"]\n    class agent2 agent\n    agent1 -->|\"as tool: ask_billing\"| agent2\n    tool3([\"refund\"])\n    class tool3 tool\n    agent2 --> tool3\n    agent2 -.->|handoff| agent1\n    agent1 -.->|handoff| agent2\n    classDef agent fill:#eef4ff,stroke:#3b6fd8\n    classDef tool fill:#f6f6f6,stroke:#999\n"
        );
        // the same agent reached twice is drawn once
        assert_eq!(out.matches("agent2[").count(), 1);
    }

    #[test]
    fn teams() {
        let a = agent("A", vec![]);
        let b = agent("B", vec![]);
        let seq = team_mermaid("Pipeline", TeamKind::Sequential, &[a.clone(), b.clone()], true);
        assert!(seq.contains("subgraph team1[\"Pipeline (SequentialAgent)\"]\n        direction LR"));
        assert!(seq.contains("        agent2 --> agent3\n    end\n"), "{seq}");
        let par = team_mermaid("P", TeamKind::Parallel, &[a.clone(), b.clone()], true);
        assert!(!par.contains("-->"));
        let lp = team_mermaid("L", TeamKind::Loop { max_iterations: 3 }, &[a, b], true);
        assert!(lp.contains("agent2 -->|\"repeat up to 3x\"| agent2"), "{lp}");
    }
}
