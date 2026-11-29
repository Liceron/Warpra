//! Mermaid diagrams of agents, teams and their tools.
//!
//! [`Agent::to_mermaid`] and `Team::to_mermaid` (every team type) return a `flowchart LR` that
//! GitHub, GitLab and most Markdown viewers render: agents are rectangles, tools are rounded
//! nodes (`(approval)` is appended for approval-gated tools), handoffs are dotted arrows labelled
//! `handoff`, agents and teams used as tools get an `as tool: <name>` edge, and a team is a
//! subgraph holding its members (nested teams are nested subgraphs): sequential teams and group
//! chats chain their members in order, parallel teams, routers and supervisors put them side by
//! side, a loop shows its iteration cap.
//!
//! The conventions are those of `nexura_tools::diagrams` (same labels, ids and classes); this copy
//! exists because that crate depends on this one. Agents and teams are identified by name, so a
//! cycle of handoffs stops expanding and an agent reached twice is drawn once. The diagram is
//! static: it describes what the code allows, not one particular run. A tool that wraps a team
//! (`team:<name>` origin) is drawn as an edge to that team's node when the team is part of the
//! diagram, otherwise to a plain node of that name.

use std::collections::{HashMap, HashSet};

use crate::agent::Agent;
use crate::teams::{Drive, Member, TeamKind};

/// Quote text for a Mermaid node or edge label (quotes, brackets and backticks escaped; line
/// breaks and control characters become spaces so a label can never start a new statement).
pub fn mermaid_label(text: &str) -> String {
    let escaped = text.replace('&', "#amp;").replace('"', "#quot;").replace('<', "#lt;").replace('>', "#gt;").replace('`', "#96;");
    let cleaned: String = escaped.chars().map(|c| if (c.is_whitespace() && c != ' ') || (c as u32) < 32 { ' ' } else { c }).collect();
    format!("\"{cleaned}\"")
}

struct Builder {
    include_tools: bool,
    lines: Vec<String>,
    /// `agent:<name>` / `team:<name>` -> node id.
    ids: HashMap<String, String>,
    /// Agents whose tools and handoffs were drawn (a node can exist before it is expanded).
    expanded: HashSet<String>,
    count: usize,
}

impl Builder {
    fn new(include_tools: bool) -> Self {
        Self { include_tools, lines: vec!["flowchart LR".to_string()], ids: HashMap::new(), expanded: HashSet::new(), count: 0 }
    }

    fn new_id(&mut self, prefix: &str) -> String {
        self.count += 1;
        format!("{prefix}{}", self.count)
    }

    fn add(&mut self, line: String, depth: usize) {
        self.lines.push(format!("{}{line}", "    ".repeat(depth)));
    }

    fn member(&mut self, m: &Member, depth: usize) -> String {
        match m {
            Member::Agent(a) => self.agent(a, depth),
            Member::Team(t) => self.team(&*t.node, depth),
        }
    }

    fn agent(&mut self, agent: &Agent, depth: usize) -> String {
        let name = agent.name();
        let key = format!("agent:{name}");
        if self.expanded.contains(&key) {
            return self.ids[&key].clone();
        }
        let id = self.agent_by_name(&name, depth);
        self.expanded.insert(key);
        if self.include_tools {
            for tool in agent.tools() {
                let tool_name = tool.name();
                let origin = tool.origin_label();
                if let Some(inner) = origin.strip_prefix("agent:") {
                    let target = self.agent_by_name(inner, depth);
                    self.add(format!("{id} -->|{}| {target}", mermaid_label(&format!("as tool: {tool_name}"))), depth);
                    continue;
                }
                if let Some(inner) = origin.strip_prefix("team:") {
                    let target = self.team_by_name(inner, depth);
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
        let key = format!("agent:{name}");
        if let Some(id) = self.ids.get(&key) {
            return id.clone();
        }
        let id = self.new_id("agent");
        self.ids.insert(key, id.clone());
        self.add(format!("{id}[{}]", mermaid_label(name)), depth);
        self.add(format!("class {id} agent"), depth);
        id
    }

    /// A node for a team that is only known by name (a tool wrapping a team outside the diagram).
    fn team_by_name(&mut self, name: &str, depth: usize) -> String {
        let key = format!("team:{name}");
        if let Some(id) = self.ids.get(&key) {
            return id.clone();
        }
        let id = self.new_id("team");
        self.ids.insert(key, id.clone());
        self.add(format!("{id}[{}]", mermaid_label(name)), depth);
        self.add(format!("class {id} agent"), depth);
        id
    }

    fn team(&mut self, team: &dyn Drive, depth: usize) -> String {
        let name = team.team_name();
        let key = format!("team:{name}");
        if let Some(id) = self.ids.get(&key) {
            return id.clone();
        }
        let id = self.new_id("team");
        self.ids.insert(key, id.clone());
        let kind = team.kind();
        self.add(format!("subgraph {id}[{}]", mermaid_label(&format!("{name} ({})", kind.type_name()))), depth);
        self.add("direction LR".into(), depth + 1);
        let ids: Vec<String> = team.members().iter().map(|m| self.member(m, depth + 1)).collect();
        match kind {
            TeamKind::Parallel | TeamKind::Router | TeamKind::Supervisor => {}
            TeamKind::Loop { max_iterations } => {
                if let Some(first) = ids.first() {
                    self.add(format!("{first} -->|{}| {first}", mermaid_label(&format!("repeat up to {max_iterations}x"))), depth + 1);
                }
            }
            TeamKind::Sequential | TeamKind::GroupChat => {
                for pair in ids.windows(2) {
                    self.add(format!("{} --> {}", pair[0], pair[1]), depth + 1);
                }
            }
        }
        self.add("end".into(), depth);
        id
    }

    fn finish(mut self) -> String {
        self.add("classDef agent fill:#eef4ff,stroke:#3b6fd8".into(), 1);
        self.add("classDef tool fill:#f6f6f6,stroke:#999".into(), 1);
        self.lines.join("\n") + "\n"
    }
}

/// A Mermaid `flowchart` of `root`, everything it hands off to, and (with `include_tools`) its tools.
pub(crate) fn agent_mermaid(root: &Agent, include_tools: bool) -> String {
    let mut b = Builder::new(include_tools);
    b.agent(root, 1);
    b.finish()
}

/// A Mermaid `flowchart` of a team and everything inside it.
pub(crate) fn team_mermaid(team: &dyn Drive, include_tools: bool) -> String {
    let mut b = Builder::new(include_tools);
    b.team(team, 1);
    b.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_are_escaped() {
        assert_eq!(mermaid_label("a \"b\" <c> & `d`"), "\"a #quot;b#quot; #lt;c#gt; #amp; #96;d#96;\"");
        assert_eq!(mermaid_label("x\ny\r\tz\u{2028}w"), "\"x y  z w\"");
    }
}
