//! Static description of a graph for drawing.

use crate::types::{END, START};

/// One drawn edge.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawEdge {
    /// Source node (or `__start__`).
    pub source: String,
    /// Target node (or `__end__`).
    pub target: String,
    /// Conditional (dashed) edge.
    pub conditional: bool,
    /// Optional label (path-map key).
    pub label: Option<String>,
}

/// Nodes and edges of a compiled graph.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GraphDef {
    /// Node names (without `__start__` / `__end__`).
    pub nodes: Vec<String>,
    /// Edges.
    pub edges: Vec<DrawEdge>,
}

fn node_id(n: &str) -> String {
    n.chars().map(|c| if c.is_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

/// Render a Mermaid flowchart (`draw_mermaid`).
pub fn draw_mermaid(g: &GraphDef) -> String {
    let mut out = String::from("---\nconfig:\n  flowchart:\n    curve: linear\n---\ngraph TD;\n");
    out.push_str(&format!("\t{START}([<p>{START}</p>]):::first\n"));
    for n in &g.nodes {
        out.push_str(&format!("\t{}({})\n", node_id(n), n));
    }
    out.push_str(&format!("\t{END}([<p>{END}</p>]):::last\n"));
    for e in &g.edges {
        let (s, t) = (node_id(&e.source), node_id(&e.target));
        let arrow = match (e.conditional, &e.label) {
            (false, None) => "-->".to_string(),
            (false, Some(l)) => format!("-- {l} -->"),
            (true, None) => "-.->".to_string(),
            (true, Some(l)) => format!("-. {l} .->"),
        };
        out.push_str(&format!("\t{s} {arrow} {t};\n"));
    }
    out.push_str("\tclassDef default fill:#f2f0ff,line-height:1.2\n\tclassDef first fill-opacity:0\n\tclassDef last fill:#bfb6fc\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mermaid_contains_nodes_and_edges() {
        let g = GraphDef {
            nodes: vec!["a".into(), "b".into()],
            edges: vec![
                DrawEdge { source: START.into(), target: "a".into(), conditional: false, label: None },
                DrawEdge { source: "a".into(), target: "b".into(), conditional: true, label: Some("go".into()) },
                DrawEdge { source: "b".into(), target: END.into(), conditional: false, label: None },
            ],
        };
        let m = draw_mermaid(&g);
        assert!(m.starts_with("---\nconfig:"));
        assert!(m.contains("graph TD;"));
        assert!(m.contains("\ta(a)\n"));
        assert!(m.contains("__start__ --> a;"));
        assert!(m.contains("a -. go .-> b;"));
        assert!(m.contains("b --> __end__;"));
    }
}

/// One node of the drawing JSON (`GET /assistants/{id}/graph`).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct GraphNodeJson {
    /// Node id (`parent:child` for expanded subgraph nodes).
    pub id: String,
    /// `"schema"` for `__start__` / `__end__`, `"runnable"` otherwise.
    #[serde(rename = "type")]
    pub kind: String,
    /// `"__start__"` / `"__end__"` for schema nodes, `{"id": [..], "name": ..}` for runnables.
    pub data: serde_json::Value,
    /// Node metadata (node metadata, `__interrupt` markers); omitted when empty.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Map<String, serde_json::Value>>,
}

/// One edge of the drawing JSON.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct GraphEdgeJson {
    /// Source node id.
    pub source: String,
    /// Target node id.
    pub target: String,
    /// Edge label (path-map key), omitted when absent.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    /// Conditional (dashed) edge.
    pub conditional: bool,
}

/// Drawing JSON of a compiled graph.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct GraphJson {
    /// Nodes: `__start__`, the graph's nodes, and `__end__` when some edge targets it.
    pub nodes: Vec<GraphNodeJson>,
    /// Edges, de-duplicated by `(source, target)`.
    pub edges: Vec<GraphEdgeJson>,
}

impl GraphJson {
    /// The drawing as a JSON value (`{"nodes": [..], "edges": [..]}`).
    pub fn to_value(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }

    fn first_node(&self) -> Option<usize> {
        let mut it = (0..self.nodes.len()).filter(|&i| !self.edges.iter().any(|e| e.target == self.nodes[i].id));
        let f = it.next()?;
        it.next().is_none().then_some(f)
    }

    fn last_node(&self) -> Option<usize> {
        let mut it = (0..self.nodes.len()).filter(|&i| !self.edges.iter().any(|e| e.source == self.nodes[i].id));
        let l = it.next()?;
        it.next().is_none().then_some(l)
    }

    fn remove_node(&mut self, idx: usize) {
        let id = self.nodes.remove(idx).id;
        self.edges.retain(|e| e.source != id && e.target != id);
    }

    fn trim_first_node(&mut self) {
        if let Some(i) = self.first_node() {
            let id = self.nodes[i].id.clone();
            if self.edges.iter().filter(|e| e.source == id).count() == 1 {
                self.remove_node(i);
            }
        }
    }

    fn trim_last_node(&mut self) {
        if let Some(i) = self.last_node() {
            let id = self.nodes[i].id.clone();
            if self.edges.iter().filter(|e| e.target == id).count() == 1 {
                self.remove_node(i);
            }
        }
    }
}

fn node_json(id: &str, metadata: Option<serde_json::Map<String, serde_json::Value>>) -> GraphNodeJson {
    if id == START || id == END {
        return GraphNodeJson { id: id.into(), kind: "schema".into(), data: serde_json::Value::String(id.into()), metadata: None };
    }
    GraphNodeJson { id: id.into(), kind: "runnable".into(), data: serde_json::json!({"id": ["nexura", "graph", "node"], "name": id}), metadata }
}

/// Build the drawing JSON of `p`; subgraph nodes are expanded `xray` levels deep (`parent:child` ids).
pub(crate) fn build_graph_json(p: &crate::pregel::Pregel, xray: u32) -> GraphJson {
    use crate::types::Nodes;
    let def = &p.inner.graph;
    let mut g = GraphJson::default();
    g.nodes.push(node_json(START, None));
    let selected = |n: &Nodes, name: &str| match n {
        Nodes::All => true,
        Nodes::List(l) => l.iter().any(|x| x == name),
        _ => false,
    };
    for name in &def.nodes {
        let mut md = p.inner.nodes.get(name).map(|n| n.metadata.clone()).unwrap_or_default();
        let (b, a) = (selected(&p.inner.interrupt_before, name), selected(&p.inner.interrupt_after, name));
        let marker = match (b, a) {
            (true, true) => Some("before,after"),
            (true, false) => Some("before"),
            (false, true) => Some("after"),
            _ => None,
        };
        if let Some(m) = marker {
            md.insert("__interrupt".into(), serde_json::Value::String(m.into()));
        }
        g.nodes.push(node_json(name, (!md.is_empty()).then_some(md)));
    }
    if def.edges.iter().any(|e| e.target == END) {
        g.nodes.push(node_json(END, None));
    }
    for e in &def.edges {
        if g.edges.iter().any(|x| x.source == e.source && x.target == e.target) {
            continue;
        }
        let data = e.label.clone().filter(|l| *l != e.target);
        g.edges.push(GraphEdgeJson { source: e.source.clone(), target: e.target.clone(), data, conditional: e.conditional });
    }
    if xray == 0 {
        return g;
    }
    let next = if xray == u32::MAX { u32::MAX } else { xray - 1 };
    for name in &def.nodes {
        let Some(sub) = p.inner.nodes.get(name).and_then(|n| n.bound.as_subgraph()) else { continue };
        let mut sg = build_graph_json(sub, next);
        if sg.nodes.len() <= 1 || sg.first_node().is_none() || sg.last_node().is_none() {
            continue;
        }
        sg.trim_first_node();
        sg.trim_last_node();
        let (Some(first), Some(last)) = (sg.first_node(), sg.last_node()) else { continue };
        let (first, last) = (format!("{name}:{}", sg.nodes[first].id), format!("{name}:{}", sg.nodes[last].id));
        let Some(pos) = g.nodes.iter().position(|n| n.id == *name) else { continue };
        g.nodes.remove(pos);
        for (k, mut n) in sg.nodes.into_iter().enumerate() {
            n.id = format!("{name}:{}", n.id);
            g.nodes.insert(pos + k, n);
        }
        for e in sg.edges {
            g.edges.push(GraphEdgeJson { source: format!("{name}:{}", e.source), target: format!("{name}:{}", e.target), ..e });
        }
        for e in &mut g.edges {
            if e.source == *name {
                e.source = last.clone();
            }
            if e.target == *name {
                e.target = first.clone();
            }
        }
    }
    g
}
