//! Pure computation of a node's writes from its output (shared by the runner, parent-command
//! application and `update_state(as_node=...)`).

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use super::node::{Branch, ChannelWrite, PregelNode};
use crate::channels::ChannelMap;
use crate::error::{GraphBubbleUp, GraphError, NodeError};
use crate::types::{consts, Command, Dest, Goto, NodeOutput, Update, END, START};

fn describe(v: &Value) -> String {
    let s = v.to_string();
    if s.chars().count() > 120 { format!("{}...", s.chars().take(120).collect::<String>()) } else { s }
}

fn state_updates(out: &NodeOutput, keys: &Option<std::sync::Arc<std::collections::HashSet<String>>>, root: bool, acc: &mut Vec<(String, Value)>) -> Result<(), NodeError> {
    let allowed = |k: &str| keys.as_ref().is_none_or(|ks| ks.contains(k));
    match out {
        NodeOutput::None | NodeOutput::Send(_) | NodeOutput::Entry(..) => {}
        NodeOutput::Update(v) => {
            if root {
                acc.push((consts::ROOT.to_string(), v.clone()));
            } else if let Value::Object(m) = v {
                for (k, v) in m {
                    if allowed(k) {
                        acc.push((k.clone(), v.clone()));
                    }
                }
            } else {
                return Err(NodeError::Graph(Box::new(GraphError::InvalidUpdate(format!(
                    "Expected dict, got {}\nFor troubleshooting, visit: INVALID_GRAPH_NODE_RETURN_VALUE",
                    describe(v)
                )))));
            }
        }
        NodeOutput::Command(c) => {
            if c.graph.as_deref() == Some(Command::PARENT) {
                return Ok(());
            }
            if let Some(u) = &c.update {
                match (u, root) {
                    (Update::Root(v), true) => acc.push((consts::ROOT.to_string(), v.clone())),
                    (Update::Root(v), false) => {
                        return Err(NodeError::Graph(Box::new(GraphError::InvalidUpdate(format!(
                            "Expected dict, got {}\nFor troubleshooting, visit: INVALID_GRAPH_NODE_RETURN_VALUE",
                            describe(v)
                        )))))
                    }
                    (u, _) => {
                        for (k, v) in u.clone().into_pairs() {
                            if allowed(&k) || (root && k == consts::ROOT) {
                                acc.push((k, v));
                            }
                        }
                    }
                }
            }
        }
        NodeOutput::List(items) => {
            for i in items {
                state_updates(i, keys, root, acc)?;
            }
        }
    }
    Ok(())
}

fn control_writes(out: &NodeOutput, acc: &mut Vec<(String, Value)>) -> Result<(), NodeError> {
    match out {
        NodeOutput::Send(s) => acc.push((consts::TASKS.to_string(), s.to_value())),
        NodeOutput::Command(c) => {
            if c.graph.as_deref() == Some(Command::PARENT) {
                return Err(NodeError::Bubble(GraphBubbleUp::ParentCommand(Box::new(c.clone()))));
            }
            for g in &c.goto {
                match g {
                    Goto::Node(n) if n == END => {}
                    Goto::Node(n) => acc.push((format!("{}{n}", consts::BRANCH_PREFIX), Value::Null)),
                    Goto::Send(s) => acc.push((consts::TASKS.to_string(), s.to_value())),
                }
            }
        }
        NodeOutput::List(items) => {
            for i in items {
                control_writes(i, acc)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Read channels as a task's router would: each channel is copied, the task's own pending writes
/// are applied to the copy, then read.
pub(crate) fn fresh_read(snapshot: &ChannelMap, writes: &[(String, Value)], keys: &[String]) -> Result<Map<String, Value>, GraphError> {
    let mut grouped: BTreeMap<&str, Vec<Value>> = BTreeMap::new();
    for (c, v) in writes {
        if snapshot.contains_key(c) {
            grouped.entry(c.as_str()).or_default().push(v.clone());
        }
    }
    let mut m = Map::new();
    for k in keys {
        let Some(ch) = snapshot.get(k) else { continue };
        let mut copy = ch.box_clone();
        if let Some(vals) = grouped.get(k.as_str()) {
            copy.update(vals)?;
        }
        if let Some(v) = copy.get() {
            m.insert(k.clone(), v);
        }
    }
    Ok(m)
}

fn branch_writes(branch: &Branch, input: &Value, snapshot: &ChannelMap, so_far: &[(String, Value)], acc: &mut Vec<(String, Value)>) -> Result<(), NodeError> {
    let fresh = fresh_read(snapshot, so_far, &branch.read).map_err(NodeError::from)?;
    let state = if branch.root {
        fresh.get(consts::ROOT).cloned().unwrap_or(Value::Null)
    } else {
        let mut merged = match input {
            Value::Object(m) => m.clone(),
            _ => Map::new(),
        };
        for (k, v) in fresh {
            merged.insert(k, v);
        }
        Value::Object(merged)
    };
    let route = (branch.router)(&state)?;
    for d in route.0 {
        match d {
            Dest::Send(s) => {
                if s.node == END {
                    return Err(NodeError::Graph(Box::new(GraphError::InvalidUpdate("Cannot send a packet to the END node".into()))));
                }
                acc.push((consts::TASKS.to_string(), s.to_value()));
            }
            Dest::Node(label) => {
                let target = match &branch.ends {
                    Some(m) => m.get(&label).cloned().ok_or_else(|| {
                        NodeError::Graph(Box::new(GraphError::InvalidUpdate(format!("Branch did not return a valid destination: unknown label '{label}'"))))
                    })?,
                    None => label,
                };
                if target == START || target.is_empty() {
                    return Err(NodeError::Graph(Box::new(GraphError::InvalidUpdate("Branch did not return a valid destination".into()))));
                }
                if target != END {
                    acc.push((format!("{}{target}", consts::BRANCH_PREFIX), Value::Null));
                }
            }
        }
    }
    Ok(())
}

/// Compute every write a node produces for `output`, in writer order.
pub(crate) fn compute_writes(node: &PregelNode, output: &NodeOutput, input: &Value, snapshot: &ChannelMap) -> Result<Vec<(String, Value)>, NodeError> {
    let mut writes: Vec<(String, Value)> = Vec::new();
    for w in &node.writers {
        match w {
            ChannelWrite::State { keys, root } => state_updates(output, keys, *root, &mut writes)?,
            ChannelWrite::Control => control_writes(output, &mut writes)?,
            ChannelWrite::Static(ws) => writes.extend(ws.iter().cloned()),
            ChannelWrite::Branch(b) => {
                let mut acc = Vec::new();
                branch_writes(b, input, snapshot, &writes, &mut acc)?;
                writes.extend(acc);
            }
            ChannelWrite::Entry => {
                if let NodeOutput::Entry(v, save) = output {
                    writes.push((END.to_string(), v.clone()));
                    writes.push((consts::PREVIOUS.to_string(), save.clone()));
                } else if let NodeOutput::Update(v) = output {
                    writes.push((END.to_string(), v.clone()));
                    writes.push((consts::PREVIOUS.to_string(), v.clone()));
                }
            }
        }
    }
    Ok(writes)
}
