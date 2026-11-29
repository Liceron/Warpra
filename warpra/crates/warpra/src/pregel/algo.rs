//! Pure PLAN / UPDATE algorithms: `prepare_next_tasks`, `apply_writes`, task ids, namespaces.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use indexmap::IndexMap;
use serde_json::{json, Map, Value};
use xxhash_rust::xxh3::xxh3_128;

use super::node::{PregelNode, ReadSet};
use crate::channels::ChannelMap;
use crate::checkpoint::{checkpoint_id_bytes, Checkpoint};
use crate::error::GraphError;
use crate::types::{consts, CachePolicy, ChannelVersions, Nodes, Send, TimeoutPolicy, Version};

/// How a task was created.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskPath {
    /// Triggered by channel updates.
    Pull(String),
    /// Created by a `Send` (index in the queue).
    Push(usize),
    /// Node-level error handler task scheduled for the failed task `failed`.
    ErrorHandler {
        /// Path of the failed task.
        failed: Box<TaskPath>,
    },
    /// Functional-API call made by `parent` (call index, parent task id).
    Call {
        /// Calling task's path.
        parent: Box<TaskPath>,
        /// Call index within the caller.
        idx: usize,
        /// Calling task id.
        parent_id: String,
    },
}

/// Deterministic sort key of a task path (`task_path_str`).
pub fn task_path_str(p: &TaskPath) -> String {
    match p {
        TaskPath::Pull(name) => format!("~{}, {}", consts::PULL, name),
        TaskPath::Push(i) => format!("~{}, {:010}, False", consts::PUSH, i),
        TaskPath::Call { parent, idx, parent_id } => format!("~{}, {}, {:010}, {}", consts::PUSH, task_path_str(parent), idx, parent_id),
        TaskPath::ErrorHandler { failed } => format!("{}, node_error_handler, False", task_path_str(failed)),
    }
}

/// Result-cache key of a task.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    /// Cache namespace.
    pub ns: Vec<String>,
    /// Hex digest of the keyed input.
    pub key: String,
    /// Time-to-live in seconds.
    pub ttl: Option<u64>,
}

/// A planned task.
#[derive(Debug, Clone)]
pub struct Task {
    /// Task id (xxh3-128, UUID-shaped).
    pub id: String,
    /// Node name.
    pub name: String,
    /// Path.
    pub path: TaskPath,
    /// Node input.
    pub input: Value,
    /// Trigger channels (sorted).
    pub triggers: Vec<String>,
    /// Namespace a subgraph invoked from this task inherits (`parent|node:task_id`).
    pub ns: String,
    /// Writes (filled when the task finishes or its saved writes are reapplied).
    pub writes: Vec<(String, Value)>,
    /// Cache key, when caching applies.
    pub cache_key: Option<CacheKey>,
    /// Hidden (START) task.
    pub hidden: bool,
    /// `langgraph_*` metadata.
    pub metadata: Map<String, Value>,
    /// Tags of the node.
    pub tags: Vec<String>,
    /// True when the writes were restored from saved writes or the cache.
    pub cached: bool,
    /// Timeout policy of this task (the `Send` packet's override, else the node's).
    pub timeout: Option<TimeoutPolicy>,
}

impl Task {
    /// Whether the task already has output (non-control) writes.
    pub fn has_output(&self) -> bool {
        self.writes.iter().any(|(c, _)| !consts::is_control_write(c))
    }
}

/// Writes of a task as seen by [`apply_writes`].
#[derive(Debug, Clone)]
pub struct TaskWrites {
    /// Node name (`__input__` for graph input).
    pub name: String,
    /// Sort key from [`task_path_str`] (`""` for pseudo tasks).
    pub path: String,
    /// Trigger channels.
    pub triggers: Vec<String>,
    /// Buffered writes.
    pub writes: Vec<(String, Value)>,
}

impl From<&Task> for TaskWrites {
    fn from(t: &Task) -> Self {
        TaskWrites { name: t.name.clone(), path: task_path_str(&t.path), triggers: t.triggers.clone(), writes: t.writes.clone() }
    }
}

/// UPDATE phase (spec 1.7): apply buffered writes to channels in deterministic order.
pub fn apply_writes(
    cp: &mut Checkpoint,
    channels: &mut ChannelMap,
    tasks: &mut [TaskWrites],
    next_version: &dyn Fn(Option<&Version>) -> Version,
    trigger_to_nodes: &HashMap<String, Vec<String>>,
) -> Result<BTreeSet<String>, GraphError> {
    tasks.sort_by(|a, b| a.path.cmp(&b.path));
    let bump_step = tasks.iter().any(|t| !t.triggers.is_empty());
    for t in tasks.iter() {
        let seen = cp.versions_seen.entry(t.name.clone()).or_default();
        for ch in &t.triggers {
            if let Some(v) = cp.channel_versions.get(ch) {
                seen.insert(ch.clone(), v.clone());
            }
        }
    }
    let nv = next_version(cp.channel_versions.values().max());
    let trig: BTreeSet<&String> =
        tasks.iter().flat_map(|t| t.triggers.iter()).filter(|c| !consts::is_reserved(c) && channels.contains_key(*c)).collect();
    for ch in trig {
        if channels.get_mut(ch).is_some_and(|c| c.consume()) {
            cp.channel_versions.insert(ch.clone(), nv.clone());
        }
    }
    let mut pending: IndexMap<String, Vec<Value>> = IndexMap::new();
    for t in tasks.iter() {
        for (c, v) in &t.writes {
            if consts::is_pseudo_write(c) {
                continue;
            }
            if channels.contains_key(c) {
                pending.entry(c.clone()).or_default().push(v.clone());
            } else {
                tracing::warn!(task = %t.name, channel = %c, "wrote to unknown channel, ignoring it");
            }
        }
    }
    let mut updated = BTreeSet::new();
    for (c, vals) in pending {
        let ch = channels.get_mut(&c).expect("checked above");
        if ch.update(&vals)? {
            cp.channel_versions.insert(c.clone(), nv.clone());
            if ch.is_available() {
                updated.insert(c);
            }
        }
    }
    if bump_step {
        for (c, ch) in channels.iter_mut() {
            if ch.is_available() && !updated.contains(c) && ch.update(&[])? {
                cp.channel_versions.insert(c.clone(), nv.clone());
                if ch.is_available() {
                    updated.insert(c.clone());
                }
            }
        }
    }
    if bump_step && updated.iter().all(|c| !trigger_to_nodes.contains_key(c)) {
        for (c, ch) in channels.iter_mut() {
            if ch.finish() {
                cp.channel_versions.insert(c.clone(), nv.clone());
                if ch.is_available() {
                    updated.insert(c.clone());
                }
            }
        }
    }
    Ok(updated)
}

/// Format an xxh3-128 digest as `8-4-4-4-12` hex.
fn uuid_shape(h: u128) -> String {
    let h = format!("{h:032x}");
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

/// Task id: `xxh3_128(checkpoint_id_bytes ++ ns ++ step ++ name ++ kind ++ rest...)` in UUID shape.
pub fn task_id(checkpoint_id: &str, ns: &str, step: i64, name: &str, kind: &str, rest: &[&str]) -> String {
    let mut buf = checkpoint_id_bytes(checkpoint_id);
    for p in [ns, &step.to_string(), name, kind].into_iter().chain(rest.iter().copied()) {
        buf.extend_from_slice(p.as_bytes());
    }
    uuid_shape(xxh3_128(&buf))
}

/// Interrupt id: `xxh3_128_hexdigest(ns)` or `ns|answered` for later interrupts of a task.
pub fn interrupt_id(ns: &str, answered: usize) -> String {
    let key = if answered > 0 { format!("{ns}|{answered}") } else { ns.to_string() };
    format!("{:032x}", xxh3_128(key.as_bytes()))
}

/// `xxh3_128` hex digest of arbitrary bytes.
pub fn xxh3_128_hexdigest(bytes: &[u8]) -> String {
    format!("{:032x}", xxh3_128(bytes))
}

/// Namespace with the task id of every segment stripped (`a:1|b:2` -> `a|b`).
pub fn strip_task_ids(ns: &str) -> String {
    ns.split(consts::NS_SEP).map(|p| p.split(consts::NS_END).next().unwrap_or(p)).collect::<Vec<_>>().join("|")
}

/// Namespace used to locate a subgraph: task ids and numeric segments removed.
pub fn recast_checkpoint_ns(ns: &str) -> String {
    ns.split(consts::NS_SEP)
        .filter(|p| p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()))
        .map(|p| p.split(consts::NS_END).next().unwrap_or(p))
        .collect::<Vec<_>>()
        .join("|")
}

/// Namespace a `Command(graph=PARENT)` should target when leaving the task at `ns`.
pub fn checkpoint_ns_for_parent_command(ns: &str) -> String {
    let is_num = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let mut parts: Vec<&str> = ns.split(consts::NS_SEP).collect();
    while parts.last().is_some_and(|p| is_num(p)) {
        parts.pop();
    }
    parts.pop();
    while parts.last().is_some_and(|p| is_num(p)) {
        parts.pop();
    }
    parts.join("|")
}

/// Inputs shared by all task preparation calls of one step.
pub struct PrepareCtx<'a> {
    /// Graph nodes.
    pub nodes: &'a IndexMap<String, PregelNode>,
    /// Live channels.
    pub channels: &'a ChannelMap,
    /// Current checkpoint.
    pub checkpoint: &'a Checkpoint,
    /// Superstep number used in task ids.
    pub step: i64,
    /// Namespace of the running graph.
    pub parent_ns: &'a str,
    /// Graph-level default cache policy.
    pub default_cache: Option<&'a CachePolicy>,
}

fn join_ns(parent: &str, name: &str) -> String {
    if parent.is_empty() { name.to_string() } else { format!("{parent}|{name}") }
}

fn cache_key_for(policy: Option<&CachePolicy>, name: &str, input: &Value) -> Option<CacheKey> {
    let policy = policy?;
    let bytes = match &policy.key_func {
        Some(f) => f(input),
        None => serde_json::to_vec(input).unwrap_or_default(),
    };
    Some(CacheKey { ns: vec!["__pregel_ns_writes".into(), name.to_string(), name.to_string()], key: xxh3_128_hexdigest(&bytes), ttl: policy.ttl })
}

fn proc_input(node: &PregelNode, channels: &ChannelMap) -> Option<Value> {
    match &node.channels {
        ReadSet::One(ch) => channels.get(ch).and_then(|c| c.get()),
        ReadSet::Many(chs) => {
            let mut m = Map::new();
            for ch in chs {
                if let Some(v) = channels.get(ch).and_then(|c| c.get()) {
                    m.insert(ch.clone(), v);
                }
            }
            Some(Value::Object(m))
        }
    }
}

fn is_triggered(p: &PrepareCtx<'_>, name: &str, node: &PregelNode) -> bool {
    let seen = p.checkpoint.versions_seen.get(name);
    let null = Version::null();
    node.triggers.iter().any(|ch| {
        p.channels.get(ch).is_some_and(|c| c.is_available())
            && match seen {
                None => true,
                Some(s) => p.checkpoint.channel_versions.get(ch).unwrap_or(&null) > s.get(ch).unwrap_or(&null),
            }
    })
}

fn metadata_for(step: i64, name: &str, triggers: &[String], path: &[Value], ns: &str, node: &PregelNode) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("langgraph_step".into(), json!(step));
    m.insert("langgraph_node".into(), json!(name));
    m.insert("langgraph_triggers".into(), json!(triggers));
    m.insert("langgraph_path".into(), Value::Array(path.to_vec()));
    m.insert("langgraph_checkpoint_ns".into(), json!(ns));
    for (k, v) in &node.metadata {
        m.insert(k.clone(), v.clone());
    }
    m
}

/// Prepare one PULL task, or `None` when the node is unknown, not triggered or has no input.
pub fn prepare_pull_task(p: &PrepareCtx<'_>, name: &str) -> Option<Task> {
    let node = p.nodes.get(name)?;
    if p.checkpoint.channel_versions.is_empty() || !is_triggered(p, name, node) {
        return None;
    }
    let input = proc_input(node, p.channels)?;
    let mut triggers = node.triggers.clone();
    triggers.sort();
    let checkpoint_ns = join_ns(p.parent_ns, name);
    let mut rest: Vec<&str> = Vec::new();
    for t in &triggers {
        rest.push(t.as_str());
    }
    let id = task_id(&p.checkpoint.id, &checkpoint_ns, p.step, name, consts::PULL, &rest);
    let ns = format!("{checkpoint_ns}{}{id}", consts::NS_END);
    let cache_key = cache_key_for(node.cache_policy.as_ref().or(p.default_cache), name, &input);
    let metadata = metadata_for(p.step, name, &triggers, &[json!(consts::PULL), json!(name)], &ns, node);
    Some(Task {
        id,
        name: name.to_string(),
        path: TaskPath::Pull(name.to_string()),
        input,
        triggers,
        ns,
        writes: Vec::new(),
        cache_key,
        hidden: node.is_hidden(),
        metadata,
        tags: node.tags.clone(),
        cached: false,
        timeout: node.timeout,
    })
}

/// Prepare one PUSH task from the `idx`-th packet of the `Send` queue.
pub fn prepare_push_task(p: &PrepareCtx<'_>, idx: usize, packet: &Send) -> Option<Task> {
    let node = p.nodes.get(&packet.node).or_else(|| {
        tracing::warn!(node = %packet.node, "Send to unknown node, ignoring it");
        None
    })?;
    let checkpoint_ns = join_ns(p.parent_ns, &packet.node);
    let idx_s = idx.to_string();
    let id = task_id(&p.checkpoint.id, &checkpoint_ns, p.step, &packet.node, consts::PUSH, &[idx_s.as_str()]);
    let ns = format!("{checkpoint_ns}{}{id}", consts::NS_END);
    let triggers = vec![consts::PUSH.to_string()];
    let cache_key = cache_key_for(node.cache_policy.as_ref().or(p.default_cache), &packet.node, &packet.arg);
    let metadata = metadata_for(p.step, &packet.node, &triggers, &[json!(consts::PUSH), json!(idx), json!(false)], &ns, node);
    Some(Task {
        id,
        name: packet.node.clone(),
        path: TaskPath::Push(idx),
        input: packet.arg.clone(),
        triggers,
        ns,
        writes: Vec::new(),
        cache_key,
        hidden: node.is_hidden(),
        metadata,
        tags: node.tags.clone(),
        cached: false,
        timeout: packet.timeout.or(node.timeout),
    })
}

/// PLAN phase (spec 1.6): PUSH tasks from the `Send` queue, then PULL tasks.
pub fn prepare_next_tasks(
    p: &PrepareCtx<'_>,
    updated_channels: Option<&BTreeSet<String>>,
    trigger_to_nodes: &HashMap<String, Vec<String>>,
) -> IndexMap<String, Task> {
    let mut tasks: IndexMap<String, Task> = IndexMap::new();
    if let Some(Value::Array(packets)) = p.channels.get(consts::TASKS).and_then(|c| c.get()) {
        for (idx, packet) in packets.iter().enumerate() {
            if let Some(s) = Send::from_value(packet) {
                if let Some(t) = prepare_push_task(p, idx, &s) {
                    tasks.insert(t.id.clone(), t);
                }
            }
        }
    }
    let candidates: Vec<String> = match updated_channels {
        Some(u) if !u.is_empty() && !trigger_to_nodes.is_empty() => {
            let set: BTreeSet<&String> = u.iter().filter_map(|c| trigger_to_nodes.get(c)).flatten().collect();
            set.into_iter().cloned().collect()
        }
        _ if p.checkpoint.channel_versions.is_empty() => Vec::new(),
        _ => p.nodes.keys().cloned().collect(),
    };
    for name in candidates {
        if let Some(t) = prepare_pull_task(p, &name) {
            tasks.insert(t.id.clone(), t);
        }
    }
    tasks
}

/// Static breakpoints: which of `tasks` match `nodes`, given that some channel changed since the
/// last (re)start of the run (`versions_seen["__interrupt__"]`).
pub fn should_interrupt<'a>(cp: &Checkpoint, nodes: &Nodes, tasks: impl Iterator<Item = &'a Task>) -> Vec<&'a Task> {
    let seen: Option<&ChannelVersions> = cp.versions_seen.get(consts::INTERRUPT);
    let null = Version::null();
    let any_updates = cp.channel_versions.iter().any(|(ch, v)| v > seen.and_then(|s| s.get(ch)).unwrap_or(&null));
    if !any_updates {
        return Vec::new();
    }
    tasks
        .filter(|t| match nodes {
            Nodes::None => false,
            Nodes::All => !t.hidden,
            Nodes::List(l) => l.iter().any(|n| n == &t.name),
        })
        .collect()
}

/// Group pending writes by task id into `(output, interrupts, error)`.
#[derive(Debug, Default, Clone)]
pub struct TaskStatus {
    /// Non-control writes (including `__return__` and `__no_writes__`).
    pub output: Vec<(String, Value)>,
    /// Interrupts recorded by the task.
    pub interrupts: Vec<crate::types::Interrupt>,
    /// First recorded error.
    pub error: Option<Value>,
    /// Failed node recorded next to the error when a node-level error handler took over.
    pub error_source: Option<String>,
}

impl TaskStatus {
    /// A task is finished when it recorded output.
    pub fn finished(&self) -> bool {
        !self.output.is_empty()
    }
}

/// `read_task_statuses`: per task id (excluding the null task) status from the pending-writes log.
pub fn read_task_statuses(pending: &[(String, String, Value)]) -> BTreeMap<String, TaskStatus> {
    let mut out: BTreeMap<String, TaskStatus> = BTreeMap::new();
    for (tid, ch, v) in pending {
        if tid == consts::NULL_TASK_ID {
            continue;
        }
        let st = out.entry(tid.clone()).or_default();
        match ch.as_str() {
            consts::INTERRUPT => {
                if let Ok(is) = serde_json::from_value::<Vec<crate::types::Interrupt>>(v.clone()) {
                    st.interrupts.extend(is);
                }
            }
            consts::ERROR => {
                if st.error.is_none() {
                    st.error = Some(v.clone());
                }
            }
            consts::ERROR_SOURCE_NODE => {
                st.error_source = Some(v.as_str().map_or_else(|| v.to_string(), str::to_string));
            }
            consts::RESUME => {}
            _ => st.output.push((ch.clone(), v.clone())),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Send;

    #[test]
    fn xxh3_golden_vector() {
        // XXH3 reference: xxh3_128("") hex digest
        assert_eq!(xxh3_128_hexdigest(b""), "99aa06d3014798d86001c324468d497f");
    }

    #[test]
    fn task_path_str_formats() {
        assert_eq!(task_path_str(&TaskPath::Pull("b".into())), "~__pregel_pull, b");
        assert_eq!(task_path_str(&TaskPath::Push(3)), "~__pregel_push, 0000000003, False");
        // pull tasks sort before push tasks and by name
        let mut v = [task_path_str(&TaskPath::Push(0)), task_path_str(&TaskPath::Pull("z".into())), task_path_str(&TaskPath::Pull("a".into()))];
        v.sort();
        assert_eq!(v[0], "~__pregel_pull, a");
        assert_eq!(v[2], "~__pregel_push, 0000000000, False");
    }

    #[test]
    fn task_id_is_uuid_shaped_and_stable() {
        let a = task_id("1ef4f797-8335-6428-8001-8a1503f9b875", "node", 1, "node", consts::PULL, &["branch:to:node"]);
        let b = task_id("1ef4f797-8335-6428-8001-8a1503f9b875", "node", 1, "node", consts::PULL, &["branch:to:node"]);
        assert_eq!(a, b);
        assert_eq!(a.len(), 36);
        assert_eq!(a.matches('-').count(), 4);
        let c = task_id("1ef4f797-8335-6428-8001-8a1503f9b875", "node", 2, "node", consts::PULL, &["branch:to:node"]);
        assert_ne!(a, c);
    }

    #[test]
    fn interrupt_id_matches_hash_of_ns() {
        assert_eq!(interrupt_id("", 0), "99aa06d3014798d86001c324468d497f");
        assert_eq!(interrupt_id("p:1", 0), xxh3_128_hexdigest(b"p:1"));
        assert_eq!(interrupt_id("p:1", 2), xxh3_128_hexdigest(b"p:1|2"));
        assert!(is_hex32(&interrupt_id("p:1", 1)));
    }

    fn is_hex32(s: &str) -> bool {
        crate::types::is_xxh3_hexdigest(s)
    }

    #[test]
    fn namespace_helpers() {
        assert_eq!(strip_task_ids("a:1|b:2"), "a|b");
        assert_eq!(recast_checkpoint_ns("a:1|3|b:2"), "a|b");
        assert_eq!(checkpoint_ns_for_parent_command("sub:tid|inner:tid2"), "sub:tid");
        assert_eq!(checkpoint_ns_for_parent_command("inner:tid2"), "");
        assert_eq!(checkpoint_ns_for_parent_command("a:1|b:2|1|2"), "a:1");
        assert_eq!(checkpoint_ns_for_parent_command("a:1|1|b:2"), "a:1");
    }

    use crate::channels::{BinaryOperatorAggregate, Channel, EphemeralValue, LastValue, LastValueAfterFinish, Topic};
    use crate::pregel::node::{node_fn, ReadSet};
    use crate::pregel::NodeCtx;
    use crate::error::NodeError;
    use crate::types::NodeOutput;

    fn named(mut c: Box<dyn Channel>, k: &str) -> Box<dyn Channel> {
        c.set_key(k.to_string());
        c
    }

    fn tw(name: &str, triggers: &[&str], writes: Vec<(&str, Value)>) -> TaskWrites {
        TaskWrites {
            name: name.into(),
            path: task_path_str(&TaskPath::Pull(name.into())),
            triggers: triggers.iter().map(|s| s.to_string()).collect(),
            writes: writes.into_iter().map(|(c, v)| (c.to_string(), v)).collect(),
        }
    }

    fn nv(c: Option<&Version>) -> Version {
        Version::next(c)
    }

    #[test]
    fn apply_writes_merges_in_path_order_and_shares_one_version() {
        let mut channels = ChannelMap::new();
        channels.insert(
            "log".into(),
            named(Box::new(BinaryOperatorAggregate::from_fn(crate::graph::reducers::append).with_initial(json!([]))), "log"),
        );
        channels.insert("n".into(), named(Box::new(LastValue::new()), "n"));
        channels.insert("branch:to:x".into(), named(Box::new(EphemeralValue::new(false)), "branch:to:x"));
        let mut cp = Checkpoint::empty();
        let mut tasks = vec![
            tw("b", &[], vec![("log", json!(["b"])), ("n", json!(1))]),
            tw("a", &[], vec![("log", json!(["a"])), ("branch:to:x", Value::Null)]),
        ];
        let t2n: HashMap<String, Vec<String>> = [("branch:to:x".to_string(), vec!["x".to_string()])].into();
        let updated = apply_writes(&mut cp, &mut channels, &mut tasks, &nv, &t2n).unwrap();
        // a sorts before b regardless of the order given
        assert_eq!(channels["log"].get(), Some(json!(["a", "b"])));
        assert_eq!(updated, ["branch:to:x", "log", "n"].iter().map(|s| s.to_string()).collect());
        // one shared next_version for every channel touched in the step
        assert_eq!(cp.channel_versions["log"], cp.channel_versions["n"]);
        assert_eq!(cp.channel_versions["log"], cp.channel_versions["branch:to:x"]);
        // pure input application (no triggers) does not sweep ephemeral channels
        let mut tasks = vec![tw("__input__", &[], vec![])];
        let before = cp.channel_versions.clone();
        apply_writes(&mut cp, &mut channels, &mut tasks, &nv, &t2n).unwrap();
        assert!(channels["branch:to:x"].is_available());
        assert_eq!(cp.channel_versions["log"], before["log"]);
    }

    #[test]
    fn apply_writes_sweeps_ephemerals_records_versions_seen_and_bumps_only_on_change() {
        let mut channels = ChannelMap::new();
        channels.insert("branch:to:x".into(), named(Box::new(EphemeralValue::new(false)), "branch:to:x"));
        channels.insert("keep".into(), named(Box::new(LastValue::new()), "keep"));
        channels.insert("box".into(), named(Box::new(Topic::new(false)), "box"));
        let mut cp = Checkpoint::empty();
        let t2n: HashMap<String, Vec<String>> = [("branch:to:x".to_string(), vec!["x".to_string()])].into();
        let mut t = vec![tw("start", &[], vec![("branch:to:x", Value::Null), ("keep", json!(1)), ("box", json!("m"))])];
        apply_writes(&mut cp, &mut channels, &mut t, &nv, &t2n).unwrap();
        let v1 = cp.channel_versions.clone();
        // x runs (it was triggered by branch:to:x) and writes nothing
        let mut t = vec![tw("x", &["branch:to:x"], vec![])];
        let updated = apply_writes(&mut cp, &mut channels, &mut t, &nv, &t2n).unwrap();
        assert!(!channels["branch:to:x"].is_available(), "ephemeral cleared by the sweep");
        assert!(!channels["box"].is_available(), "non-accumulating topic cleared");
        assert_eq!(cp.versions_seen["x"]["branch:to:x"], v1["branch:to:x"]);
        assert_eq!(cp.channel_versions["keep"], v1["keep"], "unchanged LastValue keeps its version");
        assert!(cp.channel_versions["branch:to:x"] > v1["branch:to:x"]);
        assert!(updated.is_empty(), "cleared channels are no longer available");
    }

    #[test]
    fn finish_phase_releases_deferred_channels_only_when_nothing_else_triggers() {
        let mut channels = ChannelMap::new();
        channels.insert("branch:to:d".into(), named(Box::new(LastValueAfterFinish::new()), "branch:to:d"));
        channels.insert("branch:to:e".into(), named(Box::new(EphemeralValue::new(false)), "branch:to:e"));
        let mut cp = Checkpoint::empty();
        let t2n: HashMap<String, Vec<String>> =
            [("branch:to:d".to_string(), vec!["d".to_string()]), ("branch:to:e".to_string(), vec!["e".to_string()])].into();
        // a writes both: e will be triggered, so d must still wait
        let mut t = vec![tw("a", &["t"], vec![("branch:to:d", Value::Null), ("branch:to:e", Value::Null)])];
        let updated = apply_writes(&mut cp, &mut channels, &mut t, &nv, &t2n).unwrap();
        assert!(updated.contains("branch:to:e") && !updated.contains("branch:to:d"));
        assert!(!channels["branch:to:d"].is_available());
        // e runs and writes nothing: now the graph is quiescent and d is released
        let mut t = vec![tw("e", &["branch:to:e"], vec![])];
        let updated = apply_writes(&mut cp, &mut channels, &mut t, &nv, &t2n).unwrap();
        assert!(channels["branch:to:d"].is_available());
        assert!(updated.contains("branch:to:d"));
    }

    fn pnode(name: &str, triggers: &[&str], reads: ReadSet) -> PregelNode {
        PregelNode {
            name: name.into(),
            triggers: triggers.iter().map(|s| s.to_string()).collect(),
            channels: reads,
            bound: std::sync::Arc::new(node_fn(|_i: Value, _c: NodeCtx| async { Ok::<NodeOutput, NodeError>(NodeOutput::None) })),
            writers: vec![],
            retry_policy: vec![],
            cache_policy: None,
            tags: vec![],
            metadata: Map::new(),
            timeout: None,
            error_handler: None,
            is_error_handler: false,
        }
    }

    #[test]
    fn prepare_next_tasks_orders_push_before_pull_and_respects_versions_seen() {
        let mut nodes: IndexMap<String, PregelNode> = IndexMap::new();
        nodes.insert("zeta".into(), pnode("zeta", &["branch:to:zeta"], ReadSet::Many(vec!["k".into()])));
        nodes.insert("alpha".into(), pnode("alpha", &["branch:to:alpha"], ReadSet::One("k".into())));
        let mut channels = ChannelMap::new();
        for k in ["branch:to:zeta", "branch:to:alpha"] {
            channels.insert(k.into(), named(Box::new(EphemeralValue::new(false)), k));
        }
        channels.insert("k".into(), named(Box::new(LastValue::new()), "k"));
        channels.insert(consts::TASKS.into(), named(Box::new(Topic::new(false)), consts::TASKS));
        channels.get_mut("branch:to:zeta").unwrap().update(&[Value::Null]).unwrap();
        channels.get_mut("branch:to:alpha").unwrap().update(&[Value::Null]).unwrap();
        channels.get_mut("k").unwrap().update(&[json!(5)]).unwrap();
        channels.get_mut(consts::TASKS).unwrap().update(&[Send::new("zeta", json!({"arg": 1})).to_value()]).unwrap();
        let mut cp = Checkpoint::empty();
        cp.channel_versions = ["branch:to:zeta", "branch:to:alpha", "k", consts::TASKS].iter().map(|k| (k.to_string(), Version::next(None))).collect();
        let p = PrepareCtx { nodes: &nodes, channels: &channels, checkpoint: &cp, step: 3, parent_ns: "", default_cache: None };
        let t2n: HashMap<String, Vec<String>> = [
            ("branch:to:zeta".to_string(), vec!["zeta".to_string()]),
            ("branch:to:alpha".to_string(), vec!["alpha".to_string()]),
        ]
        .into();
        let all = prepare_next_tasks(&p, None, &t2n);
        let names: Vec<(&str, &TaskPath)> = all.values().map(|t| (t.name.as_str(), &t.path)).collect();
        assert_eq!(names[0], ("zeta", &TaskPath::Push(0)), "PUSH tasks come first");
        assert_eq!(names[1].0, "zeta", "then PULL tasks in node insertion order");
        assert_eq!(names[2].0, "alpha");
        assert_eq!(all.values().next().unwrap().input, json!({"arg": 1}), "a Send arg is the whole input");
        let alpha = all.values().find(|t| t.name == "alpha").unwrap();
        assert_eq!(alpha.input, json!(5), "single-channel read gives the bare value");
        let zeta_pull = all.values().find(|t| t.name == "zeta" && matches!(t.path, TaskPath::Pull(_))).unwrap();
        assert_eq!(zeta_pull.input, json!({"k": 5}));
        assert_eq!(zeta_pull.ns, format!("zeta:{}", zeta_pull.id));
        // updated_channels fast path: only nodes triggered by those channels, sorted by name
        let upd: BTreeSet<String> = ["branch:to:zeta", "branch:to:alpha"].iter().map(|s| s.to_string()).collect();
        let fast = prepare_next_tasks(&p, Some(&upd), &t2n);
        let pulls: Vec<&str> = fast.values().filter(|t| matches!(t.path, TaskPath::Pull(_))).map(|t| t.name.as_str()).collect();
        assert_eq!(pulls, ["alpha", "zeta"]);
        // a node that already saw the trigger version is not triggered again
        let mut cp2 = cp.clone();
        cp2.versions_seen.insert("alpha".into(), [("branch:to:alpha".to_string(), cp.channel_versions["branch:to:alpha"].clone())].into());
        let p2 = PrepareCtx { checkpoint: &cp2, ..p };
        let again = prepare_next_tasks(&p2, None, &t2n);
        assert!(!again.values().any(|t| t.name == "alpha"));
        // nested namespaces prefix the task namespace
        let p3 = PrepareCtx { parent_ns: "outer:1", ..p2 };
        let nested = prepare_next_tasks(&p3, None, &t2n);
        let z = nested.values().find(|t| matches!(t.path, TaskPath::Pull(_))).unwrap();
        assert!(z.ns.starts_with("outer:1|zeta:"));
        // an empty single-channel input skips the task
        let ch2 = clone_empty_k(&channels);
        let p4 = PrepareCtx { channels: &ch2, ..p3 };
        assert!(!prepare_next_tasks(&p4, None, &t2n).values().any(|t| t.name == "alpha"));
    }

    fn clone_empty_k(src: &ChannelMap) -> ChannelMap {
        let mut m = ChannelMap::new();
        for (k, c) in src {
            m.insert(k.clone(), if k == "k" { c.restore(None) } else { c.box_clone() });
        }
        m
    }
}
