//! State API: `get_state`, `get_state_history`, `update_state`, `bulk_update_state`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use futures::future::BoxFuture;
use serde_json::Value;

use super::algo::{apply_writes, prepare_next_tasks, read_task_statuses, recast_checkpoint_ns, task_path_str, PrepareCtx, Task, TaskWrites};
use super::writers::compute_writes;
use super::{CheckpointerMode, Pregel};
use crate::channels::{channels_from_checkpoint, clone_channels, read_channels};
use crate::checkpoint::{create_checkpoint, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver, CheckpointSource, CheckpointTuple, ListQuery};
use crate::error::GraphError;
use crate::types::{consts, ChannelVersions, Interrupt, NodeOutput, RunConfig, Version, END, START};

/// State of a task spawned from a subgraph node.
#[derive(Debug, Clone)]
pub enum TaskState {
    /// Address of the subgraph's checkpoints.
    Config(CheckpointConfig),
    /// The subgraph's own snapshot (`subgraphs = true`).
    Snapshot(Box<StateSnapshot>),
}

/// A pending or finished task of a snapshot.
#[derive(Debug, Clone)]
pub struct PregelTask {
    /// Task id.
    pub id: String,
    /// Node name.
    pub name: String,
    /// Recorded error, if any.
    pub error: Option<Value>,
    /// Interrupts raised by the task.
    pub interrupts: Vec<Interrupt>,
    /// Subgraph state, for subgraph nodes.
    pub state: Option<TaskState>,
    /// The task's output writes, when it finished.
    pub result: Option<Value>,
}

/// Snapshot of a thread at a checkpoint.
#[derive(Debug, Clone)]
pub struct StateSnapshot {
    /// State values (stream channels).
    pub values: Value,
    /// Names of the tasks that still have to run.
    pub next: Vec<String>,
    /// Address of this checkpoint (usable directly as the config of `invoke` for replay).
    pub config: RunConfig,
    /// Checkpoint metadata (`None` for an empty thread).
    pub metadata: Option<CheckpointMetadata>,
    /// Checkpoint timestamp.
    pub created_at: Option<String>,
    /// Address of the parent checkpoint.
    pub parent_config: Option<RunConfig>,
    /// Tasks planned from this checkpoint.
    pub tasks: Vec<PregelTask>,
    /// Interrupts of the tasks.
    pub interrupts: Vec<Interrupt>,
}

/// One `update_state` entry.
#[derive(Debug, Clone, Default)]
pub struct StateUpdate {
    /// Values as if returned by the node (`None` writes no state but runs the node's writers).
    pub values: Option<Value>,
    /// Node the update is attributed to (`None` = infer).
    pub as_node: Option<String>,
}

fn run_config_of(c: &CheckpointConfig, md: Option<&CheckpointMetadata>) -> RunConfig {
    RunConfig {
        thread_id: Some(c.thread_id.clone()),
        checkpoint_ns: c.checkpoint_ns.clone(),
        checkpoint_id: c.checkpoint_id.clone(),
        checkpoint_map: md.map(|m| m.parents.clone()).unwrap_or_default(),
        ..Default::default()
    }
}

impl Pregel {
    fn own_saver(&self) -> Result<Arc<dyn CheckpointSaver>, GraphError> {
        match &self.inner.checkpointer {
            CheckpointerMode::Saver(s) => Ok(s.clone()),
            _ => Err(GraphError::Config("No checkpointer set".into())),
        }
    }

    /// The subgraph at `recast` (node names joined by `|`, no task ids), if any.
    pub fn find_subgraph(&self, recast: &str) -> Option<Pregel> {
        let mut cur = self.clone();
        for seg in recast.split('|').filter(|s| !s.is_empty()) {
            let sub = cur.inner.nodes.get(seg)?.bound.as_subgraph()?.clone();
            cur = sub;
        }
        Some(cur)
    }

    fn route(&self, cfg: &RunConfig) -> Result<Pregel, GraphError> {
        if cfg.checkpoint_ns.is_empty() {
            return Ok(self.clone());
        }
        self.find_subgraph(&recast_checkpoint_ns(&cfg.checkpoint_ns))
            .ok_or_else(|| GraphError::Config(format!("Subgraph '{}' not found", cfg.checkpoint_ns)))
    }

    /// Current state of a thread (the latest checkpoint, or the one addressed by `cfg.checkpoint_id`).
    /// With a nested `cfg.checkpoint_ns` the state of that subgraph is returned.
    pub async fn get_state(&self, cfg: &RunConfig, subgraphs: bool) -> Result<StateSnapshot, GraphError> {
        let saver = self.own_saver()?;
        let target = self.route(cfg)?;
        let addr = cfg.checkpoint_config()?;
        let saved = saver.get_tuple(&addr).await?;
        let live = cfg.checkpoint_id.is_none();
        target.snapshot_here(saver, cfg.clone(), saved, subgraphs, live).await
    }

    /// Checkpoint history of a thread, newest first (each snapshot is a record of its step).
    pub async fn get_state_history(
        &self,
        cfg: &RunConfig,
        filter: Option<&serde_json::Map<String, Value>>,
        before: Option<&RunConfig>,
        limit: Option<usize>,
    ) -> Result<Vec<StateSnapshot>, GraphError> {
        let saver = self.own_saver()?;
        let target = self.route(cfg)?;
        let addr = CheckpointConfig { checkpoint_id: None, ..cfg.checkpoint_config()? };
        let before_cfg = match before {
            Some(b) => Some(b.checkpoint_config()?),
            None => None,
        };
        let tuples = saver.list(&ListQuery::from(&addr), filter, before_cfg.as_ref(), limit).await?;
        let mut out = Vec::new();
        for t in tuples {
            out.push(target.snapshot_here(saver.clone(), cfg.clone(), Some(t), false, false).await?);
        }
        Ok(out)
    }

    fn snapshot_here(
        &self,
        saver: Arc<dyn CheckpointSaver>,
        cfg: RunConfig,
        saved: Option<CheckpointTuple>,
        recurse: bool,
        live: bool,
    ) -> BoxFuture<'static, Result<StateSnapshot, GraphError>> {
        let this = self.clone();
        Box::pin(async move {
            let Some(saved) = saved else {
                return Ok(StateSnapshot {
                    values: Value::Object(Default::default()),
                    next: Vec::new(),
                    config: cfg,
                    metadata: None,
                    created_at: None,
                    parent_config: None,
                    tasks: Vec::new(),
                    interrupts: Vec::new(),
                });
            };
            let p = &this.inner;
            let mut checkpoint = saved.checkpoint.clone();
            let step = saved.metadata.step + 1;
            let mut channels = channels_from_checkpoint(&p.channels, &checkpoint.channel_values);
            let ns = saved.config.checkpoint_ns.clone();
            let mut tasks: Vec<Task> = {
                let pctx = PrepareCtx { nodes: &p.nodes, channels: &channels, checkpoint: &checkpoint, step, parent_ns: &ns, default_cache: p.cache_policy.as_ref() };
                prepare_next_tasks(&pctx, None, &p.trigger_to_nodes).into_values().collect()
            };
            let mut states: BTreeMap<String, TaskState> = BTreeMap::new();
            for t in &tasks {
                let Some(sub) = p.nodes.get(&t.name).and_then(|n| n.bound.as_subgraph()) else { continue };
                let addr = CheckpointConfig { thread_id: saved.config.thread_id.clone(), checkpoint_ns: t.ns.clone(), checkpoint_id: None };
                if recurse {
                    let sub_saved = saver.get_tuple(&addr).await?;
                    let sub_cfg = run_config_of(&addr, None);
                    let snap = sub.snapshot_here(saver.clone(), sub_cfg, sub_saved, true, true).await?;
                    states.insert(t.id.clone(), TaskState::Snapshot(Box::new(snap)));
                } else {
                    states.insert(t.id.clone(), TaskState::Config(addr));
                }
            }
            let nvf = |c: Option<&Version>| Version::next(c);
            let null_writes: Vec<(String, Value)> =
                saved.pending_writes.iter().filter(|(t, _, _)| t == consts::NULL_TASK_ID).map(|(_, c, v)| (c.clone(), v.clone())).collect();
            if !null_writes.is_empty() {
                let mut tw = vec![TaskWrites { name: consts::INPUT.into(), path: String::new(), triggers: vec![], writes: null_writes }];
                apply_writes(&mut checkpoint, &mut channels, &mut tw, &nvf, &p.trigger_to_nodes)?;
            }
            let statuses = read_task_statuses(&saved.pending_writes);
            if live && !saved.pending_writes.is_empty() {
                for t in tasks.iter_mut() {
                    if let Some(st) = statuses.get(&t.id) {
                        t.writes.extend(st.output.clone());
                    }
                }
                let mut tw: Vec<TaskWrites> = tasks.iter().filter(|t| !t.writes.is_empty()).map(Into::into).collect();
                if !tw.is_empty() {
                    apply_writes(&mut checkpoint, &mut channels, &mut tw, &nvf, &p.trigger_to_nodes)?;
                }
            }
            let stream_names = p.stream.names();
            let mut out_tasks = Vec::new();
            let mut all_interrupts = Vec::new();
            for t in &tasks {
                let st = statuses.get(&t.id);
                let finished = st.is_some_and(|s| s.finished());
                let interrupts: Vec<Interrupt> = match st {
                    Some(s) if !(live && finished) => s.interrupts.clone(),
                    _ => Vec::new(),
                };
                let result = st.filter(|s| s.finished()).map(|s| {
                    if let Some((_, v)) = s.output.iter().find(|(c, _)| c == consts::RETURN) {
                        v.clone()
                    } else {
                        let mut m = serde_json::Map::new();
                        for (c, v) in &s.output {
                            if stream_names.contains(&c.as_str()) {
                                m.insert(c.clone(), v.clone());
                            }
                        }
                        Value::Object(m)
                    }
                });
                all_interrupts.extend(interrupts.clone());
                out_tasks.push(PregelTask {
                    id: t.id.clone(),
                    name: t.name.clone(),
                    error: st.and_then(|s| s.error.clone()),
                    interrupts,
                    state: states.get(&t.id).cloned(),
                    result,
                });
            }
            let next = tasks.iter().filter(|t| t.writes.is_empty()).map(|t| t.name.clone()).collect();
            Ok(StateSnapshot {
                values: read_channels(&channels, &p.stream),
                next,
                config: run_config_of(&saved.config, Some(&saved.metadata)),
                metadata: Some(saved.metadata.clone()),
                created_at: Some(saved.checkpoint.ts.clone()),
                parent_config: saved.parent_config.as_ref().map(|c| run_config_of(c, Some(&saved.metadata))),
                tasks: out_tasks,
                interrupts: all_interrupts,
            })
        })
    }

    fn infer_as_node(&self, cp: &Checkpoint) -> Option<String> {
        let nodes = &self.inner.nodes;
        if nodes.len() == 1 {
            return nodes.keys().next().cloned();
        }
        if cp.versions_seen.is_empty() {
            return nodes.contains_key(START).then(|| START.to_string());
        }
        let mut seen: Vec<(&Version, &String)> = Vec::new();
        for (n, vs) in &cp.versions_seen {
            if nodes.contains_key(n) {
                for v in vs.values() {
                    seen.push((v, n));
                }
            }
        }
        seen.sort();
        match seen.len() {
            0 => None,
            1 => Some(seen[0].1.clone()),
            l if seen[l - 1].0 != seen[l - 2].0 => Some(seen[l - 1].1.clone()),
            _ => None,
        }
    }

    /// Update the state as if node `as_node` had run and returned `values`. Creates a new
    /// checkpoint (`source = update`) whose parent is the addressed (or latest) checkpoint, so
    /// passing a `checkpoint_id` forks history. Does not run the graph.
    pub async fn update_state(&self, cfg: &RunConfig, values: Option<Value>, as_node: Option<&str>) -> Result<RunConfig, GraphError> {
        self.bulk_update_state(cfg, vec![vec![StateUpdate { values, as_node: as_node.map(String::from) }]]).await
    }

    /// Apply several supersteps of updates, each producing one checkpoint.
    pub async fn bulk_update_state(&self, cfg: &RunConfig, supersteps: Vec<Vec<StateUpdate>>) -> Result<RunConfig, GraphError> {
        if supersteps.is_empty() {
            return Err(GraphError::InvalidUpdate("No supersteps provided".into()));
        }
        if supersteps.iter().any(Vec::is_empty) {
            return Err(GraphError::InvalidUpdate("No updates provided".into()));
        }
        let saver = self.own_saver()?;
        let target = self.route(cfg)?;
        target.bulk_update_here(saver, cfg, supersteps).await
    }

    async fn bulk_update_here(&self, saver: Arc<dyn CheckpointSaver>, cfg: &RunConfig, supersteps: Vec<Vec<StateUpdate>>) -> Result<RunConfig, GraphError> {
        let p = &self.inner;
        let addr = cfg.checkpoint_config()?;
        let saved = saver.get_tuple(&addr).await?;
        if saved.is_none() && cfg.checkpoint_id.is_some() {
            return Err(GraphError::Config("checkpoint not found".into()));
        }
        let fresh = saved.is_none();
        let (mut checkpoint, mut step, mut parent_id, parents, pending) = match &saved {
            Some(t) => (t.checkpoint.clone(), t.metadata.step, t.config.checkpoint_id.clone(), t.metadata.parents.clone(), t.pending_writes.clone()),
            None => (Checkpoint::empty(), -1, None, BTreeMap::new(), Vec::new()),
        };
        let mut prev_versions: ChannelVersions = checkpoint.channel_versions.clone();
        let mut channels = channels_from_checkpoint(&p.channels, &checkpoint.channel_values);
        let ns = cfg.checkpoint_ns.clone();
        let mut last_id = parent_id.clone().unwrap_or_default();
        let nvf = |c: Option<&Version>| saver.get_next_version(c);
        for (si, updates) in supersteps.into_iter().enumerate() {
            let mut source = CheckpointSource::Update;
            let mut next_step = if fresh && si == 0 { 0 } else { step + 1 };
            let mut tws: Vec<TaskWrites> = Vec::new();
            if updates.len() == 1 && updates[0].as_node.as_deref() == Some(consts::INPUT) {
                let u = &updates[0];
                let Some(v) = &u.values else { return Err(GraphError::InvalidUpdate("Cannot update as input without values".into())) };
                source = CheckpointSource::Input;
                if fresh && si == 0 {
                    next_step = -1;
                }
                tws.push(TaskWrites { name: consts::INPUT.into(), path: String::new(), triggers: vec![], writes: vec![(START.to_string(), v.clone())] });
            } else if updates.len() == 1 && updates[0].as_node.as_deref() == Some(END) && updates[0].values.is_none() {
                // clear: finish every pending task with its saved writes
                let tasks: Vec<Task> = {
                    let pctx = PrepareCtx { nodes: &p.nodes, channels: &channels, checkpoint: &checkpoint, step: step + 1, parent_ns: &ns, default_cache: None };
                    prepare_next_tasks(&pctx, None, &p.trigger_to_nodes).into_values().collect()
                };
                let statuses = read_task_statuses(&pending);
                for mut t in tasks {
                    if let Some(st) = statuses.get(&t.id) {
                        t.writes = st.output.clone();
                    }
                    tws.push(TaskWrites::from(&t));
                }
                let null: Vec<(String, Value)> = pending.iter().filter(|(t, _, _)| t == consts::NULL_TASK_ID).map(|(_, c, v)| (c.clone(), v.clone())).collect();
                if !null.is_empty() {
                    tws.push(TaskWrites { name: consts::INPUT.into(), path: String::new(), triggers: vec![], writes: null });
                }
            } else {
                if updates.len() > 1 && updates.iter().any(|u| u.as_node.is_none()) {
                    return Err(GraphError::InvalidUpdate("Ambiguous update, specify as_node".into()));
                }
                let snapshot = clone_channels(&channels);
                for (i, u) in updates.iter().enumerate() {
                    let as_node = match &u.as_node {
                        Some(n) => n.clone(),
                        None => self.infer_as_node(&checkpoint).ok_or_else(|| GraphError::InvalidUpdate("Ambiguous update, specify as_node".into()))?,
                    };
                    let node = p.nodes.get(&as_node).ok_or_else(|| GraphError::InvalidUpdate(format!("Node {as_node} does not exist")))?;
                    if node.writers.is_empty() {
                        return Err(GraphError::InvalidUpdate(format!("Node {as_node} has no writers")));
                    }
                    let out = match &u.values {
                        Some(v) => NodeOutput::from(v.clone()),
                        None => NodeOutput::None,
                    };
                    let writes = compute_writes(node, &out, &Value::Null, &snapshot).map_err(|e| match e {
                        crate::error::NodeError::Graph(g) => *g,
                        other => GraphError::InvalidUpdate(other.to_string()),
                    })?;
                    let mut writes = writes;
                    for (c, v) in writes.iter_mut() {
                        if let Some(spec) = p.channels.get(c) {
                            spec.prepare_write(v);
                        }
                    }
                    tws.push(TaskWrites { name: as_node, path: task_path_str(&super::algo::TaskPath::Push(i)).replace("__pregel_push", consts::INTERRUPT), triggers: vec![consts::INTERRUPT.into()], writes });
                }
            }
            let updated: BTreeSet<String> = apply_writes(&mut checkpoint, &mut channels, &mut tws, &nvf, &p.trigger_to_nodes)?;
            let mut channel_values = BTreeMap::new();
            for (k, ch) in &channels {
                if checkpoint.channel_versions.contains_key(k) {
                    if let Some(v) = ch.checkpoint() {
                        channel_values.insert(k.clone(), v);
                    }
                }
            }
            let new_cp = create_checkpoint(&checkpoint, &channel_values, next_step, Some(&updated));
            let md = CheckpointMetadata { source: Some(source), step: next_step, parents: parents.clone(), extra: Default::default() };
            let null = Version::null();
            let new_versions: ChannelVersions =
                new_cp.channel_versions.iter().filter(|(k, v)| *v > prev_versions.get(*k).unwrap_or(&null)).map(|(k, v)| (k.clone(), v.clone())).collect();
            let put_addr = CheckpointConfig { thread_id: addr.thread_id.clone(), checkpoint_ns: ns.clone(), checkpoint_id: parent_id.clone() };
            saver.put(&put_addr, &new_cp, &md, &new_versions).await?;
            prev_versions = new_cp.channel_versions.clone();
            last_id = new_cp.id.clone();
            parent_id = Some(new_cp.id.clone());
            step = next_step;
            checkpoint = new_cp;
        }
        let mut out = RunConfig {
            thread_id: Some(addr.thread_id),
            checkpoint_ns: ns,
            checkpoint_id: Some(last_id),
            checkpoint_map: parents,
            ..Default::default()
        };
        out.recursion_limit = cfg.recursion_limit;
        Ok(out)
    }
}
