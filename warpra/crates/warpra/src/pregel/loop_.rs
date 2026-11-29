//! The Pregel loop: enter / first / tick / execute / after_tick / exit (spec 1.4).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use std::panic::AssertUnwindSafe;

use futures::FutureExt;
use indexmap::IndexMap;
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use tokio::task::JoinSet;

use super::algo::{
    apply_writes, checkpoint_ns_for_parent_command, prepare_next_tasks, read_task_statuses, recast_checkpoint_ns, should_interrupt, task_id, task_path_str,
    PrepareCtx, Task, TaskPath, TaskWrites,
};
use super::ctx::{CtxInner, NodeCtx, NodeFailure, NullResume, RunShared};
use super::node::PregelNode;
use super::replay::ReplayState;
use super::runtime::scope_ctx;
use super::timeout::{run_timed, Progress};
use super::writers::compute_writes;
use super::PregelInner;
use crate::channels::{channels_from_checkpoint, clone_channels, read_channels, ChannelMap};
use crate::checkpoint::{scalar_metadata, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver, CheckpointSource};
use crate::error::{GraphBubbleUp, GraphError, NodeError, UnknownInterruptReason};
use crate::stream::StreamSink;
use crate::types::{
    consts, is_xxh3_hexdigest, ChannelVersions, Command, Durability, Goto, GraphInput, Interrupt, Keys, NodeOutput, Nodes, Resume, RunConfig, StreamMode, Version,
    START,
};

/// Per-call options.
#[derive(Clone, Default)]
pub struct StreamOpts {
    /// Also stream events of subgraphs (with their namespaces).
    pub subgraphs: bool,
    /// Override compile-time `interrupt_before` when non-empty.
    pub interrupt_before: Option<Nodes>,
    /// Override compile-time `interrupt_after` when non-empty.
    pub interrupt_after: Option<Nodes>,
    /// Persistence mode.
    pub durability: Durability,
    /// Override the output channels.
    pub output_keys: Option<Keys>,
    /// Cooperative cancellation: once cancelled, the run stops at the next superstep boundary (after
    /// the current superstep committed, before the next one starts) and fails with
    /// [`GraphError::Cancelled`]. The last checkpoint records the pending `next` nodes, so the thread
    /// can be resumed later. Only the root run observes the token. (Dropping the stream returned by
    /// `Pregel::stream` still aborts the run immediately.)
    pub cancel: Option<tokio_util::sync::CancellationToken>,
}

/// Link to the parent run of a nested (subgraph) run.
pub(crate) struct NestedLink {
    pub saver: Option<Arc<dyn CheckpointSaver>>,
    pub null_resume: Arc<NullResume>,
    pub resume_map: Option<Arc<BTreeMap<String, Value>>>,
    pub resuming: bool,
    pub store: Option<Arc<dyn crate::store::BaseStore>>,
    /// Progress clock of the calling task (so subgraph progress refreshes its idle timeout).
    pub progress: Option<Arc<Progress>>,
    /// The parent's replay state while it time-travels (subgraphs load pre-replay checkpoints).
    pub replay: Option<Arc<ReplayState>>,
}

pub(crate) struct RunRequest {
    pub input: GraphInput,
    pub cfg: RunConfig,
    pub opts: StreamOpts,
    pub sink: StreamSink,
    pub nested: Option<NestedLink>,
}

pub(crate) struct RunResult {
    pub output: Value,
    pub interrupts: Vec<Interrupt>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Status {
    Pending,
    Done,
    InterruptBefore,
    InterruptAfter,
    OutOfSteps,
}

/// What committing a finished task led to.
enum Committed {
    Done,
    Interrupt(Vec<Interrupt>),
    /// The task failed and its node-level error handler task was scheduled in the same superstep.
    Handler(Box<Task>),
}

struct TaskOutcome {
    task_id: String,
    resume_writes: Vec<(String, Value)>,
    result: Result<Vec<(String, Value)>, NodeError>,
}

struct Loop {
    p: Arc<PregelInner>,
    cfg: RunConfig,
    shared: Arc<RunShared>,
    saver: Option<Arc<dyn CheckpointSaver>>,
    step: i64,
    stop: i64,
    status: Status,
    checkpoint: Checkpoint,
    metadata: CheckpointMetadata,
    channels: ChannelMap,
    tasks: IndexMap<String, Task>,
    updated_channels: Option<BTreeSet<String>>,
    nested: bool,
    is_resuming: bool,
    is_replaying: bool,
    interrupt_before: Nodes,
    interrupt_after: Nodes,
    saved_parent: Option<String>,
    parent_cfg: Option<CheckpointConfig>,
    prev_versions: ChannelVersions,
    exit_unsaved: Option<(Checkpoint, CheckpointMetadata, ChannelVersions)>,
    interrupts: Vec<Interrupt>,
    interrupted_in_execute: bool,
    output_keys: Keys,
    sink: StreamSink,
    durability: Durability,
    /// Failure context of scheduled error-handler tasks, by handler task id.
    handler_failures: std::collections::HashMap<String, NodeFailure>,
    /// The addressed checkpoint is no longer the thread's latest one.
    superseded: bool,
    /// The run points at a checkpoint: an explicit id or a replaying parent.
    addressed: bool,
    /// Cooperative cancellation token of the run.
    cancel: Option<tokio_util::sync::CancellationToken>,
}

impl Drop for Loop {
    fn drop(&mut self) {
        self.shared.abort_calls();
    }
}

fn next_version_fn(saver: Option<Arc<dyn CheckpointSaver>>) -> impl Fn(Option<&Version>) -> Version + 'static {
    move |cur| match &saver {
        Some(s) => s.get_next_version(cur),
        None => Version::next(cur),
    }
}

fn interrupts_json(is: &[Interrupt]) -> Value {
    serde_json::to_value(is).unwrap_or(Value::Null)
}

fn looks_like_message(v: &Value) -> bool {
    v.as_object().is_some_and(|o| o.contains_key("role") && (o.contains_key("content") || o.contains_key("tool_calls")))
}

/// Run a graph to completion (or interrupt).
pub(crate) async fn run(p: Arc<PregelInner>, req: RunRequest) -> Result<RunResult, GraphError> {
    let RunRequest { input, mut cfg, opts, sink, nested } = req;
    let is_nested = nested.is_some();
    if let (Some(ctx), Some(validate), false) = (&cfg.context, &p.context_validator, is_nested) {
        validate(ctx).map_err(|e| GraphError::Validation(format!("invalid run context: {e}")))?;
    }
    if cfg.recursion_limit == 0 {
        cfg.recursion_limit = RunConfig::DEFAULT_RECURSION_LIMIT;
    }
    let saver: Option<Arc<dyn CheckpointSaver>> = match &p.checkpointer {
        super::CheckpointerMode::Saver(s) => Some(s.clone()),
        super::CheckpointerMode::Inherit | super::CheckpointerMode::Persistent => nested.as_ref().and_then(|n| n.saver.clone()),
        super::CheckpointerMode::Disabled => None,
    };
    let ckpt_addr = if saver.is_some() { Some(cfg.checkpoint_config()?) } else { None };

    // load: an explicit checkpoint id wins; a replaying parent hands subgraphs its ReplayState
    let replay: Option<Arc<ReplayState>> = nested.as_ref().and_then(|n| n.replay.clone());
    let saved = match (&saver, &ckpt_addr) {
        (Some(s), Some(a)) => match (&replay, cfg.checkpoint_id.is_none()) {
            (Some(r), true) => r.get_checkpoint(&cfg.checkpoint_ns, s.as_ref(), a).await?,
            _ => s.get_tuple(a).await?,
        },
        _ => None,
    };
    // whether the thread has moved past the checkpoint this run addressed (`checkpoint_superseded`)
    let mut superseded = false;
    if let (Some(s), Some(a), Some(sv), Some(_)) = (&saver, &ckpt_addr, &saved, &cfg.checkpoint_id) {
        let latest = s.get_tuple(&CheckpointConfig { checkpoint_id: None, ..a.clone() }).await?;
        superseded = latest.is_some_and(|l| l.checkpoint.id != sv.checkpoint.id);
    }
    let addressed = cfg.checkpoint_id.is_some() || replay.is_some();
    if saved.is_none() && cfg.checkpoint_id.is_some() && saver.is_some() {
        return Err(GraphError::Config(format!("checkpoint '{}' not found", cfg.checkpoint_id.clone().unwrap_or_default())));
    }
    let (checkpoint, metadata, pending, saved_parent, parent_cfg) = match saved {
        Some(t) => (t.checkpoint.clone(), t.metadata.clone(), t.pending_writes.clone(), t.config.checkpoint_id.clone(), t.parent_config.clone()),
        None => (Checkpoint::empty(), CheckpointMetadata { step: -2, ..Default::default() }, Vec::new(), None, None),
    };
    let addressed_cfg = ckpt_addr.clone().unwrap_or_default();
    let channels = channels_from_checkpoint(&p.channels, &checkpoint.channel_values);
    let step = metadata.step + 1;
    let stop = step + i64::from(cfg.limit()) + 1;
    let prev_versions = checkpoint.channel_versions.clone();
    let updated_channels = checkpoint.updated_channels.as_ref().map(|u| u.iter().cloned().collect::<BTreeSet<String>>());

    // resume map (from a command input) or inherited from the parent
    let mut resume_map: Option<Arc<BTreeMap<String, Value>>> = nested.as_ref().and_then(|n| n.resume_map.clone());
    if let GraphInput::Command(Command { resume: Some(Resume::ByInterruptId(m)), .. }) = &input {
        resume_map = Some(Arc::new(m.clone()));
    }
    let null_resume = Arc::new(NullResume::new(nested.as_ref().map(|n| n.null_resume.clone())));
    // a subgraph loaded through the replay state re-applies its input instead of resuming
    let nested_resuming = if replay.is_some() && cfg.checkpoint_id.is_none() { nested.as_ref().map(|_| false) } else { nested.as_ref().map(|n| n.resuming) };
    let durability = opts.durability;
    let cur_cfg = CheckpointConfig { thread_id: addressed_cfg.thread_id.clone(), checkpoint_ns: cfg.checkpoint_ns.clone(), checkpoint_id: Some(checkpoint.id.clone()) };
    let store = p.store.clone().or_else(|| nested.as_ref().and_then(|n| n.store.clone()));

    // is_resuming
    let has_versions = !checkpoint.channel_versions.is_empty();
    let inferred = matches!(input, GraphInput::Resume) || matches!(input, GraphInput::Command(_));
    let is_resuming = has_versions && nested_resuming.unwrap_or(inferred);

    let shared = Arc::new(RunShared {
        saver: saver.clone(),
        ckpt_cfg: Mutex::new(cur_cfg),
        pending: Mutex::new(pending),
        durability,
        sink: sink.clone(),
        null_resume,
        resume_map,
        specs: Arc::new(clone_channels(&p.channels)),
        store,
        cache: p.cache.clone(),
        seen_messages: Mutex::new(Default::default()),
        call_aborts: Mutex::new(Vec::new()),
        exit_writes: Mutex::new(Vec::new()),
        checkpoint_id: Mutex::new(checkpoint.id.clone()),
        resuming: std::sync::atomic::AtomicBool::new(is_resuming),
        retry: p.retry_policy.clone(),
        parent_progress: nested.as_ref().and_then(|n| n.progress.clone()),
        chain: Default::default(),
        replay: Mutex::new(replay),
    });
    let interrupt_before = match &opts.interrupt_before {
        Some(n) if !n.is_empty() => n.clone(),
        _ => p.interrupt_before.clone(),
    };
    let interrupt_after = match &opts.interrupt_after {
        Some(n) if !n.is_empty() => n.clone(),
        _ => p.interrupt_after.clone(),
    };
    let output_keys = opts.output_keys.clone().unwrap_or_else(|| p.output.clone());
    let mut lp = Loop {
        p: p.clone(),
        cfg,
        shared,
        saver,
        step,
        stop,
        status: Status::Pending,
        checkpoint,
        metadata,
        channels,
        tasks: IndexMap::new(),
        updated_channels,
        nested: is_nested,
        is_resuming,
        is_replaying: false,
        interrupt_before,
        interrupt_after,
        saved_parent,
        parent_cfg,
        prev_versions,
        exit_unsaved: None,
        interrupts: Vec::new(),
        interrupted_in_execute: false,
        output_keys,
        sink,
        durability,
        handler_failures: std::collections::HashMap::new(),
        superseded,
        addressed,
        cancel: opts.cancel.clone(),
    };
    let res = lp.drive(input, nested_resuming).await;
    lp.finish(res).await
}

impl Loop {
    async fn drive(&mut self, input: GraphInput, nested_resuming: Option<bool>) -> Result<(), GraphError> {
        self.first(input, nested_resuming).await?;
        while self.tick().await? {
            self.match_cached_writes().await?;
            self.execute().await?;
            self.after_tick().await?;
        }
        Ok(())
    }

    async fn finish(mut self, res: Result<(), GraphError>) -> Result<RunResult, GraphError> {
        match res {
            Ok(()) => {
                self.flush_exit(false).await?;
                self.shared.chain.join().await?;
                if self.status == Status::OutOfSteps {
                    return Err(GraphError::Recursion { limit: self.cfg.limit() });
                }
                Ok(RunResult { output: read_channels(&self.channels, &self.output_keys), interrupts: Vec::new() })
            }
            Err(GraphError::Interrupted(is)) => {
                self.flush_exit(true).await?;
                self.shared.chain.join().await?;
                if self.nested {
                    return Err(GraphError::Interrupted(is));
                }
                if is.is_empty() {
                    self.sink.emit(StreamMode::Updates, json!({ consts::INTERRUPT: [] }));
                }
                // apply writes of tasks that finished while others interrupted (output only)
                let mut out_channels = clone_channels(&self.channels);
                if self.interrupted_in_execute || self.tasks.values().any(|t| !t.writes.is_empty()) {
                    let mut cp = self.checkpoint.clone();
                    let mut tw: Vec<TaskWrites> = self.tasks.values().filter(|t| !t.writes.is_empty()).map(Into::into).collect();
                    if !tw.is_empty() {
                        let nvf = next_version_fn(self.saver.clone());
                        if apply_writes(&mut cp, &mut out_channels, &mut tw, &nvf, &self.p.trigger_to_nodes).is_ok() {
                            let touched = tw.iter().flat_map(|t| t.writes.iter()).any(|(c, _)| self.output_keys.names().contains(&c.as_str()));
                            if touched {
                                self.sink.emit(StreamMode::Values, read_channels(&out_channels, &self.output_keys));
                            }
                        }
                    }
                }
                let output = read_channels(&out_channels, &self.output_keys);
                if self.sink.wants(StreamMode::Values) && !is.is_empty() {
                    let mut m = match &output {
                        Value::Object(m) => m.clone(),
                        Value::Null => Map::new(),
                        other => {
                            let mut m = Map::new();
                            m.insert(consts::ROOT.into(), other.clone());
                            m
                        }
                    };
                    m.insert(consts::INTERRUPT.into(), interrupts_json(&is));
                    self.sink.emit(StreamMode::Values, Value::Object(m));
                }
                Ok(RunResult { output, interrupts: is })
            }
            Err(e) => {
                let _ = self.flush_exit(true).await;
                let _ = self.shared.chain.join().await;
                Err(e)
            }
        }
    }

    /// `Durability::Exit`: persist the run's final checkpoint and writes once. Like Python, a nested
    /// run does so only when it failed or was interrupted, or when its namespace carries no task ids
    /// (a persistent subgraph); a stateless subgraph that succeeded leaves persistence to its parent.
    async fn flush_exit(&mut self, failed: bool) -> Result<(), GraphError> {
        let Some(saver) = self.saver.clone() else { return Ok(()) };
        if self.durability != Durability::Exit {
            return Ok(());
        }
        let persistent_ns = self.cfg.checkpoint_ns.split('|').all(|part| !part.contains(consts::NS_END));
        if self.nested && !failed && !persistent_ns {
            self.exit_unsaved = None;
            self.shared.exit_writes.lock().clear();
            return Ok(());
        }
        if let Some((cp, md, nv)) = self.exit_unsaved.take() {
            let addr = CheckpointConfig { thread_id: self.shared.ckpt_cfg.lock().thread_id.clone(), checkpoint_ns: self.cfg.checkpoint_ns.clone(), checkpoint_id: self.saved_parent.clone() };
            saver.put(&addr, &cp, &md, &nv).await?;
            self.saved_parent = Some(cp.id.clone());
            let writes: Vec<_> = self.shared.exit_writes.lock().drain(..).collect();
            let cfg = self.shared.ckpt_cfg.lock().clone();
            for (task_id, path, ws) in writes {
                saver.put_writes(&cfg, &ws, &task_id, &path).await?;
            }
        } else {
            // nothing new was produced: persist pending writes against the loaded checkpoint
            let writes: Vec<_> = self.shared.exit_writes.lock().drain(..).collect();
            let cfg = self.shared.ckpt_cfg.lock().clone();
            for (task_id, path, ws) in writes {
                saver.put_writes(&cfg, &ws, &task_id, &path).await?;
            }
        }
        Ok(())
    }

    fn pending_interrupt_ids(&self) -> BTreeSet<String> {
        let pending = self.shared.pending_snapshot();
        let mut ids = BTreeSet::new();
        for (_, st) in read_task_statuses(&pending) {
            if !st.finished() {
                ids.extend(st.interrupts.into_iter().map(|i| i.id));
            }
        }
        ids
    }

    async fn first(&mut self, input: GraphInput, nested_resuming: Option<bool>) -> Result<(), GraphError> {
        let is_resuming = self.is_resuming;
        let addressed = self.addressed;
        let cmd_resume = matches!(&input, GraphInput::Command(c) if c.resume.is_some());
        let is_time_traveling = addressed && !(cmd_resume || nested_resuming == Some(true));
        // finished tasks rerun only on time travel, or on a resume at a checkpoint the thread moved past
        self.is_replaying = is_time_traveling || self.superseded;
        if is_time_traveling {
            self.shared.pending.lock().retain(|w| w.1 != consts::RESUME);
        }
        let from_fork_or_update = matches!(self.metadata.source, Some(CheckpointSource::Update | CheckpointSource::Fork));
        let forks = is_resuming && is_time_traveling && (!from_fork_or_update || self.superseded);
        // the parent checkpoint subgraphs replay from, when the fork below would otherwise move it
        let mut replay_bound: Option<String> = None;
        let mut resume_is_map = false;

        if let GraphInput::Command(cmd) = &input {
            if cmd.graph.as_deref() == Some(Command::PARENT) && !self.nested {
                return Err(GraphError::InvalidUpdate("There is no parent graph".into()));
            }
            if let Some(resume) = &cmd.resume {
                if self.saver.is_none() {
                    return Err(GraphError::Config("Cannot use Command(resume=...) without checkpointer".into()));
                }
                // strict resume: refuse a resume that does not match the pending interrupts, before
                // anything is written. Nested calls inherit the parent's config and are not checked, and a
                // finished task can rerun and interrupt again on replay of a superseded checkpoint.
                let strict = self.cfg.is_strict_resume() && !self.nested && !self.superseded;
                match resume {
                    Resume::ByInterruptId(m) => {
                        if m.keys().all(|k| is_xxh3_hexdigest(k)) {
                            resume_is_map = true;
                            if strict {
                                let pending = self.pending_interrupt_ids();
                                let pending_ids: Vec<String> = pending.iter().cloned().collect();
                                if m.is_empty() {
                                    return Err(GraphError::UnknownInterrupt {
                                        message: "The resume map names no interrupt".into(),
                                        reason: UnknownInterruptReason::EmptyMap,
                                        interrupt_ids: Vec::new(),
                                        pending_ids,
                                    });
                                }
                                let unknown: Vec<String> = m.keys().filter(|k| !pending.contains(*k)).cloned().collect();
                                if let Some(first) = unknown.first() {
                                    return Err(GraphError::UnknownInterrupt {
                                        message: format!("Unknown or already-consumed interrupt: {first}"),
                                        reason: UnknownInterruptReason::NotPending,
                                        interrupt_ids: unknown,
                                        pending_ids,
                                    });
                                }
                            }
                        } else {
                            return Err(GraphError::Resume("resume map keys must be interrupt ids (32 hex characters)".into()));
                        }
                    }
                    Resume::Value(v) => {
                        let pending = self.pending_interrupt_ids();
                        if pending.len() > 1 {
                            let message = "When there are multiple pending interrupts, you must specify the interrupt id when resuming.".to_string();
                            if strict {
                                return Err(GraphError::UnknownInterrupt {
                                    message,
                                    reason: UnknownInterruptReason::Ambiguous,
                                    interrupt_ids: Vec::new(),
                                    pending_ids: pending.into_iter().collect(),
                                });
                            }
                            return Err(GraphError::Resume(message));
                        }
                        self.shared.null_resume.set(Some(v.clone()));
                    }
                }
            }
            // map_command -> writes under the null task
            let mut writes: Vec<(String, Value)> = Vec::new();
            for g in &cmd.goto {
                match g {
                    Goto::Send(s) => writes.push((consts::TASKS.into(), s.to_value())),
                    Goto::Node(n) if n == crate::types::END => {}
                    Goto::Node(n) => writes.push((format!("{}{n}", consts::BRANCH_PREFIX), Value::Null)),
                }
            }
            if let Some(Resume::Value(v)) = &cmd.resume {
                writes.push((consts::RESUME.into(), v.clone()));
            }
            if let Some(u) = &cmd.update {
                writes.extend(u.clone().into_pairs());
            }
            if writes.is_empty() && !resume_is_map {
                return Err(GraphError::EmptyInput("Received empty Command input".into()));
            }
            self.shared.prepare_writes(&mut writes);
            if forks {
                // carried into the fork checkpoint instead of being stored on the addressed one
                let mut p = self.shared.pending.lock();
                p.extend(writes.into_iter().map(|(c, v)| (consts::NULL_TASK_ID.to_string(), c, v)));
            } else {
                self.shared.put_writes(consts::NULL_TASK_ID, "", writes).await?;
            }
        }

        // apply NULL writes
        let null_writes: Vec<(String, Value)> =
            self.shared.pending_snapshot().into_iter().filter(|(t, _, _)| t == consts::NULL_TASK_ID).map(|(_, c, v)| (c, v)).collect();
        if !null_writes.is_empty() {
            let mut tw = vec![TaskWrites { name: consts::INPUT.into(), path: String::new(), triggers: vec![], writes: null_writes }];
            let nvf = next_version_fn(self.saver.clone());
            let upd = apply_writes(&mut self.checkpoint, &mut self.channels, &mut tw, &nvf, &self.p.trigger_to_nodes)?;
            if let Some(u) = &mut self.updated_channels {
                u.extend(upd);
            }
        }

        if is_resuming {
            let versions = self.checkpoint.channel_versions.clone();
            let seen = self.checkpoint.versions_seen.entry(consts::INTERRUPT.to_string()).or_default();
            for k in self.channels.keys() {
                if let Some(v) = versions.get(k) {
                    seen.insert(k.clone(), v.clone());
                }
            }
            if forks {
                if from_fork_or_update {
                    replay_bound = self.parent_cfg.as_ref().and_then(|c| c.checkpoint_id.clone());
                }
                self.shared.pending.lock().retain(|w| w.1 != consts::INTERRUPT);
                self.put_checkpoint(CheckpointSource::Fork).await?;
            }
            self.sink.emit(StreamMode::Values, read_channels(&self.channels, &self.output_keys));
        } else if let GraphInput::Value(v) = input {
            let mut input_writes = vec![(START.to_string(), v)];
            self.shared.prepare_writes(&mut input_writes);
            // discard unfinished tasks of the previous checkpoint
            let discard: Vec<TaskWrites> = {
                let pctx = PrepareCtx {
                    nodes: &self.p.nodes,
                    channels: &self.channels,
                    checkpoint: &self.checkpoint,
                    step: self.step,
                    parent_ns: &self.cfg.checkpoint_ns,
                    default_cache: self.p.cache_policy.as_ref(),
                };
                prepare_next_tasks(&pctx, self.updated_channels.as_ref(), &self.p.trigger_to_nodes).values().map(TaskWrites::from).collect()
            };
            let mut tw = discard;
            tw.push(TaskWrites { name: consts::INPUT.into(), path: String::new(), triggers: vec![], writes: input_writes });
            let nvf = next_version_fn(self.saver.clone());
            let upd = apply_writes(&mut self.checkpoint, &mut self.channels, &mut tw, &nvf, &self.p.trigger_to_nodes)?;
            self.updated_channels = Some(upd);
            self.put_checkpoint(CheckpointSource::Input).await?;
        } else if nested_resuming != Some(true) {
            return Err(GraphError::EmptyInput(format!("Received no input for {:?}", START)));
        }
        // hand the replay state to subgraphs: they restore the checkpoint from before the replay point
        if !self.nested {
            let replay = is_time_traveling.then(|| {
                let id = replay_bound
                    .or_else(|| {
                        let forked = matches!(self.metadata.source, Some(CheckpointSource::Update | CheckpointSource::Fork));
                        if forked { self.parent_cfg.as_ref().and_then(|c| c.checkpoint_id.clone()) } else { None }
                    })
                    .unwrap_or_else(|| self.checkpoint.id.clone());
                Arc::new(ReplayState::new(id))
            });
            *self.shared.replay.lock() = replay;
        }
        self.status = Status::Pending;
        Ok(())
    }

    fn prepare_tasks(&mut self) {
        let pctx = PrepareCtx {
            nodes: &self.p.nodes,
            channels: &self.channels,
            checkpoint: &self.checkpoint,
            step: self.step,
            parent_ns: &self.cfg.checkpoint_ns,
            default_cache: self.p.cache_policy.as_ref(),
        };
        self.tasks = prepare_next_tasks(&pctx, self.updated_channels.as_ref(), &self.p.trigger_to_nodes);
    }

    fn task_entries(&self, with_results: bool) -> Vec<Value> {
        let pending = self.shared.pending_snapshot();
        let statuses = read_task_statuses(&pending);
        self.tasks
            .values()
            .map(|t| {
                let st = statuses.get(&t.id);
                let mut o = Map::new();
                o.insert("id".into(), json!(t.id));
                o.insert("name".into(), json!(t.name));
                if let Some(st) = st {
                    if let Some(e) = &st.error {
                        o.insert("error".into(), e.clone());
                    } else if with_results && st.finished() {
                        let mut r = Map::new();
                        for (c, v) in &st.output {
                            if c != consts::NO_WRITES {
                                r.insert(c.clone(), v.clone());
                            }
                        }
                        o.insert("result".into(), Value::Object(r));
                    }
                    o.insert("interrupts".into(), interrupts_json(&st.interrupts));
                } else {
                    o.insert("interrupts".into(), json!([]));
                }
                o.insert("state".into(), Value::Null);
                Value::Object(o)
            })
            .collect()
    }

    fn emit_checkpoint_event(&self) {
        if self.saver.is_none() {
            return;
        }
        let want_cp = self.sink.wants(StreamMode::Checkpoints);
        let want_dbg = self.sink.wants(StreamMode::Debug);
        if !want_cp && !want_dbg {
            return;
        }
        let cfg = self.shared.ckpt_cfg.lock().clone();
        let conf = |c: &CheckpointConfig| json!({"configurable": {"thread_id": c.thread_id, "checkpoint_ns": c.checkpoint_ns, "checkpoint_id": c.checkpoint_id}});
        let payload = json!({
            "config": conf(&CheckpointConfig { checkpoint_id: Some(self.checkpoint.id.clone()), ..cfg }),
            "parent_config": self.parent_cfg.as_ref().map(conf),
            "values": read_channels(&self.channels, &self.p.stream),
            "metadata": self.metadata.to_value(),
            "next": self.tasks.values().map(|t| t.name.clone()).collect::<Vec<_>>(),
            "tasks": self.task_entries(true),
        });
        if want_dbg {
            self.sink.emit(
                StreamMode::Debug,
                json!({"step": self.step - 1, "timestamp": crate::checkpoint::now_ts(), "type": "checkpoint", "payload": payload}),
            );
        }
        if want_cp {
            self.sink.emit(StreamMode::Checkpoints, payload);
        }
    }

    fn prepare_and_emit(&mut self) {
        self.prepare_tasks();
        self.emit_checkpoint_event();
    }

    fn emit_task_start(&self, t: &Task) {
        let payload = json!({"id": t.id, "name": t.name, "input": t.input, "triggers": t.triggers});
        if self.sink.wants(StreamMode::Debug) {
            self.sink.emit(StreamMode::Debug, json!({"step": self.step, "timestamp": crate::checkpoint::now_ts(), "type": "task", "payload": payload}));
        }
        self.sink.emit(StreamMode::Tasks, payload);
    }

    fn emit_task_result(&self, t: &Task, error: Option<String>, interrupts: &[Interrupt]) {
        if t.hidden {
            return;
        }
        if !self.sink.wants(StreamMode::Tasks) && !self.sink.wants(StreamMode::Debug) {
            return;
        }
        let mut result = Map::new();
        for (c, v) in &t.writes {
            if consts::is_control_write(c) || c == consts::NO_WRITES {
                continue;
            }
            match result.get_mut(c) {
                None => {
                    result.insert(c.clone(), v.clone());
                }
                Some(existing) => {
                    if let Some(w) = existing.get_mut("$writes").and_then(Value::as_array_mut) {
                        w.push(v.clone());
                    } else {
                        let first = existing.clone();
                        *existing = json!({"$writes": [first, v]});
                    }
                }
            }
        }
        let payload = json!({"id": t.id, "name": t.name, "error": error, "interrupts": interrupts_json(interrupts), "result": result});
        if self.sink.wants(StreamMode::Debug) {
            self.sink.emit(StreamMode::Debug, json!({"step": self.step, "timestamp": crate::checkpoint::now_ts(), "type": "task_result", "payload": payload}));
        }
        self.sink.emit(StreamMode::Tasks, payload);
    }

    fn emit_updates(&self, t: &Task, cached: bool) {
        if t.hidden || !self.sink.wants(StreamMode::Updates) {
            return;
        }
        let out_names = self.p.output.names();
        let update = if let Some((_, v)) = t.writes.iter().find(|(c, _)| c == consts::RETURN) {
            v.clone()
        } else {
            let sel: Vec<&(String, Value)> = t.writes.iter().filter(|(c, _)| out_names.contains(&c.as_str())).collect();
            match &self.p.output {
                Keys::One(_) => match sel.last() {
                    Some((_, v)) => v.clone(),
                    None => Value::Null,
                },
                Keys::Many(_) => {
                    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
                    for (c, _) in &sel {
                        *counts.entry(c.as_str()).or_default() += 1;
                    }
                    if sel.is_empty() {
                        Value::Null
                    } else if counts.values().all(|n| *n == 1) {
                        Value::Object(sel.iter().map(|(c, v)| (c.clone(), v.clone())).collect())
                    } else {
                        Value::Array(sel.iter().map(|(c, v)| json!({ c.as_str(): v })).collect())
                    }
                }
            }
        };
        let mut m = Map::new();
        m.insert(t.name.clone(), update);
        if cached {
            m.insert("__metadata__".into(), json!({"cached": true}));
        }
        self.sink.emit(StreamMode::Updates, Value::Object(m));
    }

    fn scan_messages(&self, t: &Task) {
        if !self.sink.wants(StreamMode::Messages) || t.hidden {
            return;
        }
        let mut found: Vec<Value> = Vec::new();
        for (c, v) in &t.writes {
            if consts::is_pseudo_write(c) || c == consts::TASKS {
                continue;
            }
            match v {
                Value::Array(a) => found.extend(a.iter().filter(|x| looks_like_message(x)).cloned()),
                x if looks_like_message(x) => found.push(x.clone()),
                _ => {}
            }
        }
        for m in found {
            let new = match m.get("id").and_then(Value::as_str) {
                Some(id) => self.shared.seen_messages.lock().insert(id.to_string()),
                None => true,
            };
            if new {
                let mut md = t.metadata.clone();
                md.insert("tags".into(), json!(t.tags));
                self.sink.emit_message(m, Value::Object(md));
            }
        }
    }

    async fn tick(&mut self) -> Result<bool, GraphError> {
        if self.step > self.stop {
            self.status = Status::OutOfSteps;
            self.prepare_and_emit();
            return Ok(false);
        }
        self.prepare_and_emit();
        if self.tasks.is_empty() {
            self.status = Status::Done;
            return Ok(false);
        }
        if !self.is_replaying {
            self.reapply_pending_writes();
            self.resume_error_handlers();
        }
        if !self.interrupt_before.is_empty() && !should_interrupt(&self.checkpoint, &self.interrupt_before, self.tasks.values()).is_empty() {
            self.status = Status::InterruptBefore;
            return Err(GraphError::Interrupted(Vec::new()));
        }
        if !self.nested && self.cancel.as_ref().is_some_and(|c| c.is_cancelled()) {
            return Err(GraphError::Cancelled);
        }
        for t in self.tasks.values() {
            if t.hidden {
                continue;
            }
            if t.writes.is_empty() {
                self.emit_task_start(t);
            } else if !t.writes.iter().all(|(c, _)| c == consts::ERROR || c == consts::ERROR_SOURCE_NODE) {
                self.emit_updates(t, true);
            }
        }
        Ok(true)
    }

    fn reapply_pending_writes(&mut self) {
        let pending = self.shared.pending_snapshot();
        if pending.is_empty() {
            return;
        }
        let statuses = read_task_statuses(&pending);
        for t in self.tasks.values_mut() {
            if let Some(st) = statuses.get(&t.id) {
                if st.finished() {
                    t.writes = st.output.clone();
                    t.cached = true;
                }
            }
        }
    }

    async fn match_cached_writes(&mut self) -> Result<(), GraphError> {
        let Some(cache) = self.shared.cache.clone() else { return Ok(()) };
        let ids: Vec<String> = self.tasks.values().filter(|t| t.cache_key.is_some() && t.writes.is_empty()).map(|t| t.id.clone()).collect();
        for id in ids {
            let key = self.tasks[&id].cache_key.clone().expect("filtered");
            if let Some(hit) = cache.get(&key.ns, &key.key).await {
                let path = task_path_str(&self.tasks[&id].path);
                {
                    let t = self.tasks.get_mut(&id).expect("exists");
                    t.writes = hit.clone();
                    t.cached = true;
                }
                self.shared.put_writes(&id, &path, hit).await?;
                let t = self.tasks[&id].clone();
                self.emit_updates(&t, true);
            }
        }
        Ok(())
    }

    /// Task of the node-level error handler `handler` for the failed task `failed`: same input, id
    /// hashed with the failed task's id (so a resume recreates it), scheduled in the same superstep.
    fn prepare_handler_task(&self, failed: &Task, handler: &str) -> Task {
        let node = &self.p.nodes[handler];
        let ns_parent = &self.cfg.checkpoint_ns;
        let checkpoint_ns = if ns_parent.is_empty() { handler.to_string() } else { format!("{ns_parent}|{handler}") };
        let id = task_id(&self.checkpoint.id, &checkpoint_ns, self.step, handler, consts::PUSH, &["node_error_handler", failed.id.as_str()]);
        let ns = format!("{checkpoint_ns}{}{id}", consts::NS_END);
        let mut path_values: Vec<Value> = match &failed.path {
            TaskPath::Pull(n) => vec![json!(consts::PULL), json!(n)],
            TaskPath::Push(i) => vec![json!(consts::PUSH), json!(i), json!(false)],
            _ => vec![json!(consts::PUSH)],
        };
        path_values.truncate(3);
        path_values.push(json!("node_error_handler"));
        path_values.push(json!(false));
        let triggers = vec![consts::PUSH.to_string()];
        let mut metadata = Map::new();
        metadata.insert("langgraph_step".into(), json!(self.step));
        metadata.insert("langgraph_node".into(), json!(handler));
        metadata.insert("langgraph_triggers".into(), json!(triggers));
        metadata.insert("langgraph_path".into(), Value::Array(path_values));
        metadata.insert("langgraph_checkpoint_ns".into(), json!(ns));
        for (k, v) in &node.metadata {
            metadata.insert(k.clone(), v.clone());
        }
        Task {
            id,
            name: handler.to_string(),
            path: TaskPath::ErrorHandler { failed: Box::new(failed.path.clone()) },
            input: failed.input.clone(),
            triggers,
            ns,
            writes: Vec::new(),
            cache_key: None,
            hidden: false,
            metadata,
            tags: node.tags.clone(),
            cached: false,
            timeout: node.timeout,
        }
    }

    /// On resume, tasks that failed in a prior run and were routed to an error handler must not
    /// run again: mark them done and schedule their handler (`_resume_error_handlers_if_applicable`).
    fn resume_error_handlers(&mut self) {
        let pending = self.shared.pending_snapshot();
        if pending.is_empty() {
            return;
        }
        let statuses = read_task_statuses(&pending);
        for (tid, st) in &statuses {
            let (Some(err), Some(_)) = (&st.error, &st.error_source) else { continue };
            let Some(task) = self.tasks.get(tid).cloned() else { continue };
            let node = &self.p.nodes[&task.name];
            let Some(handler) = node.error_handler.clone().filter(|h| !node.is_error_handler && self.p.nodes.contains_key(h)) else { continue };
            if let Some(t) = self.tasks.get_mut(tid) {
                t.writes = vec![(consts::ERROR.to_string(), err.clone()), (consts::ERROR_SOURCE_NODE.to_string(), json!(task.name))];
            }
            let mut ht = self.prepare_handler_task(&task, &handler);
            if let Some(hs) = statuses.get(&ht.id) {
                if hs.finished() {
                    ht.writes = hs.output.clone();
                    ht.cached = true;
                }
            }
            self.handler_failures.insert(ht.id.clone(), NodeFailure { node: task.name.clone(), error: Arc::new(error_from_payload(err)) });
            self.tasks.insert(ht.id.clone(), ht);
        }
    }

    fn spawn_task(&self, set: &mut JoinSet<TaskOutcome>, task: &Task, snapshot: &Arc<ChannelMap>) {
        let node_error = self.handler_failures.get(&task.id).cloned();
        let p = self.p.clone();
        let shared = self.shared.clone();
        let task = task.clone();
        let snapshot = snapshot.clone();
        let step = self.step;
        let stop = self.stop;
        let cfg = self.cfg.clone();
        let ckpt_id = self.checkpoint.id.clone();
        set.spawn(async move {
            let task_id = task.id.clone();
            match AssertUnwindSafe(run_task(p, shared, task, snapshot, step, stop, cfg, ckpt_id, node_error)).catch_unwind().await {
                Ok(o) => o,
                Err(panic) => {
                    let msg = panic
                        .downcast_ref::<&str>()
                        .map(|s| (*s).to_string())
                        .or_else(|| panic.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "unknown panic".into());
                    TaskOutcome { task_id, resume_writes: Vec::new(), result: Err(NodeError::Failed(format!("node panicked: {msg}"))) }
                }
            }
        });
    }

    async fn execute(&mut self) -> Result<(), GraphError> {
        let todo: Vec<Task> = self.tasks.values().filter(|t| t.writes.is_empty()).cloned().collect();
        if todo.is_empty() {
            return Ok(());
        }
        let snapshot = Arc::new(clone_channels(&self.channels));
        let mut set: JoinSet<TaskOutcome> = JoinSet::new();
        for t in &todo {
            self.spawn_task(&mut set, t, &snapshot);
        }
        let deadline = self.p.step_timeout.map(|d| tokio::time::Instant::now() + d);
        let mut fatal: Option<GraphError> = None;
        let mut interrupts: Vec<Interrupt> = Vec::new();
        let mut interrupted = false;
        loop {
            let joined = match deadline {
                Some(dl) if fatal.is_none() => match tokio::time::timeout_at(dl, set.join_next()).await {
                    Ok(j) => j,
                    Err(_) => {
                        set.abort_all();
                        self.shared.abort_calls();
                        return Err(GraphError::Timeout);
                    }
                },
                _ => set.join_next().await,
            };
            let Some(joined) = joined else { break };
            let outcome = match joined {
                Ok(o) => o,
                Err(_) => continue, // cancelled
            };
            match self.commit(outcome).await {
                Ok(Committed::Interrupt(is)) => {
                    interrupted = true;
                    interrupts.extend(is);
                }
                Ok(Committed::Done) => {}
                Ok(Committed::Handler(ht)) => {
                    // siblings keep running; the handler joins the same superstep (unless the run
                    // already failed fatally and its tasks were aborted)
                    if fatal.is_none() {
                        self.spawn_task(&mut set, &ht, &snapshot);
                    }
                }
                Err(e) => {
                    if fatal.is_none() {
                        fatal = Some(e);
                        set.abort_all();
                        self.shared.abort_calls();
                    }
                }
            }
        }
        if let Some(e) = fatal {
            return Err(e);
        }
        if interrupted {
            self.interrupted_in_execute = true;
            self.interrupts = interrupts.clone();
            return Err(GraphError::Interrupted(interrupts));
        }
        Ok(())
    }

    /// Commit a finished task.
    async fn commit(&mut self, o: TaskOutcome) -> Result<Committed, GraphError> {
        let Some(task) = self.tasks.get(&o.task_id).cloned() else { return Ok(Committed::Done) };
        let path = task_path_str(&task.path);
        match o.result {
            Ok(mut writes) => {
                self.shared.prepare_writes(&mut writes);
                if writes.iter().all(|(c, _)| consts::is_control_write(c)) {
                    writes.push((consts::NO_WRITES.to_string(), Value::Null));
                }
                if let Some(t) = self.tasks.get_mut(&o.task_id) {
                    t.writes = writes.clone();
                }
                self.shared.put_writes(&task.id, &path, writes.clone()).await?;
                if let (Some(key), Some(cache)) = (&task.cache_key, &self.shared.cache) {
                    if !task.cached && !writes.iter().any(|(c, _)| c == consts::INTERRUPT || c == consts::ERROR) {
                        let cached: Vec<(String, Value)> = writes.iter().filter(|(c, _)| c != consts::RESUME).cloned().collect();
                        cache.set(&key.ns, &key.key, cached, key.ttl).await;
                    }
                }
                let t = self.tasks[&o.task_id].clone();
                self.emit_updates(&t, false);
                self.scan_messages(&t);
                self.emit_task_result(&t, None, &[]);
                Ok(Committed::Done)
            }
            Err(NodeError::Bubble(GraphBubbleUp::Interrupt(is))) => {
                if !is.is_empty() {
                    let mut ws = vec![(consts::INTERRUPT.to_string(), interrupts_json(&is))];
                    ws.extend(o.resume_writes);
                    self.shared.put_writes(&task.id, &path, ws).await?;
                    self.sink.emit(StreamMode::Updates, json!({ consts::INTERRUPT: interrupts_json(&is) }));
                }
                self.emit_task_result(&task, None, &is);
                Ok(Committed::Interrupt(is))
            }
            Err(NodeError::Bubble(GraphBubbleUp::ParentCommand(c))) => Err(GraphError::ParentCommand(c)),
            Err(e) => {
                let msg = e.to_string();
                let node = &self.p.nodes[&task.name];
                // route to the node-level error handler (never for handlers themselves; bubble-ups
                // were matched above and are never routed)
                let handler = if node.is_error_handler { None } else { node.error_handler.clone().filter(|h| self.p.nodes.contains_key(h)) };
                let payload = error_payload(&e);
                let mut ws = vec![(consts::ERROR.to_string(), payload.clone())];
                if handler.is_some() {
                    ws.push((consts::ERROR_SOURCE_NODE.to_string(), json!(task.name)));
                }
                ws.extend(o.resume_writes);
                self.shared.put_writes(&task.id, &path, ws).await?;
                if handler.is_some() {
                    // the error and its source node must be durable before the handler starts
                    self.shared.chain.join().await?;
                }
                self.emit_task_result(&task, Some(msg), &[]);
                if let Some(h) = handler {
                    if let Some(t) = self.tasks.get_mut(&task.id) {
                        t.writes = vec![(consts::ERROR.to_string(), payload), (consts::ERROR_SOURCE_NODE.to_string(), json!(task.name))];
                    }
                    let ht = self.prepare_handler_task(&task, &h);
                    self.handler_failures.insert(ht.id.clone(), NodeFailure { node: task.name.clone(), error: Arc::new(e) });
                    self.tasks.insert(ht.id.clone(), ht.clone());
                    self.emit_task_start(&ht);
                    return Ok(Committed::Handler(Box::new(ht)));
                }
                Err(GraphError::Node { node: task.name.clone(), task_id: task.id.clone(), source: Box::new(e) })
            }
        }
    }

    async fn after_tick(&mut self) -> Result<(), GraphError> {
        let mut tw: Vec<TaskWrites> = self.tasks.values().map(Into::into).collect();
        let nvf = next_version_fn(self.saver.clone());
        let updated = apply_writes(&mut self.checkpoint, &mut self.channels, &mut tw, &nvf, &self.p.trigger_to_nodes)?;
        let out_names = self.output_keys.names();
        if updated.iter().any(|c| out_names.contains(&c.as_str())) {
            self.sink.emit(StreamMode::Values, read_channels(&self.channels, &self.output_keys));
        }
        self.updated_channels = Some(updated);
        self.shared.pending.lock().clear();
        self.shared.exit_writes.lock().clear();
        self.shared.null_resume.set(None);
        self.is_replaying = false;
        self.shared.resuming.store(false, std::sync::atomic::Ordering::SeqCst);
        self.put_checkpoint(CheckpointSource::Loop).await?;
        if !self.interrupt_after.is_empty() && !should_interrupt(&self.checkpoint, &self.interrupt_after, self.tasks.values()).is_empty() {
            self.status = Status::InterruptAfter;
            self.prepare_and_emit();
            return Err(GraphError::Interrupted(Vec::new()));
        }
        Ok(())
    }

    async fn put_checkpoint(&mut self, source: CheckpointSource) -> Result<(), GraphError> {
        let mut extra = Map::new();
        scalar_metadata(&self.cfg.metadata, &mut extra);
        scalar_metadata(&self.cfg.configurable, &mut extra);
        if let Some(r) = &self.cfg.run_id {
            extra.insert("run_id".into(), json!(r));
        }
        let md = CheckpointMetadata { source: Some(source), step: self.step, parents: self.cfg.checkpoint_map.clone(), extra };
        // create_checkpoint
        let mut channel_values = BTreeMap::new();
        for (k, ch) in &self.channels {
            if self.checkpoint.channel_versions.contains_key(k) {
                if let Some(v) = ch.checkpoint() {
                    channel_values.insert(k.clone(), v);
                }
            }
        }
        let new_cp = crate::checkpoint::create_checkpoint(&self.checkpoint, &channel_values, self.step, self.updated_channels.as_ref());
        if let Some(saver) = self.saver.clone() {
            let null = Version::null();
            let new_versions: ChannelVersions =
                new_cp.channel_versions.iter().filter(|(k, v)| *v > self.prev_versions.get(*k).unwrap_or(&null)).map(|(k, v)| (k.clone(), v.clone())).collect();
            self.prev_versions = new_cp.channel_versions.clone();
            let cfg = self.shared.ckpt_cfg.lock().clone();
            let prev_cfg = self.saved_parent.as_ref().map(|id| CheckpointConfig { checkpoint_id: Some(id.clone()), ..cfg.clone() });
            match self.durability {
                Durability::Exit => self.exit_unsaved = Some((new_cp.clone(), md.clone(), new_versions)),
                mode => {
                    let addr = CheckpointConfig { thread_id: cfg.thread_id.clone(), checkpoint_ns: self.cfg.checkpoint_ns.clone(), checkpoint_id: self.saved_parent.clone() };
                    if mode == Durability::Async {
                        // saved in the background, in order with the task writes that reference it
                        let (saver, cp, md) = (saver.clone(), new_cp.clone(), md.clone());
                        self.shared.chain.push(async move { saver.put(&addr, &cp, &md, &new_versions).await.map(|_| ()).map_err(GraphError::from) });
                    } else {
                        saver.put(&addr, &new_cp, &md, &new_versions).await?;
                    }
                    self.parent_cfg = prev_cfg;
                    self.saved_parent = Some(new_cp.id.clone());
                }
            }
            let mut c = self.shared.ckpt_cfg.lock();
            c.checkpoint_id = Some(new_cp.id.clone());
        }
        *self.shared.checkpoint_id.lock() = new_cp.id.clone();
        self.checkpoint = new_cp;
        self.metadata = md;
        self.step += 1;
        Ok(())
    }
}

/// Answers the task already consumed (`RESUME` writes): they must be saved next to an interrupt or
/// an error so a human's answer is never lost.
fn take_resume_writes(ctx: &NodeCtx) -> Vec<(String, Value)> {
    std::mem::take(&mut *ctx.inner.writes.lock()).into_iter().filter(|(c, _)| c == consts::RESUME).collect()
}

/// Persisted form of a node error (`ERROR` write): message plus enough to rebuild its kind.
pub(crate) fn error_payload(e: &NodeError) -> Value {
    let mut m = Map::new();
    m.insert("message".into(), json!(e.to_string()));
    let kind = match e {
        NodeError::Transient(_) => "transient",
        NodeError::Validation(_) => "validation",
        NodeError::Timeout(_) => "timeout",
        NodeError::Cancelled => "cancelled",
        NodeError::Graph(_) => "graph",
        _ => "failed",
    };
    m.insert("kind".into(), json!(kind));
    if let NodeError::Timeout(t) = e {
        m.insert(
            "timeout".into(),
            json!({"node": t.node, "timeout": t.timeout, "run_timeout": t.run_timeout, "idle_timeout": t.idle_timeout, "elapsed": t.elapsed, "kind": t.kind.as_str()}),
        );
    }
    Value::Object(m)
}

/// Rebuild a node error from its persisted payload (resumed error handlers).
pub(crate) fn error_from_payload(v: &Value) -> NodeError {
    let msg = v.get("message").and_then(Value::as_str).map_or_else(|| v.to_string(), str::to_string);
    match v.get("kind").and_then(Value::as_str) {
        Some("transient") => NodeError::Transient(msg),
        Some("validation") => NodeError::Validation(msg),
        Some("cancelled") => NodeError::Cancelled,
        Some("timeout") => {
            let t = v.get("timeout");
            let f = |k: &str| t.and_then(|t| t.get(k)).and_then(Value::as_f64);
            let kind = if t.and_then(|t| t.get("kind")).and_then(Value::as_str) == Some("idle") { crate::error::TimeoutKind::Idle } else { crate::error::TimeoutKind::Run };
            match (t, f("timeout")) {
                (Some(t), Some(timeout)) => NodeError::Timeout(crate::error::NodeTimeoutError {
                    node: t.get("node").and_then(Value::as_str).unwrap_or_default().to_string(),
                    timeout,
                    run_timeout: f("run_timeout"),
                    idle_timeout: f("idle_timeout"),
                    elapsed: f("elapsed").unwrap_or(0.0),
                    kind,
                }),
                _ => NodeError::Failed(msg),
            }
        }
        _ => NodeError::Failed(msg),
    }
}

fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

#[allow(clippy::too_many_arguments)]
async fn run_task(
    p: Arc<PregelInner>,
    shared: Arc<RunShared>,
    task: Task,
    snapshot: Arc<ChannelMap>,
    step: i64,
    stop: i64,
    cfg: RunConfig,
    ckpt_id: String,
    node_error: Option<NodeFailure>,
) -> TaskOutcome {
    let node: &PregelNode = &p.nodes[&task.name];
    let retry = if node.retry_policy.is_empty() { &p.retry_policy } else { &node.retry_policy };
    let scratchpad = super::ctx::scratchpad_for(&shared, &task.id, &task.ns, stop);
    let mut tcfg = cfg.clone();
    tcfg.checkpoint_ns = task.ns.clone();
    tcfg.checkpoint_id = None;
    tcfg.checkpoint_map.insert(cfg.checkpoint_ns.clone(), ckpt_id.clone());
    let template = CtxInner {
        config: tcfg,
        task_id: task.id.clone(),
        node: task.name.clone(),
        step,
        ns: task.ns.clone(),
        path: task.path.clone(),
        scratchpad: scratchpad.clone(),
        shared: shared.clone(),
        snapshot: snapshot.clone(),
        writes: Mutex::new(Vec::new()),
        metadata: task.metadata.clone(),
        tags: task.tags.clone(),
        retrying: std::sync::atomic::AtomicBool::new(false),
        checkpoint_id: ckpt_id,
        attempt: 1,
        first_attempt_time: unix_now(),
        progress: None,
        node_error,
    };
    let timeout = task.timeout;
    let mut attempts = 0u32;
    let mut retrying = false;
    loop {
        let progress = match &timeout {
            Some(t) => Some(Progress::new(t.refresh_on, shared.parent_progress.clone())),
            None => shared.parent_progress.clone(),
        };
        let ctx = template.attempt_ctx(attempts + 1, progress.clone(), retrying);
        let call = scope_ctx(ctx.clone(), node.bound.call(task.input.clone(), ctx.clone()));
        let mut watchdog = false;
        let raw: Result<NodeOutput, NodeError> = match (&timeout, &progress) {
            (Some(pol), Some(pr)) => match run_timed(&task.name, pol, pr, call).await {
                Ok(r) => r,
                Err(t) => {
                    watchdog = true;
                    Err(NodeError::Timeout(t))
                }
            },
            _ => call.await,
        };
        let res = match raw {
            Ok(out) => compute_writes(node, &out, &task.input, &snapshot),
            Err(e) => Err(e),
        };
        let res = match res {
            Err(NodeError::Bubble(GraphBubbleUp::ParentCommand(cmd))) => {
                let g = cmd.graph.clone();
                let matches_here = g.as_deref().is_some_and(|g| g == task.ns || g == recast_checkpoint_ns(&task.ns) || g == task.name);
                if matches_here {
                    let mut c = (*cmd).clone();
                    c.graph = None;
                    compute_writes(node, &NodeOutput::Command(c), &task.input, &snapshot)
                } else if g.as_deref() == Some(Command::PARENT) {
                    let mut c = (*cmd).clone();
                    c.graph = Some(checkpoint_ns_for_parent_command(&task.ns));
                    Err(NodeError::Bubble(GraphBubbleUp::ParentCommand(Box::new(c))))
                } else {
                    Err(NodeError::Bubble(GraphBubbleUp::ParentCommand(cmd)))
                }
            }
            other => other,
        };
        // a timed-out attempt discards everything it wrote (including consumed answers)
        let resume_writes = |ctx: &NodeCtx| if watchdog { Vec::new() } else { take_resume_writes(ctx) };
        match res {
            Ok(writes) => {
                let mut all: Vec<(String, Value)> = std::mem::take(&mut *ctx.inner.writes.lock());
                all.extend(writes);
                return TaskOutcome { task_id: task.id.clone(), resume_writes: Vec::new(), result: Ok(all) };
            }
            Err(e @ NodeError::Bubble(_)) => {
                return TaskOutcome { task_id: task.id.clone(), resume_writes: resume_writes(&ctx), result: Err(e) };
            }
            Err(e) => {
                let Some(pol) = retry.iter().find(|pol| pol.matches(&e)) else {
                    return TaskOutcome { task_id: task.id.clone(), resume_writes: resume_writes(&ctx), result: Err(e) };
                };
                attempts += 1;
                if attempts >= pol.max_attempts {
                    return TaskOutcome { task_id: task.id.clone(), resume_writes: resume_writes(&ctx), result: Err(e) };
                }
                let mut secs = pol.interval(attempts);
                if pol.jitter {
                    secs += rand::random::<f64>();
                }
                tokio::time::sleep(Duration::from_secs_f64(secs)).await;
                retrying = true;
                scratchpad.interrupt_counter.store(0, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }
}
