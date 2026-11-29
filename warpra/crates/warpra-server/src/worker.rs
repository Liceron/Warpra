//! Workers (spec 7.1 / 7.3 / 12.4-12.7 / 13): the per-process [`Pool`] (claim loop with
//! `N_JOBS_PER_WORKER` slots, leases + heartbeats, local fast path, cancel signalling, SIGTERM drain)
//! and the [`execute`] function that drives one claimed run through `Pregel::stream`.
//!
//! The pool also runs the background maintenance of spec 13.5: startup recovery, the lease sweeper,
//! the cron scheduler, the event-log and stateless-thread janitors and (Postgres) the
//! `LISTEN nexura_lgs_runs / nexura_lgs_events / nexura_lgs_cancel` dispatcher. Each has a one-shot
//! entry point ([`sweep_leases`], [`purge_event_log`], [`sweep_stateless`],
//! [`crate::cron::Scheduler::tick_at`]) so tests do not wait for intervals.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use warpra::{Command, Durability, GraphError, GraphInput, Goto, Nodes, Resume, RunConfig, SendPacket, StreamOpts, Update};
use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use tokio::sync::{Notify, Semaphore};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::broker::{StreamBroker, ThreadEvent};
use crate::db::{BackendKind, RunRow};
use crate::events::{error_kind, EventMapper, ModeSet};
use crate::model::{CheckpointIn, CommandIn, GotoField, GotoIn, NodesIn, RunStatus};
use crate::queue::{CancelAction, Recovery, RunOutcome, RunStore};
use crate::registry::Access;
use crate::sse::SseEvent;
use crate::state::{AppInner, AppState};
use crate::threads::{build_graph, refresh_thread_cache, run_config};
use crate::wire::values_from_wire;

/// Why a running run must stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// A cancel request (spec 7.5): cooperative stop at the next superstep boundary.
    Cancel(CancelAction),
    /// The lease was lost (another replica may own the run now): abort without a final status.
    LeaseLost,
    /// SIGTERM drain deadline: abort without a final status, the run is requeued.
    Drain,
}

/// Stop signals of one running run.
#[derive(Debug, Default)]
pub struct RunControl {
    /// Cooperative cancellation passed to the engine (`StreamOpts.cancel`).
    pub coop: CancellationToken,
    /// Immediate abort (drop the engine stream).
    pub hard: CancellationToken,
    reason: Mutex<Option<Stop>>,
}

impl RunControl {
    /// Request a stop. Aborts win over cancels; `rollback` wins over `interrupt`.
    pub fn stop(&self, s: Stop) {
        {
            let mut r = self.reason.lock();
            let replace = matches!(
                (*r, s),
                (None, _) | (Some(Stop::Cancel(CancelAction::Interrupt)), Stop::Cancel(CancelAction::Rollback)) | (Some(Stop::Cancel(_)), Stop::LeaseLost | Stop::Drain)
            );
            if replace {
                *r = Some(s);
            }
        }
        match s {
            Stop::Cancel(_) => self.coop.cancel(),
            Stop::LeaseLost | Stop::Drain => {
                self.coop.cancel();
                self.hard.cancel();
            }
        }
    }
    /// The stop reason, if any.
    pub fn reason(&self) -> Option<Stop> {
        *self.reason.lock()
    }
}

/// Executes one claimed run to its terminal state.
#[async_trait]
pub trait RunExecutor: Send + Sync {
    /// Run to completion; `ctl` carries cancel requests, lease loss and the drain deadline.
    async fn execute(&self, run: RunRow, ctl: Arc<RunControl>);
}

/// The [`RunExecutor`] of an application: [`execute`] with its state.
#[derive(Clone)]
pub struct StateExecutor(pub AppState);

#[async_trait]
impl RunExecutor for StateExecutor {
    async fn execute(&self, run: RunRow, ctl: Arc<RunControl>) {
        execute(&self.0, run, ctl).await
    }
}

/// The per-process pool of run slots.
#[async_trait]
pub trait WorkerPool: Send + Sync {
    /// Startup recovery (spec 13.2), then start the claim loop (when `N_JOBS_PER_WORKER > 0`),
    /// heartbeats, sweepers and janitors; they stop when `shutdown` fires.
    async fn start(&self, state: AppState, shutdown: CancellationToken);
    /// Claim and run `run_id` locally when a slot is free (spec 12.5). True when it was claimed here.
    async fn try_run_local(&self, run_id: Uuid) -> bool;
    /// Free slots.
    fn free_slots(&self) -> usize;
    /// Stop claiming, wait up to `grace` for in-flight runs, then abort and requeue the rest (spec 13.4).
    async fn drain(&self, grace: Duration);
    /// New claimable work exists (local wake-up, plus `NOTIFY nexura_lgs_runs` on Postgres).
    async fn announce(&self);
    /// Deliver cancel requests of running runs to their workers (local token, or `NOTIFY
    /// nexura_lgs_cancel` on Postgres; heartbeats are the fallback, spec 12.7).
    async fn signal_cancel(&self, runs: &[RunRow]);
}

/// The worker pool of every backend.
pub struct Pool {
    worker_id: String,
    slots: usize,
    sem: Arc<Semaphore>,
    running: Mutex<HashMap<Uuid, Arc<RunControl>>>,
    wake: Notify,
    idle: Notify,
    accepting: AtomicBool,
    state: OnceLock<Weak<AppInner>>,
    store: Arc<dyn RunStore>,
    broker: Arc<dyn StreamBroker>,
    pg: Option<sqlx::PgPool>,
    me: Weak<Pool>,
}

impl Pool {
    /// A pool of `slots` concurrent runs identified by `worker_id` in leases.
    pub fn new(worker_id: String, slots: usize, store: Arc<dyn RunStore>, broker: Arc<dyn StreamBroker>, pg: Option<sqlx::PgPool>) -> Arc<Self> {
        Arc::new_cyclic(|me| Pool {
            worker_id,
            slots,
            sem: Arc::new(Semaphore::new(slots)),
            running: Mutex::new(HashMap::new()),
            wake: Notify::new(),
            idle: Notify::new(),
            accepting: AtomicBool::new(slots > 0),
            state: OnceLock::new(),
            store,
            broker,
            pg,
            me: me.clone(),
        })
    }

    fn app(&self) -> Option<AppState> {
        self.state.get().and_then(Weak::upgrade).map(AppState)
    }

    /// Runs executing in this process.
    pub fn running_ids(&self) -> Vec<Uuid> {
        self.running.lock().keys().copied().collect()
    }

    fn spawn_run(&self, row: RunRow, permit: tokio::sync::OwnedSemaphorePermit) {
        let Some(state) = self.app() else { return };
        let ctl = Arc::new(RunControl::default());
        if let Some(a) = row.cancel_action() {
            ctl.stop(Stop::Cancel(a));
        }
        self.running.lock().insert(row.run_id, ctl.clone());
        let me = self.me.clone();
        let exec = StateExecutor(state);
        tokio::spawn(async move {
            let run_id = row.run_id;
            exec.execute(row, ctl).await;
            drop(permit);
            if let Some(p) = me.upgrade() {
                let empty = {
                    let mut r = p.running.lock();
                    r.remove(&run_id);
                    r.is_empty()
                };
                p.wake.notify_one();
                if empty {
                    p.idle.notify_waiters();
                }
            }
        });
    }

    async fn claim_once(&self) {
        if !self.accepting.load(Ordering::SeqCst) {
            return;
        }
        // take the slots first so every claimed run has one (the local fast path competes for them)
        let mut permits = Vec::new();
        while let Ok(p) = self.sem.clone().try_acquire_owned() {
            permits.push(p);
        }
        if permits.is_empty() {
            return;
        }
        let lease = self.lease();
        match self.store.claim(&self.worker_id, permits.len(), lease).await {
            Ok(rows) => {
                for r in rows {
                    match permits.pop() {
                        Some(p) => self.spawn_run(r, p),
                        None => break,
                    }
                }
            }
            Err(e) => tracing::warn!(error = %e, "claiming runs failed"),
        }
    }

    fn lease(&self) -> Duration {
        Duration::from_secs(self.app().map(|s| s.settings.lease_seconds).unwrap_or(30).max(1))
    }

    async fn heartbeat_once(&self) {
        let ids = self.running_ids();
        if ids.is_empty() {
            return;
        }
        match self.store.heartbeat(&self.worker_id, &ids, self.lease()).await {
            Ok(owned) => {
                let owned_map: HashMap<Uuid, Option<CancelAction>> = owned.into_iter().collect();
                let running = self.running.lock().clone();
                for id in ids {
                    let Some(ctl) = running.get(&id) else { continue };
                    match owned_map.get(&id) {
                        Some(Some(a)) => ctl.stop(Stop::Cancel(*a)),
                        Some(None) => {}
                        None => ctl.stop(Stop::LeaseLost),
                    }
                }
            }
            Err(e) => tracing::warn!(error = %e, "lease heartbeat failed"),
        }
    }

    async fn listen_postgres(self: Arc<Self>, pool: sqlx::PgPool, shutdown: CancellationToken) {
        loop {
            if shutdown.is_cancelled() {
                return;
            }
            let mut l = match sqlx::postgres::PgListener::connect_with(&pool).await {
                Ok(l) => l,
                Err(e) => {
                    tracing::warn!(error = %e, "LISTEN connection failed; retrying");
                    tokio::select! { _ = shutdown.cancelled() => return, _ = tokio::time::sleep(Duration::from_secs(1)) => continue }
                }
            };
            if let Err(e) = l.listen_all(["nexura_lgs_runs", "nexura_lgs_events", "nexura_lgs_cancel"]).await {
                tracing::warn!(error = %e, "LISTEN failed; retrying");
                tokio::select! { _ = shutdown.cancelled() => return, _ = tokio::time::sleep(Duration::from_secs(1)) => continue }
            }
            loop {
                let n = tokio::select! {
                    _ = shutdown.cancelled() => return,
                    n = l.recv() => n,
                };
                let n = match n {
                    Ok(n) => n,
                    Err(e) => {
                        tracing::warn!(error = %e, "LISTEN connection lost; reconnecting");
                        break;
                    }
                };
                match n.channel() {
                    "nexura_lgs_runs" => self.wake.notify_one(),
                    "nexura_lgs_events" => {
                        if let Some(id) = n.payload().split(':').next().and_then(|s| Uuid::parse_str(s).ok()) {
                            self.broker.notify_logged(id);
                        }
                    }
                    "nexura_lgs_cancel" => {
                        if let Ok(id) = Uuid::parse_str(n.payload()) {
                            let ctl = self.running.lock().get(&id).cloned();
                            if let Some(ctl) = ctl {
                                if let Ok(Some(r)) = self.store.get_run_by_id(id).await {
                                    if let Some(a) = r.cancel_action() {
                                        ctl.stop(Stop::Cancel(a));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn every(shutdown: &CancellationToken, period: Duration, mut f: impl FnMut() -> futures::future::BoxFuture<'static, ()> + Send + 'static) -> tokio::task::JoinHandle<()> {
    let shutdown = shutdown.clone();
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = shutdown.cancelled() => return,
                _ = tokio::time::sleep(period) => {}
            }
            f().await;
        }
    })
}

#[async_trait]
impl WorkerPool for Pool {
    async fn start(&self, state: AppState, shutdown: CancellationToken) {
        let _ = self.state.set(Arc::downgrade(&state.0));
        // startup recovery (spec 13.2): Postgres only reclaims this replica's own runs
        let rec = match state.backend {
            BackendKind::Postgres => self.store.recover_running(Some(&self.worker_id), state.settings.max_attempts).await,
            _ => self.store.recover_running(None, state.settings.max_attempts).await,
        };
        match rec {
            Ok(r) => handle_recovery(&state, r).await,
            Err(e) => tracing::warn!(error = %e, "startup recovery failed"),
        }
        let me = self.me.upgrade().expect("pool alive while starting");
        if self.slots > 0 {
            let p = me.clone();
            let sd = shutdown.clone();
            let poll = Duration::from_millis(state.settings.poll_interval_ms.max(10));
            tokio::spawn(async move {
                loop {
                    p.claim_once().await;
                    tokio::select! {
                        _ = sd.cancelled() => return,
                        _ = p.wake.notified() => {}
                        _ = tokio::time::sleep(poll) => {}
                    }
                }
            });
            let p = me.clone();
            every(&shutdown, Duration::from_secs(state.settings.heartbeat_seconds.max(1)), move || {
                let p = p.clone();
                Box::pin(async move { p.heartbeat_once().await })
            });
        }
        let st = Arc::downgrade(&state.0);
        every(&shutdown, Duration::from_secs(10), move || {
            let st = st.clone();
            Box::pin(async move {
                if let Some(s) = st.upgrade().map(AppState) {
                    sweep_leases(&s).await;
                    sweep_stateless(&s).await;
                    if let Some(b) = &s.broker {
                        b.sweep();
                    }
                }
            })
        });
        let st = Arc::downgrade(&state.0);
        every(&shutdown, Duration::from_secs(60), move || {
            let st = st.clone();
            Box::pin(async move {
                if let Some(s) = st.upgrade().map(AppState) {
                    purge_event_log(&s).await;
                }
            })
        });
        let st = Arc::downgrade(&state.0);
        every(&shutdown, Duration::from_secs(state.settings.cron_interval_seconds.max(1)), move || {
            let st = st.clone();
            Box::pin(async move {
                if let Some(s) = st.upgrade().map(AppState) {
                    if let Err(e) = crate::cron::Scheduler::new(s).tick_at(crate::util::now()).await {
                        tracing::warn!(error = %e, "cron tick failed");
                    }
                }
            })
        });
        if let Some(pool) = self.pg.clone() {
            tokio::spawn(me.clone().listen_postgres(pool, shutdown.clone()));
        }
    }

    async fn try_run_local(&self, run_id: Uuid) -> bool {
        if !self.accepting.load(Ordering::SeqCst) {
            return false;
        }
        let Ok(permit) = self.sem.clone().try_acquire_owned() else { return false };
        match self.store.claim_specific(run_id, &self.worker_id, self.lease()).await {
            Ok(Some(row)) => {
                self.spawn_run(row, permit);
                true
            }
            Ok(None) => false,
            Err(e) => {
                tracing::warn!(error = %e, "local claim failed");
                false
            }
        }
    }

    fn free_slots(&self) -> usize {
        if self.accepting.load(Ordering::SeqCst) {
            self.sem.available_permits()
        } else {
            0
        }
    }

    async fn drain(&self, grace: Duration) {
        self.accepting.store(false, Ordering::SeqCst);
        let deadline = tokio::time::Instant::now() + grace;
        while !self.running.lock().is_empty() && tokio::time::Instant::now() < deadline {
            let _ = tokio::time::timeout(Duration::from_millis(50), self.idle.notified()).await;
        }
        let left: Vec<Arc<RunControl>> = self.running.lock().values().cloned().collect();
        if left.is_empty() {
            return;
        }
        for c in &left {
            c.stop(Stop::Drain);
        }
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !self.running.lock().is_empty() && tokio::time::Instant::now() < deadline {
            let _ = tokio::time::timeout(Duration::from_millis(50), self.idle.notified()).await;
        }
        match self.store.requeue_worker(&self.worker_id, true).await {
            Ok(rows) => tracing::info!(runs = rows.len(), "requeued unfinished runs for another replica"),
            Err(e) => tracing::warn!(error = %e, "requeue on shutdown failed; runs recover through lease expiry"),
        }
    }

    async fn announce(&self) {
        self.wake.notify_one();
        if let Some(pool) = &self.pg {
            let _ = sqlx::query("SELECT pg_notify('nexura_lgs_runs', '')").execute(pool).await;
        }
    }

    async fn signal_cancel(&self, runs: &[RunRow]) {
        for r in runs.iter().filter(|r| r.status == RunStatus::Running) {
            let Some(a) = r.cancel_action() else { continue };
            let ctl = self.running.lock().get(&r.run_id).cloned();
            match ctl {
                Some(c) => c.stop(Stop::Cancel(a)),
                None => {
                    if let Some(pool) = &self.pg {
                        let _ = sqlx::query("SELECT pg_notify('nexura_lgs_cancel', $1)").bind(r.run_id.to_string()).execute(pool).await;
                    }
                }
            }
        }
        self.wake.notify_one();
    }
}

// ------------------------------------------------------------------------------------------------
// Maintenance (spec 13.2 / 13.5)
// ------------------------------------------------------------------------------------------------

/// Publish terminal events / webhooks of runs finalised by a recovery pass.
async fn handle_recovery(state: &AppState, r: Recovery) {
    for row in r.failed.iter().chain(r.cancelled.iter()) {
        if let Some(b) = &state.broker {
            let ev = crate::broker::terminal_from_row(row);
            let _ = b.publish(row.run_id, ev).await;
            b.publish_thread(row.thread_id, ThreadEvent::RunDone { run_id: row.run_id, status: row.status.as_str().into() });
        }
        if row.status.is_terminal() {
            crate::runs::send_webhook(state, row);
        }
    }
    if !r.requeued.is_empty() {
        if let Some(p) = &state.worker_pool {
            p.announce().await;
        }
    }
}

/// One lease-sweeper pass (spec 13.2): expired leases go back to `pending` or fail.
pub async fn sweep_leases(state: &AppState) {
    let Some(store) = &state.run_store else { return };
    match store.requeue_expired(state.settings.max_attempts).await {
        Ok(r) => handle_recovery(state, r).await,
        Err(e) => tracing::warn!(error = %e, "lease sweep failed"),
    }
}

/// One event-log janitor pass (spec 7.11): drop logs of runs terminal for longer than the retention.
pub async fn purge_event_log(state: &AppState) {
    let Some(store) = &state.run_store else { return };
    let before = crate::util::now() - chrono::Duration::seconds(state.settings.event_retention_seconds as i64);
    if let Err(e) = store.purge_events(before).await {
        tracing::warn!(error = %e, "event-log janitor failed");
    }
}

/// One stateless-thread janitor pass (spec 7.7): delete temporary threads whose runs ended more than
/// the grace period ago.
pub async fn sweep_stateless(state: &AppState) {
    let Some(store) = &state.run_store else { return };
    let before = crate::util::now() - chrono::Duration::seconds(state.settings.stateless_grace_seconds as i64);
    match store.stale_temporary_threads(before).await {
        Ok(ids) => {
            for id in ids {
                if let Err(e) = crate::api::threads::delete_thread_fully(state, id).await {
                    tracing::warn!(thread_id = %id, error = %e, "could not delete a temporary thread");
                }
            }
        }
        Err(e) => tracing::warn!(error = %e, "stateless janitor failed"),
    }
}

// ------------------------------------------------------------------------------------------------
// Execution (spec 7.1)
// ------------------------------------------------------------------------------------------------

fn obj(v: Option<&Value>) -> Map<String, Value> {
    v.and_then(Value::as_object).cloned().unwrap_or_default()
}

fn nodes_of(n: Option<&Value>) -> Option<Nodes> {
    let n: NodesIn = serde_json::from_value(n?.clone()).ok()?;
    Some(match n {
        NodesIn::All(s) if s == "*" => Nodes::All,
        NodesIn::All(s) => Nodes::List(vec![s]),
        NodesIn::List(l) => Nodes::List(l),
    })
}

/// `Durability` of a stored run (`durability`, else the deprecated `checkpoint_during`).
pub fn durability_of(kwargs: &Value) -> Durability {
    match kwargs.get("durability").and_then(Value::as_str) {
        Some("sync") => Durability::Sync,
        Some("exit") => Durability::Exit,
        Some(_) => Durability::Async,
        None => match kwargs.get("checkpoint_during").and_then(Value::as_bool) {
            Some(false) => Durability::Sync,
            _ => Durability::Async,
        },
    }
}

/// Engine command of a request command (spec 3.10). `interrupt_ids` = pending interrupt ids of the
/// thread (a resume map whose keys are all known ids resumes by id).
pub fn engine_command(c: &CommandIn, interrupt_ids: &[String], convert: &dyn Fn(&Value) -> Result<Value, crate::error::ApiError>) -> Result<Command, crate::error::ApiError> {
    let mut cmd = Command::new();
    if let Some(r) = &c.resume {
        cmd.resume = Some(match r.as_object() {
            Some(o) if !o.is_empty() && o.keys().all(|k| interrupt_ids.contains(k)) => Resume::ByInterruptId(o.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
            _ => Resume::Value(r.clone()),
        });
    }
    if let Some(u) = &c.update {
        cmd.update = Some(match u {
            Value::Object(_) => Update::from(convert(u)?),
            Value::Array(pairs) => {
                let mut out = Vec::new();
                for p in pairs {
                    match p.as_array().map(|a| a.as_slice()) {
                        Some([Value::String(k), v]) => {
                            let mut m = Map::new();
                            m.insert(k.clone(), v.clone());
                            let conv = convert(&Value::Object(m))?;
                            out.push((k.clone(), conv.get(k).cloned().unwrap_or(Value::Null)));
                        }
                        _ => return Err(crate::error::ApiError::invalid_field("command.update", "update pairs must be [key, value] lists")),
                    }
                }
                Update::Pairs(out)
            }
            other => Update::from(other.clone()),
        });
    }
    let gotos: Vec<GotoIn> = match &c.goto {
        None => Vec::new(),
        Some(GotoField::Many(v)) => v.clone(),
        Some(GotoField::One(g)) => vec![g.clone()],
    };
    for g in gotos {
        cmd.goto.push(match g {
            GotoIn::Node(n) => Goto::Node(n),
            GotoIn::Send(s) => Goto::Send(SendPacket::new(s.node, s.input)),
        });
    }
    Ok(cmd)
}

/// Merge the assistant's and the run's config into the engine `RunConfig` (spec 7.1 step 2 / 7.2).
fn build_run_config(row: &RunRow, assistant: &crate::db::AssistantRow, graph_id: &str, default_limit: Option<u32>) -> RunConfig {
    let k = &row.kwargs;
    let run_cfg = obj(k.get("config"));
    let a_cfg = obj(Some(&assistant.config));
    let mut cfg = RunConfig::thread(row.thread_id.to_string());
    cfg.run_id = Some(row.run_id.to_string());
    cfg.recursion_limit = run_cfg
        .get("recursion_limit")
        .and_then(Value::as_u64)
        .or_else(|| a_cfg.get("recursion_limit").and_then(Value::as_u64))
        .map(|n| n as u32)
        .or(default_limit)
        .unwrap_or(RunConfig::DEFAULT_RECURSION_LIMIT);
    let mut tags: Vec<String> = Vec::new();
    for t in a_cfg.get("tags").and_then(Value::as_array).into_iter().flatten().chain(run_cfg.get("tags").and_then(Value::as_array).into_iter().flatten()) {
        if let Some(s) = t.as_str() {
            if !tags.iter().any(|x| x == s) {
                tags.push(s.to_string());
            }
        }
    }
    cfg.tags = tags;
    let user_id = obj(run_cfg.get("configurable")).get("user_id").cloned().unwrap_or(Value::Null);
    let mut configurable = obj(a_cfg.get("configurable"));
    for (key, v) in obj(run_cfg.get("configurable")) {
        configurable.insert(key, v);
    }
    let server: [(&str, Value); 5] = [
        ("run_id", json!(row.run_id.to_string())),
        ("thread_id", json!(row.thread_id.to_string())),
        ("assistant_id", json!(row.assistant_id.to_string())),
        ("graph_id", json!(graph_id)),
        ("user_id", user_id.clone()),
    ];
    for (key, v) in server.iter() {
        configurable.insert(key.to_string(), v.clone());
    }
    configurable.insert("checkpoint_id".into(), k.get("checkpoint_id").cloned().unwrap_or(Value::Null));
    cfg.configurable = configurable;
    let mut md = assistant.metadata.clone();
    for (key, v) in obj(run_cfg.get("metadata")).into_iter().chain(obj(Some(&row.metadata))) {
        md.insert(key, v);
    }
    for (key, v) in server.iter() {
        md.insert(key.to_string(), v.clone());
    }
    md.entry("created_by").or_insert(json!("system"));
    md.insert("assistant_version".into(), json!(assistant.version));
    cfg.metadata = md;
    let mut ctx = obj(Some(&assistant.context));
    for (key, v) in obj(k.get("context")) {
        ctx.insert(key, v);
    }
    if !ctx.is_empty() {
        cfg = cfg.with_context(Value::Object(ctx));
    }
    if k.get("strict_resume").and_then(Value::as_bool) == Some(true) {
        cfg = cfg.with_strict_resume(true);
    }
    cfg
}

async fn fail_without_graph(state: &AppState, row: &RunRow, worker: &str, error: Value) {
    let Some(store) = &state.run_store else { return };
    let Some(b) = &state.broker else { return };
    let first = row.next_seq.max(store.max_seq(row.run_id).await.unwrap_or(0) + 1);
    b.open_run(row.run_id, row.thread_id, first, row.kwargs.get("stream_resumable").and_then(Value::as_bool).unwrap_or(false));
    let _ = b.publish(row.run_id, SseEvent::new("metadata", json!({"run_id": row.run_id, "attempt": row.attempt}))).await;
    let last = b.last_seq(row.run_id).await.unwrap_or(0);
    match store.finish(row.run_id, worker, RunOutcome::Failed { status: RunStatus::Error, error: error.clone() }, last + 2).await {
        Ok(Some(done)) => {
            let _ = b.publish(row.run_id, SseEvent::new("error", error)).await;
            b.close_run(row.run_id, false);
            b.publish_thread(row.thread_id, ThreadEvent::RunDone { run_id: row.run_id, status: done.status.as_str().into() });
            crate::runs::send_webhook(state, &done);
            crate::runs::after_terminal(state, &done);
        }
        _ => {
            b.close_run(row.run_id, true);
        }
    }
}

enum Ended {
    Done(Result<(), GraphError>),
    Hard,
    Timeout,
    CoopExpired,
}

/// Drive one claimed run to its terminal state (spec 7.1 / 7.3).
pub async fn execute(state: &AppState, row: RunRow, ctl: Arc<RunControl>) {
    let worker = state.settings.replica_id.clone();
    let (Some(store), Some(broker)) = (state.run_store.clone(), state.broker.clone()) else { return };
    if state.meta.get_thread(row.thread_id).await.ok().flatten().is_none() {
        return;
    }
    let assistant = match state.meta.get_assistant(row.assistant_id).await {
        Ok(Some(a)) => a,
        Ok(None) => {
            fail_without_graph(state, &row, &worker, json!({"error": "AssistantNotFound", "message": format!("assistant {} not found", row.assistant_id)})).await;
            return;
        }
        Err(e) => {
            tracing::warn!(run_id = %row.run_id, error = %e, "cannot load the assistant; the run will be retried after its lease expires");
            return;
        }
    };
    let k = row.kwargs.clone();
    let user_id = k.pointer("/config/configurable/user_id").and_then(Value::as_str).map(String::from);
    let run_configurable = obj(k.pointer("/config/configurable"));
    let g = match build_graph(state, &assistant.graph_id, Some(&assistant), Access::CreateRun, user_id, run_configurable).await {
        Ok(g) => g,
        Err(e) => {
            let ty = if e.code == "graph_not_found" { "GraphNotFound" } else { "GraphBuildError" };
            fail_without_graph(state, &row, &worker, json!({"error": ty, "message": e.detail})).await;
            return;
        }
    };
    let mut cfg = build_run_config(&row, &assistant, &assistant.graph_id, g.spec.recursion_limit);
    let thread_cfg = RunConfig::thread(row.thread_id.to_string());
    // re-execution (lost worker, drained replica): continue from the run's own last checkpoint
    // (spec 13.2); a first execution has none
    let resume_own = {
        let mut f = Map::new();
        f.insert("run_id".into(), json!(row.run_id.to_string()));
        let q = warpra::ListQuery { thread_id: Some(row.thread_id.to_string()), checkpoint_ns: Some(String::new()), checkpoint_id: None };
        state.saver.list(&q, Some(&f), None, Some(1)).await.map(|v| !v.is_empty()).unwrap_or(false)
    };
    if !resume_own {
        let ck: Option<CheckpointIn> = k.get("checkpoint").filter(|v| !v.is_null()).and_then(|v| serde_json::from_value(v.clone()).ok());
        let ck = ck.or_else(|| k.get("checkpoint_id").and_then(Value::as_str).map(|c| CheckpointIn { checkpoint_id: Some(c.to_string()), ..Default::default() }));
        if let Some(ck) = ck {
            let addr = run_config(row.thread_id, Some(&ck));
            cfg.checkpoint_ns = addr.checkpoint_ns;
            cfg.checkpoint_id = addr.checkpoint_id;
            cfg.checkpoint_map = addr.checkpoint_map;
        }
    }
    let convert = |v: &Value| values_from_wire(v, &g.spec.message_keys, g.spec.wire, "input");
    // `__pregel_resuming` forwarded by a RemoteGraph parent: like the Python engine, the input is ignored
    // when the thread already has a checkpoint to continue from
    let resuming = k.get("resuming").and_then(Value::as_bool).unwrap_or(false) && {
        let q = warpra::ListQuery { thread_id: Some(row.thread_id.to_string()), checkpoint_ns: Some(String::new()), checkpoint_id: None };
        state.saver.list(&q, None, None, Some(1)).await.map(|v| !v.is_empty()).unwrap_or(false)
    };
    let input = if resume_own {
        Ok(GraphInput::Resume)
    } else if resuming {
        // a forwarded resume map names the parent graph's interrupts: apply the entries that name this
        // thread's pending interrupts; with none the run just continues (the interrupt fires again)
        let map = k.get("resume_map").and_then(Value::as_object).cloned().unwrap_or_default();
        let pending: Vec<String> = if map.is_empty() {
            Vec::new()
        } else {
            match g.graph.get_state(&thread_cfg, false).await {
                Ok(s) => s.interrupts.iter().map(|i| i.id.clone()).chain(s.tasks.iter().flat_map(|t| t.interrupts.iter().map(|i| i.id.clone()))).collect(),
                Err(_) => Vec::new(),
            }
        };
        let by_id: std::collections::BTreeMap<String, Value> = map.into_iter().filter(|(id, _)| pending.contains(id)).collect();
        if by_id.is_empty() {
            Ok(GraphInput::Resume)
        } else {
            let mut cmd = Command::new();
            cmd.resume = Some(Resume::ByInterruptId(by_id));
            Ok(GraphInput::Command(cmd))
        }
    } else if let Some(c) = k.get("command").filter(|v| !v.is_null()) {
        match serde_json::from_value::<CommandIn>(c.clone()) {
            Ok(c) => {
                let ids: Vec<String> = match g.graph.get_state(&thread_cfg, false).await {
                    Ok(s) => s.interrupts.iter().map(|i| i.id.clone()).chain(s.tasks.iter().flat_map(|t| t.interrupts.iter().map(|i| i.id.clone()))).collect(),
                    Err(_) => Vec::new(),
                };
                engine_command(&c, &ids, &convert).map(GraphInput::Command)
            }
            Err(e) => Err(crate::error::ApiError::invalid_field("command", e.to_string())),
        }
    } else if let Some(i) = k.get("input").filter(|v| !v.is_null()) {
        convert(i).map(GraphInput::Value)
    } else {
        Ok(GraphInput::Resume)
    };
    let input = match input {
        Ok(i) => i,
        Err(e) => {
            fail_without_graph(state, &row, &worker, json!({"error": "ValidationError", "message": e.detail})).await;
            return;
        }
    };
    let modes_in: Vec<String> = k.get("stream_mode").and_then(Value::as_array).map(|a| a.iter().filter_map(|m| m.as_str().map(String::from)).collect()).unwrap_or_else(|| vec!["values".into()]);
    let modes = ModeSet::parse(&modes_in).unwrap_or_default();
    let subgraphs = k.get("stream_subgraphs").and_then(Value::as_bool).unwrap_or(false);
    let resumable = k.get("stream_resumable").and_then(Value::as_bool).unwrap_or(false);
    let state_updates = broker.has_thread_subscribers(row.thread_id);
    let engine_modes = modes.engine_modes(state_updates);
    let opts = StreamOpts {
        subgraphs,
        interrupt_before: nodes_of(k.get("interrupt_before")),
        interrupt_after: nodes_of(k.get("interrupt_after")),
        durability: durability_of(&k),
        output_keys: None,
        cancel: Some(ctl.coop.clone()),
    };
    let first = row.next_seq.max(store.max_seq(row.run_id).await.unwrap_or(0) + 1);
    broker.open_run(row.run_id, row.thread_id, first, resumable);
    let _ = broker.publish(row.run_id, SseEvent::new("metadata", json!({"run_id": row.run_id, "attempt": row.attempt}))).await;
    broker.publish_thread(row.thread_id, ThreadEvent::RunStart { run_id: row.run_id, assistant_id: row.assistant_id, created_at: crate::util::fmt_ts(&row.created_at) });
    let mut mapper = EventMapper::new(modes, subgraphs, g.spec.message_keys.clone(), g.spec.wire, row.run_id.to_string());
    let mut stream = g.graph.stream(input, cfg, &engine_modes, opts);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(state.settings.bg_job_timeout_secs.max(1));
    let mut coop_deadline: Option<tokio::time::Instant> = None;
    let ended = loop {
        if coop_deadline.is_none() && ctl.coop.is_cancelled() {
            coop_deadline = Some(tokio::time::Instant::now() + Duration::from_secs(10));
        }
        let coop_wait = async {
            match coop_deadline {
                Some(d) => tokio::time::sleep_until(d).await,
                None => ctl.coop.cancelled().await,
            }
        };
        tokio::select! {
            biased;
            _ = ctl.hard.cancelled() => break Ended::Hard,
            _ = tokio::time::sleep_until(deadline) => break Ended::Timeout,
            _ = coop_wait => {
                if coop_deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
                    break Ended::CoopExpired;
                }
            }
            ev = stream.next() => match ev {
                Some(Ok(ev)) => {
                    let root_cp = matches!(&ev, warpra::StreamEvent::Checkpoints { ns, .. } if ns.is_empty());
                    for sse in mapper.map(&ev) {
                        let _ = broker.publish(row.run_id, sse).await;
                    }
                    if root_cp {
                        if let Some(p) = mapper.root_checkpoints.pop() {
                            publish_state_update(broker.as_ref(), row.thread_id, &p);
                        }
                    }
                }
                Some(Err(e)) => break Ended::Done(Err(e)),
                None => break Ended::Done(Ok(())),
            }
        }
    };
    drop(stream);
    for sse in mapper.flush() {
        let _ = broker.publish(row.run_id, sse).await;
    }
    let stop = ctl.reason();
    if matches!(ended, Ended::Hard) || matches!(stop, Some(Stop::LeaseLost | Stop::Drain)) {
        broker.close_run(row.run_id, true);
        return;
    }
    let cancel_action = match stop {
        Some(Stop::Cancel(a)) => Some(a),
        _ => None,
    };
    let cancelled = matches!(ended, Ended::CoopExpired | Ended::Done(Err(GraphError::Cancelled)));
    if cancel_action == Some(CancelAction::Rollback) {
        let _ = broker.publish(row.run_id, SseEvent::error("RunCancelled", format!("run cancelled: {}", reason_of(state, &row).await))).await;
        if let Err(e) = state.saver.delete_for_runs(&[row.run_id.to_string()]).await {
            tracing::warn!(run_id = %row.run_id, error = %e, "rollback could not delete the run's checkpoints");
        }
        let owned = store.delete_owned(row.run_id, &worker).await.unwrap_or(false);
        broker.close_run(row.run_id, !owned);
        if owned {
            let _ = refresh_thread_cache(state, row.thread_id, &g, false).await;
            broker.publish_thread(row.thread_id, ThreadEvent::RunDone { run_id: row.run_id, status: "rolled_back".into() });
        }
        return;
    }
    let snapshot = g.graph.get_state(&thread_cfg, false).await.ok();
    let output = mapper.last_values.clone().or_else(|| {
        snapshot.as_ref().map(|s| {
            let mut v = crate::wire::values_to_wire(&s.values, &g.spec.message_keys, g.spec.wire);
            if !s.interrupts.is_empty() {
                if let Some(o) = v.as_object_mut() {
                    o.insert("__interrupt__".into(), json!(s.interrupts.iter().map(|i| json!({"value": i.value, "id": i.id})).collect::<Vec<_>>()));
                }
            }
            v
        })
    });
    let output = output.unwrap_or(Value::Null);
    let mut terminal_extra: Option<SseEvent> = None;
    let outcome = match &ended {
        Ended::Timeout => RunOutcome::Failed {
            status: RunStatus::Timeout,
            error: json!({"error": "TimeoutError", "message": format!("the run exceeded WARPRA_BG_JOB_TIMEOUT_SECS ({} s)", state.settings.bg_job_timeout_secs)}),
        },
        _ if cancelled || (cancel_action.is_some() && !matches!(ended, Ended::Done(Ok(())))) => RunOutcome::Cancelled(output.clone()),
        Ended::Done(Err(GraphError::ParentCommand(cmd))) => {
            terminal_extra = Some(SseEvent::new("command", command_json(cmd)));
            RunOutcome::Success(output.clone())
        }
        Ended::Done(Err(e)) => {
            let (ty, msg) = error_kind(e);
            RunOutcome::Failed { status: RunStatus::Error, error: json!({"error": ty, "message": msg}) }
        }
        _ => {
            if snapshot.as_ref().is_some_and(|s| !s.next.is_empty()) {
                RunOutcome::Interrupted(output.clone())
            } else {
                RunOutcome::Success(output.clone())
            }
        }
    };
    let success = matches!(outcome, RunOutcome::Success(_));
    if let Err(e) = refresh_thread_cache(state, row.thread_id, &g, success).await {
        tracing::warn!(run_id = %row.run_id, error = %e, "could not refresh the thread cache");
    }
    if let Some(ev) = terminal_extra {
        let _ = broker.publish(row.run_id, ev).await;
    }
    let terminal = match &outcome {
        RunOutcome::Success(_) | RunOutcome::Interrupted(_) => SseEvent::end(),
        RunOutcome::Failed { error, .. } => SseEvent::new("error", error.clone()),
        RunOutcome::Cancelled(_) => SseEvent::error("RunCancelled", format!("run cancelled: {}", reason_of(state, &row).await)),
    };
    // the terminal event takes the next seq after the run row is final
    let last = broker.last_seq(row.run_id).await.unwrap_or(0);
    let done = match store.finish(row.run_id, &worker, outcome, last + 2).await {
        Ok(Some(d)) => d,
        Ok(None) => {
            broker.close_run(row.run_id, true);
            return;
        }
        Err(e) => {
            tracing::warn!(run_id = %row.run_id, error = %e, "could not record the run outcome; it will be recovered after its lease expires");
            broker.close_run(row.run_id, true);
            return;
        }
    };
    let _ = broker.publish(row.run_id, terminal).await;
    broker.close_run(row.run_id, false);
    broker.publish_thread(row.thread_id, ThreadEvent::RunDone { run_id: row.run_id, status: done.status.as_str().into() });
    crate::runs::send_webhook(state, &done);
    crate::runs::after_terminal(state, &done);
}

async fn reason_of(state: &AppState, row: &RunRow) -> String {
    match &state.run_store {
        Some(s) => s.get_run_by_id(row.run_id).await.ok().flatten().and_then(|r| r.cancel_reason).unwrap_or_else(|| "user".into()),
        None => "user".into(),
    }
}

fn command_json(c: &Command) -> Value {
    let update = match &c.update {
        None => Value::Null,
        Some(Update::Map(m)) => Value::Object(m.clone()),
        Some(Update::Pairs(p)) => Value::Array(p.iter().map(|(k, v)| json!([k, v])).collect()),
        Some(Update::Root(v)) => v.clone(),
    };
    let resume = match &c.resume {
        None => Value::Null,
        Some(Resume::Value(v)) => v.clone(),
        Some(Resume::ByInterruptId(m)) => Value::Object(m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
    };
    let goto: Vec<Value> = c
        .goto
        .iter()
        .map(|g| match g {
            Goto::Node(n) => json!(n),
            Goto::Send(s) => json!({"node": s.node, "input": s.arg}),
        })
        .collect();
    json!({"graph": Command::PARENT, "update": update, "goto": goto, "resume": resume})
}

fn publish_state_update(broker: &dyn StreamBroker, thread_id: Uuid, payload: &Value) {
    let c = payload.pointer("/config/configurable").cloned().unwrap_or(Value::Null);
    let checkpoint = crate::model::CheckpointAddr {
        thread_id: c.get("thread_id").and_then(Value::as_str).unwrap_or_default().to_string(),
        checkpoint_ns: c.get("checkpoint_ns").and_then(Value::as_str).unwrap_or_default().to_string(),
        checkpoint_id: c.get("checkpoint_id").and_then(Value::as_str).map(String::from),
        checkpoint_map: Some(Map::new()),
    };
    let next = payload.get("next").and_then(Value::as_array).map(|a| a.iter().filter_map(|n| n.as_str().map(String::from)).collect()).unwrap_or_default();
    broker.publish_thread(thread_id, ThreadEvent::StateUpdate { checkpoint, values: payload.get("values").cloned().unwrap_or(Value::Null), next });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_priorities() {
        let c = RunControl::default();
        c.stop(Stop::Cancel(CancelAction::Interrupt));
        assert!(c.coop.is_cancelled() && !c.hard.is_cancelled());
        c.stop(Stop::Cancel(CancelAction::Rollback));
        assert_eq!(c.reason(), Some(Stop::Cancel(CancelAction::Rollback)));
        c.stop(Stop::Cancel(CancelAction::Interrupt));
        assert_eq!(c.reason(), Some(Stop::Cancel(CancelAction::Rollback)));
        c.stop(Stop::Drain);
        assert!(c.hard.is_cancelled());
        assert_eq!(c.reason(), Some(Stop::Drain));
    }

    #[test]
    fn commands_and_durability() {
        let id = |v: &Value| Ok(v.clone());
        let c: CommandIn = serde_json::from_value(json!({"resume": {"abc": 1}, "goto": ["a", {"node": "b", "input": 2}], "update": [["x", 1]]})).unwrap();
        let cmd = engine_command(&c, &["abc".into()], &id).unwrap();
        assert!(matches!(cmd.resume, Some(Resume::ByInterruptId(ref m)) if m["abc"] == 1));
        assert_eq!(cmd.goto.len(), 2);
        assert!(matches!(cmd.update, Some(Update::Pairs(ref p)) if p[0].0 == "x"));
        let cmd = engine_command(&c, &[], &id).unwrap();
        assert!(matches!(cmd.resume, Some(Resume::Value(_))));
        assert_eq!(durability_of(&json!({"durability": "exit"})), Durability::Exit);
        assert_eq!(durability_of(&json!({"checkpoint_during": false})), Durability::Sync);
        assert_eq!(durability_of(&json!({})), Durability::Async);
        let pc = command_json(&Command::new().update(json!({"a": 1})).goto("n"));
        assert_eq!(pc, json!({"graph": "__parent__", "update": {"a": 1}, "goto": ["n"], "resume": null}));
    }
}
