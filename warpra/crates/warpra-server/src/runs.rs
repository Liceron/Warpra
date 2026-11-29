//! Run service layer shared by the run, cron and thread routes: `RunCreate` validation and storage
//! (spec 6.2 / 7.1 / 7.2 / 7.4), cancellation (7.5), waiting for terminal runs (7.9), cron fires
//! (9.3), webhooks (7.12), the [`ServerHooks`] used by thread / assistant deletion, and
//! [`default_components`], the [`crate::RunComponentsFactory`] the server uses by default.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{json, Map, Value};
use uuid::Uuid;

use crate::broker::{Broker, StreamBroker, ThreadEvent};
use crate::config::{ConfigError, EnvLookup, FileConfig, Settings};
use crate::cron::CronStore;
use crate::db::{CronRow, PostgresMetaStore, RunRow, SqliteMetaStore};
use crate::error::{ApiError, ApiResult};
use crate::events::ModeSet;
use crate::model::{MultitaskStrategy, NodesIn, RunCreate, RunStatus};
use crate::queue::{ActiveFilter, CancelAction, CancelReason, NewRun, RunHooks, RunStore, ThreadTarget};
use crate::registry::Access;
use crate::sse::SseEvent;
use crate::state::{AppState, BackendHandles, RunComponents};
use crate::webhook::{redact_url, HttpWebhookSender, WebhookSender};
use crate::worker::{Pool, WorkerPool};

/// Which route creates the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteKind {
    /// `POST .../runs`, `/runs/batch`, cron fires.
    Background,
    /// `POST .../runs/stream`.
    Stream,
    /// `POST .../runs/wait`.
    Wait,
}

/// A validated run ready to insert.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// The row to insert.
    pub new_run: NewRun,
    /// `stream_resumable`.
    pub resumable: bool,
    /// `on_disconnect=cancel` (stream / wait routes).
    pub cancel_on_disconnect: bool,
}

fn pfx(e: ApiError, prefix: &str) -> ApiError {
    if prefix.is_empty() {
        return e;
    }
    let p = e.param.clone().map(|p| format!("{prefix}{p}")).unwrap_or_else(|| prefix.trim_end_matches('.').to_string());
    e.with_param(p)
}

fn nodes_list(n: &NodesIn) -> Vec<String> {
    match n {
        NodesIn::All(s) if s == "*" => Vec::new(),
        NodesIn::All(s) => vec![s.clone()],
        NodesIn::List(l) => l.clone(),
    }
}

/// Pregel keys `RemoteGraph` forwards in `config.configurable` when it runs as a node of a local
/// Python graph (its `_sanitize_config` keeps every primitive value except a short drop-list):
/// `__pregel_resuming` (the parent is resuming the node), `__pregel_resume_map` (`{interrupt_id: value}`
/// from a `Command(resume={id: value})` of the parent; it names every interrupt of the parent, not only
/// this thread's) and `__pregel_durability` (the parent's `durability`). They are the only `__` keys
/// accepted in a run's configurable: they are removed before the deny-list (spec 11.3 rule 2 still
/// rejects every other reserved key) and mapped to run semantics like the Python engine does.
pub const FORWARDED_ENGINE_KEYS: [&str; 3] = ["__pregel_resuming", "__pregel_resume_map", "__pregel_durability"];

/// What [`take_forwarded_engine_keys`] found.
#[derive(Debug, Default)]
struct Forwarded {
    /// The run continues from the thread's checkpoint (the worker ignores `input` when one exists).
    resuming: bool,
    /// Resume values by interrupt id; the worker applies the entries naming pending interrupts.
    resume_map: Option<Map<String, Value>>,
}

/// Remove [`FORWARDED_ENGINE_KEYS`] from a run body's configurable and map them. A body with an explicit
/// `command` keeps its command (the resume keys are dropped); `__pregel_durability` only fills an absent
/// `durability`.
fn take_forwarded_engine_keys(body: &mut RunCreate) -> ApiResult<Forwarded> {
    let Some(cfgable) = body.config.as_mut().and_then(|c| c.configurable.as_mut()) else { return Ok(Forwarded::default()) };
    let param = |k: &str| format!("config.configurable.{k}");
    let [k_resuming, k_map, k_durability] = FORWARDED_ENGINE_KEYS;
    let resuming = match cfgable.remove(k_resuming) {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => b,
        Some(_) => return Err(ApiError::invalid_field(param(k_resuming), "__pregel_resuming must be a boolean")),
    };
    let resume_map = match cfgable.remove(k_map) {
        None | Some(Value::Null) => None,
        Some(Value::Object(m)) => Some(m).filter(|m| !m.is_empty()),
        Some(_) => return Err(ApiError::invalid_field(param(k_map), "__pregel_resume_map must be an object keyed by interrupt id")),
    };
    match cfgable.remove(k_durability) {
        None | Some(Value::Null) => {}
        Some(Value::String(d)) if matches!(d.as_str(), "sync" | "async" | "exit") => {
            body.durability.get_or_insert(d);
        }
        Some(_) => return Err(ApiError::invalid_field(param(k_durability), "__pregel_durability must be sync, async or exit")),
    }
    if body.command.is_some() {
        return Ok(Forwarded::default());
    }
    Ok(Forwarded { resuming: resuming || resume_map.is_some(), resume_map })
}

/// Validate a `RunCreate` (spec 6.2) and build the row. `thread` is the path thread (`None` =
/// stateless); `param_prefix` prefixes error params (`"[3]."` in batches).
pub async fn prepare(state: &AppState, principal: Option<String>, body: RunCreate, thread: Option<Uuid>, kind: RouteKind, param_prefix: &str) -> ApiResult<Prepared> {
    prepare_inner(state, principal, body, thread, kind).await.map_err(|e| pfx(e, param_prefix))
}

async fn prepare_inner(state: &AppState, principal: Option<String>, mut body: RunCreate, thread: Option<Uuid>, kind: RouteKind) -> ApiResult<Prepared> {
    let forwarded = take_forwarded_engine_keys(&mut body)?;
    let raw_assistant = body.assistant_id.clone().ok_or_else(|| ApiError::invalid_field("assistant_id", "assistant_id is required"))?;
    if body.input.is_some() && body.command.is_some() {
        return Err(ApiError::bad_request("input_and_command", "input and command are mutually exclusive"));
    }
    if let Some(c) = &body.command {
        if c.graph.as_ref().is_some_and(|g| !g.is_null()) {
            return Err(ApiError::unprocessable("command_graph_unsupported", "command.graph is not supported (only the current graph can be addressed)").with_param("command.graph"));
        }
        let goto_empty = match &c.goto {
            None => true,
            Some(crate::model::GotoField::Many(v)) => v.is_empty(),
            Some(_) => false,
        };
        if c.resume.is_none() && c.update.is_none() && goto_empty {
            return Err(ApiError::unprocessable("empty_command", "a command needs resume, update or goto").with_param("command"));
        }
    }
    let assistant = state.resolve_assistant(&raw_assistant).await?;
    let graph_id = assistant.graph_id.clone();
    let spec = state.registry.get(&graph_id).cloned().ok_or_else(|| ApiError::not_found("graph_not_found", format!("graph '{graph_id}' is not registered")))?;
    let modes: Vec<String> = match &body.stream_mode {
        Some(m) if !m.modes().is_empty() => m.modes(),
        _ => vec!["values".into()],
    };
    ModeSet::parse(&modes)?;
    if let Some(d) = &body.durability {
        if !matches!(d.as_str(), "sync" | "async" | "exit") {
            return Err(ApiError::invalid_field("durability", "durability must be sync, async or exit"));
        }
    }
    let stateless = thread.is_none();
    let on_completion = match (&body.on_completion, stateless) {
        (Some(_), false) => return Err(ApiError::invalid_field("on_completion", "on_completion is only valid for stateless runs")),
        (Some(s), true) if s != "delete" && s != "keep" => return Err(ApiError::invalid_field("on_completion", "on_completion must be delete or keep")),
        (Some(s), true) => s.clone(),
        (None, _) => "delete".into(),
    };
    let on_disconnect = body.on_disconnect.clone().unwrap_or_else(|| "cancel".into());
    if on_disconnect != "cancel" && on_disconnect != "continue" {
        return Err(ApiError::invalid_field("on_disconnect", "on_disconnect must be cancel or continue"));
    }
    let if_not_exists = body.if_not_exists.clone().unwrap_or_else(|| "reject".into());
    if if_not_exists != "create" && if_not_exists != "reject" {
        return Err(ApiError::invalid_field("if_not_exists", "if_not_exists must be create or reject"));
    }
    let after_seconds = body.after_seconds.unwrap_or(0.0);
    if !after_seconds.is_finite() || after_seconds < 0.0 {
        return Err(ApiError::invalid_field("after_seconds", "after_seconds must be >= 0"));
    }
    let (checkpoint, checkpoint_id) = if stateless { (None, None) } else { (body.checkpoint.clone(), body.checkpoint_id.clone()) };
    if let (Some(t), Some(c)) = (thread, checkpoint.as_ref()) {
        crate::threads::check_checkpoint_thread(t, Some(c))?;
    }
    let (config, context) = crate::api::assistants::validate_config(state, &graph_id, body.config.clone(), body.context.clone())?;
    // interrupt node names (spec 6.2): checked against the graph
    let named: Vec<(&str, Vec<String>)> =
        [("interrupt_before", body.interrupt_before.as_ref()), ("interrupt_after", body.interrupt_after.as_ref())].into_iter().filter_map(|(p, n)| n.map(|n| (p, nodes_list(n)))).filter(|(_, l)| !l.is_empty()).collect();
    if !named.is_empty() {
        let g = crate::threads::build_graph(state, &graph_id, Some(&assistant), Access::AssistantsRead, principal.clone(), Map::new()).await?;
        let nodes = g.graph.node_names();
        for (p, list) in named {
            if let Some(bad) = list.iter().find(|n| !nodes.contains(n) || n.as_str() == warpra::START) {
                return Err(ApiError::invalid_field(p, format!("unknown node '{bad}'")));
            }
        }
    }
    if let Some(i) = &body.input {
        crate::wire::values_from_wire(i, &spec.message_keys, spec.wire, "input")?;
    }
    if let Some(u) = body.command.as_ref().and_then(|c| c.update.as_ref()).filter(|u| u.is_object()) {
        crate::wire::values_from_wire(u, &spec.message_keys, spec.wire, "command.update")?;
    }
    if let Some(w) = &body.webhook {
        if !state.file.http.disable_webhooks {
            if let Some(s) = &state.webhooks {
                s.validate(w).await?;
            }
        }
    }
    let run_id = Uuid::now_v7();
    let thread_id = thread.unwrap_or_else(Uuid::new_v4);
    let mut config = config;
    {
        let o = config.as_object_mut().expect("config is an object");
        let mut cfgable = o.get("configurable").and_then(Value::as_object).cloned().unwrap_or_default();
        cfgable.insert("run_id".into(), json!(run_id.to_string()));
        cfgable.insert("thread_id".into(), json!(thread_id.to_string()));
        cfgable.insert("graph_id".into(), json!(graph_id));
        cfgable.insert("assistant_id".into(), json!(assistant.assistant_id.to_string()));
        cfgable.insert("user_id".into(), principal.clone().map(Value::String).unwrap_or(Value::Null));
        cfgable.insert("checkpoint_id".into(), checkpoint.as_ref().and_then(|c| c.checkpoint_id.clone()).or(checkpoint_id.clone()).map(Value::String).unwrap_or(Value::Null));
        o.insert("configurable".into(), Value::Object(cfgable));
    }
    let resumable = body.stream_resumable.unwrap_or(false);
    let subgraphs = body.stream_subgraphs.unwrap_or(false);
    let strategy = if stateless { MultitaskStrategy::Enqueue } else { body.multitask_strategy.unwrap_or_default() };
    let temporary = stateless && on_completion == "delete";
    let mut kwargs = json!({
        "input": body.input,
        "command": body.command,
        "config": config,
        "context": context,
        "stream_mode": modes,
        "stream_subgraphs": subgraphs,
        "stream_resumable": resumable,
        "interrupt_before": body.interrupt_before,
        "interrupt_after": body.interrupt_after,
        "webhook": body.webhook.as_deref().and_then(redact_url),
        "feedback_keys": body.feedback_keys,
        "temporary": temporary,
        "on_completion": if stateless { Value::String(on_completion.clone()) } else { Value::Null },
        "on_disconnect": on_disconnect,
        "durability": body.durability,
        "checkpoint_during": body.checkpoint_during,
        "checkpoint": checkpoint.as_ref().map(|c| json!({"thread_id": c.thread_id, "checkpoint_ns": c.checkpoint_ns, "checkpoint_id": c.checkpoint_id, "checkpoint_map": c.checkpoint_map})),
        "checkpoint_id": checkpoint_id,
        "after_seconds": after_seconds,
        "subgraphs": subgraphs,
        "strict_resume": if stateless { None } else { body.strict_resume },
        "multitask_strategy": strategy.as_str(),
        "if_not_exists": if stateless { Value::Null } else { Value::String(if_not_exists.clone()) },
    });
    if forwarded.resuming {
        // from a RemoteGraph parent (see FORWARDED_ENGINE_KEYS)
        kwargs["resuming"] = Value::Bool(true);
        if let Some(m) = forwarded.resume_map {
            kwargs["resume_map"] = Value::Object(m);
        }
    }
    let mut tmeta = Map::new();
    tmeta.insert("graph_id".into(), json!(graph_id));
    tmeta.insert("assistant_id".into(), json!(assistant.assistant_id.to_string()));
    let target = match (stateless, if_not_exists.as_str()) {
        (true, _) if temporary => ThreadTarget::Temporary(tmeta),
        (true, _) => ThreadTarget::Fresh(tmeta),
        (false, "create") => ThreadTarget::CreateIfMissing(tmeta),
        (false, _) => ThreadTarget::Existing,
    };
    let new_run = NewRun {
        run_id,
        thread_id,
        assistant_id: assistant.assistant_id,
        graph_id,
        metadata: Value::Object(body.metadata.clone().unwrap_or_default()),
        kwargs,
        multitask_strategy: strategy,
        after_seconds,
        webhook: if state.file.http.disable_webhooks { None } else { body.webhook.clone() },
        thread: target,
    };
    Ok(Prepared { new_run, resumable, cancel_on_disconnect: kind != RouteKind::Background && on_disconnect == "cancel" })
}

/// The run machinery of an application (501 when it is not wired in).
#[derive(Clone)]
pub struct RunOps {
    /// Run queries.
    pub store: Arc<dyn RunStore>,
    /// Stream fan-out.
    pub broker: Arc<dyn StreamBroker>,
    /// Workers.
    pub pool: Arc<dyn WorkerPool>,
}

impl RunOps {
    /// The components of `state`.
    pub fn of(state: &AppState) -> ApiResult<Self> {
        match (&state.run_store, &state.broker, &state.worker_pool) {
            (Some(s), Some(b), Some(p)) => Ok(RunOps { store: s.clone(), broker: b.clone(), pool: p.clone() }),
            _ => Err(ApiError::not_implemented("runs_unavailable", "run execution is not configured on this server")),
        }
    }

    /// Publish the outcome of runs finalised by a cancel request without a worker (pending runs) and
    /// signal the running ones (spec 7.5).
    pub async fn after_cancel(&self, rows: &[RunRow]) {
        for r in rows {
            if r.status != RunStatus::Running {
                let reason = r.cancel_reason.clone().unwrap_or_else(|| "user".into());
                let _ = self.broker.publish(r.run_id, SseEvent::error("RunCancelled", format!("run cancelled: {reason}"))).await;
                let status = if r.cancel_action() == Some(CancelAction::Rollback) { "rolled_back" } else { r.status.as_str() };
                self.broker.publish_thread(r.thread_id, ThreadEvent::RunDone { run_id: r.run_id, status: status.into() });
            }
        }
        self.pool.signal_cancel(rows).await;
    }

    /// Cancel runs (spec 7.5); returns the affected rows.
    pub async fn cancel(&self, ids: &[Uuid], action: CancelAction, reason: CancelReason) -> ApiResult<Vec<RunRow>> {
        let rows = self.store.request_cancel(ids, action, reason).await?;
        self.after_cancel(&rows).await;
        Ok(rows)
    }

    /// Wait until none of `ids` is `running` (or `timeout`).
    pub async fn wait_stopped(&self, ids: &[Uuid], timeout: Duration) {
        let deadline = tokio::time::Instant::now() + timeout;
        while tokio::time::Instant::now() < deadline {
            let mut busy = false;
            for id in ids {
                if let Ok(Some(r)) = self.store.get_run_by_id(*id).await {
                    if r.status == RunStatus::Running {
                        busy = true;
                        break;
                    }
                }
            }
            if !busy {
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// Wait for a run to become terminal (`None` when it disappeared, e.g. rolled back).
    pub async fn wait_terminal(&self, thread_id: Uuid, run_id: Uuid) -> ApiResult<Option<RunRow>> {
        let after = self.broker.last_seq(run_id).await.unwrap_or(0);
        let mut events = self.broker.subscribe(run_id, after);
        let mut live = true;
        loop {
            match self.store.get_run(thread_id, run_id).await? {
                None => return Ok(None),
                Some(r) if r.status.is_terminal() => return Ok(Some(r)),
                Some(_) => {}
            }
            tokio::select! {
                e = events.next(), if live => live = e.is_some(),
                _ = tokio::time::sleep(Duration::from_millis(250)) => {}
            }
        }
    }
}

/// Insert a prepared run, apply the side effects of its multitask strategy and wake the workers.
pub async fn insert(state: &AppState, p: Prepared) -> ApiResult<RunRow> {
    let ops = RunOps::of(state)?;
    let created = ops.store.create_run(p.new_run, state.settings.max_pending_runs).await?;
    if !created.cancelled.is_empty() {
        ops.after_cancel(&created.cancelled).await;
    }
    ops.pool.announce().await;
    Ok(created.run)
}

/// Body of `wait` / `join` for a terminal run (spec 7.9).
pub fn run_body(r: &RunRow) -> Value {
    match r.status {
        RunStatus::Success => r.output.clone().unwrap_or(Value::Null),
        RunStatus::Interrupted if r.cancel_reason.is_none() => r.output.clone().unwrap_or(Value::Null),
        RunStatus::Interrupted => json!({"__error__": {"error": "RunCancelled", "message": format!("run cancelled: {}", r.cancel_reason.as_deref().unwrap_or("user"))}}),
        _ => json!({"__error__": r.error.clone().unwrap_or_else(|| json!({"error": "InternalError", "message": "run failed"}))}),
    }
}

/// Deliver the webhook of a terminal run in the background (spec 7.12).
pub fn send_webhook(state: &AppState, r: &RunRow) {
    if state.file.http.disable_webhooks || r.webhook.is_none() || r.cancel_action() == Some(CancelAction::Rollback) {
        return;
    }
    let Some(sender) = state.webhooks.clone() else { return };
    let (values, error) = match r.status {
        RunStatus::Success | RunStatus::Interrupted => (r.output.clone(), None),
        _ => (None, r.error.clone()),
    };
    let row = r.clone();
    tokio::spawn(async move { sender.send(&row, values, error).await });
}

/// After a run became terminal: delete its temporary thread once no subscriber follows it (at most the
/// stateless grace period later, spec 7.7).
pub fn after_terminal(state: &AppState, r: &RunRow) {
    if !r.is_temporary() {
        return;
    }
    let st = state.clone();
    let (run_id, thread_id) = (r.run_id, r.thread_id);
    tokio::spawn(async move {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(st.settings.stateless_grace_seconds);
        // let the creating request read the result first
        tokio::time::sleep(Duration::from_millis(100)).await;
        while tokio::time::Instant::now() < deadline && st.broker.as_ref().is_some_and(|b| b.has_subscribers(run_id)) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if let Some(store) = &st.run_store {
            if store.active_runs(thread_id).await.map(|v| !v.is_empty()).unwrap_or(true) {
                return;
            }
        }
        if let Err(e) = crate::api::threads::delete_thread_fully(&st, thread_id).await {
            tracing::warn!(%thread_id, error = %e, "could not delete the temporary thread");
        }
    });
}

/// Create the run of a due cron (spec 9.3).
pub async fn fire_cron(state: &AppState, c: &CronRow) -> ApiResult<()> {
    let mut body: RunCreate = serde_json::from_value(c.payload.clone()).map_err(|e| ApiError::internal(format!("bad cron payload: {e}")))?;
    let mut md = c.metadata.as_object().cloned().unwrap_or_default();
    md.insert("cron_id".into(), json!(c.cron_id.to_string()));
    body.metadata = Some(md);
    body.assistant_id = Some(c.assistant_id.to_string());
    if c.thread_id.is_none() {
        body.on_completion = Some(c.on_run_completed.clone().unwrap_or_else(|| "delete".into()));
        body.multitask_strategy = None;
    }
    let p = prepare(state, c.user_id.clone(), body, c.thread_id, RouteKind::Background, "").await?;
    insert(state, p).await?;
    Ok(())
}

/// [`RunHooks`] backed by the run machinery: thread / assistant deletion cancels their runs, thread
/// events go to the broker.
pub struct ServerHooks {
    ops: RunOps,
}

impl ServerHooks {
    /// Hooks over the components.
    pub fn new(ops: RunOps) -> Self {
        ServerHooks { ops }
    }
}

#[async_trait]
impl RunHooks for ServerHooks {
    async fn cancel_thread_runs(&self, thread_id: Uuid, reason: CancelReason, wait: Duration) -> Result<(), ApiError> {
        let active = self.ops.store.active_runs(thread_id).await?;
        if active.is_empty() {
            return Ok(());
        }
        let ids: Vec<Uuid> = active.iter().map(|r| r.run_id).collect();
        self.ops.cancel(&ids, CancelAction::Interrupt, reason).await?;
        self.ops.wait_stopped(&ids, wait).await;
        Ok(())
    }

    async fn cancel_assistant_runs(&self, assistant_id: Uuid, reason: CancelReason) -> Result<(), ApiError> {
        let active = self.ops.store.find_active(&ActiveFilter { assistant_id: Some(assistant_id), pending: true, running: true, ..Default::default() }).await?;
        let ids: Vec<Uuid> = active.iter().map(|r| r.run_id).collect();
        if !ids.is_empty() {
            self.ops.cancel(&ids, CancelAction::Interrupt, reason).await?;
        }
        Ok(())
    }

    fn thread_event(&self, thread_id: Uuid, event: ThreadEvent) {
        self.ops.broker.publish_thread(thread_id, event);
    }
}

/// The run machinery for any backend: [`crate::db`] run / cron stores, [`Broker`], [`Pool`],
/// [`HttpWebhookSender`] and [`ServerHooks`].
pub fn build_components(handles: &BackendHandles, settings: &Settings, file: &FileConfig, env: &EnvLookup) -> Result<RunComponents, ConfigError> {
    let (store, crons, pg): (Arc<dyn RunStore>, Arc<dyn CronStore>, Option<sqlx::PgPool>) = match handles {
        BackendHandles::Memory(m) => (m.clone(), m.clone(), None),
        BackendHandles::Sqlite(pool) => {
            let s = Arc::new(SqliteMetaStore::new(pool.clone()));
            (s.clone(), s, None)
        }
        BackendHandles::Postgres(pool) => {
            let s = Arc::new(PostgresMetaStore::new(pool.clone()));
            (s.clone(), s, Some(pool.clone()))
        }
    };
    let broker: Arc<dyn StreamBroker> = Broker::new(store.clone(), pg.clone(), settings.max_events_per_run);
    let pool: Arc<dyn WorkerPool> = Pool::new(settings.replica_id.clone(), settings.n_jobs_per_worker, store.clone(), broker.clone(), pg);
    let webhooks: Arc<dyn WebhookSender> = Arc::new(HttpWebhookSender::from_config(&file.webhooks, file.http.disable_webhooks, env)?);
    let hooks: Arc<dyn RunHooks> = Arc::new(ServerHooks::new(RunOps { store: store.clone(), broker: broker.clone(), pool: pool.clone() }));
    Ok(RunComponents { hooks: Some(hooks), run_store: Some(store), broker: Some(broker), cron_store: Some(crons), webhooks: Some(webhooks), worker_pool: Some(pool) })
}

/// [`build_components`] as the [`crate::RunComponentsFactory`] the server uses by default.
pub fn default_components() -> crate::server::RunComponentsFactory {
    Arc::new(build_components)
}
