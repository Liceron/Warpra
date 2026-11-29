//! Run routes (spec 6.1 / 7.5 / 7.8 / 7.9) and the thread stream (spec 5.10).

use std::time::Duration;

use axum::extract::{Path, RawQuery, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Router};
use futures::stream::BoxStream;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::{check_select, json_ok, limit_offset, location_headers, JsonBody};
use crate::auth::Principal;
use crate::broker::{is_control_event, terminal_from_row, RunEvent, ThreadEvent};
use crate::db::RunRow;
use crate::error::{ApiError, ApiResult};
use crate::events::ModeSet;
use crate::model::{RunCreate, RunStatus};
use crate::queue::{ActiveFilter, CancelAction, CancelReason};
use crate::runs::{insert, prepare, run_body, RouteKind, RunOps};
use crate::sse::{keepalive_json_response, sse_response, SseEvent};
use crate::state::AppState;
use crate::util::{parse_uuid, project, QueryParams};

/// `RunSelectField`.
pub const SELECT_FIELDS: [&str; 10] = ["run_id", "thread_id", "assistant_id", "created_at", "updated_at", "status", "metadata", "kwargs", "multitask_strategy", "cancel_reason"];

/// Routes of this group.
pub fn routes() -> Router<AppState> {
    Router::new()
        // stateless
        .route("/runs", post(create_stateless))
        .route("/runs/stream", post(stream_stateless))
        .route("/runs/wait", post(wait_stateless))
        .route("/runs/batch", post(batch))
        .route("/runs/cancel", post(cancel_many))
        // stateful
        .route("/threads/{thread_id}/runs", get(list).post(create))
        .route("/threads/{thread_id}/runs/stream", post(stream))
        .route("/threads/{thread_id}/runs/wait", post(wait))
        .route("/threads/{thread_id}/runs/{run_id}", get(get_one).delete(delete))
        .route("/threads/{thread_id}/runs/{run_id}/join", get(join))
        .route("/threads/{thread_id}/runs/{run_id}/stream", get(join_stream))
        .route("/threads/{thread_id}/runs/{run_id}/cancel", post(cancel))
        // thread stream (spec 5.10)
        .route("/threads/{thread_id}/stream", get(thread_stream))
}

fn run_path(state: &AppState, tid: Uuid, rid: Uuid, suffix: &str) -> String {
    state.prefixed(&format!("/threads/{tid}/runs/{rid}{suffix}"))
}

fn with_headers(mut resp: Response, h: HeaderMap) -> Response {
    resp.headers_mut().extend(h);
    resp
}

fn run_json(r: &RunRow) -> Value {
    serde_json::to_value(r.to_wire()).unwrap_or(Value::Null)
}

/// Cancels the run when the client goes away before the terminal event (`on_disconnect=cancel`).
struct DisconnectGuard {
    ops: Option<RunOps>,
    run_id: Uuid,
    done: bool,
}

impl DisconnectGuard {
    fn new(ops: &RunOps, run_id: Uuid, enabled: bool) -> Self {
        DisconnectGuard { ops: enabled.then(|| ops.clone()), run_id, done: false }
    }
    /// The client saw the end (or the run ended without one): dropping no longer cancels.
    fn disarm(&mut self) {
        self.done = true;
    }
}

impl Drop for DisconnectGuard {
    fn drop(&mut self) {
        if self.done {
            return;
        }
        let (Some(ops), Ok(rt)) = (self.ops.take(), tokio::runtime::Handle::try_current()) else { return };
        let id = self.run_id;
        rt.spawn(async move {
            if let Err(e) = ops.cancel(&[id], CancelAction::Interrupt, CancelReason::Disconnect).await {
                tracing::warn!(run_id = %id, error = %e, "cancel on disconnect failed");
            }
        });
    }
}

/// SSE events of a run subscription: ids for resumable runs, optional mode filter, ends after the
/// terminal event.
fn run_events(sub: BoxStream<'static, RunEvent>, resumable: bool, filter: Option<ModeSet>, mut guard: DisconnectGuard, prefix: Vec<SseEvent>) -> impl futures::Stream<Item = SseEvent> + Send + 'static {
    async_stream::stream! {
        for e in prefix {
            yield e;
        }
        let mut sub = sub;
        while let Some(e) = sub.next().await {
            let terminal = e.event.is_terminal();
            let base = e.event.event.split('|').next().unwrap_or("").to_string();
            if let Some(f) = &filter {
                if !is_control_event(&base) && !f.wants_event(&e.event.event) {
                    continue;
                }
            }
            let mut ev = e.event;
            ev.id = if resumable { Some(e.seq.max(0) as u64) } else { None };
            if terminal {
                guard.disarm();
            }
            yield ev;
            if terminal {
                break;
            }
        }
        // ended without a terminal event: the owner abandoned the run (drain); the client reconnects
        guard.disarm();
    }
}

async fn create_impl(state: AppState, principal: Option<String>, body: RunCreate, thread: Option<Uuid>) -> ApiResult<Response> {
    let p = prepare(&state, principal, body, thread, RouteKind::Background, "").await?;
    let row = insert(&state, p).await?;
    let cl = run_path(&state, row.thread_id, row.run_id, "");
    Ok(with_headers(json_ok(&run_json(&row)), location_headers(None, Some(&cl))))
}

async fn create(State(state): State<AppState>, Path(tid): Path<String>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<RunCreate>) -> ApiResult<Response> {
    let tid = parse_uuid("thread_id", &tid)?;
    create_impl(state, p.0, body, Some(tid)).await
}

async fn create_stateless(State(state): State<AppState>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<RunCreate>) -> ApiResult<Response> {
    create_impl(state, p.0, body, None).await
}

async fn stream_impl(state: AppState, principal: Option<String>, body: RunCreate, thread: Option<Uuid>) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let p = prepare(&state, principal, body, thread, RouteKind::Stream, "").await?;
    let (rid, tid, resumable, cod) = (p.new_run.run_id, p.new_run.thread_id, p.resumable, p.cancel_on_disconnect);
    // subscribe before the run exists so no event can be missed
    let sub = ops.broker.subscribe(rid, 0);
    insert(&state, p).await?;
    ops.pool.try_run_local(rid).await;
    let events = run_events(sub, resumable, None, DisconnectGuard::new(&ops, rid, cod), Vec::new());
    let hb = Duration::from_secs(state.settings.sse_heartbeat_seconds);
    Ok(sse_response(events, hb, Some(&run_path(&state, tid, rid, "/stream")), Some(&run_path(&state, tid, rid, ""))))
}

async fn stream(State(state): State<AppState>, Path(tid): Path<String>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<RunCreate>) -> ApiResult<Response> {
    let tid = parse_uuid("thread_id", &tid)?;
    stream_impl(state, p.0, body, Some(tid)).await
}

async fn stream_stateless(State(state): State<AppState>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<RunCreate>) -> ApiResult<Response> {
    stream_impl(state, p.0, body, None).await
}

fn deleted_body() -> Value {
    json!({"__error__": {"error": "RunCancelled", "message": "run cancelled: the run was deleted"}})
}

async fn wait_body(ops: RunOps, tid: Uuid, rid: Uuid, mut guard: DisconnectGuard) -> Value {
    let r = ops.wait_terminal(tid, rid).await;
    guard.disarm();
    match r {
        Ok(Some(r)) => run_body(&r),
        Ok(None) => deleted_body(),
        Err(e) => json!({"__error__": {"error": "InternalError", "message": e.detail}}),
    }
}

async fn wait_impl(state: AppState, principal: Option<String>, body: RunCreate, thread: Option<Uuid>) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let p = prepare(&state, principal, body, thread, RouteKind::Wait, "").await?;
    let (rid, tid, cod) = (p.new_run.run_id, p.new_run.thread_id, p.cancel_on_disconnect);
    // keep the run's channel open until the waiter is attached (stateless threads are deleted once nobody follows)
    let hold = ops.broker.subscribe(rid, 0);
    insert(&state, p).await?;
    ops.pool.try_run_local(rid).await;
    let guard = DisconnectGuard::new(&ops, rid, cod);
    let fut = async move {
        let v = wait_body(ops, tid, rid, guard).await;
        drop(hold);
        v
    };
    let ka = Duration::from_secs(state.settings.sse_heartbeat_seconds);
    Ok(keepalive_json_response(fut, ka, location_headers(Some(&run_path(&state, tid, rid, "/join")), Some(&run_path(&state, tid, rid, "")))))
}

async fn wait(State(state): State<AppState>, Path(tid): Path<String>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<RunCreate>) -> ApiResult<Response> {
    let tid = parse_uuid("thread_id", &tid)?;
    wait_impl(state, p.0, body, Some(tid)).await
}

async fn wait_stateless(State(state): State<AppState>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<RunCreate>) -> ApiResult<Response> {
    wait_impl(state, p.0, body, None).await
}

async fn batch(State(state): State<AppState>, Extension(p): Extension<Principal>, JsonBody(bodies): JsonBody<Vec<RunCreate>>) -> ApiResult<Response> {
    let mut prepared = Vec::with_capacity(bodies.len());
    for (i, b) in bodies.into_iter().enumerate() {
        let prefix = format!("[{i}].");
        let thread = match &b.thread_id {
            Some(t) => Some(parse_uuid("thread_id", t).map_err(|e| e.with_param(format!("{prefix}thread_id")))?),
            None => None,
        };
        prepared.push(prepare(&state, p.0.clone(), b, thread, RouteKind::Background, &prefix).await?);
    }
    let mut out = Vec::with_capacity(prepared.len());
    for pr in prepared {
        out.push(run_json(&insert(&state, pr).await?));
    }
    Ok(json_ok(&out))
}

async fn load(ops: &RunOps, tid: &str, rid: &str) -> ApiResult<RunRow> {
    let tid = parse_uuid("thread_id", tid)?;
    let rid = parse_uuid("run_id", rid)?;
    ops.store.get_run(tid, rid).await?.ok_or_else(|| ApiError::not_found("run_not_found", format!("run {rid} not found")))
}

async fn list(State(state): State<AppState>, Path(tid): Path<String>, RawQuery(q): RawQuery) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let tid = parse_uuid("thread_id", &tid)?;
    let q = QueryParams::parse(q.as_deref());
    let (limit, offset) = limit_offset(q.int("limit")?, q.int("offset")?, 10)?;
    let status = match q.first("status") {
        None => None,
        Some(s) => Some(RunStatus::parse(s).ok_or_else(|| ApiError::invalid_field("status", format!("unknown run status '{s}'")))?),
    };
    let sel = q.list("select", true);
    let select = check_select(&(!sel.is_empty()).then_some(sel), &SELECT_FIELDS)?;
    if state.meta.get_thread(tid).await?.is_none() {
        return Err(ApiError::thread_not_found(tid));
    }
    let rows = ops.store.list_runs(tid, status, limit, offset).await?;
    let items: Vec<Value> = rows.iter().map(|r| if select.is_empty() { run_json(r) } else { project(run_json(r), &select) }).collect();
    Ok(json_ok(&items))
}

async fn get_one(State(state): State<AppState>, Path((tid, rid)): Path<(String, String)>) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    Ok(json_ok(&run_json(&load(&ops, &tid, &rid).await?)))
}

async fn delete(State(state): State<AppState>, Path((tid, rid)): Path<(String, String)>) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let r = load(&ops, &tid, &rid).await?;
    if !r.status.is_terminal() {
        return Err(ApiError::conflict("run_active", format!("run {} is {}; cancel it first", r.run_id, r.status.as_str())));
    }
    ops.store.delete_run(r.thread_id, r.run_id).await?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn join(State(state): State<AppState>, Path((tid, rid)): Path<(String, String)>) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let r = load(&ops, &tid, &rid).await?;
    let loc = run_path(&state, r.thread_id, r.run_id, "/join");
    if r.status.is_terminal() {
        return Ok(with_headers(json_ok(&run_body(&r)), location_headers(Some(&loc), None)));
    }
    let guard = DisconnectGuard::new(&ops, r.run_id, false);
    let fut = wait_body(ops, r.thread_id, r.run_id, guard);
    Ok(keepalive_json_response(fut, Duration::from_secs(state.settings.sse_heartbeat_seconds), location_headers(Some(&loc), None)))
}

async fn join_stream(State(state): State<AppState>, Path((tid, rid)): Path<(String, String)>, RawQuery(q): RawQuery, headers: HeaderMap) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let r = load(&ops, &tid, &rid).await?;
    let q = QueryParams::parse(q.as_deref());
    let cod = q.bool("cancel_on_disconnect")?.unwrap_or(false);
    let modes = q.list("stream_mode", false);
    let filter = if modes.is_empty() { None } else { Some(ModeSet::parse(&modes)?) };
    let resumable = r.kwargs.get("stream_resumable").and_then(Value::as_bool).unwrap_or(false);
    let hb = Duration::from_secs(state.settings.sse_heartbeat_seconds);
    let loc = run_path(&state, r.thread_id, r.run_id, "/stream");
    let guard = DisconnectGuard::new(&ops, r.run_id, cod && !r.status.is_terminal());
    if resumable {
        let last = ops.broker.last_seq(r.run_id).await.unwrap_or(0);
        let after = headers
            .get("last-event-id")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<i64>().ok())
            .filter(|n| *n >= 0 && *n <= last)
            .unwrap_or(0);
        let sub = ops.broker.subscribe(r.run_id, after);
        return Ok(sse_response(run_events(sub, true, filter, guard, Vec::new()), hb, Some(&loc), None));
    }
    if r.status.is_terminal() {
        let logged = ops.store.read_events(r.run_id, 0).await?;
        let term = logged.iter().rev().find(|e| e.event == "end" || e.event == "error").map(|e| SseEvent::new(e.event.clone(), e.data.clone().unwrap_or(Value::Null))).unwrap_or_else(|| terminal_from_row(&r));
        let s = futures::stream::iter(vec![term]);
        return Ok(sse_response(s, hb, Some(&loc), None));
    }
    let last = ops.broker.last_seq(r.run_id).await.unwrap_or(0);
    let sub = ops.broker.subscribe(r.run_id, last);
    let meta = SseEvent::new("metadata", json!({"run_id": r.run_id, "attempt": r.attempt}));
    Ok(sse_response(run_events(sub, false, filter, guard, vec![meta]), hb, Some(&loc), None))
}

fn action_of(q: &QueryParams) -> ApiResult<CancelAction> {
    match q.first("action") {
        None => Ok(CancelAction::Interrupt),
        Some(a) => CancelAction::parse(a).ok_or_else(|| ApiError::invalid_field("action", "action must be interrupt or rollback")),
    }
}

async fn cancel(State(state): State<AppState>, Path((tid, rid)): Path<(String, String)>, RawQuery(q): RawQuery) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let q = QueryParams::parse(q.as_deref());
    let wait = q.bool("wait")?.unwrap_or(false);
    let action = action_of(&q)?;
    let r = load(&ops, &tid, &rid).await?;
    if !r.status.is_terminal() {
        ops.cancel(&[r.run_id], action, CancelReason::User).await?;
    }
    if !wait {
        return Ok(StatusCode::ACCEPTED.into_response());
    }
    let (thread_id, run_id) = (r.thread_id, r.run_id);
    let fut = async move {
        loop {
            match ops.store.get_run(thread_id, run_id).await {
                Ok(Some(r)) if !r.status.is_terminal() => tokio::time::sleep(Duration::from_millis(100)).await,
                _ => return Value::Null,
            }
        }
    };
    Ok(keepalive_json_response(fut, Duration::from_secs(state.settings.sse_heartbeat_seconds), HeaderMap::new()))
}

/// `POST /runs/cancel` body.
#[derive(Debug, Default, Deserialize)]
struct CancelMany {
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    run_ids: Option<Vec<String>>,
    #[serde(default)]
    status: Option<String>,
}

async fn cancel_many(State(state): State<AppState>, RawQuery(q): RawQuery, JsonBody(body): JsonBody<CancelMany>) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let q = QueryParams::parse(q.as_deref());
    let action = action_of(&q)?;
    let thread = body.thread_id.as_deref().map(|t| parse_uuid("thread_id", t)).transpose()?;
    let ids: Vec<Uuid> = match (&body.run_ids, &body.status) {
        (Some(_), Some(_)) => return Err(ApiError::invalid_field("status", "status cannot be combined with run_ids")),
        (None, None) => return Err(ApiError::invalid_field("run_ids", "give run_ids (with thread_id) or status")),
        (Some(run_ids), None) => {
            let tid = thread.ok_or_else(|| ApiError::invalid_field("thread_id", "run_ids requires thread_id"))?;
            let mut v = Vec::new();
            for (i, s) in run_ids.iter().enumerate() {
                let rid = parse_uuid(&format!("run_ids[{i}]"), s)?;
                if ops.store.get_run(tid, rid).await?.is_none() {
                    return Err(ApiError::not_found("run_not_found", format!("run {rid} not found on thread {tid}")));
                }
                v.push(rid);
            }
            v
        }
        (None, Some(st)) => {
            let (pending, running) = match st.as_str() {
                "pending" => (true, false),
                "running" => (false, true),
                "all" => (true, true),
                _ => return Err(ApiError::invalid_field("status", "status must be pending, running or all")),
            };
            ops.store.find_active(&ActiveFilter { thread_id: thread, assistant_id: None, pending, running }).await?.into_iter().map(|r| r.run_id).collect()
        }
    };
    if !ids.is_empty() {
        ops.cancel(&ids, action, CancelReason::User).await?;
    }
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn thread_stream(State(state): State<AppState>, Path(tid): Path<String>, RawQuery(q): RawQuery) -> ApiResult<Response> {
    let ops = RunOps::of(&state)?;
    let tid = parse_uuid("thread_id", &tid)?;
    let q = QueryParams::parse(q.as_deref());
    let mut modes = q.list("stream_mode", true);
    if modes.is_empty() {
        modes.push("run_modes".into());
    }
    if let Some(bad) = modes.iter().find(|m| !matches!(m.as_str(), "run_modes" | "lifecycle" | "state_update")) {
        return Err(ApiError::unprocessable("unsupported_stream_mode", format!("thread stream mode '{bad}' is not supported (run_modes, lifecycle, state_update)")).with_param("stream_mode"));
    }
    if state.meta.get_thread(tid).await?.is_none() {
        return Err(ApiError::thread_not_found(tid));
    }
    let run_modes = modes.iter().any(|m| m == "run_modes");
    let lifecycle = modes.iter().any(|m| m == "lifecycle");
    let state_update = modes.iter().any(|m| m == "state_update");
    let sub = ops.broker.subscribe_thread(tid);
    let events = sub.filter_map(move |e| {
        let keep = match &e {
            ThreadEvent::Run(r) => run_modes && r.event.event != "end",
            ThreadEvent::RunStart { .. } => lifecycle,
            ThreadEvent::RunDone { .. } => run_modes || lifecycle,
            ThreadEvent::StateUpdate { .. } => state_update,
        };
        futures::future::ready(keep.then(|| e.to_sse()))
    });
    Ok(sse_response(events, Duration::from_secs(state.settings.sse_heartbeat_seconds), None, None))
}
