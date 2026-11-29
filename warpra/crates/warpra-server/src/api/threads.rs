//! Threads (spec 5): CRUD, search, copy, prune, state, history, TTL sweeps.

use std::time::Duration;

use axum::extract::{Path, RawQuery, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Router};
use warpra::{CheckpointConfig, PruneStrategy, RunConfig, StateUpdate};
use serde_json::{json, Map, Value};
use uuid::Uuid;

use super::{check_select, json_ok, limit_offset, paged_response, JsonBody};
use crate::auth::Principal;
use crate::broker::ThreadEvent;
use crate::db::{DbError, Inserted, ThreadFilter, ThreadPatch, ThreadQuery, ThreadRow, ThreadSort, ThreadStateCache};
use crate::error::{from_graph_error, ApiError, ApiResult};
use crate::model::{
    BeforeIn, CheckpointIn, HistoryBody, IfExists, StateCheckpointBody, StateUpdateBody, ThreadCreate, ThreadPrune, ThreadSearch, ThreadUpdate, TtlStrategy,
};
use crate::queue::CancelReason;
use crate::registry::Access;
use crate::state::AppState;
use crate::threads::{addr, check_checkpoint_thread, empty_state, graph_for_thread, project_state, refresh_thread_cache, run_config, snapshot_to_wire};
use crate::util::{dot_path, fmt_ts, parse_uuid, project, QueryParams};
use crate::wire::values_from_wire;

/// `ThreadSelectField`.
pub const SELECT_FIELDS: [&str; 9] = ["thread_id", "created_at", "updated_at", "metadata", "config", "context", "status", "values", "interrupts"];
const INCLUDE_FIELDS: [&str; 4] = ["error", "config", "context", "ttl"];

/// Routes of this group.
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/threads", post(create))
        .route("/threads/search", post(search))
        .route("/threads/count", post(count))
        .route("/threads/prune", post(prune))
        .route("/threads/{thread_id}", get(get_one).patch(update).delete(delete))
        .route("/threads/{thread_id}/copy", post(copy))
        .route("/threads/{thread_id}/state", get(get_state).post(update_state))
        .route("/threads/{thread_id}/state/checkpoint", post(get_state_at_checkpoint))
        .route("/threads/{thread_id}/state/{checkpoint_id}", get(get_state_by_id))
        .route("/threads/{thread_id}/history", post(history))
        .route("/threads/{thread_id}/commands", post(protocol_v3))
        .route("/threads/{thread_id}/stream/events", post(protocol_v3))
}

async fn protocol_v3() -> ApiError {
    ApiError::not_implemented("protocol_v3_unsupported", "the v3 thread protocol is not supported; use the runs API")
}

/// Thread JSON with optional `include` fields (spec 3.3).
pub fn thread_json(t: &ThreadRow, include: &[String]) -> Value {
    let mut w = t.to_wire();
    for f in include {
        match f.as_str() {
            "error" => w.error = Some(t.last_error.clone().unwrap_or(Value::Null)),
            "config" => w.config = Some(t.last_config.clone().unwrap_or_else(|| json!({}))),
            "context" => w.context = Some(t.last_context.clone().unwrap_or_else(|| json!({}))),
            "ttl" => {
                w.ttl = Some(match (t.ttl_strategy, t.ttl_minutes) {
                    (Some(s), Some(m)) => json!({"strategy": s.as_str(), "ttl": m, "expires_at": t.expires_at.as_ref().map(fmt_ts)}),
                    _ => Value::Null,
                })
            }
            _ => {}
        }
    }
    serde_json::to_value(w).unwrap_or(Value::Null)
}

fn thread_id_of(raw: &str) -> ApiResult<Uuid> {
    parse_uuid("thread_id", raw)
}

async fn load(state: &AppState, id: Uuid) -> ApiResult<ThreadRow> {
    state.meta.get_thread(id).await?.ok_or_else(|| ApiError::thread_not_found(id))
}

/// Delete a thread with its runs, events, crons and checkpoints (spec 5.5). False when absent.
pub async fn delete_thread_fully(state: &AppState, id: Uuid) -> ApiResult<bool> {
    if state.meta.get_thread(id).await?.is_none() {
        return Ok(false);
    }
    state.runs.cancel_thread_runs(id, CancelReason::ThreadDeleted, Duration::from_secs(5)).await?;
    state.saver.delete_thread(&id.to_string()).await.map_err(ApiError::internal)?;
    Ok(state.meta.delete_thread(id).await?)
}

/// One TTL sweep (spec 5.9): up to `limit` expired non-busy threads are deleted or pruned to their
/// latest checkpoint (`keep_latest`, which then clears `expires_at`). Returns the number processed.
pub async fn sweep_expired_threads(state: &AppState, limit: u64) -> ApiResult<usize> {
    let mut n = 0;
    for t in state.meta.expired_threads(limit).await? {
        if state.meta.thread_busy(t.thread_id).await? {
            continue;
        }
        match t.ttl_strategy.unwrap_or_default() {
            TtlStrategy::Delete => {
                delete_thread_fully(state, t.thread_id).await?;
            }
            TtlStrategy::KeepLatest => {
                state.saver.prune(&[t.thread_id.to_string()], PruneStrategy::KeepLatest).await.map_err(ApiError::internal)?;
                state.meta.update_thread(t.thread_id, &ThreadPatch { clear_expiry: true, ..Default::default() }).await?;
            }
        }
        n += 1;
    }
    Ok(n)
}

fn default_ttl(state: &AppState) -> Option<(TtlStrategy, f64)> {
    let t = state.file.checkpointer.ttl.as_ref()?;
    t.default_ttl.map(|m| (t.strategy, m))
}

fn validate_ttl(minutes: f64) -> ApiResult<f64> {
    if minutes.is_finite() && minutes > 0.0 {
        Ok(minutes)
    } else {
        Err(ApiError::invalid_field("ttl", "ttl must be a positive number of minutes"))
    }
}

async fn create(State(state): State<AppState>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<ThreadCreate>) -> ApiResult<Response> {
    let thread_id = match &body.thread_id {
        Some(s) => parse_uuid("thread_id", s)?,
        None => Uuid::new_v4(),
    };
    let metadata = body.metadata.clone().unwrap_or_default();
    let steps = body.supersteps.clone().unwrap_or_default();
    if !steps.is_empty() {
        match metadata.get("graph_id").and_then(Value::as_str) {
            Some(g) if state.registry.contains(g) => {}
            _ => return Err(ApiError::unprocessable("graph_id_required", "supersteps need metadata.graph_id naming a registered graph").with_param("metadata.graph_id")),
        }
        for (i, s) in steps.iter().enumerate() {
            for (j, u) in s.updates.iter().enumerate() {
                if u.command.as_ref().is_some_and(|c| !c.is_null()) {
                    return Err(ApiError::unprocessable("supersteps_command_unsupported", "commands in supersteps are not supported").with_param(format!("supersteps[{i}].updates[{j}].command")));
                }
            }
        }
    }
    let mut row = ThreadRow::new(thread_id, metadata);
    let ttl = match &body.ttl {
        Some(t) => {
            let (s, m) = t.parts();
            Some((s, validate_ttl(m)?))
        }
        None => default_ttl(&state),
    };
    if let Some((s, m)) = ttl {
        row.ttl_strategy = Some(s);
        row.ttl_minutes = Some(m);
        row.expires_at = Some(crate::db::expiry(m));
    }
    let inserted = state.meta.create_thread(row, body.if_exists.unwrap_or(IfExists::Raise)).await.map_err(|e| match e {
        DbError::Conflict(m) => ApiError::conflict("thread_exists", m),
        other => other.into(),
    })?;
    let row = match inserted {
        Inserted::Existing(r) => return Ok(json_ok(&thread_json(&r, &[]))),
        Inserted::Created(r) => r,
    };
    if steps.is_empty() {
        return Ok(json_ok(&thread_json(&row, &[])));
    }
    let result: ApiResult<ThreadRow> = async {
        let g = graph_for_thread(&state, &row, Access::ThreadsUpdate, p.0.clone()).await?.ok_or_else(|| ApiError::unprocessable("graph_id_required", "metadata.graph_id is required"))?;
        let mut supersteps = Vec::new();
        for (i, s) in steps.iter().enumerate() {
            let mut ups = Vec::new();
            for (j, u) in s.updates.iter().enumerate() {
                let values = match &u.values {
                    Some(v) => Some(values_from_wire(v, &g.spec.message_keys, g.spec.wire, &format!("supersteps[{i}].updates[{j}].values"))?),
                    None => None,
                };
                ups.push(StateUpdate { values, as_node: u.as_node.clone() });
            }
            supersteps.push(ups);
        }
        g.graph.bulk_update_state(&RunConfig::thread(thread_id.to_string()), supersteps).await.map_err(from_graph_error)?;
        let (r, _) = refresh_thread_cache(&state, thread_id, &g, true).await?;
        r.ok_or_else(|| ApiError::thread_not_found(thread_id))
    }
    .await;
    match result {
        Ok(r) => Ok(json_ok(&thread_json(&r, &[]))),
        Err(e) => {
            // all-or-nothing: drop the half-initialised thread
            let _ = state.saver.delete_thread(&thread_id.to_string()).await;
            let _ = state.meta.delete_thread(thread_id).await;
            Err(e)
        }
    }
}

async fn get_one(State(state): State<AppState>, Path(id): Path<String>, RawQuery(q): RawQuery) -> ApiResult<Response> {
    let id = thread_id_of(&id)?;
    let q = QueryParams::parse(q.as_deref());
    let include = q.list("include", true);
    if let Some(bad) = include.iter().find(|f| !INCLUDE_FIELDS.contains(&f.as_str())) {
        return Err(ApiError::invalid_field("include", format!("unknown include field '{bad}'")));
    }
    Ok(json_ok(&thread_json(&load(&state, id).await?, &include)))
}

async fn update(State(state): State<AppState>, Path(id): Path<String>, headers: HeaderMap, JsonBody(body): JsonBody<ThreadUpdate>) -> ApiResult<Response> {
    let id = thread_id_of(&id)?;
    let ttl = match &body.ttl {
        Some(t) => {
            let (s, m) = t.parts();
            Some(Some((s, validate_ttl(m)?)))
        }
        None => None,
    };
    let row = state.meta.update_thread(id, &ThreadPatch { metadata: body.metadata, ttl, clear_expiry: false }).await?.ok_or_else(|| ApiError::thread_not_found(id))?;
    let minimal = headers.get_all("prefer").iter().filter_map(|v| v.to_str().ok()).any(|v| v.split(',').any(|p| p.trim().eq_ignore_ascii_case("return=minimal")));
    if minimal {
        return Ok(StatusCode::NO_CONTENT.into_response());
    }
    Ok(json_ok(&thread_json(&row, &[])))
}

async fn delete(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult<Response> {
    let id = thread_id_of(&id)?;
    if !delete_thread_fully(&state, id).await? {
        return Err(ApiError::thread_not_found(id));
    }
    Ok(StatusCode::NO_CONTENT.into_response())
}

fn filter_of(b: &ThreadSearch) -> ApiResult<ThreadFilter> {
    let ids = match &b.ids {
        Some(v) => Some(v.iter().map(|s| parse_uuid("ids", s)).collect::<ApiResult<Vec<_>>>()?),
        None => None,
    };
    Ok(ThreadFilter { metadata: b.metadata.clone(), values: b.values.clone(), ids, status: b.status })
}

async fn search(State(state): State<AppState>, JsonBody(body): JsonBody<ThreadSearch>) -> ApiResult<Response> {
    let (limit, offset) = limit_offset(body.limit, body.offset, 10)?;
    let sort_by = match &body.sort_by {
        None => ThreadSort::CreatedAt,
        Some(s) => ThreadSort::parse(s).ok_or_else(|| ApiError::invalid_field("sort_by", format!("unknown sort_by '{s}'")))?,
    };
    let select = check_select(&body.select, &SELECT_FIELDS)?;
    let extract: Vec<(String, String)> = match &body.extract {
        None => Vec::new(),
        Some(m) => {
            if m.len() > 10 {
                return Err(ApiError::invalid_field("extract", "at most 10 extract paths"));
            }
            m.iter().map(|(k, v)| v.as_str().map(|p| (k.clone(), p.to_string())).ok_or_else(|| ApiError::invalid_field(format!("extract.{k}"), "extract paths must be strings"))).collect::<ApiResult<_>>()?
        }
    };
    let q = ThreadQuery { filter: filter_of(&body)?, sort_by, order: body.sort_order.unwrap_or_default(), limit, offset };
    let page = state.meta.search_threads(&q).await?;
    let include: Vec<String> = select.iter().filter(|f| *f == "config" || *f == "context").cloned().collect();
    let items: Vec<Value> = page
        .rows
        .iter()
        .map(|r| {
            let full = thread_json(r, &include);
            let mut out = if select.is_empty() { full.clone() } else { project(full.clone(), &select) };
            if !extract.is_empty() {
                let ex: Map<String, Value> = extract.iter().map(|(alias, path)| (alias.clone(), dot_path(&full, path).cloned().unwrap_or(Value::Null))).collect();
                if let Value::Object(o) = &mut out {
                    o.insert("extracted".into(), Value::Object(ex));
                }
            }
            out
        })
        .collect();
    Ok(paged_response(items, page.total, offset))
}

async fn count(State(state): State<AppState>, JsonBody(body): JsonBody<ThreadSearch>) -> ApiResult<Response> {
    Ok(json_ok(&state.meta.count_threads(&filter_of(&body)?).await?))
}

async fn copy(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult<Response> {
    let id = thread_id_of(&id)?;
    let src = load(&state, id).await?;
    if state.meta.thread_busy(id).await? {
        return Err(ApiError::thread_busy(id));
    }
    let new_id = Uuid::new_v4();
    let row = ThreadRow::new(new_id, src.metadata.clone());
    state.meta.create_thread(row, IfExists::Raise).await?;
    if let Err(e) = state.saver.copy_thread(&id.to_string(), &new_id.to_string()).await {
        let _ = state.saver.delete_thread(&new_id.to_string()).await;
        let _ = state.meta.delete_thread(new_id).await;
        return Err(ApiError::internal(e));
    }
    let cache = ThreadStateCache { values: src.values.clone(), interrupts: src.interrupts.clone(), has_next: src.has_next, clear_error: true, error: src.last_error.clone() };
    let row = state.meta.set_thread_state(new_id, &cache).await?.ok_or_else(|| ApiError::thread_not_found(new_id))?;
    Ok(json_ok(&thread_json(&row, &[])))
}

async fn prune(State(state): State<AppState>, JsonBody(body): JsonBody<ThreadPrune>) -> ApiResult<Response> {
    let ids: Vec<Uuid> = body.thread_ids.iter().enumerate().map(|(i, s)| parse_uuid(&format!("thread_ids[{i}]"), s)).collect::<ApiResult<_>>()?;
    let strategy = body.strategy.unwrap_or(TtlStrategy::Delete);
    let mut pruned = 0u64;
    for id in ids {
        if state.meta.get_thread(id).await?.is_none() || state.meta.thread_busy(id).await? {
            continue;
        }
        match strategy {
            TtlStrategy::Delete => {
                if delete_thread_fully(&state, id).await? {
                    pruned += 1;
                }
            }
            TtlStrategy::KeepLatest => {
                state.saver.prune(&[id.to_string()], PruneStrategy::KeepLatest).await.map_err(ApiError::internal)?;
                pruned += 1;
            }
        }
    }
    Ok(json_ok(&json!({"pruned_count": pruned})))
}

async fn state_impl(state: &AppState, thread_id: Uuid, ckpt: Option<CheckpointIn>, subgraphs: bool, select: &[String], principal: Option<String>) -> ApiResult<Value> {
    let thread = load(state, thread_id).await?;
    check_checkpoint_thread(thread_id, ckpt.as_ref())?;
    let cfg = run_config(thread_id, ckpt.as_ref());
    let Some(g) = graph_for_thread(state, &thread, Access::ThreadsRead, principal).await? else {
        if let Some(cid) = &cfg.checkpoint_id {
            let probe = CheckpointConfig { thread_id: thread_id.to_string(), checkpoint_ns: cfg.checkpoint_ns.clone(), checkpoint_id: Some(cid.clone()) };
            if state.saver.get_tuple(&probe).await.map_err(ApiError::internal)?.is_none() {
                return Err(ApiError::not_found("checkpoint_not_found", format!("checkpoint {cid} not found")));
            }
        }
        return project_state(serde_json::to_value(empty_state(thread_id)).map_err(ApiError::internal)?, select);
    };
    let snap = g.graph.get_state(&cfg, subgraphs).await.map_err(from_graph_error)?;
    if let Some(cid) = &cfg.checkpoint_id {
        if snap.metadata.is_none() {
            return Err(ApiError::not_found("checkpoint_not_found", format!("checkpoint {cid} not found")));
        }
    }
    let mut ts = snapshot_to_wire(&snap, &g.spec);
    if snap.metadata.is_none() {
        ts.checkpoint.thread_id = thread_id.to_string();
    }
    project_state(serde_json::to_value(ts).map_err(ApiError::internal)?, select)
}

async fn get_state(State(state): State<AppState>, Path(id): Path<String>, RawQuery(q): RawQuery, Extension(p): Extension<Principal>) -> ApiResult<Response> {
    let id = thread_id_of(&id)?;
    let q = QueryParams::parse(q.as_deref());
    let v = state_impl(&state, id, None, q.bool("subgraphs")?.unwrap_or(false), &q.list("select", true), p.0).await?;
    Ok(json_ok(&v))
}

async fn get_state_by_id(State(state): State<AppState>, Path((id, cid)): Path<(String, String)>, RawQuery(q): RawQuery, Extension(p): Extension<Principal>) -> ApiResult<Response> {
    let id = thread_id_of(&id)?;
    let q = QueryParams::parse(q.as_deref());
    let ck = CheckpointIn { checkpoint_id: Some(cid), ..Default::default() };
    let v = state_impl(&state, id, Some(ck), q.bool("subgraphs")?.unwrap_or(false), &q.list("select", true), p.0).await?;
    Ok(json_ok(&v))
}

async fn get_state_at_checkpoint(State(state): State<AppState>, Path(id): Path<String>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<StateCheckpointBody>) -> ApiResult<Response> {
    let id = thread_id_of(&id)?;
    let v = state_impl(&state, id, body.checkpoint, body.subgraphs.unwrap_or(false), &body.select.unwrap_or_default(), p.0).await?;
    Ok(json_ok(&v))
}

async fn update_state(State(state): State<AppState>, Path(id): Path<String>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<StateUpdateBody>) -> ApiResult<Response> {
    let thread_id = thread_id_of(&id)?;
    let thread = load(&state, thread_id).await?;
    if state.meta.thread_busy(thread_id).await? {
        return Err(ApiError::thread_busy(thread_id));
    }
    let ckpt = body.checkpoint.clone().or_else(|| body.checkpoint_id.clone().map(|c| CheckpointIn { checkpoint_id: Some(c), ..Default::default() }));
    check_checkpoint_thread(thread_id, ckpt.as_ref())?;
    let cfg = run_config(thread_id, ckpt.as_ref());
    let g = graph_for_thread(&state, &thread, Access::ThreadsUpdate, p.0)
        .await?
        .ok_or_else(|| ApiError::unprocessable("graph_id_required", "the thread has no metadata.graph_id; create it with one or run it first").with_param("metadata.graph_id"))?;
    if let Some(cid) = &cfg.checkpoint_id {
        let probe = CheckpointConfig { thread_id: thread_id.to_string(), checkpoint_ns: cfg.checkpoint_ns.clone(), checkpoint_id: Some(cid.clone()) };
        if state.saver.get_tuple(&probe).await.map_err(ApiError::internal)?.is_none() {
            return Err(ApiError::not_found("checkpoint_not_found", format!("checkpoint {cid} not found")));
        }
    }
    let values = match &body.values {
        Some(v) => Some(values_from_wire(v, &g.spec.message_keys, g.spec.wire, "values")?),
        None => None,
    };
    let new_cfg = g.graph.update_state(&cfg, values, body.as_node.as_deref()).await.map_err(from_graph_error)?;
    let (_, snap) = refresh_thread_cache(&state, thread_id, &g, true).await?;
    let a = addr(&new_cfg);
    if new_cfg.checkpoint_ns.is_empty() {
        let ts = snapshot_to_wire(&snap, &g.spec);
        state.runs.thread_event(thread_id, ThreadEvent::StateUpdate { checkpoint: a.clone(), values: ts.values, next: ts.next });
    }
    Ok(json_ok(&json!({"checkpoint": a})))
}

async fn history(State(state): State<AppState>, Path(id): Path<String>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<HistoryBody>) -> ApiResult<Response> {
    let thread_id = thread_id_of(&id)?;
    let (limit, _) = limit_offset(body.limit, None, 10)?;
    let thread = load(&state, thread_id).await?;
    check_checkpoint_thread(thread_id, body.checkpoint.as_ref())?;
    let select = body.select.clone().unwrap_or_default();
    let Some(g) = graph_for_thread(&state, &thread, Access::ThreadsRead, p.0).await? else { return Ok(json_ok(&Vec::<Value>::new())) };
    let mut cfg = run_config(thread_id, body.checkpoint.as_ref());
    cfg.checkpoint_id = None;
    let before = match &body.before {
        None => None,
        Some(BeforeIn::Id(s)) => Some(RunConfig::thread(thread_id.to_string()).with_checkpoint_ns(cfg.checkpoint_ns.clone()).with_checkpoint_id(s.clone())),
        Some(BeforeIn::Checkpoint(c)) => {
            check_checkpoint_thread(thread_id, Some(c))?;
            let mut b = run_config(thread_id, Some(c));
            if c.checkpoint_ns.is_none() {
                b.checkpoint_ns = cfg.checkpoint_ns.clone();
            }
            Some(b)
        }
    };
    let snaps = g.graph.get_state_history(&cfg, body.metadata.as_ref(), before.as_ref(), Some(limit as usize)).await.map_err(from_graph_error)?;
    let mut out = Vec::with_capacity(snaps.len());
    for s in &snaps {
        out.push(project_state(serde_json::to_value(snapshot_to_wire(s, &g.spec)).map_err(ApiError::internal)?, &select)?);
    }
    Ok(json_ok(&out))
}
