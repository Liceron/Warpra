//! Cron routes (spec 9.2).

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{patch, post};
use axum::{Extension, Router};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use uuid::Uuid;

use super::{check_select, json_ok, limit_offset, page_response, JsonBody};
use crate::auth::Principal;
use crate::cron::{next_run_date, CronFilter, CronSchedule, CronSort, CronStore};
use crate::db::CronRow;
use crate::error::{ApiError, ApiResult};
use crate::model::{double_option, ConfigIn, Cron, CronCreate, NodesIn, RunCreate, SortOrder, StreamModeIn};
use crate::runs::{prepare, RouteKind};
use crate::state::AppState;
use crate::util::{now, parse_ts, parse_uuid};
use crate::webhook::redact_url;

/// `CronSelectField`.
pub const SELECT_FIELDS: [&str; 14] =
    ["cron_id", "assistant_id", "thread_id", "on_run_completed", "end_time", "schedule", "timezone", "created_at", "updated_at", "payload", "user_id", "next_run_date", "metadata", "enabled"];

/// Routes of this group.
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/threads/{thread_id}/runs/crons", post(create_for_thread))
        .route("/runs/crons", post(create))
        .route("/runs/crons/search", post(search))
        .route("/runs/crons/count", post(count))
        .route("/runs/crons/{cron_id}", patch(update).delete(delete))
}

fn store(state: &AppState) -> ApiResult<Arc<dyn CronStore>> {
    state.cron_store.clone().ok_or_else(|| ApiError::not_implemented("crons_unavailable", "crons are not configured on this server"))
}

/// Wire object (spec 3.8); the webhook in the payload is redacted.
pub fn cron_json(c: &CronRow) -> Value {
    let mut payload = c.payload.clone();
    if let Some(w) = payload.get("webhook").and_then(Value::as_str).map(String::from) {
        payload["webhook"] = redact_url(&w).map(Value::String).unwrap_or(Value::Null);
    }
    let w = Cron {
        cron_id: c.cron_id,
        assistant_id: c.assistant_id,
        thread_id: c.thread_id,
        on_run_completed: c.on_run_completed.clone(),
        end_time: c.end_time,
        schedule: c.schedule.clone(),
        timezone: c.timezone.clone(),
        created_at: c.created_at,
        updated_at: c.updated_at,
        payload,
        user_id: c.user_id.clone(),
        next_run_date: c.next_run_date,
        metadata: c.metadata.clone(),
        enabled: c.enabled,
    };
    serde_json::to_value(w).unwrap_or(Value::Null)
}

fn to_value<T: serde::Serialize>(v: &Option<T>) -> Value {
    v.as_ref().and_then(|x| serde_json::to_value(x).ok()).unwrap_or(Value::Null)
}

/// The stored run fields of a cron (spec 9.2 `payload`).
fn payload_of(b: &CronCreate, assistant_id: &str) -> Value {
    json!({
        "assistant_id": assistant_id,
        "input": b.input,
        "config": to_value(&b.config),
        "context": b.context,
        "checkpoint_during": b.checkpoint_during,
        "interrupt_before": to_value(&b.interrupt_before),
        "interrupt_after": to_value(&b.interrupt_after),
        "webhook": b.webhook,
        "multitask_strategy": to_value(&b.multitask_strategy),
        "stream_mode": to_value(&b.stream_mode),
        "stream_subgraphs": b.stream_subgraphs,
        "stream_resumable": b.stream_resumable,
        "durability": b.durability,
        "schedule": b.schedule,
    })
}

/// Validate a payload exactly like a run request (spec 9.2: assistant, deny-list, webhook, modes).
async fn validate_payload(state: &AppState, principal: Option<String>, payload: &Value, thread: Option<Uuid>) -> ApiResult<()> {
    let mut body: RunCreate = serde_json::from_value(payload.clone()).map_err(|e| ApiError::invalid_field("payload", e.to_string()))?;
    if thread.is_none() {
        body.multitask_strategy = None;
    }
    prepare(state, principal, body, thread, RouteKind::Background, "").await.map(|_| ())
}

fn parse_end_time(s: &str) -> ApiResult<chrono::DateTime<chrono::Utc>> {
    parse_ts(s).ok_or_else(|| ApiError::invalid_field("end_time", "end_time must be an RFC 3339 timestamp"))
}

async fn create_impl(state: AppState, principal: Option<String>, body: CronCreate, thread: Option<Uuid>) -> ApiResult<Response> {
    let store = store(&state)?;
    let schedule = body.schedule.clone().ok_or_else(|| ApiError::invalid_field("schedule", "schedule is required"))?;
    CronSchedule::parse(&schedule, body.timezone.as_deref())?;
    let raw = body.assistant_id.clone().ok_or_else(|| ApiError::invalid_field("assistant_id", "assistant_id is required"))?;
    let assistant = state.resolve_assistant(&raw).await?;
    if let Some(t) = thread {
        if state.meta.get_thread(t).await?.is_none() {
            return Err(ApiError::thread_not_found(t));
        }
    }
    let on_run_completed = match (&body.on_run_completed, thread) {
        (Some(s), None) if s == "delete" || s == "keep" => Some(s.clone()),
        (Some(_), None) => return Err(ApiError::invalid_field("on_run_completed", "on_run_completed must be delete or keep")),
        (Some(_), Some(_)) => return Err(ApiError::invalid_field("on_run_completed", "on_run_completed is only valid for stateless crons")),
        (None, None) => Some("delete".into()),
        (None, Some(_)) => None,
    };
    let end_time = body.end_time.as_deref().map(parse_end_time).transpose()?;
    let payload = payload_of(&body, &assistant.assistant_id.to_string());
    validate_payload(&state, principal.clone(), &payload, thread).await?;
    let t = now();
    let mut row = CronRow {
        cron_id: Uuid::new_v4(),
        assistant_id: assistant.assistant_id,
        thread_id: thread,
        schedule,
        timezone: body.timezone.clone(),
        end_time,
        enabled: body.enabled.unwrap_or(true),
        payload,
        metadata: Value::Object(body.metadata.clone().unwrap_or_default()),
        on_run_completed,
        user_id: principal,
        next_run_date: None,
        created_at: t,
        updated_at: t,
    };
    row.next_run_date = next_run_date(&row, t);
    let row = store.create_cron(row, state.settings.max_crons).await?;
    Ok(json_ok(&cron_json(&row)))
}

async fn create_for_thread(State(state): State<AppState>, Path(tid): Path<String>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<CronCreate>) -> ApiResult<Response> {
    let tid = parse_uuid("thread_id", &tid)?;
    create_impl(state, p.0, body, Some(tid)).await
}

async fn create(State(state): State<AppState>, Extension(p): Extension<Principal>, JsonBody(body): JsonBody<CronCreate>) -> ApiResult<Response> {
    create_impl(state, p.0, body, None).await
}

/// `PATCH /runs/crons/{cron_id}` body (`CronUpdate`).
#[derive(Debug, Default, Deserialize)]
struct CronUpdate {
    #[serde(default)]
    schedule: Option<String>,
    #[serde(default, deserialize_with = "double_option")]
    timezone: Option<Option<String>>,
    #[serde(default, deserialize_with = "double_option")]
    end_time: Option<Option<String>>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
    #[serde(default)]
    config: Option<ConfigIn>,
    #[serde(default)]
    context: Option<Map<String, Value>>,
    #[serde(default)]
    webhook: Option<String>,
    #[serde(default)]
    interrupt_before: Option<NodesIn>,
    #[serde(default)]
    interrupt_after: Option<NodesIn>,
    #[serde(default)]
    on_run_completed: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    stream_mode: Option<StreamModeIn>,
    #[serde(default)]
    stream_subgraphs: Option<bool>,
    #[serde(default)]
    stream_resumable: Option<bool>,
    #[serde(default)]
    durability: Option<String>,
}

async fn update(State(state): State<AppState>, Path(id): Path<String>, Extension(p): Extension<Principal>, JsonBody(b): JsonBody<CronUpdate>) -> ApiResult<Response> {
    let store = store(&state)?;
    let id = parse_uuid("cron_id", &id)?;
    let mut c = store.get_cron(id).await?.ok_or_else(|| ApiError::not_found("cron_not_found", format!("cron {id} not found")))?;
    let mut reschedule = false;
    if let Some(s) = &b.schedule {
        c.schedule = s.clone();
        c.payload["schedule"] = json!(s);
        reschedule = true;
    }
    if let Some(tz) = &b.timezone {
        c.timezone = tz.clone();
        reschedule = true;
    }
    CronSchedule::parse(&c.schedule, c.timezone.as_deref())?;
    if let Some(e) = &b.end_time {
        c.end_time = e.as_deref().map(parse_end_time).transpose()?;
        reschedule = true;
    }
    if let Some(en) = b.enabled {
        c.enabled = en;
        reschedule = true;
    }
    if let Some(o) = &b.on_run_completed {
        if c.thread_id.is_some() {
            return Err(ApiError::invalid_field("on_run_completed", "on_run_completed is only valid for stateless crons"));
        }
        if o != "delete" && o != "keep" {
            return Err(ApiError::invalid_field("on_run_completed", "on_run_completed must be delete or keep"));
        }
        c.on_run_completed = Some(o.clone());
    }
    if let Some(m) = &b.metadata {
        c.metadata = Value::Object(m.clone());
    }
    let pl = c.payload.as_object_mut().expect("payload is an object");
    let set = |pl: &mut Map<String, Value>, k: &str, v: Value| {
        pl.insert(k.into(), v);
    };
    if let Some(v) = &b.input {
        set(pl, "input", v.clone());
    }
    if b.config.is_some() {
        set(pl, "config", to_value(&b.config));
    }
    if let Some(v) = &b.context {
        set(pl, "context", Value::Object(v.clone()));
    }
    if let Some(v) = &b.webhook {
        set(pl, "webhook", json!(v));
    }
    if b.interrupt_before.is_some() {
        set(pl, "interrupt_before", to_value(&b.interrupt_before));
    }
    if b.interrupt_after.is_some() {
        set(pl, "interrupt_after", to_value(&b.interrupt_after));
    }
    if b.stream_mode.is_some() {
        set(pl, "stream_mode", to_value(&b.stream_mode));
    }
    if let Some(v) = b.stream_subgraphs {
        set(pl, "stream_subgraphs", json!(v));
    }
    if let Some(v) = b.stream_resumable {
        set(pl, "stream_resumable", json!(v));
    }
    if let Some(v) = &b.durability {
        set(pl, "durability", json!(v));
    }
    validate_payload(&state, p.0, &c.payload, c.thread_id).await?;
    if reschedule {
        c.next_run_date = next_run_date(&c, now());
    }
    let row = store.update_cron(&c).await?.ok_or_else(|| ApiError::not_found("cron_not_found", format!("cron {id} not found")))?;
    Ok(json_ok(&cron_json(&row)))
}

async fn delete(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult<Response> {
    let store = store(&state)?;
    let id = parse_uuid("cron_id", &id)?;
    if !store.delete_cron(id).await? {
        return Err(ApiError::not_found("cron_not_found", format!("cron {id} not found")));
    }
    Ok(StatusCode::NO_CONTENT.into_response())
}

/// `POST /runs/crons/search` and `/count` body.
#[derive(Debug, Default, Deserialize)]
struct CronSearch {
    #[serde(default)]
    assistant_id: Option<String>,
    #[serde(default)]
    thread_id: Option<String>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    metadata: Option<Map<String, Value>>,
    #[serde(default)]
    limit: Option<i64>,
    #[serde(default)]
    offset: Option<i64>,
    #[serde(default)]
    sort_by: Option<String>,
    #[serde(default)]
    sort_order: Option<SortOrder>,
    #[serde(default)]
    select: Option<Vec<String>>,
}

async fn filter_of(state: &AppState, b: &CronSearch) -> ApiResult<CronFilter> {
    let assistant_id = match &b.assistant_id {
        Some(a) => Some(state.resolve_assistant(a).await.map(|r| r.assistant_id).or_else(|e| if e.status == StatusCode::NOT_FOUND { parse_uuid("assistant_id", a) } else { Err(e) })?),
        None => None,
    };
    let thread_id = b.thread_id.as_deref().map(|t| parse_uuid("thread_id", t)).transpose()?;
    Ok(CronFilter { assistant_id, thread_id, enabled: b.enabled, metadata: b.metadata.clone() })
}

async fn search(State(state): State<AppState>, JsonBody(b): JsonBody<CronSearch>) -> ApiResult<Response> {
    let store = store(&state)?;
    let (limit, offset) = limit_offset(b.limit, b.offset, 10)?;
    let sort = match &b.sort_by {
        None => CronSort::CreatedAt,
        Some(s) => CronSort::parse(s).ok_or_else(|| ApiError::invalid_field("sort_by", format!("unknown sort_by '{s}'")))?,
    };
    let mut allowed: Vec<&str> = SELECT_FIELDS.to_vec();
    allowed.push("now");
    let select = check_select(&b.select, &allowed)?;
    let f = filter_of(&state, &b).await?;
    let page = store.search_crons(&f, sort, b.sort_order.unwrap_or_default(), limit, offset).await?;
    let wants_now = select.iter().any(|s| s == "now");
    let ts = crate::util::fmt_ts(&now());
    Ok(page_response(
        page,
        offset,
        |c| {
            let mut v = cron_json(c);
            if wants_now {
                v["now"] = json!(ts);
            }
            v
        },
        &select,
    ))
}

async fn count(State(state): State<AppState>, JsonBody(b): JsonBody<CronSearch>) -> ApiResult<Response> {
    let store = store(&state)?;
    let f = filter_of(&state, &b).await?;
    Ok(json_ok(&store.count_crons(&f).await?))
}
