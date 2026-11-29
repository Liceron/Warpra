//! Assistants (spec 4).

use axum::extract::{Path, RawQuery, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Router};
use serde_json::{json, Map, Value};
use uuid::Uuid;

use super::{check_select, json_ok, limit_offset, page_response, JsonBody};
use crate::auth::Principal;
use crate::db::{AssistantFilter, AssistantPatch, AssistantQuery, AssistantRow, AssistantSort, SetVersion, ThreadFilter, ThreadQuery};
use crate::error::{ApiError, ApiResult};
use crate::model::{AssistantCreate, AssistantLatestBody, AssistantSearch, AssistantUpdate, AssistantVersionsBody, ConfigIn, GraphSchemaOut, IfExists, SortOrder};
use crate::queue::CancelReason;
use crate::registry::Access;
use crate::state::AppState;
use crate::threads::build_graph;
use crate::util::{default_assistant_id, now, parse_uuid, QueryParams};

/// `AssistantSelectField`.
pub const SELECT_FIELDS: [&str; 10] = ["assistant_id", "graph_id", "name", "description", "config", "context", "created_at", "updated_at", "metadata", "version"];

/// Routes of this group.
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/assistants", post(create))
        .route("/assistants/search", post(search))
        .route("/assistants/count", post(count))
        .route("/assistants/{assistant_id}", get(get_one).patch(update).delete(delete))
        .route("/assistants/{assistant_id}/versions", post(versions))
        .route("/assistants/{assistant_id}/latest", post(set_latest))
        .route("/assistants/{assistant_id}/graph", get(graph))
        .route("/assistants/{assistant_id}/schemas", get(schemas))
        .route("/assistants/{assistant_id}/subgraphs", get(subgraphs))
        .route("/assistants/{assistant_id}/subgraphs/{namespace}", get(subgraphs_ns))
}

/// The default assistant row of a graph (spec 4.1).
pub fn default_assistant_row(graph_id: &str, description: Option<String>) -> AssistantRow {
    let t = now();
    let mut metadata = Map::new();
    metadata.insert("created_by".into(), Value::String("system".into()));
    AssistantRow {
        assistant_id: default_assistant_id(graph_id),
        graph_id: graph_id.to_string(),
        name: graph_id.to_string(),
        description,
        config: json!({}),
        context: json!({}),
        metadata,
        version: 1,
        is_default: true,
        created_at: t,
        updated_at: t,
    }
}

/// Upsert every registered graph's default assistant (spec 4.1; startup step 4).
pub async fn upsert_defaults(state: &AppState) -> Result<(), crate::db::DbError> {
    for id in state.registry.ids() {
        let desc = state.registry.get(&id).and_then(|g| g.description.clone());
        state.meta.upsert_default_assistant(default_assistant_row(&id, desc)).await?;
    }
    Ok(())
}

/// Resolve a path `assistant_id`: a UUID, or a registered graph id (its default assistant); 422 otherwise.
pub async fn resolve_path(state: &AppState, raw: &str) -> ApiResult<AssistantRow> {
    if Uuid::parse_str(raw).is_err() && !state.registry.contains(raw) {
        return Err(ApiError::invalid_uuid("assistant_id"));
    }
    state.resolve_assistant(raw).await
}

/// Validate a request config (spec 3.1 / 11.3) and return the stored JSON form.
pub fn validate_config(state: &AppState, graph_id: &str, config: Option<ConfigIn>, context: Option<Map<String, Value>>) -> ApiResult<(Value, Value)> {
    let mut cfg = config.unwrap_or_default();
    if cfg.recursion_limit == Some(0) {
        return Err(ApiError::invalid_field("config.recursion_limit", "recursion_limit must be >= 1"));
    }
    let mut configurable = cfg.configurable.take().unwrap_or_default();
    state.deny.sanitize(&mut configurable, context.as_ref(), "config.configurable", "context")?;
    if let Some(p) = state.registry.get(graph_id).and_then(|g| g.policy.as_ref()) {
        p.check(&configurable)?;
    }
    if !configurable.is_empty() {
        cfg.configurable = Some(configurable);
    }
    let cfg_v = serde_json::to_value(&cfg).map_err(ApiError::internal)?;
    Ok((cfg_v, Value::Object(context.unwrap_or_default())))
}

fn require_graph(state: &AppState, graph_id: &str) -> ApiResult<()> {
    if state.registry.contains(graph_id) {
        Ok(())
    } else {
        Err(ApiError::not_found("graph_not_found", format!("graph '{graph_id}' is not registered")))
    }
}

fn wire(a: &AssistantRow) -> Value {
    serde_json::to_value(a.to_wire()).unwrap_or(Value::Null)
}

async fn get_one(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult<Response> {
    Ok(json_ok(&resolve_path(&state, &id).await?.to_wire()))
}

async fn create(State(state): State<AppState>, JsonBody(body): JsonBody<AssistantCreate>) -> ApiResult<Response> {
    let graph_id = body.graph_id.clone().ok_or_else(|| ApiError::invalid_field("graph_id", "graph_id is required"))?;
    require_graph(&state, &graph_id)?;
    let assistant_id = match &body.assistant_id {
        Some(s) => parse_uuid("assistant_id", s)?,
        None => Uuid::new_v4(),
    };
    let (config, context) = validate_config(&state, &graph_id, body.config, body.context)?;
    let t = now();
    let row = AssistantRow {
        assistant_id,
        graph_id,
        name: body.name.unwrap_or_else(|| "Untitled".into()),
        description: body.description,
        config,
        context,
        metadata: body.metadata.unwrap_or_default(),
        version: 1,
        is_default: false,
        created_at: t,
        updated_at: t,
    };
    let out = state.meta.create_assistant(row, body.if_exists.unwrap_or(IfExists::Raise)).await.map_err(|e| match e {
        crate::db::DbError::Conflict(m) => ApiError::conflict("assistant_exists", m),
        other => other.into(),
    })?;
    Ok(json_ok(&out.into_inner().to_wire()))
}

async fn update(State(state): State<AppState>, Path(id): Path<String>, JsonBody(body): JsonBody<AssistantUpdate>) -> ApiResult<Response> {
    let cur = resolve_path(&state, &id).await?;
    let graph_id = body.graph_id.clone().unwrap_or_else(|| cur.graph_id.clone());
    if body.graph_id.is_some() {
        require_graph(&state, &graph_id)?;
    }
    let (config, context) = if body.config.is_some() || body.context.is_some() {
        let (c, x) = validate_config(&state, &graph_id, body.config.clone(), body.context.clone())?;
        (body.config.is_some().then_some(c), body.context.is_some().then_some(x))
    } else {
        (None, None)
    };
    let patch = AssistantPatch { graph_id: body.graph_id, config, context, metadata: body.metadata, name: body.name, description: body.description };
    let row = state.meta.update_assistant(cur.assistant_id, &patch).await?.ok_or_else(|| ApiError::assistant_not_found(cur.assistant_id))?;
    Ok(json_ok(&row.to_wire()))
}

async fn delete(State(state): State<AppState>, Path(id): Path<String>, RawQuery(q): RawQuery) -> ApiResult<Response> {
    let q = QueryParams::parse(q.as_deref());
    let cur = resolve_path(&state, &id).await?;
    if cur.is_default {
        return Err(ApiError::conflict("default_assistant", "default assistants cannot be deleted (they are recreated at startup)"));
    }
    state.runs.cancel_assistant_runs(cur.assistant_id, CancelReason::AssistantDeleted).await?;
    if q.bool("delete_threads")?.unwrap_or(false) {
        let mut filter = ThreadFilter::default();
        let mut m = Map::new();
        m.insert("assistant_id".into(), Value::String(cur.assistant_id.to_string()));
        filter.metadata = Some(m);
        loop {
            let page = state.meta.search_threads(&ThreadQuery { filter: filter.clone(), sort_by: Default::default(), order: SortOrder::Asc, limit: 1000, offset: 0 }).await?;
            if page.rows.is_empty() {
                break;
            }
            for t in page.rows {
                crate::api::threads::delete_thread_fully(&state, t.thread_id).await?;
            }
        }
    }
    if !state.meta.delete_assistant(cur.assistant_id).await? {
        return Err(ApiError::assistant_not_found(cur.assistant_id));
    }
    Ok(StatusCode::NO_CONTENT.into_response())
}

fn filter_of(b: &AssistantSearch) -> AssistantFilter {
    AssistantFilter { metadata: b.metadata.clone(), graph_id: b.graph_id.clone(), name: b.name.clone() }
}

async fn search(State(state): State<AppState>, JsonBody(body): JsonBody<AssistantSearch>) -> ApiResult<Response> {
    let (limit, offset) = limit_offset(body.limit, body.offset, 10)?;
    let sort_by = match &body.sort_by {
        None => AssistantSort::CreatedAt,
        Some(s) => AssistantSort::parse(s).ok_or_else(|| ApiError::invalid_field("sort_by", format!("unknown sort_by '{s}'")))?,
    };
    let select = check_select(&body.select, &SELECT_FIELDS)?;
    let q = AssistantQuery { filter: filter_of(&body), sort_by, order: body.sort_order.unwrap_or_default(), limit, offset };
    let page = state.meta.search_assistants(&q).await?;
    Ok(page_response(page, offset, wire, &select))
}

async fn count(State(state): State<AppState>, JsonBody(body): JsonBody<AssistantSearch>) -> ApiResult<Response> {
    Ok(json_ok(&state.meta.count_assistants(&filter_of(&body)).await?))
}

async fn versions(State(state): State<AppState>, Path(id): Path<String>, JsonBody(body): JsonBody<AssistantVersionsBody>) -> ApiResult<Response> {
    let (limit, offset) = limit_offset(body.limit, body.offset, 10)?;
    let cur = resolve_path(&state, &id).await?;
    let rows = state.meta.list_assistant_versions(cur.assistant_id, body.metadata.as_ref(), limit, offset).await?.ok_or_else(|| ApiError::assistant_not_found(cur.assistant_id))?;
    let out: Vec<_> = rows.iter().map(|r| r.to_wire()).collect();
    Ok(json_ok(&out))
}

async fn set_latest(State(state): State<AppState>, Path(id): Path<String>, JsonBody(body): JsonBody<AssistantLatestBody>) -> ApiResult<Response> {
    let version = body.version.ok_or_else(|| ApiError::invalid_field("version", "version is required"))?;
    let cur = resolve_path(&state, &id).await?;
    match state.meta.set_assistant_version(cur.assistant_id, version).await? {
        SetVersion::Done(r) => Ok(json_ok(&r.to_wire())),
        SetVersion::NoAssistant => Err(ApiError::assistant_not_found(cur.assistant_id)),
        SetVersion::NoVersion => Err(ApiError::not_found("version_not_found", format!("assistant {} has no version {version}", cur.assistant_id))),
    }
}

/// `xray` query value (spec 3.11): `true` = unlimited depth, `false` / `0` = none, `n` = n levels.
fn xray_depth(q: &QueryParams) -> ApiResult<Option<u32>> {
    let Some(x) = q.first("xray") else { return Ok(None) };
    match x.to_ascii_lowercase().as_str() {
        "true" => Ok(Some(u32::MAX)),
        "false" => Ok(None),
        n => match n.parse::<i64>() {
            Ok(v) if v <= 0 => Ok(None),
            Ok(v) => Ok(Some(v.min(u32::MAX as i64) as u32)),
            Err(_) => Err(ApiError::invalid_field("xray", "xray must be a boolean or an integer")),
        },
    }
}

async fn graph(State(state): State<AppState>, Path(id): Path<String>, RawQuery(q): RawQuery, Extension(p): Extension<Principal>) -> ApiResult<Response> {
    let q = QueryParams::parse(q.as_deref());
    let xray = xray_depth(&q)?;
    let a = resolve_path(&state, &id).await?;
    let g = build_graph(&state, &a.graph_id, Some(&a), Access::AssistantsRead, p.0, Map::new()).await?;
    Ok(json_ok(&g.graph.get_graph(xray).to_value()))
}

/// GraphSchema of a compiled graph: registered schemas win, else the engine's (spec 4.6).
fn schema_out(graph_id: &str, registered: Option<&crate::registry::GraphSchemas>, g: &warpra::Pregel) -> GraphSchemaOut {
    match registered {
        Some(s) => GraphSchemaOut {
            graph_id: graph_id.to_string(),
            input_schema: s.input.clone(),
            output_schema: s.output.clone(),
            state_schema: s.state.clone(),
            config_schema: s.config.clone(),
            context_schema: s.context.clone(),
        },
        None => {
            let s = g.schemas();
            GraphSchemaOut { graph_id: graph_id.to_string(), input_schema: s.input, output_schema: s.output, state_schema: s.state, config_schema: s.config, context_schema: s.context }
        }
    }
}

async fn schemas(State(state): State<AppState>, Path(id): Path<String>, Extension(p): Extension<Principal>) -> ApiResult<Response> {
    let a = resolve_path(&state, &id).await?;
    require_graph(&state, &a.graph_id)?;
    if state.registry.get(&a.graph_id).is_some_and(|g| g.schemas.is_some()) {
        return Ok(json_ok(&state.registry.schemas(&a.graph_id)));
    }
    let g = build_graph(&state, &a.graph_id, Some(&a), Access::AssistantsRead, p.0, Map::new()).await?;
    Ok(json_ok(&schema_out(&a.graph_id, None, &g.graph)))
}

async fn subgraphs_impl(state: AppState, id: String, ns: Option<String>, q: Option<String>, principal: Option<String>) -> ApiResult<Response> {
    let q = QueryParams::parse(q.as_deref());
    let recurse = q.bool("recurse")?.unwrap_or(false);
    let a = resolve_path(&state, &id).await?;
    require_graph(&state, &a.graph_id)?;
    let g = build_graph(&state, &a.graph_id, Some(&a), Access::AssistantsRead, principal, Map::new()).await?;
    let all = g.graph.get_subgraphs(None, true);
    let selected: Vec<&(String, warpra::Pregel)> = match &ns {
        None => all.iter().filter(|(n, _)| recurse || !n.contains('|')).collect(),
        Some(target) => {
            let v: Vec<_> = all.iter().filter(|(n, _)| n == target || (recurse && n.starts_with(&format!("{target}|")))).collect();
            if v.is_empty() {
                return Err(ApiError::not_found("subgraph_not_found", format!("graph '{}' has no subgraph '{target}'", a.graph_id)));
            }
            v
        }
    };
    let mut out = Map::new();
    for (n, sub) in selected {
        out.insert(n.clone(), serde_json::to_value(schema_out(&a.graph_id, None, sub)).map_err(ApiError::internal)?);
    }
    Ok(json_ok(&Value::Object(out)))
}

async fn subgraphs(State(state): State<AppState>, Path(id): Path<String>, RawQuery(q): RawQuery, Extension(p): Extension<Principal>) -> ApiResult<Response> {
    subgraphs_impl(state, id, None, q, p.0).await
}

async fn subgraphs_ns(State(state): State<AppState>, Path((id, ns)): Path<(String, String)>, RawQuery(q): RawQuery, Extension(p): Extension<Principal>) -> ApiResult<Response> {
    subgraphs_impl(state, id, Some(ns), q, p.0).await
}
