//! Store routes (spec 8) over the configured `BaseStore` (TTL and refresh included).

use axum::extract::{RawQuery, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use warpra::{Item, ListNamespacesOptions, PutIndex, PutTtl, SearchOptions};
use serde_json::{json, Value};

use super::{json_ok, limit_offset, JsonBody};
use crate::error::{ApiError, ApiResult};
use crate::model::{IndexIn, StoreDelete, StoreItem, StoreNamespaces, StorePut, StoreSearch};
use crate::state::AppState;
use crate::util::{trunc_micros, QueryParams};

/// Routes of this group.
pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/store/items", get(get_item).put(put_item).delete(delete_item))
        .route("/store/items/search", post(search))
        .route("/store/namespaces", post(namespaces))
}

/// Namespace rules (spec 8): engine `validate_namespace` plus the reserved `nexura_lgs` root.
pub fn validate_namespace(ns: &[String], param: &str) -> ApiResult<()> {
    warpra::store::validate_namespace(ns).map_err(|e| ApiError::unprocessable("invalid_namespace", e.to_string().trim_start_matches("store error: ").to_string()).with_param(param))?;
    if ns[0] == "nexura_lgs" {
        return Err(ApiError::unprocessable("invalid_namespace", "Root label for namespace cannot be \"nexura_lgs\" (reserved).").with_param(param));
    }
    Ok(())
}

fn item_wire(i: &Item, score: Option<f64>) -> StoreItem {
    StoreItem {
        namespace: i.namespace.clone(),
        key: i.key.clone(),
        value: i.value.clone(),
        created_at: trunc_micros(i.created_at),
        updated_at: trunc_micros(i.updated_at),
        score,
    }
}

fn store_err(e: warpra::GraphError) -> ApiError {
    ApiError::internal(e)
}

async fn put_item(State(state): State<AppState>, JsonBody(body): JsonBody<StorePut>) -> ApiResult<Response> {
    validate_namespace(&body.namespace, "namespace")?;
    let key = body.key.filter(|k| !k.is_empty()).ok_or_else(|| ApiError::invalid_field("key", "key is required"))?;
    let value = match body.value {
        Some(v @ Value::Object(_)) => v,
        _ => return Err(ApiError::invalid_field("value", "value must be a JSON object")),
    };
    let index = match body.index {
        None | Some(IndexIn::Flag(true)) => None,
        Some(IndexIn::Flag(false)) => Some(PutIndex::Disabled),
        Some(IndexIn::Fields(f)) => Some(PutIndex::Fields(f)),
    };
    let ttl = match body.ttl {
        None => PutTtl::Default,
        Some(m) if m.is_finite() && m >= 0.0 => PutTtl::Minutes(m),
        Some(_) => return Err(ApiError::invalid_field("ttl", "ttl must be a non-negative number of minutes")),
    };
    state.store.put_with_ttl(&body.namespace, &key, value, index, ttl).await.map_err(store_err)?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn get_item(State(state): State<AppState>, RawQuery(q): RawQuery) -> ApiResult<Response> {
    let q = QueryParams::parse(q.as_deref());
    let ns: Vec<String> = match q.first("namespace") {
        Some(s) => s.split('.').map(String::from).collect(),
        None => return Err(ApiError::invalid_field("namespace", "namespace is required")),
    };
    if ns.iter().any(String::is_empty) {
        return Err(ApiError::unprocessable("invalid_namespace", "namespace labels must be non-empty").with_param("namespace"));
    }
    let key = q.first("key").ok_or_else(|| ApiError::invalid_field("key", "key is required"))?.to_string();
    let refresh = q.bool("refresh_ttl")?;
    let item = state.store.get_with_refresh(&ns, &key, refresh).await.map_err(store_err)?;
    match item {
        Some(i) => Ok(json_ok(&item_wire(&i, None))),
        None => Ok(json_ok(&Value::Null)),
    }
}

async fn delete_item(State(state): State<AppState>, JsonBody(body): JsonBody<StoreDelete>) -> ApiResult<Response> {
    if body.namespace.is_empty() || body.namespace.iter().any(String::is_empty) {
        return Err(ApiError::unprocessable("invalid_namespace", "namespace must be a non-empty list of non-empty labels").with_param("namespace"));
    }
    let key = body.key.ok_or_else(|| ApiError::invalid_field("key", "key is required"))?;
    state.store.delete(&body.namespace, &key).await.map_err(store_err)?;
    Ok(StatusCode::NO_CONTENT.into_response())
}

async fn search(State(state): State<AppState>, JsonBody(body): JsonBody<StoreSearch>) -> ApiResult<Response> {
    let (limit, offset) = limit_offset(body.limit, body.offset, 10)?;
    let prefix = body.namespace_prefix.unwrap_or_default();
    // without a configured index the query is ignored and no score is returned (spec 8)
    let semantic = body.query.is_some() && state.file.store.index.is_some();
    let opts = SearchOptions { filter: body.filter, query: if semantic { body.query } else { None }, limit: limit as usize, offset: offset as usize };
    let items = state.store.search_with_refresh(&prefix, opts, body.refresh_ttl).await.map_err(store_err)?;
    let out: Vec<StoreItem> = items.iter().map(|s| item_wire(&s.item, if semantic { s.score } else { None })).collect();
    Ok(json_ok(&json!({"items": out})))
}

async fn namespaces(State(state): State<AppState>, JsonBody(body): JsonBody<StoreNamespaces>) -> ApiResult<Response> {
    let (limit, offset) = limit_offset(body.limit, body.offset, 100)?;
    let max_depth = match body.max_depth {
        None => None,
        Some(d) if d >= 1 => Some(d as usize),
        Some(_) => return Err(ApiError::invalid_field("max_depth", "max_depth must be >= 1")),
    };
    let opts = ListNamespacesOptions { prefix: body.prefix, suffix: body.suffix, max_depth, limit: limit as usize, offset: offset as usize };
    let ns = state.store.list_namespaces(opts).await.map_err(store_err)?;
    Ok(json_ok(&json!({"namespaces": ns})))
}
