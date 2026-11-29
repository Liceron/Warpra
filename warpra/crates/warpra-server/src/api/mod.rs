//! HTTP routes. Each module returns a `Router<AppState>` for one route group; [`router`] assembles
//! them with the middleware stack (request id, drain guard, auth, CORS, mount prefix).

pub mod assistants;
pub mod crons;
pub mod meta;
pub mod runs;
pub mod store;
pub mod threads;

use axum::body::Bytes;
use axum::extract::{FromRequest, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::auth::{auth_middleware, cors_layer, Authenticator};
use crate::config::ConfigError;
use crate::error::ApiError;
use crate::model::Page;
use crate::state::AppState;

/// Maximum request body (spec 2.3).
pub const MAX_BODY_BYTES: usize = 25 * 1024 * 1024;

/// Parse a request body: empty or `null` = `{}` (bodiless POSTs), malformed JSON = 400, a field with the
/// wrong type / enum value = 422 with `param` naming it.
pub fn parse_body<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, ApiError> {
    let v: Value = if bytes.iter().all(u8::is_ascii_whitespace) {
        Value::Object(Default::default())
    } else {
        serde_json::from_slice(bytes).map_err(|e| ApiError::bad_request("malformed_json", format!("request body is not valid JSON: {e}")))?
    };
    let v = if v.is_null() { Value::Object(Default::default()) } else { v };
    serde_path_to_error::deserialize(v).map_err(|e| {
        let path = e.path().to_string();
        let param = if path == "." || path.is_empty() { None } else { Some(path) };
        let mut err = ApiError::unprocessable("validation_error", e.inner().to_string());
        err.param = param;
        err
    })
}

/// JSON body extractor with the rules of [`parse_body`] and the 25 MiB limit (413).
#[derive(Debug, Clone)]
pub struct JsonBody<T>(pub T);

impl<S: Send + Sync, T: DeserializeOwned> FromRequest<S> for JsonBody<T> {
    type Rejection = ApiError;

    async fn from_request(req: Request, _state: &S) -> Result<Self, ApiError> {
        if req.headers().get(axum::http::header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<usize>().ok()).is_some_and(|n| n > MAX_BODY_BYTES) {
            return Err(ApiError::too_large());
        }
        let bytes: Bytes = axum::body::to_bytes(req.into_body(), MAX_BODY_BYTES).await.map_err(|e| {
            if e.to_string().to_ascii_lowercase().contains("length limit") {
                ApiError::too_large()
            } else {
                ApiError::bad_request("bad_body", "could not read the request body")
            }
        })?;
        parse_body(&bytes).map(JsonBody)
    }
}

/// 200 JSON response.
pub fn json_ok<T: serde::Serialize>(v: &T) -> Response {
    (StatusCode::OK, axum::Json(v)).into_response()
}

/// Validate `limit` (1..=1000, default `default`) and `offset` (>= 0).
pub fn limit_offset(limit: Option<i64>, offset: Option<i64>, default: i64) -> Result<(u64, u64), ApiError> {
    let l = limit.unwrap_or(default);
    if !(1..=1000).contains(&l) {
        return Err(ApiError::invalid_field("limit", "limit must be between 1 and 1000"));
    }
    let o = offset.unwrap_or(0);
    if o < 0 {
        return Err(ApiError::invalid_field("offset", "offset must be >= 0"));
    }
    Ok((l as u64, o as u64))
}

/// Validate a `select` list against the allowed field names.
pub fn check_select(select: &Option<Vec<String>>, allowed: &[&str]) -> Result<Vec<String>, ApiError> {
    let s = select.clone().unwrap_or_default();
    if let Some(bad) = s.iter().find(|f| !allowed.contains(&f.as_str())) {
        return Err(ApiError::invalid_field("select", format!("unknown select field '{bad}'")));
    }
    Ok(s)
}

/// JSON list response with `X-Pagination-Next` (when another page exists) and `X-Pagination-Total`.
pub fn paged_response(items: Vec<Value>, page_total: u64, offset: u64) -> Response {
    let n = items.len() as u64;
    let mut resp = json_ok(&items);
    let h = resp.headers_mut();
    if offset + n < page_total {
        if let Ok(v) = HeaderValue::from_str(&(offset + n).to_string()) {
            h.insert(HeaderName::from_static("x-pagination-next"), v);
        }
    }
    if let Ok(v) = HeaderValue::from_str(&page_total.to_string()) {
        h.insert(HeaderName::from_static("x-pagination-total"), v);
    }
    resp
}

/// [`paged_response`] for a [`Page`] of serialisable rows with an optional projection.
pub fn page_response<T>(page: Page<T>, offset: u64, to_value: impl Fn(&T) -> Value, select: &[String]) -> Response {
    let items: Vec<Value> = page.rows.iter().map(|r| if select.is_empty() { to_value(r) } else { crate::util::project(to_value(r), select) }).collect();
    paged_response(items, page.total, offset)
}

fn valid_request_id(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
}

/// Echo a valid `x-request-id` or generate a UUIDv4 (spec 2.5).
pub async fn request_id_middleware(req: Request, next: Next) -> Response {
    let id = req.headers().get("x-request-id").and_then(|v| v.to_str().ok()).filter(|s| valid_request_id(s)).map(String::from).unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
    let mut resp = next.run(req).await;
    if let Ok(v) = HeaderValue::from_str(&id) {
        resp.headers_mut().insert(HeaderName::from_static("x-request-id"), v);
    }
    resp
}

/// 503 `shutting_down` for new requests during the drain (except `/ok`, which reports it itself).
pub async fn drain_guard(State(state): State<AppState>, req: Request, next: Next) -> Response {
    if state.lifecycle.is_draining() && req.uri().path() != state.prefixed("/ok") {
        return ApiError::unavailable("shutting_down", "the server is shutting down").into_response();
    }
    next.run(req).await
}

async fn route_not_found() -> ApiError {
    ApiError::not_found("not_found", "route not found")
}

async fn method_not_allowed() -> ApiError {
    ApiError::new(StatusCode::METHOD_NOT_ALLOWED, "method_not_allowed", "method not allowed on this route")
}

/// The full router with middleware (spec 2 / 10.5 / 11).
pub fn router(state: AppState) -> Result<Router, ConfigError> {
    let http = &state.file.http;
    let mut api: Router<AppState> = Router::new().merge(meta::routes(http.disable_meta));
    if !http.disable_assistants {
        api = api.merge(assistants::routes());
    }
    if !http.disable_threads {
        api = api.merge(threads::routes());
    }
    if !http.disable_runs {
        api = api.merge(runs::routes()).merge(crons::routes());
    }
    if !http.disable_store {
        api = api.merge(store::routes());
    }
    let api = if state.mount_prefix.is_empty() { api } else { Router::new().nest(&state.mount_prefix, api) };
    let api = api.fallback(route_not_found).method_not_allowed_fallback(method_not_allowed);
    let auth = Authenticator::new(state.settings.auth_mode, state.settings.api_keys.clone()).with_mount_prefix(&state.mount_prefix);
    let mut app = api
        .layer(middleware::from_fn_with_state(auth, auth_middleware))
        .layer(middleware::from_fn_with_state(state.clone(), drain_guard))
        .with_state(state.clone());
    if let Some(cors) = cors_layer(http.cors.as_ref())? {
        app = app.layer(cors);
    }
    Ok(app.layer(middleware::from_fn(request_id_middleware)).layer(tower_http::trace::TraceLayer::new_for_http()))
}

/// Headers of a run-creating response (`Location` / `Content-Location`, spec 2.5).
pub fn location_headers(location: Option<&str>, content_location: Option<&str>) -> HeaderMap {
    let mut h = HeaderMap::new();
    if let Some(l) = location.and_then(|l| HeaderValue::from_str(l).ok()) {
        h.insert(axum::http::header::LOCATION, l);
    }
    if let Some(l) = content_location.and_then(|l| HeaderValue::from_str(l).ok()) {
        h.insert(axum::http::header::CONTENT_LOCATION, l);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ThreadCreate;

    #[test]
    fn body_rules() {
        let t: ThreadCreate = parse_body(b"").unwrap();
        assert!(t.thread_id.is_none());
        let t: ThreadCreate = parse_body(b"null").unwrap();
        assert!(t.metadata.is_none());
        assert_eq!(parse_body::<ThreadCreate>(b"{").unwrap_err().status, StatusCode::BAD_REQUEST);
        let e = parse_body::<ThreadCreate>(br#"{"metadata": 5}"#).unwrap_err();
        assert_eq!(e.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(e.param.as_deref(), Some("metadata"));
        let e = parse_body::<ThreadCreate>(br#"{"if_exists": "explode"}"#).unwrap_err();
        assert_eq!(e.param.as_deref(), Some("if_exists"));
        assert!(limit_offset(Some(0), None, 10).is_err());
        assert!(limit_offset(Some(1001), None, 10).is_err());
        assert!(limit_offset(None, Some(-1), 10).is_err());
        assert_eq!(limit_offset(None, None, 10).unwrap(), (10, 0));
        assert!(valid_request_id("abc-1.2_3") && !valid_request_id("a b") && !valid_request_id(&"x".repeat(129)));
    }
}
