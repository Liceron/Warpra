//! `/ok` and `/info` (spec 13.6).

use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use serde_json::json;

use crate::state::AppState;

/// Routes of this group (`/info` is removed by `http.disable_meta`).
pub fn routes(disable_meta: bool) -> Router<AppState> {
    let r = Router::new().route("/ok", get(ok));
    if disable_meta {
        r
    } else {
        r.route("/info", get(info))
    }
}

/// `/info` flags (spec 13.6). The engine supports the `tools` stream mode (P6) and strict resume (P7).
pub fn info_body() -> serde_json::Value {
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "server": "warpra-server",
        "flags": {
            "assistants": true,
            "crons": true,
            "store": true,
            "stream_resumable": true,
            "strict_resume": true,
            "tools_stream": true,
            "v3_protocol": false,
            "langsmith": false
        }
    })
}

async fn ok(State(state): State<AppState>) -> Response {
    if state.file.http.disable_meta {
        return (StatusCode::OK, axum::Json(json!({"ok": true}))).into_response();
    }
    if state.lifecycle.is_draining() {
        return (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"ok": false, "detail": "shutting down"}))).into_response();
    }
    if !state.lifecycle.is_ready() {
        return (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"ok": false, "detail": "not ready"}))).into_response();
    }
    match tokio::time::timeout(Duration::from_secs(2), state.meta.ping()).await {
        Ok(Ok(())) => (StatusCode::OK, axum::Json(json!({"ok": true}))).into_response(),
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "health check: database error");
            (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"ok": false, "detail": "database unavailable"}))).into_response()
        }
        Err(_) => (StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"ok": false, "detail": "database timeout"}))).into_response(),
    }
}

async fn info() -> Response {
    (StatusCode::OK, axum::Json(info_body())).into_response()
}
