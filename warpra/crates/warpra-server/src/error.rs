//! API errors (spec 2.4): `{"detail", "code", "param"}` bodies with the status table of the spec.

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use serde_json::json;

/// An error answered to the client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// HTTP status.
    pub status: StatusCode,
    /// Machine-readable `snake_case` code.
    pub code: String,
    /// Human-readable message (never contains secrets or request bodies).
    pub detail: String,
    /// The offending request field, when one is known.
    pub param: Option<String>,
}

/// Result alias of the API layer.
pub type ApiResult<T> = Result<T, ApiError>;

impl ApiError {
    /// Any status / code / message.
    pub fn new(status: StatusCode, code: impl Into<String>, detail: impl Into<String>) -> Self {
        ApiError { status, code: code.into(), detail: detail.into(), param: None }
    }
    /// Attach the offending field.
    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }
    /// 400.
    pub fn bad_request(code: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, code, detail)
    }
    /// 401 with the fixed message of spec 11.1.
    pub fn unauthorized() -> Self {
        Self::new(StatusCode::UNAUTHORIZED, "unauthorized", "invalid or missing API key")
    }
    /// 403.
    pub fn forbidden(code: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, code, detail)
    }
    /// 404.
    pub fn not_found(code: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_FOUND, code, detail)
    }
    /// 409.
    pub fn conflict(code: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, code, detail)
    }
    /// 413.
    pub fn too_large() -> Self {
        Self::new(StatusCode::PAYLOAD_TOO_LARGE, "body_too_large", "request body exceeds the 25 MiB limit")
    }
    /// 422.
    pub fn unprocessable(code: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, code, detail)
    }
    /// 422 for a field that failed validation.
    pub fn invalid_field(param: impl Into<String>, detail: impl Into<String>) -> Self {
        let p = param.into();
        Self::unprocessable("validation_error", detail).with_param(p)
    }
    /// 422 `invalid_uuid`.
    pub fn invalid_uuid(param: &str) -> Self {
        Self::unprocessable("invalid_uuid", format!("{param} must be a UUID")).with_param(param)
    }
    /// 500 with the generic body of spec 2.4 (details only go to the log).
    pub fn internal(err: impl std::fmt::Display) -> Self {
        tracing::error!(error = %err, "internal error");
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", "internal error")
    }
    /// 501.
    pub fn not_implemented(code: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(StatusCode::NOT_IMPLEMENTED, code, detail)
    }
    /// 503.
    pub fn unavailable(code: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, code, detail)
    }
    /// 404 for an unknown assistant.
    pub fn assistant_not_found(id: impl std::fmt::Display) -> Self {
        Self::not_found("assistant_not_found", format!("assistant {id} not found"))
    }
    /// 404 for an unknown thread.
    pub fn thread_not_found(id: impl std::fmt::Display) -> Self {
        Self::not_found("thread_not_found", format!("thread {id} not found"))
    }
    /// 409 for a thread with an active run.
    pub fn thread_busy(id: impl std::fmt::Display) -> Self {
        Self::conflict("thread_busy", format!("thread {id} has an active run"))
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}: {}", self.status.as_u16(), self.code, self.detail)
    }
}

impl std::error::Error for ApiError {}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({"detail": self.detail, "code": self.code, "param": self.param});
        let mut resp = (self.status, axum::Json(body)).into_response();
        if self.status == StatusCode::UNAUTHORIZED {
            resp.headers_mut().insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
        }
        resp
    }
}

impl From<crate::db::DbError> for ApiError {
    fn from(e: crate::db::DbError) -> Self {
        match e {
            crate::db::DbError::Conflict(m) => ApiError::conflict("conflict", m),
            crate::db::DbError::Unavailable(m) => ApiError::unavailable("database_unavailable", m),
            other => ApiError::internal(other),
        }
    }
}

/// Map an engine error raised by a state operation: validation-type errors become 422 with the engine
/// message, storage failures 500.
pub fn from_graph_error(e: warpra::GraphError) -> ApiError {
    use warpra::GraphError as G;
    match e {
        G::InvalidUpdate(m) | G::EmptyInput(m) | G::Validation(m) | G::Config(m) | G::Resume(m) => ApiError::unprocessable("invalid_update", m),
        G::EmptyChannel(c) => ApiError::unprocessable("invalid_update", format!("channel '{c}' is empty")),
        G::Checkpoint(m) | G::Store(m) => ApiError::internal(m),
        other => ApiError::internal(other),
    }
}

/// 501 body used by the route seams that the run builder fills in.
pub async fn not_implemented_yet() -> Response {
    (StatusCode::NOT_IMPLEMENTED, axum::Json(json!({"detail": "not implemented yet", "code": "not_implemented", "param": null}))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn error_body_and_auth_header() {
        let r = ApiError::unauthorized().into_response();
        assert_eq!(r.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(r.headers()[header::WWW_AUTHENTICATE], "Bearer");
        let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
        let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(v, json!({"detail": "invalid or missing API key", "code": "unauthorized", "param": null}));
        let e = ApiError::invalid_field("limit", "too big");
        assert_eq!(e.status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(e.param.as_deref(), Some("limit"));
    }

    #[test]
    fn internal_hides_details() {
        let e = ApiError::internal("secret connection string");
        assert_eq!(e.detail, "internal error");
        assert_eq!(e.code, "internal");
    }
}
