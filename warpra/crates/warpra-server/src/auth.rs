//! Authentication (spec 11.1), CORS (11.2) and the configurable deny-list (11.3).

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, HeaderMap, HeaderValue, Method};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value};
use tower_http::cors::{AllowOrigin, CorsLayer};

use crate::config::{ApiKeyEntry, AuthMode, ConfigError, CorsConfig};
use crate::error::ApiError;

/// The authenticated principal, stored as a request extension (`None` in mode `none`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Principal(pub Option<String>);

/// Key verifier.
#[derive(Debug, Clone)]
pub struct Authenticator {
    /// Mode.
    pub mode: AuthMode,
    keys: Arc<Vec<ApiKeyEntry>>,
    /// Path of the public health route (`/ok`, or `{mount_prefix}/ok`).
    pub ok_path: String,
}

fn ct_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b.iter()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

impl Authenticator {
    /// New verifier.
    pub fn new(mode: AuthMode, keys: Vec<ApiKeyEntry>) -> Self {
        Authenticator { mode, keys: Arc::new(keys), ok_path: "/ok".into() }
    }

    /// Set the mount prefix (the public route becomes `{prefix}/ok`).
    pub fn with_mount_prefix(mut self, prefix: &str) -> Self {
        self.ok_path = format!("{}/ok", prefix.trim_end_matches('/'));
        self
    }

    /// Principal of a presented key (digest compared in constant time against every entry).
    pub fn principal_for(&self, key: &str) -> Option<String> {
        use sha2::Digest;
        let d: [u8; 32] = sha2::Sha256::digest(key.as_bytes()).into();
        let mut found = None;
        for e in self.keys.iter() {
            if ct_eq(&d, &e.digest) && found.is_none() {
                found = Some(e.principal.clone());
            }
        }
        found
    }

    /// Check `x-api-key` / `Authorization: Bearer` (both present -> they must match).
    pub fn authenticate(&self, headers: &HeaderMap) -> Result<Principal, ApiError> {
        if self.mode == AuthMode::None {
            return Ok(Principal(None));
        }
        let x = headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim).filter(|s| !s.is_empty());
        let bearer = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")))
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let key = match (x, bearer) {
            (Some(a), Some(b)) if a != b => return Err(ApiError::unauthorized()),
            (Some(a), _) => a,
            (None, Some(b)) => b,
            (None, None) => return Err(ApiError::unauthorized()),
        };
        self.principal_for(key).map(|p| Principal(Some(p))).ok_or_else(ApiError::unauthorized)
    }
}

/// Middleware: every route except `GET /ok` and CORS preflights requires a key.
pub async fn auth_middleware(State(auth): State<Authenticator>, mut req: Request, next: Next) -> Response {
    let path = req.uri().path();
    let public = (req.method() == Method::GET && path == auth.ok_path)
        || (req.method() == Method::OPTIONS && req.headers().contains_key(header::ACCESS_CONTROL_REQUEST_METHOD));
    if public {
        req.extensions_mut().insert(Principal(None));
        return next.run(req).await;
    }
    match auth.authenticate(req.headers()) {
        Ok(p) => {
            tracing::debug!(principal = p.0.as_deref().unwrap_or("anonymous"), "authenticated");
            req.extensions_mut().insert(p);
            next.run(req).await
        }
        Err(e) => {
            tracing::info!(path = %path, "rejected request without a valid API key");
            e.into_response()
        }
    }
}

/// Build the CORS layer (spec 11.2), `None` when CORS is disabled.
pub fn cors_layer(cfg: Option<&CorsConfig>) -> Result<Option<CorsLayer>, ConfigError> {
    let Some(c) = cfg else { return Ok(None) };
    if c.allow_origins.is_empty() && c.allow_origin_regex.is_none() {
        return Ok(None);
    }
    let any = c.allow_origins.iter().any(|o| o == "*");
    if any && c.allow_credentials {
        return Err(ConfigError("http.cors: allow_origins \"*\" cannot be combined with allow_credentials=true".into()));
    }
    let parse_hv = |v: &str| HeaderValue::from_str(v).map_err(|_| ConfigError(format!("http.cors: invalid value {v:?}")));
    let origin = if any {
        AllowOrigin::any()
    } else {
        let list: Vec<HeaderValue> = c.allow_origins.iter().map(|o| parse_hv(o)).collect::<Result<_, _>>()?;
        match &c.allow_origin_regex {
            None => AllowOrigin::list(list),
            Some(r) => {
                let re = regex::Regex::new(r).map_err(|e| ConfigError(format!("http.cors.allow_origin_regex: {e}")))?;
                AllowOrigin::predicate(move |o: &HeaderValue, _| list.contains(o) || o.to_str().is_ok_and(|s| re.is_match(s)))
            }
        }
    };
    let methods: Vec<Method> = c
        .allow_methods
        .clone()
        .unwrap_or_else(|| ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"].iter().map(|s| s.to_string()).collect())
        .iter()
        .map(|m| Method::from_bytes(m.to_ascii_uppercase().as_bytes()).map_err(|_| ConfigError(format!("http.cors: invalid method {m}"))))
        .collect::<Result<_, _>>()?;
    let to_names = |v: Vec<String>| -> Result<Vec<header::HeaderName>, ConfigError> {
        v.iter().map(|h| header::HeaderName::from_bytes(h.to_ascii_lowercase().as_bytes()).map_err(|_| ConfigError(format!("http.cors: invalid header {h}")))).collect()
    };
    let allow_headers = to_names(c.allow_headers.clone().unwrap_or_else(|| {
        ["content-type", "x-api-key", "authorization", "last-event-id", "x-request-id", "prefer"].iter().map(|s| s.to_string()).collect()
    }))?;
    let expose = to_names(c.expose_headers.clone().unwrap_or_else(|| {
        ["content-location", "location", "x-pagination-next", "x-pagination-total", "x-request-id"].iter().map(|s| s.to_string()).collect()
    }))?;
    Ok(Some(
        CorsLayer::new()
            .allow_origin(origin)
            .allow_methods(methods)
            .allow_headers(allow_headers)
            .expose_headers(expose)
            .allow_credentials(c.allow_credentials)
            .max_age(std::time::Duration::from_secs(c.max_age.unwrap_or(600))),
    ))
}

// ------------------------------------------------------------------------------------------------
// Deny-list (spec 11.3)
// ------------------------------------------------------------------------------------------------

/// Server-owned top-level `configurable` keys: silently replaced by server values.
pub const SERVER_OWNED_KEYS: [&str; 8] = ["run_id", "thread_id", "assistant_id", "graph_id", "user_id", "checkpoint_id", "checkpoint_ns", "checkpoint_map"];

const EXACT: [&str; 21] = [
    "api_key",
    "apikey",
    "api_base",
    "base_url",
    "baseurl",
    "endpoint",
    "azure_endpoint",
    "azure_deployment",
    "azure_ad_token",
    "headers",
    "default_headers",
    "extra_headers",
    "http_client",
    "client",
    "transport",
    "proxy",
    "proxies",
    "provider_options",
    "credentials",
    "organization",
    "project",
];
const SUFFIX: [&str; 10] = ["_api_key", "_apikey", "_api_base", "_base_url", "_endpoint", "_url", "_token", "_secret", "_password", "_credentials"];
const PREFIX: [&str; 4] = ["aws_", "azure_", "gcp_", "vertex_"];
const SUBSTRING: [&str; 3] = ["api_key", "secret", "password"];

/// Maximum serialised size of `configurable` + `context`.
pub const MAX_CONFIG_BYTES: usize = 64 * 1024;

/// Normalise a key: lowercase, `-` -> `_`.
pub fn normalize_key(k: &str) -> String {
    k.to_lowercase().replace('-', "_")
}

/// True when a normalised key matches a credential / endpoint rule.
pub fn is_credential_key(k: &str) -> bool {
    EXACT.contains(&k) || SUFFIX.iter().any(|s| k.ends_with(s)) || PREFIX.iter().any(|p| k.starts_with(p)) || SUBSTRING.iter().any(|s| k.contains(s))
}

/// The deny-list with its operator allow-list.
#[derive(Debug, Clone, Default)]
pub struct DenyList {
    allow: Vec<String>,
}

impl DenyList {
    /// With `auth.configurable_allow` (exact normalised names).
    pub fn new(allow: &[String]) -> Self {
        DenyList { allow: allow.iter().map(|k| normalize_key(k)).collect() }
    }

    fn walk(&self, v: &Value, path: &str) -> Result<(), ApiError> {
        match v {
            Value::Object(o) => {
                for (k, x) in o {
                    let p = format!("{path}.{k}");
                    let n = normalize_key(k);
                    if n.starts_with("__") {
                        return Err(ApiError::unprocessable("forbidden_configurable_key", format!("reserved key '{k}' is not allowed")).with_param(p));
                    }
                    if is_credential_key(&n) && !self.allow.contains(&n) {
                        return Err(ApiError::unprocessable("forbidden_configurable_key", format!("credential / endpoint key '{k}' is not allowed; configure it on the server")).with_param(p));
                    }
                    self.walk(x, &p)?;
                }
            }
            Value::Array(a) => {
                for (i, x) in a.iter().enumerate() {
                    self.walk(x, &format!("{path}[{i}]"))?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Apply rules 1-3 and 5: drop server-owned top-level keys of `configurable`, reject reserved and
    /// credential keys at any depth (param = JSON path), enforce the 64 KiB limit. `prefix` is the
    /// request path of `configurable` (e.g. `config.configurable`).
    pub fn sanitize(&self, configurable: &mut Map<String, Value>, context: Option<&Map<String, Value>>, prefix: &str, context_prefix: &str) -> Result<(), ApiError> {
        configurable.retain(|k, _| !SERVER_OWNED_KEYS.contains(&normalize_key(k).as_str()));
        self.walk(&Value::Object(configurable.clone()), prefix)?;
        if let Some(c) = context {
            self.walk(&Value::Object(c.clone()), context_prefix)?;
        }
        let size = serde_json::to_vec(configurable).map(|v| v.len()).unwrap_or(0) + context.and_then(|c| serde_json::to_vec(c).ok()).map(|v| v.len()).unwrap_or(0);
        if size > MAX_CONFIG_BYTES {
            return Err(ApiError::unprocessable("config_too_large", "configurable + context exceed 64 KiB").with_param(prefix));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::parse_api_keys;
    use serde_json::json;

    fn obj(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap()
    }

    #[test]
    fn deny_list_rules() {
        let d = DenyList::default();
        let mut c = obj(json!({"thread_id": "x", "user_id": "u", "temperature": 1, "nested": {"ok": 1}}));
        d.sanitize(&mut c, None, "config.configurable", "context").unwrap();
        assert_eq!(Value::Object(c), json!({"temperature": 1, "nested": {"ok": 1}}));
        for (bad, path) in [
            (json!({"api_key": "x"}), "config.configurable.api_key"),
            (json!({"OpenAI-API-Key": "x"}), "config.configurable.OpenAI-API-Key"),
            (json!({"a": {"b": {"base_url": "http://x"}}}), "config.configurable.a.b.base_url"),
            (json!({"a": [{"my_token": "x"}]}), "config.configurable.a[0].my_token"),
            (json!({"aws_region": "x"}), "config.configurable.aws_region"),
            (json!({"db_password_hint": "x"}), "config.configurable.db_password_hint"),
            (json!({"__pregel_x": 1}), "config.configurable.__pregel_x"),
            (json!({"x": {"__nexura_context__": 1}}), "config.configurable.x.__nexura_context__"),
        ] {
            let e = d.sanitize(&mut obj(bad), None, "config.configurable", "context").unwrap_err();
            assert_eq!(e.code, "forbidden_configurable_key");
            assert_eq!(e.param.as_deref(), Some(path));
        }
        let e = d.sanitize(&mut Map::new(), Some(&obj(json!({"webhook_url": "x"}))), "config.configurable", "context").unwrap_err();
        assert_eq!(e.param.as_deref(), Some("context.webhook_url"));
        let allow = DenyList::new(&["search_api_key".into()]);
        allow.sanitize(&mut obj(json!({"Search-API-Key": "x"})), None, "c", "x").unwrap();
        let big = "x".repeat(70 * 1024);
        assert_eq!(d.sanitize(&mut obj(json!({"blob": big})), None, "c", "x").unwrap_err().code, "config_too_large");
    }

    #[test]
    fn authenticate_headers() {
        let keys = parse_api_keys(["alice=0123456789abcdef01234567".to_string()]).unwrap();
        let a = Authenticator::new(AuthMode::ApiKey, keys);
        let mut h = HeaderMap::new();
        assert!(a.authenticate(&h).is_err());
        h.insert("x-api-key", HeaderValue::from_static("0123456789abcdef01234567"));
        assert_eq!(a.authenticate(&h).unwrap(), Principal(Some("alice".into())));
        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer other-key-0123456789abcdef"));
        assert!(a.authenticate(&h).is_err(), "mismatched pair");
        let mut h = HeaderMap::new();
        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer 0123456789abcdef01234567"));
        assert!(a.authenticate(&h).is_ok());
        assert_eq!(Authenticator::new(AuthMode::None, vec![]).authenticate(&HeaderMap::new()).unwrap(), Principal(None));
    }

    #[test]
    fn cors_validation() {
        assert!(cors_layer(None).unwrap().is_none());
        let bad = CorsConfig { allow_origins: vec!["*".into()], allow_credentials: true, ..Default::default() };
        assert!(cors_layer(Some(&bad)).is_err());
        let ok = CorsConfig { allow_origins: vec!["https://app.example".into()], ..Default::default() };
        assert!(cors_layer(Some(&ok)).unwrap().is_some());
    }
}
