//! Shared harness: start the app in process on a backend and drive the router with `oneshot`.
#![allow(dead_code)]

pub mod fixtures;

use axum::body::Body;
use axum::http::{HeaderMap, Method, Request, StatusCode};
use warpra::{CompileOpts, GraphError, NodeCtx, NodeError, Pregel, StateGraph, END, START};
use warpra_server::{env_from_map, App, GraphContext, Server, ServerBuilder};
use serde_json::{json, Value};
use tower::ServiceExt;

pub const KEY: &str = "test-key-0123456789abcdefghij";
pub const OTHER_KEY: &str = "other-key-0123456789abcdefghij";

#[derive(Debug, Clone)]
pub enum Backend {
    Memory,
    Sqlite,
    Postgres(String),
}

impl Backend {
    /// Postgres from `NEXURA_TEST_POSTGRES_URL`, isolated in a fresh schema per test.
    pub async fn postgres() -> Option<Backend> {
        let url = std::env::var("NEXURA_TEST_POSTGRES_URL").ok()?;
        let schema = format!("lgs_t_{}", uuid::Uuid::new_v4().simple());
        let pool = sqlx::PgPool::connect(&url).await.expect("connect postgres");
        sqlx::query(&format!("CREATE SCHEMA {schema}")).execute(&pool).await.expect("create schema");
        pool.close().await;
        let sep = if url.contains('?') { '&' } else { '?' };
        Some(Backend::Postgres(format!("{url}{sep}options=-csearch_path%3D{schema}")))
    }
}

pub struct TestApp {
    pub app: App,
    pub dir: Option<tempfile::TempDir>,
}

/// A two-step graph `step1 -> step2` over `{messages (add_messages), value (last value), items (append)}`.
pub async fn agent_graph(ctx: GraphContext) -> Result<Pregel, GraphError> {
    let mut g = StateGraph::new().messages("messages").last_value("value").reducer("items", |a: Value, b: Value| {
        let mut v = a.as_array().cloned().unwrap_or_default();
        match b {
            Value::Array(x) => v.extend(x),
            Value::Null => {}
            other => v.push(other),
        }
        Ok(Value::Array(v))
    });
    g.add_node_fn("step1", |_s: Value, _c: NodeCtx| async move { Ok::<Value, NodeError>(json!({"value": "one"})) })?;
    g.add_node_fn("step2", |_s: Value, _c: NodeCtx| async move { Ok::<Value, NodeError>(json!({"value": "two"})) })?;
    g.add_edge(START, "step1")?;
    g.add_edge("step1", "step2")?;
    g.add_edge("step2", END)?;
    g.compile(CompileOpts::new().checkpointer(ctx.checkpointer.clone()).store(ctx.store.clone()))
}

pub fn builder(backend: &Backend, dir: Option<&tempfile::TempDir>, extra_env: &[(&str, &str)], config: Value) -> ServerBuilder {
    let mut env: Vec<(String, String)> = vec![("WARPRA_API_KEYS".into(), format!("tester={KEY},other={OTHER_KEY}"))];
    match backend {
        Backend::Memory => {}
        Backend::Sqlite => {
            let p = dir.expect("tempdir").path().join("lgs.db");
            env.push(("DATABASE_URI".into(), format!("sqlite:{}", p.display())));
        }
        Backend::Postgres(url) => env.push(("DATABASE_URI".into(), url.clone())),
    }
    for (k, v) in extra_env {
        env.retain(|(ek, _)| ek != k);
        env.push((k.to_string(), v.to_string()));
    }
    Server::builder().env(env_from_map(env)).config_json(config).graph("agent", agent_graph).graph_description("agent", "test graph")
}

pub async fn start_with(backend: Backend, extra_env: &[(&str, &str)], config: Value) -> TestApp {
    let dir = matches!(backend, Backend::Sqlite).then(|| tempfile::tempdir().unwrap());
    let server = builder(&backend, dir.as_ref(), extra_env, config).build().expect("config");
    let app = server.app().await.expect("startup");
    TestApp { app, dir }
}

pub async fn start(backend: Backend) -> TestApp {
    start_with(backend, &[], json!({})).await
}

/// Builder with the spec 15.2 fixture graphs (`agent`, `echo`, `slow`, `fail`, `parent_cmd`, `recorder`).
pub fn runs_builder(backend: &Backend, dir: Option<&tempfile::TempDir>, extra_env: &[(&str, &str)], config: Value) -> ServerBuilder {
    let mut env: Vec<(String, String)> = vec![("WARPRA_API_KEYS".into(), format!("tester={KEY},other={OTHER_KEY}")), ("WARPRA_POLL_INTERVAL_MS".into(), "50".into())];
    match backend {
        Backend::Memory => {}
        Backend::Sqlite => {
            let p = dir.expect("tempdir").path().join("lgs.db");
            env.push(("DATABASE_URI".into(), format!("sqlite:{}", p.display())));
        }
        Backend::Postgres(url) => env.push(("DATABASE_URI".into(), url.clone())),
    }
    for (k, v) in extra_env {
        env.retain(|(ek, _)| ek != k);
        env.push((k.to_string(), v.to_string()));
    }
    Server::builder()
        .env(env_from_map(env))
        .config_json(config)
        .graph("agent", fixtures::agent)
        .graph("echo", fixtures::echo)
        .graph("slow", fixtures::slow)
        .graph("fail", fixtures::fail)
        .graph("parent_cmd", fixtures::parent_cmd)
        .graph("recorder", fixtures::recorder)
}

/// Start an app with the fixture graphs.
pub async fn start_runs(backend: Backend, extra_env: &[(&str, &str)], config: Value) -> TestApp {
    let dir = matches!(backend, Backend::Sqlite).then(|| tempfile::tempdir().unwrap());
    let app = runs_builder(&backend, dir.as_ref(), extra_env, config).build().expect("config").app().await.expect("startup");
    TestApp { app, dir }
}

/// A response whose body is read incrementally (SSE streams that do not end on their own).
pub struct Open {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: axum::body::BodyDataStream,
    buf: Vec<u8>,
}

impl Open {
    /// Next SSE frame (comments skipped), or `None` on end of stream / timeout.
    pub async fn next_frame(&mut self, timeout: std::time::Duration) -> Option<fixtures::Frame> {
        use futures::StreamExt;
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            while let Some(pos) = self.buf.windows(2).position(|w| w == b"\n\n") {
                let block: Vec<u8> = self.buf.drain(..pos + 2).collect();
                if let Some(f) = fixtures::parse_sse(&block).into_iter().next() {
                    return Some(f);
                }
            }
            match tokio::time::timeout_at(deadline, self.body.next()).await {
                Ok(Some(Ok(b))) => self.buf.extend_from_slice(&b),
                _ => return None,
            }
        }
    }
}

pub struct Resp {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Value,
    pub raw: Vec<u8>,
}

impl TestApp {
    pub async fn req(&self, method: Method, path: &str, body: Option<Value>, headers: &[(&str, &str)]) -> Resp {
        let mut b = Request::builder().method(method).uri(path);
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        let req = match body {
            Some(v) => b.header("content-type", "application/json").body(Body::from(serde_json::to_vec(&v).unwrap())).unwrap(),
            None => b.body(Body::empty()).unwrap(),
        };
        let resp = self.app.router.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let raw = axum::body::to_bytes(resp.into_body(), 64 << 20).await.unwrap().to_vec();
        let body = if raw.iter().all(u8::is_ascii_whitespace) { Value::Null } else { serde_json::from_slice(&raw).unwrap_or(Value::String(String::from_utf8_lossy(&raw).into())) };
        Resp { status, headers, body, raw }
    }

    /// Authenticated request whose body is read incrementally.
    pub async fn open(&self, method: Method, path: &str, body: Option<Value>, headers: &[(&str, &str)]) -> Open {
        let mut b = Request::builder().method(method).uri(path).header("x-api-key", KEY);
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        let req = match body {
            Some(v) => b.header("content-type", "application/json").body(Body::from(serde_json::to_vec(&v).unwrap())).unwrap(),
            None => b.body(Body::empty()).unwrap(),
        };
        let resp = self.app.router.clone().oneshot(req).await.unwrap();
        Open { status: resp.status(), headers: resp.headers().clone(), body: resp.into_body().into_data_stream(), buf: Vec::new() }
    }

    /// Poll `GET path` until `pred(body)` holds (panics after `secs`).
    pub async fn until(&self, path: &str, secs: u64, pred: impl Fn(&Resp) -> bool) -> Resp {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(secs);
        loop {
            let r = self.get(path).await;
            if pred(&r) {
                return r;
            }
            if tokio::time::Instant::now() > deadline {
                panic!("timed out waiting on {path}: last {} {}", r.status, r.body);
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    }

    /// Wait until a run is terminal; returns the run.
    pub async fn run_done(&self, tid: &str, rid: &str) -> Value {
        self.until(&format!("/threads/{tid}/runs/{rid}"), 30, |r| r.status != 200 || !["pending", "running"].contains(&r.body["status"].as_str().unwrap_or(""))).await.body
    }

    /// Create a thread (optionally with metadata) and return its id.
    pub async fn thread(&self) -> String {
        self.post("/threads", json!({})).await.body["thread_id"].as_str().unwrap().to_string()
    }

    /// Authenticated request.
    pub async fn call(&self, method: Method, path: &str, body: Option<Value>) -> Resp {
        self.req(method, path, body, &[("x-api-key", KEY)]).await
    }

    pub async fn get(&self, path: &str) -> Resp {
        self.call(Method::GET, path, None).await
    }

    pub async fn post(&self, path: &str, body: Value) -> Resp {
        self.call(Method::POST, path, Some(body)).await
    }

    pub async fn shutdown(self) {
        self.app.shutdown().await;
    }
}

/// Sorted key set of a JSON object.
pub fn keys(v: &Value) -> Vec<String> {
    let mut k: Vec<String> = v.as_object().unwrap_or_else(|| panic!("not an object: {v}")).keys().cloned().collect();
    k.sort();
    k
}

pub fn sorted(v: &[&str]) -> Vec<String> {
    let mut k: Vec<String> = v.iter().map(|s| s.to_string()).collect();
    k.sort();
    k
}

pub fn assert_ts(v: &Value) {
    let re = regex::Regex::new(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}\+00:00$").unwrap();
    assert!(v.as_str().is_some_and(|s| re.is_match(s)), "bad timestamp {v}");
}

pub fn assert_error(r: &Resp, status: u16, code: &str) {
    assert_eq!(r.status.as_u16(), status, "body: {}", r.body);
    assert_eq!(r.body["code"], code, "body: {}", r.body);
    assert!(r.body["detail"].is_string(), "body: {}", r.body);
}
