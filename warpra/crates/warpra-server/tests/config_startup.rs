//! Configuration, startup and process-level behaviour.

mod common;

use axum::http::Method;
use common::*;
use warpra_server::{env_from_map, Server};
use serde_json::{json, Value};

#[tokio::test]
async fn declarative_react_agent() {
    let config = json!({
        "graphs": {
            "react": {
                "type": "react_agent",
                "model": "fake:main",
                "allowed_models": ["fake:alt"],
                "prompt": "You are terse.",
                "description": "declarative",
                "model_settings": {"temperature": 0.1}
            }
        }
    });
    let t = start_with(Backend::Memory, &[], config).await;
    let id = warpra_server::util::default_assistant_id("react");
    let r = t.get(&format!("/assistants/{id}")).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.body["description"], "declarative");
    let r = t.get("/assistants/react/schemas").await;
    assert_eq!(keys(&r.body), sorted(&["graph_id", "input_schema", "output_schema", "state_schema", "config_schema", "context_schema"]));
    assert_eq!(r.body["state_schema"]["properties"]["messages"]["type"], "array");
    assert_eq!(r.body["context_schema"], Value::Null);
    let r = t.get("/assistants/react/graph").await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.body["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "agent"));
    // model selection policy (spec 11.3 rule 4)
    let r = t.post("/assistants", json!({"graph_id": "react", "config": {"configurable": {"model": "fake:other"}}})).await;
    assert_error(&r, 422, "model_not_allowed");
    let r = t.post("/assistants", json!({"graph_id": "react", "config": {"configurable": {"model": "fake:alt"}}})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_error(&t.post("/assistants", json!({"graph_id": "react", "config": {"configurable": {"system_prompt": "x"}}})).await, 422, "system_prompt_not_allowed");
    // state operations build the agent (fake model) with the server's checkpointer
    let th = t.post("/threads", json!({"metadata": {"graph_id": "react"}})).await.body["thread_id"].as_str().unwrap().to_string();
    let r = t.post(&format!("/threads/{th}/state"), json!({"values": {"messages": [{"type": "human", "content": "hi"}]}, "as_node": "agent"})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let st = t.get(&format!("/threads/{th}/state")).await;
    assert_eq!(st.body["values"]["messages"][0]["type"], "human");
    t.shutdown().await;
}

#[tokio::test]
async fn declarative_agent_startup_errors() {
    let bad_model = json!({"graphs": {"r": {"type": "react_agent", "model": "nosuchprovider:x"}}});
    let s = builder(&Backend::Memory, None, &[], bad_model).build().unwrap();
    assert!(s.app().await.is_err(), "unknown provider fails at startup");
    let bad_tool = json!({"graphs": {"r": {"type": "react_agent", "model": "fake:x", "tools": {"mcp": [{"server": "missing"}]}}}});
    let s = builder(&Backend::Memory, None, &[], bad_tool).build().unwrap();
    let e = s.app().await.err().unwrap();
    assert!(e.to_string().contains("unknown server"), "{e}");
    assert_eq!(e.exit_code(), 2);
    let bad_openapi = json!({"openapi_tools": {"api": {"spec": "/definitely/missing.json"}}});
    let s = builder(&Backend::Memory, None, &[], bad_openapi).build().unwrap();
    assert!(s.app().await.is_err());
    let bad_interrupt = json!({"graphs": {"r": {"type": "react_agent", "model": "fake:x", "interrupt_before": ["tools"]}}});
    let s = builder(&Backend::Memory, None, &[], bad_interrupt).build().unwrap();
    let e = s.app().await.err().unwrap();
    assert!(e.to_string().contains("tools"), "{e}");
    let code_missing = json!({"graphs": {"ghost": {"code": true}}});
    let s = builder(&Backend::Memory, None, &[], code_missing).build().unwrap();
    assert!(s.app().await.err().unwrap().to_string().contains("ghost"));
}

#[tokio::test]
async fn openapi_tools_from_file() {
    let dir = tempfile::tempdir().unwrap();
    let spec = json!({
        "openapi": "3.0.0", "info": {"title": "t", "version": "1"},
        "servers": [{"url": "https://api.example.com"}],
        "paths": {"/items": {"get": {"operationId": "listItems", "responses": {"200": {"description": "ok"}}}}}
    });
    std::fs::write(dir.path().join("api.json"), spec.to_string()).unwrap();
    let config = json!({
        "openapi_tools": {"api": {"spec": dir.path().join("api.json").display().to_string()}},
        "graphs": {"r": {"type": "react_agent", "model": "fake:x", "tools": {"openapi": [{"source": "api", "operations": ["listItems"]}]}}}
    });
    let t = start_with(Backend::Memory, &[], config).await;
    let r = t.get("/assistants/r/graph").await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert!(r.body["nodes"].as_array().unwrap().iter().any(|n| n["id"] == "tools"), "{}", r.body);
    t.shutdown().await;
}

#[tokio::test]
async fn mount_prefix_and_disabled_groups() {
    let config = json!({"http": {"mount_prefix": "/api", "disable_store": true, "disable_runs": true, "disable_meta": true}});
    let t = start_with(Backend::Memory, &[], config).await;
    let r = t.req(Method::GET, "/api/ok", None, &[]).await;
    assert_eq!(r.status, 200);
    assert_eq!(t.req(Method::GET, "/ok", None, &[]).await.status, 401, "outside the prefix nothing is public");
    assert_eq!(t.get("/ok").await.status, 404);
    assert_eq!(t.get("/api/info").await.status, 404, "disable_meta removes /info");
    assert_eq!(t.get("/api/store/items?namespace=a&key=b").await.status, 404);
    assert_eq!(t.post("/api/runs", json!({})).await.status, 404);
    assert_eq!(t.get("/api/assistants/agent").await.status, 200);
    assert_eq!(t.app.state.prefixed("/threads/x"), "/api/threads/x");
    t.shutdown().await;
}

#[tokio::test]
async fn auth_none_mode_and_cors() {
    let config = json!({"http": {"cors": {"allow_origins": ["https://app.example"]}}});
    let t = start_with(Backend::Memory, &[("WARPRA_AUTH", "none"), ("WARPRA_API_KEYS", "")], config).await;
    let r = t.req(Method::GET, "/info", None, &[]).await;
    assert_eq!(r.status, 200, "no key needed in mode none");
    let r = t.req(Method::OPTIONS, "/threads", None, &[("origin", "https://app.example"), ("access-control-request-method", "POST"), ("access-control-request-headers", "x-api-key,content-type")]).await;
    assert!(r.status.is_success(), "{}", r.status);
    assert_eq!(r.headers["access-control-allow-origin"], "https://app.example");
    let r = t.req(Method::GET, "/ok", None, &[("origin", "https://app.example")]).await;
    let exposed = r.headers["access-control-expose-headers"].to_str().unwrap().to_ascii_lowercase();
    assert!(exposed.contains("content-location") && exposed.contains("x-pagination-next"), "{exposed}");
    t.shutdown().await;
}

#[tokio::test]
async fn preflight_is_public_in_api_key_mode() {
    let config = json!({"http": {"cors": {"allow_origins": ["*"]}}});
    let t = start_with(Backend::Memory, &[], config).await;
    let r = t.req(Method::OPTIONS, "/assistants/search", None, &[("origin", "https://x.example"), ("access-control-request-method", "POST")]).await;
    assert!(r.status.is_success(), "{}", r.status);
    t.shutdown().await;
}

#[test]
fn startup_validation() {
    let env = |v: &[(&str, &str)]| env_from_map(v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>());
    // api_key mode needs keys
    assert!(Server::builder().env(env(&[])).config_json(json!({})).build().is_err());
    // short keys are rejected
    assert!(Server::builder().env(env(&[("WARPRA_API_KEYS", "short")])).config_json(json!({})).build().is_err());
    // AUTH=none on a public bind needs the explicit flag
    assert!(Server::builder().env(env(&[("WARPRA_AUTH", "none"), ("WARPRA_HOST", "0.0.0.0")])).config_json(json!({})).build().is_err());
    assert!(Server::builder()
        .env(env(&[("WARPRA_AUTH", "none"), ("WARPRA_HOST", "0.0.0.0"), ("WARPRA_ALLOW_UNAUTHENTICATED_NETWORK", "true")]))
        .config_json(json!({}))
        .build()
        .is_ok());
    // CORS "*" with credentials, unknown keys, bad mount prefix
    let ok_env = env(&[("WARPRA_API_KEYS", KEY)]);
    assert!(Server::builder().env(ok_env.clone()).config_json(json!({"http": {"cors": {"allow_origins": ["*"], "allow_credentials": true}}})).build().is_err());
    assert!(Server::builder().env(ok_env.clone()).config_json(json!({"dependencies": ["."]})).build().is_err());
    assert!(Server::builder().env(ok_env.clone()).config_json(json!({"http": {"mount_prefix": "api/"}})).build().is_err());
    // missing config file
    assert!(Server::builder().config_file("/definitely/missing.json").is_err());
    let explicit_missing = env(&[("WARPRA_API_KEYS", KEY), ("WARPRA_CONFIG", "/definitely/missing.json")]);
    assert!(Server::builder().env(explicit_missing).build().is_err());
}

#[tokio::test]
async fn config_file_with_env_layer() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join(".env"), "MY_MODEL=fake:fromfile\n").unwrap();
    std::fs::write(dir.path().join("prompt.txt"), "be nice").unwrap();
    let cfg = json!({"env": ".env", "graphs": {"r": {"type": "react_agent", "model": "${{ env.MY_MODEL }}", "prompt": {"file": "prompt.txt"}}}});
    let path = dir.path().join("warpra.json");
    std::fs::write(&path, cfg.to_string()).unwrap();
    let server = Server::builder().env(env_from_map([("WARPRA_API_KEYS", KEY)])).config_file(&path).unwrap().build().unwrap();
    match &server.file_config().graphs["r"] {
        warpra_server::config::GraphEntry::ReactAgent(a) => assert_eq!(a.model, "fake:fromfile"),
        other => panic!("{other:?}"),
    }
    let graphs = server.check().await.unwrap();
    assert_eq!(graphs, vec![("r".to_string(), "react_agent".to_string())]);
}

#[tokio::test]
async fn sqlite_restart_keeps_default_assistant_and_locks_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let server = builder(&Backend::Sqlite, Some(&dir), &[], json!({})).build().unwrap();
    let app = server.app().await.unwrap();
    let t = TestApp { app, dir: None };
    let r = t.call(Method::PATCH, "/assistants/agent", Some(json!({"metadata": {"edited": true}}))).await;
    assert_eq!(r.body["version"], 2);
    // a second process on the same file refuses to start
    let second = builder(&Backend::Sqlite, Some(&dir), &[], json!({})).build().unwrap();
    let e = second.app().await.err().expect("locked");
    assert!(e.to_string().contains("in use"), "{e}");
    t.shutdown().await;
    // restart: no duplicate, no re-versioning, user edits kept
    let server = builder(&Backend::Sqlite, Some(&dir), &[], json!({})).build().unwrap();
    let t = TestApp { app: server.app().await.unwrap(), dir: None };
    let r = t.get("/assistants/agent").await;
    assert_eq!(r.body["version"], 2);
    assert_eq!(r.body["metadata"]["edited"], true);
    assert_eq!(t.post("/assistants/count", json!({"graph_id": "agent"})).await.body, json!(1));
    t.shutdown().await;
}

#[tokio::test]
async fn shutdown_signal_resolves_on_sigterm() {
    #[cfg(unix)]
    {
        // Install a SIGTERM listener first so the default action (process exit) can never apply, even if
        // the spawned future has not been polled yet when the signal arrives.
        let _guard = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("install handler");
        let mut h = tokio::spawn(warpra_server::shutdown_signal());
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            // SAFETY: sending SIGTERM to our own process; the handler installed above consumes it.
            unsafe {
                libc::kill(libc::getpid(), libc::SIGTERM);
            }
            match tokio::time::timeout(std::time::Duration::from_millis(200), &mut h).await {
                Ok(r) => {
                    r.unwrap();
                    break;
                }
                Err(_) => assert!(tokio::time::Instant::now() < deadline, "shutdown_signal did not resolve on SIGTERM"),
            }
        }
    }
}
