//! Route tests over the memory and SQLite backends (and Postgres, `#[ignore]`d, gated on
//! `NEXURA_TEST_POSTGRES_URL`).

mod common;

use axum::http::Method;
use common::*;
use serde_json::{json, Value};

const DEFAULT_ID: &str = "fe096781-5601-53d2-b2f6-0d3403f7e9ca";

macro_rules! backend_tests {
    ($($name:ident),* $(,)?) => {
        mod memory {
            $( #[tokio::test] async fn $name() { super::$name(super::Backend::Memory).await } )*
        }
        mod sqlite {
            $( #[tokio::test] async fn $name() { super::$name(super::Backend::Sqlite).await } )*
        }
        mod postgres {
            $(
                #[tokio::test]
                #[ignore = "needs NEXURA_TEST_POSTGRES_URL"]
                async fn $name() {
                    match super::Backend::postgres().await {
                        Some(b) => super::$name(b).await,
                        None => eprintln!("NEXURA_TEST_POSTGRES_URL not set; skipped"),
                    }
                }
            )*
        }
    };
}

backend_tests!(
    health_info_and_auth,
    default_assistant,
    assistants_crud_and_versions,
    assistants_search_and_count,
    deny_list,
    threads_crud,
    threads_search_and_count,
    thread_state_and_status,
    thread_history,
    thread_copy_and_prune,
    thread_supersteps,
    thread_ttl_sweep,
    store_routes,
    run_and_cron_seams,
    migrations_ledger,
    status_from_runs_table,
    error_status_from_checkpoint,
);

const ASSISTANT_KEYS: [&str; 10] = ["assistant_id", "graph_id", "config", "context", "created_at", "metadata", "version", "name", "description", "updated_at"];
const THREAD_KEYS: [&str; 8] = ["thread_id", "created_at", "updated_at", "state_updated_at", "metadata", "status", "values", "interrupts"];
const STATE_KEYS: [&str; 8] = ["values", "next", "checkpoint", "metadata", "created_at", "parent_checkpoint", "tasks", "interrupts"];
const CHECKPOINT_KEYS: [&str; 4] = ["thread_id", "checkpoint_ns", "checkpoint_id", "checkpoint_map"];

async fn health_info_and_auth(b: Backend) {
    let t = start(b).await;
    // /ok is public
    let r = t.req(Method::GET, "/ok", None, &[]).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body, json!({"ok": true}));
    // everything else needs a key
    let r = t.req(Method::GET, "/info", None, &[]).await;
    assert_error(&r, 401, "unauthorized");
    assert_eq!(r.headers["www-authenticate"], "Bearer");
    assert_eq!(r.body["detail"], "invalid or missing API key");
    assert!(!r.body.to_string().contains(KEY));
    let r = t.req(Method::GET, "/info", None, &[("x-api-key", "wrong-key-wrong-key-wrong-key")]).await;
    assert_eq!(r.status, 401);
    let r = t.req(Method::GET, "/info", None, &[("authorization", &format!("Bearer {KEY}"))]).await;
    assert_eq!(r.status, 200);
    let r = t.req(Method::GET, "/info", None, &[("x-api-key", KEY), ("authorization", &format!("Bearer {OTHER_KEY}"))]).await;
    assert_eq!(r.status, 401, "mismatched pair");
    let r = t.get("/info").await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["server"], "warpra-server");
    assert_eq!(r.body["flags"]["strict_resume"], true);
    assert_eq!(r.body["flags"]["tools_stream"], true);
    // request ids: echoed when valid, generated otherwise
    let r = t.req(Method::GET, "/ok", None, &[("x-request-id", "abc-123")]).await;
    assert_eq!(r.headers["x-request-id"], "abc-123");
    let r = t.req(Method::GET, "/ok", None, &[("x-request-id", "bad id!")]).await;
    assert!(uuid::Uuid::parse_str(r.headers["x-request-id"].to_str().unwrap()).is_ok());
    // unknown routes and /docs are 404 (after auth), wrong methods 405, both with the error envelope
    assert_error(&t.get("/docs").await, 404, "not_found");
    assert_error(&t.call(Method::PUT, "/threads/search", Some(json!({}))).await, 405, "method_not_allowed");
    // shutdown flips /ok to 503 and new requests to 503
    t.app.state.lifecycle.begin_shutdown();
    let r = t.req(Method::GET, "/ok", None, &[]).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.body, json!({"ok": false, "detail": "shutting down"}));
    assert_error(&t.get("/info").await, 503, "shutting_down");
    t.shutdown().await;
}

async fn default_assistant(b: Backend) {
    let t = start(b).await;
    let r = t.get(&format!("/assistants/{DEFAULT_ID}")).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(keys(&r.body), sorted(&ASSISTANT_KEYS));
    assert_eq!(r.body["graph_id"], "agent");
    assert_eq!(r.body["name"], "agent");
    assert_eq!(r.body["description"], "test graph");
    assert_eq!(r.body["metadata"], json!({"created_by": "system"}));
    assert_eq!(r.body["version"], 1);
    assert_eq!(r.body["config"], json!({}));
    assert_eq!(r.body["context"], json!({}));
    assert_ts(&r.body["created_at"]);
    assert_ts(&r.body["updated_at"]);
    // a graph id works wherever an assistant id is accepted
    let r = t.get("/assistants/agent").await;
    assert_eq!(r.body["assistant_id"], DEFAULT_ID);
    // non-UUID, non-graph path ids -> 422 (also the encoded dot-dot form)
    assert_error(&t.get("/assistants/not-a-graph").await, 422, "invalid_uuid");
    assert_error(&t.get("/assistants/%2E%2E").await, 422, "invalid_uuid");
    assert_error(&t.get(&format!("/assistants/{}", uuid::Uuid::new_v4())).await, 404, "assistant_not_found");
    // the default assistant cannot be deleted
    assert_error(&t.call(Method::DELETE, &format!("/assistants/{DEFAULT_ID}"), None).await, 409, "default_assistant");
    // drawing, schemas, subgraphs
    let r = t.get("/assistants/agent/graph?xray=true").await;
    assert_eq!(r.status, 200, "{}", r.body);
    let ids: Vec<&str> = r.body["nodes"].as_array().unwrap().iter().map(|n| n["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["__start__", "step1", "step2", "__end__"]);
    for e in r.body["edges"].as_array().unwrap() {
        assert!(keys(e).iter().all(|k| ["source", "target", "data", "conditional"].contains(&k.as_str())), "{e}");
    }
    let r = t.get("/assistants/agent/schemas").await;
    assert_eq!(keys(&r.body), sorted(&["graph_id", "input_schema", "output_schema", "state_schema", "config_schema", "context_schema"]));
    assert_eq!(r.body["graph_id"], "agent");
    assert_eq!(t.get("/assistants/agent/subgraphs").await.body, json!({}), "the test graph has no subgraphs");
    assert_error(&t.get("/assistants/agent/subgraphs/x").await, 404, "subgraph_not_found");
    t.shutdown().await;
}

async fn assistants_crud_and_versions(b: Backend) {
    let t = start(b).await;
    let r = t.post("/assistants", json!({"graph_id": "agent", "config": {"configurable": {"temperature": 1}}, "metadata": {"team": "a", "x": 1}})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(keys(&r.body), sorted(&ASSISTANT_KEYS));
    assert_eq!(r.body["name"], "Untitled");
    assert_eq!(r.body["version"], 1);
    assert_eq!(r.body["description"], Value::Null);
    let id = r.body["assistant_id"].as_str().unwrap().to_string();
    // explicit id, duplicate, do_nothing
    let fixed = uuid::Uuid::new_v4().to_string();
    let r = t.post("/assistants", json!({"graph_id": "agent", "assistant_id": fixed, "name": "first"})).await;
    assert_eq!(r.status, 200);
    assert_error(&t.post("/assistants", json!({"graph_id": "agent", "assistant_id": fixed})).await, 409, "assistant_exists");
    let r = t.post("/assistants", json!({"graph_id": "agent", "assistant_id": fixed, "name": "second", "if_exists": "do_nothing"})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["name"], "first", "do_nothing returns the existing row unchanged");
    // validation
    assert_error(&t.post("/assistants", json!({"graph_id": "nope"})).await, 404, "graph_not_found");
    assert_error(&t.post("/assistants", json!({"graph_id": "agent", "assistant_id": "x"})).await, 422, "invalid_uuid");
    let r = t.post("/assistants", json!({"graph_id": "agent", "if_exists": "explode", "unknown_field": 1})).await;
    assert_error(&r, 422, "validation_error");
    assert_eq!(r.body["param"], "if_exists");
    assert_error(&t.post("/assistants", json!({})).await, 422, "validation_error");
    // null and absent are equivalent
    let r = t.post("/assistants", json!({"graph_id": "agent", "config": null, "metadata": null, "name": null})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["config"], json!({}));
    // PATCH: new version, config replaced, metadata merged (null removes)
    let r = t.call(Method::PATCH, &format!("/assistants/{id}"), Some(json!({"config": {"tags": ["t"]}, "metadata": {"x": null, "y": 2}, "name": "renamed"}))).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.body["version"], 2);
    assert_eq!(r.body["config"], json!({"tags": ["t"]}));
    assert_eq!(r.body["metadata"], json!({"team": "a", "y": 2}));
    assert_eq!(r.body["name"], "renamed");
    assert_error(&t.call(Method::PATCH, &format!("/assistants/{id}"), Some(json!({"graph_id": "missing"}))).await, 404, "graph_not_found");
    // versions newest first, without updated_at
    let r = t.post(&format!("/assistants/{id}/versions"), json!({})).await;
    let vs = r.body.as_array().unwrap();
    assert_eq!(vs.len(), 2);
    assert_eq!(vs[0]["version"], 2);
    assert_eq!(vs[1]["version"], 1);
    assert_eq!(keys(&vs[0]), sorted(&ASSISTANT_KEYS[..9]));
    let r = t.post(&format!("/assistants/{id}/versions"), json!({"metadata": {"y": 2}})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 1);
    // latest restores version 1
    let r = t.post(&format!("/assistants/{id}/latest"), json!({"version": 1})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["version"], 1);
    assert_eq!(r.body["config"], json!({"configurable": {"temperature": 1}}));
    assert_eq!(t.get(&format!("/assistants/{id}")).await.body["name"], "Untitled");
    assert_error(&t.post(&format!("/assistants/{id}/latest"), json!({"version": 9})).await, 404, "version_not_found");
    assert_error(&t.post(&format!("/assistants/{id}/latest"), json!({})).await, 422, "validation_error");
    // a PATCH after set_latest continues numbering from the max version
    let r = t.call(Method::PATCH, &format!("/assistants/{id}"), Some(json!({"description": "d"}))).await;
    assert_eq!(r.body["version"], 3);
    // delete with delete_threads=true removes threads bound to the assistant
    let th = t.post("/threads", json!({"metadata": {"assistant_id": id, "graph_id": "agent"}})).await;
    let other = t.post("/threads", json!({"metadata": {"assistant_id": "someone-else"}})).await;
    let r = t.call(Method::DELETE, &format!("/assistants/{id}?delete_threads=true"), None).await;
    assert_eq!(r.status, 204);
    assert!(r.raw.is_empty());
    assert_eq!(t.get(&format!("/assistants/{id}")).await.status, 404);
    assert_eq!(t.get(&format!("/threads/{}", th.body["thread_id"].as_str().unwrap())).await.status, 404);
    assert_eq!(t.get(&format!("/threads/{}", other.body["thread_id"].as_str().unwrap())).await.status, 200);
    assert_eq!(t.call(Method::DELETE, &format!("/assistants/{id}"), None).await.status, 404);
    t.shutdown().await;
}

async fn assistants_search_and_count(b: Backend) {
    let t = start(b).await;
    let tag = uuid::Uuid::new_v4().to_string();
    for (i, name) in ["Alpha bot", "beta BOT", "gamma"].iter().enumerate() {
        let r = t.post("/assistants", json!({"graph_id": "agent", "name": name, "metadata": {"tag": tag, "i": i, "nested": {"k": [i]}}})).await;
        assert_eq!(r.status, 200);
    }
    let r = t.post("/assistants/search", json!({"metadata": {"tag": tag}})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 3);
    assert!(r.headers.get("x-pagination-next").is_none());
    assert_eq!(r.headers["x-pagination-total"], "3");
    // name: case-insensitive substring
    let r = t.post("/assistants/search", json!({"metadata": {"tag": tag}, "name": "bot", "sort_by": "name", "sort_order": "asc"})).await;
    let names: Vec<&str> = r.body.as_array().unwrap().iter().map(|a| a["name"].as_str().unwrap()).collect();
    assert_eq!(names, vec!["Alpha bot", "beta BOT"]);
    // nested containment
    let r = t.post("/assistants/search", json!({"metadata": {"tag": tag, "nested": {"k": [2]}}})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 1);
    assert_eq!(r.body[0]["name"], "gamma");
    // pagination + default order (created_at desc)
    let r = t.post("/assistants/search", json!({"metadata": {"tag": tag}, "limit": 2})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 2);
    assert_eq!(r.headers["x-pagination-next"], "2");
    assert_eq!(r.body[0]["name"], "gamma");
    let r = t.post("/assistants/search", json!({"metadata": {"tag": tag}, "limit": 2, "offset": 2})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 1);
    assert!(r.headers.get("x-pagination-next").is_none());
    // select
    let r = t.post("/assistants/search", json!({"metadata": {"tag": tag}, "select": ["assistant_id", "name"]})).await;
    assert_eq!(keys(&r.body[0]), sorted(&["assistant_id", "name"]));
    // graph filter includes the default assistant
    let r = t.post("/assistants/search", json!({"graph_id": "agent", "metadata": {"created_by": "system"}})).await;
    assert_eq!(r.body[0]["assistant_id"], DEFAULT_ID);
    // count matches search
    assert_eq!(t.post("/assistants/count", json!({"metadata": {"tag": tag}})).await.body, json!(3));
    assert_eq!(t.post("/assistants/count", json!({"metadata": {"tag": tag}, "name": "BOT"})).await.body, json!(2));
    // invalid parameters
    assert_eq!(t.post("/assistants/search", json!({"sort_by": "bogus"})).await.body["param"], "sort_by");
    assert_eq!(t.post("/assistants/search", json!({"select": ["bogus"]})).await.body["param"], "select");
    assert_eq!(t.post("/assistants/search", json!({"limit": 0})).await.status, 422);
    assert_eq!(t.post("/assistants/search", json!({"limit": 1001})).await.status, 422);
    assert_eq!(t.post("/assistants/search", json!({"offset": -1})).await.status, 422);
    t.shutdown().await;
}

async fn deny_list(b: Backend) {
    let t = start(b).await;
    for (body, param) in [
        (json!({"graph_id": "agent", "config": {"configurable": {"api_key": "sk-x"}}}), "config.configurable.api_key"),
        (json!({"graph_id": "agent", "config": {"configurable": {"llm": {"base_url": "http://evil"}}}}), "config.configurable.llm.base_url"),
        (json!({"graph_id": "agent", "config": {"configurable": {"__pregel_send": 1}}}), "config.configurable.__pregel_send"),
        (json!({"graph_id": "agent", "context": {"Azure-Endpoint": "x"}}), "context.Azure-Endpoint"),
    ] {
        let r = t.post("/assistants", body).await;
        assert_error(&r, 422, "forbidden_configurable_key");
        assert_eq!(r.body["param"], param);
        assert!(!r.body.to_string().contains("sk-x"));
    }
    // server-owned keys are silently dropped
    let r = t.post("/assistants", json!({"graph_id": "agent", "config": {"configurable": {"thread_id": "t", "user_id": "u", "model_name": "m"}}})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["config"], json!({"configurable": {"model_name": "m"}}));
    // also on PATCH
    let id = r.body["assistant_id"].as_str().unwrap().to_string();
    assert_error(&t.call(Method::PATCH, &format!("/assistants/{id}"), Some(json!({"context": {"x": {"password": "p"}}}))).await, 422, "forbidden_configurable_key");
    let big = "x".repeat(70 * 1024);
    assert_error(&t.post("/assistants", json!({"graph_id": "agent", "context": {"blob": big}})).await, 422, "config_too_large");
    t.shutdown().await;
}

async fn threads_crud(b: Backend) {
    let t = start(b).await;
    let r = t.post("/threads", json!({})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(keys(&r.body), sorted(&THREAD_KEYS));
    assert_eq!(r.body["status"], "idle");
    assert_eq!(r.body["values"], Value::Null);
    assert_eq!(r.body["interrupts"], json!({}));
    assert_eq!(r.body["metadata"], json!({}));
    for k in ["created_at", "updated_at", "state_updated_at"] {
        assert_ts(&r.body[k]);
    }
    let id = uuid::Uuid::new_v4().to_string();
    let r = t.post("/threads", json!({"thread_id": id, "metadata": {"a": 1, "b": 2}})).await;
    assert_eq!(r.body["thread_id"], id);
    assert_error(&t.post("/threads", json!({"thread_id": id})).await, 409, "thread_exists");
    let r = t.post("/threads", json!({"thread_id": id, "metadata": {"z": 1}, "if_exists": "do_nothing"})).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["metadata"], json!({"a": 1, "b": 2}));
    assert_error(&t.post("/threads", json!({"thread_id": "nope"})).await, 422, "invalid_uuid");
    assert_error(&t.get("/threads/%2E%2E").await, 422, "invalid_uuid");
    assert_error(&t.get(&format!("/threads/{}", uuid::Uuid::new_v4())).await, 404, "thread_not_found");
    // PATCH merges metadata; Prefer: return=minimal -> 204 empty
    let r = t.call(Method::PATCH, &format!("/threads/{id}"), Some(json!({"metadata": {"a": null, "c": 3}}))).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["metadata"], json!({"b": 2, "c": 3}));
    let r = t.req(Method::PATCH, &format!("/threads/{id}"), Some(json!({"metadata": {"d": 4}, "ttl": 60})), &[("x-api-key", KEY), ("prefer", "return=minimal")]).await;
    assert_eq!(r.status, 204);
    assert!(r.raw.is_empty());
    // include
    let r = t.get(&format!("/threads/{id}?include=ttl,error")).await;
    assert_eq!(r.body["metadata"]["d"], 4);
    assert_eq!(r.body["ttl"]["strategy"], "delete");
    assert_eq!(r.body["ttl"]["ttl"], 60.0);
    assert_ts(&r.body["ttl"]["expires_at"]);
    assert_eq!(r.body["error"], Value::Null);
    let r = t.get(&format!("/threads/{id}?include=config&include=context")).await;
    assert_eq!(r.body["config"], json!({}));
    assert_eq!(r.body["context"], json!({}));
    assert_eq!(t.get(&format!("/threads/{id}?include=bogus")).await.body["param"], "include");
    assert_error(&t.call(Method::PATCH, &format!("/threads/{}", uuid::Uuid::new_v4()), Some(json!({"metadata": {}}))).await, 404, "thread_not_found");
    // delete
    let r = t.call(Method::DELETE, &format!("/threads/{id}"), None).await;
    assert_eq!(r.status, 204);
    assert_error(&t.get(&format!("/threads/{id}")).await, 404, "thread_not_found");
    assert_error(&t.call(Method::DELETE, &format!("/threads/{id}"), None).await, 404, "thread_not_found");
    // malformed JSON -> 400; oversized declared body -> 413
    let r = t.req(Method::POST, "/threads", None, &[("x-api-key", KEY), ("content-length", "30000000")]).await;
    assert_eq!(r.status, 413);
    t.shutdown().await;
}

async fn threads_search_and_count(b: Backend) {
    let t = start(b).await;
    let tag = uuid::Uuid::new_v4().to_string();
    let mut ids = Vec::new();
    for i in 0..3 {
        let r = t.post("/threads", json!({"metadata": {"tag": tag, "i": i, "graph_id": "agent"}})).await;
        ids.push(r.body["thread_id"].as_str().unwrap().to_string());
    }
    // give the middle thread values and pending tasks (status interrupted)
    let r = t.post(&format!("/threads/{}/state", ids[1]), json!({"values": {"value": "v1", "messages": [{"role": "user", "content": "hello"}]}, "as_node": "step1"})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let r = t.post("/threads/search", json!({"metadata": {"tag": tag}})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 3);
    assert_eq!(r.headers["x-pagination-total"], "3");
    let r = t.post("/threads/search", json!({"metadata": {"tag": tag}, "values": {"value": "v1"}})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 1);
    assert_eq!(r.body[0]["thread_id"], ids[1]);
    let r = t.post("/threads/search", json!({"metadata": {"tag": tag}, "status": "interrupted"})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 1);
    let r = t.post("/threads/search", json!({"ids": [ids[0], ids[2]], "sort_by": "thread_id", "sort_order": "asc"})).await;
    let got: Vec<&str> = r.body.as_array().unwrap().iter().map(|x| x["thread_id"].as_str().unwrap()).collect();
    let mut want = vec![ids[0].as_str(), ids[2].as_str()];
    want.sort();
    assert_eq!(got, want);
    // select + extract
    let r = t.post("/threads/search", json!({"ids": [ids[1]], "select": ["thread_id", "status"], "extract": {"last": "values.messages.-1.content", "who": "metadata.i", "none": "values.nope"}})).await;
    assert_eq!(keys(&r.body[0]), sorted(&["thread_id", "status", "extracted"]));
    assert_eq!(r.body[0]["extracted"], json!({"last": "hello", "who": 1, "none": null}));
    // pagination
    let r = t.post("/threads/search", json!({"metadata": {"tag": tag}, "limit": 1, "offset": 1})).await;
    assert_eq!(r.headers["x-pagination-next"], "2");
    // count
    assert_eq!(t.post("/threads/count", json!({"metadata": {"tag": tag}})).await.body, json!(3));
    assert_eq!(t.post("/threads/count", json!({"metadata": {"tag": tag}, "status": "idle"})).await.body, json!(2));
    assert_eq!(t.post("/threads/count", json!({"metadata": {"tag": tag}, "values": {"value": "v1"}})).await.body, json!(1));
    // invalid
    assert_eq!(t.post("/threads/search", json!({"status": "sleeping"})).await.body["param"], "status");
    assert_eq!(t.post("/threads/search", json!({"ids": ["x"]})).await.body["code"], "invalid_uuid");
    assert_eq!(t.post("/threads/search", json!({"sort_by": "nope"})).await.status, 422);
    t.shutdown().await;
}

async fn thread_state_and_status(b: Backend) {
    let t = start(b).await;
    // a thread without a graph: empty state form; updates need a graph
    let bare = t.post("/threads", json!({})).await.body["thread_id"].as_str().unwrap().to_string();
    let r = t.get(&format!("/threads/{bare}/state")).await;
    assert_eq!(r.status, 200);
    assert_eq!(keys(&r.body), sorted(&STATE_KEYS));
    assert_eq!(r.body["values"], json!({}));
    assert_eq!(r.body["metadata"], json!({}));
    assert_eq!(r.body["checkpoint"], json!({"thread_id": bare, "checkpoint_ns": "", "checkpoint_id": null, "checkpoint_map": {}}));
    assert_eq!(r.body["parent_checkpoint"], Value::Null);
    assert_error(&t.post(&format!("/threads/{bare}/state"), json!({"values": {"value": 1}})).await, 422, "graph_id_required");

    let id = t.post("/threads", json!({"metadata": {"graph_id": "agent"}})).await.body["thread_id"].as_str().unwrap().to_string();
    let empty = t.get(&format!("/threads/{id}/state")).await;
    assert_eq!(empty.body["checkpoint"]["checkpoint_id"], Value::Null);
    // update as step1 -> step2 pending -> interrupted
    let r = t.post(&format!("/threads/{id}/state"), json!({"values": {"value": "x", "messages": [{"type": "human", "content": [{"type": "text", "text": "hi"}], "id": "m1"}]}, "as_node": "step1"})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(keys(&r.body), vec!["checkpoint"]);
    assert_eq!(keys(&r.body["checkpoint"]), sorted(&CHECKPOINT_KEYS));
    let first_cp = r.body["checkpoint"]["checkpoint_id"].as_str().unwrap().to_string();
    let th = t.get(&format!("/threads/{id}")).await;
    assert_eq!(th.body["status"], "interrupted");
    assert_eq!(th.body["values"]["value"], "x");
    // messages are stored natively and served in the LangChain shape
    assert_eq!(th.body["values"]["messages"][0]["type"], "human");
    assert_eq!(th.body["values"]["messages"][0]["content"], "hi");
    assert!(th.body["values"]["messages"][0].get("role").is_none());
    let st = t.get(&format!("/threads/{id}/state")).await;
    assert_eq!(keys(&st.body), sorted(&STATE_KEYS));
    assert_eq!(st.body["next"], json!(["step2"]));
    assert_eq!(st.body["values"]["messages"][0]["type"], "human");
    assert_eq!(st.body["metadata"]["source"], "update");
    assert_ts(&json!(st.body["created_at"].as_str().unwrap()));
    let task = &st.body["tasks"][0];
    assert_eq!(keys(task), sorted(&["id", "name", "error", "interrupts", "checkpoint", "state", "result"]));
    assert_eq!(task["name"], "step2");
    // select
    let r = t.get(&format!("/threads/{id}/state?select=values.messages")).await;
    assert_eq!(keys(&r.body), vec!["values"]);
    assert_eq!(keys(&r.body["values"]), vec!["messages"]);
    assert_eq!(t.get(&format!("/threads/{id}/state?select=bogus")).await.status, 422);
    // finish with step2 -> idle
    let r = t.post(&format!("/threads/{id}/state"), json!({"values": {"value": "y"}, "as_node": "step2"})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    let th = t.get(&format!("/threads/{id}")).await;
    assert_eq!(th.body["status"], "idle");
    assert_eq!(th.body["values"]["value"], "y");
    // state at a past checkpoint, by id and by address
    let r = t.get(&format!("/threads/{id}/state/{first_cp}")).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.body["values"]["value"], "x");
    assert_eq!(r.body["checkpoint"]["checkpoint_id"], first_cp);
    let r = t.post(&format!("/threads/{id}/state/checkpoint"), json!({"checkpoint": {"checkpoint_id": first_cp}})).await;
    assert_eq!(r.body["values"]["value"], "x");
    // {thread_id} alone equals GET /state
    let latest = t.get(&format!("/threads/{id}/state")).await;
    let r = t.post(&format!("/threads/{id}/state/checkpoint"), json!({"checkpoint": {"thread_id": id}})).await;
    assert_eq!(r.body, latest.body);
    let unknown = "1ef00000-0000-6000-8000-000000000000";
    assert_error(&t.get(&format!("/threads/{id}/state/{unknown}")).await, 404, "checkpoint_not_found");
    assert_error(&t.post(&format!("/threads/{id}/state"), json!({"values": {}, "checkpoint_id": unknown})).await, 404, "checkpoint_not_found");
    assert_error(&t.post(&format!("/threads/{id}/state/checkpoint"), json!({"checkpoint": {"thread_id": bare}})).await, 422, "checkpoint_thread_mismatch");
    // fork from the past checkpoint
    let r = t.post(&format!("/threads/{id}/state"), json!({"values": {"value": "fork"}, "checkpoint": {"checkpoint_id": first_cp}, "as_node": "step1"})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(t.get(&format!("/threads/{id}")).await.body["values"]["value"], "fork");
    // engine errors -> 422
    assert_error(&t.post(&format!("/threads/{id}/state"), json!({"values": {"value": 1}, "as_node": "nope"})).await, 422, "invalid_update");
    assert_error(&t.post(&format!("/threads/{id}/state"), json!({"values": {"messages": [{"type": "human", "content": [{"type": "image_url"}]}]}, "as_node": "step1"})).await, 422, "unsupported_content_block");
    assert_error(&t.get(&format!("/threads/{}/state", uuid::Uuid::new_v4())).await, 404, "thread_not_found");
    t.shutdown().await;
}

async fn thread_history(b: Backend) {
    let t = start(b).await;
    let id = t.post("/threads", json!({"metadata": {"graph_id": "agent"}})).await.body["thread_id"].as_str().unwrap().to_string();
    let mut cps = Vec::new();
    for (i, node) in ["step1", "step2", "step1", "step2"].iter().enumerate() {
        let r = t.post(&format!("/threads/{id}/state"), json!({"values": {"value": i}, "as_node": node})).await;
        assert_eq!(r.status, 200, "{}", r.body);
        cps.push(r.body["checkpoint"]["checkpoint_id"].as_str().unwrap().to_string());
    }
    let r = t.post(&format!("/threads/{id}/history"), json!({})).await;
    let h = r.body.as_array().unwrap();
    assert_eq!(h.len(), 4);
    assert_eq!(keys(&h[0]), sorted(&STATE_KEYS));
    let got: Vec<&str> = h.iter().map(|s| s["checkpoint"]["checkpoint_id"].as_str().unwrap()).collect();
    let mut want: Vec<&str> = cps.iter().map(String::as_str).collect();
    want.reverse();
    assert_eq!(got, want, "newest first");
    assert_eq!(h[0]["parent_checkpoint"]["checkpoint_id"], cps[2]);
    let r = t.post(&format!("/threads/{id}/history"), json!({"limit": 2})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 2);
    let r = t.post(&format!("/threads/{id}/history"), json!({"before": cps[2]})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 2);
    assert_eq!(r.body[0]["checkpoint"]["checkpoint_id"], cps[1]);
    let r = t.post(&format!("/threads/{id}/history"), json!({"before": {"checkpoint_id": cps[1]}})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 1);
    let r = t.post(&format!("/threads/{id}/history"), json!({"metadata": {"step": 1}})).await;
    assert_eq!(r.body.as_array().unwrap().len(), 1);
    let r = t.post(&format!("/threads/{id}/history"), json!({"select": ["checkpoint"]})).await;
    assert_eq!(keys(&r.body[0]), vec!["checkpoint"]);
    assert_eq!(t.post(&format!("/threads/{id}/history"), json!({"limit": 0})).await.status, 422);
    assert_error(&t.post(&format!("/threads/{}/history", uuid::Uuid::new_v4()), json!({})).await, 404, "thread_not_found");
    t.shutdown().await;
}

async fn thread_copy_and_prune(b: Backend) {
    let t = start(b).await;
    let id = t.post("/threads", json!({"metadata": {"graph_id": "agent", "k": "v"}})).await.body["thread_id"].as_str().unwrap().to_string();
    for (i, node) in ["step1", "step2", "step1"].iter().enumerate() {
        assert_eq!(t.post(&format!("/threads/{id}/state"), json!({"values": {"value": i}, "as_node": node})).await.status, 200);
    }
    // bodiless POST
    let r = t.call(Method::POST, &format!("/threads/{id}/copy"), None).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(keys(&r.body), sorted(&THREAD_KEYS));
    let copy = r.body["thread_id"].as_str().unwrap().to_string();
    assert_ne!(copy, id);
    assert_eq!(r.body["metadata"], json!({"graph_id": "agent", "k": "v"}));
    assert_eq!(r.body["status"], "interrupted");
    assert_eq!(r.body["values"]["value"], 2);
    let ids = |v: &Value| -> Vec<String> { v.as_array().unwrap().iter().map(|s| s["checkpoint"]["checkpoint_id"].as_str().unwrap().to_string()).collect() };
    let src_h = t.post(&format!("/threads/{id}/history"), json!({})).await;
    let dst_h = t.post(&format!("/threads/{copy}/history"), json!({})).await;
    assert_eq!(ids(&src_h.body), ids(&dst_h.body), "identical checkpoint ids");
    assert_eq!(dst_h.body[0]["checkpoint"]["thread_id"], copy);
    assert_error(&t.call(Method::POST, &format!("/threads/{}/copy", uuid::Uuid::new_v4()), None).await, 404, "thread_not_found");
    // prune keep_latest on the copy, delete on the source; missing ids are skipped
    let missing = uuid::Uuid::new_v4().to_string();
    let r = t.post("/threads/prune", json!({"thread_ids": [copy, missing], "strategy": "keep_latest"})).await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.body, json!({"pruned_count": 1}));
    let h = t.post(&format!("/threads/{copy}/history"), json!({})).await;
    assert_eq!(h.body.as_array().unwrap().len(), 1);
    assert_eq!(t.get(&format!("/threads/{copy}/state")).await.body["values"]["value"], 2);
    let r = t.post("/threads/prune", json!({"thread_ids": [id]})).await;
    assert_eq!(r.body, json!({"pruned_count": 1}));
    assert_eq!(t.get(&format!("/threads/{id}")).await.status, 404);
    assert_eq!(t.post("/threads/prune", json!({"thread_ids": ["x"]})).await.status, 422);
    assert_eq!(t.post("/threads/prune", json!({"thread_ids": [], "strategy": "bogus"})).await.status, 422);
    t.shutdown().await;
}

async fn thread_supersteps(b: Backend) {
    let t = start(b).await;
    let r = t
        .post(
            "/threads",
            json!({"metadata": {"graph_id": "agent"}, "supersteps": [
                {"updates": [{"values": {"value": "a", "messages": [{"type": "human", "content": "hey"}]}, "as_node": "step2"}]},
                {"updates": [{"values": {"value": "b"}, "as_node": "step1"}]}
            ]}),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.body);
    assert_eq!(r.body["values"]["value"], "b");
    assert_eq!(r.body["values"]["messages"][0]["type"], "human");
    assert_eq!(r.body["status"], "interrupted");
    let id = r.body["thread_id"].as_str().unwrap();
    assert_eq!(t.post(&format!("/threads/{id}/history"), json!({})).await.body.as_array().unwrap().len(), 2);
    assert_error(&t.post("/threads", json!({"supersteps": [{"updates": [{"values": {}, "as_node": "step1"}]}]})).await, 422, "graph_id_required");
    let r = t.post("/threads", json!({"metadata": {"graph_id": "agent"}, "supersteps": [{"updates": [{"values": {}, "command": {"goto": "x"}, "as_node": "step1"}]}]})).await;
    assert_error(&r, 422, "supersteps_command_unsupported");
    // a failing superstep leaves no thread behind
    let tid = uuid::Uuid::new_v4().to_string();
    let r = t.post("/threads", json!({"thread_id": tid, "metadata": {"graph_id": "agent"}, "supersteps": [{"updates": [{"values": {}, "as_node": "nope"}]}]})).await;
    assert_error(&r, 422, "invalid_update");
    assert_eq!(t.get(&format!("/threads/{tid}")).await.status, 404);
    t.shutdown().await;
}

async fn thread_ttl_sweep(b: Backend) {
    let t = start(b).await;
    let gone = t.post("/threads", json!({"ttl": {"ttl": 0.0001, "strategy": "delete"}})).await.body["thread_id"].as_str().unwrap().to_string();
    let kept = t.post("/threads", json!({"metadata": {"graph_id": "agent"}, "ttl": {"ttl": 0.0001, "strategy": "keep_latest"}})).await.body["thread_id"].as_str().unwrap().to_string();
    let forever = t.post("/threads", json!({})).await.body["thread_id"].as_str().unwrap().to_string();
    for node in ["step1", "step2"] {
        assert_eq!(t.post(&format!("/threads/{kept}/state"), json!({"values": {"value": node}, "as_node": node})).await.status, 200);
    }
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    let n = warpra_server::api::threads::sweep_expired_threads(&t.app.state, 100).await.unwrap();
    assert_eq!(n, 2);
    assert_eq!(t.get(&format!("/threads/{gone}")).await.status, 404);
    let k = t.get(&format!("/threads/{kept}?include=ttl")).await;
    assert_eq!(k.status, 200);
    assert_eq!(k.body["ttl"]["expires_at"], Value::Null, "keep_latest clears expires_at");
    assert_eq!(t.post(&format!("/threads/{kept}/history"), json!({})).await.body.as_array().unwrap().len(), 1);
    assert_eq!(t.get(&format!("/threads/{forever}")).await.status, 200);
    assert_eq!(warpra_server::api::threads::sweep_expired_threads(&t.app.state, 100).await.unwrap(), 0);
    assert_eq!(t.post("/threads", json!({"ttl": -1})).await.status, 422);
    t.shutdown().await;
}

async fn store_routes(b: Backend) {
    let t = start(b).await;
    let root = format!("ns{}", uuid::Uuid::new_v4().simple());
    let r = t.call(Method::PUT, "/store/items", Some(json!({"namespace": [root, "docs"], "key": "k1", "value": {"title": "a", "n": 1}}))).await;
    assert_eq!(r.status, 204, "{}", r.body);
    let r = t.get(&format!("/store/items?namespace={root}.docs&key=k1")).await;
    assert_eq!(r.status, 200);
    assert_eq!(keys(&r.body), sorted(&["namespace", "key", "value", "created_at", "updated_at"]));
    assert_eq!(r.body["namespace"], json!([root, "docs"]));
    assert_eq!(r.body["value"], json!({"title": "a", "n": 1}));
    assert_ts(&r.body["created_at"]);
    // missing -> 200 null
    let r = t.get(&format!("/store/items?namespace={root}.docs&key=missing")).await;
    assert_eq!(r.status, 200);
    assert_eq!(r.raw, b"null");
    // namespace and value rules
    for (ns, code) in [(json!([]), "invalid_namespace"), (json!(["a.b"]), "invalid_namespace"), (json!(["langgraph", "x"]), "invalid_namespace"), (json!(["nexura_lgs"]), "invalid_namespace"), (json!(["", "x"]), "invalid_namespace")] {
        assert_error(&t.call(Method::PUT, "/store/items", Some(json!({"namespace": ns, "key": "k", "value": {}}))).await, 422, code);
    }
    assert_eq!(t.call(Method::PUT, "/store/items", Some(json!({"namespace": [root], "key": "k", "value": [1]}))).await.body["param"], "value");
    assert_eq!(t.call(Method::PUT, "/store/items", Some(json!({"namespace": [root], "value": {}}))).await.body["param"], "key");
    assert_eq!(t.get("/store/items?key=k").await.status, 422);
    assert_eq!(t.get(&format!("/store/items?namespace={root}")).await.status, 422);
    // search with filter operators, limit / offset; namespaces
    for i in 2..6 {
        let ns = if i % 2 == 0 { json!([root, "docs"]) } else { json!([root, "notes", "x"]) };
        assert_eq!(t.call(Method::PUT, "/store/items", Some(json!({"namespace": ns, "key": format!("k{i}"), "value": {"n": i}, "index": false}))).await.status, 204);
    }
    let r = t.post("/store/items/search", json!({"namespace_prefix": [root], "limit": 100})).await;
    assert_eq!(r.body["items"].as_array().unwrap().len(), 5);
    assert!(r.body["items"][0].get("score").is_none(), "no score without semantic query");
    let r = t.post("/store/items/search", json!({"namespace_prefix": [root], "filter": {"n": {"$gte": 3}}, "query": "ignored without index"})).await;
    let mut ns: Vec<i64> = r.body["items"].as_array().unwrap().iter().map(|i| i["value"]["n"].as_i64().unwrap()).collect();
    ns.sort();
    assert_eq!(ns, vec![3, 4, 5]);
    let r = t.post("/store/items/search", json!({"namespace_prefix": [root, "docs"], "filter": {"n": 2}})).await;
    assert_eq!(r.body["items"].as_array().unwrap().len(), 1);
    let r = t.post("/store/items/search", json!({"namespace_prefix": [root], "limit": 2, "offset": 4})).await;
    assert_eq!(r.body["items"].as_array().unwrap().len(), 1);
    assert_eq!(t.post("/store/items/search", json!({"limit": 0})).await.status, 422);
    let r = t.post("/store/namespaces", json!({"prefix": [root]})).await;
    let mut got: Vec<Value> = r.body["namespaces"].as_array().unwrap().clone();
    got.sort_by_key(|v| v.to_string());
    assert_eq!(got, vec![json!([root, "docs"]), json!([root, "notes", "x"])]);
    let r = t.post("/store/namespaces", json!({"prefix": [root], "max_depth": 2})).await;
    let mut got: Vec<Value> = r.body["namespaces"].as_array().unwrap().clone();
    got.sort_by_key(|v| v.to_string());
    assert_eq!(got, vec![json!([root, "docs"]), json!([root, "notes"])]);
    let r = t.post("/store/namespaces", json!({"prefix": [root], "suffix": ["x"]})).await;
    assert_eq!(r.body["namespaces"], json!([[root, "notes", "x"]]));
    let r = t.post("/store/namespaces", json!({"prefix": [root, "*"], "suffix": ["docs"]})).await;
    assert_eq!(r.body["namespaces"], json!([[root, "docs"]]));
    // delete reads its JSON body; deleting again is fine
    let r = t.call(Method::DELETE, "/store/items", Some(json!({"namespace": [root, "docs"], "key": "k1"}))).await;
    assert_eq!(r.status, 204);
    assert_eq!(t.get(&format!("/store/items?namespace={root}.docs&key=k1")).await.body, Value::Null);
    assert_eq!(t.call(Method::DELETE, "/store/items", Some(json!({"namespace": [root, "docs"], "key": "k1"}))).await.status, 204);
    // TTL: an item with a tiny TTL disappears
    let r = t.call(Method::PUT, "/store/items", Some(json!({"namespace": [root, "ttl"], "key": "t", "value": {"a": 1}, "ttl": 0.0001}))).await;
    assert_eq!(r.status, 204, "{}", r.body);
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    assert_eq!(t.get(&format!("/store/items?namespace={root}.ttl&key=t&refresh_ttl=false")).await.body, Value::Null);
    let r = t.call(Method::PUT, "/store/items", Some(json!({"namespace": [root, "ttl"], "key": "long", "value": {"a": 1}, "ttl": 60}))).await;
    assert_eq!(r.status, 204);
    assert_eq!(t.get(&format!("/store/items?namespace={root}.ttl&key=long&refresh_ttl=true")).await.body["value"], json!({"a": 1}));
    assert_eq!(t.call(Method::PUT, "/store/items", Some(json!({"namespace": [root], "key": "k", "value": {}, "ttl": -5}))).await.body["param"], "ttl");
    t.shutdown().await;
}

/// Without run components (`ServerBuilder::without_run_components`) every run / cron route answers 501.
async fn run_and_cron_seams(b: Backend) {
    let dir = matches!(b, Backend::Sqlite).then(|| tempfile::tempdir().unwrap());
    let app = builder(&b, dir.as_ref(), &[], json!({})).without_run_components().build().unwrap().app().await.unwrap();
    let t = TestApp { app, dir };
    let tid = uuid::Uuid::new_v4();
    let rid = uuid::Uuid::new_v4();
    let cases: Vec<(Method, String)> = vec![
        (Method::POST, "/runs".into()),
        (Method::POST, "/runs/stream".into()),
        (Method::POST, "/runs/wait".into()),
        (Method::POST, "/runs/batch".into()),
        (Method::POST, "/runs/cancel".into()),
        (Method::GET, format!("/threads/{tid}/runs")),
        (Method::POST, format!("/threads/{tid}/runs")),
        (Method::POST, format!("/threads/{tid}/runs/stream")),
        (Method::POST, format!("/threads/{tid}/runs/wait")),
        (Method::GET, format!("/threads/{tid}/runs/{rid}")),
        (Method::DELETE, format!("/threads/{tid}/runs/{rid}")),
        (Method::GET, format!("/threads/{tid}/runs/{rid}/join")),
        (Method::GET, format!("/threads/{tid}/runs/{rid}/stream")),
        (Method::POST, format!("/threads/{tid}/runs/{rid}/cancel")),
        (Method::GET, format!("/threads/{tid}/stream")),
        (Method::POST, format!("/threads/{tid}/runs/crons")),
        (Method::POST, "/runs/crons".into()),
        (Method::POST, "/runs/crons/search".into()),
        (Method::POST, "/runs/crons/count".into()),
        (Method::PATCH, format!("/runs/crons/{rid}")),
        (Method::DELETE, format!("/runs/crons/{rid}")),
    ];
    for (m, p) in cases {
        let body = if p == "/runs/batch" { json!([{"assistant_id": "agent"}]) } else { json!({"assistant_id": "agent", "schedule": "* * * * *", "status": "all"}) };
        let r = t.call(m.clone(), &p, Some(body)).await;
        assert_eq!(r.status, 501, "{m} {p}: {}", r.body);
        assert!(["runs_unavailable", "crons_unavailable"].contains(&r.body["code"].as_str().unwrap_or("")), "{m} {p}: {}", r.body);
    }
    assert_error(&t.post(&format!("/threads/{tid}/commands"), json!({})).await, 501, "protocol_v3_unsupported");
    assert_error(&t.post(&format!("/threads/{tid}/stream/events"), json!({})).await, 501, "protocol_v3_unsupported");
    // seams are behind auth too
    assert_eq!(t.req(Method::POST, "/runs", None, &[]).await.status, 401);
    t.shutdown().await;
}

async fn migrations_ledger(b: Backend) {
    let t = start(b.clone()).await;
    assert_eq!(t.app.state.meta.applied_migrations().await.unwrap(), vec![1]);
    match &t.app.state.handles {
        warpra_server::state::BackendHandles::Sqlite(pool) => {
            assert!(warpra_server::db::migrations::migrate_sqlite(pool).await.unwrap().is_empty(), "idempotent");
            sqlx::query("INSERT INTO nexura_lgs_migrations (version, name, applied_at) VALUES (99, 'future', 'x')").execute(pool).await.unwrap();
            assert!(warpra_server::db::migrations::migrate_sqlite(pool).await.is_err(), "downgrade protection");
        }
        warpra_server::state::BackendHandles::Postgres(pool) => {
            // concurrent runners apply nothing twice (advisory lock)
            let (a, b2) = tokio::join!(warpra_server::db::migrations::migrate_postgres(pool), warpra_server::db::migrations::migrate_postgres(pool));
            assert!(a.unwrap().is_empty() && b2.unwrap().is_empty());
            sqlx::query("INSERT INTO nexura_lgs_migrations (version, name, applied_at) VALUES (99, 'future', now())").execute(pool).await.unwrap();
            assert!(warpra_server::db::migrations::migrate_postgres(pool).await.is_err(), "downgrade protection");
        }
        warpra_server::state::BackendHandles::Memory(_) => {}
    }
    t.shutdown().await;
}

/// Thread status rule 2 from a failed task recorded in the latest checkpoint (`__error__` write), cleared
/// by `POST /state`.
async fn error_status_from_checkpoint(b: Backend) {
    let t = start(b).await;
    let id = t.post("/threads", json!({"metadata": {"graph_id": "agent"}})).await.body["thread_id"].as_str().unwrap().to_string();
    let r = t.post(&format!("/threads/{id}/state"), json!({"values": {"value": 1}, "as_node": "step1"})).await;
    let cp = r.body["checkpoint"]["checkpoint_id"].as_str().unwrap().to_string();
    let st = t.get(&format!("/threads/{id}/state")).await;
    let task_id = st.body["tasks"][0]["id"].as_str().unwrap().to_string();
    // the engine records a failed task as an `__error__` pending write of the checkpoint
    let addr = warpra::CheckpointConfig { thread_id: id.clone(), checkpoint_ns: String::new(), checkpoint_id: Some(cp) };
    t.app.state.saver.put_writes(&addr, &[("__error__".to_string(), json!({"message": "boom"}))], &task_id, "").await.unwrap();
    let tid = uuid::Uuid::parse_str(&id).unwrap();
    let row = t.app.state.meta.get_thread(tid).await.unwrap().unwrap();
    let g = warpra_server::threads::graph_for_thread(&t.app.state, &row, warpra_server::Access::ThreadsRead, None).await.unwrap().unwrap();
    let (row, _) = warpra_server::threads::refresh_thread_cache(&t.app.state, tid, &g, false).await.unwrap();
    assert_eq!(row.unwrap().status.as_str(), "error");
    let th = t.get(&format!("/threads/{id}?include=error")).await;
    assert_eq!(th.body["status"], "error");
    assert_eq!(th.body["error"], json!({"error": "NodeError", "message": "boom"}));
    let st = t.get(&format!("/threads/{id}/state")).await;
    assert_eq!(st.body["tasks"][0]["error"], "NodeError: boom");
    assert_eq!(t.post("/threads/search", json!({"ids": [id], "status": "error"})).await.body.as_array().unwrap().len(), 1);
    // a state update moves past the failure
    assert_eq!(t.post(&format!("/threads/{id}/state"), json!({"values": {"value": 2}, "as_node": "step2"})).await.status, 200);
    let th = t.get(&format!("/threads/{id}?include=error")).await;
    assert_eq!(th.body["status"], "idle");
    assert_eq!(th.body["error"], Value::Null);
    t.shutdown().await;
}

/// Thread status rule 1 (busy) driven through the runs table (as the run builder will).
async fn status_from_runs_table(b: Backend) {
    // API-only replica: no claim loop races the manual claim below
    let t = start_with(b, &[("WARPRA_N_JOBS_PER_WORKER", "0")], json!({})).await;
    let id = t.post("/threads", json!({"metadata": {"graph_id": "agent"}})).await.body["thread_id"].as_str().unwrap().to_string();
    let tid = uuid::Uuid::parse_str(&id).unwrap();
    let meta = t.app.state.meta.clone();
    assert!(!meta.thread_busy(tid).await.unwrap());
    let run_id = uuid::Uuid::now_v7();
    match &t.app.state.handles {
        warpra_server::state::BackendHandles::Memory(m) => {
            let now = warpra_server::util::now();
            let row = warpra_server::db::RunRow {
                run_id,
                thread_id: tid,
                assistant_id: uuid::Uuid::parse_str(DEFAULT_ID).unwrap(),
                status: warpra_server::model::RunStatus::Running,
                metadata: json!({}),
                kwargs: json!({}),
                multitask_strategy: Default::default(),
                cancel_reason: None,
                cancel_requested: None,
                run_at: now,
                attempt: 1,
                worker_id: Some("w".into()),
                lease_expires_at: None,
                started_at: Some(now),
                ended_at: None,
                output: None,
                error: None,
                webhook: None,
                next_seq: 1,
                log_truncated: false,
                created_at: now,
                updated_at: now,
            };
            m.tables().runs.insert(run_id, row);
        }
        warpra_server::state::BackendHandles::Sqlite(pool) => {
            let now = warpra_server::util::fmt_ts(&warpra_server::util::now());
            sqlx::query("INSERT INTO nexura_lgs_runs (run_id, thread_id, assistant_id, status, metadata, kwargs, multitask_strategy, run_at, created_at, updated_at) VALUES (?, ?, ?, 'running', '{}', '{}', 'enqueue', ?, ?, ?)")
                .bind(run_id.to_string()).bind(&id).bind(DEFAULT_ID).bind(&now).bind(&now).bind(&now).execute(pool).await.unwrap();
        }
        warpra_server::state::BackendHandles::Postgres(pool) => {
            sqlx::query("INSERT INTO nexura_lgs_runs (run_id, thread_id, assistant_id, status, metadata, kwargs, multitask_strategy, run_at, created_at, updated_at) VALUES ($1, $2, $3, 'pending', '{}', '{}', 'enqueue', now(), now(), now())")
                .bind(run_id).bind(tid).bind(uuid::Uuid::parse_str(DEFAULT_ID).unwrap()).execute(pool).await.unwrap();
            // the claim statement of spec 12.4 picks it up, then the status recompute marks the thread busy
            let rows = sqlx::query(warpra_server::db::postgres::CLAIM_RUNS).bind(10i64).bind("worker-1").bind(30.0f64).fetch_all(pool).await.unwrap();
            assert_eq!(rows.len(), 1);
            let again = sqlx::query(warpra_server::db::postgres::CLAIM_SPECIFIC_RUN).bind(10i64).bind("worker-2").bind(30.0f64).bind(run_id).fetch_all(pool).await.unwrap();
            assert!(again.is_empty(), "already running");
        }
    }
    assert!(meta.thread_busy(tid).await.unwrap());
    assert!(meta.thread_has_active_runs(tid).await.unwrap());
    let row = meta.recompute_thread_status(tid).await.unwrap().unwrap();
    assert_eq!(row.status.as_str(), "busy");
    assert_eq!(t.get(&format!("/threads/{id}")).await.body["status"], "busy");
    // busy threads reject state updates and copies; prune skips them
    assert_error(&t.post(&format!("/threads/{id}/state"), json!({"values": {"value": 1}, "as_node": "step1"})).await, 409, "thread_busy");
    assert_error(&t.call(Method::POST, &format!("/threads/{id}/copy"), None).await, 409, "thread_busy");
    assert_eq!(t.post("/threads/prune", json!({"thread_ids": [id]})).await.body, json!({"pruned_count": 0}));
    assert_eq!(t.post("/threads/search", json!({"ids": [id], "status": "busy"})).await.body.as_array().unwrap().len(), 1);
    // deleting the thread removes its runs as well
    assert_eq!(t.call(Method::DELETE, &format!("/threads/{id}"), None).await.status, 204);
    assert!(!meta.thread_has_active_runs(tid).await.unwrap());
    t.shutdown().await;
}
