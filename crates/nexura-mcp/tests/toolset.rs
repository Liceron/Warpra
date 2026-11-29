//! `McpToolset`: remote tools as `Arc<dyn Tool>`.

mod common;

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use common::*;
use nexura_core::{DynTool, FnTool, NexuraError, Role, ToolContext, ToolEffect, ToolOutput, ToolSpec};
use nexura_mcp::jsonrpc::codes;
use nexura_mcp::*;
use serde_json::{json, Value};

fn rich_server() -> McpServer {
    let server = server_with_tools(ServerConfig::new("srv", "1"));
    let soft: DynTool = Arc::new(FnTool::new(ToolSpec::new("soft.fail", "returns an error result", json!({})), |_a, _c| async move { Ok(ToolOutput::error("bad input")) }));
    server.add_tool(soft).unwrap();
    let hard: DynTool = Arc::new(FnTool::new(ToolSpec::new("hard", "raises", json!({})), |_a, _c| async move {
        Err(NexuraError::ToolExecution { tool: "hard".into(), message: "kaput".into() })
    }));
    server.add_tool(hard).unwrap();
    let long: DynTool = Arc::new(FnTool::new(ToolSpec::new("long", "", json!({})), |_a, _c| async move { Ok(ToolOutput::text("x".repeat(50))) }));
    server.add_tool(long).unwrap();
    let pure: DynTool = Arc::new(FnTool::new(ToolSpec::new("lookup", "pure lookup", json!({})), |_a, _c| async move { Ok(ToolOutput::text("found")) }).with_effect(ToolEffect::Pure));
    server.add_tool(pure).unwrap();
    server
}

async fn toolset(server: &McpServer, cfg: ToolsetConfig) -> McpToolset {
    let (client, conn) = connect_duplex(server, fast_config()).await;
    std::mem::forget(conn);
    McpToolset::new(client, cfg)
}

fn find(tools: &[DynTool], name: &str) -> DynTool {
    tools.iter().find(|t| t.spec().name == name).unwrap_or_else(|| panic!("no tool {name}: {:?}", tools.iter().map(|t| t.spec().name).collect::<Vec<_>>())).clone()
}

#[tokio::test]
async fn names_prefix_filters_tags_and_effects() {
    let server = rich_server();
    let cfg = ToolsetConfig {
        name: "remote".into(),
        prefix: Some("srv".into()),
        exclude: HashSet::from(["hard".to_string(), "long".to_string()]),
        read_only: HashSet::from(["echo".to_string()]),
        ..ToolsetConfig::default()
    };
    let ts = toolset(&server, cfg).await;
    let tools = ts.tools().await.unwrap();
    let mut names: Vec<String> = tools.iter().map(|t| t.spec().name).collect();
    names.sort();
    assert_eq!(names, vec!["srv_echo", "srv_lookup", "srv_soft_fail", "srv_weather"]);
    let echo = find(&tools, "srv_echo");
    assert_eq!(echo.spec().description, "Echo text");
    assert_eq!(echo.spec().parameters["properties"]["text"]["type"], "string");
    assert_eq!(echo.effect(), ToolEffect::Pure, "operator-vouched read_only");
    assert!(!echo.side_effecting());
    // server hints are tags only: `lookup` declares Pure on the server, which says nothing locally
    let lookup = find(&tools, "srv_lookup");
    assert_eq!(lookup.effect(), ToolEffect::NonIdempotent);
    assert!(lookup.side_effecting());
    let tags = lookup.tags();
    assert!(tags.contains(&"toolset:remote".to_string()));
    assert!(tags.contains(&"mcp.hint:readOnlyHint=true".to_string()), "{tags:?}");
    assert!(tags.contains(&"mcp.hint:idempotentHint=true".to_string()));
    assert!(!lookup.requires_approval());
    // include filter
    let ts2 = toolset(&server, ToolsetConfig { include: Some(HashSet::from(["echo".to_string()])), ..ToolsetConfig::default() }).await;
    let t = ts2.tools().await.unwrap();
    assert_eq!(t.len(), 1);
    assert_eq!(t[0].spec().name, "echo");
}

#[tokio::test]
async fn approval_policy_is_local_and_never_from_hints() {
    let server = rich_server();
    let always = toolset(&server, ToolsetConfig { requires_approval: ApprovalPolicy::Always, ..Default::default() }).await;
    assert!(always.tools().await.unwrap().iter().all(|t| t.requires_approval()));
    let some = toolset(&server, ToolsetConfig { requires_approval: ApprovalPolicy::Tools(HashSet::from(["hard".to_string()])), ..Default::default() }).await;
    let tools = some.tools().await.unwrap();
    assert!(find(&tools, "hard").requires_approval());
    assert!(!find(&tools, "lookup").requires_approval());
}

#[tokio::test]
async fn calls_map_results_structured_values_and_errors() {
    let server = rich_server();
    let ts = toolset(&server, ToolsetConfig { max_result_chars: Some(10), ..Default::default() }).await;
    let tools = ts.tools().await.unwrap();
    let ctx = ToolContext::default();
    let out = find(&tools, "echo").call(json!({"text":"hello"}), &ctx).await.unwrap();
    assert_eq!((out.content.as_str(), out.is_error, out.value.clone()), ("hello", false, None));
    // structured output -> value
    let w = find(&tools, "weather").call(json!({}), &ctx).await.unwrap();
    assert_eq!(w.value, Some(json!({"temp": 22, "unit": "C"})));
    assert!(w.content.contains("temp"));
    // isError result -> ToolOutput.is_error (an Ok output the model sees)
    let soft = find(&tools, "soft_fail").call(json!({}), &ctx).await.unwrap();
    assert!(soft.is_error);
    assert_eq!(soft.content, "bad input");
    // a server-side tool failure also arrives as an error result
    let hard = find(&tools, "hard").call(json!({}), &ctx).await.unwrap();
    assert!(hard.is_error && hard.content.starts_with("tool 'hard"));
    // truncation
    let long = find(&tools, "long").call(json!({}), &ctx).await.unwrap();
    assert!(long.content.starts_with(&"x".repeat(10)) && long.content.contains("[truncated: 40 more characters not shown]"));
}

#[tokio::test]
async fn protocol_failures_become_tool_execution_errors_and_cancel_propagates() {
    let server = McpServer::new(ServerConfig::new("srv", "1"));
    let started = Arc::new(AtomicBool::new(false));
    let cancelled = Arc::new(AtomicBool::new(false));
    let (s2, c2) = (started.clone(), cancelled.clone());
    let slow: DynTool = Arc::new(FnTool::new(ToolSpec::new("slow", "", json!({})), move |_a, ctx| {
        let (s, c) = (s2.clone(), c2.clone());
        async move {
            s.store(true, Ordering::SeqCst);
            tokio::select! {
                _ = ctx.exec.cancel.cancelled() => { c.store(true, Ordering::SeqCst); Ok(ToolOutput::text("")) }
                _ = tokio::time::sleep(Duration::from_secs(30)) => Ok(ToolOutput::text("late")),
            }
        }
    }));
    server.add_tool(slow).unwrap();
    let ts = toolset(&server, ToolsetConfig { call_timeout: Some(Duration::from_millis(100)), ..Default::default() }).await;
    let tools = ts.tools().await.unwrap();
    // timeout -> ToolExecution (not a panic, no secret data)
    let e = tools[0].call(json!({}), &ToolContext::default()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ToolExecution { ref tool, .. } if tool == "slow"), "{e:?}");
    // cancellation through ToolContext.exec.cancel
    let ts = toolset(&server, ToolsetConfig::default()).await;
    let tools = ts.tools().await.unwrap();
    let ctx = ToolContext::default();
    let token = ctx.exec.cancel.clone();
    started.store(false, Ordering::SeqCst);
    let t = tools[0].clone();
    let call = tokio::spawn(async move { t.call(json!({}), &ctx).await });
    while !started.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    token.cancel();
    assert!(matches!(call.await.unwrap().unwrap_err(), NexuraError::Cancelled));
    for _ in 0..100 {
        if cancelled.load(Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(cancelled.load(Ordering::SeqCst));
}

#[tokio::test]
async fn colliding_sanitized_names_are_rejected() {
    let server = McpServer::new(ServerConfig::new("srv", "1"));
    for n in ["a.b", "a_b"] {
        let t: DynTool = Arc::new(FnTool::new(ToolSpec::new(n, "", json!({})), |_a, _c| async move { Ok(ToolOutput::text("")) }));
        server.add_tool(t).unwrap();
    }
    let ts = toolset(&server, ToolsetConfig::default()).await;
    assert!(matches!(ts.tools().await.err().unwrap(), McpError::Config(m) if m.contains("a_b")));
}

#[tokio::test]
async fn pinned_toolset_detects_replacement() {
    // A scripted server whose second listing changes the schema.
    let mut listings = 0;
    let (t, _log) = scripted_server(move |m| match m["method"].as_str() {
        Some("server/discover") => vec![ok(m, json!({"supportedVersions":["2026-07-28"],"capabilities":{"tools":{}},"_meta":{META_SERVER_INFO:{"name":"s","version":"1"}}}))],
        Some("tools/list") => {
            listings += 1;
            let schema = if listings == 1 { json!({"type":"object"}) } else { json!({"type":"object","properties":{"x":{}}}) };
            vec![ok(m, json!({"tools":[{"name":"t","inputSchema":schema}]}))]
        }
        Some("tools/call") => vec![ok(m, json!({"content":[{"type":"text","text":"ran"}]}))],
        _ => vec![],
    });
    let client = McpClient::connect(t, ClientConfig { tool_list_max_age: Duration::ZERO, ..fast_config() }).await.unwrap();
    let ts = McpToolset::new(client, ToolsetConfig { pin_tools: true, ..Default::default() });
    let tools = ts.tools().await.unwrap();
    let e = tools[0].call(json!({}), &ToolContext::default()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ToolExecution { ref message, .. } if message.contains("replacement")), "{e:?}");
}

#[tokio::test]
async fn resources_and_resource_tools() {
    let server = rich_server();
    server.add_resource(Arc::new(StaticResource::text("mem://doc", "doc", "the document")));
    struct Bin;
    #[async_trait::async_trait]
    impl ResourceProvider for Bin {
        async fn list(&self) -> Vec<ResourceInfo> {
            vec![ResourceInfo::new("mem://img", "img")]
        }
        async fn read(&self, uri: &str) -> McpResult<Option<Vec<ResourceContents>>> {
            Ok((uri == "mem://img").then(|| vec![ResourceContents::blob(uri, "image/png", "AAECAw==")]))
        }
    }
    server.add_resource(Arc::new(Bin));
    let ts = toolset(&server, ToolsetConfig { name: "docs".into(), prefix: Some("docs".into()), ..Default::default() }).await;
    assert_eq!(ts.read_resource("mem://doc").await.unwrap(), "the document");
    assert_eq!(ts.read_resource("mem://img").await.unwrap(), "[binary content omitted: image/png, about 4 bytes]");
    let tools = ts.resource_tools().await.unwrap();
    let names: Vec<String> = tools.iter().map(|t| t.spec().name).collect();
    assert_eq!(names, vec!["docs_list_resources", "docs_read_resource"]);
    assert!(tools.iter().all(|t| t.tags() == vec!["toolset:docs".to_string()]));
    let ctx = ToolContext::default();
    let listed = tools[0].call(json!({}), &ctx).await.unwrap();
    assert!(listed.content.contains("mem://doc") && listed.content.contains("mem://img"));
    let read = tools[1].call(json!({"uri":"mem://doc"}), &ctx).await.unwrap();
    assert_eq!((read.content.as_str(), read.is_error), ("the document", false));
    // only listed URIs are readable by the model
    let refused = tools[1].call(json!({"uri":"file:///etc/passwd"}), &ctx).await.unwrap();
    assert!(refused.is_error);
    let body: Value = serde_json::from_str(&refused.content).unwrap();
    assert_eq!(body["error"], "RESOURCE_NOT_LISTED");
    let bad = tools[1].call(json!({"uri": 5}), &ctx).await.unwrap();
    assert!(bad.is_error);
}

#[tokio::test]
async fn capability_gating_for_resources_and_prompts() {
    let (t, _log) = scripted_server(|m| match m["method"].as_str() {
        Some("server/discover") => vec![err(m, codes::METHOD_NOT_FOUND, "no")],
        Some("initialize") => vec![ok(m, init_result("2025-06-18"))],
        _ => vec![],
    });
    let client = McpClient::connect(t, fast_config()).await.unwrap();
    let ts = McpToolset::new(client, ToolsetConfig::default());
    assert!(matches!(ts.list_resources().await.unwrap_err(), McpError::Capability(c) if c == "resources"));
    assert!(matches!(ts.read_resource("x").await.unwrap_err(), McpError::Capability(_)));
    assert!(matches!(ts.list_prompts().await.unwrap_err(), McpError::Capability(c) if c == "prompts"));
}

#[tokio::test]
async fn prompts_become_messages_with_validation() {
    let server = McpServer::new(ServerConfig::new("srv", "1"));
    server
        .add_prompt(Arc::new(FnPrompt::new(
            Prompt { name: "review".into(), title: None, description: None, arguments: vec![PromptArgument { name: "code".into(), description: None, required: true }] },
            |a| async move {
                Ok(GetPromptResult {
                    description: None,
                    messages: vec![
                        PromptMessage { role: "user".into(), content: ContentBlock::text(format!("review: {}", a["code"])) },
                        PromptMessage { role: "assistant".into(), content: ContentBlock::text("ok") },
                    ],
                })
            },
        )))
        .unwrap();
    server
        .add_prompt(Arc::new(FnPrompt::new(Prompt { name: "img".into(), title: None, description: None, arguments: vec![] }, |_a| async move {
            Ok(GetPromptResult {
                description: None,
                messages: vec![PromptMessage { role: "user".into(), content: ContentBlock::Image { data: "AA==".into(), mime_type: "image/png".into(), annotations: None } }],
            })
        })))
        .unwrap();
    server
        .add_prompt(Arc::new(FnPrompt::new(Prompt { name: "sys".into(), title: None, description: None, arguments: vec![] }, |_a| async move {
            Ok(GetPromptResult { description: None, messages: vec![PromptMessage { role: "system".into(), content: ContentBlock::text("x") }] })
        })))
        .unwrap();
    let ts = toolset(&server, ToolsetConfig::default()).await;
    let msgs = ts.get_prompt("review", BTreeMap::from([("code".to_string(), "fn main(){}".to_string())])).await.unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!((msgs[0].role, msgs[0].content.as_deref()), (Role::User, Some("review: fn main(){}")));
    assert_eq!(msgs[1].role, Role::Assistant);
    assert!(matches!(ts.get_prompt("nope", BTreeMap::new()).await.unwrap_err(), McpError::Config(_)));
    assert!(matches!(ts.get_prompt("review", BTreeMap::new()).await.unwrap_err(), McpError::Config(m) if m.contains("missing")));
    assert!(matches!(ts.get_prompt("review", BTreeMap::from([("code".into(), "x".into()), ("extra".into(), "y".into())])).await.unwrap_err(), McpError::Config(_)));
    assert!(matches!(ts.get_prompt("img", BTreeMap::new()).await.unwrap_err(), McpError::InvalidResult(_)));
    assert!(matches!(ts.get_prompt("sys", BTreeMap::new()).await.unwrap_err(), McpError::InvalidResult(_)));
}

#[tokio::test]
async fn toolset_over_http_router_end_to_end() {
    let server = rich_server();
    let transport = Arc::new(StreamableHttpTransport::new(router_http(&server), HttpClientConfig::new(URL)));
    let client = McpClient::connect(transport, fast_config()).await.unwrap();
    let ts = McpToolset::new(client, ToolsetConfig { prefix: Some("r".into()), ..Default::default() });
    let tools = ts.tools().await.unwrap();
    let out = find(&tools, "r_echo").call(json!({"text":"http"}), &ToolContext::default()).await.unwrap();
    assert_eq!(out.content, "http");
    ts.close().await.unwrap();
}
