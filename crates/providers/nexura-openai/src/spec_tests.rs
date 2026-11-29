//! Tests for the provider catalogue and the spec request pipeline. Every test goes through
//! `MockTransport` and asserts the exact outgoing URL, headers and JSON.

use std::collections::BTreeSet;

use nexura_core::http::{HttpRequest, MockResponse, MockTransport};
use nexura_core::{
    Attachment, ChatModel, EmbedPurpose, EmbeddingModel, ExecutionContext, GenerationRequest, Message, NexuraError, Result, ToolSpec,
};
use serde_json::{json, Value};

use crate::{OpenAIChat, OpenAIEmbeddings, ProviderCatalog, ProviderSpec, SpecOptions};

fn spec(slug: &str) -> &'static ProviderSpec {
    ProviderCatalog::builtin().get(slug).unwrap_or_else(|| panic!("no spec for {slug}"))
}

fn envs(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
}

fn ok_reply() -> MockResponse {
    MockResponse::json(200, json!({"id":"c1","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}))
}

fn extra(v: Value) -> Option<serde_json::Map<String, Value>> {
    Some(v.as_object().unwrap().clone())
}

fn user_req() -> GenerationRequest {
    GenerationRequest::new(vec![Message::user("hello")])
}

fn tool() -> ToolSpec {
    ToolSpec::new("t", "d", json!({"type":"object","properties":{}}))
}

/// Send `req` through the spec chat model and return the outgoing request and its JSON body.
async fn send(slug: &str, model: &str, env: &'static [(&'static str, &'static str)], opts: SpecOptions, req: GenerationRequest) -> Result<(HttpRequest, Value)> {
    let t = MockTransport::new();
    t.push(ok_reply());
    let m = OpenAIChat::from_spec_with(spec(slug), model, opts, envs(env))?.with_transport(t.clone().arc());
    m.generate(req, &ExecutionContext::new()).await?;
    let rq = t.last_request().expect("request sent");
    let body = rq.json_body().expect("json body");
    Ok((rq, body))
}

const KEY: &[(&str, &str)] = &[
    ("GROQ_API_KEY", "k"),
    ("CHUTES_API_KEY", "k"),
    ("HELICONE_API_KEY", "k"),
    ("SCX_API_KEY", "k"),
    ("STREAMLAKE_API_KEY", "k"),
    ("PUBLICAI_API_KEY", "k"),
    ("SARVAM_API_KEY", "k"),
    ("PERPLEXITYAI_API_KEY", "k"),
    ("MOONSHOT_API_KEY", "k"),
    ("BASETEN_API_KEY", "k"),
    ("NSCALE_API_KEY", "k"),
    ("NADIR_API_KEY", "k"),
    ("CODESTRAL_API_KEY", "k"),
    ("NOVITA_API_KEY", "k"),
    ("SAMBANOVA_API_KEY", "k"),
    ("EMPIRIOLABS_API_KEY", "k"),
    ("HOSTINGER_ROUTER_API_KEY", "k"),
    ("MODELSCOPE_API_KEY", "k"),
];

fn opts() -> SpecOptions {
    SpecOptions::default()
}

fn drop_opts() -> SpecOptions {
    SpecOptions { drop_params: true, ..Default::default() }
}

// ----------------------------------------------------------------------------------------
// Catalogue
// ----------------------------------------------------------------------------------------

#[test]
fn every_builtin_spec_is_valid_and_unique() {
    let cat = ProviderCatalog::builtin();
    assert!(cat.len() >= 100, "expected the full provider bulk, got {}", cat.len());
    let mut names = BTreeSet::new();
    for s in cat.iter() {
        s.validate().unwrap_or_else(|e| panic!("{e}"));
        let has_base = !s.base_url.is_empty() || s.base_url_template.is_some();
        assert!(has_base || (s.base_required && !s.api_base_env.is_empty()), "{}: no base URL and no required base env", s.slug);
        for n in s.names() {
            assert!(names.insert(n.to_string()), "duplicate slug or alias {n}");
        }
        if s.embeddings {
            assert!(OpenAIEmbeddings::from_spec(s, "m", |_| Some("x".into())).is_ok() || s.base_required, "{}", s.slug);
        }
    }
    assert!(cat.get("ai21_chat").is_some_and(|s| s.slug == "ai21"), "alias lookup");
    assert_eq!(cat.list().len(), cat.len());
    assert!(cat.get("nope").is_none());
}

#[test]
fn vendored_litellm_rows_are_all_present() {
    let vendored: serde_json::Map<String, Value> = serde_json::from_str(include_str!("../data/litellm_openai_like_providers.json")).unwrap();
    assert_eq!(vendored.len(), 46);
    for slug in vendored.keys() {
        assert!(ProviderCatalog::builtin().get(slug).is_some(), "{slug} missing");
    }
}

#[test]
fn duplicate_slug_or_alias_is_rejected() {
    let dup = ProviderCatalog::from_json_sources(&[r#"{"a":{"base_url":"https://a/v1","api_key_env":"A"}}"#, r#"{"a":{"base_url":"https://a/v1","api_key_env":"A"}}"#]);
    assert!(dup.unwrap_err().contains("duplicate slug"));
    let alias = ProviderCatalog::from_json_sources(&[r#"{"a":{"base_url":"https://a/v1","api_key_env":"A","aliases":["b"]},"b":{"base_url":"https://b/v1","api_key_env":"B"}}"#]);
    assert!(alias.unwrap_err().contains("duplicate slug or alias"));
    let unknown = ProviderCatalog::from_json_sources(&[r#"{"a":{"base_url":"https://a/v1","api_key_env":"A","bogus":1}}"#]);
    assert!(unknown.is_err());
    let no_base = ProviderCatalog::from_json_sources(&[r#"{"a":{"api_key_env":"A"}}"#]);
    assert!(no_base.unwrap_err().contains("needs a base URL"));
}

#[test]
#[ignore = "prints the catalogue table for the README: cargo test -p nexura-openai print_catalog -- --ignored --nocapture"]
fn print_catalog() {
    for s in ProviderCatalog::builtin().iter() {
        println!("{}|{}|{}", s.slug, s.aliases.join(","), if s.embeddings { "yes" } else { "no" });
    }
}

// ----------------------------------------------------------------------------------------
// Credential and base precedence
// ----------------------------------------------------------------------------------------

#[tokio::test]
async fn explicit_beats_env_beats_default() {
    const E: &[(&str, &str)] = &[("CEREBRAS_API_KEY", "env-key"), ("CEREBRAS_API_BASE", "https://env.example/v1")];
    let (rq, _) = send("cerebras", "m", E, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://env.example/v1/chat/completions");
    assert_eq!(rq.header_value("authorization"), Some("Bearer env-key"));

    let o = SpecOptions { api_key: Some("arg-key".into()), api_base: Some("https://arg.example/x".into()), ..Default::default() };
    let (rq, _) = send("cerebras", "m", E, o, user_req()).await.unwrap();
    assert_eq!(rq.url, "https://arg.example/x/chat/completions");
    assert_eq!(rq.header_value("authorization"), Some("Bearer arg-key"));

    const K: &[(&str, &str)] = &[("CEREBRAS_API_KEY", "only-key")];
    let (rq, _) = send("cerebras", "m", K, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://api.cerebras.ai/v1/chat/completions");
}

#[tokio::test]
async fn key_env_list_is_read_in_order() {
    const LATE: &[(&str, &str)] = &[("TOGETHER_AI_TOKEN", "late")];
    let (rq, _) = send("together_ai", "m", LATE, opts(), user_req()).await.unwrap();
    assert_eq!(rq.header_value("authorization"), Some("Bearer late"));
    const BOTH: &[(&str, &str)] = &[("TOGETHER_AI_TOKEN", "late"), ("TOGETHERAI_API_KEY", "mid"), ("TOGETHER_API_KEY", "first")];
    let (rq, _) = send("together_ai", "m", BOTH, opts(), user_req()).await.unwrap();
    assert_eq!(rq.header_value("authorization"), Some("Bearer first"));
    // Source order for CometAPI differs from the spec table: COMETAPI_KEY wins.
    const COMET: &[(&str, &str)] = &[("COMETAPI_API_KEY", "b"), ("COMETAPI_KEY", "a")];
    let (rq, _) = send("cometapi", "m", COMET, opts(), user_req()).await.unwrap();
    assert_eq!(rq.header_value("authorization"), Some("Bearer a"));
}

#[test]
fn missing_key_or_base_is_a_config_error_naming_variables() {
    let e = OpenAIChat::from_spec(spec("groq"), "m", |_| None).err().expect("config error");
    assert!(matches!(&e, NexuraError::Config(m) if m.contains("GROQ_API_KEY")), "{e}");
    let e = OpenAIChat::from_spec(spec("heroku"), "m", envs(&[("HEROKU_API_KEY", "k")])).err().expect("config error");
    assert!(matches!(&e, NexuraError::Config(m) if m.contains("HEROKU_API_BASE")), "{e}");
    let e = OpenAIChat::from_spec(spec("cloudflare"), "m", envs(&[("CLOUDFLARE_API_KEY", "secret-value")])).err().expect("config error");
    let msg = e.to_string();
    assert!(msg.contains("CLOUDFLARE_ACCOUNT_ID") && !msg.contains("secret-value"), "{msg}");
}

// ----------------------------------------------------------------------------------------
// Plain, rename, clamp
// ----------------------------------------------------------------------------------------

#[tokio::test]
async fn plain_provider_with_trailing_slash_base() {
    let mut req = user_req();
    req.max_tokens = Some(64);
    req.temperature = Some(0.5);
    let (rq, body) = send("helicone", "gpt-x", KEY, opts(), req).await.unwrap();
    assert_eq!(rq.url, "https://ai-gateway.helicone.ai/chat/completions");
    assert_eq!(rq.header_value("authorization"), Some("Bearer k"));
    assert_eq!(body, json!({"model":"gpt-x","messages":[{"role":"user","content":"hello"}],"max_tokens":64,"temperature":0.5}));
}

#[tokio::test]
async fn chutes_keeps_trailing_slash_base_and_renames_max_completion_tokens() {
    let mut req = user_req();
    req.extra = extra(json!({"max_completion_tokens": 30}));
    let (rq, body) = send("chutes", "m", KEY, opts(), req).await.unwrap();
    assert_eq!(rq.url, "https://llm.chutes.ai/v1/chat/completions");
    assert_eq!(body["max_tokens"], 30);
    assert!(body.get("max_completion_tokens").is_none());
}

#[tokio::test]
async fn streamlake_renames_the_other_way() {
    const E: &[(&str, &str)] = &[("STREAMLAKE_API_KEY", "k")];
    let mut req = user_req();
    req.max_tokens = Some(10);
    let (rq, body) = send("streamlake", "ep-1", E, opts(), req).await.unwrap();
    assert_eq!(rq.url, "https://vanchin.streamlake.ai/api/gateway/v1/endpoints/chat/completions");
    assert_eq!(body["max_completion_tokens"], 10);
    assert!(body.get("max_tokens").is_none());
}

#[tokio::test]
async fn openai_like_base_class_renames_but_gpt_base_class_does_not() {
    let mut req = user_req();
    req.extra = extra(json!({"max_completion_tokens": 5}));
    // Groq derives from OpenAILikeChatConfig (rename), the helicone row from OpenAIGPTConfig (kept).
    let (_, like) = send("groq", "m", KEY, opts(), req.clone()).await.unwrap();
    assert_eq!(like["max_tokens"], 5);
    let (_, gpt) = send("helicone", "m", KEY, opts(), req).await.unwrap();
    assert_eq!(gpt["max_completion_tokens"], 5);
    assert!(gpt.get("max_tokens").is_none());
}

#[tokio::test]
async fn scx_ai_clamps_temperature_to_its_constraint() {
    let mut hot = user_req();
    hot.temperature = Some(2.0);
    let (_, body) = send("scx-ai", "m", KEY, opts(), hot).await.unwrap();
    assert_eq!(body["temperature"], 1.99);
    let mut cool = user_req();
    cool.temperature = Some(0.5);
    let (_, body) = send("scx-ai", "m", KEY, opts(), cool).await.unwrap();
    assert_eq!(body["temperature"], 0.5);
}

#[tokio::test]
async fn moonshot_clamps_and_raises_temperature_for_multiple_choices() {
    let mut r = user_req();
    r.temperature = Some(1.5);
    let (_, body) = send("moonshot", "kimi-k2", KEY, opts(), r).await.unwrap();
    assert_eq!(body["temperature"], 1.0);

    let mut r = user_req();
    r.temperature = Some(0.25);
    r.extra = extra(json!({"n": 2}));
    let (_, body) = send("moonshot", "kimi-k2", KEY, opts(), r).await.unwrap();
    assert_eq!(body["temperature"], 0.3);
    assert_eq!(body["n"], 2);
}

#[tokio::test]
async fn codestral_renames_seed_and_max_tokens() {
    let mut r = user_req();
    r.seed = Some(7);
    r.extra = extra(json!({"max_completion_tokens": 20}));
    let (rq, body) = send("codestral", "codestral-latest", KEY, opts(), r).await.unwrap();
    assert_eq!(rq.url, "https://codestral.mistral.ai/v1/chat/completions");
    assert_eq!(body["random_seed"], 7);
    assert_eq!(body["max_tokens"], 20);
    assert!(body.get("seed").is_none());
}

// ----------------------------------------------------------------------------------------
// Unsupported parameters: error versus drop_params
// ----------------------------------------------------------------------------------------

#[tokio::test]
async fn unsupported_param_errors_with_provider_name_then_drops_under_drop_params() {
    let mut r = user_req();
    r.seed = Some(3);
    let e = send("nadir", "m", KEY, opts(), r.clone()).await.unwrap_err();
    let msg = e.to_string();
    assert!(matches!(e, NexuraError::Validation(_)), "{msg}");
    assert!(msg.contains("`nadir`") && msg.contains("seed") && msg.contains("drop_params"), "{msg}");
    assert!(!msg.contains("Bearer"));

    let (_, body) = send("nadir", "m", KEY, drop_opts(), r).await.unwrap();
    assert!(body.get("seed").is_none());
    assert_eq!(body["messages"][0]["content"], "hello");
}

#[tokio::test]
async fn allow_list_provider_rejects_tools_unless_dropped() {
    let req = user_req().with_tools(vec![tool()]);
    let e = send("nscale", "m", KEY, opts(), req.clone()).await.unwrap_err();
    assert!(e.to_string().contains("tools"), "{e}");
    let (_, body) = send("nscale", "m", KEY, drop_opts(), req).await.unwrap();
    assert!(body.get("tools").is_none());
}

#[tokio::test]
async fn user_and_n_equal_one_never_raise() {
    let mut r = user_req();
    r.user = Some("u".into());
    r.extra = extra(json!({"n": 1}));
    let (_, body) = send("nadir", "m", KEY, opts(), r).await.unwrap();
    assert!(body.get("user").is_none(), "user is accepted but not forwarded when unlisted");
    assert!(body.get("n").is_none());
}

#[tokio::test]
async fn stream_options_follow_the_supported_list() {
    let t = MockTransport::new();
    let chunk = json!({"id":"1","model":"m","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":"stop"}]}).to_string();
    t.push(MockResponse::sse(&[(None, chunk.as_str()), (None, "[DONE]")]));
    t.push(MockResponse::sse(&[(None, chunk.as_str()), (None, "[DONE]")]));
    let ctx = ExecutionContext::new();
    let groq = OpenAIChat::from_spec(spec("groq"), "m", envs(KEY)).unwrap().with_transport(t.clone().arc());
    nexura_core::collect_stream(groq.stream(user_req(), &ctx).await.unwrap()).await.unwrap();
    assert_eq!(t.last_request().unwrap().json_body().unwrap()["stream_options"], json!({"include_usage": true}));
    let nadir = OpenAIChat::from_spec(spec("nadir"), "m", envs(KEY)).unwrap().with_transport(t.clone().arc());
    nexura_core::collect_stream(nadir.stream(user_req(), &ctx).await.unwrap()).await.unwrap();
    let body = t.last_request().unwrap().json_body().unwrap();
    assert_eq!(body["stream"], true);
    assert!(body.get("stream_options").is_none());
}

// ----------------------------------------------------------------------------------------
// accepted_values (perplexity_orchestrator)
// ----------------------------------------------------------------------------------------

#[tokio::test]
async fn accepted_values_error_or_drop_and_zero_matches_float_zero() {
    let mut r = user_req();
    r.extra = extra(json!({"n": 2}));
    let e = send("perplexity_orchestrator", "perplexity/auto", KEY, opts(), r.clone()).await.unwrap_err();
    assert!(e.to_string().contains("n=2"), "{e}");
    let (rq, body) = send("perplexity_orchestrator", "perplexity/auto", KEY, drop_opts(), r).await.unwrap();
    assert_eq!(rq.url, "https://api.perplexity.ai/orchestrator/v1/chat/completions");
    assert!(body.get("n").is_none());

    // frequency_penalty 0.0 (an f32 in the request) equals the accepted integer 0.
    let mut ok = user_req();
    ok.frequency_penalty = Some(0.0);
    let (_, body) = send("perplexity_orchestrator", "perplexity/auto", KEY, opts(), ok).await.unwrap();
    assert_eq!(body["frequency_penalty"], 0.0);
    let mut bad = user_req();
    bad.presence_penalty = Some(0.5);
    assert!(send("perplexity_orchestrator", "perplexity/auto", KEY, opts(), bad).await.is_err());
}

#[tokio::test]
async fn per_model_waiver_of_accepted_values_and_unsupported_seed() {
    let mut r = user_req();
    r.extra = extra(json!({"service_tier": "flex"}));
    assert!(send("perplexity_orchestrator", "anthropic/claude", KEY, opts(), r.clone()).await.is_err());
    let (_, body) = send("perplexity_orchestrator", "openai/gpt", KEY, opts(), r).await.unwrap();
    assert_eq!(body["service_tier"], "flex");
    let mut s = user_req();
    s.seed = Some(1);
    let e = send("perplexity_orchestrator", "openai/gpt", KEY, opts(), s).await.unwrap_err();
    assert!(e.to_string().contains("seed"), "{e}");
}

#[tokio::test]
async fn json_object_response_format_is_dropped_only_for_anthropic_models_under_drop_params() {
    let mut r = user_req();
    r.extra = extra(json!({"response_format": {"type": "json_object"}}));
    let (_, body) = send("perplexity_orchestrator", "anthropic/claude", KEY, drop_opts(), r.clone()).await.unwrap();
    assert!(body.get("response_format").is_none());
    let (_, body) = send("perplexity_orchestrator", "openai/gpt", KEY, drop_opts(), r.clone()).await.unwrap();
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
    let (_, body) = send("perplexity_orchestrator", "anthropic/claude", KEY, opts(), r).await.unwrap();
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
}

// ----------------------------------------------------------------------------------------
// Message transforms
// ----------------------------------------------------------------------------------------

fn multi_text_message() -> GenerationRequest {
    GenerationRequest::new(vec![Message::user("hi")
        .with_attachment(Attachment::base64("text/plain", "aGVsbG8="))
        .with_attachment(Attachment::base64("text/plain", "d29ybGQ="))])
}

#[tokio::test]
async fn publicai_flattens_content_lists_without_separator_and_drops_images() {
    let (_, body) = send("publicai", "m", KEY, opts(), multi_text_message()).await.unwrap();
    assert_eq!(body["messages"][0]["content"], "hi[file]\nhello[file]\nworld");
    let with_image = GenerationRequest::new(vec![Message::user("see").with_attachment(Attachment::base64("image/png", "AAAA"))]);
    let (_, body) = send("publicai", "m", KEY, opts(), with_image).await.unwrap();
    assert_eq!(body["messages"][0]["content"], "see");
}

#[tokio::test]
async fn sarvam_joins_text_only_lists_with_newlines_for_105b_models_only() {
    let (rq, body) = send("sarvam", "sarvam-105b", KEY, opts(), multi_text_message()).await.unwrap();
    assert_eq!(rq.url, "https://api.sarvam.ai/v1/chat/completions");
    assert_eq!(body["messages"][0]["content"], "hi\n[file]\nhello\n[file]\nworld");
    let (rq, body) = send("sarvam", "sarvam-m", KEY, opts(), multi_text_message()).await.unwrap();
    assert_eq!(rq.url, "https://api.sarvam.ai/v2/chat/completions");
    assert!(body["messages"][0]["content"].is_array());
    let mixed = GenerationRequest::new(vec![Message::user("a").with_attachment(Attachment::base64("image/png", "AAAA"))]);
    let (_, body) = send("sarvam", "sarvam-105b", KEY, opts(), mixed).await.unwrap();
    assert!(body["messages"][0]["content"].is_array(), "lists with non-text parts are left unchanged");
}

#[tokio::test]
async fn sarvam_rounds_reasoning_effort_and_sets_user_agent() {
    let mut r = user_req();
    r.reasoning_effort = Some("minimal".into());
    let (rq, body) = send("sarvam", "sarvam-105b", KEY, opts(), r.clone()).await.unwrap();
    assert_eq!(body["reasoning_effort"], "low");
    let ua = rq.header_value("user-agent").unwrap();
    assert!(ua.starts_with("litellm/") && ua.contains("Python/"), "{ua}");
    let t = MockTransport::new();
    t.push(ok_reply());
    let m = OpenAIChat::from_spec(spec("sarvam"), "sarvam-105b", |k| (k == "SARVAM_API_KEY").then(|| "k".to_string()).or((k == "LITELLM_USER_AGENT").then(|| "custom/1".to_string())))
        .unwrap()
        .with_transport(t.clone().arc());
    m.generate(r, &ExecutionContext::new()).await.unwrap();
    assert_eq!(t.last_request().unwrap().header_value("user-agent"), Some("custom/1"));
}

#[tokio::test]
async fn modelscope_joins_text_only_lists_with_no_separator() {
    let (_, body) = send("modelscope", "m", KEY, opts(), multi_text_message()).await.unwrap();
    assert_eq!(body["messages"][0]["content"], "hi[file]\nhello[file]\nworld");
}

// ----------------------------------------------------------------------------------------
// Per-model base URLs and URL shapes
// ----------------------------------------------------------------------------------------

#[tokio::test]
async fn baseten_dedicated_deployment_gets_its_own_base_and_allow_list() {
    let (rq, _) = send("baseten", "abc12345", KEY, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://model-abc12345.api.baseten.co/environments/production/sync/v1/chat/completions");
    let (rq, _) = send("baseten", "deepseek-ai/DeepSeek-V3", KEY, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://inference.baseten.co/v1/chat/completions");
    let mut r = user_req();
    r.extra = extra(json!({"n": 2}));
    assert!(send("baseten", "m", KEY, opts(), r).await.is_err(), "n is not in the Baseten allow-list");
}

#[tokio::test]
async fn docker_model_runner_uses_v1_route_default_key_and_flattens_content() {
    const E: &[(&str, &str)] = &[];
    let (rq, body) = send("docker_model_runner", "ai/smollm2", E, opts(), multi_text_message()).await.unwrap();
    assert_eq!(rq.url, "http://localhost:22088/engines/llama.cpp/v1/chat/completions");
    assert_eq!(rq.header_value("authorization"), Some("Bearer dummy-key"));
    assert_eq!(body["messages"][0]["content"], "hi[file]\nhello[file]\nworld");
}

#[tokio::test]
async fn datarobot_uses_gateway_path_verbatim() {
    const E: &[(&str, &str)] = &[];
    let (rq, _) = send("datarobot", "azure/gpt", E, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://app.datarobot.com/api/v2/genai/llmgw/chat/completions/");
    assert_eq!(rq.header_value("authorization"), Some("Bearer fake-api-key"));
}

#[tokio::test]
async fn gradient_ai_agent_endpoint_uses_api_v1_route() {
    const SERVERLESS: &[(&str, &str)] = &[("GRADIENT_AI_API_KEY", "k")];
    let (rq, _) = send("gradient_ai", "llama3", SERVERLESS, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://inference.do-ai.run/v1/chat/completions");
    const AGENT: &[(&str, &str)] = &[("GRADIENT_AI_API_KEY", "k"), ("GRADIENT_AI_AGENT_ENDPOINT", "https://agent.example")];
    let (rq, _) = send("gradient_ai", "llama3", AGENT, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://agent.example/api/v1/chat/completions");
}

#[tokio::test]
async fn heroku_requires_a_base_and_uses_v1_route() {
    const E: &[(&str, &str)] = &[("HEROKU_API_KEY", "k"), ("HEROKU_API_BASE", "https://inference.heroku.example")];
    let (rq, body) = send("heroku", "claude", E, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://inference.heroku.example/v1/chat/completions");
    assert_eq!(body["model"], "claude");
}

#[tokio::test]
async fn existing_chat_completions_suffix_is_not_doubled() {
    let o = SpecOptions { api_base: Some("https://gw.example/v1/chat/completions".into()), ..Default::default() };
    let (rq, _) = send("groq", "m", KEY, o, user_req()).await.unwrap();
    assert_eq!(rq.url, "https://gw.example/v1/chat/completions");
}

// ----------------------------------------------------------------------------------------
// Auth variants and headers
// ----------------------------------------------------------------------------------------

#[tokio::test]
async fn azure_ai_header_and_url_follow_the_host() {
    const FOUNDRY: &[(&str, &str)] = &[("AZURE_AI_API_KEY", "az"), ("AZURE_AI_API_BASE", "https://r.services.ai.azure.com")];
    let (rq, body) = send("azure_ai", "Mistral-large", FOUNDRY, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://r.services.ai.azure.com/models/chat/completions");
    assert_eq!(rq.header_value("api-key"), Some("az"));
    assert!(rq.header_value("authorization").is_none());
    assert_eq!(body["model"], "Mistral-large");

    const OPENAI_HOST: &[(&str, &str)] = &[("AZURE_AI_API_KEY", "az"), ("AZURE_AI_API_BASE", "https://r.openai.azure.com"), ("AZURE_AI_API_VERSION", "2024-05-01-preview")];
    let (rq, _) = send("azure_ai", "dep1", OPENAI_HOST, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://r.openai.azure.com/openai/deployments/dep1/chat/completions?api-version=2024-05-01-preview");
    assert_eq!(rq.header_value("api-key"), Some("az"));

    const OTHER: &[(&str, &str)] = &[("AZURE_AI_API_KEY", "az"), ("AZURE_AI_API_BASE", "https://models.example.com/v1")];
    let (rq, _) = send("azure_ai", "m", OTHER, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://models.example.com/v1/chat/completions");
    assert_eq!(rq.header_value("authorization"), Some("Bearer az"));
    assert!(rq.header_value("api-key").is_none());
}

#[test]
fn azure_ai_requires_a_base() {
    let e = OpenAIChat::from_spec(spec("azure_ai"), "m", envs(&[("AZURE_AI_API_KEY", "k")])).err().expect("config error");
    assert!(e.to_string().contains("AZURE_AI_API_BASE"), "{e}");
}

#[tokio::test]
async fn cloudflare_builds_the_account_url_and_rewrites_ai_run() {
    const E: &[(&str, &str)] = &[("CLOUDFLARE_API_KEY", "cf"), ("CLOUDFLARE_ACCOUNT_ID", "acc123")];
    let (rq, body) = send("cloudflare", "@cf/meta/llama-3.1-8b-instruct", E, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://api.cloudflare.com/client/v4/accounts/acc123/ai/v1/chat/completions");
    assert_eq!(rq.header_value("authorization"), Some("Bearer cf"));
    assert_eq!(body["model"], "@cf/meta/llama-3.1-8b-instruct");
    let o = SpecOptions { api_base: Some("https://api.cloudflare.com/client/v4/accounts/zzz/ai/run".into()), ..Default::default() };
    let (rq, _) = send("cloudflare", "@cf/m", E, o, user_req()).await.unwrap();
    assert_eq!(rq.url, "https://api.cloudflare.com/client/v4/accounts/zzz/ai/v1/chat/completions");
}

#[tokio::test]
async fn databricks_workspace_base_gateway_and_rename() {
    const HOST: &[(&str, &str)] = &[("DATABRICKS_API_KEY", "dapi"), ("DATABRICKS_HOST", "https://adb-1.azuredatabricks.net")];
    let mut r = user_req();
    r.extra = extra(json!({"max_completion_tokens": 9}));
    let (rq, body) = send("databricks", "databricks-llama", HOST, opts(), r).await.unwrap();
    assert_eq!(rq.url, "https://adb-1.azuredatabricks.net/serving-endpoints/chat/completions");
    assert_eq!(body["max_tokens"], 9);
    assert!(rq.header_value("user-agent").unwrap().starts_with("nexura/"));

    const AS_GIVEN: &[(&str, &str)] = &[("DATABRICKS_API_KEY", "dapi"), ("DATABRICKS_API_BASE", "https://adb-1.azuredatabricks.net/serving-endpoints")];
    let (rq, _) = send("databricks", "databricks-llama", AS_GIVEN, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://adb-1.azuredatabricks.net/serving-endpoints/chat/completions");
    let (rq, _) = send("databricks", "system.ai.model", AS_GIVEN, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://adb-1.azuredatabricks.net/ai-gateway/mlflow/v1/chat/completions");
}

#[tokio::test]
async fn snowflake_account_url_and_token_type_header() {
    const JWT: &[(&str, &str)] = &[("SNOWFLAKE_JWT", "jwt-1"), ("SNOWFLAKE_ACCOUNT_ID", "myorg-acct")];
    let (rq, _) = send("snowflake", "mistral-large", JWT, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://myorg-acct.snowflakecomputing.com/api/v2/cortex/v1/chat/completions");
    assert_eq!(rq.header_value("authorization"), Some("Bearer jwt-1"));
    assert_eq!(rq.header_value("x-snowflake-authorization-token-type"), Some("KEYPAIR_JWT"));
    const PAT: &[(&str, &str)] = &[("SNOWFLAKE_JWT", "pat/tok"), ("SNOWFLAKE_ACCOUNT_ID", "myorg-acct")];
    let (rq, _) = send("snowflake", "mistral-large", PAT, opts(), user_req()).await.unwrap();
    assert_eq!(rq.header_value("authorization"), Some("Bearer tok"));
    assert_eq!(rq.header_value("x-snowflake-authorization-token-type"), Some("PROGRAMMATIC_ACCESS_TOKEN"));
}

#[tokio::test]
async fn novita_attribution_header_yields_to_the_caller() {
    let (rq, _) = send("novita", "m", KEY, opts(), user_req()).await.unwrap();
    assert_eq!(rq.header_value("x-novita-source"), Some("nexura"));
    let mut r = user_req();
    r.extra_headers.insert("X-Novita-Source".into(), "mine".into());
    let (rq, _) = send("novita", "m", KEY, opts(), r).await.unwrap();
    assert_eq!(rq.header_value("x-novita-source"), Some("mine"));
}

#[tokio::test]
async fn placeholder_default_key_is_not_sent_for_hosted_vllm() {
    const E: &[(&str, &str)] = &[("HOSTED_VLLM_API_BASE", "http://vllm.local:8000/v1")];
    let (rq, _) = send("hosted_vllm", "m", E, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "http://vllm.local:8000/v1/chat/completions");
    assert!(rq.header_value("authorization").is_none());
    // LM Studio's placeholder is sent.
    const LM: &[(&str, &str)] = &[("LM_STUDIO_API_BASE", "http://localhost:1234/v1")];
    let (rq, _) = send("lm_studio", "m", LM, opts(), user_req()).await.unwrap();
    assert_eq!(rq.header_value("authorization"), Some("Bearer fake-api-key"));
}

#[tokio::test]
async fn env_key_is_not_sent_to_a_caller_supplied_base_when_the_spec_says_so() {
    const E: &[(&str, &str)] = &[("LEMONADE_API_KEY", "real-secret")];
    let o = SpecOptions { api_base: Some("https://other.example/v1".into()), ..Default::default() };
    let (rq, _) = send("lemonade", "m", E, o, user_req()).await.unwrap();
    assert_eq!(rq.header_value("authorization"), Some("Bearer lemonade"));
    let (rq, _) = send("lemonade", "m", E, opts(), user_req()).await.unwrap();
    assert_eq!(rq.header_value("authorization"), Some("Bearer real-secret"));
}

#[tokio::test]
async fn perplexity_row_sets_integration_header() {
    let (rq, _) = send("perplexity", "sonar", KEY, opts(), user_req()).await.unwrap();
    assert_eq!(rq.url, "https://api.perplexity.ai/chat/completions");
    assert_eq!(rq.header_value("x-pplx-integration"), Some("nexura"));
}

// ----------------------------------------------------------------------------------------
// Embeddings
// ----------------------------------------------------------------------------------------

async fn embed_request(slug: &str, env: &'static [(&'static str, &'static str)], dims: Option<usize>, drop: bool) -> Result<(HttpRequest, Value)> {
    let t = MockTransport::new();
    t.push(MockResponse::json(200, json!({"data":[{"index":0,"embedding":[0.5,0.25]}],"model":"e","usage":{"prompt_tokens":1,"total_tokens":1}})));
    let mut e = OpenAIEmbeddings::from_spec_with(spec(slug), "emb-model", SpecOptions { drop_params: drop, ..Default::default() }, envs(env))?.with_transport(t.clone().arc());
    if let Some(d) = dims {
        e = e.with_dimensions(d);
    }
    e.embed(&["hello".to_string()], EmbedPurpose::Document, &ExecutionContext::new()).await?;
    let rq = t.last_request().unwrap();
    let body = rq.json_body().unwrap();
    Ok((rq, body))
}

#[tokio::test]
async fn embeddings_supported_providers_post_to_their_route() {
    const EMP: &[(&str, &str)] = &[("EMPIRIOLABS_API_KEY", "k")];
    let (rq, body) = embed_request("empiriolabs", EMP, None, false).await.unwrap();
    assert_eq!(rq.url, "https://api.empiriolabs.ai/v1/embeddings");
    assert_eq!(body, json!({"model":"emb-model","input":["hello"]}));

    const HR: &[(&str, &str)] = &[("HOSTINGER_ROUTER_API_KEY", "k")];
    let (rq, _) = embed_request("hostinger_router", HR, None, false).await.unwrap();
    assert_eq!(rq.url, "https://router.hostinger.com/v1/embeddings");

    const CF: &[(&str, &str)] = &[("CLOUDFLARE_API_KEY", "k"), ("CLOUDFLARE_ACCOUNT_ID", "a1")];
    let (rq, _) = embed_request("cloudflare", CF, None, false).await.unwrap();
    assert_eq!(rq.url, "https://api.cloudflare.com/client/v4/accounts/a1/ai/v1/embeddings");

    const PX: &[(&str, &str)] = &[("PERPLEXITYAI_API_KEY", "k")];
    let (rq, _) = embed_request("perplexity", PX, None, false).await.unwrap();
    assert_eq!(rq.url, "https://api.perplexity.ai/v1/embeddings");

    const DB: &[(&str, &str)] = &[("DATABRICKS_API_KEY", "k"), ("DATABRICKS_HOST", "https://h.example")];
    let (rq, _) = embed_request("databricks", DB, None, false).await.unwrap();
    assert_eq!(rq.url, "https://h.example/serving-endpoints/embeddings");
}

#[tokio::test]
async fn embeddings_unsupported_provider_errors_naming_it() {
    for slug in ["groq", "chutes", "helicone", "sarvam"] {
        let e = OpenAIEmbeddings::from_spec(spec(slug), "m", |_| Some("x".into())).err().unwrap_or_else(|| panic!("{slug} must not offer embeddings"));
        assert!(matches!(&e, NexuraError::Capability { provider, capability } if provider == slug && capability == "embeddings"), "{e:?}");
    }
    // A chat config with a spec that lacks embeddings also refuses at embed time.
    let cfg = crate::OpenAIConfig::from_provider_spec(spec("groq"), "m", |_| Some("x".into())).unwrap();
    let t = MockTransport::new();
    let e = OpenAIEmbeddings::new(cfg, "m").with_transport(t.clone().arc());
    let err = e.embed(&["a".to_string()], EmbedPurpose::Query, &ExecutionContext::new()).await.unwrap_err();
    assert!(err.to_string().contains("groq"), "{err}");
    assert!(t.requests().is_empty());
}

#[tokio::test]
async fn embedding_dimensions_rejected_unless_dropped() {
    const SN: &[(&str, &str)] = &[("SAMBANOVA_API_KEY", "k")];
    let err = embed_request("sambanova", SN, Some(256), false).await.unwrap_err();
    assert!(err.to_string().contains("dimensions") && err.to_string().contains("sambanova"), "{err}");
    let (_, body) = embed_request("sambanova", SN, Some(256), true).await.unwrap();
    assert!(body.get("dimensions").is_none());
    const NB: &[(&str, &str)] = &[("NEBIUS_API_KEY", "k")];
    let (rq, body) = embed_request("nebius", NB, Some(256), false).await.unwrap();
    assert_eq!(rq.url, "https://api.studio.nebius.ai/v1/embeddings");
    assert_eq!(body["dimensions"], 256);
}

#[test]
fn endpoint_support_is_per_model_for_hostinger() {
    let s = spec("hostinger_router");
    assert!(s.serves_endpoint("any", "/v1/chat/completions"));
    assert!(s.serves_endpoint("claude-sonnet-5", "/v1/messages"));
    assert!(!s.serves_endpoint("other", "/v1/messages"));
    assert!(s.serves_endpoint("gpt-5.2", "/v1/responses"));
    assert!(s.serves_endpoint("other", "/v1/embeddings"));
}

#[test]
fn debug_output_never_contains_the_key() {
    let cfg = crate::OpenAIConfig::from_provider_spec(spec("groq"), "m", |k| (k == "GROQ_API_KEY").then(|| "super-secret".to_string())).unwrap();
    assert!(!format!("{cfg:?}").contains("super-secret"));
}

#[tokio::test]
async fn parasail_forces_store_false_on_the_responses_route() {
    let t = MockTransport::new();
    t.push(MockResponse::json(200, json!({"id":"r1","model":"m","status":"completed","output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}]})));
    let cfg = crate::OpenAIConfig::from_provider_spec(spec("parasail"), "m", |k| (k == "PARASAIL_API_KEY").then(|| "k".to_string())).unwrap();
    let m = crate::OpenAIResponses::new(cfg, "m").with_store(true).with_transport(t.clone().arc());
    m.generate(user_req(), &ExecutionContext::new()).await.unwrap();
    let rq = t.last_request().unwrap();
    assert_eq!(rq.url, "https://api.parasail.io/v1/responses");
    assert_eq!(rq.json_body().unwrap()["store"], false);
}
