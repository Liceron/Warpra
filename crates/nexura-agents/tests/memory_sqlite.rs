//! Memory (recall once per run, tools, extraction, SQLite + embedding stores) and the SQLite
//! session store.

mod common;

use std::sync::Arc;

use async_trait::async_trait;
use common::*;
use nexura_agents::memory::extractor_fn;
use nexura_agents::{
    Agent, Decisions, Input, InputPart, Memory, MemoryScope, MemoryStore, RunConfig, RunEventType, RunStatus, Runner, SessionStore, SqliteMemoryStore, SqliteSessionStore,
};
use nexura_core::{EmbedPurpose, EmbeddingModel, EmbeddingResult, ExecutionContext, FnTool, Message, NexuraError, Result, Role, Tool, ToolOutput, ToolSpec, Usage};
use serde_json::{json, Map};

fn user(id: &str) -> MemoryScope {
    MemoryScope::User(id.into())
}

fn gated_tool() -> Arc<dyn Tool> {
    Arc::new(FnTool::new(ToolSpec::new("gated", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("did it")) }).requiring_approval())
}

// ------------------------------------------------------------------------------- recall

#[tokio::test]
async fn recall_happens_once_per_run_across_pause_and_resume() {
    let store = CountingMemory::new();
    store.add(&user("u1"), "The user likes green tea", Map::new(), None).await.unwrap();
    store.add(&user("u2"), "Someone else likes green tea too", Map::new(), None).await.unwrap();
    let memory = Memory::builder(store.clone()).scope(user("u1")).tools(false).build().unwrap();
    let model = ScriptedModel::responses(vec![call("c1", "gated", json!({})), text("done")]);
    let agent = Agent::builder("tea").instructions("You are a tea bot.").model(model.clone()).tool(gated_tool()).memory(memory).build().unwrap();
    let runner = Runner::builder().approval_store(Arc::new(nexura_agents::InMemoryCheckpointStore::new())).build().unwrap();

    let paused = runner.run(&agent, "Which green tea do I like?").await.unwrap();
    assert_eq!(paused.status, RunStatus::Paused);
    assert_eq!(store.searches(), 1);
    let first = system_text(&model.requests.lock()[0]);
    assert!(first.starts_with("You are a tea bot.") && first.contains("Relevant memories:") && first.contains("The user likes green tea"), "{first}");
    assert!(!first.contains("Someone else"), "scopes are isolated");
    let i = paused.interruption.clone().unwrap();
    assert!(i.memory_block.contains("The user likes green tea"));
    // the block survives the JSON round trip of the interruption
    let back = nexura_agents::RunInterruption::from_json(&i.to_json().unwrap()).unwrap();
    assert_eq!(back.memory_block, i.memory_block);

    let done = runner.resume(&agent, &back, Decisions::approve_all()).await.unwrap();
    assert_eq!(done.status, RunStatus::Completed);
    assert_eq!(store.searches(), 1, "no second recall on resume");
    let after = system_text(&model.requests.lock()[1]);
    assert!(after.contains("The user likes green tea"), "the block is kept for the post-resume request");
    // the block only ever lives in the per-request copy
    let stored_system = done.messages.iter().find(|m| m.role == Role::System).unwrap().text().to_string();
    assert_eq!(stored_system, "You are a tea bot.");
}

#[tokio::test]
async fn recall_is_skipped_for_attachment_only_prompts_and_failing_scopes_fail_the_run() {
    let store = CountingMemory::new();
    store.add(&user("u1"), "likes tea", Map::new(), None).await.unwrap();
    let memory = Memory::builder(store.clone()).scope(user("u1")).tools(false).build().unwrap();
    let model = ScriptedModel::responses(vec![text("a"), text("b")]);
    let agent = Agent::builder("a").model(model.clone()).memory(memory).build().unwrap();
    let input = Input::Parts(vec![InputPart::Attachment(nexura_core::Attachment::url("image/png", "https://example.com/a.png"))]);
    Runner::new().run(&agent, input).await.unwrap();
    assert_eq!(store.searches(), 0);
    assert!(!system_text(&model.requests.lock()[0]).contains("Relevant memories"));

    let bad = Memory::builder(store.clone()).scope_fn(|_| Ok(MemoryScope::User("  ".into()))).tools(false).build().unwrap();
    let agent = Agent::builder("b").model(model).memory(bad).build().unwrap();
    let e = Runner::new().run(&agent, "hello there").await.unwrap_err();
    assert!(matches!(e, NexuraError::Validation(m) if m.contains("non-empty")));
    assert_eq!(store.searches(), 0, "a bad namespace never falls back to a shared one");
}

#[tokio::test]
async fn remember_and_recall_tools_are_scoped_idempotent_and_reject_overlong_text() {
    let store = CountingMemory::new();
    let memory = Memory::builder(store.clone()).scope(user("u1")).auto_recall(false).build().unwrap();
    let long = "x".repeat(2100);
    let model = ScriptedModel::responses(vec![
        calls(vec![("r1", "remember", json!({"text": "Prefers green tea"})), ("r2", "remember", json!({"text": "prefers  GREEN tea"})), ("r3", "remember", json!({"text": long}))]),
        call("q1", "recall", json!({"query": "green tea"})),
        text("saved"),
    ]);
    let agent = Agent::builder("mem").model(model.clone()).memory(memory.clone()).build().unwrap();
    assert_eq!(agent.tools().iter().map(|t| t.name()).collect::<Vec<_>>(), vec!["remember", "recall"]);
    let r = Runner::new().run(&agent, "remember my tea").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let tool_texts: Vec<String> = r.messages.iter().filter(|m| m.role == Role::Tool).map(|m| m.text().to_string()).collect();
    assert!(tool_texts[0].contains("\"remembered\""), "{tool_texts:?}");
    assert!(tool_texts[1].contains("already_remembered"));
    assert!(tool_texts[2].contains("too long (2100 characters, limit 2000)"));
    assert!(tool_texts[3].contains("Prefers green tea"));
    assert_eq!(store.list(&user("u1"), 10).await.unwrap().len(), 1);
    assert!(store.list(&user("u2"), 10).await.unwrap().is_empty());
    // a tool named like a memory tool collides at build time
    let clash: Arc<dyn Tool> = Arc::new(FnTool::new(ToolSpec::new("remember", "", json!({"type":"object"})), |_, _| async { Ok(ToolOutput::text("x")) }));
    assert!(Agent::builder("c").model(ScriptedModel::responses(vec![])).tool(clash).memory(memory).build().is_err());
}

// ------------------------------------------------------------------------------- extraction

#[tokio::test]
async fn extraction_hook_saves_after_completed_runs_without_duplicates() {
    let store = CountingMemory::new();
    let extractor = extractor_fn(|run| async move { Ok(vec![format!("User asked: {}", run.messages.iter().find(|m| m.role == Role::User).map(|m| m.text().to_string()).unwrap_or_default())]) });
    let memory = Memory::builder(store.clone()).scope(user("u1")).auto_recall(false).tools(false).extractor(extractor).build().unwrap();
    let model = ScriptedModel::responses(vec![text("one"), text("two")]);
    let agent = Agent::builder("e").model(model).memory(memory).build().unwrap();
    let runner = Runner::new();
    runner.run(&agent, "about tea").await.unwrap();
    runner.run(&agent, "about tea").await.unwrap();
    let all = store.list(&user("u1"), 10).await.unwrap();
    assert_eq!(all.len(), 1, "the same extraction is stored once");
    assert_eq!(all[0].text, "User asked: about tea");

    // a failing extractor never fails the run
    let failing = extractor_fn(|_| async { Err::<Vec<String>, _>(NexuraError::Other("extractor exploded".into())) });
    let memory = Memory::builder(store).scope(user("u1")).auto_recall(false).tools(false).extractor(failing).build().unwrap();
    let agent = Agent::builder("e2").model(ScriptedModel::responses(vec![text("fine")])).memory(memory).build().unwrap();
    let r = Runner::new().run(&agent, "hi").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    let ev = r.events_of(RunEventType::Custom);
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data["name"], "memory_extraction_failed");
}

// ------------------------------------------------------------------------------- sqlite + embeddings

/// Words of one family share a dimension, so "drink" is close to "tea" without sharing a word.
struct FamilyEmbedder;

#[async_trait]
impl EmbeddingModel for FamilyEmbedder {
    fn model_id(&self) -> &str {
        "family:test"
    }
    async fn embed(&self, texts: &[String], _purpose: EmbedPurpose, _ctx: &ExecutionContext) -> Result<EmbeddingResult> {
        let families: [&[&str]; 2] = [&["tea", "coffee", "drink", "beverage"], &["bike", "bicycle", "ride"]];
        let vectors = texts
            .iter()
            .map(|t| {
                let lower = t.to_lowercase();
                families.iter().map(|f| f.iter().filter(|w| lower.contains(*w)).count() as f32).collect::<Vec<f32>>()
            })
            .collect();
        Ok(EmbeddingResult { vectors, usage: Some(Usage::new(3, 0)), model: Some("family:test".into()) })
    }
}

#[tokio::test]
async fn sqlite_memory_persists_and_embedding_search_finds_paraphrases() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mem.db");
    {
        let keyword = SqliteMemoryStore::open(&path).await.unwrap();
        keyword.add(&user("a"), "Alice drinks green tea", Map::new(), None).await.unwrap();
        keyword.add(&user("a"), "Alice rides a red bicycle", Map::new(), None).await.unwrap();
        keyword.add(&user("b"), "Bob drinks coffee", Map::new(), None).await.unwrap();
        let hits = keyword.search(&user("a"), "alice tea", 5, None).await.unwrap().records;
        assert_eq!(hits.len(), 2, "both mention alice; coverage ranks the tea memory first");
        assert!(hits[0].text.contains("green tea") && hits[0].score == Some(1.0) && hits[1].score == Some(0.5));
        assert!(keyword.search(&user("a"), "beverage", 5, None).await.unwrap().records.is_empty(), "no shared word, no keyword hit");
    }
    // reopened with an embedder: the old rows fall back to keyword scoring, new rows are embedded
    let store = SqliteMemoryStore::open_with_embedder(&path, Arc::new(FamilyEmbedder)).await.unwrap();
    assert_eq!(store.list(&user("a"), 10).await.unwrap().len(), 2, "rows survive reopening");
    store.add(&user("a"), "Alice likes a hot beverage: coffee", Map::new(), None).await.unwrap();
    let hits = store.search(&user("a"), "drink", 5, None).await.unwrap();
    assert_eq!(hits.records.len(), 1);
    assert!(hits.records[0].text.contains("hot beverage"));
    assert_eq!(hits.records[0].score, Some(1.0));
    assert_eq!(hits.usage.as_ref().and_then(|u| u.prompt_tokens), Some(3));
    assert!(store.search(&user("b"), "bike", 5, None).await.unwrap().records.is_empty());
    // delete is scoped, expiry hides and prunes
    let id = hits.records[0].id.clone();
    assert!(!store.delete(&user("b"), &id).await.unwrap());
    assert!(store.delete(&user("a"), &id).await.unwrap());
    store.add(&user("a"), "stale tea fact", Map::new(), Some(1.0)).await.unwrap();
    assert!(store.search(&user("a"), "stale", 5, None).await.unwrap().records.is_empty());
    assert_eq!(store.prune(Some(&user("a"))).await.unwrap(), 1);
}

#[tokio::test]
async fn embedding_usage_of_the_recall_counts_toward_the_run() {
    let store = nexura_agents::InMemoryMemoryStore::with_embedder(Arc::new(FamilyEmbedder));
    store.add(&user("u"), "tea is great", Map::new(), None).await.unwrap();
    let memory = Memory::builder(Arc::new(store)).scope(user("u")).tools(false).build().unwrap();
    let model = ScriptedModel::responses(vec![text_usage("ok", 10, 5)]);
    let agent = Agent::builder("u").model(model).memory(memory).build().unwrap();
    let r = Runner::new().run(&agent, "what drink?").await.unwrap();
    assert_eq!(r.usage.prompt_tokens, Some(13), "10 model + 3 embedding");
}

// ------------------------------------------------------------------------------- sqlite sessions

fn msgs(texts: &[&str]) -> Vec<Message> {
    texts.iter().map(|t| Message::user(*t)).collect()
}

#[tokio::test]
async fn sqlite_session_store_compare_and_swap_across_instances() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("sessions.db");
    let a = SqliteSessionStore::open(&path).await.unwrap();
    let b = SqliteSessionStore::open(&path).await.unwrap();
    assert!(a.get("s").await.unwrap().is_none());
    let mut state = Map::new();
    state.insert("k".into(), json!({"n": [1, 2]}));
    let s1 = a.save("s", &msgs(&["héllo", "नमस्ते"]), 0, Some(&state)).await.unwrap();
    assert_eq!(s1.revision, 1);
    // the second instance sees the write and loses a race it started from revision 0
    let e = b.save("s", &msgs(&["x"]), 0, None).await.unwrap_err();
    assert!(matches!(e, NexuraError::SessionConflict { expected: 0, actual: 1 }), "{e}");
    let seen = b.get("s").await.unwrap().unwrap();
    assert_eq!((seen.revision, seen.messages.len(), seen.state["k"].clone()), (1, 2, json!({"n": [1, 2]})));
    assert_eq!(seen.messages[1].text(), "नमस्ते");
    let s2 = b.save("s", &msgs(&["x", "y", "z"]), 1, None).await.unwrap();
    assert_eq!(s2.revision, 2);
    assert!(matches!(a.save("s", &msgs(&["late"]), 1, None).await.unwrap_err(), NexuraError::SessionConflict { expected: 1, actual: 2 }));
    // a new session cannot be saved with a non-zero expected revision
    assert!(matches!(a.save("fresh", &msgs(&["x"]), 3, None).await.unwrap_err(), NexuraError::SessionConflict { expected: 3, actual: 0 }));
    // delete leaves a tombstone: a recreated session continues the count
    assert!(a.delete("s").await.unwrap());
    assert!(!a.delete("s").await.unwrap());
    assert!(b.get("s").await.unwrap().is_none());
    assert_eq!(b.save("s", &msgs(&["again"]), 0, None).await.unwrap().revision, 3);
    a.save("t", &msgs(&["x"]), 0, None).await.unwrap();
    assert_eq!(a.list_sessions().await.unwrap(), vec!["s".to_string(), "t".to_string()]);
    a.close().await.unwrap();
    // reopening keeps everything
    let c = SqliteSessionStore::open(&path).await.unwrap();
    assert_eq!(c.get("s").await.unwrap().unwrap().revision, 3);
}

#[tokio::test]
async fn runner_persists_history_in_the_sqlite_session_store() {
    let dir = tempfile::tempdir().unwrap();
    let store = Arc::new(SqliteSessionStore::open(dir.path().join("s.db")).await.unwrap());
    let model = ScriptedModel::responses(vec![text("first"), text("second")]);
    let agent = Agent::builder("chat").instructions("Chat.").model(model.clone()).build().unwrap();
    let runner = Runner::builder().session_store(store.clone()).build().unwrap();
    let cfg = || RunConfig::default().with_session("conv").with_state("seen", json!(1));
    runner.run_with(&agent, "hello", cfg()).await.unwrap();
    runner.run_with(&agent, "again", cfg()).await.unwrap();
    let snap = store.get("conv").await.unwrap().unwrap();
    assert_eq!(snap.revision, 2);
    assert_eq!(snap.messages.iter().filter(|m| m.role == Role::User).count(), 2);
    assert_eq!(snap.state["seen"], json!(1));
    // the second request carried the first turn's history
    assert!(model.requests.lock()[1].messages.iter().any(|m| m.text() == "first"));
}

#[tokio::test]
async fn memory_block_is_persisted_in_checkpoints_so_crash_recovery_does_not_recall_again() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use nexura_agents::{CheckpointStore, DurableConfig, InMemoryCheckpointStore};
    let store = CountingMemory::new();
    store.add(&user("u1"), "The user likes green tea", Map::new(), None).await.unwrap();
    let memory = Memory::builder(store.clone()).scope(user("u1")).tools(false).build().unwrap();
    let started = Arc::new(tokio::sync::Notify::new());
    let runs = Arc::new(AtomicUsize::new(0));
    let tool: Arc<dyn Tool> = {
        let (started, runs) = (started.clone(), runs.clone());
        Arc::new(
            FnTool::new(ToolSpec::new("slow", "", json!({"type":"object"})), move |_, _| {
                let (started, runs) = (started.clone(), runs.clone());
                async move {
                    if runs.fetch_add(1, Ordering::SeqCst) == 0 {
                        started.notify_one();
                        futures::future::pending::<()>().await;
                    }
                    Ok(ToolOutput::text("slow done"))
                }
            })
            .with_effect(nexura_core::ToolEffect::Idempotent),
        )
    };
    let model = ScriptedModel::responses(vec![call("c1", "slow", json!({})), text("finished")]);
    let agent = Agent::builder("tea").instructions("Tea bot.").model(model.clone()).tool(tool).memory(memory).build().unwrap();
    let ckpt = Arc::new(InMemoryCheckpointStore::durable());
    let dynstore: Arc<dyn CheckpointStore> = ckpt;
    let ttl = Duration::from_millis(400);
    let runner = Runner::builder().checkpoint_store(dynstore.clone()).lease_ttl(ttl).build().unwrap();
    {
        let fut = runner.run_durable(&agent, "which tea do I like?", DurableConfig::new("mem-run", dynstore.clone()).lease_ttl(ttl));
        tokio::pin!(fut);
        tokio::select! { _ = &mut fut => panic!("finished"), _ = started.notified() => {} }
    }
    assert_eq!(store.searches(), 1);
    tokio::time::sleep(Duration::from_millis(600)).await;
    let r = runner.recover(&agent, "mem-run").await.unwrap();
    assert_eq!(r.status, RunStatus::Completed);
    assert_eq!(store.searches(), 1, "recovery reuses the persisted block");
    let after = system_text(&model.requests.lock()[1]);
    assert!(after.contains("The user likes green tea"));
    assert_eq!(r.messages.iter().find(|m| m.role == Role::System).unwrap().text(), "Tea bot.");
}
