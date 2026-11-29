//! Hook inheritance into nested runs (`as_tool`) and process-level default hooks. These tests
//! touch process-global state, so they live in their own test binary and run one at a time.

mod common;

use std::sync::Arc;

use async_trait::async_trait;
use common::*;
use nexura_agents::hooks::unlock_default_hooks_for_tests;
use nexura_agents::{active_hooks, default_hooks, default_hooks_locked, set_default_hooks, Agent, ComposedHooks, DynHooks, Hooks, RunContext, Runner};
use nexura_core::{ModelResponse, Result};
use parking_lot::Mutex;
use serde_json::json;

static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[derive(Default)]
struct Spy {
    label: &'static str,
    log: Mutex<Vec<String>>,
}

impl Spy {
    fn new(label: &'static str) -> Arc<Self> {
        Arc::new(Self { label, log: Mutex::new(Vec::new()) })
    }
    fn log(&self) -> Vec<String> {
        self.log.lock().clone()
    }
}

#[async_trait]
impl Hooks for Spy {
    async fn on_agent_start(&self, _ctx: &RunContext, agent: &Agent) -> Result<()> {
        self.log.lock().push(format!("{}:start:{}:inherited={}", self.label, agent.name(), active_hooks().len()));
        Ok(())
    }
    async fn before_model(&self, _ctx: &RunContext, _m: &[nexura_core::Message]) -> Result<Option<ModelResponse>> {
        self.log.lock().push(format!("{}:model", self.label));
        Ok(None)
    }
}

fn plain(name: &str, replies: Vec<&str>) -> Agent {
    Agent::builder(name).model(ScriptedModel::responses(replies.into_iter().map(text).collect())).build().unwrap()
}

fn parent_calling_child() -> (Agent, Agent) {
    let child = plain("child", vec!["child says hi"]);
    let parent = Agent::builder("parent")
        .model(ScriptedModel::responses(vec![call("1", "child", json!({"request": "hello"})), text("parent done")]))
        .agent_tool(child.as_tool(None, None, None))
        .build()
        .unwrap();
    (parent, child)
}

#[tokio::test]
async fn runner_hooks_are_inherited_by_as_tool_runs() {
    let _g = LOCK.lock().await;
    unlock_default_hooks_for_tests();
    let spy = Spy::new("p");
    let (parent, _child) = parent_calling_child();
    let runner = Runner::builder().hooks(spy.clone()).build().unwrap();
    let r = runner.run(&parent, "go").await.unwrap();
    assert_eq!(r.final_output, "parent done");
    let log = spy.log();
    // the child's own runner has no hooks, yet the parent's hook saw the child's run
    assert!(log.iter().any(|l| l.starts_with("p:start:child")), "{log:?}");
    assert_eq!(log.iter().filter(|l| l.as_str() == "p:model").count(), 3, "parent turn 1 + child + parent turn 2: {log:?}");
    // outside a run nothing is active
    assert!(active_hooks().is_empty());
}

#[tokio::test]
async fn a_hooks_object_met_twice_runs_once() {
    let _g = LOCK.lock().await;
    unlock_default_hooks_for_tests();
    let spy = Spy::new("p");
    let child = plain("child", vec!["c"]);
    // the same object on the child's own runner and on the parent's
    let child_runner = Runner::builder().hooks(spy.clone()).build().unwrap();
    let parent = Agent::builder("parent")
        .model(ScriptedModel::responses(vec![call("1", "child", json!({"request": "x"})), text("ok")]))
        .agent_tool(child.as_tool(None, None, Some(child_runner)))
        .build()
        .unwrap();
    let runner = Runner::builder().hooks(spy.clone()).build().unwrap();
    runner.run(&parent, "go").await.unwrap();
    let log = spy.log();
    assert_eq!(log.iter().filter(|l| l.starts_with("p:start:child")).count(), 1, "{log:?}");
    assert_eq!(log.iter().filter(|l| l.as_str() == "p:model").count(), 3, "{log:?}");
}

#[tokio::test]
async fn nested_run_sees_the_outer_hooks_first_and_its_own_after() {
    let _g = LOCK.lock().await;
    unlock_default_hooks_for_tests();
    let outer = Spy::new("outer");
    let inner = Spy::new("inner");
    let child = plain("child", vec!["c"]);
    let child_runner = Runner::builder().hooks(inner.clone()).build().unwrap();
    let parent = Agent::builder("parent")
        .model(ScriptedModel::responses(vec![call("1", "child", json!({"request": "x"})), text("ok")]))
        .agent_tool(child.as_tool(None, None, Some(child_runner)))
        .build()
        .unwrap();
    Runner::builder().hooks(outer.clone()).build().unwrap().run(&parent, "go").await.unwrap();
    let inner_log = inner.log();
    // the inner hook only ever runs for the child, with the outer hook inherited (outer + inner active)
    assert_eq!(inner_log, vec!["inner:start:child:inherited=2".to_string(), "inner:model".to_string()]);
    assert!(outer.log().iter().any(|l| l.starts_with("outer:start:child")));
}

#[tokio::test]
async fn the_process_default_applies_to_every_runner_and_nested_run() {
    let _g = LOCK.lock().await;
    unlock_default_hooks_for_tests();
    let policy = Spy::new("policy");
    let own = Spy::new("own");
    set_default_hooks(Some(policy.clone() as DynHooks), false).unwrap();
    assert!(default_hooks().is_some());
    assert!(!default_hooks_locked());
    let (parent, _c) = parent_calling_child();
    Runner::builder().hooks(own.clone()).build().unwrap().run(&parent, "go").await.unwrap();
    assert!(policy.log().iter().any(|l| l.starts_with("policy:start:parent")));
    assert!(policy.log().iter().any(|l| l.starts_with("policy:start:child")));
    // the default comes first, the runner's own hooks after it
    let effective = Runner::builder().hooks(own.clone()).build().unwrap().effective_hooks();
    assert_eq!(effective.members().len(), 2);
    // a runner can opt out of an unlocked default (tests only) and keeps its own hooks
    let opted_out = Runner::builder().default_hooks(false).hooks(own.clone()).build().unwrap();
    assert_eq!(opted_out.effective_hooks().members().len(), 1);
    set_default_hooks(None, false).unwrap();
    assert!(default_hooks().is_none());
    unlock_default_hooks_for_tests();
}

#[tokio::test]
async fn a_locked_default_cannot_be_replaced_removed_or_opted_out() {
    let _g = LOCK.lock().await;
    unlock_default_hooks_for_tests();
    let policy: DynHooks = Spy::new("policy");
    set_default_hooks(Some(policy.clone()), true).unwrap();
    assert!(default_hooks_locked());
    // installing the same object again is allowed
    set_default_hooks(Some(policy.clone()), true).unwrap();
    assert!(set_default_hooks(None, false).is_err());
    assert!(set_default_hooks(Some(Spy::new("other") as DynHooks), false).is_err());
    assert!(Runner::builder().default_hooks(false).build().is_err());
    // the locked default stays in effect even for a runner that tried to leave it out
    let effective = Runner::new().effective_hooks();
    assert_eq!(effective.members().len(), 1);
    unlock_default_hooks_for_tests();
    assert!(!default_hooks_locked());
}

#[tokio::test]
async fn compositions_flatten_and_deduplicate() {
    let _g = LOCK.lock().await;
    let a: DynHooks = Spy::new("a");
    let b: DynHooks = Spy::new("b");
    let inner: DynHooks = Arc::new(ComposedHooks::new(vec![a.clone(), b.clone()]));
    let outer = ComposedHooks::new(vec![inner, a.clone(), b]);
    assert_eq!(outer.members().len(), 2);
}

#[tokio::test]
async fn scoped_hooks_do_not_leak_to_the_caller() {
    let _g = LOCK.lock().await;
    let a: DynHooks = Spy::new("a");
    let seen = nexura_agents::scoped(vec![a], async { active_hooks().len() }).await;
    assert_eq!(seen, 1);
    assert!(active_hooks().is_empty());
}

#[tokio::test]
async fn streamed_runs_make_hooks_active_only_while_polled() {
    use futures::StreamExt;
    let _g = LOCK.lock().await;
    unlock_default_hooks_for_tests();
    let spy = Spy::new("s");
    let (parent, _c) = parent_calling_child();
    let runner = Runner::builder().hooks(spy.clone()).build().unwrap();
    let mut stream = runner.run_streamed(&parent, "go");
    let mut n = 0;
    while let Some(ev) = stream.next().await {
        ev.unwrap();
        assert!(active_hooks().is_empty(), "the consumer never sees the run's hooks");
        n += 1;
    }
    assert!(n > 0);
    assert!(spy.log().iter().any(|l| l.starts_with("s:start:child")));
}
