//! Backend-independent [`CheckpointSaver`] contract tests (spec 5.3, 5.10 and 12.8).
//!
//! [`run_saver_conformance`] runs every case against one saver. Cases use unique thread ids, so a
//! shared database can be reused, and they pass correct `new_versions` to every `put` so that
//! backends storing one blob per `(channel, version)` (Postgres) behave like whole-checkpoint ones.
//! Failures panic with a message naming the violated rule.

use std::collections::BTreeMap;

use warpra::checkpoint::{uuid6, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver, CheckpointSource, ListQuery, PruneStrategy};
use warpra::consts;
use warpra::types::{ChannelVersions, Version};
use serde_json::{json, Map, Value};

fn tid(prefix: &str) -> String {
    format!("{prefix}-{}", uuid::Uuid::new_v4())
}

fn meta(step: i64, source: CheckpointSource, extra: Value) -> CheckpointMetadata {
    CheckpointMetadata { source: Some(source), step, parents: BTreeMap::new(), extra: extra.as_object().cloned().unwrap_or_default() }
}

/// Build the next checkpoint after `prev` applying `updates` (a `Null`-free channel -> value list)
/// and return it with the `new_versions` map to hand to `put`.
fn next_cp(saver: &dyn CheckpointSaver, prev: Option<&Checkpoint>, step: i64, updates: &[(&str, Value)]) -> (Checkpoint, ChannelVersions) {
    let mut cp = Checkpoint::empty();
    cp.id = uuid6(step);
    if let Some(p) = prev {
        cp.channel_values = p.channel_values.clone();
        cp.channel_versions = p.channel_versions.clone();
        cp.versions_seen = p.versions_seen.clone();
    }
    let mut new_versions = ChannelVersions::new();
    for (ch, v) in updates {
        let max = cp.channel_versions.values().max().cloned();
        let ver: Version = saver.get_next_version(max.as_ref());
        cp.channel_values.insert((*ch).to_string(), v.clone());
        cp.channel_versions.insert((*ch).to_string(), ver.clone());
        new_versions.insert((*ch).to_string(), ver);
    }
    cp.updated_channels = Some(updates.iter().map(|(c, _)| (*c).to_string()).collect());
    (cp, new_versions)
}

async fn put_chain(saver: &dyn CheckpointSaver, thread: &str, ns: &str, n: usize) -> Vec<(CheckpointConfig, Checkpoint)> {
    let mut out: Vec<(CheckpointConfig, Checkpoint)> = Vec::new();
    for i in 0..n {
        let parent_cfg = out.last().map(|(c, _)| c.clone()).unwrap_or_else(|| CheckpointConfig::new(thread).with_ns(ns));
        let (cp, nv) = next_cp(saver, out.last().map(|(_, c)| c), i as i64, &[("count", json!(i)), ("label", json!(format!("v{i}")))]);
        let m = meta(i as i64, if i == 0 { CheckpointSource::Input } else { CheckpointSource::Loop }, json!({"run_id": format!("run-{}", i % 2), "tag": "x"}));
        let cfg = saver.put(&parent_cfg, &cp, &m, &nv).await.expect("put failed");
        out.push((cfg, cp));
    }
    out
}

fn ids(ts: &[warpra::CheckpointTuple]) -> Vec<String> {
    ts.iter().map(|t| t.config.checkpoint_id.clone().unwrap_or_default()).collect()
}

/// `put` returns the new address and `get_tuple` round-trips checkpoint, metadata and parent.
pub async fn case_put_and_get_roundtrip(saver: &dyn CheckpointSaver) {
    let t = tid("rt");
    let (cp, nv) = next_cp(
        saver,
        None,
        -1,
        &[
            ("s", json!("text")),
            ("n", json!(42)),
            ("f", json!(1.5)),
            ("b", json!(true)),
            ("obj", json!({"a": [1, 2, {"z": null}], "k": "v"})),
            ("arr", json!([1, "two", 3.0])),
            ("raw", json!({"$bytes": "aGk="})),
        ],
    );
    let mut cp = cp;
    cp.versions_seen.insert("node_a".into(), cp.channel_versions.iter().take(2).map(|(k, v)| (k.clone(), v.clone())).collect());
    let m = CheckpointMetadata { parents: BTreeMap::from([("child".to_string(), "abc".to_string())]), ..meta(-1, CheckpointSource::Input, json!({"run_id": "r1"})) };
    let cfg = saver.put(&CheckpointConfig::new(&t), &cp, &m, &nv).await.expect("put");
    assert_eq!(cfg.thread_id, t, "put must return the thread id");
    assert_eq!(cfg.checkpoint_ns, "", "put must return the namespace");
    assert_eq!(cfg.checkpoint_id.as_deref(), Some(cp.id.as_str()), "put must return the new checkpoint id");
    let got = saver.get_tuple(&CheckpointConfig::new(&t)).await.expect("get").expect("tuple must exist");
    assert_eq!(got.config, cfg, "get_tuple config carries the resolved id");
    assert_eq!(got.checkpoint, cp, "checkpoint (values, versions, versions_seen, updated_channels) must round-trip");
    assert_eq!(got.metadata, m, "metadata must round-trip");
    assert!(got.parent_config.is_none(), "first checkpoint has no parent");
    assert!(got.pending_writes.is_empty());
}

/// Missing threads / ids give `None`; id lookups and "latest" resolve correctly; parents are linked.
pub async fn case_get_tuple_lookup(saver: &dyn CheckpointSaver) {
    let t = tid("get");
    assert!(saver.get_tuple(&CheckpointConfig::new(&t)).await.unwrap().is_none(), "unknown thread -> None");
    let chain = put_chain(saver, &t, "", 3).await;
    let latest = saver.get_tuple(&CheckpointConfig::new(&t)).await.unwrap().unwrap();
    assert_eq!(latest.config.checkpoint_id, chain[2].0.checkpoint_id, "latest = max checkpoint_id");
    assert_eq!(latest.parent_config.as_ref().and_then(|c| c.checkpoint_id.clone()), chain[1].0.checkpoint_id, "parent link");
    let mid = saver.get_tuple(&chain[1].0).await.unwrap().unwrap();
    assert_eq!(mid.checkpoint, chain[1].1, "specific id loads exactly that checkpoint");
    assert_eq!(mid.parent_config.unwrap().checkpoint_id, chain[0].0.checkpoint_id);
    let first = saver.get_tuple(&chain[0].0).await.unwrap().unwrap();
    assert!(first.parent_config.is_none());
    let missing = CheckpointConfig::new(&t).with_id("00000000-0000-0000-0000-000000000001");
    assert!(saver.get_tuple(&missing).await.unwrap().is_none(), "unknown checkpoint id -> None, not an error");
}

/// A fork writes the loaded checkpoint's id as parent even when a newer head exists.
pub async fn case_fork_keeps_given_parent(saver: &dyn CheckpointSaver) {
    let t = tid("fork");
    let chain = put_chain(saver, &t, "", 3).await;
    let (cp, nv) = next_cp(saver, Some(&chain[0].1), 5, &[("label", json!("forked"))]);
    let cfg = saver.put(&chain[0].0, &cp, &meta(5, CheckpointSource::Fork, json!({})), &nv).await.unwrap();
    let got = saver.get_tuple(&cfg).await.unwrap().unwrap();
    assert_eq!(got.parent_config.unwrap().checkpoint_id, chain[0].0.checkpoint_id, "fork parent is the loaded checkpoint");
    assert_eq!(got.checkpoint.channel_values["label"], json!("forked"));
    // the original branch is untouched
    let orig = saver.get_tuple(&chain[1].0).await.unwrap().unwrap();
    assert_eq!(orig.checkpoint.channel_values["label"], json!("v1"));
}

/// Channel values may change, appear and disappear between checkpoints without cross-talk.
pub async fn case_incremental_channels(saver: &dyn CheckpointSaver) {
    let t = tid("inc");
    let (c1, n1) = next_cp(saver, None, 0, &[("a", json!({"x": 1})), ("b", json!([1]))]);
    let r1 = saver.put(&CheckpointConfig::new(&t), &c1, &meta(0, CheckpointSource::Loop, json!({})), &n1).await.unwrap();
    let (c2, n2) = next_cp(saver, Some(&c1), 1, &[("b", json!([1, 2])), ("c", json!("new"))]);
    let r2 = saver.put(&r1, &c2, &meta(1, CheckpointSource::Loop, json!({})), &n2).await.unwrap();
    let mut c3 = next_cp(saver, Some(&c2), 2, &[]).0;
    // A channel that becomes empty is *not* carried silently: LangGraph bumps its version on every
    // clear (docs/specs/03 section 2.5 "Version-bump rules recap" and 1.9 `create_checkpoint`; upstream `_dump_blobs` writes an `empty` blob for any new version without a value), so `a` gets a new version with no value.
    // Blob-per-version savers then find no blob for (a, new version) and omit it on read.
    c3.channel_values.remove("a");
    let max = c3.channel_versions.values().max().cloned();
    let cleared: Version = saver.get_next_version(max.as_ref());
    c3.channel_versions.insert("a".to_string(), cleared.clone());
    let mut n3 = ChannelVersions::new();
    n3.insert("a".to_string(), cleared);
    let r3 = saver.put(&r2, &c3, &meta(2, CheckpointSource::Loop, json!({})), &n3).await.unwrap();
    for (cfg, cp) in [(&r1, &c1), (&r2, &c2), (&r3, &c3)] {
        let got = saver.get_tuple(cfg).await.unwrap().unwrap();
        assert_eq!(got.checkpoint.channel_values, cp.channel_values, "channel values of {:?}", cfg.checkpoint_id);
        assert_eq!(got.checkpoint.channel_versions, cp.channel_versions);
    }
    assert_eq!(saver.get_tuple(&r1).await.unwrap().unwrap().checkpoint.channel_values["b"], json!([1]), "older checkpoint keeps its own value");
}

/// Namespaces are separate keys; `list` without a namespace spans all of them.
pub async fn case_namespaces(saver: &dyn CheckpointSaver) {
    let t = tid("ns");
    let root = put_chain(saver, &t, "", 2).await;
    let child = put_chain(saver, &t, "sub:1", 2).await;
    let got = saver.get_tuple(&CheckpointConfig::new(&t).with_ns("sub:1")).await.unwrap().unwrap();
    assert_eq!(got.config.checkpoint_id, child[1].0.checkpoint_id);
    assert_eq!(got.config.checkpoint_ns, "sub:1");
    let got = saver.get_tuple(&CheckpointConfig::new(&t)).await.unwrap().unwrap();
    assert_eq!(got.config.checkpoint_id, root[1].0.checkpoint_id);
    let all = saver.list(&ListQuery::thread(&t), None, None, None).await.unwrap();
    assert_eq!(all.len(), 4, "unset namespace spans every namespace");
    let only_child = saver.list(&ListQuery::thread(&t).with_ns("sub:1"), None, None, None).await.unwrap();
    assert_eq!(only_child.len(), 2);
    assert!(only_child.iter().all(|x| x.config.checkpoint_ns == "sub:1"));
    let only_root = saver.list(&ListQuery::thread(&t).with_ns(""), None, None, None).await.unwrap();
    assert_eq!(only_root.len(), 2);
    assert!(saver.get_tuple(&CheckpointConfig::new(&t).with_ns("nope")).await.unwrap().is_none());
}

/// Threads are isolated from each other.
pub async fn case_thread_isolation(saver: &dyn CheckpointSaver) {
    let (a, b) = (tid("iso-a"), tid("iso-b"));
    put_chain(saver, &a, "", 2).await;
    put_chain(saver, &b, "", 3).await;
    assert_eq!(saver.list(&ListQuery::thread(&a), None, None, None).await.unwrap().len(), 2);
    assert_eq!(saver.list(&ListQuery::thread(&b), None, None, None).await.unwrap().len(), 3);
    let all = saver.list(&ListQuery::default(), None, None, None).await.unwrap();
    let ours: Vec<_> = all.iter().filter(|t| t.config.thread_id == a || t.config.thread_id == b).collect();
    assert_eq!(ours.len(), 5, "list without thread spans threads");
}

/// `list`: newest first, `before`, `limit`, combined, empty result, id restriction.
pub async fn case_list_order_before_limit(saver: &dyn CheckpointSaver) {
    let t = tid("list");
    let chain = put_chain(saver, &t, "", 5).await;
    let want: Vec<String> = chain.iter().rev().map(|(c, _)| c.checkpoint_id.clone().unwrap()).collect();
    let q = ListQuery::thread(&t);
    let all = saver.list(&q, None, None, None).await.unwrap();
    assert_eq!(ids(&all), want, "newest first");
    assert_eq!(all[0].parent_config.as_ref().unwrap().checkpoint_id, chain[3].0.checkpoint_id);
    assert_eq!(ids(&saver.list(&q, None, None, Some(2)).await.unwrap()), want[..2].to_vec(), "limit");
    assert!(saver.list(&q, None, None, Some(0)).await.unwrap().is_empty(), "limit 0");
    let before = &chain[3].0;
    assert_eq!(ids(&saver.list(&q, None, Some(before), None).await.unwrap()), want[2..].to_vec(), "before is exclusive");
    assert_eq!(ids(&saver.list(&q, None, Some(before), Some(2)).await.unwrap()), want[2..4].to_vec(), "limit applies after before");
    assert!(saver.list(&ListQuery::thread(tid("none")), None, None, None).await.unwrap().is_empty(), "empty result");
    let one = saver.list(&q.clone().with_ns(""), None, None, None).await.unwrap();
    assert_eq!(one.len(), 5);
    let by_id = ListQuery { checkpoint_id: chain[1].0.checkpoint_id.clone(), ..ListQuery::thread(&t) };
    assert_eq!(ids(&saver.list(&by_id, None, None, None).await.unwrap()), vec![chain[1].0.checkpoint_id.clone().unwrap()]);
}

/// `list` metadata filters on top-level keys (strings and integers) combined with other restrictions.
pub async fn case_list_metadata_filter(saver: &dyn CheckpointSaver) {
    let t = tid("filter");
    let chain = put_chain(saver, &t, "", 5).await; // step 0..4, run_id run-0/run-1, tag x
    let q = ListQuery::thread(&t);
    let f = |v: Value| -> Map<String, Value> { v.as_object().cloned().unwrap() };
    let by_source = saver.list(&q, Some(&f(json!({"source": "input"}))), None, None).await.unwrap();
    assert_eq!(by_source.len(), 1, "filter on source");
    assert_eq!(by_source[0].config.checkpoint_id, chain[0].0.checkpoint_id);
    assert_eq!(saver.list(&q, Some(&f(json!({"step": 2}))), None, None).await.unwrap().len(), 1, "filter on int step");
    assert_eq!(saver.list(&q, Some(&f(json!({"run_id": "run-0"}))), None, None).await.unwrap().len(), 3, "custom key");
    assert_eq!(saver.list(&q, Some(&f(json!({"run_id": "run-1", "source": "loop"}))), None, None).await.unwrap().len(), 2, "all keys must match");
    assert!(saver.list(&q, Some(&f(json!({"run_id": "nope"}))), None, None).await.unwrap().is_empty(), "no match");
    assert!(saver.list(&q, Some(&f(json!({"source": "input", "step": 3}))), None, None).await.unwrap().is_empty(), "conflicting keys");
    let lim = saver.list(&q, Some(&f(json!({"tag": "x"}))), None, Some(2)).await.unwrap();
    assert_eq!(lim.len(), 2, "limit applies after the filter");
    assert_eq!(lim[0].config.checkpoint_id, chain[4].0.checkpoint_id);
    let before = saver.list(&q, Some(&f(json!({"run_id": "run-0"}))), Some(&chain[4].0), None).await.unwrap();
    assert_eq!(before.len(), 2, "filter + before");
}

/// SQL-backed savers reject metadata filter keys outside `[a-zA-Z0-9_.-]` (injection guard) and
/// accept hyphens, dots and digits.
pub async fn case_invalid_filter_keys(saver: &dyn CheckpointSaver) {
    let t = tid("badkey");
    put_chain(saver, &t, "", 1).await;
    let q = ListQuery::thread(&t);
    for bad in ["bad key; DROP TABLE x", "a'b", "x\"y", ""] {
        let f = json!({ bad: 1 }).as_object().cloned().unwrap();
        assert!(saver.list(&q, Some(&f), None, None).await.is_err(), "invalid filter key {bad:?} must be rejected");
    }
    for ok in ["my-key", "k.1", "k_2", "123"] {
        let f = json!({ ok: 1 }).as_object().cloned().unwrap();
        assert!(saver.list(&q, Some(&f), None, None).await.unwrap().is_empty(), "valid key {ok:?}");
    }
}

/// `put_writes`: ordering, idempotency, special channels, checkpoint scoping, error on missing id.
pub async fn case_put_writes(saver: &dyn CheckpointSaver) {
    let t = tid("writes");
    let chain = put_chain(saver, &t, "", 2).await;
    let c0 = &chain[0].0;
    let c1 = &chain[1].0;
    saver.put_writes(c0, &[("a".into(), json!(1)), ("b".into(), json!({"x": 2}))], "task-b", "p2").await.unwrap();
    saver.put_writes(c0, &[("c".into(), json!("three"))], "task-a", "p2").await.unwrap();
    saver.put_writes(c0, &[("d".into(), json!(null)), ("e".into(), json!([1]))], "task-z", "").await.unwrap();
    let got = saver.get_tuple(c0).await.unwrap().unwrap();
    let order: Vec<(String, String)> = got.pending_writes.iter().map(|(t, c, _)| (t.clone(), c.clone())).collect();
    assert_eq!(
        order,
        vec![
            ("task-z".to_string(), "d".to_string()),
            ("task-z".to_string(), "e".to_string()),
            ("task-a".to_string(), "c".to_string()),
            ("task-b".to_string(), "a".to_string()),
            ("task-b".to_string(), "b".to_string()),
        ],
        "writes sorted by (task_path, task_id, idx); empty task_path first"
    );
    assert_eq!(got.pending_writes[0].2, Value::Null);
    assert_eq!(got.pending_writes[4].2, json!({"x": 2}));
    // idempotent: the first value wins for regular writes
    saver.put_writes(c0, &[("a".into(), json!("OVERWRITTEN"))], "task-b", "p2").await.unwrap();
    let got = saver.get_tuple(c0).await.unwrap().unwrap();
    assert_eq!(got.pending_writes.iter().find(|w| w.0 == "task-b" && w.1 == "a").unwrap().2, json!(1), "regular writes are insert-or-ignore");
    assert_eq!(got.pending_writes.len(), 5);
    // special channels are replaced at their fixed index
    saver.put_writes(c0, &[(consts::ERROR.into(), json!("first"))], "task-e", "").await.unwrap();
    saver.put_writes(c0, &[(consts::ERROR.into(), json!("second"))], "task-e", "").await.unwrap();
    saver.put_writes(c0, &[(consts::RESUME.into(), json!([1]))], "task-e", "").await.unwrap();
    saver.put_writes(c0, &[(consts::INTERRUPT.into(), json!({"v": 1})), (consts::RESUME.into(), json!([1, 2]))], "task-e", "").await.unwrap();
    let got = saver.get_tuple(c0).await.unwrap().unwrap();
    let errs: Vec<&Value> = got.pending_writes.iter().filter(|w| w.1 == consts::ERROR).map(|w| &w.2).collect();
    assert_eq!(errs, vec![&json!("second")], "special writes upsert");
    let res: Vec<&Value> = got.pending_writes.iter().filter(|w| w.1 == consts::RESUME).map(|w| &w.2).collect();
    assert_eq!(res, vec![&json!([1, 2])]);
    assert!(got.pending_writes.iter().any(|w| w.1 == consts::INTERRUPT));
    // writes belong to one checkpoint only
    assert!(saver.get_tuple(c1).await.unwrap().unwrap().pending_writes.is_empty());
    // list includes pending writes
    let listed = saver.list(&ListQuery::thread(&t), None, None, None).await.unwrap();
    assert_eq!(listed.last().unwrap().pending_writes.len(), got.pending_writes.len(), "list includes pending writes");
    // writes need a checkpoint id
    assert!(saver.put_writes(&CheckpointConfig::new(&t), &[("a".into(), json!(1))], "task-x", "").await.is_err(), "missing checkpoint_id is an error");
}

/// Writes of different namespaces do not mix.
pub async fn case_writes_across_namespaces(saver: &dyn CheckpointSaver) {
    let t = tid("wns");
    let root = put_chain(saver, &t, "", 1).await;
    let child = put_chain(saver, &t, "sub:1", 1).await;
    saver.put_writes(&root[0].0, &[("r".into(), json!(1))], "t1", "").await.unwrap();
    saver.put_writes(&child[0].0, &[("c".into(), json!(2))], "t1", "").await.unwrap();
    assert_eq!(saver.get_tuple(&root[0].0).await.unwrap().unwrap().pending_writes, vec![("t1".to_string(), "r".to_string(), json!(1))]);
    assert_eq!(saver.get_tuple(&child[0].0).await.unwrap().unwrap().pending_writes, vec![("t1".to_string(), "c".to_string(), json!(2))]);
}

/// `delete_thread` removes every namespace and write of one thread only; unknown threads are a no-op.
pub async fn case_delete_thread(saver: &dyn CheckpointSaver) {
    let (a, b) = (tid("del-a"), tid("del-b"));
    let ca = put_chain(saver, &a, "", 2).await;
    put_chain(saver, &a, "sub:1", 1).await;
    let cb = put_chain(saver, &b, "", 2).await;
    saver.put_writes(&ca[0].0, &[("x".into(), json!(1))], "t", "").await.unwrap();
    saver.put_writes(&cb[0].0, &[("x".into(), json!(1))], "t", "").await.unwrap();
    saver.delete_thread(&a).await.unwrap();
    assert!(saver.list(&ListQuery::thread(&a), None, None, None).await.unwrap().is_empty(), "all namespaces deleted");
    assert!(saver.get_tuple(&ca[0].0).await.unwrap().is_none());
    assert_eq!(saver.list(&ListQuery::thread(&b), None, None, None).await.unwrap().len(), 2, "other threads preserved");
    assert_eq!(saver.get_tuple(&cb[0].0).await.unwrap().unwrap().pending_writes.len(), 1, "other threads' writes preserved");
    // writes of the deleted thread are gone too: re-adding a checkpoint with the same id shows none
    saver.delete_thread(&tid("never-existed")).await.unwrap();
    saver.delete_thread(&a).await.unwrap();
}

// ---- copy_thread / delete_for_runs / prune (ports of the checkpoint-conformance suite) ----

/// Put one checkpoint carrying `run_id` (plus a scalar and a non-scalar channel, so blob-per-version
/// backends store a blob), linked to `prev` when given.
async fn put_run(
    saver: &dyn CheckpointSaver,
    thread: &str,
    ns: &str,
    prev: Option<&(CheckpointConfig, Checkpoint)>,
    step: i64,
    run_id: &str,
    parents: BTreeMap<String, String>,
) -> (CheckpointConfig, Checkpoint) {
    let parent_cfg = prev.map(|p| p.0.clone()).unwrap_or_else(|| CheckpointConfig::new(thread).with_ns(ns));
    let (cp, nv) = next_cp(saver, prev.map(|p| &p.1), step, &[("count", json!(step)), ("obj", json!({"step": step}))]);
    let m = CheckpointMetadata { parents, ..meta(step, CheckpointSource::Loop, json!({"run_id": run_id})) };
    let cfg = saver.put(&parent_cfg, &cp, &m, &nv).await.expect("put failed");
    (cfg, cp)
}

async fn run_chain(saver: &dyn CheckpointSaver, thread: &str, ns: &str, n: usize, run_id: &str) -> Vec<(CheckpointConfig, Checkpoint)> {
    let mut out: Vec<(CheckpointConfig, Checkpoint)> = Vec::new();
    for i in 0..n {
        let c = put_run(saver, thread, ns, out.last(), i as i64, run_id, BTreeMap::new()).await;
        out.push(c);
    }
    out
}

async fn list_ids(saver: &dyn CheckpointSaver, thread: &str, ns: Option<&str>) -> Vec<String> {
    let mut q = ListQuery::thread(thread);
    if let Some(ns) = ns {
        q = q.with_ns(ns);
    }
    ids(&saver.list(&q, None, None, None).await.unwrap())
}

/// `copy_thread`: every checkpoint of every namespace, with metadata, parents, values and writes.
pub async fn case_copy_thread(saver: &dyn CheckpointSaver) {
    let (src, dst) = (tid("cp-src"), tid("cp-dst"));
    let root = run_chain(saver, &src, "", 4, "r").await;
    let child = run_chain(saver, &src, "child:1", 2, "r").await;
    saver.put_writes(&root[3].0, &[("ch".into(), json!("write_val"))], "task-1", "").await.unwrap();
    saver.put_writes(&root[0].0, &[("old".into(), json!(1))], "task-0", "").await.unwrap();
    saver.put_writes(&child[1].0, &[("c".into(), json!({"k": [1]}))], "task-c", "p").await.unwrap();
    let src_before = saver.list(&ListQuery::thread(&src), None, None, None).await.unwrap();

    saver.copy_thread(&src, &dst).await.unwrap();

    // basic + all checkpoints + ordering + namespaces
    let dst_all = saver.list(&ListQuery::thread(&dst), None, None, None).await.unwrap();
    assert_eq!(dst_all.len(), 6, "all checkpoints of all namespaces are copied, not just the latest");
    assert_eq!(list_ids(saver, &dst, Some("")).await, list_ids(saver, &src, Some("")).await, "ordering (newest first) is preserved");
    assert_eq!(list_ids(saver, &dst, Some("child:1")).await.len(), 2, "child namespace copied");
    // content: values (incl. non-scalar blobs), metadata, parent links, writes
    for (cfg, cp) in root.iter().chain(child.iter()) {
        let target = CheckpointConfig { thread_id: dst.clone(), ..cfg.clone() };
        let s = saver.get_tuple(cfg).await.unwrap().unwrap();
        let d = saver.get_tuple(&target).await.unwrap().expect("copied checkpoint must be addressable by the same id");
        assert_eq!(d.checkpoint, *cp, "checkpoint round-trips through the copy");
        assert_eq!(d.checkpoint, s.checkpoint);
        assert_eq!(d.metadata, s.metadata, "metadata preserved");
        assert_eq!(
            d.parent_config.map(|c| (c.thread_id, c.checkpoint_id)),
            s.parent_config.map(|c| (dst.clone(), c.checkpoint_id)),
            "parent links preserved, re-pointed to the target thread"
        );
        assert_eq!(d.pending_writes, s.pending_writes, "writes preserved");
    }
    let latest = saver.get_tuple(&CheckpointConfig::new(&dst)).await.unwrap().unwrap();
    assert_eq!(latest.pending_writes, vec![("task-1".to_string(), "ch".to_string(), json!("write_val"))]);
    // source unchanged
    let src_after = saver.list(&ListQuery::thread(&src), None, None, None).await.unwrap();
    assert_eq!(src_after, src_before, "source thread is untouched");
    // the copy is independent of the source
    saver.delete_thread(&src).await.unwrap();
    assert_eq!(list_ids(saver, &dst, None).await.len(), 6, "deleting the source does not touch the copy");
    assert_eq!(saver.get_tuple(&CheckpointConfig::new(&dst)).await.unwrap().unwrap().checkpoint, root[3].1, "copied blobs survive the source deletion");
    // idempotent re-copy onto an existing target, self copy and missing source
    saver.copy_thread(&dst, &dst).await.unwrap();
    assert_eq!(list_ids(saver, &dst, None).await.len(), 6);
    let (again, other) = (tid("cp-again"), tid("cp-other"));
    saver.copy_thread(&dst, &again).await.unwrap();
    saver.copy_thread(&dst, &again).await.unwrap();
    assert_eq!(list_ids(saver, &again, None).await.len(), 6, "copying twice does not duplicate");
    assert_eq!(saver.get_tuple(&CheckpointConfig::new(&again)).await.unwrap().unwrap().pending_writes.len(), 1, "writes are insert-or-ignore on re-copy");
    saver.copy_thread(&tid("cp-missing"), &other).await.unwrap();
    assert!(list_ids(saver, &other, None).await.is_empty(), "missing source copies nothing");
}

/// `delete_for_runs`: matches metadata `run_id` in every thread and namespace, removes writes,
/// keeps everything else; empty / unknown input is a no-op.
pub async fn case_delete_for_runs(saver: &dyn CheckpointSaver) {
    let (t1, t2) = (tid("dfr-1"), tid("dfr-2"));
    let (run1, run2, run3) = (tid("run-a"), tid("run-b"), tid("run-c"));
    let a = put_run(saver, &t1, "", None, 0, &run1, BTreeMap::new()).await;
    let b = put_run(saver, &t1, "", Some(&a), 1, &run2, BTreeMap::new()).await;
    let c = put_run(saver, &t1, "", Some(&b), 2, &run3, BTreeMap::new()).await;
    let child = put_run(saver, &t1, "child:1", None, 0, &run1, BTreeMap::new()).await;
    let other = put_run(saver, &t2, "", None, 0, &run1, BTreeMap::new()).await;
    let keep = put_run(saver, &t2, "", Some(&other), 1, &run3, BTreeMap::new()).await;
    saver.put_writes(&a.0, &[("ch".into(), json!("val"))], "t", "").await.unwrap();
    saver.put_writes(&b.0, &[("ch".into(), json!("val"))], "t", "").await.unwrap();
    saver.put_writes(&child.0, &[("ch".into(), json!("val"))], "t", "").await.unwrap();

    saver.delete_for_runs(&[]).await.unwrap();
    saver.delete_for_runs(&[tid("run-unknown")]).await.unwrap();
    assert_eq!(list_ids(saver, &t1, None).await.len(), 4, "empty / unknown run ids are no-ops");

    // single run: removed in every namespace and every thread, writes gone, others kept
    saver.delete_for_runs(std::slice::from_ref(&run1)).await.unwrap();
    assert!(saver.get_tuple(&a.0).await.unwrap().is_none(), "run1 checkpoint removed");
    assert!(saver.get_tuple(&child.0).await.unwrap().is_none(), "run1 removed across namespaces");
    assert!(saver.get_tuple(&other.0).await.unwrap().is_none(), "run1 removed across threads");
    assert!(list_ids(saver, &t1, Some("child:1")).await.is_empty());
    assert_eq!(list_ids(saver, &t1, None).await.len(), 2, "other runs untouched");
    let b_after = saver.get_tuple(&b.0).await.unwrap().expect("run2 survives");
    assert_eq!(b_after.checkpoint, b.1);
    assert_eq!(b_after.pending_writes.len(), 1, "writes of surviving checkpoints are kept");
    assert!(b_after.parent_config.is_none(), "a survivor whose parent was deleted loses its parent link");
    assert_eq!(saver.get_tuple(&keep.0).await.unwrap().unwrap().checkpoint, keep.1);

    // multiple runs at once
    saver.delete_for_runs(&[run2.clone(), run3.clone()]).await.unwrap();
    assert!(list_ids(saver, &t1, None).await.is_empty());
    assert!(list_ids(saver, &t2, None).await.is_empty());
    assert!(saver.get_tuple(&c.0).await.unwrap().is_none());
    assert!(saver.get_tuple(&b.0).await.unwrap().is_none());
}

/// `prune`: `keep_latest` keeps each namespace's newest checkpoint (with its writes), `delete`
/// removes everything; other threads, empty input and unknown threads are unaffected.
pub async fn case_prune(saver: &dyn CheckpointSaver) {
    let (t1, t2, t3) = (tid("prune-1"), tid("prune-2"), tid("prune-3"));
    let c1 = run_chain(saver, &t1, "", 4, "r").await;
    let k1 = run_chain(saver, &t1, "keep:sub", 2, "r").await; // a namespace with no recorded root checkpoint
    let c2 = run_chain(saver, &t2, "", 2, "r").await;
    run_chain(saver, &t3, "", 3, "r").await;
    for c in &c1 {
        saver.put_writes(&c.0, &[("w".into(), json!(c.1.id))], "task", "").await.unwrap();
    }
    let t3_before = list_ids(saver, &t3, None).await;

    saver.prune(&[], PruneStrategy::KeepLatest).await.unwrap();
    saver.prune(&[tid("prune-unknown")], PruneStrategy::KeepLatest).await.unwrap();
    assert_eq!(list_ids(saver, &t1, None).await.len(), 6, "empty / unknown threads are no-ops");

    saver.prune(&[t1.clone(), t2.clone()], PruneStrategy::KeepLatest).await.unwrap();
    assert_eq!(list_ids(saver, &t1, Some("")).await, vec![c1[3].0.checkpoint_id.clone().unwrap()], "only the newest root checkpoint survives");
    assert_eq!(list_ids(saver, &t1, Some("keep:sub")).await, vec![k1[1].0.checkpoint_id.clone().unwrap()], "latest kept per namespace");
    assert_eq!(list_ids(saver, &t2, None).await, vec![c2[1].0.checkpoint_id.clone().unwrap()], "each requested thread keeps its latest");
    let head = saver.get_tuple(&CheckpointConfig::new(&t1)).await.unwrap().unwrap();
    assert_eq!(head.checkpoint, c1[3].1, "the kept checkpoint still loads its channel values");
    assert!(head.parent_config.is_none(), "a kept checkpoint whose parent was pruned has no parent");
    assert_eq!(head.pending_writes, vec![("task".to_string(), "w".to_string(), json!(c1[3].1.id))], "the latest checkpoint's writes are kept, older writes are gone");
    for old in &c1[..3] {
        assert!(saver.get_tuple(&old.0).await.unwrap().is_none());
    }
    // pruning again is idempotent; other threads untouched
    saver.prune(std::slice::from_ref(&t1), PruneStrategy::KeepLatest).await.unwrap();
    assert_eq!(list_ids(saver, &t1, None).await.len(), 2);
    assert_eq!(list_ids(saver, &t3, None).await, t3_before, "unlisted threads are untouched");
    // new checkpoints can still be appended after a prune
    let next = put_run(saver, &t1, "", Some(&c1[3]), 4, "r", BTreeMap::new()).await;
    assert_eq!(saver.get_tuple(&next.0).await.unwrap().unwrap().parent_config.unwrap().checkpoint_id, c1[3].0.checkpoint_id);

    // delete strategy
    saver.prune(&[t1.clone(), t3.clone()], PruneStrategy::Delete).await.unwrap();
    assert!(list_ids(saver, &t1, None).await.is_empty() && list_ids(saver, &t3, None).await.is_empty(), "delete removes every namespace");
    assert_eq!(list_ids(saver, &t2, None).await.len(), 1, "delete leaves unlisted threads alone");
    saver.prune(std::slice::from_ref(&t2), PruneStrategy::Delete).await.unwrap();
    assert!(list_ids(saver, &t2, None).await.is_empty());
}

/// `prune(keep_latest)` drops a subgraph *call* namespace (`node:task`) together with the root
/// checkpoint it started from, keeps one whose root is still the root's latest checkpoint, and keeps
/// a call whose root checkpoint was never saved.
pub async fn case_prune_subgraph_calls(saver: &dyn CheckpointSaver) {
    let t = tid("prune-sub");
    let root = run_chain(saver, &t, "", 3, "r").await;
    let parents = |id: &str| BTreeMap::from([(String::new(), id.to_string())]);
    // call started from root[0] (will be pruned), call started from the latest root, orphan call
    let old_call = put_run(saver, &t, "node:old", None, 0, "r", parents(&root[0].1.id)).await;
    saver.put_writes(&old_call.0, &[("x".into(), json!(1))], "t", "").await.unwrap();
    let live_call = put_run(saver, &t, "node:live", None, 0, "r", parents(&root[2].1.id)).await;
    let orphan_call = put_run(saver, &t, "node:orphan", None, 0, "r", parents("00000000-0000-6000-8000-000000000000")).await;
    saver.prune(std::slice::from_ref(&t), PruneStrategy::KeepLatest).await.unwrap();
    assert!(list_ids(saver, &t, Some("node:old")).await.is_empty(), "a call from a pruned root checkpoint is dropped");
    assert!(saver.get_tuple(&old_call.0).await.unwrap().is_none());
    assert_eq!(list_ids(saver, &t, Some("node:live")).await, vec![live_call.0.checkpoint_id.clone().unwrap()], "a call from the latest root checkpoint is kept");
    assert_eq!(list_ids(saver, &t, Some("node:orphan")).await, vec![orphan_call.0.checkpoint_id.clone().unwrap()], "a call whose root is not saved is kept");
    assert_eq!(list_ids(saver, &t, Some("")).await, vec![root[2].0.checkpoint_id.clone().unwrap()]);
}

/// [`PruneStrategy`] names match the Python strategies.
pub fn case_prune_strategy_names() {
    assert_eq!("keep_latest".parse::<PruneStrategy>().unwrap(), PruneStrategy::KeepLatest);
    assert_eq!("delete".parse::<PruneStrategy>().unwrap(), PruneStrategy::Delete);
    assert!("bogus".parse::<PruneStrategy>().is_err());
    assert_eq!(PruneStrategy::KeepLatest.as_str(), "keep_latest");
    assert_eq!(PruneStrategy::default(), PruneStrategy::KeepLatest);
}

/// [`run_saver_conformance`] plus the cases only SQL backends must satisfy
/// ([`case_invalid_filter_keys`]).
pub async fn run_sql_saver_conformance(saver: &dyn CheckpointSaver) {
    run_saver_conformance(saver).await;
    case_invalid_filter_keys(saver).await;
}

/// Run every backend-independent conformance case against `saver`. Panics on the first violation.
pub async fn run_saver_conformance(saver: &dyn CheckpointSaver) {
    case_put_and_get_roundtrip(saver).await;
    case_get_tuple_lookup(saver).await;
    case_fork_keeps_given_parent(saver).await;
    case_incremental_channels(saver).await;
    case_namespaces(saver).await;
    case_thread_isolation(saver).await;
    case_list_order_before_limit(saver).await;
    case_list_metadata_filter(saver).await;
    case_put_writes(saver).await;
    case_writes_across_namespaces(saver).await;
    case_delete_thread(saver).await;
    case_copy_thread(saver).await;
    case_delete_for_runs(saver).await;
    case_prune(saver).await;
    case_prune_subgraph_calls(saver).await;
    case_prune_strategy_names();
}
