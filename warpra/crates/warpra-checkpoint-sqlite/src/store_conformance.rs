//! Backend-independent [`BaseStore`] contract tests for `batch` and TTL.
//!
//! [`run_store_ttl_conformance`] receives a factory building a fresh, empty store from a
//! [`TTLConfig`] and a [`ManualClock`] (the store must read time from that clock), so expiry is
//! fully deterministic: tests move the clock instead of sleeping. Cases use unique namespaces and
//! panic with a message naming the violated rule.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, TimeZone, Utc};
use warpra::store::Clock;
use warpra::{BaseStore, Item, ListNamespacesOptions, ManualClock, PutTtl, SearchOptions, StoreOp, StoreResult, TTLConfig};
use serde_json::json;

fn t0() -> DateTime<Utc> {
    Utc.with_ymd_and_hms(2030, 1, 1, 0, 0, 0).unwrap()
}

fn ns(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|s| (*s).to_string()).collect()
}

fn uniq(prefix: &str) -> String {
    format!("{prefix}-{}", uuid::Uuid::new_v4().simple())
}

fn secs(n: i64) -> chrono::Duration {
    chrono::Duration::seconds(n)
}

fn keys(items: &[warpra::SearchItem]) -> Vec<String> {
    let mut k: Vec<String> = items.iter().map(|i| i.item.key.clone()).collect();
    k.sort();
    k
}

fn item(r: &StoreResult) -> Option<&Item> {
    match r {
        StoreResult::Item(i) => i.as_ref(),
        other => panic!("expected an Item result, got {other:?}"),
    }
}

/// `batch`: results in order, reads see the pre-batch state, last write per key wins, validation
/// happens before anything is applied, all op kinds work.
pub async fn case_batch<S: BaseStore>(store: &S) {
    let base = uniq("batch");
    let (a, b) = (ns(&[&base, "a"]), ns(&[&base, "b"]));
    assert!(store.batch(vec![]).await.unwrap().is_empty(), "empty batch");

    let res = store
        .batch(vec![
            StoreOp::put(&a, "k1", json!({"v": 1})),
            StoreOp::put(&a, "k2", json!({"v": 2})),
            StoreOp::get(&a, "k1"),
            StoreOp::search(&ns(&[&base]), SearchOptions::default()),
            StoreOp::list_namespaces(ListNamespacesOptions { prefix: Some(ns(&[&base])), ..Default::default() }),
        ])
        .await
        .unwrap();
    assert_eq!(res.len(), 5, "one result per op");
    assert_eq!(res[0], StoreResult::Done);
    assert_eq!(res[1], StoreResult::Done);
    assert!(item(&res[2]).is_none(), "reads in a batch see the state from before the batch's writes");
    assert_eq!(res[3], StoreResult::Items(vec![]));
    assert_eq!(res[4], StoreResult::Namespaces(vec![]));

    let res = store
        .batch(vec![
            StoreOp::get(&a, "k2"),
            StoreOp::get(&a, "missing"),
            StoreOp::search(&ns(&[&base]), SearchOptions::default().filter(json!({"v": {"$gte": 2}}))),
            StoreOp::list_namespaces(ListNamespacesOptions { prefix: Some(ns(&[&base])), ..Default::default() }),
            StoreOp::get(&a, "k1"),
        ])
        .await
        .unwrap();
    assert_eq!(item(&res[0]).unwrap().value, json!({"v": 2}), "results are positional");
    assert!(item(&res[1]).is_none());
    match &res[2] {
        StoreResult::Items(i) => assert_eq!(keys(i), vec!["k2".to_string()]),
        other => panic!("{other:?}"),
    }
    assert_eq!(res[3], StoreResult::Namespaces(vec![a.clone()]));
    assert_eq!(item(&res[4]).unwrap().key, "k1");

    // last write per (namespace, key) wins; put then delete deletes; delete then put puts
    store
        .batch(vec![
            StoreOp::put(&b, "x", json!({"v": "first"})),
            StoreOp::put(&b, "x", json!({"v": "second"})),
            StoreOp::put(&b, "y", json!({"v": 1})),
            StoreOp::delete(&b, "y"),
            StoreOp::delete(&a, "k1"),
            StoreOp::put(&a, "k1", json!({"v": "back"})),
            StoreOp::delete(&a, "k2"),
        ])
        .await
        .unwrap();
    assert_eq!(store.get(&b, "x").await.unwrap().unwrap().value, json!({"v": "second"}), "last put wins");
    assert!(store.get(&b, "y").await.unwrap().is_none(), "put then delete leaves nothing");
    assert_eq!(store.get(&a, "k1").await.unwrap().unwrap().value, json!({"v": "back"}), "delete then put keeps the put");
    assert!(store.get(&a, "k2").await.unwrap().is_none(), "delete op");

    // invalid ops reject the whole batch before any write
    let bad = store.batch(vec![StoreOp::put(&b, "ok", json!({})), StoreOp::put(&ns(&["bad.label"]), "k", json!({}))]).await;
    assert!(bad.is_err(), "invalid namespace rejects the batch");
    assert!(store.get(&b, "ok").await.unwrap().is_none(), "nothing from a rejected batch is applied");
    assert!(store.batch(vec![StoreOp::put(&b, "ok", json!([1]))]).await.is_err(), "non-object values are rejected");
    assert!(store.batch(vec![StoreOp::put_ttl(&b, "ok", json!({}), PutTtl::Minutes(f64::NAN))]).await.is_err(), "invalid ttl is rejected");
    assert!(store.batch(vec![StoreOp::put_ttl(&b, "ok", json!({}), PutTtl::Minutes(-1.0))]).await.is_err(), "negative ttl is rejected");
}

/// Per-item TTL: expiry hides the item from `get` / `search` / `list_namespaces`, `sweep_ttl`
/// deletes it and counts it, items without TTL are unaffected, a put replaces the previous TTL.
pub async fn case_ttl_expiry<S: BaseStore>(store: &S, clock: &ManualClock) {
    assert!(store.supports_ttl(), "TTL-capable store");
    let n = ns(&[&uniq("ttl")]);
    store.put_with_ttl(&n, "short", json!({"v": 1}), None, PutTtl::Minutes(1.0)).await.unwrap();
    store.put_with_ttl(&n, "long", json!({"v": 2}), None, PutTtl::Minutes(10.0)).await.unwrap();
    store.put_with_ttl(&n, "never", json!({"v": 3}), None, PutTtl::Never).await.unwrap();
    store.put(&n, "plain", json!({"v": 4}), None).await.unwrap();
    let no_refresh = |o: SearchOptions| o;

    clock.advance(secs(59));
    assert!(store.get_with_refresh(&n, "short", Some(false)).await.unwrap().is_some(), "alive before the TTL elapses");
    clock.advance(secs(2));
    assert!(store.get_with_refresh(&n, "short", Some(false)).await.unwrap().is_none(), "get hides an expired item");
    let found = store.search_with_refresh(&n, no_refresh(SearchOptions::default()), Some(false)).await.unwrap();
    assert_eq!(keys(&found), vec!["long".to_string(), "never".to_string(), "plain".to_string()], "search hides an expired item");
    assert_eq!(store.sweep_ttl().await.unwrap(), 1, "sweep removes exactly the expired item");
    assert_eq!(store.sweep_ttl().await.unwrap(), 0, "second sweep finds nothing");

    clock.advance(secs(60 * 10));
    assert!(store.get_with_refresh(&n, "long", Some(false)).await.unwrap().is_none());
    assert_eq!(store.get(&n, "never").await.unwrap().unwrap().value, json!({"v": 3}), "no-ttl item never expires");
    assert!(store.get(&n, "plain").await.unwrap().is_some());
    assert_eq!(store.sweep_ttl().await.unwrap(), 1);

    // an expired-but-unswept namespace is not listed
    let lone = ns(&[&uniq("lone")]);
    store.put_with_ttl(&lone, "k", json!({}), None, PutTtl::Minutes(1.0)).await.unwrap();
    let list = |s: Vec<String>| ListNamespacesOptions { prefix: Some(s), ..Default::default() };
    assert_eq!(store.list_namespaces(list(lone.clone())).await.unwrap(), vec![lone.clone()]);
    clock.advance(secs(61));
    assert!(store.list_namespaces(list(lone.clone())).await.unwrap().is_empty(), "namespaces with only expired items are hidden");
    assert_eq!(store.sweep_ttl().await.unwrap(), 1);

    // a new put replaces the TTL (and resets the expiry)
    let r = ns(&[&uniq("replace")]);
    store.put_with_ttl(&r, "k", json!({"v": 1}), None, PutTtl::Minutes(1.0)).await.unwrap();
    clock.advance(secs(30));
    store.put_with_ttl(&r, "k", json!({"v": 2}), None, PutTtl::Never).await.unwrap();
    clock.advance(secs(3600));
    assert_eq!(store.get(&r, "k").await.unwrap().unwrap().value, json!({"v": 2}), "re-put without ttl removes the expiry");
    store.put_with_ttl(&r, "k", json!({"v": 3}), None, PutTtl::Minutes(1.0)).await.unwrap();
    clock.advance(secs(45));
    store.put_with_ttl(&r, "k", json!({"v": 4}), None, PutTtl::Minutes(1.0)).await.unwrap();
    clock.advance(secs(45));
    assert!(store.get_with_refresh(&r, "k", Some(false)).await.unwrap().is_some(), "re-put restarts the timer");
    assert_eq!(store.sweep_ttl().await.unwrap(), 0);
    clock.advance(secs(30));
    assert_eq!(store.sweep_ttl().await.unwrap(), 1);

    // batch puts honour ttl too
    let bt = ns(&[&uniq("bttl")]);
    store.batch(vec![StoreOp::put_ttl(&bt, "k", json!({}), PutTtl::Minutes(1.0)), StoreOp::put(&bt, "p", json!({}))]).await.unwrap();
    clock.advance(secs(61));
    let res = store.batch(vec![StoreOp::get(&bt, "k"), StoreOp::get(&bt, "p")]).await.unwrap();
    assert!(item(&res[0]).is_none(), "batched ttl put expires");
    assert!(item(&res[1]).is_some());
}

/// `default_ttl` applies to puts that do not choose, explicit TTLs override it, `Never` opts out.
pub async fn case_default_ttl<S: BaseStore>(store: &S, clock: &ManualClock) {
    assert_eq!(store.ttl_config().and_then(|c| c.default_ttl), Some(5.0), "config is exposed");
    let n = ns(&[&uniq("dflt")]);
    store.put(&n, "default", json!({}), None).await.unwrap();
    store.put_with_ttl(&n, "short", json!({}), None, PutTtl::Minutes(1.0)).await.unwrap();
    store.put_with_ttl(&n, "never", json!({}), None, PutTtl::Never).await.unwrap();
    clock.advance(secs(90));
    assert!(store.get_with_refresh(&n, "short", Some(false)).await.unwrap().is_none(), "explicit ttl overrides the default");
    assert!(store.get_with_refresh(&n, "default", Some(false)).await.unwrap().is_some());
    clock.advance(secs(300));
    assert!(store.get_with_refresh(&n, "default", Some(false)).await.unwrap().is_none(), "default ttl expired");
    assert!(store.get(&n, "never").await.unwrap().is_some(), "Never opts out of the default");
}

/// `refresh_ttl` on get and search: refresh extends the expiry from "now", `Some(false)` does not,
/// `None` follows `refresh_on_read`; items without TTL are unaffected.
pub async fn case_refresh_ttl<S: BaseStore>(store: &S, clock: &ManualClock, refresh_on_read: bool) {
    let n = ns(&[&uniq("refresh")]);
    // get
    store.put_with_ttl(&n, "g", json!({}), None, PutTtl::Minutes(10.0)).await.unwrap();
    store.put_with_ttl(&n, "g_no", json!({}), None, PutTtl::Minutes(10.0)).await.unwrap();
    clock.advance(secs(6 * 60));
    assert!(store.get_with_refresh(&n, "g", Some(true)).await.unwrap().is_some());
    assert!(store.get_with_refresh(&n, "g_no", Some(false)).await.unwrap().is_some());
    clock.advance(secs(6 * 60));
    assert!(store.get_with_refresh(&n, "g_no", Some(false)).await.unwrap().is_none(), "refresh_ttl=false does not extend");
    assert!(store.get_with_refresh(&n, "g", Some(false)).await.unwrap().is_some(), "refresh_ttl=true extended the expiry to a full TTL from the read");
    clock.advance(secs(5 * 60));
    assert!(store.get_with_refresh(&n, "g", Some(false)).await.unwrap().is_none(), "the refreshed expiry also elapses");

    // search refreshes the returned items only
    let s = ns(&[&uniq("refresh-search")]);
    for k in ["a", "b", "c"] {
        store.put_with_ttl(&s, k, json!({"k": k}), None, PutTtl::Minutes(10.0)).await.unwrap();
    }
    store.put(&s, "forever", json!({"k": "forever"}), None).await.unwrap();
    clock.advance(secs(6 * 60));
    let hits = store.search_with_refresh(&s, SearchOptions::default().filter(json!({"k": {"$ne": "c"}})).limit(100), Some(true)).await.unwrap();
    assert_eq!(keys(&hits).len(), 3);
    store.search_with_refresh(&s, SearchOptions::default().filter(json!({"k": "c"})), Some(false)).await.unwrap();
    clock.advance(secs(6 * 60));
    let alive = store.search_with_refresh(&s, SearchOptions::default(), Some(false)).await.unwrap();
    assert_eq!(keys(&alive), vec!["a".to_string(), "b".to_string(), "forever".to_string()], "search(refresh_ttl=true) refreshed a and b, c expired");

    // the default follows `refresh_on_read`
    let d = ns(&[&uniq("refresh-default")]);
    store.put_with_ttl(&d, "k", json!({}), None, PutTtl::Minutes(10.0)).await.unwrap();
    clock.advance(secs(6 * 60));
    assert!(store.get(&d, "k").await.unwrap().is_some());
    clock.advance(secs(6 * 60));
    let alive = store.get_with_refresh(&d, "k", Some(false)).await.unwrap().is_some();
    assert_eq!(alive, refresh_on_read, "plain get refreshes iff refresh_on_read ({refresh_on_read})");
}

/// With `omit_expired = false` expired items stay visible until a sweep deletes them, and the
/// background sweeper does that on its own.
pub async fn case_keep_expired_until_swept_and_sweeper<S: BaseStore + 'static>(store: Arc<S>, clock: &ManualClock) {
    let n = ns(&[&uniq("sweeper")]);
    store.put_with_ttl(&n, "k", json!({"v": 1}), None, PutTtl::Minutes(1.0)).await.unwrap();
    store.put(&n, "p", json!({"v": 2}), None).await.unwrap();
    clock.advance(secs(120));
    assert!(store.get_with_refresh(&n, "k", Some(false)).await.unwrap().is_some(), "omit_expired=false keeps expired items readable until swept");
    assert_eq!(keys(&store.search_with_refresh(&n, SearchOptions::default(), Some(false)).await.unwrap()).len(), 2);
    let handle = warpra::store::start_ttl_sweeper(&store, Duration::from_millis(20));
    let mut gone = false;
    for _ in 0..200 {
        if store.get_with_refresh(&n, "k", Some(false)).await.unwrap().is_none() {
            gone = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    handle.abort();
    assert!(gone, "the background sweeper deletes expired items");
    assert!(store.get(&n, "p").await.unwrap().is_some(), "the sweeper leaves live items alone");
    assert_eq!(store.sweep_ttl().await.unwrap(), 0, "nothing left to sweep");
}

/// Run every TTL / batch case. `make` builds a fresh empty store reading time from the given clock.
pub async fn run_store_ttl_conformance<S, F, Fut>(make: F)
where
    S: BaseStore + 'static,
    F: Fn(Option<TTLConfig>, ManualClock) -> Fut,
    Fut: Future<Output = S>,
{
    // batch (no TTL config: batch works on every store)
    let clock = ManualClock::new(t0());
    case_batch(&make(None, clock.clone()).await).await;

    // expiry (TTL config without a default)
    let clock = ManualClock::new(t0());
    let store = make(Some(TTLConfig::default()), clock.clone()).await;
    assert_eq!(clock.now(), t0());
    case_ttl_expiry(&store, &clock).await;

    // default ttl
    let clock = ManualClock::new(t0());
    case_default_ttl(&make(Some(TTLConfig::with_default_ttl(5.0)), clock.clone()).await, &clock).await;

    // refresh on read: on / off
    for refresh_on_read in [true, false] {
        let clock = ManualClock::new(t0());
        let cfg = TTLConfig { refresh_on_read, ..TTLConfig::default() };
        case_refresh_ttl(&make(Some(cfg), clock.clone()).await, &clock, refresh_on_read).await;
    }

    // omit_expired = false + background sweeper
    let clock = ManualClock::new(t0());
    let cfg = TTLConfig { omit_expired: false, ..TTLConfig::default() };
    case_keep_expired_until_swept_and_sweeper(Arc::new(make(Some(cfg), clock.clone()).await), &clock).await;
}
