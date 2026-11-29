use serde_json::json;

use super::*;
use crate::types::Overwrite;

fn named(mut c: impl Channel, k: &str) -> Box<dyn Channel> {
    c.set_key(k.to_string());
    Box::new(c)
}

#[test]
fn last_value_semantics_and_error_text() {
    let mut c = named(LastValue::new(), "k");
    assert!(!c.is_available());
    assert!(!c.update(&[]).unwrap());
    assert!(c.update(&[json!(1)]).unwrap());
    assert_eq!(c.get(), Some(json!(1)));
    let e = c.update(&[json!(1), json!(2)]).unwrap_err();
    assert_eq!(e.to_string(), "At key 'k': Can receive only one value per step. Use an Annotated key to handle multiple values.");
    // never clears itself
    assert!(!c.update(&[]).unwrap());
    assert_eq!(c.get(), Some(json!(1)));
    let r = c.restore(c.checkpoint());
    assert_eq!(r.get(), Some(json!(1)));
    assert!(c.restore(None).get().is_none());
}

#[test]
fn null_is_not_missing() {
    let mut c = named(LastValue::new(), "k");
    c.update(&[json!(null)]).unwrap();
    assert!(c.is_available());
    assert_eq!(c.checkpoint(), Some(json!(null)));
}

#[test]
fn last_value_after_finish() {
    let mut c = named(LastValueAfterFinish::new(), "k");
    assert!(!c.update(&[]).unwrap());
    assert!(c.update(&[json!(1), json!(2)]).unwrap());
    assert!(!c.is_available());
    assert!(c.finish());
    assert!(!c.finish());
    assert_eq!(c.get(), Some(json!(2)));
    let r = c.restore(c.checkpoint());
    assert_eq!(r.get(), Some(json!(2)));
    assert!(c.consume());
    assert!(!c.is_available());
    assert!(!c.consume());
    assert!(c.checkpoint().is_none());
}

#[test]
fn topic_non_accumulating_is_a_mailbox() {
    let mut c = named(Topic::new(false), "t");
    assert!(c.get().is_none());
    assert!(c.update(&[json!("a"), json!(["b", "c"])]).unwrap());
    assert_eq!(c.get(), Some(json!(["a", "b", "c"])));
    // next step with no writes clears
    assert!(c.update(&[]).unwrap());
    assert!(!c.is_available());
    assert!(!c.update(&[]).unwrap());
}

#[test]
fn topic_accumulate_keeps_values() {
    let mut c = named(Topic::new(true), "t");
    c.update(&[json!(1)]).unwrap();
    assert!(!c.update(&[]).unwrap());
    c.update(&[json!(2)]).unwrap();
    assert_eq!(c.get(), Some(json!([1, 2])));
    let r = c.restore(c.checkpoint());
    assert_eq!(r.get(), Some(json!([1, 2])));
}

fn add() -> BinaryOperatorAggregate {
    BinaryOperatorAggregate::from_fn(|a, b| Ok(json!(a.as_i64().unwrap_or(0) + b.as_i64().unwrap_or(0))))
}

#[test]
fn binop_seeds_from_first_write_and_folds() {
    let mut c = named(add(), "n");
    assert!(!c.is_available());
    assert!(!c.update(&[]).unwrap());
    assert!(c.update(&[json!(1), json!(2), json!(3)]).unwrap());
    assert_eq!(c.get(), Some(json!(6)));
    // with an initial value the first write is reduced
    let mut d = named(add().with_initial(json!(10)), "n");
    assert!(d.is_available());
    d.update(&[json!(1)]).unwrap();
    assert_eq!(d.get(), Some(json!(11)));
    assert_eq!(d.restore(None).get(), Some(json!(10)));
}

#[test]
fn binop_overwrite_rules() {
    let mut c = named(add().with_initial(json!(0)), "n");
    c.update(&[json!(5), Overwrite(json!(100)).to_value(), json!(7)]).unwrap();
    assert_eq!(c.get(), Some(json!(100)), "writes after an overwrite are ignored");
    let e = c.update(&[Overwrite(json!(1)).to_value(), json!({"type": "__overwrite__", "value": 2})]).unwrap_err();
    assert_eq!(e.to_string(), "Can receive only one Overwrite value per super-step.");
}

#[test]
fn ephemeral_clears_and_guards() {
    let mut c = named(EphemeralValue::new(true), "e");
    assert!(!c.update(&[]).unwrap());
    assert!(c.update(&[json!(null)]).unwrap());
    assert!(c.is_available());
    assert!(c.update(&[]).unwrap());
    assert!(!c.is_available());
    let e = c.update(&[json!(1), json!(2)]).unwrap_err();
    assert!(e.to_string().contains("EphemeralValue(guard=True) can receive only one value per step"));
    let mut u = named(EphemeralValue::new(false), "e");
    u.update(&[json!(1), json!(2)]).unwrap();
    assert_eq!(u.get(), Some(json!(2)));
}

#[test]
fn any_value_clears_like_ephemeral() {
    let mut c = named(AnyValue::new(), "a");
    c.update(&[json!(1), json!(1)]).unwrap();
    assert_eq!(c.get(), Some(json!(1)));
    assert!(c.update(&[]).unwrap());
    assert!(!c.update(&[]).unwrap());
}

#[test]
fn untracked_is_never_checkpointed() {
    let mut c = named(UntrackedValue::new(true), "u");
    c.update(&[json!("handle")]).unwrap();
    assert_eq!(c.get(), Some(json!("handle")));
    assert!(c.checkpoint().is_none());
    assert!(c.restore(Some(json!("x"))).get().is_none());
    assert!(c.is_untracked());
    assert_eq!(c.box_clone().get(), Some(json!("handle")));
    let e = c.update(&[json!(1), json!(2)]).unwrap_err();
    assert!(e.to_string().contains("UntrackedValue(guard=True)"));
}

#[test]
fn barrier_fires_when_all_names_seen_then_resets() {
    let mut c = named(NamedBarrierValue::new(["b", "c"]), "join:b+c:d");
    assert!(c.update(&[json!("b")]).unwrap());
    assert!(!c.is_available());
    assert!(!c.update(&[json!("b")]).unwrap());
    let e = c.update(&[json!("z")]).unwrap_err();
    assert!(e.to_string().starts_with("At key 'join:b+c:d': Value z not in"));
    assert!(c.update(&[json!("c")]).unwrap());
    assert!(c.is_available());
    assert_eq!(c.checkpoint(), Some(json!(["b", "c"])));
    assert!(c.restore(c.checkpoint()).is_available());
    assert!(c.consume());
    assert!(!c.is_available());
    assert!(!c.consume());
}

#[test]
fn barrier_after_finish_needs_finish() {
    let mut c = named(NamedBarrierValue::after_finish(["a", "b"]), "j");
    c.update(&[json!("a"), json!("b")]).unwrap();
    assert!(!c.is_available());
    assert!(c.finish());
    assert!(c.is_available());
    let r = c.restore(c.checkpoint());
    assert!(r.is_available());
    assert!(c.consume());
    assert!(!c.is_available());
}
