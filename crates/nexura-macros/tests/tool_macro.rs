use nexura_core::{NexuraError, Tool, ToolContext, ToolEffect};
use nexura_macros::tool;
use serde_json::json;

/// Look up order delivery status.
///
/// # Arguments
/// * `order_id` - The order identifier.
/// * `verbose` - Include history.
#[tool(effect = "pure")]
async fn lookup_order(order_id: String, verbose: Option<bool>) -> nexura_core::Result<serde_json::Value> {
    Ok(json!({"order_id": order_id, "status": "Out for Delivery", "verbose": verbose.unwrap_or(false)}))
}

/// Refund money.
#[tool(name = "issue_refund", requires_approval)]
async fn refund(amount: f64, tags: Vec<String>, ctx: &ToolContext) -> nexura_core::Result<String> {
    Ok(format!("refunded {amount} {} approved={}", tags.len(), ctx.approval_granted))
}

#[tokio::test]
async fn schema_and_call() {
    let t = lookup_order();
    let spec = t.spec();
    assert_eq!(spec.name, "lookup_order");
    assert_eq!(spec.description, "Look up order delivery status.");
    assert_eq!(spec.parameters["properties"]["order_id"]["type"], "string");
    assert_eq!(spec.parameters["properties"]["order_id"]["description"], "The order identifier.");
    assert_eq!(spec.parameters["required"], json!(["order_id"]));
    assert_eq!(t.effect(), ToolEffect::Pure);
    assert!(!t.side_effecting());
    let out = t.call(json!({"order_id": "ORD-1"}), &ToolContext::default()).await.unwrap();
    assert_eq!(out.value.unwrap()["status"], "Out for Delivery");
}

#[tokio::test]
async fn ctx_and_options() {
    let t = refund();
    assert_eq!(t.name(), "issue_refund");
    assert!(t.requires_approval());
    assert_eq!(t.spec().parameters["properties"]["tags"]["items"]["type"], "string");
    assert!(t.spec().parameters["properties"].get("ctx").is_none());
    let ctx = ToolContext { approval_granted: true, ..Default::default() };
    let out = t.call(json!({"amount": 2.5, "tags": ["a"]}), &ctx).await.unwrap();
    assert_eq!(out.content, "refunded 2.5 1 approved=true");
}

#[tokio::test]
async fn validation_errors() {
    let t = refund();
    let e = t.call(json!({"tags": []}), &ToolContext::default()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ToolValidation { .. }));
    let e = t.call(json!({"amount": "x", "tags": []}), &ToolContext::default()).await.unwrap_err();
    assert!(e.to_string().contains("amount"));
    let e = t.call(json!([1]), &ToolContext::default()).await.unwrap_err();
    assert!(matches!(e, NexuraError::ToolValidation { .. }));
}
