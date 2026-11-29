//! The request pipeline applied when a [`ProviderSpec`] is attached to a config
//! (spec section 2.2): supported-parameter and accepted-value gates, parameter renames,
//! temperature constraints and message transforms.

use std::collections::BTreeSet;

use nexura_core::{NexuraError, Result};
use serde_json::{json, Map, Value};

use crate::spec::{BaseClass, ProviderSpec, EXEMPT_PARAMS};

const STRENGTH_ORDER: &[&str] = &["minimal", "low", "medium", "high", "xhigh", "max"];

fn rank(effort: &str) -> Option<usize> {
    STRENGTH_ORDER.iter().position(|e| *e == effort)
}

/// Round `requested` up to the weakest declared level at least as strong (else the strongest
/// declared). Levels outside the strength order, and `requested` values outside it, pass through.
pub(crate) fn nearest_declared_effort(requested: &str, declared: &[String]) -> String {
    let mut ranked: Vec<(usize, &String)> = declared.iter().filter_map(|d| rank(d).map(|r| (r, d))).collect();
    ranked.sort_by_key(|(r, _)| *r);
    let Some(want) = rank(requested) else { return requested.to_string() };
    if ranked.is_empty() || ranked.iter().any(|(_, d)| d.as_str() == requested) {
        return requested.to_string();
    }
    ranked.iter().find(|(r, _)| *r >= want).or(ranked.last()).map(|(_, d)| (*d).clone()).unwrap_or_else(|| requested.to_string())
}

/// JSON equality that treats numbers by value (`0` equals `0.0`), as Python does.
fn same_value(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

fn describe_value(v: &Value) -> String {
    v.to_string()
}

/// Run the parameter pipeline over the OpenAI-style `params` of one request.
///
/// Steps: reasoning-level rounding, gate (unsupported parameters and values outside
/// `accepted_values` raise [`NexuraError::Validation`] unless `drop_params`), rename through
/// `param_mappings` / the `openai_like` base class, temperature constraints, and removal of
/// `json_object` response formats where the provider rejects them.
pub(crate) fn apply_params(
    spec: &ProviderSpec,
    model: &str,
    mut params: Map<String, Value>,
    drop_params: bool,
    reasoning_levels: &[String],
) -> Result<Map<String, Value>> {
    let flags = spec.special_handling_for(model);

    if flags.round_reasoning_effort_to_declared_levels && !reasoning_levels.is_empty() {
        if let Some(Value::String(req)) = params.get("reasoning_effort").cloned() {
            let accepted = nearest_declared_effort(&req, reasoning_levels);
            if drop_params && !reasoning_levels.contains(&accepted) {
                params.remove("reasoning_effort");
            } else {
                params.insert("reasoning_effort".into(), json!(accepted));
            }
        }
    }

    let supported: BTreeSet<String> = spec.supported_params(model);
    let accepted_values = spec.accepted_values_for(model);
    let mut bad_params: Vec<String> = Vec::new();
    let mut bad_values: Vec<String> = Vec::new();
    let mut bad_value_names: Vec<String> = Vec::new();
    let mut silently_dropped: Vec<String> = Vec::new();
    for (name, value) in &params {
        if let Some(allowed) = accepted_values.get(name.as_str()) {
            if !allowed.iter().any(|a| same_value(a, value)) {
                let list = allowed.iter().map(describe_value).collect::<Vec<_>>().join(" or ");
                bad_values.push(format!("{name}={} (accepted: {list})", describe_value(value)));
                bad_value_names.push(name.clone());
                continue;
            }
        }
        if supported.contains(name) {
            continue;
        }
        let is_one_n = name == "n" && value.as_u64() == Some(1);
        if EXEMPT_PARAMS.contains(&name.as_str()) || is_one_n {
            silently_dropped.push(name.clone());
        } else {
            bad_params.push(name.clone());
        }
    }
    if (!bad_params.is_empty() || !bad_values.is_empty()) && !drop_params {
        let mut parts = Vec::new();
        if !bad_params.is_empty() {
            parts.push(format!("parameters [{}]", bad_params.join(", ")));
        }
        if !bad_values.is_empty() {
            parts.push(format!("values [{}]", bad_values.join(", ")));
        }
        return Err(NexuraError::validation(format!(
            "`{}` does not support {} for model={model}. To drop them instead of failing, enable drop_params (OpenAIConfig::with_drop_params(true)).",
            spec.slug,
            parts.join(" and ")
        )));
    }
    let removed: BTreeSet<&String> = bad_params.iter().chain(silently_dropped.iter()).collect();
    params.retain(|k, _| !removed.contains(k) && !bad_value_names.contains(k));

    let mut out = Map::new();
    for (name, value) in params {
        let target = match spec.param_mappings.get(&name) {
            Some(t) => t.clone(),
            None if spec.base_class == BaseClass::OpenaiLike && name == "max_completion_tokens" => "max_tokens".to_string(),
            None => name,
        };
        out.insert(target, value);
    }

    if let Some(t) = out.get("temperature").and_then(Value::as_f64) {
        let c = &spec.constraints;
        let mut temp = t;
        if let Some(max) = c.temperature_max {
            temp = temp.min(max);
        }
        if let Some(min) = c.temperature_min {
            temp = temp.max(min);
        }
        if let Some(min_n) = c.temperature_min_with_n_gt_1 {
            let n = out.get("n").and_then(Value::as_u64).unwrap_or(1);
            if n > 1 && temp < min_n {
                temp = min_n;
            }
        }
        if (temp - t).abs() > f64::EPSILON {
            out.insert("temperature".into(), json!(temp));
        }
    }

    if drop_params && flags.rejects_json_object_response_format {
        let is_json_object = out.get("response_format").and_then(|f| f.get("type")).and_then(Value::as_str) == Some("json_object");
        if is_json_object {
            out.remove("response_format");
        }
    }
    Ok(out)
}

fn text_of(part: &Value) -> Option<&str> {
    match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
        (Some("text"), Some(t)) => Some(t),
        _ => None,
    }
}

/// Apply the message transforms of `special_handling` to chat messages already in wire form.
///
/// * `convert_content_list_to_string`: a content list becomes the concatenation (no separator)
///   of its text parts; non-text parts are lost. A list without any text is left unchanged.
/// * `convert_text_content_list_to_string`: a list made only of text parts is joined with `\n`;
///   a list with any other part is left unchanged.
/// * `convert_text_content_list_to_string_no_separator`: the same, joined with nothing.
pub(crate) fn transform_messages(spec: &ProviderSpec, model: &str, messages: &mut [Value]) {
    let flags = spec.special_handling_for(model);
    for m in messages.iter_mut() {
        let Some(parts) = m.get("content").and_then(Value::as_array) else { continue };
        let joined = if flags.convert_content_list_to_string {
            let s: String = parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect();
            (!s.is_empty()).then_some(s)
        } else if flags.convert_text_content_list_to_string || flags.convert_text_content_list_to_string_no_separator {
            let texts: Option<Vec<&str>> = parts.iter().map(text_of).collect();
            texts.filter(|t| !t.is_empty()).map(|t| t.join(if flags.convert_text_content_list_to_string { "\n" } else { "" }))
        } else {
            None
        };
        if let (Some(s), Some(obj)) = (joined, m.as_object_mut()) {
            obj.insert("content".into(), Value::String(s));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_rounds_up_to_declared() {
        let d: Vec<String> = ["low", "high"].iter().map(|s| s.to_string()).collect();
        assert_eq!(nearest_declared_effort("medium", &d), "high");
        assert_eq!(nearest_declared_effort("minimal", &d), "low");
        assert_eq!(nearest_declared_effort("max", &d), "high");
        assert_eq!(nearest_declared_effort("low", &d), "low");
        assert_eq!(nearest_declared_effort("none", &d), "none");
        assert_eq!(nearest_declared_effort("weird", &d), "weird");
    }

    #[test]
    fn numbers_compare_by_value() {
        assert!(same_value(&json!(0), &json!(0.0)));
        assert!(!same_value(&json!(1), &json!(0.5)));
        assert!(same_value(&json!("auto"), &json!("auto")));
    }
}
