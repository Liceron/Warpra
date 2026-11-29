//! Best-effort parsing of a JSON document that is still being streamed (`partial_output`).

use serde_json::Value;

/// Parse the longest valid prefix of `text` (markdown fence skipped) by closing open strings,
/// arrays and objects. Returns `None` when nothing usable has arrived yet.
pub fn parse_partial(text: &str) -> Option<Value> {
    let mut s = text.trim_start();
    if let Some(rest) = s.strip_prefix("```") {
        s = rest.strip_prefix("json").unwrap_or(rest).trim_start();
    }
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return Some(v);
    }
    // Candidate cut points: end of input and every ',' '{' '[' outside strings, with the
    // bracket stack at that point.
    let mut stack: Vec<char> = Vec::new();
    let mut in_str = false;
    let mut esc = false;
    let mut cuts: Vec<(usize, Vec<char>, bool)> = Vec::new();
    for (i, c) in s.char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => in_str = true,
            '{' | '[' => {
                stack.push(c);
                cuts.push((i + 1, stack.clone(), false));
            }
            '}' | ']' => {
                stack.pop();
            }
            ',' => cuts.push((i, stack.clone(), false)),
            _ => {}
        }
    }
    cuts.push((s.len(), stack, in_str));
    for (end, stack, open_string) in cuts.into_iter().rev() {
        let mut cand = s[..end].to_string();
        if open_string {
            if esc_trailing(&cand) {
                cand.pop();
            }
            cand.push('"');
        }
        for b in stack.iter().rev() {
            cand.push(if *b == '{' { '}' } else { ']' });
        }
        if let Ok(v) = serde_json::from_str::<Value>(&cand) {
            return Some(v);
        }
    }
    None
}

fn esc_trailing(s: &str) -> bool {
    s.chars().rev().take_while(|c| *c == '\\').count() % 2 == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn grows_as_json_arrives() {
        assert_eq!(parse_partial(""), None);
        assert_eq!(parse_partial("{"), Some(json!({})));
        assert_eq!(parse_partial(r#"{"a": 1, "b": "he"#), Some(json!({"a": 1, "b": "he"})));
        assert_eq!(parse_partial(r#"{"a": 1, "b"#), Some(json!({"a": 1})));
        assert_eq!(parse_partial(r#"{"a": [1, 2"#), Some(json!({"a": [1, 2]})));
        assert_eq!(parse_partial("```json\n{\"a\": tr"), Some(json!({})));
        assert_eq!(parse_partial(r#"{"a":"x\"#), Some(json!({"a": "x"})));
        assert_eq!(parse_partial(r#"{"a": 1}"#), Some(json!({"a": 1})));
    }
}
