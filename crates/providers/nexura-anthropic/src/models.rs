//! Model-name capability heuristics (port of the Python provider's `supports_*` helpers).

/// Parse `claude-<family>-<major>[-<minor>]` anywhere in `model` (lower-cased).
///
/// A trailing run of three or more digits (a date stamp such as `20250514`) is not a minor
/// version. Returns `(family, major, minor)`.
pub(crate) fn parse_model(model: &str) -> Option<(String, u32, u32)> {
    let lower = model.to_lowercase();
    let mut search_from = 0;
    while let Some(pos) = lower[search_from..].find("claude-") {
        let rest = &lower[search_from + pos + "claude-".len()..];
        search_from += pos + "claude-".len();
        let Some((family, tail)) = rest.split_once('-') else { continue };
        if !matches!(family, "opus" | "sonnet" | "haiku" | "fable" | "mythos") {
            continue;
        }
        let major_digits: String = tail.chars().take_while(char::is_ascii_digit).collect();
        if major_digits.is_empty() {
            continue;
        }
        let Ok(major) = major_digits.parse::<u32>() else { continue };
        let after = &tail[major_digits.len()..];
        let mut minor = 0;
        if let Some(rest_minor) = after.strip_prefix('-') {
            let digits: String = rest_minor.chars().take_while(char::is_ascii_digit).collect();
            if (1..=2).contains(&digits.len()) {
                minor = digits.parse().unwrap_or(0);
            }
        }
        return Some((family.to_string(), major, minor));
    }
    None
}

/// Models that accept `output_config.format` JSON outputs: Opus/Sonnet/Haiku 4.5 and later and
/// every Fable and Mythos model. Unknown names keep the forced-tool path.
pub fn supports_output_format(model: &str) -> bool {
    match parse_model(model) {
        None => false,
        Some((family, major, minor)) => matches!(family.as_str(), "fable" | "mythos") || (major, minor) >= (4, 5),
    }
}

/// Models that accept `output_config.effort`: Opus 4.5+, Sonnet 4.6+, Haiku 5.5+, Fable, Mythos.
pub fn supports_effort(model: &str) -> bool {
    match parse_model(model) {
        None => false,
        Some((family, major, minor)) => {
            let floor = match family.as_str() {
                "opus" => Some((4, 5)),
                "sonnet" => Some((4, 6)),
                "haiku" => Some((5, 5)),
                _ => None,
            };
            floor.is_none_or(|f| (major, minor) >= f)
        }
    }
}

/// False for models that reject `temperature` / `top_p`: Opus 4.7+, Sonnet 5+, Haiku 5+, Fable,
/// Mythos. Older and unknown names keep sending them.
pub fn supports_sampling(model: &str) -> bool {
    match parse_model(model) {
        None => true,
        Some((family, major, minor)) => {
            let floor = match family.as_str() {
                "opus" => Some((4, 7)),
                "sonnet" | "haiku" => Some((5, 0)),
                _ => None,
            };
            floor.is_some_and(|f| (major, minor) < f)
        }
    }
}

/// Models that reject forced tool use (so the forced-tool structured-output path is unusable).
pub(crate) fn rejects_forced_tool(model: &str) -> bool {
    const NO_FORCED_TOOL: [&str; 4] = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-mythos-5-1"];
    let lower = model.to_lowercase();
    NO_FORCED_TOOL.iter().any(|n| lower.contains(n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_versions() {
        assert_eq!(parse_model("claude-sonnet-4-5-20250929"), Some(("sonnet".into(), 4, 5)));
        assert_eq!(parse_model("claude-sonnet-4-20250514"), Some(("sonnet".into(), 4, 0)));
        assert_eq!(parse_model("claude-opus-5"), Some(("opus".into(), 5, 0)));
        assert_eq!(parse_model("claude-3-5-sonnet-20241022"), None);
        assert_eq!(parse_model("us.anthropic.claude-haiku-5-5-v1:0"), Some(("haiku".into(), 5, 5)));
        assert_eq!(parse_model("gpt-4"), None);
    }

    #[test]
    fn capability_floors() {
        assert!(supports_output_format("claude-sonnet-4-5"));
        assert!(!supports_output_format("claude-sonnet-4-20250514"));
        assert!(!supports_output_format("claude-3-5-sonnet-20241022"));
        assert!(supports_output_format("claude-fable-1"));
        assert!(supports_effort("claude-opus-4-5"));
        assert!(!supports_effort("claude-sonnet-4-5"));
        assert!(supports_effort("claude-sonnet-4-6"));
        assert!(!supports_effort("claude-haiku-5"));
        assert!(supports_sampling("claude-sonnet-4-5"));
        assert!(!supports_sampling("claude-sonnet-5-5"));
        assert!(!supports_sampling("claude-opus-4-7"));
        assert!(supports_sampling("claude-opus-4-6"));
        assert!(supports_sampling("some-gateway-model"));
        assert!(rejects_forced_tool("claude-sonnet-5-5"));
    }
}
