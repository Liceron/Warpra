//! URL building for spec providers: LiteLLM's `ensure_api_route` rule and the Azure AI Foundry
//! URL and header rules. Hand-rolled on purpose; only the pieces these rules need.

use nexura_core::{NexuraError, Result};

/// A URL split into `scheme://authority`, path and query (without `?`).
struct Parts<'a> {
    origin: &'a str,
    host: &'a str,
    path: &'a str,
    query: &'a str,
}

fn split(url: &str) -> Parts<'_> {
    let rest_start = url.find("://").map_or(0, |i| i + 3);
    let rest = &url[rest_start..];
    let auth_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    let after = &rest[auth_end..];
    let (path, query) = match after.find('?') {
        Some(i) => (&after[..i], &after[i + 1..]),
        None => (after, ""),
    };
    let host = authority.rsplit('@').next().unwrap_or(authority).split(':').next().unwrap_or(authority);
    Parts { origin: &url[..rest_start + auth_end], host, path, query }
}

fn with_query(base: String, query: &str) -> String {
    if query.is_empty() {
        base
    } else {
        format!("{base}?{query}")
    }
}

/// LiteLLM's `ensure_api_route`: the route is appended with exactly one slash unless the base
/// path already ends with it. A query string on the base is preserved after the route.
pub(crate) fn ensure_route(base: &str, route: &str) -> String {
    let route = route.trim_start_matches('/');
    let p = split(base);
    let path = p.path.trim_end_matches('/');
    if path.ends_with(&format!("/{route}")) {
        return with_query(format!("{}{}", p.origin, path), p.query);
    }
    with_query(format!("{}{}/{}", p.origin, path, route), p.query)
}

/// True when the base has no path component.
pub(crate) fn has_empty_path(base: &str) -> bool {
    let p = split(base);
    p.path.is_empty() || p.path == "/"
}

fn host_ends(host: &str, suffixes: &[&str]) -> bool {
    let h = host.to_ascii_lowercase();
    suffixes.iter().any(|s| h.ends_with(s))
}

fn segments(path: &str) -> Vec<&str> {
    path.split('/').filter(|s| !s.is_empty()).collect()
}

fn foundry_project_root<'a>(segs: &[&'a str]) -> Vec<&'a str> {
    if segs.len() < 3 {
        return Vec::new();
    }
    for i in 0..segs.len() - 2 {
        if segs[i] == "api" && segs[i + 1] == "projects" {
            let next = segs.get(i + 3).copied();
            if matches!(next, None | Some("openai") | Some("models") | Some("v1")) {
                return segs[..i + 3].to_vec();
            }
        }
    }
    Vec::new()
}

/// Whether Azure AI authenticates this base with the `api-key` header (Azure OpenAI and Foundry
/// hosts outside a Foundry project root) instead of a Bearer token.
pub(crate) fn azure_ai_uses_api_key_header(base: &str) -> bool {
    let p = split(base);
    host_ends(p.host, &[".services.ai.azure.com", ".openai.azure.com"]) && foundry_project_root(&segments(p.path)).is_empty()
}

fn plain_segment(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~')) && s != "." && s != ".."
}

fn query_has_version(q: &str) -> Option<&str> {
    q.split('&').find_map(|kv| kv.strip_prefix("api-version="))
}

fn query_without_version(q: &str) -> String {
    q.split('&').filter(|kv| !kv.starts_with("api-version=") && !kv.is_empty()).collect::<Vec<_>>().join("&")
}

/// Azure AI Foundry chat URL.
///
/// * `*.openai.azure.com` bare base or `/openai` base: `/openai/v1/chat/completions`, or the
///   legacy `/openai/deployments/{model}/chat/completions?api-version=` when a non-v1
///   `api-version` is requested;
/// * Foundry project roots and bases already ending in `/openai/v1`: `.../openai/v1/chat/completions`;
/// * other `*.services.ai.azure.com` bases: `{base}/models/chat/completions`;
/// * anything else: `{base}/chat/completions`.
///
/// `api-version` is appended from `api_version` when the base carries none.
pub(crate) fn azure_ai_chat_url(base: &str, api_version: Option<&str>, model: &str) -> Result<String> {
    let p = split(base);
    let mut query = p.query.to_string();
    if query_has_version(&query).is_none() {
        if let Some(v) = api_version {
            if !query.is_empty() {
                query.push('&');
            }
            query.push_str(&format!("api-version={v}"));
        }
    }
    let requested = query_has_version(&query).map(str::to_string);
    let path = p.path.trim_end_matches('/');
    let resource_base = if path == "/openai" {
        host_ends(p.host, &[".services.ai.azure.com", ".openai.azure.com", ".cognitiveservices.azure.com"])
    } else {
        path.is_empty() && host_ends(p.host, &[".openai.azure.com", ".cognitiveservices.azure.com"])
    };
    if resource_base && requested.as_deref().is_some_and(|v| !matches!(v, "preview" | "latest" | "v1")) {
        if !plain_segment(model) {
            return Err(NexuraError::validation(format!(
                "azure_ai deployment name '{model}' must be one URL path segment of letters, digits, '-', '_', '.' or '~'"
            )));
        }
        return Ok(with_query(format!("{}/openai/deployments/{}/chat/completions", p.origin, model), &query));
    }
    let segs = segments(p.path);
    let project = foundry_project_root(&segs);
    let v1_root: Option<Vec<&str>> = if !project.is_empty() {
        let mut r = project.clone();
        r.extend(["openai", "v1"]);
        Some(r)
    } else {
        let routes: [&[&str]; 3] = [&["chat", "completions"], &["responses"], &["responses", "compact"]];
        let route_free: Vec<&str> = routes
            .iter()
            .find(|r| segs.len() >= r.len() && segs[segs.len() - r.len()..] == ***r)
            .map(|r| segs[..segs.len() - r.len()].to_vec())
            .unwrap_or_else(|| segs.clone());
        if route_free.len() >= 2 && route_free[route_free.len() - 2..] == ["openai", "v1"] {
            Some(route_free)
        } else if resource_base {
            Some(vec!["openai", "v1"])
        } else {
            None
        }
    };
    if let Some(root) = v1_root {
        let path = format!("/{}/chat/completions", root.join("/"));
        let q = if project.is_empty() { query } else { query_without_version(&query) };
        return Ok(with_query(format!("{}{}", p.origin, path), &q));
    }
    let route = if p.host.to_ascii_lowercase().contains("services.ai.azure.com") { "models/chat/completions" } else { "chat/completions" };
    let joined = ensure_route(&format!("{}{}", p.origin, p.path), route);
    Ok(with_query(joined, &query))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ensure_route_appends_once_and_keeps_query() {
        assert_eq!(ensure_route("https://h/v1", "chat/completions"), "https://h/v1/chat/completions");
        assert_eq!(ensure_route("https://h/v1/", "chat/completions"), "https://h/v1/chat/completions");
        assert_eq!(ensure_route("https://h/v1/chat/completions", "chat/completions"), "https://h/v1/chat/completions");
        assert_eq!(ensure_route("https://h/v1?x=1", "embeddings"), "https://h/v1/embeddings?x=1");
        assert_eq!(ensure_route("https://h", "embeddings"), "https://h/embeddings");
    }

    #[test]
    fn azure_ai_url_rules() {
        let u = |b: &str, v: Option<&str>| azure_ai_chat_url(b, v, "dep").unwrap();
        assert_eq!(u("https://r.services.ai.azure.com", None), "https://r.services.ai.azure.com/models/chat/completions");
        assert_eq!(u("https://r.openai.azure.com", None), "https://r.openai.azure.com/openai/v1/chat/completions");
        assert_eq!(
            u("https://r.openai.azure.com", Some("2024-05-01-preview")),
            "https://r.openai.azure.com/openai/deployments/dep/chat/completions?api-version=2024-05-01-preview"
        );
        assert_eq!(u("https://r.openai.azure.com", Some("v1")), "https://r.openai.azure.com/openai/v1/chat/completions?api-version=v1");
        assert_eq!(u("https://x.example.com/serve", None), "https://x.example.com/serve/chat/completions");
        assert_eq!(
            u("https://r.services.ai.azure.com/api/projects/p1", Some("2025-01-01")),
            "https://r.services.ai.azure.com/api/projects/p1/openai/v1/chat/completions"
        );
        assert!(azure_ai_chat_url("https://r.openai.azure.com", Some("2024-05-01"), "a/b").is_err());
    }

    #[test]
    fn azure_ai_header_selection() {
        assert!(azure_ai_uses_api_key_header("https://r.services.ai.azure.com"));
        assert!(azure_ai_uses_api_key_header("https://r.openai.azure.com/openai/v1"));
        assert!(!azure_ai_uses_api_key_header("https://r.services.ai.azure.com/api/projects/p1"));
        assert!(!azure_ai_uses_api_key_header("https://models.example.com"));
    }
}
