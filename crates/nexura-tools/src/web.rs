//! Web tools: a policy-checked fetch tool and a search tool behind [`SearchProvider`].
//!
//! `web_fetch` is GET only. Every hop (the first URL and every redirect) is validated with
//! [`DestinationPolicy`] and the optional domain allow-list; redirects can be disabled
//! (`max_redirects = 0`); size and time are bounded; HTML is reduced to visible text. All I/O
//! goes through an [`HttpTransport`] (use [`PinnedTransport`](crate::netpolicy::PinnedTransport)
//! in production so the connection is pinned to the validated addresses).

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use nexura_core::http::{safe_error_snippet, DynTransport, HttpRequest};
use nexura_core::{NexuraError, Tool, ToolContext, ToolEffect, ToolOutput, ToolSpec};
use serde_json::{json, Value};
use url::Url;

use crate::error::{Result, ToolsError};
use crate::netpolicy::{DestinationPolicy, PinnedTransport, Resolver, SystemResolver};

const DEFAULT_TYPES: &[&str] = &["text/html", "application/xhtml+xml", "text/plain", "text/markdown", "text/x-markdown", "application/json"];
const SKIP_TAGS: &[&str] = &["script", "style", "noscript", "template", "svg"];
const BLOCK_TAGS: &[&str] = &[
    "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header", "footer", "nav", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "hr",
];

/// Configuration of [`WebFetchTool`].
#[derive(Clone)]
pub struct WebFetchConfig {
    /// Destination policy (default: public addresses only).
    pub policy: DestinationPolicy,
    /// Maximum body bytes read; more is cut and `truncated` is reported.
    pub max_bytes: usize,
    /// Overall time limit of one fetch (all redirect hops included).
    pub timeout: Duration,
    /// Redirects followed (each hop re-validated); `0` disables redirects.
    pub max_redirects: usize,
    /// Accepted response content types (lower case, without parameters).
    pub allowed_content_types: Vec<String>,
    /// When non-empty only these domains and their subdomains may be fetched.
    pub allowed_domains: Vec<String>,
    /// Tool name.
    pub name: String,
    /// Resolver used for the policy check.
    pub resolver: Arc<dyn Resolver>,
    /// Transport; `None` builds a [`PinnedTransport`] from `policy` and `resolver`.
    pub transport: Option<DynTransport>,
}

impl Default for WebFetchConfig {
    fn default() -> Self {
        Self {
            policy: DestinationPolicy::default(),
            max_bytes: 200_000,
            timeout: Duration::from_secs(15),
            max_redirects: 5,
            allowed_content_types: DEFAULT_TYPES.iter().map(|s| s.to_string()).collect(),
            allowed_domains: Vec::new(),
            name: "web_fetch".into(),
            resolver: Arc::new(SystemResolver),
            transport: None,
        }
    }
}

/// Read-only tool `web_fetch(url)`.
pub struct WebFetchTool {
    cfg: WebFetchConfig,
    transport: DynTransport,
    domains: Vec<String>,
}

fn refused(msg: impl Into<String>) -> Value {
    json!({"error": "refused", "message": msg.into()})
}

impl WebFetchTool {
    /// Validate the configuration and build the tool.
    pub fn new(cfg: WebFetchConfig) -> Result<Self> {
        if cfg.max_bytes < 1 || cfg.timeout.is_zero() {
            return Err(ToolsError::Invalid("max_bytes and timeout must be positive".into()));
        }
        let domains: Vec<String> = cfg.allowed_domains.iter().map(|d| d.trim().trim_matches('.').to_ascii_lowercase()).collect();
        if domains.iter().any(String::is_empty) {
            return Err(ToolsError::Invalid("allowed_domains entries must be non-empty domain names".into()));
        }
        if cfg.name.is_empty() {
            return Err(ToolsError::Invalid("tool name must not be empty".into()));
        }
        let transport = cfg.transport.clone().unwrap_or_else(|| Arc::new(PinnedTransport::new(cfg.policy.clone(), cfg.resolver.clone())));
        let mut cfg = cfg;
        cfg.allowed_content_types = cfg.allowed_content_types.iter().map(|t| t.to_ascii_lowercase()).collect();
        Ok(Self { cfg, transport, domains })
    }

    fn in_domains(&self, host: &str) -> bool {
        let h = host.trim_end_matches('.').to_ascii_lowercase();
        self.domains.is_empty() || self.domains.iter().any(|d| h == *d || h.ends_with(&format!(".{d}")))
    }

    async fn check_hop(&self, url: &str) -> std::result::Result<Url, Value> {
        // Domain list first: an off-list host is never even resolved.
        if let Some(host) = Url::parse(url).ok().and_then(|u| u.host_str().map(str::to_string)) {
            if !self.in_domains(&host) {
                return Err(refused("This site is not on the tool's list of allowed domains."));
            }
        }
        let parsed = self.cfg.policy.check_url(url, self.cfg.resolver.as_ref()).await.map_err(|e| match e {
            ToolsError::Denied(m) => refused(format!("Blocked by policy: {m}")),
            other => refused(other.to_string()),
        })?;
        Ok(parsed)
    }

    async fn fetch(&self, url: &str) -> std::result::Result<Value, Value> {
        let accept = self.cfg.allowed_content_types.join(", ");
        let mut current = url.to_string();
        for _ in 0..=self.cfg.max_redirects {
            let parsed = self.check_hop(&current).await?;
            let req = HttpRequest::get(parsed.as_str())
                .header("User-Agent", "nexura-tools-web-fetch")
                .header("Accept", accept.clone())
                .timeout(Some(self.cfg.timeout));
            let resp = self.transport.send(req).await.map_err(|e| {
                let m = e.to_string();
                if m.contains("nexura-ssrf-blocked") {
                    refused("Blocked by policy: the destination resolves to a refused address.")
                } else {
                    json!({"error": "request_failed", "message": format!("Request failed: {}", safe_error_snippet(&m, &[]))})
                }
            })?;
            if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                let Some(loc) = resp.header("location").map(str::to_string) else {
                    return Err(refused("The server sent a redirect with no target."));
                };
                if self.cfg.max_redirects == 0 {
                    return Err(refused("The server answered with a redirect, which this tool does not follow."));
                }
                current = parsed.join(&loc).map_err(|_| refused("The redirect target is not a valid URL."))?.to_string();
                continue;
            }
            if !(200..300).contains(&resp.status) {
                return Err(refused(format!("The server answered HTTP {}.", resp.status)));
            }
            let header = resp.header("content-type").unwrap_or("").to_string();
            let ctype = header.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
            if !self.cfg.allowed_content_types.contains(&ctype) {
                return Err(refused(format!(
                    "Content type '{}' is not supported. Allowed: {}.",
                    if ctype.is_empty() { "unknown" } else { &ctype },
                    self.cfg.allowed_content_types.join(", ")
                )));
            }
            let mut buf: Vec<u8> = Vec::new();
            let mut truncated = false;
            let mut body = resp.body;
            while let Some(chunk) = body.next().await {
                let chunk = chunk.map_err(|e| json!({"error": "request_failed", "message": format!("Request failed: {}", safe_error_snippet(&e.to_string(), &[]))}))?;
                let room = self.cfg.max_bytes - buf.len();
                if chunk.len() > room {
                    buf.extend_from_slice(&chunk[..room]);
                    truncated = true;
                    break;
                }
                buf.extend_from_slice(&chunk);
            }
            let mut text = decode(&buf, &header);
            if ctype.contains("html") {
                text = html_to_text(&text);
            }
            return Ok(json!({"url": current, "status": resp.status, "content_type": ctype, "truncated": truncated, "text": text}));
        }
        Err(refused("Too many redirects."))
    }
}

fn decode(data: &[u8], header: &str) -> String {
    let mut charset = "utf-8".to_string();
    for piece in header.split(';').skip(1) {
        if let Some((k, v)) = piece.split_once('=') {
            if k.trim().eq_ignore_ascii_case("charset") && !v.trim().is_empty() {
                charset = v.trim().trim_matches(['"', '\'']).to_ascii_lowercase();
            }
        }
    }
    match charset.as_str() {
        // windows-1252 differs from latin-1 only in 0x80..0x9f; treated as latin-1 here.
        "iso-8859-1" | "latin1" | "latin-1" | "windows-1252" | "cp1252" | "us-ascii" | "ascii" => data.iter().map(|&b| b as char).collect(),
        _ => String::from_utf8_lossy(data).into_owned(),
    }
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let end = rest.char_indices().take(12).find(|(_, c)| *c == ';').map(|(j, _)| j);
        let decoded = end.and_then(|j| {
            let name = &rest[1..j];
            let ch = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some('\u{a0}'),
                n if n.starts_with("#x") || n.starts_with("#X") => u32::from_str_radix(&n[2..], 16).ok().and_then(char::from_u32),
                n if n.starts_with('#') => n[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            ch.map(|c| (c, j))
        });
        match decoded {
            Some((c, j)) => {
                out.push(c);
                rest = &rest[j + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// Reduce HTML to visible text: skips `script, style, noscript, template, svg` and comments;
/// block tags start a new line; whitespace is collapsed per line.
pub fn html_to_text(html: &str) -> String {
    let b = html.as_bytes();
    let mut i = 0;
    let mut text = String::new();
    let mut skip = 0usize;
    let mut raw_until: Option<String> = None;
    while i < b.len() {
        if let Some(close) = raw_until.clone() {
            // inside <script>/<style>: everything up to the matching close tag is raw text
            let lower = html[i..].to_ascii_lowercase();
            match lower.find(&close) {
                Some(p) => {
                    i += p;
                    raw_until = None;
                }
                None => break,
            }
            continue;
        }
        if b[i] != b'<' {
            let next = html[i..].find('<').map_or(b.len(), |p| i + p);
            if skip == 0 {
                text.push_str(&decode_entities(&html[i..next]));
            }
            i = next;
            continue;
        }
        if html[i..].starts_with("<!--") {
            i = html[i + 4..].find("-->").map_or(b.len(), |p| i + 4 + p + 3);
            continue;
        }
        let Some(end) = html[i..].find('>').map(|p| i + p) else {
            // a lone '<' that never closes is plain text
            if skip == 0 {
                text.push_str(&decode_entities(&html[i..]));
            }
            break;
        };
        let inner = &html[i + 1..end];
        let closing = inner.starts_with('/');
        let body = inner.trim_start_matches('/');
        let name: String = body.chars().take_while(|c| c.is_ascii_alphanumeric()).collect::<String>().to_ascii_lowercase();
        let self_closing = inner.ends_with('/');
        i = end + 1;
        if name.is_empty() {
            // "<3", "<!doctype ...>", "<?xml ?>": declarations vanish, stray '<' stays text
            if (inner.starts_with('!') || inner.starts_with('?')) && skip == 0 {
                continue;
            }
            if skip == 0 && !inner.starts_with('!') && !inner.starts_with('?') {
                text.push('<');
                text.push_str(&decode_entities(inner));
                text.push('>');
            }
            continue;
        }
        if SKIP_TAGS.contains(&name.as_str()) {
            if closing {
                skip = skip.saturating_sub(1);
            } else if !self_closing {
                skip += 1;
                if name == "script" || name == "style" {
                    raw_until = Some(format!("</{name}"));
                }
            }
        } else if BLOCK_TAGS.contains(&name.as_str()) {
            text.push('\0');
        }
    }
    text.split('\0').map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n")
}

#[async_trait]
impl Tool for WebFetchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            self.cfg.name.clone(),
            "Fetch a public http(s) web page with GET and return its readable text. Private, local and metadata addresses are refused. Large pages are truncated.",
            json!({"type":"object","properties":{"url":{"type":"string","description":"The http(s) URL to fetch."}},"required":["url"]}),
        )
    }
    fn effect(&self) -> ToolEffect {
        ToolEffect::Idempotent
    }
    fn tags(&self) -> Vec<String> {
        vec!["origin:builtin:web".into()]
    }
    async fn call(&self, arguments: Value, _ctx: &ToolContext) -> nexura_core::Result<ToolOutput> {
        let Some(url) = arguments.get("url").and_then(Value::as_str) else {
            return Err(NexuraError::ToolValidation { tool: self.cfg.name.clone(), message: "'url' must be a string".into() });
        };
        let result = match tokio::time::timeout(self.cfg.timeout, self.fetch(url)).await {
            Ok(r) => r,
            Err(_) => Err(json!({"error": "timeout", "message": format!("The request timed out after {}s.", self.cfg.timeout.as_secs_f64())})),
        };
        Ok(match result {
            Ok(v) => ToolOutput::json(v),
            Err(v) => {
                let mut o = ToolOutput::json(v);
                o.is_error = true;
                o
            }
        })
    }
}

/// One search hit.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SearchResult {
    /// Page title.
    pub title: String,
    /// Result URL (only http/https URLs reach the model).
    pub url: String,
    /// Short text snippet.
    pub snippet: String,
}

/// A web search backend. Implementations talk to their vendor through an
/// [`HttpTransport`](nexura_core::http::HttpTransport) and must not put credentials into errors.
#[async_trait]
pub trait SearchProvider: Send + Sync {
    /// Provider label for diagnostics.
    fn name(&self) -> &str;
    /// Run a query and return at most `max_results` hits.
    async fn search(&self, query: &str, max_results: usize) -> nexura_core::Result<Vec<SearchResult>>;
}

/// Offline provider over a fixed list; matches when every query word occurs in title or snippet.
pub struct StaticSearchProvider {
    items: Vec<SearchResult>,
}

impl StaticSearchProvider {
    /// Provider returning matches from `items`.
    pub fn new(items: Vec<SearchResult>) -> Self {
        Self { items }
    }
}

#[async_trait]
impl SearchProvider for StaticSearchProvider {
    fn name(&self) -> &str {
        "static"
    }
    async fn search(&self, query: &str, max_results: usize) -> nexura_core::Result<Vec<SearchResult>> {
        let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
        Ok(self
            .items
            .iter()
            .filter(|r| {
                let hay = format!("{} {}", r.title, r.snippet).to_lowercase();
                words.iter().all(|w| hay.contains(w))
            })
            .take(max_results)
            .cloned()
            .collect())
    }
}

/// Configuration of [`WebSearchTool`].
#[derive(Debug, Clone)]
pub struct WebSearchConfig {
    /// Tool name.
    pub name: String,
    /// Default number of results.
    pub default_results: usize,
    /// Upper bound the model cannot exceed.
    pub max_results: usize,
    /// Longest accepted query in characters.
    pub max_query_chars: usize,
    /// Snippets are cut to this many characters.
    pub max_snippet_chars: usize,
}

impl Default for WebSearchConfig {
    fn default() -> Self {
        Self { name: "web_search".into(), default_results: 5, max_results: 20, max_query_chars: 500, max_snippet_chars: 500 }
    }
}

/// Read-only tool `web_search(query, max_results?)` over a [`SearchProvider`].
pub struct WebSearchTool {
    provider: Arc<dyn SearchProvider>,
    cfg: WebSearchConfig,
}

impl WebSearchTool {
    /// Build the tool.
    pub fn new(provider: Arc<dyn SearchProvider>, cfg: WebSearchConfig) -> Result<Self> {
        if cfg.name.is_empty() || cfg.max_results == 0 || cfg.default_results == 0 || cfg.max_query_chars == 0 {
            return Err(ToolsError::Invalid("invalid web search configuration".into()));
        }
        Ok(Self { provider, cfg })
    }
}

#[async_trait]
impl Tool for WebSearchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            self.cfg.name.clone(),
            "Search the web and return titles, URLs and snippets. Use web_fetch to read a result.",
            json!({"type":"object","properties":{
                "query":{"type":"string","description":"Search query."},
                "max_results":{"type":"integer","minimum":1,"maximum":self.cfg.max_results,"description":"Number of results (default 5)."}
            },"required":["query"]}),
        )
    }
    fn effect(&self) -> ToolEffect {
        ToolEffect::Idempotent
    }
    fn tags(&self) -> Vec<String> {
        vec!["origin:builtin:web_search".into(), format!("search_provider:{}", self.provider.name())]
    }
    async fn call(&self, arguments: Value, _ctx: &ToolContext) -> nexura_core::Result<ToolOutput> {
        let query = arguments.get("query").and_then(Value::as_str).map(str::trim).unwrap_or_default();
        if query.is_empty() || query.chars().count() > self.cfg.max_query_chars {
            return Ok(ToolOutput::error(format!("query must be 1-{} characters", self.cfg.max_query_chars)));
        }
        let n = arguments.get("max_results").and_then(Value::as_u64).map_or(self.cfg.default_results, |n| n as usize).clamp(1, self.cfg.max_results);
        match self.provider.search(query, n).await {
            Ok(hits) => {
                let results: Vec<Value> = hits
                    .into_iter()
                    .filter(|h| Url::parse(&h.url).is_ok_and(|u| matches!(u.scheme(), "http" | "https")))
                    .take(n)
                    .map(|h| json!({"title": h.title, "url": h.url, "snippet": h.snippet.chars().take(self.cfg.max_snippet_chars).collect::<String>()}))
                    .collect();
                Ok(ToolOutput::json(json!({"query": query, "results": results})))
            }
            Err(e) => Ok(ToolOutput::error(format!("The search provider failed: {}", safe_error_snippet(&e.to_string(), &[])))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::netpolicy::StaticResolver;
    use nexura_core::http::{Method, MockResponse, MockTransport};

    fn tool_with(mock: &MockTransport, f: impl FnOnce(&mut WebFetchConfig)) -> WebFetchTool {
        let mut cfg = WebFetchConfig {
            resolver: Arc::new(
                StaticResolver::new()
                    .with("example.com", &["93.184.216.34"])
                    .with("docs.example.com", &["93.184.216.35"])
                    .with("other.org", &["93.184.216.36"])
                    .with("evil.test", &["10.0.0.9"])
                    .with("localhost", &["127.0.0.1"])
                    .with("meta.test", &["169.254.169.254"]),
            ),
            transport: Some(mock.clone().arc()),
            ..Default::default()
        };
        f(&mut cfg);
        WebFetchTool::new(cfg).unwrap()
    }

    async fn run(t: &WebFetchTool, url: &str) -> ToolOutput {
        t.call(json!({"url": url}), &ToolContext::default()).await.unwrap()
    }

    fn html(body: &str) -> MockResponse {
        MockResponse::text(200, body).with_header("content-type", "text/html; charset=utf-8")
    }

    #[tokio::test]
    async fn fetches_html_as_text_with_exact_request() {
        let mock = MockTransport::new();
        mock.push(html("<html><head><title>T</title><style>p{}</style></head><body><h1>Hello &amp; welcome</h1><script>var a='<b>';</script><p>one   two</p><!-- c --><p>x &#65; &lt;3</p></body></html>"));
        let t = tool_with(&mock, |_| {});
        let out = run(&t, "https://example.com/a?q=1").await;
        assert!(!out.is_error, "{}", out.content);
        let v = out.value.unwrap();
        assert_eq!(v["status"], 200);
        assert_eq!(v["content_type"], "text/html");
        assert_eq!(v["truncated"], false);
        assert_eq!(v["text"], "T\nHello & welcome\none two\nx A <3");
        let req = mock.last_request().unwrap();
        assert_eq!(req.method, Method::Get);
        assert_eq!(req.url, "https://example.com/a?q=1");
        assert_eq!(req.header_value("user-agent"), Some("nexura-tools-web-fetch"));
        assert!(req.header_value("accept").unwrap().contains("text/html"));
        assert!(req.body.is_none());
    }

    #[tokio::test]
    async fn ssrf_targets_never_reach_the_transport() {
        let mock = MockTransport::new();
        let t = tool_with(&mock, |_| {});
        for u in [
            "http://127.0.0.1/",
            "http://localhost/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::ffff:169.254.169.254]/",
            "http://2852039166/",
            "http://evil.test/",
            "http://meta.test/",
            "file:///etc/passwd",
            "https://user:pass@example.com/",
            "http://[fd00:ec2::254]/",
        ] {
            let out = run(&t, u).await;
            assert!(out.is_error, "{u}");
            assert_eq!(out.value.as_ref().unwrap()["error"], "refused", "{u}");
        }
        assert!(mock.requests().is_empty());
    }

    #[tokio::test]
    async fn redirects_are_validated_per_hop() {
        let mock = MockTransport::new();
        mock.push(MockResponse::text(302, "").with_header("location", "http://169.254.169.254/latest"));
        let t = tool_with(&mock, |_| {});
        let out = run(&t, "https://example.com/").await;
        assert!(out.is_error);
        assert!(out.content.contains("metadata"), "{}", out.content);
        assert_eq!(mock.requests().len(), 1);

        // relative redirect followed, then success
        let mock = MockTransport::new();
        mock.push(MockResponse::text(301, "").with_header("location", "/final"));
        mock.push(MockResponse::text(200, "done").with_header("content-type", "text/plain"));
        let t = tool_with(&mock, |_| {});
        let out = run(&t, "https://example.com/start").await;
        assert_eq!(out.value.unwrap()["url"], "https://example.com/final");
        assert_eq!(mock.requests()[1].url, "https://example.com/final");

        // redirect to a private host name
        let mock = MockTransport::new();
        mock.push(MockResponse::text(302, "").with_header("location", "https://evil.test/x"));
        let t = tool_with(&mock, |_| {});
        assert!(run(&t, "https://example.com/").await.is_error);
        assert_eq!(mock.requests().len(), 1);
    }

    #[tokio::test]
    async fn redirects_off_and_loop_limit() {
        let mock = MockTransport::new();
        mock.push(MockResponse::text(302, "").with_header("location", "https://example.com/b"));
        let t = tool_with(&mock, |c| c.max_redirects = 0);
        let out = run(&t, "https://example.com/a").await;
        assert!(out.is_error && out.content.contains("does not follow"));
        assert_eq!(mock.requests().len(), 1);

        let mock = MockTransport::new();
        mock.route_always(Method::Get, "example.com", MockResponse::text(302, "").with_header("location", "https://example.com/loop"));
        let t = tool_with(&mock, |c| c.max_redirects = 3);
        let out = run(&t, "https://example.com/a").await;
        assert!(out.content.contains("Too many redirects"));
        assert_eq!(mock.requests().len(), 4);
    }

    #[tokio::test]
    async fn domain_allow_list_refuses_other_sites() {
        let mock = MockTransport::new();
        let t = tool_with(&mock, |c| c.allowed_domains = vec!["example.com".into()]);
        for u in ["https://other.org/", "https://notexample.com/", "https://example.com.other.org/"] {
            let out = run(&t, u).await;
            assert!(out.is_error && out.content.contains("allowed domains"), "{u}: {}", out.content);
        }
        assert!(mock.requests().is_empty());
    }

    #[tokio::test]
    async fn subdomain_and_redirect_out_of_domain() {
        let mock = MockTransport::new();
        mock.push(MockResponse::text(200, "sub").with_header("content-type", "text/plain"));
        let t = tool_with(&mock, |c| c.allowed_domains = vec!["example.com".into()]);
        assert_eq!(run(&t, "https://docs.example.com/").await.value.unwrap()["text"], "sub");
        let mock = MockTransport::new();
        mock.push(MockResponse::text(302, "").with_header("location", "https://other.org/"));
        let t = tool_with(&mock, |c| c.allowed_domains = vec!["example.com".into()]);
        let out = run(&t, "https://example.com/").await;
        assert!(out.is_error && out.content.contains("allowed domains"), "{}", out.content);
        assert_eq!(mock.requests().len(), 1);
    }

    #[tokio::test]
    async fn size_limit_content_type_and_status() {
        let mock = MockTransport::new();
        mock.push(MockResponse::text(200, "x".repeat(500)).with_header("content-type", "text/plain"));
        let t = tool_with(&mock, |c| c.max_bytes = 100);
        let v = run(&t, "https://example.com/").await.value.unwrap();
        assert_eq!(v["truncated"], true);
        assert_eq!(v["text"].as_str().unwrap().len(), 100);

        let mock = MockTransport::new();
        mock.push(MockResponse::text(200, "bin").with_header("content-type", "application/octet-stream"));
        mock.push(MockResponse::text(404, "nope").with_header("content-type", "text/plain"));
        let t = tool_with(&mock, |_| {});
        let out = run(&t, "https://example.com/").await;
        assert!(out.is_error && out.content.contains("application/octet-stream"));
        let out = run(&t, "https://example.com/").await;
        assert!(out.is_error && out.content.contains("HTTP 404"));
    }

    #[tokio::test]
    async fn decodes_latin1_and_times_out() {
        let mock = MockTransport::new();
        let mut r = MockResponse::text(200, "");
        r.chunks = vec![bytes::Bytes::from_static(b"caf\xe9")];
        mock.push(r.with_header("content-type", "text/plain; charset=ISO-8859-1"));
        let t = tool_with(&mock, |_| {});
        assert_eq!(run(&t, "https://example.com/").await.value.unwrap()["text"], "café");

        struct Slow;
        #[async_trait]
        impl nexura_core::http::HttpTransport for Slow {
            async fn send(&self, _r: HttpRequest) -> nexura_core::Result<nexura_core::http::HttpResponse> {
                tokio::time::sleep(Duration::from_secs(5)).await;
                Err(NexuraError::Http("never".into()))
            }
        }
        let t = tool_with(&mock, |c| {
            c.transport = Some(Arc::new(Slow));
            c.timeout = Duration::from_millis(50);
        });
        let out = run(&t, "https://example.com/").await;
        assert!(out.is_error);
        assert_eq!(out.value.unwrap()["error"], "timeout");
    }

    #[test]
    fn config_validation_and_spec() {
        assert!(WebFetchTool::new(WebFetchConfig { max_bytes: 0, ..Default::default() }).is_err());
        assert!(WebFetchTool::new(WebFetchConfig { allowed_domains: vec!["".into()], ..Default::default() }).is_err());
        let t = WebFetchTool::new(WebFetchConfig::default()).unwrap();
        assert_eq!(t.spec().name, "web_fetch");
        assert_eq!(t.effect(), ToolEffect::Idempotent);
        assert!(!t.requires_approval());
    }

    #[test]
    fn html_edge_cases() {
        assert_eq!(html_to_text("a<br>b<br/>c"), "a\nb\nc");
        assert_eq!(html_to_text("<svg><path d='x'/></svg>text"), "text");
        assert_eq!(html_to_text("<script>if (a<b) {}</script>after"), "after");
        assert_eq!(html_to_text("1 < 2 and 3 > 2"), "1 < 2 and 3 > 2");
        assert_eq!(html_to_text("<!DOCTYPE html><p>x</p>"), "x");
        assert_eq!(html_to_text("&nbsp;&bogus; &#x41;"), "&bogus; A");
        assert_eq!(html_to_text("<script>never closed"), "");
    }

    #[tokio::test]
    async fn search_tool() {
        let provider = Arc::new(StaticSearchProvider::new(vec![
            SearchResult { title: "Rust book".into(), url: "https://doc.rust-lang.org/book/".into(), snippet: "Learn Rust".into() },
            SearchResult { title: "Bad".into(), url: "javascript:alert(1)".into(), snippet: "rust".into() },
            SearchResult { title: "Rust blog".into(), url: "https://blog.rust-lang.org/".into(), snippet: "x".repeat(900) },
        ]));
        let t = WebSearchTool::new(provider, WebSearchConfig::default()).unwrap();
        let out = t.call(json!({"query": "rust"}), &ToolContext::default()).await.unwrap();
        let v = out.value.unwrap();
        let hits = v["results"].as_array().unwrap();
        assert_eq!(hits.len(), 2, "javascript: URL filtered");
        assert_eq!(hits[1]["snippet"].as_str().unwrap().len(), 500);
        let out = t.call(json!({"query": "rust", "max_results": 1}), &ToolContext::default()).await.unwrap();
        assert_eq!(out.value.unwrap()["results"].as_array().unwrap().len(), 1);
        assert!(t.call(json!({"query": "  "}), &ToolContext::default()).await.unwrap().is_error);
        assert_eq!(t.effect(), ToolEffect::Idempotent);
    }

    #[tokio::test]
    async fn search_provider_errors_are_safe() {
        struct Failing;
        #[async_trait]
        impl SearchProvider for Failing {
            fn name(&self) -> &str {
                "failing"
            }
            async fn search(&self, _q: &str, _n: usize) -> nexura_core::Result<Vec<SearchResult>> {
                Err(NexuraError::Http("boom".into()))
            }
        }
        let t = WebSearchTool::new(Arc::new(Failing), WebSearchConfig::default()).unwrap();
        let out = t.call(json!({"query": "q"}), &ToolContext::default()).await.unwrap();
        assert!(out.is_error && out.content.contains("boom"));
    }
}
