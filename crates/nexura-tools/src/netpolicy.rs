//! Outbound destination policy: SSRF protection for model-controlled URLs.
//!
//! Port of the Python `network.policy` (`DestinationPolicy`, `classify_address`) plus a pinned
//! transport. Rules:
//!
//! * every resolved address must be allowed (`check_addresses`), not just the first one;
//! * link-local and cloud metadata addresses (`169.254.0.0/16`, `169.254.169.254`,
//!   `fd00:ec2::254`, `100.100.100.200`, `192.0.0.192`) are *never* allowed, not even for
//!   allow-listed hosts;
//! * loopback is refused unless `allow_loopback` (or the host name is allow-listed);
//! * every other non-global range (RFC 1918, ULA, CGNAT, multicast, reserved, unspecified,
//!   documentation, site-local) is refused unless `allow_private_ranges` (or allow-listed);
//! * IPv4 embedded in IPv6 (mapped, compatible, NAT64, 6to4, Teredo) is classified as IPv4;
//! * URLs with user info or control characters are refused; the `url` crate already normalises
//!   decimal/octal/hex IPv4 spellings to dotted form, so `http://2130706433/` is seen as
//!   `127.0.0.1`.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use nexura_core::error::{NexuraError, Result as CoreResult};
use nexura_core::http::{HttpRequest, HttpResponse, HttpTransport, ReqwestTransport};
use url::{Host, Url};

use crate::error::{Result, ToolsError};

/// Why an address is not a public destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddrClass {
    /// Link-local or cloud metadata: never allowed.
    Metadata,
    /// Loopback.
    Loopback,
    /// Any other non-global range.
    Private,
}

fn v4_in(ip: Ipv4Addr, net: [u8; 4], prefix: u32) -> bool {
    let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
    (u32::from(ip) & mask) == (u32::from(Ipv4Addr::from(net)) & mask)
}

fn v6_in(ip: Ipv6Addr, net: Ipv6Addr, prefix: u32) -> bool {
    let mask = if prefix == 0 { 0 } else { u128::MAX << (128 - prefix) };
    (u128::from(ip) & mask) == (u128::from(net) & mask)
}

fn v6(s: &str) -> Ipv6Addr {
    s.parse().expect("static ipv6 literal")
}

/// The IPv4 address an IPv6 address carries (mapped, compatible, NAT64, 6to4, Teredo).
pub fn embedded_ipv4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    let o = ip.octets();
    if let Some(m) = ip.to_ipv4_mapped() {
        return Some(m);
    }
    if o[0] == 0x20 && o[1] == 0x02 {
        return Some(Ipv4Addr::new(o[2], o[3], o[4], o[5]));
    }
    if o[0..4] == [0x20, 0x01, 0, 0] {
        return Some(Ipv4Addr::new(!o[12], !o[13], !o[14], !o[15]));
    }
    if v6_in(ip, v6("64:ff9b::"), 96) {
        return Some(Ipv4Addr::new(o[12], o[13], o[14], o[15]));
    }
    let n = u128::from(ip);
    if (n >> 32) == 0 && n > 1 {
        return Some(Ipv4Addr::new(o[12], o[13], o[14], o[15]));
    }
    None
}

fn v4_non_global(ip: Ipv4Addr) -> bool {
    const NETS: &[([u8; 4], u32)] = &[
        ([0, 0, 0, 0], 8),
        ([10, 0, 0, 0], 8),
        ([100, 64, 0, 0], 10),
        ([127, 0, 0, 0], 8),
        ([169, 254, 0, 0], 16),
        ([172, 16, 0, 0], 12),
        ([192, 0, 0, 0], 24),
        ([192, 0, 2, 0], 24),
        ([192, 88, 99, 0], 24),
        ([192, 168, 0, 0], 16),
        ([198, 18, 0, 0], 15),
        ([198, 51, 100, 0], 24),
        ([203, 0, 113, 0], 24),
        ([224, 0, 0, 0], 4),
        ([240, 0, 0, 0], 4),
    ];
    NETS.iter().any(|(n, p)| v4_in(ip, *n, *p))
}

/// Why `ip` is not a public destination, or `None` when it is.
pub fn classify_address(ip: IpAddr) -> Option<AddrClass> {
    match ip {
        IpAddr::V4(a) => {
            if a == Ipv4Addr::new(169, 254, 169, 254)
                || a == Ipv4Addr::new(100, 100, 100, 200)
                || a == Ipv4Addr::new(192, 0, 0, 192)
                || v4_in(a, [169, 254, 0, 0], 16)
            {
                Some(AddrClass::Metadata)
            } else if a.is_loopback() {
                Some(AddrClass::Loopback)
            } else if v4_non_global(a) {
                Some(AddrClass::Private)
            } else {
                None
            }
        }
        IpAddr::V6(a) => {
            if let Some(inner) = embedded_ipv4(a) {
                return classify_address(IpAddr::V4(inner));
            }
            if v6_in(a, v6("64:ff9b:1::"), 48) {
                return Some(AddrClass::Private);
            }
            if a == v6("fd00:ec2::254") || (a.segments()[0] & 0xffc0) == 0xfe80 {
                return Some(AddrClass::Metadata);
            }
            if a.is_loopback() {
                return Some(AddrClass::Loopback);
            }
            let non_global = a.is_multicast()
                || a.is_unspecified()
                || (a.segments()[0] & 0xe000) != 0x2000 // outside 2000::/3 (ULA, site-local, ...)
                || v6_in(a, v6("2001:db8::"), 32)
                || v6_in(a, v6("2001::"), 23)
                || v6_in(a, v6("100::"), 64)
                || v6_in(a, v6("3fff::"), 20);
            non_global.then_some(AddrClass::Private)
        }
    }
}

/// DNS resolution seam so tests never touch the network.
#[async_trait]
pub trait Resolver: Send + Sync {
    /// Every address of `host` (empty when it does not resolve).
    async fn resolve(&self, host: &str, port: u16) -> Vec<IpAddr>;
}

/// Resolver backed by the OS.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemResolver;

#[async_trait]
impl Resolver for SystemResolver {
    async fn resolve(&self, host: &str, port: u16) -> Vec<IpAddr> {
        match tokio::net::lookup_host((host, port)).await {
            Ok(it) => it.map(|s| s.ip()).collect(),
            Err(_) => Vec::new(),
        }
    }
}

/// Fixed-table resolver for tests.
#[derive(Debug, Clone, Default)]
pub struct StaticResolver {
    table: std::collections::BTreeMap<String, Vec<IpAddr>>,
}

impl StaticResolver {
    /// Empty table: every name fails to resolve.
    pub fn new() -> Self {
        Self::default()
    }
    /// Map `host` to the given IP literals (panics on a malformed literal).
    pub fn with(mut self, host: &str, ips: &[&str]) -> Self {
        self.table.insert(host.to_ascii_lowercase(), ips.iter().map(|i| i.parse().expect("ip literal")).collect());
        self
    }
}

#[async_trait]
impl Resolver for StaticResolver {
    async fn resolve(&self, host: &str, _port: u16) -> Vec<IpAddr> {
        self.table.get(&host.to_ascii_lowercase()).cloned().unwrap_or_default()
    }
}

fn norm_host(h: &str) -> String {
    h.trim().trim_end_matches('.').to_ascii_lowercase()
}

/// Boundaries on outbound HTTP destinations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DestinationPolicy {
    /// Allow loopback addresses.
    pub allow_loopback: bool,
    /// Allow private (non-global, non-loopback, non-metadata) ranges.
    pub allow_private_ranges: bool,
    /// Host names that may resolve to loopback/private addresses (never to metadata).
    pub allowed_hosts: Vec<String>,
    /// Allowed URL schemes (lower case).
    pub allowed_schemes: Vec<String>,
}

impl Default for DestinationPolicy {
    fn default() -> Self {
        Self { allow_loopback: false, allow_private_ranges: false, allowed_hosts: Vec::new(), allowed_schemes: vec!["http".into(), "https".into()] }
    }
}

impl DestinationPolicy {
    /// Whether `host` is on the allow-list (case-insensitive, trailing dot ignored).
    pub fn is_allow_listed(&self, host: &str) -> bool {
        let h = norm_host(host);
        self.allowed_hosts.iter().any(|a| norm_host(a) == h)
    }

    /// Refuse unless every address of `host` is allowed.
    pub fn check_addresses(&self, host: &str, addrs: &[IpAddr]) -> Result<()> {
        if addrs.is_empty() {
            return Err(ToolsError::Denied(format!("no IP addresses resolved for '{host}'")));
        }
        let listed = self.is_allow_listed(host);
        for ip in addrs {
            match classify_address(*ip) {
                Some(AddrClass::Metadata) => {
                    return Err(ToolsError::Denied(format!("access to link-local / cloud metadata address '{ip}' is strictly blocked")));
                }
                Some(AddrClass::Loopback) if !(self.allow_loopback || listed) => {
                    return Err(ToolsError::Denied(format!("access to loopback address '{ip}' is blocked by policy")));
                }
                Some(AddrClass::Private) if !(self.allow_private_ranges || listed) => {
                    return Err(ToolsError::Denied(format!("access to private network address '{ip}' is blocked by policy")));
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Validate scheme, user info and destination of `url`. Named hosts are resolved with
    /// `resolver`; an allow-listed name that does not resolve passes (a pinned transport checks
    /// it again at connect time).
    pub async fn check_url(&self, url: &str, resolver: &dyn Resolver) -> Result<Url> {
        if url.chars().any(|c| (c as u32) < 0x21 || c as u32 == 0x7f) {
            return Err(ToolsError::Denied("the URL contains spaces or control characters".into()));
        }
        let parsed = Url::parse(url).map_err(|_| ToolsError::Denied("malformed URL".into()))?;
        if !self.allowed_schemes.iter().any(|s| s.eq_ignore_ascii_case(parsed.scheme())) {
            return Err(ToolsError::Denied(format!("scheme '{}' is not allowed (allowed: {})", parsed.scheme(), self.allowed_schemes.join(", "))));
        }
        if !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(ToolsError::Denied("URLs with a user name or password are not allowed".into()));
        }
        let host = parsed.host().ok_or_else(|| ToolsError::Denied("URL has a missing or empty host name".into()))?;
        let port = parsed.port_or_known_default().unwrap_or(443);
        match host {
            Host::Ipv4(a) => self.check_addresses(&a.to_string(), &[IpAddr::V4(a)])?,
            Host::Ipv6(a) => self.check_addresses(&a.to_string(), &[IpAddr::V6(a)])?,
            Host::Domain(name) => {
                let addrs = resolver.resolve(name, port).await;
                if addrs.is_empty() && self.is_allow_listed(name) {
                    return Ok(parsed);
                }
                self.check_addresses(name, &addrs)?;
            }
        }
        Ok(parsed)
    }
}

/// Production transport: for every request the host is resolved once, every address is checked
/// against the policy, and the TCP connection is pinned to the validated addresses (no DNS
/// rebinding window) while TLS still verifies the certificate against the host name. Redirects
/// and proxies are disabled, so callers that follow redirects must validate each hop themselves.
#[derive(Clone)]
pub struct PinnedTransport {
    policy: DestinationPolicy,
    resolver: Arc<dyn Resolver>,
    default_timeout: Duration,
}

impl PinnedTransport {
    /// Build with a policy and a resolver.
    pub fn new(policy: DestinationPolicy, resolver: Arc<dyn Resolver>) -> Self {
        Self { policy, resolver, default_timeout: Duration::from_secs(30) }
    }
    /// With the OS resolver.
    pub fn system(policy: DestinationPolicy) -> Self {
        Self::new(policy, Arc::new(SystemResolver))
    }
}

fn denied(e: ToolsError) -> NexuraError {
    NexuraError::Http(format!("nexura-ssrf-blocked: {e}"))
}

#[async_trait]
impl HttpTransport for PinnedTransport {
    async fn send(&self, req: HttpRequest) -> CoreResult<HttpResponse> {
        let url = Url::parse(&req.url).map_err(|_| denied(ToolsError::Denied("malformed URL".into())))?;
        if !self.policy.allowed_schemes.iter().any(|s| s.eq_ignore_ascii_case(url.scheme())) {
            return Err(denied(ToolsError::Denied(format!("scheme '{}' is not allowed", url.scheme()))));
        }
        let host = url.host().ok_or_else(|| denied(ToolsError::Denied("URL has no host".into())))?;
        let port = url.port_or_known_default().unwrap_or(443);
        let mut builder = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(req.timeout.unwrap_or(self.default_timeout));
        match host {
            Host::Ipv4(a) => self.policy.check_addresses(&a.to_string(), &[IpAddr::V4(a)]).map_err(denied)?,
            Host::Ipv6(a) => self.policy.check_addresses(&a.to_string(), &[IpAddr::V6(a)]).map_err(denied)?,
            Host::Domain(name) => {
                let addrs = self.resolver.resolve(name, port).await;
                self.policy.check_addresses(name, &addrs).map_err(denied)?;
                let socks: Vec<SocketAddr> = addrs.into_iter().map(|ip| SocketAddr::new(ip, port)).collect();
                builder = builder.resolve_to_addrs(name, &socks);
            }
        }
        let client = builder.build().map_err(|e| NexuraError::Http(format!("could not build http client: {e}")))?;
        ReqwestTransport::from_client(client).send(req).await
    }
}

/// Header names whose values are credentials.
const SENSITIVE_HEADERS: &[&str] = &["authorization", "proxy-authorization", "cookie", "set-cookie", "x-api-key", "api-key", "api-subscription-key"];

/// Copy of `headers` with credential-like values replaced by `[REDACTED]`.
pub fn redact_headers(headers: &[(String, String)]) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(k, v)| {
            let l = k.to_ascii_lowercase();
            if SENSITIVE_HEADERS.contains(&l.as_str()) || l.contains("token") || l.contains("secret") {
                (k.clone(), "[REDACTED]".to_string())
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn classification_table() {
        let cases = [
            ("8.8.8.8", None),
            ("93.184.216.34", None),
            ("2606:4700:4700::1111", None),
            ("127.0.0.1", Some(AddrClass::Loopback)),
            ("::1", Some(AddrClass::Loopback)),
            ("10.1.2.3", Some(AddrClass::Private)),
            ("172.16.0.1", Some(AddrClass::Private)),
            ("192.168.1.1", Some(AddrClass::Private)),
            ("100.64.0.1", Some(AddrClass::Private)),
            ("0.0.0.0", Some(AddrClass::Private)),
            ("224.0.0.1", Some(AddrClass::Private)),
            ("240.0.0.1", Some(AddrClass::Private)),
            ("169.254.169.254", Some(AddrClass::Metadata)),
            ("169.254.1.1", Some(AddrClass::Metadata)),
            ("100.100.100.200", Some(AddrClass::Metadata)),
            ("192.0.0.192", Some(AddrClass::Metadata)),
            ("fd00:ec2::254", Some(AddrClass::Metadata)),
            ("fe80::1", Some(AddrClass::Metadata)),
            ("fc00::1", Some(AddrClass::Private)),
            ("fec0::1", Some(AddrClass::Private)),
            ("::ffff:127.0.0.1", Some(AddrClass::Loopback)),
            ("::ffff:169.254.169.254", Some(AddrClass::Metadata)),
            ("::ffff:8.8.8.8", None),
            ("64:ff9b::a00:1", Some(AddrClass::Private)),
            ("64:ff9b::808:808", None),
            ("64:ff9b:1::1", Some(AddrClass::Private)),
            ("2002:7f00:1::", Some(AddrClass::Loopback)),
            ("2002:a9fe:a9fe::", Some(AddrClass::Metadata)),
            ("::127.0.0.1", Some(AddrClass::Loopback)),
            ("::", Some(AddrClass::Private)),
            ("2001:db8::1", Some(AddrClass::Private)),
        ];
        for (s, want) in cases {
            assert_eq!(classify_address(ip(s)), want, "{s}");
        }
        // Teredo client 127.0.0.1 is obfuscated as the bitwise inverse.
        assert_eq!(classify_address(ip("2001:0:4136:e378:8000:63bf:80ff:fffe")), Some(AddrClass::Loopback));
    }

    #[tokio::test]
    async fn check_url_rules() {
        let r = StaticResolver::new()
            .with("pub.example", &["93.184.216.34"])
            .with("rebind.example", &["93.184.216.34", "10.0.0.5"])
            .with("meta.example", &["169.254.169.254"])
            .with("internal.example", &["10.0.0.7"]);
        let p = DestinationPolicy::default();
        assert!(p.check_url("https://pub.example/a?b=1", &r).await.is_ok());
        for bad in [
            "http://127.0.0.1/",
            "http://localhost:8080/",          // unresolved
            "http://2130706433/",              // decimal 127.0.0.1
            "http://0x7f.1/",                  // hex short form
            "http://0177.0.0.1/",              // octal
            "http://[::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://169.254.169.254/latest/meta-data",
            "http://meta.example/",
            "http://internal.example/",
            "http://rebind.example/",          // one bad address poisons the set
            "ftp://pub.example/",
            "file:///etc/passwd",
            "https://user:pw@pub.example/",
            "https://pub.example/a b",
            "https:///nohost",
            "not a url",
        ] {
            assert!(p.check_url(bad, &r).await.is_err(), "{bad} must be refused");
        }
    }

    #[tokio::test]
    async fn allow_lists_and_flags() {
        let r = StaticResolver::new().with("internal.example", &["10.0.0.7"]).with("loop.example", &["127.0.0.1"]).with("meta.example", &["169.254.169.254"]);
        let listed = DestinationPolicy { allowed_hosts: vec!["Internal.Example.".into(), "meta.example".into(), "offline.example".into()], ..Default::default() };
        assert!(listed.check_url("http://internal.example/", &r).await.is_ok());
        // metadata can never be allow-listed
        assert!(listed.check_url("http://meta.example/", &r).await.is_err());
        // an allow-listed name that does not resolve passes (pinned later)
        assert!(listed.check_url("http://offline.example/", &r).await.is_ok());
        // an IP literal is never covered by a host-name allow-list
        assert!(listed.check_url("http://10.0.0.7/", &r).await.is_err());
        let loopback = DestinationPolicy { allow_loopback: true, ..Default::default() };
        assert!(loopback.check_url("http://loop.example/", &r).await.is_ok());
        assert!(loopback.check_url("http://internal.example/", &r).await.is_err());
        let private = DestinationPolicy { allow_private_ranges: true, ..Default::default() };
        assert!(private.check_url("http://internal.example/", &r).await.is_ok());
        assert!(private.check_url("http://loop.example/", &r).await.is_err());
        assert!(private.check_url("http://169.254.169.254/", &r).await.is_err());
        let https_only = DestinationPolicy { allowed_schemes: vec!["https".into()], ..Default::default() };
        assert!(https_only.check_url("http://93.184.216.34/", &r).await.is_err());
        assert!(https_only.check_url("https://93.184.216.34/", &r).await.is_ok());
    }

    #[test]
    fn header_redaction() {
        let h = vec![
            ("Authorization".to_string(), "Bearer x".to_string()),
            ("X-Auth-Token".to_string(), "t".to_string()),
            ("Content-Type".to_string(), "text/plain".to_string()),
        ];
        let r = redact_headers(&h);
        assert_eq!(r[0].1, "[REDACTED]");
        assert_eq!(r[1].1, "[REDACTED]");
        assert_eq!(r[2].1, "text/plain");
    }

    #[tokio::test]
    async fn pinned_transport_refuses_before_connecting() {
        let r = Arc::new(StaticResolver::new().with("meta.example", &["169.254.169.254"]).with("rebind.example", &["10.0.0.1"]));
        let t = PinnedTransport::new(DestinationPolicy::default(), r);
        for u in ["http://meta.example/", "http://rebind.example/", "http://127.0.0.1:1/", "http://unresolvable.example/", "ftp://x.example/"] {
            let e = match t.send(HttpRequest::get(u)).await {
                Ok(_) => panic!("{u} must fail"),
                Err(e) => e.to_string(),
            };
            assert!(e.contains("nexura-ssrf-blocked"), "{u}: {e}");
        }
    }
}
