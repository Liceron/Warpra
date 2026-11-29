//! OAuth2 credentials for Vertex AI.
//!
//! * [`TokenProvider`]: anything that can produce a bearer access token.
//! * [`StaticTokenProvider`]: a fixed token (e.g. from `gcloud auth print-access-token`).
//! * [`ServiceAccountTokenProvider`]: a service-account JSON key exchanged for an access token
//!   with the OAuth2 JWT-bearer flow (RS256-signed JWT posted to the token endpoint), cached and
//!   refreshed shortly before expiry.
//!
//! Reference: <https://developers.google.com/identity/protocols/oauth2/service-account#httprest>

use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use nexura_core::error::{NexuraError, Result};
use nexura_core::http::{DynTransport, HttpRequest, safe_error_snippet};
use rsa::pkcs1::DecodeRsaPrivateKey;
use rsa::pkcs1v15::SigningKey;
use rsa::pkcs8::DecodePrivateKey;
use rsa::signature::{SignatureEncoding, Signer};
use rsa::{RsaPrivateKey, sha2::Sha256};
use serde_json::{Value, json};
use tokio::sync::Mutex;

/// OAuth scope used for Vertex AI.
pub const CLOUD_PLATFORM_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
/// Google's OAuth2 token endpoint.
pub const DEFAULT_TOKEN_URI: &str = "https://oauth2.googleapis.com/token";

const PROVIDER: &str = "vertex";

/// Source of OAuth2 bearer tokens.
#[async_trait]
pub trait TokenProvider: Send + Sync {
    /// A currently valid access token (implementations cache and refresh).
    async fn token(&self) -> Result<String>;
}

/// Boxed future produced by [`vertex_token_source`]; structurally identical to
/// `nexura_anthropic::TokenFuture`, so the closure is a `nexura_anthropic::TokenSource`.
pub type TokenFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>>;

/// Adapter for other crates: turn any [`TokenProvider`] (service account, static, custom) into a
/// plain `Fn() -> Future<Result<String>>` closure. `nexura-anthropic`'s Vertex mode accepts exactly
/// this closure shape as its `TokenSource`, which keeps both crates free of a dependency on each
/// other:
///
/// ```ignore
/// let src = nexura_gemini::vertex_token_source(cfg.token_provider().unwrap());
/// let claude = AnthropicChat::new_vertex(anthropic_cfg, VertexConfig::new(project, region, Arc::new(src)));
/// ```
pub fn vertex_token_source(provider: Arc<dyn TokenProvider>) -> impl Fn() -> TokenFuture + Send + Sync + 'static {
    move || {
        let p = provider.clone();
        Box::pin(async move { p.token().await })
    }
}

/// A fixed access token.
#[derive(Clone)]
pub struct StaticTokenProvider(String);

impl StaticTokenProvider {
    /// Wrap a token. An empty token is rejected when used.
    pub fn new(token: impl Into<String>) -> Self {
        Self(token.into())
    }
}

impl fmt::Debug for StaticTokenProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StaticTokenProvider(<redacted>)")
    }
}

#[async_trait]
impl TokenProvider for StaticTokenProvider {
    async fn token(&self) -> Result<String> {
        if self.0.is_empty() {
            return Err(NexuraError::ProviderAuth { provider: PROVIDER.into(), message: "token provider returned an empty token".into() });
        }
        Ok(self.0.clone())
    }
}

/// The fields of a Google service-account JSON key that the JWT flow needs.
#[derive(Clone)]
pub struct ServiceAccountKey {
    /// `client_email`.
    pub client_email: String,
    /// PEM private key (`-----BEGIN PRIVATE KEY-----`).
    pub private_key: String,
    /// `private_key_id`, sent as the JWT `kid`.
    pub private_key_id: Option<String>,
    /// `token_uri` (defaults to [`DEFAULT_TOKEN_URI`]).
    pub token_uri: String,
    /// `project_id`.
    pub project_id: Option<String>,
}

impl fmt::Debug for ServiceAccountKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServiceAccountKey")
            .field("client_email", &self.client_email)
            .field("private_key", &"<redacted>")
            .field("project_id", &self.project_id)
            .finish()
    }
}

impl ServiceAccountKey {
    /// Parse the JSON key file contents.
    pub fn from_json(json_text: &str) -> Result<Self> {
        let v: Value = serde_json::from_str(json_text)
            .map_err(|_| NexuraError::Config("service account key is not valid JSON".into()))?;
        let get = |k: &str| v.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
        if let Some(t) = get("type")
            && t != "service_account"
        {
            return Err(NexuraError::Config(format!("credentials file has type '{t}', expected 'service_account'")));
        }
        Ok(Self {
            client_email: get("client_email").ok_or_else(|| NexuraError::Config("service account key lacks client_email".into()))?,
            private_key: get("private_key").ok_or_else(|| NexuraError::Config("service account key lacks private_key".into()))?,
            private_key_id: get("private_key_id"),
            token_uri: get("token_uri").unwrap_or_else(|| DEFAULT_TOKEN_URI.into()),
            project_id: get("project_id"),
        })
    }

    /// Read and parse a key file (e.g. the path in `GOOGLE_APPLICATION_CREDENTIALS`).
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| NexuraError::Config(format!("cannot read credentials file {}: {}", path.as_ref().display(), e.kind())))?;
        Self::from_json(&text)
    }
}

#[derive(Clone)]
struct CachedToken {
    token: String,
    expires_at: u64,
}

type Clock = Arc<dyn Fn() -> u64 + Send + Sync>;

fn system_clock() -> Clock {
    Arc::new(|| SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0))
}

/// Service-account token provider (OAuth2 JWT-bearer flow) with caching.
pub struct ServiceAccountTokenProvider {
    key: ServiceAccountKey,
    signer: SigningKey<Sha256>,
    transport: DynTransport,
    scope: String,
    jwt_lifetime_secs: u64,
    refresh_skew_secs: u64,
    clock: Clock,
    cache: Mutex<Option<CachedToken>>,
}

impl fmt::Debug for ServiceAccountTokenProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ServiceAccountTokenProvider").field("client_email", &self.key.client_email).finish()
    }
}

fn b64(bytes: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(bytes)
}

impl ServiceAccountTokenProvider {
    /// Build from a parsed key; the private key is validated immediately.
    pub fn new(key: ServiceAccountKey, transport: DynTransport) -> Result<Self> {
        let private = RsaPrivateKey::from_pkcs8_pem(&key.private_key)
            .or_else(|_| RsaPrivateKey::from_pkcs1_pem(&key.private_key))
            .map_err(|_| NexuraError::Config("service account private_key is not a valid RSA PEM key".into()))?;
        Ok(Self {
            signer: SigningKey::<Sha256>::new(private),
            key,
            transport,
            scope: CLOUD_PLATFORM_SCOPE.into(),
            jwt_lifetime_secs: 3600,
            refresh_skew_secs: 60,
            clock: system_clock(),
            cache: Mutex::new(None),
        })
    }

    /// Build from the JSON text of a key file.
    pub fn from_json(json_text: &str, transport: DynTransport) -> Result<Self> {
        Self::new(ServiceAccountKey::from_json(json_text)?, transport)
    }

    /// Build from a key file path.
    pub fn from_file(path: impl AsRef<std::path::Path>, transport: DynTransport) -> Result<Self> {
        Self::new(ServiceAccountKey::from_file(path)?, transport)
    }

    /// OAuth scope to request (default: cloud-platform).
    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = scope.into();
        self
    }

    /// Refresh this many seconds before the token expires (default 60).
    pub fn with_refresh_skew_secs(mut self, secs: u64) -> Self {
        self.refresh_skew_secs = secs;
        self
    }

    /// Replace the unix-seconds clock (tests).
    pub fn with_clock(mut self, clock: impl Fn() -> u64 + Send + Sync + 'static) -> Self {
        self.clock = Arc::new(clock);
        self
    }

    /// The key's `project_id`, if present.
    pub fn project_id(&self) -> Option<&str> {
        self.key.project_id.as_deref()
    }

    /// Drop the cached token so the next call exchanges a fresh one.
    pub async fn invalidate(&self) {
        *self.cache.lock().await = None;
    }

    /// Build the signed RS256 JWT assertion for time `now` (unix seconds).
    pub fn build_assertion(&self, now: u64) -> Result<String> {
        let mut header = json!({"alg": "RS256", "typ": "JWT"});
        if let Some(kid) = &self.key.private_key_id {
            header["kid"] = json!(kid);
        }
        let claims = json!({
            "iss": self.key.client_email,
            "scope": self.scope,
            "aud": self.key.token_uri,
            "iat": now,
            "exp": now + self.jwt_lifetime_secs,
        });
        let signing_input = format!("{}.{}", b64(header.to_string().as_bytes()), b64(claims.to_string().as_bytes()));
        let sig = self.signer.sign(signing_input.as_bytes());
        Ok(format!("{signing_input}.{}", b64(&sig.to_bytes())))
    }

    async fn exchange(&self, now: u64) -> Result<CachedToken> {
        let assertion = self.build_assertion(now)?;
        let form = format!("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion={assertion}");
        let req = HttpRequest::post(self.key.token_uri.clone())
            .header("content-type", "application/x-www-form-urlencoded")
            .body(form);
        let resp = self.transport.send(req).await?;
        let status = resp.status;
        let text = resp.text().await?;
        if !(200..300).contains(&status) {
            return Err(NexuraError::ProviderAuth {
                provider: PROVIDER.into(),
                message: format!("token endpoint returned HTTP {status}: {}", safe_error_snippet(&text, &[&assertion])),
            });
        }
        let v: Value = serde_json::from_str(&text)
            .map_err(|_| NexuraError::ProviderAuth { provider: PROVIDER.into(), message: "token endpoint returned invalid JSON".into() })?;
        let token = v
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| NexuraError::ProviderAuth { provider: PROVIDER.into(), message: "token response lacks access_token".into() })?
            .to_string();
        let expires_in = v.get("expires_in").and_then(Value::as_u64).unwrap_or(3600);
        Ok(CachedToken { token, expires_at: now + expires_in })
    }
}

#[async_trait]
impl TokenProvider for ServiceAccountTokenProvider {
    async fn token(&self) -> Result<String> {
        let mut guard = self.cache.lock().await;
        let now = (self.clock)();
        if let Some(c) = guard.as_ref()
            && now + self.refresh_skew_secs < c.expires_at
        {
            return Ok(c.token.clone());
        }
        let fresh = self.exchange(now).await?;
        let token = fresh.token.clone();
        *guard = Some(fresh);
        Ok(token)
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use rsa::pkcs8::{EncodePrivateKey, LineEnding};
    use rsa::RsaPrivateKey;

    /// Generate a throwaway RSA key (PKCS#8 PEM) plus the key object.
    pub fn test_key() -> (RsaPrivateKey, String) {
        let mut rng = rand::thread_rng();
        let key = RsaPrivateKey::new(&mut rng, 2048).expect("keygen");
        let pem = key.to_pkcs8_pem(LineEnding::LF).expect("pem").to_string();
        (key, pem)
    }

    pub fn key_json(pem: &str, token_uri: &str) -> String {
        serde_json::json!({
            "type": "service_account",
            "project_id": "key-project",
            "private_key_id": "kid123",
            "private_key": pem,
            "client_email": "sa@key-project.iam.gserviceaccount.com",
            "token_uri": token_uri,
        })
        .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;
    use nexura_core::http::{Method, MockResponse, MockTransport};
    use rsa::pkcs1v15::{Signature, VerifyingKey};
    use rsa::signature::Verifier;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn decode(part: &str) -> Value {
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(part).unwrap()).unwrap()
    }

    #[test]
    fn assertion_is_valid_rs256_jwt() {
        let (key, pem) = test_key();
        let mock = MockTransport::new();
        let p = ServiceAccountTokenProvider::from_json(&key_json(&pem, "https://tok.example/token"), mock.arc()).unwrap();
        let jwt = p.build_assertion(1_700_000_000).unwrap();
        let parts: Vec<&str> = jwt.split('.').collect();
        assert_eq!(parts.len(), 3);
        let header = decode(parts[0]);
        assert_eq!(header, json!({"alg": "RS256", "typ": "JWT", "kid": "kid123"}));
        let claims = decode(parts[1]);
        assert_eq!(claims["iss"], "sa@key-project.iam.gserviceaccount.com");
        assert_eq!(claims["scope"], CLOUD_PLATFORM_SCOPE);
        assert_eq!(claims["aud"], "https://tok.example/token");
        assert_eq!(claims["iat"], 1_700_000_000u64);
        assert_eq!(claims["exp"], 1_700_003_600u64);
        let sig_bytes = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        let sig = Signature::try_from(sig_bytes.as_slice()).unwrap();
        let verifier = VerifyingKey::<Sha256>::new(key.to_public_key());
        verifier.verify(format!("{}.{}", parts[0], parts[1]).as_bytes(), &sig).expect("signature verifies");
    }

    #[tokio::test]
    async fn token_exchange_caches_and_refreshes() {
        let (_k, pem) = test_key();
        let mock = MockTransport::new();
        mock.route_always(Method::Post, "tok.example", MockResponse::json(200, json!({"access_token": "tok-A", "expires_in": 3600, "token_type": "Bearer"})));
        let now = Arc::new(AtomicU64::new(1_000));
        let n = now.clone();
        let p = ServiceAccountTokenProvider::from_json(&key_json(&pem, "https://tok.example/token"), mock.clone().arc())
            .unwrap()
            .with_clock(move || n.load(Ordering::SeqCst));

        assert_eq!(p.token().await.unwrap(), "tok-A");
        assert_eq!(p.token().await.unwrap(), "tok-A");
        assert_eq!(mock.requests().len(), 1, "second call served from cache");

        let req = &mock.requests()[0];
        assert_eq!(req.url, "https://tok.example/token");
        assert_eq!(req.header_value("content-type"), Some("application/x-www-form-urlencoded"));
        let body = String::from_utf8(req.body.clone().unwrap().to_vec()).unwrap();
        assert!(body.starts_with("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion="));
        assert_eq!(body.split("assertion=").nth(1).unwrap().split('.').count(), 3);

        // Within the refresh skew of expiry (3600 - 60): refresh.
        now.store(1_000 + 3_541, Ordering::SeqCst);
        assert_eq!(p.token().await.unwrap(), "tok-A");
        assert_eq!(mock.requests().len(), 2, "refreshed before expiry");

        // Just before the skew window: still cached.
        now.store(1_000 + 3_541 + 3_000, Ordering::SeqCst);
        p.token().await.unwrap();
        assert_eq!(mock.requests().len(), 2);

        p.invalidate().await;
        p.token().await.unwrap();
        assert_eq!(mock.requests().len(), 3);
    }

    #[tokio::test]
    async fn token_endpoint_error_is_auth_error_without_assertion() {
        let (_k, pem) = test_key();
        let mock = MockTransport::new();
        mock.push(MockResponse::json(400, json!({"error": "invalid_grant", "error_description": "Invalid JWT Signature."})));
        let p = ServiceAccountTokenProvider::from_json(&key_json(&pem, DEFAULT_TOKEN_URI), mock.clone().arc()).unwrap();
        let e = p.token().await.unwrap_err();
        assert!(matches!(e, NexuraError::ProviderAuth { .. }));
        assert!(e.to_string().contains("invalid_grant"));
        assert_eq!(mock.last_request().unwrap().url, DEFAULT_TOKEN_URI);
    }

    #[tokio::test]
    async fn missing_access_token_is_error() {
        let (_k, pem) = test_key();
        let mock = MockTransport::new();
        mock.push(MockResponse::json(200, json!({"expires_in": 10})));
        let p = ServiceAccountTokenProvider::from_json(&key_json(&pem, DEFAULT_TOKEN_URI), mock.arc()).unwrap();
        assert!(p.token().await.is_err());
    }

    #[test]
    fn key_parsing_validation() {
        assert!(ServiceAccountKey::from_json("not json").is_err());
        assert!(ServiceAccountKey::from_json(r#"{"type":"authorized_user"}"#).is_err());
        assert!(ServiceAccountKey::from_json(r#"{"type":"service_account","client_email":"a@b"}"#).is_err());
        let k = ServiceAccountKey::from_json(r#"{"client_email":"a@b","private_key":"x"}"#).unwrap();
        assert_eq!(k.token_uri, DEFAULT_TOKEN_URI);
        assert!(!format!("{k:?}").contains("\"x\""));
        let mock = MockTransport::new();
        assert!(ServiceAccountTokenProvider::new(k, mock.arc()).is_err(), "bad PEM rejected");
    }

    #[tokio::test]
    async fn static_provider() {
        assert_eq!(StaticTokenProvider::new("abc").token().await.unwrap(), "abc");
        assert!(StaticTokenProvider::new("").token().await.is_err());
        assert!(!format!("{:?}", StaticTokenProvider::new("abc")).contains("abc"));
    }
}
