//! AWS Signature Version 4 request signing (no AWS SDK).
//!
//! Algorithm: <https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv4-create-signed-request.html>
//! (canonical request -> string to sign -> HMAC-SHA256 key derivation -> `Authorization` header).
//! The unit tests check the signer against the published AWS SigV4 test-suite vector
//! `get-vanilla` and the documented IAM `ListUsers` example.

use std::collections::BTreeMap;
use std::fmt;

use chrono::{DateTime, Utc};
use hmac::{Hmac, Mac};
use nexura_core::error::{NexuraError, Result};
use percent_encoding::{percent_decode_str, utf8_percent_encode, AsciiSet, NON_ALPHANUMERIC};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

/// Everything except the SigV4 unreserved set `A-Z a-z 0-9 - _ . ~` is percent-encoded.
const ENCODE_SET: &AsciiSet = &NON_ALPHANUMERIC.remove(b'-').remove(b'_').remove(b'.').remove(b'~');

/// Long-lived or temporary AWS credentials.
#[derive(Clone, PartialEq, Eq)]
pub struct AwsCredentials {
    /// Access key id (`AKIA...` / `ASIA...`).
    pub access_key_id: String,
    /// Secret access key.
    pub secret_access_key: String,
    /// Session token for temporary (STS) credentials.
    pub session_token: Option<String>,
}

impl fmt::Debug for AwsCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsCredentials")
            .field("access_key_id", &self.access_key_id)
            .field("secret_access_key", &"***")
            .field("session_token", &self.session_token.as_ref().map(|_| "***"))
            .finish()
    }
}

impl AwsCredentials {
    /// Build credentials from explicit values.
    pub fn new(access_key_id: impl Into<String>, secret_access_key: impl Into<String>) -> Self {
        Self { access_key_id: access_key_id.into(), secret_access_key: secret_access_key.into(), session_token: None }
    }

    /// Attach a session token.
    pub fn with_session_token(mut self, token: impl Into<String>) -> Self {
        self.session_token = Some(token.into());
        self
    }

    /// Read `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_SESSION_TOKEN` through `get`.
    /// Returns `None` unless both the key id and the secret are set and non-empty.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>) -> Option<Self> {
        let nonempty = |n: &str| get(n).filter(|v| !v.is_empty());
        Some(Self {
            access_key_id: nonempty("AWS_ACCESS_KEY_ID")?,
            secret_access_key: nonempty("AWS_SECRET_ACCESS_KEY")?,
            session_token: nonempty("AWS_SESSION_TOKEN"),
        })
    }

    /// Read credentials from the process environment.
    pub fn from_env() -> Option<Self> {
        Self::from_lookup(&|n| std::env::var(n).ok())
    }
}

/// Inputs to [`sign_request`].
#[derive(Debug, Clone)]
pub struct SigningRequest<'a> {
    /// HTTP method, e.g. `POST`.
    pub method: &'a str,
    /// Absolute URL exactly as it is sent on the wire (path already percent-encoded once).
    pub url: &'a str,
    /// Headers that will be sent and must be signed (name, value). `host` is derived from the URL.
    pub headers: &'a [(String, String)],
    /// Request body.
    pub body: &'a [u8],
    /// AWS region, e.g. `us-east-1`.
    pub region: &'a str,
    /// Signing service name (`bedrock` for Bedrock Runtime).
    pub service: &'a str,
    /// Signing time.
    pub time: DateTime<Utc>,
    /// Also send and sign `x-amz-content-sha256` (required by S3, harmless for Bedrock).
    pub include_content_sha256: bool,
}

/// The headers [`sign_request`] adds to the outgoing request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedHeaders {
    /// `x-amz-date`, optional `x-amz-content-sha256` / `x-amz-security-token`, and `authorization`
    /// (lowercase names), to append to the request's own headers.
    pub headers: Vec<(String, String)>,
    /// The canonical request (useful for debugging and tests).
    pub canonical_request: String,
    /// The string that was signed.
    pub string_to_sign: String,
    /// Hex signature.
    pub signature: String,
}

fn hmac(key: &[u8], msg: &[u8]) -> Vec<u8> {
    let mut m = HmacSha256::new_from_slice(key).expect("HMAC accepts any key length");
    m.update(msg);
    m.finalize().into_bytes().to_vec()
}

fn sha256_hex(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

/// Derive the SigV4 signing key: `HMAC(HMAC(HMAC(HMAC("AWS4"+secret, date), region), service), "aws4_request")`.
pub fn signing_key(secret: &str, date: &str, region: &str, service: &str) -> Vec<u8> {
    let k_date = hmac(format!("AWS4{secret}").as_bytes(), date.as_bytes());
    let k_region = hmac(&k_date, region.as_bytes());
    let k_service = hmac(&k_region, service.as_bytes());
    hmac(&k_service, b"aws4_request")
}

fn uri_encode(s: &str) -> String {
    utf8_percent_encode(s, ENCODE_SET).to_string()
}

/// Canonical URI for non-S3 services: normalise dot segments and repeated slashes, then encode
/// every segment (already percent-encoded on the wire) a second time.
fn canonical_uri(path: &str) -> String {
    let mut segs: Vec<&str> = Vec::new();
    for s in path.split('/') {
        match s {
            "" | "." => {}
            ".." => {
                segs.pop();
            }
            other => segs.push(other),
        }
    }
    let mut out = String::from("/");
    out.push_str(&segs.iter().map(|s| uri_encode(s)).collect::<Vec<_>>().join("/"));
    if path.len() > 1 && path.ends_with('/') && out.len() > 1 {
        out.push('/');
    }
    out
}

fn canonical_query(query: Option<&str>) -> String {
    let Some(q) = query.filter(|q| !q.is_empty()) else { return String::new() };
    let mut pairs: Vec<(String, String)> = q
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            let dec = |s: &str| percent_decode_str(&s.replace('+', " ")).decode_utf8_lossy().into_owned();
            (uri_encode(&dec(k)), uri_encode(&dec(v)))
        })
        .collect();
    pairs.sort();
    pairs.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("&")
}

fn trim_value(v: &str) -> String {
    v.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Sign a request with SigV4 and return the headers to add (including `authorization`).
pub fn sign_request(creds: &AwsCredentials, req: &SigningRequest<'_>) -> Result<SignedHeaders> {
    let url = url::Url::parse(req.url).map_err(|e| NexuraError::Config(format!("bedrock: invalid URL: {e}")))?;
    let host = match (url.host_str(), url.port()) {
        (Some(h), Some(p)) => format!("{h}:{p}"),
        (Some(h), None) => h.to_string(),
        _ => return Err(NexuraError::Config("bedrock: URL has no host".into())),
    };
    let amz_date = req.time.format("%Y%m%dT%H%M%SZ").to_string();
    let date = req.time.format("%Y%m%d").to_string();
    let payload_hash = sha256_hex(req.body);

    let mut out: Vec<(String, String)> = vec![("x-amz-date".into(), amz_date.clone())];
    if req.include_content_sha256 {
        out.push(("x-amz-content-sha256".into(), payload_hash.clone()));
    }
    if let Some(t) = &creds.session_token {
        out.push(("x-amz-security-token".into(), t.clone()));
    }

    // Header name -> values (names lowercased); `host` plus everything we send.
    let mut canon: BTreeMap<String, Vec<String>> = BTreeMap::new();
    canon.entry("host".into()).or_default().push(host);
    for (k, v) in req.headers.iter().chain(out.iter()) {
        let name = k.to_ascii_lowercase();
        if name == "authorization" || name == "host" {
            continue;
        }
        canon.entry(name).or_default().push(trim_value(v));
    }
    let canonical_headers: String = canon.iter().map(|(k, v)| format!("{k}:{}\n", v.join(","))).collect();
    let signed_headers = canon.keys().cloned().collect::<Vec<_>>().join(";");

    let canonical_request = format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        req.method.to_ascii_uppercase(),
        canonical_uri(url.path()),
        canonical_query(url.query()),
        canonical_headers,
        signed_headers,
        payload_hash
    );
    let scope = format!("{date}/{}/{}/aws4_request", req.region, req.service);
    let string_to_sign = format!("AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{}", sha256_hex(canonical_request.as_bytes()));
    let key = signing_key(&creds.secret_access_key, &date, req.region, req.service);
    let signature = hex::encode(hmac(&key, string_to_sign.as_bytes()));
    out.push((
        "authorization".into(),
        format!("AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}", creds.access_key_id),
    ));
    Ok(SignedHeaders { headers: out, canonical_request, string_to_sign, signature })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    const SECRET: &str = "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY";

    fn t() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2015, 8, 30, 12, 36, 0).unwrap()
    }

    fn creds() -> AwsCredentials {
        AwsCredentials::new("AKIDEXAMPLE", SECRET)
    }

    /// AWS SigV4 test suite, case `get-vanilla` (aws-sig-v4-test-suite), service "service".
    #[test]
    fn aws_test_suite_get_vanilla() {
        let signed = sign_request(
            &creds(),
            &SigningRequest {
                method: "GET",
                url: "https://example.amazonaws.com/",
                headers: &[],
                body: b"",
                region: "us-east-1",
                service: "service",
                time: t(),
                include_content_sha256: false,
            },
        )
        .unwrap();
        assert_eq!(
            signed.canonical_request,
            "GET\n/\n\nhost:example.amazonaws.com\nx-amz-date:20150830T123600Z\n\nhost;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            signed.string_to_sign,
            "AWS4-HMAC-SHA256\n20150830T123600Z\n20150830/us-east-1/service/aws4_request\nbb579772317eb040ac9ed261061d46c1f17a8133879d6129b6e1c25292927e63"
        );
        assert_eq!(signed.signature, "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31");
        let auth = signed.headers.iter().find(|(k, _)| k == "authorization").unwrap();
        assert_eq!(
            auth.1,
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"
        );
    }

    /// The IAM `ListUsers` worked example from the AWS SigV4 documentation.
    #[test]
    fn aws_docs_iam_list_users_example() {
        let headers = vec![("Content-Type".to_string(), "application/x-www-form-urlencoded; charset=utf-8".to_string())];
        let signed = sign_request(
            &creds(),
            &SigningRequest {
                method: "GET",
                url: "https://iam.amazonaws.com/?Action=ListUsers&Version=2010-05-08",
                headers: &headers,
                body: b"",
                region: "us-east-1",
                service: "iam",
                time: t(),
                include_content_sha256: false,
            },
        )
        .unwrap();
        assert_eq!(
            hex::encode(signing_key(SECRET, "20150830", "us-east-1", "iam")),
            "c4afb1cc5771d871763a393e44b703571b55cc28424d1a5e86da6ed3c154a4b9"
        );
        assert_eq!(
            signed.string_to_sign.lines().last().unwrap(),
            "f536975d06c0309214f805bb90ccff089219ecd68b2577efef23edd43b7e1a59"
        );
        assert_eq!(signed.signature, "5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7");
    }

    #[test]
    fn query_sorting_and_encoding() {
        assert_eq!(canonical_query(Some("b=2&a=1&a=0&c=x y&d")), "a=0&a=1&b=2&c=x%20y&d=");
        assert_eq!(canonical_query(Some("k=a%2Fb")), "k=a%2Fb");
        assert_eq!(canonical_query(None), "");
    }

    #[test]
    fn path_is_double_encoded_and_normalised() {
        // A model id with ':' is sent as %3A on the wire and signed as %253A.
        assert_eq!(
            canonical_uri("/model/anthropic.claude-3-sonnet-20240229-v1%3A0/converse"),
            "/model/anthropic.claude-3-sonnet-20240229-v1%253A0/converse"
        );
        assert_eq!(canonical_uri("/a/./b//c/../d"), "/a/b/d");
        assert_eq!(canonical_uri(""), "/");
        assert_eq!(canonical_uri("/"), "/");
        assert_eq!(canonical_uri("/a~b_c-d.e"), "/a~b_c-d.e");
    }

    #[test]
    fn session_token_and_content_hash_are_signed() {
        let c = creds().with_session_token("TOKEN123");
        let signed = sign_request(
            &c,
            &SigningRequest {
                method: "POST",
                url: "https://bedrock-runtime.us-east-1.amazonaws.com/model/m/converse",
                headers: &[("content-type".into(), "application/json".into())],
                body: b"{}",
                region: "us-east-1",
                service: "bedrock",
                time: t(),
                include_content_sha256: true,
            },
        )
        .unwrap();
        let get = |n: &str| signed.headers.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone());
        assert_eq!(get("x-amz-date").as_deref(), Some("20150830T123600Z"));
        assert_eq!(get("x-amz-security-token").as_deref(), Some("TOKEN123"));
        assert_eq!(get("x-amz-content-sha256").as_deref(), Some(sha256_hex(b"{}").as_str()));
        let auth = get("authorization").unwrap();
        assert!(auth.contains("SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token,"), "{auth}");
        assert!(auth.contains("Credential=AKIDEXAMPLE/20150830/us-east-1/bedrock/aws4_request"));
        assert!(signed.canonical_request.contains("x-amz-security-token:TOKEN123\n"));
        assert!(!format!("{c:?}").contains(SECRET) && !format!("{c:?}").contains("TOKEN123"));
    }

    #[test]
    fn non_default_port_in_host_and_header_value_trimming() {
        let signed = sign_request(
            &creds(),
            &SigningRequest {
                method: "post",
                url: "http://localhost:8080/x",
                headers: &[("X-Custom".into(), "  a   b ".into())],
                body: b"",
                region: "r",
                service: "s",
                time: t(),
                include_content_sha256: false,
            },
        )
        .unwrap();
        assert!(signed.canonical_request.starts_with("POST\n/x\n\nhost:localhost:8080\n"));
        assert!(signed.canonical_request.contains("x-custom:a b\n"));
    }

    #[test]
    fn credentials_from_lookup() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |n: &str| pairs.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string())
        };
        let c = AwsCredentials::from_lookup(&env(&[("AWS_ACCESS_KEY_ID", "A"), ("AWS_SECRET_ACCESS_KEY", "S"), ("AWS_SESSION_TOKEN", "T")])).unwrap();
        assert_eq!((c.access_key_id.as_str(), c.secret_access_key.as_str(), c.session_token.as_deref()), ("A", "S", Some("T")));
        assert!(AwsCredentials::from_lookup(&env(&[("AWS_ACCESS_KEY_ID", "A")])).is_none());
        assert!(AwsCredentials::from_lookup(&env(&[("AWS_ACCESS_KEY_ID", ""), ("AWS_SECRET_ACCESS_KEY", "S")])).is_none());
    }
}
