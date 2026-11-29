//! Building an [`OpenAIConfig`] from a [`ProviderSpec`]: credential and base URL resolution with
//! LiteLLM's precedence, auth scheme selection and spec-mode URLs.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use nexura_core::{NexuraError, ProviderCapabilities, Result};

use crate::config::{AuthStyle, MaxTokensField, OpenAIConfig};
use crate::spec::{ProviderSpec, SpecAuth, UrlStyle};
use crate::urls;

/// Explicit overrides for [`OpenAIConfig::from_provider_spec_with`]. They win over the
/// environment, exactly like LiteLLM's per-call `api_key` / `api_base` / `api_version`.
#[derive(Debug, Clone, Default)]
pub struct SpecOptions {
    /// Explicit API key.
    pub api_key: Option<String>,
    /// Explicit base URL.
    pub api_base: Option<String>,
    /// Explicit `api-version` (Azure AI).
    pub api_version: Option<String>,
    /// Drop unsupported parameters instead of failing.
    pub drop_params: bool,
    /// Request timeout override.
    pub timeout: Option<Duration>,
}

fn non_empty(s: Option<String>) -> Option<String> {
    s.map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

/// Replace every `{NAME}` in `template` with the environment value, or report the missing names.
fn fill_template(template: &str, get: &dyn Fn(&str) -> Option<String>) -> std::result::Result<String, Vec<String>> {
    let mut out = String::new();
    let mut missing = Vec::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let Some(end) = rest[start..].find('}') else { break };
        let name = &rest[start + 1..start + end];
        match get(name) {
            Some(v) => out.push_str(v.trim_matches('/')),
            None => missing.push(name.to_string()),
        }
        rest = &rest[start + end + 1..];
    }
    out.push_str(rest);
    if missing.is_empty() {
        Ok(out)
    } else {
        Err(missing)
    }
}

fn is_alnum_len(model: &str, len: usize) -> bool {
    model.len() == len && model.chars().all(|c| c.is_ascii_alphanumeric())
}

impl OpenAIConfig {
    /// Build a config for `spec` and `model` (the model name with the provider prefix already
    /// stripped), resolving credentials from `lookup_env` with LiteLLM's precedence: the
    /// env lists in order, then the default. See [`from_provider_spec_with`](Self::from_provider_spec_with)
    /// to pass an explicit key or base.
    pub fn from_provider_spec(spec: &ProviderSpec, model: &str, lookup_env: impl Fn(&str) -> Option<String>) -> Result<Self> {
        Self::from_provider_spec_with(spec, model, SpecOptions::default(), lookup_env)
    }

    /// Like [`from_provider_spec`](Self::from_provider_spec) with explicit overrides.
    ///
    /// Precedence for the API key: `opts.api_key`, then the `api_key_env` list in order, then
    /// the spec's default key. For the base URL: `opts.api_base`, then the `api_base_env` list in
    /// order, then the per-model base (`model_base_urls`, dedicated-deployment ids), then the
    /// base template (account-id URLs) and finally `base_url`.
    ///
    /// Errors are [`NexuraError::Config`] and name the missing environment variables, never a value.
    pub fn from_provider_spec_with(
        spec: &ProviderSpec,
        model: &str,
        opts: SpecOptions,
        lookup_env: impl Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let get = |k: &str| non_empty(lookup_env(k));
        let slug = spec.slug.as_str();

        // API key.
        let explicit_base_given = non_empty(opts.api_base.clone()).is_some();
        let env_key = if spec.env_key_requires_default_base && explicit_base_given { None } else { spec.api_key_env.iter().find_map(|k| get(k)) };
        let mut api_key = non_empty(opts.api_key).or(env_key);
        if api_key.is_none() {
            if let Some(d) = &spec.default_api_key {
                api_key = (!spec.omit_default_api_key).then(|| d.clone());
            } else if spec.api_key_required.unwrap_or(true) {
                return Err(NexuraError::Config(format!("{slug}: API key not set; export {}", spec.api_key_env.join(" or "))));
            }
        }

        // Base URL.
        let explicit_base = non_empty(opts.api_base);
        let mut base = explicit_base.clone().or_else(|| spec.api_base_env.iter().find_map(|k| get(k)));
        if base.is_none() {
            base = spec.base_url_by_model.get(model).cloned();
        }
        if base.is_none() {
            if let Some(rule) = &spec.model_id_base {
                if is_alnum_len(model, rule.len) {
                    base = Some(rule.template.replace("{model}", model));
                }
            }
        }
        if base.is_none() {
            if let Some(t) = &spec.base_url_template {
                match fill_template(t, &get) {
                    Ok(b) => base = Some(b),
                    Err(missing) => {
                        if spec.base_url.is_empty() {
                            return Err(NexuraError::Config(format!(
                                "{slug}: base URL not set; export {} or pass an explicit base",
                                missing.join(" and ")
                            )));
                        }
                    }
                }
            }
        }
        let mut base = match base.or_else(|| (!spec.base_url.is_empty()).then(|| spec.base_url.clone())) {
            Some(b) => b,
            None => {
                return Err(NexuraError::Config(format!(
                    "{slug}: base URL not set; export {} or pass an explicit base",
                    if spec.api_base_env.is_empty() { "an API base".to_string() } else { spec.api_base_env.join(" or ") }
                )))
            }
        };
        if let Some(p) = &spec.default_path {
            if urls::has_empty_path(&base) {
                base = format!("{}{}", base.trim_end_matches('/'), p);
            }
        }
        for (from, to) in &spec.base_suffix_rewrites {
            let trimmed = base.trim_end_matches('/');
            if let Some(stem) = trimmed.strip_suffix(from.as_str()) {
                base = format!("{stem}{to}");
                break;
            }
        }
        if let Some(rw) = &spec.dotted_model_rewrite {
            if model.matches('.').count() >= rw.min_dots {
                let trimmed = base.trim_end_matches('/');
                if let Some(stem) = trimmed.strip_suffix(rw.from_suffix.as_str()) {
                    base = format!("{stem}{}", rw.to_suffix);
                } else if urls::has_empty_path(trimmed) {
                    base = format!("{trimmed}{}", rw.to_suffix);
                }
            }
        }
        let base_url = if spec.url_style == UrlStyle::Verbatim { base } else { base.trim_end_matches('/').to_string() };

        // Auth scheme and headers.
        let mut headers: BTreeMap<String, String> = spec.headers.clone();
        let mut auth = AuthStyle::Bearer;
        match spec.auth {
            SpecAuth::Bearer => {}
            SpecAuth::Token => auth = AuthStyle::Token,
            SpecAuth::ApiKeyHeader => {
                auth = AuthStyle::ApiKeyHeader(spec.auth_header.clone().unwrap_or_else(|| "api-key".into()));
            }
            SpecAuth::AzureAi => {
                if urls::azure_ai_uses_api_key_header(&base_url) {
                    auth = AuthStyle::AzureApiKey;
                }
            }
            SpecAuth::Snowflake => {
                let (key, kind) = match api_key.as_deref().and_then(|k| k.strip_prefix("pat/")) {
                    Some(pat) => (Some(pat.to_string()), "PROGRAMMATIC_ACCESS_TOKEN"),
                    None => (api_key.clone(), "KEYPAIR_JWT"),
                };
                api_key = key;
                headers.insert("X-Snowflake-Authorization-Token-Type".into(), kind.into());
            }
        }
        if let Some(ua) = &spec.user_agent {
            let value = get("LITELLM_USER_AGENT").unwrap_or_else(|| ua.replace("{version}", env!("CARGO_PKG_VERSION")).replace("{python}", "Rust"));
            headers.insert("User-Agent".into(), value);
        }

        let api_version = non_empty(opts.api_version).or_else(|| spec.api_version_env.iter().find_map(|k| get(k)));
        if spec.url_style == UrlStyle::AzureAi {
            // Validate the deployment segment now so `url()` can stay infallible.
            urls::azure_ai_chat_url(&base_url, api_version.as_deref(), model)?;
        }

        let mut capabilities = ProviderCapabilities::full_chat();
        capabilities.can_embed = spec.embeddings;

        Ok(Self {
            provider: slug.to_string(),
            base_url,
            api_key,
            organization: None,
            project: None,
            auth,
            azure: None,
            default_headers: headers,
            timeout: opts.timeout.or(Some(Duration::from_secs(120))),
            capabilities,
            max_tokens_field: MaxTokensField::MaxTokens,
            dropped_params: Vec::new(),
            spec: Some(Arc::new(spec.clone())),
            drop_params: opts.drop_params,
            reasoning_effort_levels: spec.reasoning_effort_levels.clone(),
            api_version,
        })
    }

    /// Enable or disable `drop_params`: with a spec attached, unsupported parameters (and values
    /// outside the provider's accepted values) are removed instead of failing the request.
    pub fn with_drop_params(mut self, drop: bool) -> Self {
        self.drop_params = drop;
        self
    }

    /// Declare the `reasoning_effort` levels the model accepts (used by specs that round the
    /// requested effort to a declared level, such as `sarvam`).
    pub fn with_reasoning_effort_levels(mut self, levels: Vec<String>) -> Self {
        self.reasoning_effort_levels = levels;
        self
    }

    /// Set the `api-version` query value used by Azure AI Foundry URLs.
    pub fn with_api_version(mut self, v: impl Into<String>) -> Self {
        self.api_version = Some(v.into());
        self
    }

    /// URL of `op` for a spec-backed config.
    pub(crate) fn spec_url(&self, spec: &ProviderSpec, op: &str, model: &str) -> String {
        match op {
            "chat/completions" => match spec.url_style {
                UrlStyle::Verbatim => self.base_url.clone(),
                UrlStyle::AzureAi => urls::azure_ai_chat_url(&self.base_url, self.api_version.as_deref(), model)
                    .unwrap_or_else(|_| urls::ensure_route(&self.base_url, "chat/completions")),
                UrlStyle::Standard => {
                    let custom = self.base_url.trim_end_matches('/') != spec.base_url.trim_end_matches('/');
                    let route = match (&spec.custom_base_chat_path, custom) {
                        (Some(p), true) => p.as_str(),
                        _ => spec.chat_path.as_deref().unwrap_or("chat/completions"),
                    };
                    urls::ensure_route(&self.base_url, route)
                }
            },
            "embeddings" => {
                let url = urls::ensure_route(&self.base_url, spec.embeddings_path.as_deref().unwrap_or("embeddings"));
                match (&self.api_version, spec.url_style) {
                    (Some(v), UrlStyle::AzureAi) if !url.contains("api-version=") => {
                        format!("{url}{}api-version={v}", if url.contains('?') { "&" } else { "?" })
                    }
                    _ => url,
                }
            }
            other => urls::ensure_route(&self.base_url, other),
        }
    }
}
