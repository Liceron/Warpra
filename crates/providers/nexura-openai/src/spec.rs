//! Data-driven provider descriptions (`ProviderSpec`) for the OpenAI-compatible provider bulk.
//!
//! A [`ProviderSpec`] mirrors one entry of LiteLLM's `openai_like/providers.json` and adds the
//! fields needed by the providers LiteLLM implements as Python classes (per-provider URL
//! shapes, alternative auth schemes, supported-parameter allow-lists, embeddings routing).
//! Behaviour that is *applied* from a spec lives in [`crate::pipeline`] (request parameters and
//! messages) and [`OpenAIConfig::from_provider_spec`](crate::OpenAIConfig::from_provider_spec)
//! (credentials and base URL resolution).
//!
//! The data itself ships in two JSON files merged by [`ProviderCatalog::builtin`]:
//! `data/litellm_openai_like_providers.json` (vendored, LiteLLM, MIT) and
//! `data/nexura_openai_compatible_providers.json` (authored for this crate from the LiteLLM
//! provider classes).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use serde::de::Deserializer;
use serde::{Deserialize, Serialize};
use serde_json::Value;

const LITELLM_JSON: &str = include_str!("../data/litellm_openai_like_providers.json");
const NEXURA_JSON: &str = include_str!("../data/nexura_openai_compatible_providers.json");

/// LiteLLM's default OpenAI supported-parameter list (chat completions), without `user`
/// (LiteLLM only adds `user` for models in its OpenAI catalogue) and without `reasoning_effort`
/// (see [`ProviderSpec::supported_params`]).
pub const BASE_PARAMS: &[&str] = &[
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "max_tokens",
    "max_completion_tokens",
    "modalities",
    "prediction",
    "n",
    "presence_penalty",
    "seed",
    "stop",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "tools",
    "tool_choice",
    "function_call",
    "functions",
    "max_retries",
    "extra_headers",
    "parallel_tool_calls",
    "audio",
    "web_search_options",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "store",
    "response_format",
];

/// Parameters that are never reported as unsupported, even when the provider does not list them.
/// They are simply not forwarded when unlisted.
pub const EXEMPT_PARAMS: &[&str] = &["user", "stream_options", "stream", "max_retries"];

/// Parameters removed from the supported list when the model does not support function calling.
pub const TOOL_PARAMS: &[&str] = &["tools", "tool_choice", "function_call", "functions", "parallel_tool_calls"];

/// Body keys the pipeline treats as OpenAI parameters (checked, renamed, clamped). Any other
/// key of `GenerationRequest::extra` is merged into the body untouched.
pub const STANDARD_PARAMS: &[&str] = &[
    "frequency_penalty",
    "logit_bias",
    "logprobs",
    "top_logprobs",
    "max_tokens",
    "max_completion_tokens",
    "modalities",
    "prediction",
    "n",
    "presence_penalty",
    "seed",
    "stop",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "tools",
    "tool_choice",
    "function_call",
    "functions",
    "parallel_tool_calls",
    "audio",
    "web_search_options",
    "service_tier",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "store",
    "response_format",
    "reasoning_effort",
    "user",
    "verbosity",
    "background",
];

const KNOWN_FLAGS: &[&str] = &[
    "convert_content_list_to_string",
    "convert_text_content_list_to_string",
    "convert_text_content_list_to_string_no_separator",
    "round_reasoning_effort_to_declared_levels",
    "force_store_false",
    "web_search_requests_from_tool_usage",
    "preserve_cache_control",
    "reads_prompt_cache_breakpoint",
    "rejects_json_object_response_format",
];

/// One string or a list of strings in the JSON data.
fn one_or_many<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum V {
        One(String),
        Many(Vec<String>),
    }
    Ok(match V::deserialize(d)? {
        V::One(s) => vec![s],
        V::Many(v) => v,
    })
}

/// Which LiteLLM config base class the provider derives from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseClass {
    /// `OpenAIGPTConfig`: parameters are forwarded unchanged (no implicit rename).
    #[default]
    OpenaiGpt,
    /// `OpenAILikeChatConfig`: additionally renames `max_completion_tokens` to `max_tokens`.
    OpenaiLike,
}

/// How the API key is attached to requests of a spec provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecAuth {
    /// `Authorization: Bearer <key>`.
    #[default]
    Bearer,
    /// `Authorization: Token <key>` (oobabooga).
    Token,
    /// The raw key in the header named by [`ProviderSpec::auth_header`].
    ApiKeyHeader,
    /// Azure AI Foundry: `api-key: <key>` on Azure OpenAI / Foundry hosts, Bearer elsewhere.
    AzureAi,
    /// Snowflake Cortex: Bearer plus `X-Snowflake-Authorization-Token-Type` (`pat/` prefix = PAT).
    Snowflake,
}

/// How the chat URL is built from the resolved base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum UrlStyle {
    /// `ensure_api_route`: the route is appended unless the base already ends with it.
    #[default]
    Standard,
    /// The resolved base already is the full chat URL (DataRobot).
    Verbatim,
    /// Azure AI Foundry URL rules (`/openai/v1`, `/models`, deployments, `api-version`).
    AzureAi,
}

/// Request-constraint knobs of a provider.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Constraints {
    /// Temperatures above this are clamped down to it.
    pub temperature_max: Option<f64>,
    /// Temperatures below this are clamped up to it.
    pub temperature_min: Option<f64>,
    /// When `n > 1` and the temperature is below this, it is raised to this value.
    pub temperature_min_with_n_gt_1: Option<f64>,
    /// Messages route: keep Anthropic `cache_control.ttl` (not used by chat completions).
    pub cache_control_ttl: bool,
}

/// Catalogue defaults used when no model catalogue is available.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct ProviderInfo {
    /// `Some(false)` removes the tool parameters from the supported list.
    pub supports_function_calling: Option<bool>,
    /// Informational (reasoning models); `reasoning_effort` is forwarded regardless.
    pub supports_reasoning: Option<bool>,
}

/// Dedicated-deployment base URLs selected by the shape of the model id (Baseten).
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelIdBase {
    /// The model id must be exactly this many ASCII alphanumeric characters.
    pub len: usize,
    /// Base URL; `{model}` is replaced by the id.
    pub template: String,
}

/// Rewrites the resolved base for dotted model names (Databricks AI gateway).
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DottedModelRewrite {
    /// Applies when the model name has at least this many dots.
    pub min_dots: usize,
    /// Base suffix that is replaced (when absent and the path is empty, `to_suffix` is appended).
    pub from_suffix: String,
    /// Replacement suffix.
    pub to_suffix: String,
}

/// Merged `special_handling` flags for one model (see spec section 2.2).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecialHandling {
    /// Every content list becomes the concatenation of its text parts (no separator).
    pub convert_content_list_to_string: bool,
    /// A text-only content list is joined with newlines; lists with other parts are kept.
    pub convert_text_content_list_to_string: bool,
    /// Like the previous flag but joined without a separator (ModelScope).
    pub convert_text_content_list_to_string_no_separator: bool,
    /// Round `reasoning_effort` to the nearest declared level.
    pub round_reasoning_effort_to_declared_levels: bool,
    /// Responses requests always send `store=false`.
    pub force_store_false: bool,
    /// Response-side usage bookkeeping (not applied by this crate).
    pub web_search_requests_from_tool_usage: bool,
    /// Keep `cache_control` blocks (not modelled).
    pub preserve_cache_control: bool,
    /// Prompt-cache breakpoints are understood (not modelled).
    pub reads_prompt_cache_breakpoint: bool,
    /// Under drop_params, `response_format={"type":"json_object"}` is removed.
    pub rejects_json_object_response_format: bool,
}

impl SpecialHandling {
    fn from_map(m: &BTreeMap<String, bool>) -> Self {
        let g = |k: &str| m.get(k).copied().unwrap_or(false);
        Self {
            convert_content_list_to_string: g("convert_content_list_to_string"),
            convert_text_content_list_to_string: g("convert_text_content_list_to_string"),
            convert_text_content_list_to_string_no_separator: g("convert_text_content_list_to_string_no_separator"),
            round_reasoning_effort_to_declared_levels: g("round_reasoning_effort_to_declared_levels"),
            force_store_false: g("force_store_false"),
            web_search_requests_from_tool_usage: g("web_search_requests_from_tool_usage"),
            preserve_cache_control: g("preserve_cache_control"),
            reads_prompt_cache_breakpoint: g("reads_prompt_cache_breakpoint"),
            rejects_json_object_response_format: g("rejects_json_object_response_format"),
        }
    }
}

/// Exact model name or `prefix/*` glob match, as LiteLLM's `_matching_model_key`.
pub fn matching_model_key<'a, V>(map: &'a BTreeMap<String, V>, model: &str) -> Option<&'a String> {
    if let Some((k, _)) = map.get_key_value(model) {
        return Some(k);
    }
    map.keys().find(|k| k.ends_with("/*") && model.starts_with(k.trim_end_matches('*')))
}

/// A description of one OpenAI-compatible provider. See the module docs and spec section 2.1.
///
/// Every field except `slug` is optional in the JSON data (`slug` is the key of the JSON object).
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct ProviderSpec {
    /// Provider prefix in `slug/model` (filled from the JSON object key).
    #[serde(skip)]
    pub slug: String,
    /// Alternative names that resolve to this spec.
    pub aliases: Vec<String>,
    /// Default base URL (may be empty when [`base_required`](Self::base_required) or a template is used).
    pub base_url: String,
    /// Base URL with `{ENV_VAR}` placeholders resolved from the environment; used when neither an
    /// explicit base nor a base env var is set (Cloudflare account id, Snowflake account id).
    pub base_url_template: Option<String>,
    /// Per-model base URLs (exact model name after the slug is stripped).
    #[serde(rename = "model_base_urls")]
    pub base_url_by_model: BTreeMap<String, String>,
    /// Dedicated-deployment base chosen by model-id shape.
    pub model_id_base: Option<ModelIdBase>,
    /// Base rewrite for dotted model names.
    pub dotted_model_rewrite: Option<DottedModelRewrite>,
    /// `from -> to` suffix rewrites applied to the resolved base (Cloudflare `/ai/run` to `/ai/v1`).
    pub base_suffix_rewrites: BTreeMap<String, String>,
    /// Path appended when the resolved base has no path at all (`/serving-endpoints`, `/api/paas/v4`).
    pub default_path: Option<String>,
    /// True when the provider has no usable default and the caller must supply a base.
    pub base_required: bool,
    /// Environment variables holding the API key, in precedence order.
    #[serde(deserialize_with = "one_or_many")]
    pub api_key_env: Vec<String>,
    /// Environment variables holding the base URL, in precedence order.
    #[serde(deserialize_with = "one_or_many")]
    pub api_base_env: Vec<String>,
    /// Key used when none is found (local servers such as `fake-api-key`).
    pub default_api_key: Option<String>,
    /// True when the default key is a placeholder that must not be sent (hosted vLLM).
    pub omit_default_api_key: bool,
    /// Whether a missing key is an error. Default: true unless a default key exists.
    pub api_key_required: Option<bool>,
    /// True when environment keys are only used with the default base (never with a caller-supplied
    /// base), so a key meant for one host cannot leak to another (Inception, Lemonade, Nadir).
    pub env_key_requires_default_base: bool,
    /// Auth scheme.
    pub auth: SpecAuth,
    /// Header name for [`SpecAuth::ApiKeyHeader`].
    pub auth_header: Option<String>,
    /// Static extra headers (attribution headers and the like).
    pub headers: BTreeMap<String, String>,
    /// `User-Agent` template with `{version}` and `{python}` placeholders.
    pub user_agent: Option<String>,
    /// LiteLLM base class.
    pub base_class: BaseClass,
    /// Parameter renames applied to every accepted parameter.
    pub param_mappings: BTreeMap<String, String>,
    /// Temperature and related constraints.
    pub constraints: Constraints,
    /// Provider-wide special handling flags.
    pub special_handling: BTreeMap<String, bool>,
    /// Per-model flag overrides (`model` or `prefix/*`).
    pub model_special_handling: BTreeMap<String, BTreeMap<String, bool>>,
    /// Parameters the provider rejects.
    pub unsupported_params: Vec<String>,
    /// Parameters added to the supported list.
    pub extra_supported_params: Vec<String>,
    /// Allow-list replacing the base list (providers that implement their own list).
    pub supported_params: Option<Vec<String>>,
    /// Per-model allow-lists (`model` or `prefix/*`), taking precedence over `supported_params`.
    pub model_supported_params: BTreeMap<String, Vec<String>>,
    /// Parameter value restrictions; a value outside the list is an error (or dropped).
    pub accepted_values: BTreeMap<String, Vec<Value>>,
    /// Per-model waivers of `accepted_values` restrictions.
    pub model_unrestricted_params: BTreeMap<String, Vec<String>>,
    /// Same idea for the Responses route.
    pub responses_unsupported_params: Vec<String>,
    /// Endpoints beyond chat that the provider serves natively.
    pub supported_endpoints: Vec<String>,
    /// Per-model native endpoint.
    pub model_supported_endpoints: BTreeMap<String, Vec<String>>,
    /// Catalogue defaults.
    pub provider_info: ProviderInfo,
    /// Declared reasoning levels (for [`SpecialHandling::round_reasoning_effort_to_declared_levels`]).
    pub reasoning_effort_levels: Vec<String>,
    /// Chat route relative to the base (default `chat/completions`).
    pub chat_path: Option<String>,
    /// Chat route used instead of `chat_path` when the base differs from `base_url` (Gradient AI agents).
    pub custom_base_chat_path: Option<String>,
    /// URL building style.
    pub url_style: UrlStyle,
    /// True when the provider serves OpenAI-shaped `/embeddings`.
    pub embeddings: bool,
    /// Embeddings route relative to the base (default `embeddings`).
    pub embeddings_path: Option<String>,
    /// Embedding parameters the provider rejects (`dimensions`, ...).
    pub embedding_unsupported_params: Vec<String>,
    /// True when the provider serves OpenAI-shaped `POST {base}/images/generations` (and `/images/edits`).
    pub images: bool,
    /// True when the provider serves OpenAI-shaped `POST {base}/audio/speech`.
    pub speech: bool,
    /// True when the provider serves OpenAI-shaped `/audio/transcriptions` (and `/audio/translations`).
    pub transcription: bool,
    /// True when the provider serves OpenAI-shaped `POST {base}/moderations`.
    pub moderation: bool,
    /// Environment variables for the `api-version` query value (Azure AI).
    #[serde(deserialize_with = "one_or_many")]
    pub api_version_env: Vec<String>,
    /// Free-form notes (verification status, deviations).
    pub notes: Option<String>,
}

impl ProviderSpec {
    /// Special-handling flags for `model` (provider-wide flags overlaid with the matching
    /// per-model entry).
    pub fn special_handling_for(&self, model: &str) -> SpecialHandling {
        let mut flags = self.special_handling.clone();
        if let Some(k) = matching_model_key(&self.model_special_handling, model) {
            for (name, v) in &self.model_special_handling[k] {
                flags.insert(name.clone(), *v);
            }
        }
        SpecialHandling::from_map(&flags)
    }

    /// `accepted_values` for `model`, minus the parameters waived for it.
    pub fn accepted_values_for(&self, model: &str) -> BTreeMap<&str, &Vec<Value>> {
        let waived: &[String] = matching_model_key(&self.model_unrestricted_params, model)
            .map(|k| self.model_unrestricted_params[k].as_slice())
            .unwrap_or(&[]);
        self.accepted_values.iter().filter(|(p, _)| !waived.contains(p)).map(|(p, v)| (p.as_str(), v)).collect()
    }

    /// The supported chat parameter set for `model`: the allow-list (or the base list plus
    /// `reasoning_effort`), minus `unsupported_params`, plus `extra_supported_params`, minus the
    /// tool parameters when the provider declares no function calling.
    ///
    /// LiteLLM consults a per-model catalogue for tools and reasoning; without one, tools and
    /// `reasoning_effort` are assumed supported unless the spec says otherwise.
    pub fn supported_params(&self, model: &str) -> BTreeSet<String> {
        let list: Vec<String> = match matching_model_key(&self.model_supported_params, model) {
            Some(k) => self.model_supported_params[k].clone(),
            None => match &self.supported_params {
                Some(l) => l.clone(),
                None => BASE_PARAMS.iter().map(|s| s.to_string()).chain(std::iter::once("reasoning_effort".to_string())).collect(),
            },
        };
        let mut set: BTreeSet<String> = list.into_iter().filter(|p| !self.unsupported_params.contains(p)).collect();
        set.extend(self.extra_supported_params.iter().cloned());
        if self.provider_info.supports_function_calling == Some(false) {
            for p in TOOL_PARAMS {
                set.remove(*p);
            }
        }
        set
    }

    /// Whether the provider natively serves `endpoint` (`/v1/embeddings`, `/v1/responses`, ...)
    /// for `model`. `/v1/chat/completions` is always served.
    pub fn serves_endpoint(&self, model: &str, endpoint: &str) -> bool {
        if endpoint == "/v1/chat/completions" {
            return true;
        }
        match matching_model_key(&self.model_supported_endpoints, model) {
            Some(k) => self.model_supported_endpoints[k].iter().any(|e| e == endpoint),
            None => self.supported_endpoints.iter().any(|e| e == endpoint),
        }
    }

    /// Check the invariants every shipped row must satisfy. Returns a description of the first violation.
    pub fn validate(&self) -> Result<(), String> {
        let slug = &self.slug;
        if slug.trim().is_empty() || slug.contains('/') || slug.contains(char::is_whitespace) {
            return Err(format!("invalid slug '{slug}'"));
        }
        if self.base_url.trim().is_empty() && self.base_url_template.is_none() && !self.base_required && self.api_base_env.is_empty() {
            return Err(format!("{slug}: needs a base URL, a template, base_required or an api_base_env"));
        }
        if self.base_required && self.api_base_env.is_empty() {
            return Err(format!("{slug}: base_required needs an api_base_env"));
        }
        if !(self.base_url.is_empty() || self.base_url.starts_with("https://") || self.base_url.starts_with("http://")) {
            return Err(format!("{slug}: base_url must be http(s)"));
        }
        if self.api_key_env.is_empty() && self.default_api_key.is_none() && self.api_key_required != Some(false) {
            return Err(format!("{slug}: no api_key_env, default key, or api_key_required=false"));
        }
        if self.auth == SpecAuth::ApiKeyHeader && self.auth_header.is_none() {
            return Err(format!("{slug}: auth=api_key_header needs auth_header"));
        }
        let flag_maps = std::iter::once(&self.special_handling).chain(self.model_special_handling.values());
        for m in flag_maps {
            if let Some(k) = m.keys().find(|k| !KNOWN_FLAGS.contains(&k.as_str())) {
                return Err(format!("{slug}: unknown special_handling flag '{k}'"));
            }
        }
        if let Some(t) = &self.base_url_template {
            if !t.contains('{') {
                return Err(format!("{slug}: base_url_template has no placeholder"));
            }
        }
        for (k, v) in &self.param_mappings {
            if k.is_empty() || v.is_empty() {
                return Err(format!("{slug}: empty param mapping"));
            }
        }
        Ok(())
    }

    /// Every name (slug first, then aliases) this spec answers to.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.slug.as_str()).chain(self.aliases.iter().map(String::as_str))
    }
}

/// All known provider specs, indexed by slug and alias.
#[derive(Debug, Clone)]
pub struct ProviderCatalog {
    specs: Vec<ProviderSpec>,
    index: BTreeMap<String, usize>,
}

impl ProviderCatalog {
    /// The built-in catalogue: the vendored LiteLLM JSON providers merged with the providers
    /// described in `data/nexura_openai_compatible_providers.json`. Parsed once.
    ///
    /// # Panics
    /// Only when the compiled-in data is malformed; the crate's table test guards against that.
    pub fn builtin() -> &'static ProviderCatalog {
        static CATALOG: OnceLock<ProviderCatalog> = OnceLock::new();
        CATALOG.get_or_init(|| ProviderCatalog::from_json_sources(&[LITELLM_JSON, NEXURA_JSON]).expect("built-in provider data is valid"))
    }

    /// Build a catalogue from JSON documents (`{ "slug": { ...spec... }, ... }`).
    ///
    /// A document may carry a `"$overlays"` object: `{ "slug": { field: value } }` replaces
    /// individual fields of a spec defined in an earlier document (used to complete a vendored
    /// row, e.g. the Python-class parameter rules of `sail`). Duplicate slugs or aliases are errors.
    pub fn from_json_sources(sources: &[&str]) -> Result<Self, String> {
        let mut rows: Vec<(String, Value)> = Vec::new();
        for (i, src) in sources.iter().enumerate() {
            let doc: serde_json::Map<String, Value> = serde_json::from_str(src).map_err(|e| format!("document {i}: {e}"))?;
            for (slug, v) in doc {
                if slug == "$overlays" {
                    let ov = v.as_object().ok_or("$overlays must be an object")?;
                    for (os, patch) in ov {
                        let patch = patch.as_object().ok_or_else(|| format!("overlay {os} must be an object"))?;
                        let row = rows.iter_mut().find(|(s, _)| s == os).ok_or_else(|| format!("overlay for unknown slug '{os}'"))?;
                        let obj = row.1.as_object_mut().ok_or("row must be an object")?;
                        for (k, pv) in patch {
                            obj.insert(k.clone(), pv.clone());
                        }
                    }
                    continue;
                }
                if rows.iter().any(|(s, _)| *s == slug) {
                    return Err(format!("duplicate slug '{slug}'"));
                }
                rows.push((slug, v));
            }
        }
        let mut specs = Vec::with_capacity(rows.len());
        for (slug, v) in rows {
            let mut spec: ProviderSpec = serde_json::from_value(v).map_err(|e| format!("{slug}: {e}"))?;
            spec.slug = slug;
            if spec.supported_endpoints.iter().any(|e| e == "/v1/embeddings") {
                spec.embeddings = true;
            }
            spec.validate()?;
            specs.push(spec);
        }
        let mut index = BTreeMap::new();
        for (i, s) in specs.iter().enumerate() {
            for name in s.names() {
                if index.insert(name.to_string(), i).is_some() {
                    return Err(format!("duplicate slug or alias '{name}'"));
                }
            }
        }
        Ok(Self { specs, index })
    }

    /// Look a provider up by slug or alias.
    pub fn get(&self, name: &str) -> Option<&ProviderSpec> {
        self.index.get(name).map(|&i| &self.specs[i])
    }

    /// Every spec, in catalogue order (vendored LiteLLM rows first).
    pub fn list(&self) -> &[ProviderSpec] {
        &self.specs
    }

    /// Iterate over every spec.
    pub fn iter(&self) -> std::slice::Iter<'_, ProviderSpec> {
        self.specs.iter()
    }

    /// Number of providers (aliases are not counted).
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// True when the catalogue is empty.
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }
}

impl<'a> IntoIterator for &'a ProviderCatalog {
    type Item = &'a ProviderSpec;
    type IntoIter = std::slice::Iter<'a, ProviderSpec>;
    fn into_iter(self) -> Self::IntoIter {
        self.specs.iter()
    }
}
