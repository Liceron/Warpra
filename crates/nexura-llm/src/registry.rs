//! Model-string parsing and a registry of provider constructors (`init_chat_model`).
//!
//! This crate knows no concrete providers: provider crates (or an umbrella crate) register their
//! constructors, then application code calls [`init_chat_model`] with `"provider:model"` strings.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use nexura_core::{ChatModel, EmbeddingModel, ImageModel, ModerationModel, NexuraError, RerankModel, Result, SpeechModel, TranscriptionModel};
use parking_lot::RwLock;
use serde_json::Value;

use crate::fake::{FakeChatModel, FakeEmbeddings};
use crate::fake_media::{FakeImageModel, FakeModerationModel, FakeSpeechModel, FakeTranscriptionModel};
use crate::settings::ModelSettings;

/// Provider-neutral construction options passed to every factory.
#[derive(Clone, Default)]
pub struct ProviderOptions {
    /// API key (otherwise the provider reads its usual environment variable). Never printed by `Debug`.
    pub api_key: Option<String>,
    /// Override the API base URL (proxies, local servers, Azure-style endpoints).
    pub base_url: Option<String>,
    /// Default request timeout.
    pub timeout: Option<Duration>,
    /// Extra HTTP headers.
    pub headers: BTreeMap<String, String>,
    /// Default generation settings.
    pub settings: ModelSettings,
    /// Provider-specific options (organisation id, region, API version, embedding dimensions, ...).
    pub extra: BTreeMap<String, Value>,
}

impl std::fmt::Debug for ProviderOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderOptions")
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("base_url", &self.base_url)
            .field("timeout", &self.timeout)
            .field("headers", &self.headers.keys().collect::<Vec<_>>())
            .field("settings", &self.settings)
            .field("extra", &self.extra)
            .finish()
    }
}

impl ProviderOptions {
    /// Default options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the API key.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Set the base URL.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Set the default timeout.
    pub fn timeout(mut self, t: Duration) -> Self {
        self.timeout = Some(t);
        self
    }

    /// Add a header.
    pub fn header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.headers.insert(k.into(), v.into());
        self
    }

    /// Set default generation settings.
    pub fn settings(mut self, s: ModelSettings) -> Self {
        self.settings = s;
        self
    }

    /// Set a provider-specific option.
    pub fn extra(mut self, k: impl Into<String>, v: Value) -> Self {
        self.extra.insert(k.into(), v);
        self
    }
}

/// A parsed `"provider:model"` string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    /// Lower-cased provider name.
    pub provider: String,
    /// Model name exactly as written after the first colon (it may itself contain colons, as in
    /// `ollama:llama3:8b`).
    pub model: String,
}

impl std::fmt::Display for ModelSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.provider, self.model)
    }
}

/// Split `"provider:model"` at the first colon. Both parts must be non-empty.
pub fn parse_model_string(spec: &str) -> Result<ModelSpec> {
    let spec = spec.trim();
    match spec.split_once(':') {
        Some((p, m)) if !p.trim().is_empty() && !m.trim().is_empty() => {
            Ok(ModelSpec { provider: p.trim().to_ascii_lowercase(), model: m.trim().to_string() })
        }
        _ => Err(NexuraError::validation(format!("Unknown model '{spec}'. Use 'provider:model', e.g. 'openai:gpt-4o'."))),
    }
}

/// Builds a chat model for `(model name, options)`.
pub type ChatModelFactory = Arc<dyn Fn(&str, &ProviderOptions) -> Result<Arc<dyn ChatModel>> + Send + Sync>;
/// Builds an embedding model for `(model name, options)`.
pub type EmbeddingModelFactory = Arc<dyn Fn(&str, &ProviderOptions) -> Result<Arc<dyn EmbeddingModel>> + Send + Sync>;
/// Builds a rerank model for `(model name, options)`.
pub type RerankModelFactory = Arc<dyn Fn(&str, &ProviderOptions) -> Result<Arc<dyn RerankModel>> + Send + Sync>;
/// Builds an image model for `(model name, options)`.
pub type ImageModelFactory = Arc<dyn Fn(&str, &ProviderOptions) -> Result<Arc<dyn ImageModel>> + Send + Sync>;
/// Builds a text-to-speech model for `(model name, options)`.
pub type SpeechModelFactory = Arc<dyn Fn(&str, &ProviderOptions) -> Result<Arc<dyn SpeechModel>> + Send + Sync>;
/// Builds a speech-to-text model for `(model name, options)`.
pub type TranscriptionModelFactory = Arc<dyn Fn(&str, &ProviderOptions) -> Result<Arc<dyn TranscriptionModel>> + Send + Sync>;
/// Builds a moderation model for `(model name, options)`.
pub type ModerationModelFactory = Arc<dyn Fn(&str, &ProviderOptions) -> Result<Arc<dyn ModerationModel>> + Send + Sync>;

#[derive(Default)]
struct Inner {
    chat: HashMap<String, ChatModelFactory>,
    embed: HashMap<String, EmbeddingModelFactory>,
    rerank: HashMap<String, RerankModelFactory>,
    image: HashMap<String, ImageModelFactory>,
    speech: HashMap<String, SpeechModelFactory>,
    transcription: HashMap<String, TranscriptionModelFactory>,
    moderation: HashMap<String, ModerationModelFactory>,
    aliases: HashMap<String, String>,
}

/// Generates `register_*`, `*_providers` and `init_*_model` for one model kind.
macro_rules! media_kind {
    ($register:ident, $list:ident, $init:ident, $field:ident, $factory:ty, $trait:ident, $kind:literal) => {
        #[doc = concat!("Register (or replace) the ", $kind, " constructor of `provider`.")]
        pub fn $register(&self, provider: &str, factory: $factory) -> bool {
            self.inner.write().$field.insert(provider.trim().to_ascii_lowercase(), factory).is_some()
        }

        #[doc = concat!("Registered ", $kind, " providers, sorted.")]
        pub fn $list(&self) -> Vec<String> {
            let mut v: Vec<String> = self.inner.read().$field.keys().cloned().collect();
            v.sort();
            v
        }

        #[doc = concat!("Build a ", $kind, " model from `\"provider:model\"`.")]
        pub fn $init(&self, spec: &str, opts: &ProviderOptions) -> Result<Arc<dyn $trait>> {
            let parsed = parse_model_string(spec)?;
            let factory = {
                let g = self.inner.read();
                let key = Self::resolve(&g, &parsed.provider);
                g.$field.get(&key).cloned()
            };
            match factory {
                Some(f) => f(&parsed.model, opts),
                None => Err(self.unknown_provider($kind, &parsed.provider)),
            }
        }
    };
}

/// A registry mapping provider names to model constructors.
///
/// ```
/// use std::sync::Arc;
/// use nexura_llm::{ModelRegistry, ProviderOptions};
/// use nexura_llm::fake::FakeChatModel;
///
/// let registry = ModelRegistry::new();
/// registry.register("acme", Arc::new(|model, _opts| Ok(Arc::new(FakeChatModel::always("hi").with_model_id(model)) as _)));
/// let m = registry.init_chat_model("acme:turbo-1", &ProviderOptions::new()).unwrap();
/// assert_eq!(nexura_core::ChatModel::model_id(&*m), "turbo-1");
/// ```
#[derive(Default)]
pub struct ModelRegistry {
    inner: RwLock<Inner>,
}

impl ModelRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry that already knows the offline `fake` provider (and the bare spec `test`).
    pub fn with_builtins() -> Self {
        let r = Self::new();
        r.register(
            "fake",
            Arc::new(|model, _| Ok(Arc::new(FakeChatModel::always("Hello from the offline test model.").with_model_id(model)) as Arc<dyn ChatModel>)),
        );
        r.register_embeddings(
            "fake",
            Arc::new(|model, opts| {
                let dims = opts.extra.get("dimensions").and_then(Value::as_u64).unwrap_or(128) as usize;
                Ok(Arc::new(FakeEmbeddings::new(dims).with_model_id(model)) as Arc<dyn EmbeddingModel>)
            }),
        );
        r.register_image("fake", Arc::new(|model, _| Ok(Arc::new(FakeImageModel::new(model)) as Arc<dyn ImageModel>)));
        r.register_speech("fake", Arc::new(|model, _| Ok(Arc::new(FakeSpeechModel::new(model)) as Arc<dyn SpeechModel>)));
        r.register_transcription("fake", Arc::new(|model, _| Ok(Arc::new(FakeTranscriptionModel::new(model)) as Arc<dyn TranscriptionModel>)));
        r.register_moderation("fake", Arc::new(|model, _| Ok(Arc::new(FakeModerationModel::new(model)) as Arc<dyn ModerationModel>)));
        r
    }

    /// Register (or replace) the chat constructor of `provider`. Returns true if one was replaced.
    pub fn register(&self, provider: &str, factory: ChatModelFactory) -> bool {
        self.inner.write().chat.insert(provider.trim().to_ascii_lowercase(), factory).is_some()
    }

    /// Register (or replace) the embedding constructor of `provider`.
    pub fn register_embeddings(&self, provider: &str, factory: EmbeddingModelFactory) -> bool {
        self.inner.write().embed.insert(provider.trim().to_ascii_lowercase(), factory).is_some()
    }

    /// Register (or replace) the rerank constructor of `provider`.
    pub fn register_rerank(&self, provider: &str, factory: RerankModelFactory) -> bool {
        self.inner.write().rerank.insert(provider.trim().to_ascii_lowercase(), factory).is_some()
    }

    /// Make `alias` resolve to `target` (for example `google` to `gemini`).
    pub fn alias(&self, alias: &str, target: &str) {
        self.inner.write().aliases.insert(alias.trim().to_ascii_lowercase(), target.trim().to_ascii_lowercase());
    }

    /// Registered chat providers (aliases included), sorted.
    pub fn providers(&self) -> Vec<String> {
        let g = self.inner.read();
        let mut v: Vec<String> = g.chat.keys().cloned().chain(g.aliases.keys().cloned()).collect();
        v.sort();
        v.dedup();
        v
    }

    /// Registered embedding providers, sorted.
    pub fn embedding_providers(&self) -> Vec<String> {
        let mut v: Vec<String> = self.inner.read().embed.keys().cloned().collect();
        v.sort();
        v
    }

    /// Registered rerank providers, sorted.
    pub fn rerank_providers(&self) -> Vec<String> {
        let mut v: Vec<String> = self.inner.read().rerank.keys().cloned().collect();
        v.sort();
        v
    }

    fn resolve(g: &Inner, provider: &str) -> String {
        g.aliases.get(provider).cloned().unwrap_or_else(|| provider.to_string())
    }

    /// Build a chat model from `"provider:model"` (or the bare spec `test`).
    pub fn init_chat_model(&self, spec: &str, opts: &ProviderOptions) -> Result<Arc<dyn ChatModel>> {
        let spec = if spec.trim() == "test" { "fake:test" } else { spec };
        let parsed = parse_model_string(spec)?;
        let factory = {
            let g = self.inner.read();
            let key = Self::resolve(&g, &parsed.provider);
            g.chat.get(&key).cloned()
        };
        match factory {
            Some(f) => f(&parsed.model, opts),
            None => Err(self.unknown_provider("chat", &parsed.provider)),
        }
    }

    /// Build an embedding model from `"provider:model"`.
    pub fn init_embedding_model(&self, spec: &str, opts: &ProviderOptions) -> Result<Arc<dyn EmbeddingModel>> {
        let parsed = parse_model_string(spec)?;
        let factory = {
            let g = self.inner.read();
            let key = Self::resolve(&g, &parsed.provider);
            g.embed.get(&key).cloned()
        };
        match factory {
            Some(f) => f(&parsed.model, opts),
            None => Err(self.unknown_provider("embedding", &parsed.provider)),
        }
    }

    /// Build a rerank model from `"provider:model"`.
    pub fn init_rerank_model(&self, spec: &str, opts: &ProviderOptions) -> Result<Arc<dyn RerankModel>> {
        let parsed = parse_model_string(spec)?;
        let factory = {
            let g = self.inner.read();
            let key = Self::resolve(&g, &parsed.provider);
            g.rerank.get(&key).cloned()
        };
        match factory {
            Some(f) => f(&parsed.model, opts),
            None => Err(self.unknown_provider("rerank", &parsed.provider)),
        }
    }

    media_kind!(register_image, image_providers, init_image_model, image, ImageModelFactory, ImageModel, "image");
    media_kind!(register_speech, speech_providers, init_speech_model, speech, SpeechModelFactory, SpeechModel, "speech");
    media_kind!(
        register_transcription,
        transcription_providers,
        init_transcription_model,
        transcription,
        TranscriptionModelFactory,
        TranscriptionModel,
        "transcription"
    );
    media_kind!(register_moderation, moderation_providers, init_moderation_model, moderation, ModerationModelFactory, ModerationModel, "moderation");

    fn unknown_provider(&self, kind: &str, provider: &str) -> NexuraError {
        let known = match kind {
            "chat" => self.providers(),
            "rerank" => self.rerank_providers(),
            "image" => self.image_providers(),
            "speech" => self.speech_providers(),
            "transcription" => self.transcription_providers(),
            "moderation" => self.moderation_providers(),
            _ => self.embedding_providers(),
        };
        let list = if known.is_empty() { "none registered".to_string() } else { known.join(", ") };
        NexuraError::validation(format!(
            "No {kind} provider '{provider}' is registered (registered: {list}). Provider crates register themselves with ModelRegistry::register."
        ))
    }
}

/// The process-wide registry used by [`init_chat_model`] (starts with the `fake` provider only).
pub fn default_registry() -> &'static ModelRegistry {
    static REG: OnceLock<ModelRegistry> = OnceLock::new();
    REG.get_or_init(ModelRegistry::with_builtins)
}

/// Build a chat model through the [`default_registry`].
pub fn init_chat_model(spec: &str, opts: &ProviderOptions) -> Result<Arc<dyn ChatModel>> {
    default_registry().init_chat_model(spec, opts)
}

/// Build an embedding model through the [`default_registry`].
pub fn init_embedding_model(spec: &str, opts: &ProviderOptions) -> Result<Arc<dyn EmbeddingModel>> {
    default_registry().init_embedding_model(spec, opts)
}

/// Build a rerank model through the [`default_registry`].
pub fn init_rerank_model(spec: &str, opts: &ProviderOptions) -> Result<Arc<dyn RerankModel>> {
    default_registry().init_rerank_model(spec, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexura_core::{ExecutionContext, GenerationRequest, Message};
    use parking_lot::Mutex;

    struct ConstRerank(String);

    #[async_trait::async_trait]
    impl RerankModel for ConstRerank {
        fn model_id(&self) -> &str {
            &self.0
        }
        async fn rerank(&self, r: nexura_core::RerankRequest, _: &ExecutionContext) -> Result<nexura_core::RerankResult> {
            let results = (0..r.documents.len())
                .map(|i| nexura_core::RerankHit { index: i, relevance_score: i as f32, document: None })
                .collect();
            Ok(nexura_core::RerankResult { results, ..Default::default() }.normalize(r.documents.len(), r.top_n))
        }
    }

    #[tokio::test]
    async fn builtin_fake_media_models_resolve() {
        let reg = ModelRegistry::with_builtins();
        let o = ProviderOptions::new();
        assert_eq!(reg.init_image_model("fake:img", &o).unwrap().model_id(), "img");
        assert_eq!(reg.init_speech_model("fake:tts", &o).unwrap().model_id(), "tts");
        assert_eq!(reg.init_transcription_model("fake:stt", &o).unwrap().model_id(), "stt");
        assert_eq!(reg.init_moderation_model("fake:mod", &o).unwrap().model_id(), "mod");
        assert_eq!(reg.moderation_providers(), vec!["fake".to_string()]);
        let err = reg.init_speech_model("nope:x", &o).err().unwrap().to_string();
        assert!(err.contains("No speech provider 'nope'") && err.contains("fake"), "{err}");
    }

    #[tokio::test]
    async fn rerank_registration_alias_and_unknown() {
        let reg = ModelRegistry::new();
        assert!(!reg.register_rerank("acme", Arc::new(|m, _| Ok(Arc::new(ConstRerank(m.into())) as Arc<dyn RerankModel>))));
        reg.alias("acme_ai", "acme");
        let m = reg.init_rerank_model("acme_ai:rr-1", &ProviderOptions::new()).unwrap();
        assert_eq!(m.model_id(), "rr-1");
        let req = nexura_core::RerankRequest::new("q", vec!["a".into(), "b".into(), "c".into()]).with_top_n(2);
        let out = m.rerank(req, &ExecutionContext::new()).await.unwrap();
        assert_eq!(out.results.iter().map(|h| h.index).collect::<Vec<_>>(), vec![2, 1]);
        assert_eq!(reg.rerank_providers(), vec!["acme".to_string()]);
        let err = reg.init_rerank_model("nope:x", &ProviderOptions::new()).err().unwrap().to_string();
        assert!(err.contains("No rerank provider 'nope'") && err.contains("acme"), "{err}");
    }

    #[test]
    fn parse_model_strings() {
        let s = parse_model_string("openai:gpt-4o").unwrap();
        assert_eq!((s.provider.as_str(), s.model.as_str()), ("openai", "gpt-4o"));
        assert_eq!(s.to_string(), "openai:gpt-4o");
        let s = parse_model_string("  OpenAI : gpt-4o ").unwrap();
        assert_eq!((s.provider.as_str(), s.model.as_str()), ("openai", "gpt-4o"));
        let s = parse_model_string("ollama:llama3:8b").unwrap();
        assert_eq!(s.model, "llama3:8b");
        let s = parse_model_string("bedrock:anthropic.claude-3-5-sonnet-20240620-v1:0").unwrap();
        assert_eq!(s.model, "anthropic.claude-3-5-sonnet-20240620-v1:0");
        for bad in ["", "gpt-4o", ":gpt", "openai:", "  :  ", "test"] {
            assert!(parse_model_string(bad).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn register_and_init_passes_model_and_options() {
        let seen: Arc<Mutex<Vec<(String, ProviderOptions)>>> = Arc::default();
        let reg = ModelRegistry::new();
        let s2 = seen.clone();
        let replaced = reg.register(
            "Acme",
            Arc::new(move |model, opts| {
                s2.lock().push((model.to_string(), opts.clone()));
                Ok(Arc::new(FakeChatModel::always("x").with_model_id(model)) as Arc<dyn ChatModel>)
            }),
        );
        assert!(!replaced);
        let opts = ProviderOptions::new().api_key("sk-secret").base_url("http://localhost:1").extra("region", Value::from("eu"));
        let m = reg.init_chat_model("acme:turbo", &opts).unwrap();
        assert_eq!(m.model_id(), "turbo");
        let seen = seen.lock();
        assert_eq!(seen[0].0, "turbo");
        assert_eq!(seen[0].1.api_key.as_deref(), Some("sk-secret"));
        assert_eq!(seen[0].1.base_url.as_deref(), Some("http://localhost:1"));
        assert_eq!(seen[0].1.extra["region"], "eu");
    }

    #[test]
    fn unknown_provider_lists_registered_ones() {
        let reg = ModelRegistry::with_builtins();
        reg.register("zeta", Arc::new(|m, _| Ok(Arc::new(FakeChatModel::always("x").with_model_id(m)) as Arc<dyn ChatModel>)));
        let e = reg.init_chat_model("nope:model", &ProviderOptions::new()).err().unwrap();
        let msg = e.to_string();
        assert!(msg.contains("'nope'") && msg.contains("fake, zeta"), "{msg}");
        assert_eq!(e.code(), "VALIDATION_ERROR");
        assert!(ModelRegistry::new().init_chat_model("a:b", &ProviderOptions::new()).err().unwrap().to_string().contains("none registered"));
    }

    #[test]
    fn replacing_and_aliases() {
        let reg = ModelRegistry::new();
        let mk = |tag: &'static str| -> ChatModelFactory { Arc::new(move |_, _| Ok(Arc::new(FakeChatModel::always(tag).with_model_id(tag)) as Arc<dyn ChatModel>)) };
        assert!(!reg.register("gemini", mk("one")));
        assert!(reg.register("gemini", mk("two")));
        reg.alias("google", "gemini");
        assert_eq!(reg.init_chat_model("google:flash", &ProviderOptions::new()).unwrap().model_id(), "two");
        assert_eq!(reg.providers(), vec!["gemini", "google"]);
    }

    #[test]
    fn factory_errors_propagate() {
        let reg = ModelRegistry::new();
        reg.register("bad", Arc::new(|_, _| Err(NexuraError::Config("missing OPENAI_API_KEY".into()))));
        let e = reg.init_chat_model("bad:m", &ProviderOptions::new()).err().unwrap();
        assert!(matches!(e, NexuraError::Config(_)));
    }

    #[tokio::test]
    async fn builtin_fake_and_test_spec() {
        let reg = ModelRegistry::with_builtins();
        for spec in ["test", "fake:anything"] {
            let m = reg.init_chat_model(spec, &ProviderOptions::new()).unwrap();
            let r = m.generate(GenerationRequest::new(vec![Message::user("hi")]), &ExecutionContext::new()).await.unwrap();
            assert_eq!(r.message.text(), "Hello from the offline test model.");
        }
        let e = reg.init_embedding_model("fake:e", &ProviderOptions::new().extra("dimensions", Value::from(16))).unwrap();
        assert_eq!(e.dimensions(), Some(16));
        assert!(reg.init_embedding_model("nope:e", &ProviderOptions::new()).is_err());
    }

    #[test]
    fn global_registry_round_trip() {
        default_registry().register("global-test-provider", Arc::new(|m, _| Ok(Arc::new(FakeChatModel::always("g").with_model_id(m)) as Arc<dyn ChatModel>)));
        let m = init_chat_model("global-test-provider:m1", &ProviderOptions::new()).unwrap();
        assert_eq!(m.model_id(), "m1");
        assert!(init_chat_model("test", &ProviderOptions::new()).is_ok(), "builtins present");
        default_registry().register_embeddings("global-test-provider", Arc::new(|m, _| Ok(Arc::new(FakeEmbeddings::new(4).with_model_id(m)) as Arc<dyn EmbeddingModel>)));
        assert_eq!(init_embedding_model("global-test-provider:e", &ProviderOptions::new()).unwrap().dimensions(), Some(4));
    }

    #[test]
    fn options_debug_redacts_api_key() {
        let o = ProviderOptions::new().api_key("sk-very-secret").header("authorization", "Bearer abc");
        let d = format!("{o:?}");
        assert!(!d.contains("sk-very-secret") && !d.contains("Bearer abc"), "{d}");
        assert!(d.contains("<redacted>"));
    }
}
