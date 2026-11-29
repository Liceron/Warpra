//! Model providers for declarative agents: OpenAI and OpenAI-compatible APIs, Anthropic, Gemini and
//! Vertex AI, Cohere, Amazon Bedrock and SageMaker, and Ollama, registered into a [`ModelRegistry`].
//! Compiled with the `providers` feature (on by default).
//!
//! Credentials and endpoints are read from the environment when a model is created, so the registry
//! can be built once at start-up. Explicit [`ProviderOptions`] (`api_key`, `base_url`, `timeout`,
//! `headers`, `extra["dimensions"]`) win over the environment.

use std::sync::Arc;

#[allow(unused_imports)]
use nexura_core::{ChatModel, EmbeddingModel, ImageModel, ModerationModel, NexuraError, RerankModel, Result, SpeechModel, TranscriptionModel};
use nexura_llm::{ModelRegistry, ProviderOptions};

/// Environment lookup used to resolve credentials and endpoints.
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Lookup backed by the real process environment.
pub fn process_env() -> EnvLookup {
    Arc::new(|k| std::env::var(k).ok())
}

#[allow(dead_code)]
fn non_empty(env: &EnvLookup, key: &str) -> Option<String> {
    env(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

#[allow(dead_code)]
fn first_env(env: &EnvLookup, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| non_empty(env, k))
}

#[allow(dead_code)]
fn dimensions(opts: &ProviderOptions) -> Option<usize> {
    opts.extra.get("dimensions").and_then(serde_json::Value::as_u64).map(|d| d as usize)
}

/// Register every enabled provider into `registry`, reading credentials from the process environment.
pub fn register_default_providers(registry: &ModelRegistry) {
    register_providers_with_env(registry, process_env());
}

/// Like [`register_default_providers`] with an injected environment lookup.
#[allow(unused_variables)]
pub fn register_providers_with_env(registry: &ModelRegistry, env: EnvLookup) {
    openai_impl::register(registry, &env);
    anthropic_impl::register(registry, &env);
    gemini_impl::register(registry, &env);
    cohere_impl::register(registry, &env);
    bedrock_impl::register(registry, &env);
    ollama_impl::register(registry, &env);
}


mod openai_impl {
    use super::*;
    use nexura_openai::{
        OpenAIChat, OpenAIConfig, OpenAIEmbeddings, OpenAIImages, OpenAIModeration, OpenAISpeech, OpenAITranscription, Preset, ProviderCatalog,
        ProviderSpec, SpecOptions,
    };

    /// `(prefix, aliases, preset)`; `ollama` is reserved for the native client.
    const PRESETS: &[(&str, &[&str], Preset)] = &[
        ("openai", &[], Preset::OpenAI),
        ("azure", &["azure_openai"], Preset::AzureOpenAI),
        ("groq", &[], Preset::Groq),
        ("mistral", &[], Preset::Mistral),
        ("deepseek", &[], Preset::DeepSeek),
        ("xai", &[], Preset::Xai),
        ("together", &[], Preset::Together),
        ("fireworks", &[], Preset::Fireworks),
        ("openrouter", &[], Preset::OpenRouter),
        ("perplexity", &[], Preset::Perplexity),
        ("cerebras", &[], Preset::Cerebras),
        ("nvidia", &["nvidia_nim"], Preset::NvidiaNim),
        ("huggingface", &["hf"], Preset::HuggingFaceRouter),
        ("sarvam", &[], Preset::Sarvam),
        ("lmstudio", &["lm_studio"], Preset::LmStudio),
        ("vllm", &[], Preset::Vllm),
        ("litellm", &[], Preset::LitellmProxy),
        ("openai_compatible", &[], Preset::Generic),
        ("ollama_openai", &[], Preset::OllamaOpenAICompat),
    ];

    fn config(preset: Preset, model: &str, opts: &ProviderOptions, env: &EnvLookup) -> Result<OpenAIConfig> {
        let key_vars = preset.key_env_vars();
        let api_key = opts.api_key.clone().filter(|k| !k.trim().is_empty());
        let base = opts.base_url.clone().filter(|b| !b.trim().is_empty());
        let env = env.clone();
        let (k2, b2) = (api_key.clone(), base.clone());
        // An explicit key / endpoint wins over the environment: answer the preset's variables from the options.
        let lookup = move |name: &str| -> Option<String> {
            if let Some(k) = &k2 {
                if key_vars.contains(&name) {
                    return Some(k.clone());
                }
            }
            if let Some(b) = &b2 {
                if (matches!(preset, Preset::AzureOpenAI) && name == "AZURE_OPENAI_ENDPOINT") || (matches!(preset, Preset::Generic) && name == "OPENAI_BASE_URL") {
                    return Some(b.clone());
                }
            }
            env(name)
        };
        let mut cfg = OpenAIConfig::from_env_with(preset, lookup)?;
        match preset {
            Preset::AzureOpenAI => {
                // `azure:<deployment>`: the model part of the spec names the deployment.
                if let Some(az) = cfg.azure.as_mut() {
                    az.deployment = model.to_string();
                }
            }
            Preset::Generic => {}
            _ => {
                if let Some(b) = base {
                    cfg = cfg.with_base_url(b);
                }
            }
        }
        if let Some(t) = opts.timeout {
            cfg = cfg.with_timeout(Some(t));
        }
        for (k, v) in &opts.headers {
            cfg = cfg.with_header(k.clone(), v.clone());
        }
        Ok(cfg)
    }

    pub(super) fn register(reg: &ModelRegistry, env: &EnvLookup) {
        for &(name, aliases, preset) in PRESETS {
            let e = env.clone();
            reg.register(
                name,
                Arc::new(move |model, opts| {
                    let cfg = config(preset, model, opts, &e)?;
                    Ok(Arc::new(OpenAIChat::new(cfg, model)) as Arc<dyn ChatModel>)
                }),
            );
            let e = env.clone();
            reg.register_embeddings(
                name,
                Arc::new(move |model, opts| {
                    let cfg = config(preset, model, opts, &e)?;
                    let mut emb = OpenAIEmbeddings::new(cfg, model);
                    if let Some(d) = dimensions(opts) {
                        emb = emb.with_dimensions(d);
                    }
                    Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
                }),
            );
            register_preset_media(reg, name, aliases, preset, env);
            for a in aliases {
                reg.alias(a, name);
            }
        }
        // Embedding aliases are resolved through the same alias table (it is shared by chat and embeddings).
        // LiteLLM spellings of the presets above.
        for (alias, target) in [
            ("together_ai", "together"),
            ("fireworks_ai", "fireworks"),
            ("hosted_vllm", "vllm"),
            ("litellm_proxy", "litellm"),
            ("openai_like", "openai_compatible"),
        ] {
            reg.alias(alias, target);
        }
        register_catalog(reg, env);
    }

    /// Media flags (`images`, `speech`, `transcription`, `moderation`) of a preset: `openai` serves all
    /// four and `azure` the three Azure OpenAI deployments serve (it has no moderations route); every
    /// other preset takes the flags of its catalogue row (looked up by name, aliases, then `<name>_ai`).
    fn preset_media_flags(name: &str, aliases: &[&str]) -> [bool; 4] {
        match name {
            "openai" => return [true; 4],
            "azure" => return [true, true, true, false],
            _ => {}
        }
        let cat = ProviderCatalog::builtin();
        let ai = format!("{name}_ai");
        [name, ai.as_str()]
            .into_iter()
            .chain(aliases.iter().copied())
            .find_map(|n| cat.get(n))
            .map_or([false; 4], |s| [s.images, s.speech, s.transcription, s.moderation])
    }

    fn register_preset_media(reg: &ModelRegistry, name: &str, aliases: &[&str], preset: Preset, env: &EnvLookup) {
        let [images, speech, transcription, moderation] = preset_media_flags(name, aliases);
        if images {
            let e = env.clone();
            reg.register_image(
                name,
                Arc::new(move |model, opts| Ok(Arc::new(OpenAIImages::new(config(preset, model, opts, &e)?, model)) as Arc<dyn ImageModel>)),
            );
        }
        if speech {
            let e = env.clone();
            reg.register_speech(
                name,
                Arc::new(move |model, opts| Ok(Arc::new(OpenAISpeech::new(config(preset, model, opts, &e)?, model)) as Arc<dyn SpeechModel>)),
            );
        }
        if transcription {
            let e = env.clone();
            reg.register_transcription(
                name,
                Arc::new(move |model, opts| Ok(Arc::new(OpenAITranscription::new(config(preset, model, opts, &e)?, model)) as Arc<dyn TranscriptionModel>)),
            );
        }
        if moderation {
            let e = env.clone();
            reg.register_moderation(
                name,
                Arc::new(move |model, opts| Ok(Arc::new(OpenAIModeration::new(config(preset, model, opts, &e)?, model)) as Arc<dyn ModerationModel>)),
            );
        }
    }

    /// Spec options from registry options: `extra["drop_params"]` (bool) and `extra["api_version"]` (string).
    fn spec_options(opts: &ProviderOptions) -> SpecOptions {
        SpecOptions {
            api_key: opts.api_key.clone().filter(|k| !k.trim().is_empty()),
            api_base: opts.base_url.clone().filter(|b| !b.trim().is_empty()),
            api_version: opts.extra.get("api_version").and_then(serde_json::Value::as_str).map(str::to_string),
            drop_params: opts.extra.get("drop_params").and_then(serde_json::Value::as_bool).unwrap_or(false),
            timeout: opts.timeout,
        }
    }

    fn spec_config(spec: &ProviderSpec, model: &str, opts: &ProviderOptions, env: &EnvLookup) -> Result<OpenAIConfig> {
        let e = env.clone();
        let mut cfg = OpenAIConfig::from_provider_spec_with(spec, model, spec_options(opts), move |k: &str| e(k))?;
        for (k, v) in &opts.headers {
            cfg = cfg.with_header(k.clone(), v.clone());
        }
        Ok(cfg)
    }

    /// Every OpenAI-compatible provider of the data-driven catalogue whose
    /// name is not already a preset or alias: the hand-written presets keep precedence.
    fn register_catalog(reg: &ModelRegistry, env: &EnvLookup) {
        let taken: std::collections::HashSet<String> = reg.providers().into_iter().collect();
        for spec in ProviderCatalog::builtin().iter() {
            if taken.contains(&spec.slug) {
                continue;
            }
            let (s, e) = (spec.clone(), env.clone());
            reg.register(
                &spec.slug,
                Arc::new(move |model, opts| Ok(Arc::new(OpenAIChat::new(spec_config(&s, model, opts, &e)?, model)) as Arc<dyn ChatModel>)),
            );
            if spec.embeddings {
                let (s, e) = (spec.clone(), env.clone());
                reg.register_embeddings(
                    &spec.slug,
                    Arc::new(move |model, opts| {
                        let mut emb = OpenAIEmbeddings::new(spec_config(&s, model, opts, &e)?, model);
                        if let Some(d) = dimensions(opts) {
                            emb = emb.with_dimensions(d);
                        }
                        Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
                    }),
                );
            }
            if spec.images {
                let (s, e) = (spec.clone(), env.clone());
                reg.register_image(
                    &spec.slug,
                    Arc::new(move |model, opts| Ok(Arc::new(OpenAIImages::new(spec_config(&s, model, opts, &e)?, model)) as Arc<dyn ImageModel>)),
                );
            }
            if spec.speech {
                let (s, e) = (spec.clone(), env.clone());
                reg.register_speech(
                    &spec.slug,
                    Arc::new(move |model, opts| Ok(Arc::new(OpenAISpeech::new(spec_config(&s, model, opts, &e)?, model)) as Arc<dyn SpeechModel>)),
                );
            }
            if spec.transcription {
                let (s, e) = (spec.clone(), env.clone());
                reg.register_transcription(
                    &spec.slug,
                    Arc::new(move |model, opts| {
                        Ok(Arc::new(OpenAITranscription::new(spec_config(&s, model, opts, &e)?, model)) as Arc<dyn TranscriptionModel>)
                    }),
                );
            }
            if spec.moderation {
                let (s, e) = (spec.clone(), env.clone());
                reg.register_moderation(
                    &spec.slug,
                    Arc::new(move |model, opts| Ok(Arc::new(OpenAIModeration::new(spec_config(&s, model, opts, &e)?, model)) as Arc<dyn ModerationModel>)),
                );
            }
            for a in &spec.aliases {
                if !taken.contains(a) {
                    reg.alias(a, &spec.slug);
                }
            }
        }
    }
}


mod anthropic_impl {
    use super::*;
    use nexura_anthropic::{AnthropicChat, AnthropicConfig};

    pub(super) fn register(reg: &ModelRegistry, env: &EnvLookup) {
        let env = env.clone();
        reg.register(
            "anthropic",
            Arc::new(move |model, opts| {
                let mut b = AnthropicConfig::builder(model).no_env();
                if let Some(k) = opts.api_key.clone().filter(|k| !k.is_empty()).or_else(|| non_empty(&env, "ANTHROPIC_API_KEY")) {
                    b = b.api_key(k);
                }
                if let Some(u) = opts.base_url.clone().or_else(|| non_empty(&env, "ANTHROPIC_BASE_URL")) {
                    b = b.base_url(u);
                }
                if let Some(t) = opts.timeout {
                    b = b.timeout(t);
                }
                for (k, v) in &opts.headers {
                    b = b.extra_header(k.clone(), v.clone());
                }
                Ok(Arc::new(AnthropicChat::new(b.build()?)) as Arc<dyn ChatModel>)
            }),
        );
        reg.alias("claude", "anthropic");
    }
}


mod gemini_impl {
    use super::*;
    use nexura_core::http::ReqwestTransport;
    use nexura_gemini::{
        vertex_token_source, GeminiChat, GeminiConfig, GeminiEmbeddings, StaticTokenProvider, VertexMaasChat, VertexMultimodalEmbeddings,
        VertexRerank,
    };

    fn api_config(opts: &ProviderOptions, env: &EnvLookup) -> Result<GeminiConfig> {
        let mut cfg = match opts.api_key.clone().filter(|k| !k.trim().is_empty()) {
            Some(k) => GeminiConfig::api_key(k),
            None => {
                let e = env.clone();
                GeminiConfig::from_env_with(move |k| e(k))?
            }
        };
        cfg = apply_common(cfg, opts);
        Ok(cfg)
    }

    fn vertex_config(opts: &ProviderOptions, env: &EnvLookup) -> Result<GeminiConfig> {
        let transport = ReqwestTransport::shared();
        let cfg = match opts.api_key.clone().filter(|k| !k.trim().is_empty()) {
            // An explicit key is treated as an OAuth access token (`gcloud auth print-access-token`).
            Some(token) => {
                let project = non_empty(env, "GOOGLE_CLOUD_PROJECT")
                    .ok_or_else(|| NexuraError::Config("vertex: set GOOGLE_CLOUD_PROJECT when passing an access token".into()))?;
                let location = non_empty(env, "GOOGLE_CLOUD_LOCATION").unwrap_or_else(|| "global".into());
                GeminiConfig::vertex(project, location, Arc::new(StaticTokenProvider::new(token)))
            }
            None => {
                let e = env.clone();
                GeminiConfig::vertex_from_env_with(move |k| e(k), transport)?
            }
        };
        Ok(apply_common(cfg, opts))
    }

    fn apply_common(mut cfg: GeminiConfig, opts: &ProviderOptions) -> GeminiConfig {
        if let Some(u) = opts.base_url.clone().filter(|u| !u.trim().is_empty()) {
            cfg = cfg.with_base_url(u);
        }
        if let Some(t) = opts.timeout {
            cfg = cfg.with_timeout(t);
        }
        for (k, v) in &opts.headers {
            cfg = cfg.with_header(k.clone(), v.clone());
        }
        cfg
    }

    pub(super) fn register(reg: &ModelRegistry, env: &EnvLookup) {
        let e = env.clone();
        reg.register(
            "gemini",
            Arc::new(move |model, opts| Ok(Arc::new(GeminiChat::new(model, api_config(opts, &e)?, ReqwestTransport::shared())?) as Arc<dyn ChatModel>)),
        );
        let e = env.clone();
        reg.register_embeddings(
            "gemini",
            Arc::new(move |model, opts| {
                let mut emb = GeminiEmbeddings::new(model, api_config(opts, &e)?, ReqwestTransport::shared())?;
                if let Some(d) = dimensions(opts) {
                    emb = emb.with_dimensions(d);
                }
                Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
            }),
        );
        reg.alias("google", "gemini");
        reg.alias("google_genai", "gemini");
        // Vertex partner and open (MaaS) models, Vertex ranking and multimodal embeddings.
        let e = env.clone();
        reg.register(
            "vertex_maas",
            Arc::new(move |model, opts| Ok(Arc::new(VertexMaasChat::new(model, vertex_config(opts, &e)?, ReqwestTransport::shared())?) as Arc<dyn ChatModel>)),
        );
        let e = env.clone();
        reg.register_rerank(
            "vertex",
            Arc::new(move |model, opts| Ok(Arc::new(VertexRerank::new(model, vertex_config(opts, &e)?, ReqwestTransport::shared())?) as Arc<dyn RerankModel>)),
        );
        let e = env.clone();
        reg.register_embeddings(
            "vertex_multimodal",
            Arc::new(move |model, opts| {
                let mut emb = VertexMultimodalEmbeddings::new(model, vertex_config(opts, &e)?, ReqwestTransport::shared())?;
                if let Some(d) = dimensions(opts) {
                    emb = emb.with_dimension(d);
                }
                Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
            }),
        );
        
        {
            use nexura_anthropic::{AnthropicChat, AnthropicConfig, VertexConfig};
            let e = env.clone();
            reg.register(
                "vertex_anthropic",
                Arc::new(move |model, opts| {
                    let gcfg = vertex_config(opts, &e)?;
                    let target = gcfg.vertex_target().cloned().ok_or_else(|| NexuraError::Config("vertex_anthropic: not a Vertex config".into()))?;
                    let tokens = gcfg.token_provider().ok_or_else(|| NexuraError::Config("vertex_anthropic: no Vertex token provider".into()))?;
                    let mut b = AnthropicConfig::builder(model).for_vertex();
                    if let Some(t) = opts.timeout {
                        b = b.timeout(t);
                    }
                    let mut vcfg = VertexConfig::new(target.project, target.location, Arc::new(vertex_token_source(tokens)));
                    if let Some(u) = opts.base_url.clone().filter(|u| !u.trim().is_empty()) {
                        vcfg = vcfg.with_base_url(u);
                    }
                    Ok(Arc::new(AnthropicChat::new_vertex(b.build()?, vcfg)) as Arc<dyn ChatModel>)
                }),
            );
        }
        let e = env.clone();
        reg.register(
            "vertex",
            Arc::new(move |model, opts| Ok(Arc::new(GeminiChat::new(model, vertex_config(opts, &e)?, ReqwestTransport::shared())?) as Arc<dyn ChatModel>)),
        );
        let e = env.clone();
        reg.register_embeddings(
            "vertex",
            Arc::new(move |model, opts| {
                let mut emb = GeminiEmbeddings::new(model, vertex_config(opts, &e)?, ReqwestTransport::shared())?;
                if let Some(d) = dimensions(opts) {
                    emb = emb.with_dimensions(d);
                }
                Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
            }),
        );
    }
}


mod cohere_impl {
    use super::*;
    use nexura_cohere::{CohereChat, CohereConfig, CohereEmbeddings, CohereRerank};

    fn config(model: &str, opts: &ProviderOptions, env: &EnvLookup) -> Result<CohereConfig> {
        let mut b = CohereConfig::builder(model).no_env();
        if let Some(k) = opts.api_key.clone().filter(|k| !k.is_empty()).or_else(|| first_env(env, &["COHERE_API_KEY", "CO_API_KEY"])) {
            b = b.api_key(k);
        }
        if let Some(u) = opts.base_url.clone() {
            b = b.base_url(u);
        }
        if let Some(t) = opts.timeout {
            b = b.timeout(t);
        }
        for (k, v) in &opts.headers {
            b = b.extra_header(k.clone(), v.clone());
        }
        b.build()
    }

    pub(super) fn register(reg: &ModelRegistry, env: &EnvLookup) {
        let e = env.clone();
        reg.register("cohere", Arc::new(move |model, opts| Ok(Arc::new(CohereChat::new(config(model, opts, &e)?)) as Arc<dyn ChatModel>)));
        let e = env.clone();
        reg.register_embeddings(
            "cohere",
            Arc::new(move |model, opts| {
                let mut emb = CohereEmbeddings::new(config(model, opts, &e)?);
                if let Some(d) = dimensions(opts) {
                    emb = emb.with_output_dimension(d);
                }
                Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
            }),
        );
        let e = env.clone();
        reg.register_rerank("cohere", Arc::new(move |model, opts| Ok(Arc::new(CohereRerank::new(config(model, opts, &e)?)) as Arc<dyn RerankModel>)));
    }
}


mod bedrock_impl {
    use super::*;
    use nexura_bedrock::sagemaker::{SageMakerChat, SageMakerCompletion, SageMakerConfig, SageMakerEmbeddings};
    use nexura_bedrock::{BedrockChat, BedrockConfig, BedrockEmbeddings, BedrockRerank};

    fn sm_config(endpoint: &str, opts: &ProviderOptions, env: &EnvLookup) -> Result<SageMakerConfig> {
        let e = env.clone();
        let mut b = SageMakerConfig::builder(endpoint).env_lookup(move |k| e(k));
        if let Some(r) = opts.extra.get("region").and_then(serde_json::Value::as_str) {
            b = b.region(r);
        }
        if let Some(c) = opts.extra.get("inference_component").and_then(serde_json::Value::as_str) {
            b = b.inference_component(c);
        }
        if let Some(u) = opts.base_url.clone().filter(|u| !u.trim().is_empty()) {
            b = b.base_url(u);
        }
        if let Some(t) = opts.timeout {
            b = b.timeout(t);
        }
        for (k, v) in &opts.headers {
            b = b.extra_header(k.clone(), v.clone());
        }
        b.build()
    }

    fn config(model: &str, opts: &ProviderOptions, env: &EnvLookup) -> Result<BedrockConfig> {
        let e = env.clone();
        let mut b = BedrockConfig::builder(model).env_lookup(move |k| e(k));
        // `api_key` is a Bedrock API key (bearer token).
        if let Some(t) = opts.api_key.clone().filter(|k| !k.is_empty()) {
            b = b.bearer_token(t);
        }
        if let Some(r) = opts.extra.get("region").and_then(serde_json::Value::as_str) {
            b = b.region(r);
        }
        if let Some(u) = opts.base_url.clone() {
            b = b.base_url(u);
        }
        if let Some(t) = opts.timeout {
            b = b.timeout(t);
        }
        for (k, v) in &opts.headers {
            b = b.extra_header(k.clone(), v.clone());
        }
        b.build()
    }

    pub(super) fn register(reg: &ModelRegistry, env: &EnvLookup) {
        let e = env.clone();
        reg.register("bedrock", Arc::new(move |model, opts| Ok(Arc::new(BedrockChat::new(config(model, opts, &e)?)) as Arc<dyn ChatModel>)));
        let e = env.clone();
        reg.register_rerank("bedrock", Arc::new(move |model, opts| Ok(Arc::new(BedrockRerank::new(config(model, opts, &e)?)?) as Arc<dyn RerankModel>)));
        // SageMaker endpoints: `sagemaker:<endpoint>` (TGI inputs/parameters), `sagemaker_chat:<endpoint>`
        // (OpenAI-style Messages containers); `extra["hf_model_name"]` names the model inside a chat container.
        let e = env.clone();
        reg.register("sagemaker", Arc::new(move |model, opts| Ok(Arc::new(SageMakerCompletion::new(sm_config(model, opts, &e)?)) as Arc<dyn ChatModel>)));
        let e = env.clone();
        reg.register(
            "sagemaker_chat",
            Arc::new(move |model, opts| {
                let hf = opts.extra.get("hf_model_name").and_then(serde_json::Value::as_str).map(str::to_string);
                Ok(Arc::new(SageMakerChat::new(sm_config(model, opts, &e)?, hf)) as Arc<dyn ChatModel>)
            }),
        );
        let e = env.clone();
        reg.register_embeddings(
            "sagemaker",
            Arc::new(move |model, opts| {
                let mut emb = SageMakerEmbeddings::new(sm_config(model, opts, &e)?);
                if let Some(d) = dimensions(opts) {
                    emb = emb.with_dimensions(d);
                }
                Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
            }),
        );
        let e = env.clone();
        reg.register_embeddings(
            "bedrock",
            Arc::new(move |model, opts| {
                let mut emb = BedrockEmbeddings::new(config(model, opts, &e)?)?;
                if let Some(d) = dimensions(opts) {
                    emb = emb.with_dimensions(d);
                }
                Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
            }),
        );
    }
}


mod ollama_impl {
    use super::*;
    use nexura_ollama::{normalize_host, OllamaChat, OllamaConfig, OllamaEmbeddings};

    fn config(model: &str, opts: &ProviderOptions, env: &EnvLookup) -> Result<OllamaConfig> {
        let mut b = OllamaConfig::builder(model).no_env();
        if let Some(u) = opts.base_url.clone().or_else(|| non_empty(env, "OLLAMA_HOST").map(|h| normalize_host(&h))) {
            b = b.base_url(u);
        }
        if let Some(k) = opts.api_key.clone().filter(|k| !k.is_empty()).or_else(|| non_empty(env, "OLLAMA_API_KEY")) {
            b = b.api_key(k);
        }
        if let Some(t) = opts.timeout {
            b = b.timeout(t);
        }
        for (k, v) in &opts.headers {
            b = b.extra_header(k.clone(), v.clone());
        }
        b.build()
    }

    pub(super) fn register(reg: &ModelRegistry, env: &EnvLookup) {
        let e = env.clone();
        reg.register("ollama", Arc::new(move |model, opts| Ok(Arc::new(OllamaChat::new(config(model, opts, &e)?)) as Arc<dyn ChatModel>)));
        let e = env.clone();
        reg.register_embeddings(
            "ollama",
            Arc::new(move |model, opts| {
                let mut emb = OllamaEmbeddings::new(config(model, opts, &e)?);
                if let Some(d) = dimensions(opts) {
                    emb = emb.with_dimensions(d);
                }
                Ok(Arc::new(emb) as Arc<dyn EmbeddingModel>)
            }),
        );
    }
}
