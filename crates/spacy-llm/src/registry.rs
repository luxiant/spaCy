//! Explicit, global-singleton-free registration across all three spaCy registries
//! (`FactoryRegistry`, `RegistryHub`, `TrainingDispatchRegistry`) plus convenience entry points
//! (`blank`, `from_config`, `load_from_disk`) (`DQ-328`, `rej:catalogue-entry-points`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::{Config, ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};
use spacy_language::pipeline::{FactoryContext, FactoryRegistry};
use spacy_ml::pipeline::connect_tok2vec_listeners;
use spacy_training::traits::TrainingDispatchRegistry;

use crate::cache::{
    DEFAULT_CACHE_BATCH_SIZE, DEFAULT_MAX_BATCHES_IN_MEM, LlmCache, LlmCacheConfig,
};
use crate::error::config_err;
use crate::models::external::reject_unsupported_python_wrapper;
use crate::models::hf::{ALL_HF_MODEL_FAMILIES, HfModelConfig, HfModelFamily};
use crate::models::mock::MockBackend;
use crate::models::rest::{
    DEFAULT_REST_INTERVAL, DEFAULT_REST_MAX_REQUEST_TIME, DEFAULT_REST_MAX_TRIES,
    DEFAULT_REST_STRICT, REST_MODEL_SPECS, RestBackend, RestConfig, RestModelSpec, RestProvider,
};
use crate::normalizer::{BuiltinNormalizer, NormalizerKind};
use crate::pipeline::llm::{
    DEFAULT_SAVE_IO, DEFAULT_VALIDATE_TYPES, LLM_FACTORY_NAME, LLMWrapper, llm_factory_meta,
};
use crate::readers::{read_fewshot_examples, read_file};
use crate::tasks::noop::{NOOP_NO_SHARDS_TASK_NAME, NOOP_TASK_NAME, NoOpTask};
use crate::tasks::raw::{
    DEFAULT_RAW_FIELD, RAW_PARSER_NAME, RAW_SHARD_REDUCER_NAME, RAW_TASK_NAME, RawShardReducer,
    RawTask,
};
use crate::tasks::sharding::{
    DEFAULT_SHARD_BUFFER_FRAC, ShardMapperKind, WhitespaceTokenEstimator,
};
use crate::templates::{DEFAULT_RAW_TEMPLATE_V1, PromptTemplate};
use crate::ty::{
    FewShotExample, LlmBackend, LlmTask, ShardReducer, TaskResponseParser, TokenEstimator,
};

// DD:DQ-328 — Provide explicit 3-registry builders (FactoryRegistry, RegistryHub, TrainingDispatchRegistry) and convenience entry points (blank, from_config, load_from_disk) with caller custom registry precedence.
// DD:rej:catalogue-entry-points — Register all factories explicitly without global mutable singletons or runtime plugin scanning.

/// Cloneable factory handle placed in `RegistryHub` (`@llm_tasks`) that constructs an owned
/// `Box<dyn LlmTask>` when assembled into [`LLMWrapper`].
#[derive(Clone)]
pub struct RegisteredLlmTask {
    builder: Arc<dyn Fn() -> Result<Box<dyn LlmTask>> + Send + Sync>,
}

impl std::fmt::Debug for RegisteredLlmTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RegisteredLlmTask(<builder>)")
    }
}

impl RegisteredLlmTask {
    /// Wrap a task-construction closure into a [`RegisteredLlmTask`].
    #[must_use]
    pub fn new<F>(builder: F) -> Self
    where
        F: Fn() -> Result<Box<dyn LlmTask>> + Send + Sync + 'static,
    {
        Self {
            builder: Arc::new(builder),
        }
    }

    /// Instantiate a fresh owned [`LlmTask`].
    pub fn build(&self) -> Result<Box<dyn LlmTask>> {
        (self.builder)()
    }
}

/// Registry name for `spacy.FileReader.v1` (`@misc`).
pub const FILE_READER_FACTORY: &str = "spacy.FileReader.v1";
/// Registry name for `spacy.FewShotReader.v1` (`@misc`).
pub const FEWSHOT_READER_FACTORY: &str = "spacy.FewShotReader.v1";
/// Registry name for `spacy.StripNormalizer.v1` (`@misc`).
pub const STRIP_NORMALIZER_FACTORY: &str = "spacy.StripNormalizer.v1";
/// Registry name for `spacy.LowercaseNormalizer.v1` (`@misc`).
pub const LOWERCASE_NORMALIZER_FACTORY: &str = "spacy.LowercaseNormalizer.v1";
/// Registry name for `spacy.BatchCache.v1` (`@llm_misc`).
pub const BATCH_CACHE_FACTORY: &str = "spacy.BatchCache.v1";
/// Registry name for `spacy.NTokenEstimator.v1` (`@llm_misc`).
pub const N_TOKEN_ESTIMATOR_FACTORY: &str = "spacy.NTokenEstimator.v1";
/// Registry name for `spacy.ShardMapper.v1` (`@llm_misc`).
pub const SHARD_MAPPER_FACTORY: &str = "spacy.ShardMapper.v1";
/// Registry name for `spacy.Mock.v1` (`@llm_models`).
pub const MOCK_MODEL_FACTORY: &str = "spacy.Mock.v1";
/// Registry name for `spacy.CallLangChain.v1` (`@llm_queries`).
pub const CALL_LANGCHAIN_QUERY_FACTORY: &str = "spacy.CallLangChain.v1";

// ---------------------------------------------------------------------------
// Config extraction helpers
// ---------------------------------------------------------------------------

fn config_value_to_ext(val: &ConfigValue) -> Result<ExtValue> {
    match val {
        ConfigValue::Null => Ok(ExtValue::Null),
        ConfigValue::Bool(b) => Ok(ExtValue::Bool(*b)),
        ConfigValue::Int(i) => Ok(ExtValue::Int(*i)),
        ConfigValue::Float(f) => Ok(ExtValue::Float(*f)),
        ConfigValue::String(s) => Ok(ExtValue::String(s.clone())),
        ConfigValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                out.push(config_value_to_ext(item)?);
            }
            Ok(ExtValue::Array(out))
        }
        ConfigValue::Section(sec) => {
            let mut map = BTreeMap::new();
            for (k, v) in sec.entries() {
                map.insert(k.clone(), config_value_to_ext(v)?);
            }
            Ok(ExtValue::Map(map))
        }
    }
}

fn resolved_section_to_ext_map(sec: &ResolvedSection) -> Result<BTreeMap<String, ExtValue>> {
    let mut map = BTreeMap::new();
    for key in sec.keys() {
        if let Some(val) = sec.get_value(key) {
            map.insert(key.to_string(), config_value_to_ext(val)?);
        } else if let Some(sub) = sec.get_section(key) {
            map.insert(
                key.to_string(),
                ExtValue::Map(resolved_section_to_ext_map(sub)?),
            );
        }
    }
    Ok(map)
}

fn req_string(sec: &ResolvedSection, key: &str) -> Result<String> {
    match sec.get_value(key) {
        Some(ConfigValue::String(s)) if !s.trim().is_empty() => Ok(s.clone()),
        Some(other) => Err(config_err(format!(
            "expected non-empty string for '{key}', got {other:?}"
        ))),
        None => Err(config_err(format!(
            "missing required string parameter '{key}'"
        ))),
    }
}

fn opt_string(sec: &ResolvedSection, key: &str, default: &str) -> Result<String> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default.to_string()),
        Some(ConfigValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(config_err(format!(
            "expected string for '{key}', got {other:?}"
        ))),
    }
}

fn opt_string_opt(sec: &ResolvedSection, key: &str) -> Result<Option<String>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::String(s)) if s.trim().is_empty() => Ok(None),
        Some(ConfigValue::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(config_err(format!(
            "expected string or null for '{key}', got {other:?}"
        ))),
    }
}

fn opt_bool(sec: &ResolvedSection, key: &str, default: bool) -> Result<bool> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Bool(b)) => Ok(*b),
        Some(other) => Err(config_err(format!(
            "expected bool for '{key}', got {other:?}"
        ))),
    }
}

fn opt_usize(sec: &ResolvedSection, key: &str, default: usize) -> Result<usize> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(v)) if *v >= 0 => usize::try_from(*v)
            .map_err(|_| config_err(format!("integer parameter '{key}' ({v}) overflows usize"))),
        Some(other) => Err(config_err(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
    }
}

fn opt_usize_opt(sec: &ResolvedSection, key: &str) -> Result<Option<usize>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::Int(v)) if *v >= 0 => usize::try_from(*v)
            .map(Some)
            .map_err(|_| config_err(format!("integer parameter '{key}' ({v}) overflows usize"))),
        Some(other) => Err(config_err(format!(
            "expected non-negative integer or null for '{key}', got {other:?}"
        ))),
    }
}

fn opt_f64(sec: &ResolvedSection, key: &str, default: f64) -> Result<f64> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Float(v)) if v.is_finite() => Ok(*v),
        Some(ConfigValue::Int(v)) => Ok(*v as f64),
        Some(other) => Err(config_err(format!(
            "expected finite float for '{key}', got {other:?}"
        ))),
    }
}

fn opt_ext_map(sec: &ResolvedSection, key: &str) -> Result<BTreeMap<String, ExtValue>> {
    if let Some(sub) = sec.get_section(key) {
        return resolved_section_to_ext_map(sub);
    }
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(BTreeMap::new()),
        Some(ConfigValue::Section(s)) => {
            match config_value_to_ext(&ConfigValue::Section(s.clone()))? {
                ExtValue::Map(m) => Ok(m),
                _ => Ok(BTreeMap::new()),
            }
        }
        Some(other) => Err(config_err(format!(
            "expected map section for '{key}', got {other:?}"
        ))),
    }
}

fn opt_string_map(sec: &ResolvedSection, key: &str) -> Result<BTreeMap<String, String>> {
    let raw = opt_ext_map(sec, key)?;
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        match v {
            ExtValue::String(s) => {
                out.insert(k, s);
            }
            other => {
                return Err(config_err(format!(
                    "expected string value for '{key}.{k}', got {other:?}"
                )));
            }
        }
    }
    Ok(out)
}

fn opt_string_vec(sec: &ResolvedSection, key: &str) -> Result<Option<Vec<String>>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::String(s) => out.push(s.clone()),
                    other => {
                        return Err(config_err(format!(
                            "expected string element in '{key}', got {other:?}"
                        )));
                    }
                }
            }
            Ok(Some(out))
        }
        Some(other) => Err(config_err(format!(
            "expected string array for '{key}', got {other:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. FactoryRegistry ("llm")
// ---------------------------------------------------------------------------

/// Register the `"llm"` ([`LLMWrapper`]) pipeline component factory into `registry` (`DQ-328`).
///
/// Rejects duplicate registration with [`SpacyError::Registry`].
pub fn register_llm_factories(registry: &mut FactoryRegistry) -> Result<()> {
    registry.register_factory(
        LLM_FACTORY_NAME,
        llm_factory_meta(),
        |ctx: &FactoryContext<'_>| {
            let pipe_cfg = ctx.pipe_cfg();
            let hub = ctx.registry_hub().ok_or_else(|| {
                config_err(
                    "constructing 'llm' component requires a RegistryHub with spacy-llm registries",
                )
            })?;

            let save_io = match pipe_cfg.get("save_io") {
                None | Some(ConfigValue::Null) => DEFAULT_SAVE_IO,
                Some(ConfigValue::Bool(b)) => *b,
                Some(other) => {
                    return Err(config_err(format!(
                        "expected bool for llm 'save_io', got {other:?}"
                    )));
                }
            };
            let validate_types = match pipe_cfg.get("validate_types") {
                None | Some(ConfigValue::Null) => DEFAULT_VALIDATE_TYPES,
                Some(ConfigValue::Bool(b)) => *b,
                Some(other) => {
                    return Err(config_err(format!(
                        "expected bool for llm 'validate_types', got {other:?}"
                    )));
                }
            };

            let task_sec = match pipe_cfg.get("task") {
                Some(ConfigValue::Section(sec)) => sec,
                None | Some(ConfigValue::Null) => {
                    return Err(config_err(
                        "missing required 'task' section for 'llm' pipeline component (for example @llm_tasks = \"spacy.Raw.v1\")",
                    ));
                }
                Some(other) => {
                    return Err(config_err(format!(
                        "expected section for llm 'task', got {other:?}"
                    )));
                }
            };
            let mut task_cfg = Config::new();
            task_cfg
                .root_mut()
                .insert("task", ConfigValue::Section(task_sec.clone()));
            let resolved_task = task_cfg.resolve(hub)?;
            let task = resolved_task
                .get_object_as::<RegisteredLlmTask>("task")?
                .build()?;

            let model_sec = match pipe_cfg.get("model") {
                Some(ConfigValue::Section(sec)) => sec,
                None | Some(ConfigValue::Null) => {
                    return Err(config_err(
                        "missing required 'model' section for 'llm' pipeline component (for example @llm_models = \"spacy.Mock.v1\")",
                    ));
                }
                Some(other) => {
                    return Err(config_err(format!(
                        "expected section for llm 'model', got {other:?}"
                    )));
                }
            };
            if let Some(ConfigValue::String(model_ref)) = model_sec.get("@llm_models")
                && model_ref.starts_with("langchain.")
            {
                return Err(reject_unsupported_python_wrapper(model_ref));
            }
            let mut model_cfg = Config::new();
            model_cfg
                .root_mut()
                .insert("model", ConfigValue::Section(model_sec.clone()));
            let resolved_model = model_cfg.resolve(hub)?;
            let model = resolved_model
                .get_object_as::<Arc<dyn LlmBackend>>("model")?
                .clone();

            let cache = match pipe_cfg.get("cache") {
                None | Some(ConfigValue::Null) => LlmCache::disabled()?,
                Some(ConfigValue::Section(sec)) => {
                    if sec.contains_key("@llm_misc") {
                        let mut c_cfg = Config::new();
                        c_cfg
                            .root_mut()
                            .insert("cache", ConfigValue::Section(sec.clone()));
                        let resolved_cache = c_cfg.resolve(hub)?;
                        let cache_cfg = resolved_cache
                            .get_object_as::<LlmCacheConfig>("cache")?
                            .clone();
                        LlmCache::new(cache_cfg)?
                    } else {
                        let resolved_sec = ResolvedSection::from_config_section(sec.clone());
                        let cache_cfg = parse_cache_config(&resolved_sec)?;
                        LlmCache::new(cache_cfg)?
                    }
                }
                Some(other) => {
                    return Err(config_err(format!(
                        "expected section or null for llm 'cache', got {other:?}"
                    )));
                }
            };

            let wrapper = LLMWrapper::new(
                ctx.name(),
                Arc::clone(ctx.vocab()),
                task,
                model,
                cache,
                save_io,
                validate_types,
            )?;
            Ok(Box::new(wrapper))
        },
    )
}

/// Build a pre-populated [`FactoryRegistry`] combining `spacy-ml` built-ins with `"llm"` (`DQ-328`).
pub fn llm_factory_registry() -> Result<FactoryRegistry> {
    let mut reg = spacy_ml::builtin_factory_registry()?;
    register_llm_factories(&mut reg)?;
    Ok(reg)
}

// ---------------------------------------------------------------------------
// 2. RegistryHub (all 5 upstream namespaces)
// ---------------------------------------------------------------------------

fn parse_cache_config(sec: &ResolvedSection) -> Result<LlmCacheConfig> {
    let path = opt_string_opt(sec, "path")?.map(PathBuf::from);
    let batch_size = opt_usize(sec, "batch_size", DEFAULT_CACHE_BATCH_SIZE)?;
    let max_batches_in_mem = opt_usize(sec, "max_batches_in_mem", DEFAULT_MAX_BATCHES_IN_MEM)?;
    let cfg = LlmCacheConfig {
        path,
        batch_size,
        max_batches_in_mem,
    };
    cfg.validate()?;
    Ok(cfg)
}

fn build_rest_backend_from_section(
    spec: &'static RestModelSpec,
    sec: &ResolvedSection,
) -> Result<Arc<dyn LlmBackend>> {
    let mut cfg = RestConfig::from_spec(spec);
    if let Some(name) = opt_string_opt(sec, "name")? {
        cfg.model = name;
        if spec.provider == RestProvider::PaLmText && cfg.model.contains("chat") {
            cfg.provider = RestProvider::PaLmChat;
            cfg.endpoint = RestProvider::PaLmChat.default_endpoint().to_string();
        }
    }
    if let Some(model_type) = opt_string_opt(sec, "model_type")?
        && matches!(
            spec.provider,
            RestProvider::AzureOpenAiChat | RestProvider::AzureOpenAiCompletions
        )
    {
        match model_type.to_ascii_lowercase().as_str() {
            "chat" => cfg.provider = RestProvider::AzureOpenAiChat,
            "completions" | "completion" => cfg.provider = RestProvider::AzureOpenAiCompletions,
            other => {
                return Err(config_err(format!(
                    "invalid Azure OpenAI model_type '{other}'; expected 'chat' or 'completions'"
                )));
            }
        }
    }
    if let Some(base_url) = opt_string_opt(sec, "base_url")? {
        cfg.endpoint = base_url;
    }
    if let Some(endpoint) = opt_string_opt(sec, "endpoint")? {
        cfg.endpoint = endpoint;
    }
    cfg.deployment_name = opt_string_opt(sec, "deployment_name")?;
    cfg.api_version = opt_string_opt(sec, "api_version")?;
    cfg.api_key = opt_string_opt(sec, "api_key")?;
    cfg.api_org = opt_string_opt(sec, "api_org")?;
    cfg.headers = opt_string_map(sec, "headers")?;
    cfg.strict = opt_bool(sec, "strict", DEFAULT_REST_STRICT)?;
    cfg.max_tries = opt_usize(sec, "max_tries", DEFAULT_REST_MAX_TRIES)?;
    cfg.interval = opt_f64(sec, "interval", DEFAULT_REST_INTERVAL)?;
    cfg.max_request_time = opt_f64(sec, "max_request_time", DEFAULT_REST_MAX_REQUEST_TIME)?;
    if let Some(ctx_len) = opt_usize_opt(sec, "context_length")? {
        cfg.context_length = Some(ctx_len);
    }
    cfg.config = opt_ext_map(sec, "config")?;

    let backend = RestBackend::new(cfg)?.with_name(spec.registry_id);
    Ok(Arc::new(backend))
}

fn build_hf_backend_from_section(
    family: HfModelFamily,
    sec: &ResolvedSection,
) -> Result<Arc<dyn LlmBackend>> {
    let model_name = req_string(sec, "name")?;
    let mut cfg = HfModelConfig::for_family(family, model_name)?;
    cfg.model_dir = opt_string_opt(sec, "model_dir")?.map(PathBuf::from);
    cfg.config_init = opt_ext_map(sec, "config_init")?;
    cfg.config_run = opt_ext_map(sec, "config_run")?;
    if let Some(ctx_len) = opt_usize_opt(sec, "context_length")? {
        cfg.context_length = Some(ctx_len);
    }

    #[cfg(feature = "hf")]
    if let Some(ref dir) = cfg.model_dir {
        let _bundle = crate::models::hf::HfLocalModelBundle::load_from_dir(dir)?;
    }

    Err(config_err(format!(
        "HF backend '{}' ({}) requires an explicit LocalTextGenerator attached in Rust via HfBackend::new",
        family.registry_id(),
        cfg.model_name
    )))
}

/// Register all `sat-llm-1` factories across all 5 upstream namespaces (`"misc"`, `"llm_tasks"`,
/// `"llm_models"`, `"llm_misc"`, `"llm_queries"`) into `hub` (`DQ-328`).
///
/// Rejects duplicate registration with [`SpacyError::Registry`].
pub fn register_llm_registries(hub: &mut RegistryHub) -> Result<()> {
    // 1. "misc" (readers + normalizers)
    hub.register("misc", FILE_READER_FACTORY, |sec| {
        let path = req_string(&sec, "path")?;
        let text = read_file(path)?;
        Ok(Box::new(text))
    })?;

    hub.register("misc", FEWSHOT_READER_FACTORY, |sec| {
        let path = req_string(&sec, "path")?;
        let examples = read_fewshot_examples(path)?;
        Ok(Box::new(examples))
    })?;

    hub.register("misc", STRIP_NORMALIZER_FACTORY, |_sec| {
        Ok(Box::new(NormalizerKind::Builtin(BuiltinNormalizer::Strip)))
    })?;

    // Upstream spacy.LowercaseNormalizer.v1 performs s.strip().lower()
    hub.register("misc", LOWERCASE_NORMALIZER_FACTORY, |_sec| {
        Ok(Box::new(NormalizerKind::Builtin(
            BuiltinNormalizer::StripAndLowercase,
        )))
    })?;

    // 2. "llm_misc" (cache, sharding, raw parser & shard reducer)
    hub.register("llm_misc", BATCH_CACHE_FACTORY, |sec| {
        let cfg = parse_cache_config(&sec)?;
        Ok(Box::new(cfg))
    })?;

    hub.register("llm_misc", N_TOKEN_ESTIMATOR_FACTORY, |_sec| {
        let est: Arc<dyn TokenEstimator> = Arc::new(WhitespaceTokenEstimator);
        Ok(Box::new(est))
    })?;

    hub.register("llm_misc", SHARD_MAPPER_FACTORY, |sec| {
        let buffer_frac = opt_f64(&sec, "buffer_frac", DEFAULT_SHARD_BUFFER_FRAC)?;
        let max_tokens = opt_usize_opt(&sec, "max_tokens")?;
        let mapper =
            if let Ok(est) = sec.get_object_as::<Arc<dyn TokenEstimator>>("n_token_estimator") {
                ShardMapperKind::sharded_with_estimator(max_tokens, buffer_frac, Arc::clone(est))?
            } else {
                ShardMapperKind::sharded(max_tokens, buffer_frac)?
            };
        Ok(Box::new(mapper))
    })?;

    hub.register("llm_misc", RAW_PARSER_NAME, |_sec| {
        Ok(Box::new(TaskResponseParser::builtin(RAW_PARSER_NAME)))
    })?;

    hub.register("llm_misc", RAW_SHARD_REDUCER_NAME, |sec| {
        let field = opt_string(&sec, "field", DEFAULT_RAW_FIELD)?;
        let reducer: Arc<dyn ShardReducer> = Arc::new(RawShardReducer::new(field)?);
        Ok(Box::new(reducer))
    })?;

    // 3. "llm_tasks" (NoOp.v1, NoOpNoShards.v1, Raw.v1)
    hub.register("llm_tasks", NOOP_TASK_NAME, |_sec| {
        Ok(Box::new(RegisteredLlmTask::new(|| {
            Ok(Box::new(NoOpTask::new()))
        })))
    })?;

    hub.register("llm_tasks", NOOP_NO_SHARDS_TASK_NAME, |_sec| {
        Ok(Box::new(RegisteredLlmTask::new(|| {
            Ok(Box::new(NoOpTask::no_shards()))
        })))
    })?;

    hub.register("llm_tasks", RAW_TASK_NAME, |sec| {
        let template_src = if let Ok(loaded) = sec.get_object_as::<String>("template") {
            loaded.clone()
        } else {
            opt_string(&sec, "template", DEFAULT_RAW_TEMPLATE_V1)?
        };
        let compiled_tpl = PromptTemplate::from_str(&template_src)?;
        let field = opt_string(&sec, "field", DEFAULT_RAW_FIELD)?;

        let examples: Vec<FewShotExample> = if let Ok(loaded) =
            sec.get_object_as::<Vec<FewShotExample>>("examples")
        {
            loaded.clone()
        } else {
            match sec.get_value("examples") {
                None | Some(ConfigValue::Null) => Vec::new(),
                Some(ConfigValue::Array(items)) => {
                    let mut out = Vec::with_capacity(items.len());
                    for item in items {
                        let ext = config_value_to_ext(item)?;
                        out.push(FewShotExample::from_ext_value(ext)?);
                    }
                    out
                }
                Some(other) => {
                    return Err(config_err(format!(
                        "expected FewShotExample list or null for Raw.v1 'examples', got {other:?}"
                    )));
                }
            }
        };

        let shard_mapper = if let Ok(m) = sec.get_object_as::<ShardMapperKind>("shard_mapper") {
            m.clone()
        } else {
            ShardMapperKind::default()
        };

        let normalizer = if let Ok(n) = sec.get_object_as::<NormalizerKind>("normalizer") {
            n.clone()
        } else {
            NormalizerKind::default()
        };

        let response_parser =
            if let Ok(p) = sec.get_object_as::<TaskResponseParser>("parse_responses") {
                p.clone()
            } else {
                TaskResponseParser::builtin(RAW_PARSER_NAME)
            };

        let shard_reducer = sec
            .get_object_as::<Arc<dyn ShardReducer>>("shard_reducer")
            .ok()
            .cloned();

        // Validate field eagerly before returning factory closure
        let _validated = RawTask::new(
            compiled_tpl.clone(),
            field.clone(),
            examples.clone(),
            shard_mapper.clone(),
            normalizer.clone(),
            response_parser.clone(),
        )?;

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = RawTask::new(
                compiled_tpl.clone(),
                field.clone(),
                examples.clone(),
                shard_mapper.clone(),
                normalizer.clone(),
                response_parser.clone(),
            )?;
            if let Some(ref reducer) = shard_reducer {
                task = task.with_shard_reducer(Arc::clone(reducer));
            }
            Ok(Box::new(task))
        })))
    })?;

    // 4. "llm_models" (46 REST + 6 HF + Mock.v1)
    for spec in REST_MODEL_SPECS {
        hub.register("llm_models", spec.registry_id, move |sec| {
            let backend = build_rest_backend_from_section(spec, &sec)?;
            Ok(Box::new(backend))
        })?;
    }

    for &family in ALL_HF_MODEL_FAMILIES {
        hub.register("llm_models", family.registry_id(), move |sec| {
            let backend = build_hf_backend_from_section(family, &sec)?;
            Ok(Box::new(backend))
        })?;
    }

    hub.register("llm_models", MOCK_MODEL_FACTORY, |sec| {
        let context_length = opt_usize_opt(&sec, "context_length")?;
        let backend_name = opt_string(&sec, "name", MOCK_MODEL_FACTORY)?;
        let mock = if let Some(responses) = opt_string_vec(&sec, "responses")? {
            MockBackend::from_responses(responses)
        } else {
            let fixed = opt_string(&sec, "fixed_response", "")?;
            MockBackend::fixed(fixed)
        }
        .with_name(backend_name)
        .with_context_length(context_length);
        let arc_backend: Arc<dyn LlmBackend> = Arc::new(mock);
        Ok(Box::new(arc_backend))
    })?;

    // 5. "llm_queries" (explicit rejection for Python-only LangChain query helper)
    hub.register("llm_queries", CALL_LANGCHAIN_QUERY_FACTORY, |_sec| {
        Err(reject_unsupported_python_wrapper(
            CALL_LANGCHAIN_QUERY_FACTORY,
        ))
    })?;

    Ok(())
}

/// Build a pre-populated [`RegistryHub`] combining `spacy-training` built-ins with all
/// `spacy-llm` registries (`DQ-328`).
pub fn llm_registry_hub() -> Result<RegistryHub> {
    let mut hub = spacy_training::builtin_training_registry_hub()?;
    register_llm_registries(&mut hub)?;
    Ok(hub)
}

// ---------------------------------------------------------------------------
// 3. TrainingDispatchRegistry (scorable LLMWrapper skeleton)
// ---------------------------------------------------------------------------

/// Register [`LLMWrapper`] as an evaluation-only scorable component in `registry` (`DQ-328`).
pub fn register_llm_dispatch(registry: &mut TrainingDispatchRegistry) {
    registry.register_scorable::<LLMWrapper>();
}

/// Build a pre-populated [`TrainingDispatchRegistry`] with `spacy-llm` dispatch hooks (`DQ-328`).
#[must_use]
pub fn llm_dispatch_registry() -> TrainingDispatchRegistry {
    let mut reg = TrainingDispatchRegistry::new();
    register_llm_dispatch(&mut reg);
    reg
}

// ---------------------------------------------------------------------------
// 4. Top-level convenience entry points (caller custom registries take precedence)
// ---------------------------------------------------------------------------

/// Create a blank [`Language`] pipeline for `lang` with `spacy-llm` factories and registries
/// pre-injected (`DQ-328`).
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, None, None, None)
}

/// Create a blank [`Language`] pipeline for `lang` with explicit optional custom registries
/// taking precedence over the default `spacy-llm` registries (`DQ-328`).
pub fn blank_with_options(
    lang: &str,
    lang_registry: Option<&LanguageRegistry>,
    factory_registry: Option<&FactoryRegistry>,
    registry_hub: Option<&RegistryHub>,
) -> Result<Language> {
    let owned_factories = match factory_registry {
        Some(_) => None,
        None => Some(llm_factory_registry()?),
    };
    let effective_factories = match (&factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_llm::blank_with_options",
            )));
        }
    };
    let owned_hub = match registry_hub {
        Some(_) => None,
        None => Some(llm_registry_hub()?),
    };
    let effective_hub = match (&registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_llm::blank_with_options",
            )));
        }
    };

    let mut cfg = Config::new();
    let mut nlp_sec = ConfigSection::new();
    nlp_sec.insert("lang", ConfigValue::String(lang.to_string()));
    nlp_sec.insert("pipeline", ConfigValue::Array(Vec::new()));
    cfg.root_mut().insert("nlp", ConfigValue::Section(nlp_sec));
    from_config_with_options(
        &cfg,
        FromConfigOptions {
            lang_registry,
            factory_registry: Some(effective_factories),
            registry_hub: Some(effective_hub),
            ..FromConfigOptions::default()
        },
    )
}

/// Assemble a [`Language`] pipeline from `config` with `spacy-llm` factories and registries
/// pre-injected (`DQ-328`).
pub fn from_config(config: &Config) -> Result<Language> {
    from_config_with_options(config, FromConfigOptions::default())
}

/// Assemble a [`Language`] pipeline from `config` with explicit [`FromConfigOptions`], giving
/// caller-supplied registries precedence (`DQ-328`).
pub fn from_config_with_options(
    config: &Config,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_factories = match options.factory_registry {
        Some(_) => None,
        None => Some(llm_factory_registry()?),
    };
    let effective_factories = match (&options.factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_llm::from_config_with_options",
            )));
        }
    };
    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(llm_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_llm::from_config_with_options",
            )));
        }
    };

    let mut nlp = spacy_ml::from_config_with_options(
        config,
        FromConfigOptions {
            factory_registry: Some(effective_factories),
            registry_hub: Some(effective_hub),
            ..options
        },
    )?;
    connect_tok2vec_listeners(&mut nlp)?;
    Ok(nlp)
}

/// Load a [`Language`] pipeline from `path` with `spacy-llm` factories and registries
/// pre-injected (`DQ-328`).
pub fn load_from_disk(path: impl AsRef<Path>) -> Result<Language> {
    load_from_disk_with_options(path, FromConfigOptions::default())
}

/// Load a [`Language`] pipeline from `path` with explicit [`FromConfigOptions`], giving
/// caller-supplied registries precedence (`DQ-328`).
pub fn load_from_disk_with_options(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_factories = match options.factory_registry {
        Some(_) => None,
        None => Some(llm_factory_registry()?),
    };
    let effective_factories = match (&options.factory_registry, &owned_factories) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_llm::load_from_disk_with_options",
            )));
        }
    };
    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(llm_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_llm::load_from_disk_with_options",
            )));
        }
    };

    let mut nlp = spacy_ml::load_from_disk_with_options(
        path,
        FromConfigOptions {
            factory_registry: Some(effective_factories),
            registry_hub: Some(effective_hub),
            ..options
        },
    )?;
    connect_tok2vec_listeners(&mut nlp)?;
    Ok(nlp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_registration_and_missing_keys_fail_explicitly() {
        let mut fac = FactoryRegistry::new();
        register_llm_factories(&mut fac).unwrap();
        let dup_fac = register_llm_factories(&mut fac).unwrap_err();
        assert!(matches!(dup_fac, SpacyError::Registry(_)));

        let mut hub = RegistryHub::new();
        register_llm_registries(&mut hub).unwrap();
        let dup_hub = register_llm_registries(&mut hub).unwrap_err();
        assert!(matches!(dup_hub, SpacyError::Registry(_)));

        // Verify all 5 namespaces and key registrations exist
        assert!(hub.contains("misc", FILE_READER_FACTORY));
        assert!(hub.contains("misc", FEWSHOT_READER_FACTORY));
        assert!(hub.contains("misc", STRIP_NORMALIZER_FACTORY));
        assert!(hub.contains("misc", LOWERCASE_NORMALIZER_FACTORY));
        assert!(hub.contains("llm_tasks", NOOP_TASK_NAME));
        assert!(hub.contains("llm_tasks", NOOP_NO_SHARDS_TASK_NAME));
        assert!(hub.contains("llm_tasks", RAW_TASK_NAME));
        assert!(hub.contains("llm_misc", BATCH_CACHE_FACTORY));
        assert!(hub.contains("llm_misc", N_TOKEN_ESTIMATOR_FACTORY));
        assert!(hub.contains("llm_misc", SHARD_MAPPER_FACTORY));
        assert!(hub.contains("llm_misc", RAW_PARSER_NAME));
        assert!(hub.contains("llm_misc", RAW_SHARD_REDUCER_NAME));
        assert!(hub.contains("llm_queries", CALL_LANGCHAIN_QUERY_FACTORY));
        assert!(hub.contains("llm_models", MOCK_MODEL_FACTORY));
        for spec in REST_MODEL_SPECS {
            assert!(hub.contains("llm_models", spec.registry_id));
        }
        for &family in ALL_HF_MODEL_FAMILIES {
            assert!(hub.contains("llm_models", family.registry_id()));
        }
    }
}
