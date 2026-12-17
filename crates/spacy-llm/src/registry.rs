//! Explicit, global-singleton-free registration across all three spaCy registries
//! (`FactoryRegistry`, `RegistryHub`, `TrainingDispatchRegistry`) covering the full upstream
//! `spacy-llm` v0.7.4 production catalog (`"llm_tasks"` 18, `"llm_misc"` 22, `"misc"` 4,
//! `"llm_models"` 53, `"llm_queries"` 1) plus convenience entry points (`blank`, `from_config`,
//! `load_from_disk`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spacy_core::tokens::doc::AlignmentMode;
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigSection, ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};
use spacy_language::pipeline::{FactoryContext, FactoryRegistry};
use spacy_ml::pipeline::connect_tok2vec_listeners;
use spacy_training::example::Example;
use spacy_training::scorer::ScoreMap;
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
use crate::tasks::entity_linker::{
    CANDIDATE_SELECTOR_NAME, CandidateSelector, DEFAULT_CANDIDATE_TOP_N,
    ENTITY_DESCRIPTION_READER_NAME, ENTITY_LINKER_SHARD_REDUCER_NAME, ENTITY_LINKER_TASK_NAME,
    EntityLinkerShardReducer, EntityLinkerTask, KB_FILE_LOADER_NAME, KB_OBJECT_LOADER_NAME,
    KbCandidateSelector, KbFileLoader, KbLoader, KbObjectLoader, read_entity_descriptions_csv,
};
use crate::tasks::lemma::{
    LEMMA_PARSER_NAME, LEMMA_SCORER_NAME, LEMMA_SHARD_REDUCER_NAME, LEMMA_TASK_NAME,
    LemmaShardReducer, LemmaTask, score_lemmas,
};
use crate::tasks::ner::{NER_SHARD_REDUCER_NAME, NerShardReducer, NerTask, NerVersion};
use crate::tasks::noop::{NOOP_NO_SHARDS_TASK_NAME, NOOP_TASK_NAME, NoOpTask};
use crate::tasks::raw::{
    DEFAULT_RAW_FIELD, RAW_PARSER_NAME, RAW_SHARD_REDUCER_NAME, RAW_TASK_NAME, RawShardReducer,
    RawTask,
};
use crate::tasks::rel::{
    DEFAULT_REL_FIELD, REL_SHARD_REDUCER_NAME, REL_TASK_NAME, RelShardReducer, RelTask,
};
use crate::tasks::sentiment::{
    DEFAULT_SENTIMENT_FIELD, SENTIMENT_SHARD_REDUCER_NAME, SENTIMENT_TASK_NAME,
    SentimentShardReducer, SentimentTask,
};
use crate::tasks::sharding::{
    DEFAULT_SHARD_BUFFER_FRAC, ShardMapperKind, WhitespaceTokenEstimator,
};
use crate::tasks::span::{
    LABEL_CHECK_COT_NAME, LABEL_CHECK_NAME, SpanLabelCheckKind, parse_alignment_mode,
};
use crate::tasks::spancat::{
    DEFAULT_SPANS_KEY, SPANCAT_SHARD_REDUCER_NAME, SpanCatShardReducer, SpanCatTask, SpanCatVersion,
};
use crate::tasks::summarization::{
    DEFAULT_SUMMARIZATION_FIELD, SUMMARIZATION_SHARD_REDUCER_NAME, SUMMARIZATION_TASK_NAME,
    SummarizationShardReducer, SummarizationTask,
};
use crate::tasks::textcat::{
    TEXTCAT_SHARD_REDUCER_NAME, TextCatShardReducer, TextCatTask, TextCatVersion,
};
use crate::tasks::translation::{
    DEFAULT_TRANSLATION_FIELD, TRANSLATION_SHARD_REDUCER_NAME, TRANSLATION_TASK_NAME,
    TranslationShardReducer, TranslationTask,
};
use crate::templates::{
    DEFAULT_ENTITY_LINKER_TEMPLATE_V1, DEFAULT_LEMMA_TEMPLATE_V1, DEFAULT_NER_TEMPLATE_V1,
    DEFAULT_NER_TEMPLATE_V2, DEFAULT_NER_TEMPLATE_V3, DEFAULT_RAW_TEMPLATE_V1,
    DEFAULT_REL_TEMPLATE_V1, DEFAULT_SENTIMENT_TEMPLATE_V1, DEFAULT_SPANCAT_TEMPLATE_V1,
    DEFAULT_SPANCAT_TEMPLATE_V2, DEFAULT_SPANCAT_TEMPLATE_V3, DEFAULT_SUMMARIZATION_TEMPLATE_V1,
    DEFAULT_TEXTCAT_TEMPLATE_V1, DEFAULT_TEXTCAT_TEMPLATE_V2, DEFAULT_TEXTCAT_TEMPLATE_V3,
    DEFAULT_TRANSLATION_TEMPLATE_V1, PromptTemplate,
};
use crate::ty::{
    FewShotExample, LlmBackend, LlmTask, ShardReducer, TaskResponseParser, TokenEstimator,
};

// DD:DQ-328 — Provide explicit 3-registry builders (FactoryRegistry, RegistryHub, TrainingDispatchRegistry) and convenience entry points (blank, from_config, load_from_disk) with caller custom registry precedence.
// DD:DQ-340 — Complete all 5 upstream spacy-llm 0.7.4 production namespaces ("llm_tasks" 18, "llm_misc" 22, "misc" 4, "llm_models" 53, "llm_queries" 1) and ScorablePipe evaluation dispatch.
// DD:rej:catalogue-entry-points — Register all factories explicitly without global mutable singletons or runtime plugin scanning.

type TaskBuilderFn = dyn Fn(Option<&Arc<Vocab>>) -> Result<Box<dyn LlmTask>> + Send + Sync;

/// Cloneable factory handle placed in `RegistryHub` (`@llm_tasks`) that constructs an owned
/// `Box<dyn LlmTask>` when assembled into [`LLMWrapper`].
#[derive(Clone)]
pub struct RegisteredLlmTask {
    builder: Arc<TaskBuilderFn>,
}

impl std::fmt::Debug for RegisteredLlmTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RegisteredLlmTask(<builder>)")
    }
}

impl RegisteredLlmTask {
    /// Wrap a vocab-independent task-construction closure into a [`RegisteredLlmTask`].
    #[must_use]
    pub fn new<F>(builder: F) -> Self
    where
        F: Fn() -> Result<Box<dyn LlmTask>> + Send + Sync + 'static,
    {
        Self {
            builder: Arc::new(move |_| builder()),
        }
    }

    /// Wrap a vocab-aware task-construction closure (such as `spacy.EntityLinker.v1` with a
    /// [`RegisteredCandidateSelector`]) into a [`RegisteredLlmTask`].
    #[must_use]
    pub fn new_with_vocab<F>(builder: F) -> Self
    where
        F: Fn(Option<&Arc<Vocab>>) -> Result<Box<dyn LlmTask>> + Send + Sync + 'static,
    {
        Self {
            builder: Arc::new(builder),
        }
    }

    /// Instantiate a fresh owned [`LlmTask`] without an explicit [`Vocab`].
    pub fn build(&self) -> Result<Box<dyn LlmTask>> {
        (self.builder)(None)
    }

    /// Instantiate a fresh owned [`LlmTask`] bound to `vocab`.
    pub fn build_with_vocab(&self, vocab: &Arc<Vocab>) -> Result<Box<dyn LlmTask>> {
        (self.builder)(Some(vocab))
    }
}

type LlmScorerFn = dyn Fn(&[Example]) -> Result<ScoreMap> + Send + Sync;
type EntityDescReaderFn = dyn Fn(&Path) -> Result<BTreeMap<String, String>> + Send + Sync;

/// Cloneable scorer handle registered under `@llm_misc` (for example `spacy.LemmaScorer.v1`).
#[derive(Clone)]
pub struct RegisteredLlmScorer {
    func: Arc<LlmScorerFn>,
}

impl std::fmt::Debug for RegisteredLlmScorer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RegisteredLlmScorer(<fn>)")
    }
}

impl RegisteredLlmScorer {
    /// Wrap a scoring function into a [`RegisteredLlmScorer`].
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&[Example]) -> Result<ScoreMap> + Send + Sync + 'static,
    {
        Self {
            func: Arc::new(func),
        }
    }

    /// Evaluate `examples`.
    pub fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        (self.func)(examples)
    }
}

/// Cloneable entity-description reader handle registered as `spacy.EntityDescriptionReader.v1`.
#[derive(Clone)]
pub struct RegisteredEntityDescReader {
    func: Arc<EntityDescReaderFn>,
}

impl std::fmt::Debug for RegisteredEntityDescReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RegisteredEntityDescReader(<fn>)")
    }
}

impl RegisteredEntityDescReader {
    /// Wrap an entity-description CSV reader function.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&Path) -> Result<BTreeMap<String, String>> + Send + Sync + 'static,
    {
        Self {
            func: Arc::new(func),
        }
    }

    /// Read entity descriptions from `path`.
    pub fn read(&self, path: &Path) -> Result<BTreeMap<String, String>> {
        (self.func)(path)
    }
}

/// Lazy candidate-selector builder registered as `spacy.CandidateSelector.v1` that materializes
/// a [`KbCandidateSelector`] once bound to a pipeline [`Vocab`].
#[derive(Clone)]
pub struct RegisteredCandidateSelector {
    kb_loader: Arc<dyn KbLoader>,
    top_n: usize,
}

impl std::fmt::Debug for RegisteredCandidateSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredCandidateSelector")
            .field("top_n", &self.top_n)
            .finish_non_exhaustive()
    }
}

impl RegisteredCandidateSelector {
    /// Construct a validated [`RegisteredCandidateSelector`], rejecting `top_n == 0`.
    pub fn new(kb_loader: Arc<dyn KbLoader>, top_n: usize) -> Result<Self> {
        if top_n == 0 {
            return Err(config_err("CandidateSelector top_n must be > 0"));
        }
        Ok(Self { kb_loader, top_n })
    }

    /// Materialize a [`KbCandidateSelector`] against `vocab`.
    pub fn initialize(&self, vocab: Arc<Vocab>) -> Result<Arc<dyn CandidateSelector>> {
        let selector =
            KbCandidateSelector::from_loader(self.kb_loader.as_ref(), vocab, self.top_n)?;
        Ok(Arc::new(selector))
    }

    /// Return the configured `top_n` limit.
    #[must_use]
    pub const fn top_n(&self) -> usize {
        self.top_n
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

/// Extract labels from either a string array (`["PER", "ORG"]`) or a comma-delimited string
/// (`"PER, ORG"`), matching upstream `split_labels`.
fn opt_labels(sec: &ResolvedSection, key: &str) -> Result<Vec<String>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(Vec::new()),
        Some(ConfigValue::String(s)) => Ok(s
            .split(',')
            .map(|part| part.trim().to_string())
            .filter(|part| !part.is_empty())
            .collect()),
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::String(s) => out.push(s.clone()),
                    other => {
                        return Err(config_err(format!(
                            "expected string label in '{key}', got {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(config_err(format!(
            "expected string or string array for '{key}', got {other:?}"
        ))),
    }
}

fn extract_template(sec: &ResolvedSection, default_tpl: &str) -> Result<PromptTemplate> {
    let src = if let Ok(loaded) = sec.get_object_as::<String>("template") {
        loaded.clone()
    } else {
        opt_string(sec, "template", default_tpl)?
    };
    PromptTemplate::from_str(&src)
}

fn extract_examples(sec: &ResolvedSection, task_name: &str) -> Result<Vec<FewShotExample>> {
    if let Ok(loaded) = sec.get_object_as::<Vec<FewShotExample>>("examples") {
        return Ok(loaded.clone());
    }
    match sec.get_value("examples") {
        None | Some(ConfigValue::Null) => Ok(Vec::new()),
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let ext = config_value_to_ext(item)?;
                out.push(FewShotExample::from_ext_value(ext)?);
            }
            Ok(out)
        }
        Some(other) => Err(config_err(format!(
            "expected FewShotExample list or null for {task_name} 'examples', got {other:?}"
        ))),
    }
}

fn extract_shard_mapper(sec: &ResolvedSection) -> ShardMapperKind {
    if let Ok(m) = sec.get_object_as::<ShardMapperKind>("shard_mapper") {
        m.clone()
    } else {
        ShardMapperKind::default()
    }
}

fn extract_normalizer(sec: &ResolvedSection) -> NormalizerKind {
    if let Ok(n) = sec.get_object_as::<NormalizerKind>("normalizer") {
        n.clone()
    } else {
        NormalizerKind::default()
    }
}

fn extract_response_parser(sec: &ResolvedSection, default_name: &str) -> TaskResponseParser {
    if let Ok(p) = sec.get_object_as::<TaskResponseParser>("parse_responses") {
        p.clone()
    } else {
        TaskResponseParser::builtin(default_name)
    }
}

fn extract_shard_reducer(sec: &ResolvedSection) -> Option<Arc<dyn ShardReducer>> {
    sec.get_object_as::<Arc<dyn ShardReducer>>("shard_reducer")
        .ok()
        .cloned()
}

fn extract_alignment_mode(sec: &ResolvedSection) -> Result<AlignmentMode> {
    match sec.get_value("alignment_mode") {
        None | Some(ConfigValue::Null) => Ok(AlignmentMode::Contract),
        Some(ConfigValue::String(s)) => parse_alignment_mode(s),
        Some(other) => Err(config_err(format!(
            "expected string for 'alignment_mode', got {other:?}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. FactoryRegistry ("llm")
// ---------------------------------------------------------------------------

/// Register the `"llm"` ([`LLMWrapper`]) pipeline component factory into `registry`.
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
                .build_with_vocab(ctx.vocab())?;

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

/// Build a pre-populated [`FactoryRegistry`] combining `spacy-ml` built-ins with `"llm"`.
pub fn llm_factory_registry() -> Result<FactoryRegistry> {
    let mut reg = spacy_ml::builtin_factory_registry()?;
    register_llm_factories(&mut reg)?;
    Ok(reg)
}

// ---------------------------------------------------------------------------
// 2. RegistryHub (all 5 upstream namespaces — complete v0.7.4 production catalog)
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

fn register_ner_factory(
    hub: &mut RegistryHub,
    version: NerVersion,
    default_tpl: &'static str,
) -> Result<()> {
    let task_name = version.task_name();
    hub.register("llm_tasks", task_name, move |sec| {
        let template = extract_template(&sec, default_tpl)?;
        let labels = opt_labels(&sec, "labels")?;
        let label_definitions = opt_string_map(&sec, "label_definitions")?;
        let examples = extract_examples(&sec, task_name)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, task_name);
        let alignment_mode = extract_alignment_mode(&sec)?;
        let case_sensitive = opt_bool(&sec, "case_sensitive_matching", false)?;
        let single_match = opt_bool(&sec, "single_match", false)?;
        let description = opt_string_opt(&sec, "description")?;
        let shard_reducer = extract_shard_reducer(&sec);

        let _validated = NerTask::new(
            version,
            template.clone(),
            labels.clone(),
            label_definitions.clone(),
            examples.clone(),
            shard_mapper.clone(),
            normalizer.clone(),
            response_parser.clone(),
            alignment_mode,
            case_sensitive,
            single_match,
            description.clone(),
        )?;

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = NerTask::new(
                version,
                template.clone(),
                labels.clone(),
                label_definitions.clone(),
                examples.clone(),
                shard_mapper.clone(),
                normalizer.clone(),
                response_parser.clone(),
                alignment_mode,
                case_sensitive,
                single_match,
                description.clone(),
            )?;
            if let Some(ref reducer) = shard_reducer {
                task = task.with_shard_reducer(Arc::clone(reducer));
            }
            Ok(Box::new(task))
        })))
    })
}

fn register_spancat_factory(
    hub: &mut RegistryHub,
    version: SpanCatVersion,
    default_tpl: &'static str,
) -> Result<()> {
    let task_name = version.task_name();
    hub.register("llm_tasks", task_name, move |sec| {
        let template = extract_template(&sec, default_tpl)?;
        let labels = opt_labels(&sec, "labels")?;
        let label_definitions = opt_string_map(&sec, "label_definitions")?;
        let examples = extract_examples(&sec, task_name)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, task_name);
        let alignment_mode = extract_alignment_mode(&sec)?;
        let case_sensitive = opt_bool(&sec, "case_sensitive_matching", false)?;
        let single_match = opt_bool(&sec, "single_match", false)?;
        let spans_key = opt_string(&sec, "spans_key", DEFAULT_SPANS_KEY)?;
        let description = opt_string_opt(&sec, "description")?;
        let shard_reducer = extract_shard_reducer(&sec);

        let _validated = SpanCatTask::new(
            version,
            template.clone(),
            labels.clone(),
            label_definitions.clone(),
            examples.clone(),
            shard_mapper.clone(),
            normalizer.clone(),
            response_parser.clone(),
            alignment_mode,
            case_sensitive,
            single_match,
            spans_key.clone(),
            description.clone(),
        )?;

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = SpanCatTask::new(
                version,
                template.clone(),
                labels.clone(),
                label_definitions.clone(),
                examples.clone(),
                shard_mapper.clone(),
                normalizer.clone(),
                response_parser.clone(),
                alignment_mode,
                case_sensitive,
                single_match,
                spans_key.clone(),
                description.clone(),
            )?;
            if let Some(ref reducer) = shard_reducer {
                task = task.with_shard_reducer(Arc::clone(reducer));
            }
            Ok(Box::new(task))
        })))
    })
}

fn register_textcat_factory(
    hub: &mut RegistryHub,
    version: TextCatVersion,
    default_tpl: &'static str,
) -> Result<()> {
    let task_name = version.task_name();
    hub.register("llm_tasks", task_name, move |sec| {
        let template = extract_template(&sec, default_tpl)?;
        let labels = opt_labels(&sec, "labels")?;
        let label_definitions = opt_string_map(&sec, "label_definitions")?;
        let examples = extract_examples(&sec, task_name)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, task_name);
        let exclusive_classes = opt_bool(&sec, "exclusive_classes", false)?;
        let allow_none = opt_bool(&sec, "allow_none", true)?;
        let verbose = opt_bool(&sec, "verbose", false)?;
        let shard_reducer = extract_shard_reducer(&sec);

        let _validated = TextCatTask::new(
            version,
            template.clone(),
            labels.clone(),
            label_definitions.clone(),
            examples.clone(),
            shard_mapper.clone(),
            normalizer.clone(),
            response_parser.clone(),
            exclusive_classes,
            allow_none,
            verbose,
        )?;

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = TextCatTask::new(
                version,
                template.clone(),
                labels.clone(),
                label_definitions.clone(),
                examples.clone(),
                shard_mapper.clone(),
                normalizer.clone(),
                response_parser.clone(),
                exclusive_classes,
                allow_none,
                verbose,
            )?;
            if let Some(ref reducer) = shard_reducer {
                task = task.with_shard_reducer(Arc::clone(reducer));
            }
            Ok(Box::new(task))
        })))
    })
}

/// Register the complete upstream `spacy-llm` v0.7.4 production catalog across all 5 namespaces
/// (`"misc"` 4, `"llm_misc"` 22, `"llm_tasks"` 18, `"llm_models"` 53, `"llm_queries"` 1) into
/// `hub`.
///
/// Rejects duplicate registration with [`SpacyError::Registry`].
pub fn register_llm_registries(hub: &mut RegistryHub) -> Result<()> {
    // -----------------------------------------------------------------------
    // 1. "misc" (4 entries: readers + normalizers)
    // -----------------------------------------------------------------------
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

    // -----------------------------------------------------------------------
    // 2. "llm_misc" (22 entries: cache, sharding, parsers, reducers, checks, KB helpers, scorer)
    // -----------------------------------------------------------------------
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

    hub.register("llm_misc", LABEL_CHECK_NAME, |_sec| {
        Ok(Box::new(SpanLabelCheckKind::Standard))
    })?;

    hub.register("llm_misc", LABEL_CHECK_COT_NAME, |_sec| {
        Ok(Box::new(SpanLabelCheckKind::ChainOfThought))
    })?;

    hub.register("llm_misc", NER_SHARD_REDUCER_NAME, |_sec| {
        let reducer: Arc<dyn ShardReducer> = Arc::new(NerShardReducer::new());
        Ok(Box::new(reducer))
    })?;

    hub.register("llm_misc", SPANCAT_SHARD_REDUCER_NAME, |_sec| {
        let reducer: Arc<dyn ShardReducer> = Arc::new(SpanCatShardReducer::new());
        Ok(Box::new(reducer))
    })?;

    hub.register("llm_misc", TEXTCAT_SHARD_REDUCER_NAME, |_sec| {
        let reducer: Arc<dyn ShardReducer> = Arc::new(TextCatShardReducer::new());
        Ok(Box::new(reducer))
    })?;

    hub.register("llm_misc", LEMMA_PARSER_NAME, |_sec| {
        Ok(Box::new(TaskResponseParser::builtin(LEMMA_PARSER_NAME)))
    })?;

    hub.register("llm_misc", LEMMA_SCORER_NAME, |_sec| {
        Ok(Box::new(RegisteredLlmScorer::new(score_lemmas)))
    })?;

    hub.register("llm_misc", LEMMA_SHARD_REDUCER_NAME, |_sec| {
        let reducer: Arc<dyn ShardReducer> = Arc::new(LemmaShardReducer::new());
        Ok(Box::new(reducer))
    })?;

    hub.register("llm_misc", REL_SHARD_REDUCER_NAME, |sec| {
        let field = opt_string(&sec, "field", DEFAULT_REL_FIELD)?;
        let reducer: Arc<dyn ShardReducer> = Arc::new(RelShardReducer::new(field)?);
        Ok(Box::new(reducer))
    })?;

    hub.register("llm_misc", ENTITY_DESCRIPTION_READER_NAME, |_sec| {
        Ok(Box::new(RegisteredEntityDescReader::new(|path: &Path| {
            read_entity_descriptions_csv(path)
        })))
    })?;

    hub.register("llm_misc", KB_FILE_LOADER_NAME, |sec| {
        let path = req_string(&sec, "path")?;
        let loader: Arc<dyn KbLoader> = Arc::new(KbFileLoader::new(path)?);
        Ok(Box::new(loader))
    })?;

    hub.register("llm_misc", KB_OBJECT_LOADER_NAME, |sec| {
        let path = req_string(&sec, "path")?;
        let nlp_path = opt_string_opt(&sec, "nlp_path")?.map(PathBuf::from);
        let desc_path = opt_string_opt(&sec, "desc_path")?.map(PathBuf::from);
        let loader: Arc<dyn KbLoader> = Arc::new(KbObjectLoader::new(path, nlp_path, desc_path)?);
        Ok(Box::new(loader))
    })?;

    hub.register("llm_misc", CANDIDATE_SELECTOR_NAME, |sec| {
        let loader = sec
            .get_object_as::<Arc<dyn KbLoader>>("kb_loader")
            .map_err(|_| {
                config_err(
                    "spacy.CandidateSelector.v1 requires a resolved 'kb_loader' (KBFileLoader.v1 or KBObjectLoader.v1)",
                )
            })?
            .clone();
        let top_n = opt_usize(&sec, "top_n", DEFAULT_CANDIDATE_TOP_N)?;
        let reg_sel = RegisteredCandidateSelector::new(loader, top_n)?;
        Ok(Box::new(reg_sel))
    })?;

    hub.register("llm_misc", ENTITY_LINKER_SHARD_REDUCER_NAME, |_sec| {
        let reducer: Arc<dyn ShardReducer> = Arc::new(EntityLinkerShardReducer::new());
        Ok(Box::new(reducer))
    })?;

    hub.register("llm_misc", SENTIMENT_SHARD_REDUCER_NAME, |sec| {
        let field = opt_string(&sec, "field", DEFAULT_SENTIMENT_FIELD)?;
        let reducer: Arc<dyn ShardReducer> = Arc::new(SentimentShardReducer::new(field)?);
        Ok(Box::new(reducer))
    })?;

    hub.register("llm_misc", SUMMARIZATION_SHARD_REDUCER_NAME, |sec| {
        let field = opt_string(&sec, "field", DEFAULT_SUMMARIZATION_FIELD)?;
        let reducer: Arc<dyn ShardReducer> = Arc::new(SummarizationShardReducer::new(field)?);
        Ok(Box::new(reducer))
    })?;

    hub.register("llm_misc", TRANSLATION_SHARD_REDUCER_NAME, |sec| {
        let field = opt_string(&sec, "field", DEFAULT_TRANSLATION_FIELD)?;
        let reducer: Arc<dyn ShardReducer> = Arc::new(TranslationShardReducer::new(field)?);
        Ok(Box::new(reducer))
    })?;

    // -----------------------------------------------------------------------
    // 3. "llm_tasks" (18 entries: NoOp x2, Raw, NER v1~v3, SpanCat v1~v3, TextCat v1~v3,
    //                 Lemma, REL, EntityLinker, Sentiment, Summarization, Translation)
    // -----------------------------------------------------------------------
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
        let compiled_tpl = extract_template(&sec, DEFAULT_RAW_TEMPLATE_V1)?;
        let field = opt_string(&sec, "field", DEFAULT_RAW_FIELD)?;
        let examples = extract_examples(&sec, RAW_TASK_NAME)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, RAW_PARSER_NAME);
        let shard_reducer = extract_shard_reducer(&sec);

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

    register_ner_factory(hub, NerVersion::V1, DEFAULT_NER_TEMPLATE_V1)?;
    register_ner_factory(hub, NerVersion::V2, DEFAULT_NER_TEMPLATE_V2)?;
    register_ner_factory(hub, NerVersion::V3, DEFAULT_NER_TEMPLATE_V3)?;

    register_spancat_factory(hub, SpanCatVersion::V1, DEFAULT_SPANCAT_TEMPLATE_V1)?;
    register_spancat_factory(hub, SpanCatVersion::V2, DEFAULT_SPANCAT_TEMPLATE_V2)?;
    register_spancat_factory(hub, SpanCatVersion::V3, DEFAULT_SPANCAT_TEMPLATE_V3)?;

    register_textcat_factory(hub, TextCatVersion::V1, DEFAULT_TEXTCAT_TEMPLATE_V1)?;
    register_textcat_factory(hub, TextCatVersion::V2, DEFAULT_TEXTCAT_TEMPLATE_V2)?;
    register_textcat_factory(hub, TextCatVersion::V3, DEFAULT_TEXTCAT_TEMPLATE_V3)?;

    hub.register("llm_tasks", LEMMA_TASK_NAME, |sec| {
        let template = extract_template(&sec, DEFAULT_LEMMA_TEMPLATE_V1)?;
        let examples = extract_examples(&sec, LEMMA_TASK_NAME)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, LEMMA_PARSER_NAME);
        let shard_reducer = extract_shard_reducer(&sec);

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = LemmaTask::new(
                template.clone(),
                examples.clone(),
                shard_mapper.clone(),
                normalizer.clone(),
                response_parser.clone(),
            );
            if let Some(ref reducer) = shard_reducer {
                task = task.with_shard_reducer(Arc::clone(reducer));
            }
            Ok(Box::new(task))
        })))
    })?;

    hub.register("llm_tasks", REL_TASK_NAME, |sec| {
        let template = extract_template(&sec, DEFAULT_REL_TEMPLATE_V1)?;
        let labels = opt_labels(&sec, "labels")?;
        let label_definitions = opt_string_map(&sec, "label_definitions")?;
        let examples = extract_examples(&sec, REL_TASK_NAME)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, REL_TASK_NAME);
        let verbose = opt_bool(&sec, "verbose", false)?;
        let shard_reducer = extract_shard_reducer(&sec);

        let _validated = RelTask::new(
            template.clone(),
            labels.clone(),
            label_definitions.clone(),
            examples.clone(),
            shard_mapper.clone(),
            normalizer.clone(),
            response_parser.clone(),
            verbose,
        )?;

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = RelTask::new(
                template.clone(),
                labels.clone(),
                label_definitions.clone(),
                examples.clone(),
                shard_mapper.clone(),
                normalizer.clone(),
                response_parser.clone(),
                verbose,
            )?;
            if let Some(ref reducer) = shard_reducer {
                task = task.with_shard_reducer(Arc::clone(reducer));
            }
            Ok(Box::new(task))
        })))
    })?;

    hub.register("llm_tasks", ENTITY_LINKER_TASK_NAME, |sec| {
        let template = extract_template(&sec, DEFAULT_ENTITY_LINKER_TEMPLATE_V1)?;
        let examples = extract_examples(&sec, ENTITY_LINKER_TASK_NAME)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, ENTITY_LINKER_TASK_NAME);
        let shard_reducer = extract_shard_reducer(&sec);
        let lazy_selector = sec
            .get_object_as::<RegisteredCandidateSelector>("candidate_selector")
            .ok()
            .cloned();
        let ready_selector = sec
            .get_object_as::<Arc<dyn CandidateSelector>>("candidate_selector")
            .ok()
            .cloned();

        Ok(Box::new(RegisteredLlmTask::new_with_vocab(
            move |vocab_opt| {
                let mut task = EntityLinkerTask::new(
                    template.clone(),
                    examples.clone(),
                    shard_mapper.clone(),
                    normalizer.clone(),
                    response_parser.clone(),
                );
                if let Some(ref sel) = ready_selector {
                    task.set_candidate_selector(Arc::clone(sel))?;
                } else if let Some(ref lazy) = lazy_selector {
                    let vocab = match vocab_opt {
                        Some(v) => Arc::clone(v),
                        None => Arc::new(Vocab::new()),
                    };
                    let sel = lazy.initialize(vocab)?;
                    task.set_candidate_selector(sel)?;
                }
                if let Some(ref reducer) = shard_reducer {
                    task = task.with_shard_reducer(Arc::clone(reducer));
                }
                Ok(Box::new(task))
            },
        )))
    })?;

    hub.register("llm_tasks", SENTIMENT_TASK_NAME, |sec| {
        let template = extract_template(&sec, DEFAULT_SENTIMENT_TEMPLATE_V1)?;
        let field = opt_string(&sec, "field", DEFAULT_SENTIMENT_FIELD)?;
        let examples = extract_examples(&sec, SENTIMENT_TASK_NAME)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, SENTIMENT_TASK_NAME);
        let shard_reducer = extract_shard_reducer(&sec);

        let _validated = SentimentTask::new(
            template.clone(),
            field.clone(),
            examples.clone(),
            shard_mapper.clone(),
            normalizer.clone(),
            response_parser.clone(),
        )?;

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = SentimentTask::new(
                template.clone(),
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

    hub.register("llm_tasks", SUMMARIZATION_TASK_NAME, |sec| {
        let template = extract_template(&sec, DEFAULT_SUMMARIZATION_TEMPLATE_V1)?;
        let field = opt_string(&sec, "field", DEFAULT_SUMMARIZATION_FIELD)?;
        let max_n_words = opt_usize_opt(&sec, "max_n_words")?;
        let examples = extract_examples(&sec, SUMMARIZATION_TASK_NAME)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, SUMMARIZATION_TASK_NAME);
        let shard_reducer = extract_shard_reducer(&sec);

        let _validated = SummarizationTask::new(
            template.clone(),
            field.clone(),
            max_n_words,
            examples.clone(),
            shard_mapper.clone(),
            normalizer.clone(),
            response_parser.clone(),
        )?;

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = SummarizationTask::new(
                template.clone(),
                field.clone(),
                max_n_words,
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

    hub.register("llm_tasks", TRANSLATION_TASK_NAME, |sec| {
        let template = extract_template(&sec, DEFAULT_TRANSLATION_TEMPLATE_V1)?;
        let field = opt_string(&sec, "field", DEFAULT_TRANSLATION_FIELD)?;
        let target_lang = req_string(&sec, "target_lang")?;
        let source_lang = opt_string_opt(&sec, "source_lang")?;
        let examples = extract_examples(&sec, TRANSLATION_TASK_NAME)?;
        let shard_mapper = extract_shard_mapper(&sec);
        let normalizer = extract_normalizer(&sec);
        let response_parser = extract_response_parser(&sec, TRANSLATION_TASK_NAME);
        let shard_reducer = extract_shard_reducer(&sec);

        let _validated = TranslationTask::new(
            template.clone(),
            field.clone(),
            target_lang.clone(),
            source_lang.clone(),
            examples.clone(),
            shard_mapper.clone(),
            normalizer.clone(),
            response_parser.clone(),
        )?;

        Ok(Box::new(RegisteredLlmTask::new(move || {
            let mut task = TranslationTask::new(
                template.clone(),
                field.clone(),
                target_lang.clone(),
                source_lang.clone(),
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

    // -----------------------------------------------------------------------
    // 4. "llm_models" (53 entries: 46 REST + 6 HF + Mock.v1)
    // -----------------------------------------------------------------------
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

    // -----------------------------------------------------------------------
    // 5. "llm_queries" (1 entry: explicit rejection for Python-only LangChain query helper)
    // -----------------------------------------------------------------------
    hub.register("llm_queries", CALL_LANGCHAIN_QUERY_FACTORY, |_sec| {
        Err(reject_unsupported_python_wrapper(
            CALL_LANGCHAIN_QUERY_FACTORY,
        ))
    })?;

    Ok(())
}

/// Build a pre-populated [`RegistryHub`] combining `spacy-training` built-ins with all
/// `spacy-llm` registries.
pub fn llm_registry_hub() -> Result<RegistryHub> {
    let mut hub = spacy_training::builtin_training_registry_hub()?;
    register_llm_registries(&mut hub)?;
    Ok(hub)
}

// ---------------------------------------------------------------------------
// 3. TrainingDispatchRegistry (evaluation-only ScorablePipe dispatch for LLMWrapper)
// ---------------------------------------------------------------------------

/// Register [`LLMWrapper`] as an evaluation-only scorable component in `registry`.
pub fn register_llm_dispatch(registry: &mut TrainingDispatchRegistry) {
    registry.register_scorable::<LLMWrapper>();
}

/// Build a pre-populated [`TrainingDispatchRegistry`] with `spacy-llm` dispatch hooks.
#[must_use]
pub fn llm_dispatch_registry() -> TrainingDispatchRegistry {
    let mut reg = TrainingDispatchRegistry::new();
    register_llm_dispatch(&mut reg);
    reg
}

// ---------------------------------------------------------------------------
// 4. Top-level convenience entry points (caller custom registries take precedence)
// ---------------------------------------------------------------------------

/// Creates a blank [`Language`] pipeline for `lang` with all `spacy-llm` factories
/// and five-namespace registries pre-injected.
///
/// Corresponds to Python `spacy.blank(lang)` with `spacy-llm` entry points loaded.
///
/// # Errors
///
/// Returns an error if `lang` is unregistered or registry construction fails.
///
/// # Examples
///
/// ```rust
/// use spacy_llm::blank;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("en")?;
/// assert_eq!(nlp.lang(), "en");
/// # Ok(())
/// # }
/// ```
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, None, None, None)
}

/// Create a blank [`Language`] pipeline for `lang` with explicit optional custom registries
/// taking precedence over the default `spacy-llm` registries.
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
/// pre-injected.
pub fn from_config(config: &Config) -> Result<Language> {
    from_config_with_options(config, FromConfigOptions::default())
}

/// Assemble a [`Language`] pipeline from `config` with explicit [`FromConfigOptions`], giving
/// caller-supplied registries precedence.
pub fn from_config_with_options(
    config: &Config,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_langs = match options.lang_registry {
        Some(_) => None,
        None => Some(spacy_rules::builtin_language_registry()?),
    };
    let effective_langs = match (options.lang_registry, &owned_langs) {
        (Some(reg), _) => reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in spacy_llm::from_config_with_options",
            )));
        }
    };

    let owned_factories = match options.factory_registry {
        Some(_) => None,
        None => Some(llm_factory_registry()?),
    };
    let effective_factories = match (options.factory_registry, &owned_factories) {
        (Some(reg), _) => reg,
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
    let effective_hub = match (options.registry_hub, &owned_hub) {
        (Some(hub), _) => hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_llm::from_config_with_options",
            )));
        }
    };

    let mut nlp = Language::from_config_with_options(
        config,
        FromConfigOptions {
            lang_registry: Some(effective_langs),
            factory_registry: Some(effective_factories),
            registry_hub: Some(effective_hub),
            ..options
        },
    )?;
    connect_tok2vec_listeners(&mut nlp)?;
    Ok(nlp)
}

/// Load a persisted [`Language`] pipeline containing `"llm"` components from `path`.
pub fn load_from_disk(path: impl AsRef<Path>) -> Result<Language> {
    load_from_disk_with_options(path, FromConfigOptions::default())
}

/// Load a persisted [`Language`] pipeline containing `"llm"` components from `path` with explicit
/// [`FromConfigOptions`], giving caller-supplied registries precedence.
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
    fn all_five_namespaces_match_upstream_v074_production_counts_and_reject_duplicates() {
        let mut hub = RegistryHub::new();
        register_llm_registries(&mut hub).unwrap();

        assert_eq!(hub.names("misc").len(), 4);
        assert_eq!(hub.names("llm_misc").len(), 22);
        assert_eq!(hub.names("llm_tasks").len(), 18);
        assert_eq!(hub.names("llm_models").len(), 53);
        assert_eq!(hub.names("llm_queries").len(), 1);

        assert!(register_llm_registries(&mut hub).is_err());

        let mut factories = FactoryRegistry::new();
        register_llm_factories(&mut factories).unwrap();
        assert!(register_llm_factories(&mut factories).is_err());

        // Missing task section fails explicitly
        let mut bad_cfg = Config::from_str(
            r#"
[nlp]
lang = "xx"
pipeline = ["llm"]

[components]

[components.llm]
factory = "llm"
"#,
        )
        .unwrap();
        let _ = &mut bad_cfg;
        assert!(from_config(&bad_cfg).is_err());

        // LangChain query factory fails with Config error
        let lc_cfg = Config::from_str(
            r#"
[q]
@llm_queries = "spacy.CallLangChain.v1"
"#,
        )
        .unwrap();
        assert!(matches!(lc_cfg.resolve(&hub), Err(SpacyError::Config(_))));
    }
}
