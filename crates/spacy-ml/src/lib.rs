//! Pure safe Rust Thinc-compatible neural layers, transition parsing engine,
//! trainable NLP pipeline components, and top-level [`load`] / [`load_with_options`]
//! assembly entry points for `spacy-resf`.
//!
//! # Feature Flags
//!
//! | Feature | Default | Description |
//! | --- | --- | --- |
//! | `default` | Yes | Pure safe Rust CPU execution via `spacy-resf-tensor` |
//! | `cuda` | No | Forwards NVIDIA CUDA acceleration to `spacy-resf-tensor/cuda` |
//! | `apple-accelerate` | No | Forwards macOS Apple Accelerate acceleration to `spacy-resf-tensor/apple-accelerate` |
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_language::AddPipeOptions;
//! use spacy_ml::blank;
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let mut nlp = blank("en")?;
//! nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
//! nlp.add_pipe("tagger", AddPipeOptions::default())?;
//! assert_eq!(nlp.pipe_names(), vec!["sentencizer", "tagger"]);
//!
//! let doc = nlp.make_doc("Rust builds safe pipelines.")?;
//! assert_eq!(doc.len(), 5);
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`thinc`] | [`Model`], [`LayerOp`], [`Backprop`], [`Initializer`], deterministic [`Rng`], and `gradcheck` |
//! | [`models`] | Built-in `spacy.*` architectures, embeddings, reducers, listeners, and [`builtin_registry_hub`] |
//! | [`parser_internals`] | [`ArcEager`] and [`BiluoPushDown`] transition systems, greedy/beam decoders, and [`deprojectivize`] |
//! | [`pipeline`] | [`Tok2Vec`], [`Tagger`], [`Morphologizer`], [`Senter`], [`TextCategorizer`], [`SpanCategorizer`], [`EditTreeLemmatizer`], [`DependencyParser`], [`EntityRecognizer`], [`EntityLinker`], and [`set_pipeline_ops`] |
//! | [`util`] | Model path resolution, [`from_config`], and [`load_from_disk`] helpers |

#![deny(unsafe_code)]

pub(crate) mod diag;
pub mod models;
pub mod parser_internals;
pub mod pipeline;
pub mod thinc;
pub mod util;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_infra::serde::json_loads;
use spacy_language::BlankOptions;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language};
use spacy_language::pipeline::FactoryRegistry;
use spacy_tensor::Ops;

// DD:DQ-125 — Enforce #![deny(unsafe_code)] and unidirectional dependency spacy-ml -> spacy-rules -> spacy-language -> spacy-core -> spacy-tensor -> spacy-infra.
// DD:DQ-139 — Provide global-singleton-free blank, from_config, and load_from_disk injecting built-in languages, factories, ML RegistryHub, and connect_tok2vec_listeners.
// DD:DQ-156 — Expose top-level load, load_with_options, and LoadOptions with deterministic model directory resolution (E050/E053), ops injection, and listener wiring.
// DD:DQ-157 — Re-export all 21 built-in factories, parser_internals engine types, and transition/entity-linking pipeline components.
// DD:DQ-171 — Unify LoadOptions::ops injection onto set_pipeline_ops and re-export set_pipeline_ops at crate root.

pub use models::{
    CandidateGenerator, CustomCandidateBatchFn, CustomCandidateFn, CustomSuggesterFn, EditNode,
    EditTree, EditTrees, KbFactory, ListenerCache, ListenerChannel, NULL_TREE_ID, ParserStepModel,
    ParserStepTrainer, SpanSuggester, attr_id_from_u64, build_bow_text_classifier,
    build_edit_tree_lemmatizer_model, build_hash_embed_cnn_tok2vec, build_linear_logistic,
    build_mean_max_reducer, build_nel_encoder_v1, build_nel_encoder_v2,
    build_reduce_text_classifier, build_simple_cnn_text_classifier, build_spancat_model,
    build_tagger_model, build_tb_parser_model, build_text_classifier_v2, build_tok2vec_model,
    builtin_registry_hub, char_embed, character_embed, compute_batch_id, extract_listener_channel,
    extract_ngrams, extract_spans, extract_utf8_bytes, feature_extractor, find_listeners,
    get_tok2vec_width, maxout_window_encoder, mish_window_encoder, multi_hash_embed, parse_attr_id,
    parser_output_dim, register_builtin_ml_registries, resize_parser_output,
    resolve_candidate_generator_from_section, resolve_kb_factory_from_section,
    resolve_model_from_section, resolve_suggester_from_section, set_nel_n_sents, span_maker,
    tok2vec_listener, transition_model, unseen_classes_set,
};
pub use parser_internals::{
    ArcEager, ArcRecord, BeamCandidate, BeamConfig, BeamState, BiluoPushDown, ForbiddenSpan,
    MovesCfg, StateClass, StateSpan, TokenSnapshot, Transition, TransitionSystem,
    beam_decode_batch, deprojectivize, greedy_decode_batch,
};
pub use pipeline::{
    DEFAULT_SPANCAT_KEY, DependencyParser, ENTITY_LINKER_NIL, EditTreeLemmatizer, EntityLinker,
    EntityLinkerOptions, EntityRecognizer, Morphologizer, SENTER_LABELS, Senter, SpanCategorizer,
    Tagger, TextCategorizer, Tok2Vec, TrainablePipe, TrainablePipeCore, TransitionParserCore,
    TransitionParserOptions, builtin_factory_registry, connect_tok2vec_listeners,
    connect_tok2vec_listeners_with, register_builtin_factories, set_pipeline_ops,
    set_pipeline_ops_with,
};
pub use thinc::{
    Backprop, DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, GradCheckReport, Initializer, LayerOp,
    Model, ModelContext, Rng, ThincValue, check_model_grads, check_softmax_ce_grads,
};

/// Options configuring [`load_with_options`].
#[derive(Default)]
pub struct LoadOptions<'a> {
    /// Optional pre-existing shared [`Vocab`].
    pub vocab: Option<Arc<Vocab>>,
    /// Component names to disable after loading.
    pub disable: Vec<String>,
    /// Optional explicit list of components to keep enabled.
    pub enable: Option<Vec<String>>,
    /// Component or serialization names to exclude from creation and disk loading.
    pub exclude: Vec<String>,
    /// Dot-path config overrides applied on top of the model's `config.cfg`.
    pub config_overrides: BTreeMap<String, ConfigValue>,
    /// Optional custom [`LanguageRegistry`].
    pub language_registry: Option<&'a LanguageRegistry>,
    /// Optional custom [`FactoryRegistry`].
    pub factory_registry: Option<&'a FactoryRegistry>,
    /// Optional custom [`RegistryHub`].
    pub registry_hub: Option<&'a RegistryHub>,
    /// Optional [`Ops`] backend injected into every loaded built-in [`TrainablePipe`].
    pub ops: Option<Arc<dyn Ops>>,
    /// Explicit search directories consulted before environment variables.
    pub search_paths: Vec<PathBuf>,
}

impl std::fmt::Debug for LoadOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadOptions")
            .field("has_vocab", &self.vocab.is_some())
            .field("disable", &self.disable)
            .field("enable", &self.enable)
            .field("exclude", &self.exclude)
            .field("config_overrides", &self.config_overrides)
            .field("has_language_registry", &self.language_registry.is_some())
            .field("has_factory_registry", &self.factory_registry.is_some())
            .field("has_registry_hub", &self.registry_hub.is_some())
            .field("has_ops", &self.ops.is_some())
            .field("search_paths", &self.search_paths)
            .finish()
    }
}

impl<'a> LoadOptions<'a> {
    /// Construct empty default [`LoadOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Debug, Deserialize)]
struct MetaNameVersion {
    lang: Option<String>,
    name: Option<String>,
    version: Option<String>,
}

/// Resolve an existing directory `dir` to the actual directory containing `config.cfg`:
/// 1. Direct `dir/config.cfg`.
/// 2. Nested `dir/{lang}_{name}-{version}/config.cfg` derived from `dir/meta.json`.
/// 3. First lexicographical 1-level child `<pkg>-<ver>/config.cfg`.
///
/// Returns `E053` if `dir` exists but none of these contain `config.cfg`.
fn resolve_model_dir_at(dir: &Path) -> Result<PathBuf> {
    if dir.join("config.cfg").is_file() {
        return Ok(dir.to_path_buf());
    }
    if dir.is_dir() {
        let meta_path = dir.join("meta.json");
        if meta_path.is_file() {
            let raw = fs::read_to_string(&meta_path)?;
            if let Ok(meta) = json_loads::<MetaNameVersion>(&raw)
                && let (Some(lang), Some(name), Some(version)) =
                    (meta.lang, meta.name, meta.version)
            {
                let nested = dir.join(format!("{lang}_{name}-{version}"));
                if nested.join("config.cfg").is_file() {
                    return Ok(nested);
                }
            }
        }

        let mut candidates: Vec<(String, PathBuf)> = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() && path.join("config.cfg").is_file() {
                let fname = entry.file_name().to_string_lossy().to_string();
                if fname.contains('-') {
                    candidates.push((fname, path));
                }
            }
        }
        candidates.sort_by(|a, b| a.0.cmp(&b.0));
        if let Some((_, best)) = candidates.into_iter().next() {
            return Ok(best);
        }
    }

    Err(SpacyError::domain(
        "E053",
        format!("Could not read config.cfg from '{}'.", dir.display()),
    ))
}

fn resolve_load_target(name_or_path: &Path, search_paths: &[PathBuf]) -> Result<PathBuf> {
    let direct = spacy_core::util::ensure_path(name_or_path);
    if direct.exists() {
        return resolve_model_dir_at(&direct);
    }

    // Search caller-provided search_paths in deterministic order.
    for base in search_paths {
        let candidate = base.join(name_or_path);
        if candidate.exists() {
            return resolve_model_dir_at(&candidate);
        }
    }

    // Search SPACY_MODEL_PATH entries (OS PATH-list separator).
    if let Some(env_paths) = std::env::var_os("SPACY_MODEL_PATH") {
        for base in std::env::split_paths(&env_paths) {
            if base.as_os_str().is_empty() {
                continue;
            }
            let candidate = base.join(name_or_path);
            if candidate.exists() {
                return resolve_model_dir_at(&candidate);
            }
        }
    }

    // Search SPACY_MODEL_DIR (both as parent root and as direct match by directory basename).
    if let Some(env_dir) = std::env::var_os("SPACY_MODEL_DIR") {
        let base = PathBuf::from(env_dir);
        if !base.as_os_str().is_empty() {
            let candidate = base.join(name_or_path);
            if candidate.exists() {
                return resolve_model_dir_at(&candidate);
            }
            if base.exists()
                && base
                    .file_name()
                    .is_some_and(|bn| bn == name_or_path.as_os_str())
            {
                return resolve_model_dir_at(&base);
            }
        }
    }

    // DD:DQ-226 — Stage 5 fallback: search per-user default_models_dir() populated by spacy download.
    if let Some(default_dir) = util::default_models_dir() {
        let candidate = default_dir.join(name_or_path);
        if candidate.exists() {
            return resolve_model_dir_at(&candidate);
        }
    }

    Err(SpacyError::domain(
        "E050",
        format!(
            "Can't find model '{}'. It doesn't seem to be a local path or present in search_paths, SPACY_MODEL_PATH, SPACY_MODEL_DIR, or the default models directory.",
            name_or_path.display()
        ),
    ))
}

/// Loads a [`Language`] pipeline from `"blank:<lang>"`, a local model directory,
/// or a configured model search path.
///
/// Corresponds to Python `spacy.load(name)`.
///
/// # Arguments
///
/// - `name_or_path`: `"blank:<lang>"`, a direct model directory containing
///   `config.cfg`, a package directory containing `<pkg>-<ver>/config.cfg`, or a
///   model name resolved through `SPACY_MODEL_PATH`, `SPACY_MODEL_DIR`, and
///   [`util::default_models_dir`].
///
/// # Returns
///
/// An initialized, `Send + Sync` [`Language`] pipeline with `Tok2VecListener`
/// channels wired automatically.
///
/// # Errors
///
/// - `E050` when the model cannot be located in any search directory.
/// - `E053` when a matching directory exists without a readable `config.cfg`.
/// - Configuration, registry, or deserialization errors propagated from the model.
///
/// # Differences from Upstream
///
/// - Does not import installed Python packages via `importlib`; resolves local
///   paths, environment variables, and per-user model directories only.
/// - Returns `Result<Language>` instead of raising Python exceptions.
///
/// # Examples
///
/// ```rust
/// use spacy_ml::load;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = load("blank:en")?;
/// let doc = nlp.call("Hello spaCy.")?;
/// assert_eq!(doc.len(), 3);
/// # Ok(())
/// # }
/// ```
///
/// Loading an installed model directory from disk:
///
/// ```rust,no_run
/// use spacy_ml::load;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = load("/path/to/en_core_web_sm")?;
/// let doc = nlp.call("Apple bought a startup.")?;
/// assert!(!doc.is_empty());
/// # Ok(())
/// # }
/// ```
pub fn load(name_or_path: impl AsRef<Path>) -> Result<Language> {
    load_with_options(name_or_path, LoadOptions::default())
}

/// Loads a [`Language`] pipeline with explicit [`LoadOptions`].
///
/// Corresponds to Python `spacy.load(name, vocab=..., disable=..., enable=..., exclude=..., config=...)`.
///
/// # Arguments
///
/// - `name_or_path`: `"blank:<lang>"`, local path, or model package name.
/// - `options`: Explicit [`LoadOptions`] specifying shared [`Vocab`],
///   disabled/enabled/excluded components, config overrides, custom registries,
///   an [`Ops`] backend, and extra search directories.
///
/// # Resolution Order
///
/// 1. `"blank:<lang>"`
/// 2. Direct path (`config.cfg`, `meta.json` `{lang}_{name}-{version}`, or deterministic 1-level `<pkg>-<ver>/config.cfg`)
/// 3. [`LoadOptions::search_paths`]
/// 4. `SPACY_MODEL_PATH` and `SPACY_MODEL_DIR`
/// 5. Per-user [`util::default_models_dir`]
///
/// # Errors
///
/// Returns `E050` if no path matches, `E053` if a matched directory lacks
/// `config.cfg`, or any config/deserialization error.
///
/// # Differences from Upstream
///
/// Custom factories, registries, and [`Ops`] backends are passed via [`LoadOptions`]
/// rather than global module state.
///
/// # Examples
///
/// ```rust
/// use spacy_ml::{LoadOptions, load_with_options};
/// use spacy_tensor::require_cpu;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let opts = LoadOptions {
///     ops: Some(require_cpu()),
///     ..LoadOptions::default()
/// };
/// let nlp = load_with_options("blank:en", opts)?;
/// assert_eq!(nlp.lang(), "en");
/// # Ok(())
/// # }
/// ```
pub fn load_with_options(
    name_or_path: impl AsRef<Path>,
    options: LoadOptions<'_>,
) -> Result<Language> {
    let raw_path = name_or_path.as_ref();
    if let Some(raw_str) = raw_path.to_str()
        && let Some(lang_code) = raw_str.strip_prefix("blank:")
    {
        let mut nlp = blank_with_options(
            lang_code,
            BlankOptions {
                vocab: options.vocab,
                config: None,
                meta: None,
                lang_registry: options.language_registry,
                factory_registry: options.factory_registry,
                registry_hub: options.registry_hub,
            },
        )?;
        if let Some(ops) = options.ops {
            set_pipeline_ops(&mut nlp, ops);
        }
        connect_tok2vec_listeners(&mut nlp)?;
        return Ok(nlp);
    }

    let resolved_dir = resolve_load_target(raw_path, &options.search_paths)?;
    let ops = options.ops;
    let from_cfg_opts = FromConfigOptions {
        vocab: options.vocab,
        disable: options.disable,
        enable: options.enable,
        exclude: options.exclude,
        meta: None,
        overrides: options.config_overrides,
        lang_registry: options.language_registry,
        factory_registry: options.factory_registry,
        registry_hub: options.registry_hub,
    };

    let mut nlp = load_resolved_dir_with_options(&resolved_dir, from_cfg_opts)?;
    if let Some(custom_ops) = ops {
        set_pipeline_ops(&mut nlp, custom_ops);
    }
    connect_tok2vec_listeners(&mut nlp)?;
    Ok(nlp)
}

fn load_resolved_dir_with_options(dir: &Path, options: FromConfigOptions<'_>) -> Result<Language> {
    let cfg_path = dir.join("config.cfg");
    if !cfg_path.is_file() {
        return Err(SpacyError::domain(
            "E053",
            format!("Could not read config.cfg from '{}'.", dir.display()),
        ));
    }
    let config = Config::from_file(&cfg_path)?;
    let exclude_owned: Vec<String> = options.exclude.iter().map(|s| (*s).to_string()).collect();
    let exclude_refs: Vec<&str> = exclude_owned.iter().map(String::as_str).collect();
    let mut nlp = from_config_with_options(&config, options)?;
    nlp.from_disk(dir, &exclude_refs)?;
    connect_tok2vec_listeners(&mut nlp)?;
    Ok(nlp)
}

fn resolve_lang_for_registry(lang: &str, registry: &LanguageRegistry) -> String {
    if registry.contains(lang) {
        lang.to_string()
    } else {
        spacy_rules::lang::resolve_lang_alias(lang).to_string()
    }
}

/// Creates a blank [`Language`] pipeline for `lang` with all 21 built-in rule
/// and neural component factories pre-registered.
///
/// Corresponds to Python `spacy.blank(name)`.
///
/// # Arguments
///
/// - `lang`: ISO language code (such as `"en"` or `"xx"`) or registered alias.
///
/// # Returns
///
/// A [`Language`] with an empty active pipeline, built-in tokenizer rules, and
/// access to all 21 built-in factories via [`Language::add_pipe`].
///
/// # Errors
///
/// Returns `SpacyError::Domain` when `lang` is not registered.
///
/// # Thread Safety & Determinism
///
/// The returned [`Language`] is `Send + Sync` and deterministic across calls.
///
/// # Differences from Upstream
///
/// Built-in languages and factories are injected explicitly without mutable global
/// registries.
///
/// # Examples
///
/// ```rust
/// use spacy_ml::blank;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("en")?;
/// let doc = nlp.call("Don't stop.")?;
/// assert_eq!(doc.len(), 4);
/// assert_eq!(doc.get(0).map(|t| t.text()), Some("Do"));
/// assert_eq!(doc.get(1).map(|t| t.text()), Some("n't"));
/// # Ok(())
/// # }
/// ```
pub fn blank(lang: &str) -> Result<Language> {
    blank_with_options(lang, BlankOptions::default())
}

/// Create a blank [`Language`] pipeline for `lang` with explicit [`BlankOptions`].
///
/// Respects caller-supplied `options.lang_registry`, `options.factory_registry`, and
/// `options.registry_hub`, falling back to built-in `spacy-ml` defaults only when omitted (`None`).
pub fn blank_with_options(lang: &str, mut options: BlankOptions<'_>) -> Result<Language> {
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => Some(spacy_rules::lang::builtin_language_registry()?),
    };
    let effective_lang_reg = match (&options.lang_registry, &owned_lang_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in spacy_ml::blank_with_options",
            )));
        }
    };

    let owned_factory_reg = match options.factory_registry {
        Some(_) => None,
        None => Some(pipeline::builtin_factory_registry()?),
    };
    let effective_factory_reg = match (&options.factory_registry, &owned_factory_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_ml::blank_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(models::builtin_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_ml::blank_with_options",
            )));
        }
    };

    let effective_lang = resolve_lang_for_registry(lang, effective_lang_reg);
    if let Some(ref mut user_cfg) = options.config
        && let Ok(ConfigValue::String(cfg_lang)) = user_cfg.get_value("nlp.lang")
        && !cfg_lang.is_empty()
    {
        let resolved_cfg_lang = resolve_lang_for_registry(cfg_lang, effective_lang_reg);
        if resolved_cfg_lang != effective_lang {
            return Err(SpacyError::domain(
                "E958",
                format!(
                    "Language code defined in config ({cfg_lang}) does not match language code of requested blank language '{effective_lang}'."
                ),
            ));
        }
        if cfg_lang != &effective_lang
            && let Some(ConfigValue::Section(nlp_sec)) = user_cfg.root_mut().get_mut("nlp")
        {
            nlp_sec.insert("lang", ConfigValue::String(effective_lang.clone()));
        }
    }

    spacy_language::blank_with_options(
        &effective_lang,
        BlankOptions {
            vocab: options.vocab,
            config: options.config,
            meta: options.meta,
            lang_registry: Some(effective_lang_reg),
            factory_registry: Some(effective_factory_reg),
            registry_hub: Some(effective_hub),
        },
    )
}

/// Assembles a [`Language`] pipeline from `config` using built-in languages,
/// all 21 built-in factories, [`builtin_registry_hub`], and automatic listener wiring.
///
/// Corresponds to Python `Language.from_config(config)`.
///
/// # Errors
///
/// Returns configuration, registry, or factory errors if `[nlp]` or `[components]`
/// sections are invalid.
///
/// # Differences from Upstream
///
/// Automatically runs [`connect_tok2vec_listeners`] after component creation without
/// mutating global state.
///
/// # Examples
///
/// ```rust
/// use spacy_infra::config::Config;
/// use spacy_ml::from_config;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let cfg = Config::from_str(r#"
/// [nlp]
/// lang = "en"
/// pipeline = ["sentencizer"]
///
/// [components]
///
/// [components.sentencizer]
/// factory = "sentencizer"
/// "#)?;
/// let nlp = from_config(&cfg)?;
/// let doc = nlp.call("One. Two.")?;
/// assert_eq!(doc.sents()?.len(), 2);
/// # Ok(())
/// # }
/// ```
pub fn from_config(config: &Config) -> Result<Language> {
    from_config_with_options(config, FromConfigOptions::default())
}

/// Assemble a [`Language`] pipeline from `config` with explicit [`FromConfigOptions`].
pub fn from_config_with_options(
    config: &Config,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let owned_lang_reg = match options.lang_registry {
        Some(_) => None,
        None => Some(spacy_rules::lang::builtin_language_registry()?),
    };
    let effective_lang_reg = match (&options.lang_registry, &owned_lang_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing language registry in spacy_ml::from_config_with_options",
            )));
        }
    };

    let owned_factory_reg = match options.factory_registry {
        Some(_) => None,
        None => Some(pipeline::builtin_factory_registry()?),
    };
    let effective_factory_reg = match (&options.factory_registry, &owned_factory_reg) {
        (Some(reg), _) => *reg,
        (None, Some(reg)) => reg,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing factory registry in spacy_ml::from_config_with_options",
            )));
        }
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(models::builtin_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(hub), _) => *hub,
        (None, Some(hub)) => hub,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_ml::from_config_with_options",
            )));
        }
    };

    let mut normalized_cfg = config.clone();
    if let Ok(ConfigValue::String(cfg_lang)) = normalized_cfg.get_value("nlp.lang") {
        let resolved = resolve_lang_for_registry(cfg_lang, effective_lang_reg);
        if resolved != *cfg_lang
            && let Some(ConfigValue::Section(nlp_sec)) = normalized_cfg.root_mut().get_mut("nlp")
        {
            nlp_sec.insert("lang", ConfigValue::String(resolved));
        }
    }

    let mut nlp = Language::from_config_with_options(
        &normalized_cfg,
        FromConfigOptions {
            lang_registry: Some(effective_lang_reg),
            factory_registry: Some(effective_factory_reg),
            registry_hub: Some(effective_hub),
            ..options
        },
    )?;
    connect_tok2vec_listeners(&mut nlp)?;
    Ok(nlp)
}

/// Loads a serialized [`Language`] pipeline directory from `path`.
///
/// Corresponds to Python `nlp.from_disk(path)` combined with `Language.from_config`.
///
/// # Errors
///
/// Returns `E052` if `path` does not exist, `E053` if `config.cfg` is missing,
/// or any I/O or deserialization error.
///
/// # Examples
///
/// ```rust,no_run
/// use spacy_ml::load_from_disk;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = load_from_disk("output/model-best")?;
/// let doc = nlp.call("Loaded from disk.")?;
/// assert!(!doc.is_empty());
/// # Ok(())
/// # }
/// ```
pub fn load_from_disk(path: impl AsRef<Path>) -> Result<Language> {
    load_from_disk_with_options(path, FromConfigOptions::default())
}

/// Load a [`Language`] pipeline from `path` with explicit [`FromConfigOptions`].
pub fn load_from_disk_with_options(
    path: impl AsRef<Path>,
    options: FromConfigOptions<'_>,
) -> Result<Language> {
    let dir = spacy_core::util::ensure_path(path);
    if !dir.exists() {
        return Err(SpacyError::domain(
            "E052",
            format!("Can't find model directory '{}'.", dir.display()),
        ));
    }
    let resolved = resolve_model_dir_at(&dir)?;
    load_resolved_dir_with_options(&resolved, options)
}
