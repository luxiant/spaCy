//! Config-driven pipeline initialization (`init_nlp`, `init_nlp_with_options`, [`InitNlpOptions`])
//! executing the deterministic 6-stage `[initialize]` workflow.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Deserialize;
use spacy_core::attrs::AttrId;
use spacy_core::lookups::Lookups;
use spacy_core::structs::OOV_RANK;
use spacy_core::tokens::doc::Doc;
use spacy_core::vectors::{VectorsFindResult, VectorsMode};
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash64;
use spacy_infra::registry::RegistryHub;
use spacy_infra::serde::read_jsonl;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::{FromConfigOptions, Language, VectorsMetaInfo};
use spacy_language::pipeline::{FactoryRegistry, Pipe};
use spacy_ml::models::{
    KbFactory, extract_listener_channel, find_listeners, resolve_kb_factory_from_section,
};
use spacy_ml::pipeline::{
    DependencyParser, EditTreeLemmatizer, EntityLinker, EntityRecognizer, Morphologizer, Senter,
    SpanCategorizer, Tagger, TextCategorizer, Tok2Vec, TrainablePipe,
    connect_tok2vec_listeners_with, set_pipeline_ops_with,
};
use spacy_ml::thinc::model::Model;
use spacy_ml::{LoadOptions, from_config_with_options, load_with_options};
use spacy_rules::lookups::load_lookups_from_dir;
use spacy_rules::pipeline::Lemmatizer;
use spacy_tensor::Ops;

use crate::callbacks::resolve_optional_callback;
use crate::corpus::read_labels;
use crate::diag;
use crate::dispatch::resume_training_pipe_dispatched;
use crate::example::Example;
use crate::registry::{
    CorpusReaderFactory, OptimizerFactory, ReadLabelsResult, builtin_training_registry_hub,
};
use crate::traits::{InitializeOptions, LanguageTrainingExt, TrainingDispatchRegistry};

// DD:DQ-203 — Implement init_nlp / init_nlp_with_options with 6-stage deterministic [initialize] workflow, vocab_data JSONL, vectors, lookups, init_labels, kb, and post-init init_tok2vec loading.

const ALLOWED_INIT_KEYS: [&str; 8] = [
    "vectors",
    "init_tok2vec",
    "vocab_data",
    "lookups",
    "tokenizer",
    "components",
    "before_init",
    "after_init",
];

const STREAMED_INIT_SAMPLE_LIMIT: usize = 100;

/// Explicit dependency and override options for [`init_nlp_with_options`].
#[derive(Default)]
pub struct InitNlpOptions<'a> {
    /// Optional [`Ops`] backend injected into every built-in neural component via `set_pipeline_ops`.
    pub ops: Option<Arc<dyn Ops>>,
    /// Dot-path config overrides applied before interpolation and assembly.
    pub config_overrides: BTreeMap<String, ConfigValue>,
    /// Optional custom [`LanguageRegistry`].
    pub language_registry: Option<&'a LanguageRegistry>,
    /// Optional custom [`FactoryRegistry`].
    pub factory_registry: Option<&'a FactoryRegistry>,
    /// Optional custom [`RegistryHub`] (defaults to [`builtin_training_registry_hub`]).
    pub registry_hub: Option<&'a RegistryHub>,
    /// Optional explicit [`TrainingDispatchRegistry`] for custom trainable components.
    pub dispatch_registry: Option<&'a TrainingDispatchRegistry>,
    /// Explicit local model search directories consulted when resolving vectors or base models.
    pub search_paths: Vec<PathBuf>,
}

impl std::fmt::Debug for InitNlpOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InitNlpOptions")
            .field("has_ops", &self.ops.is_some())
            .field("config_overrides", &self.config_overrides)
            .field("has_language_registry", &self.language_registry.is_some())
            .field("has_factory_registry", &self.factory_registry.is_some())
            .field("has_registry_hub", &self.registry_hub.is_some())
            .field("has_dispatch_registry", &self.dispatch_registry.is_some())
            .field("search_paths", &self.search_paths)
            .finish()
    }
}

impl<'a> InitNlpOptions<'a> {
    /// Construct default empty [`InitNlpOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Return all component names in `config`'s `[components]` section that declare `"source"`
/// without `"factory"`, matching `spacy/util.py::get_sourced_components`.
#[must_use]
pub fn get_sourced_components(config: &Config) -> Vec<String> {
    let mut sourced = Vec::new();
    let Ok(comps_sec) = config.get_section("components") else {
        return sourced;
    };
    for (name, val) in comps_sec.entries() {
        if let ConfigValue::Section(sec) = val
            && !sec.contains_key("factory")
            && sec.contains_key("source")
        {
            sourced.push(name.clone());
        }
    }
    sourced
}

/// Borrow the underlying [`Model`] of any built-in neural [`Pipe`].
pub(crate) fn pipe_model_ref(pipe: &dyn Pipe) -> Option<&Model> {
    let any = pipe.as_any();
    if let Some(p) = any.downcast_ref::<Tok2Vec>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Tagger>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Morphologizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<Senter>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<TextCategorizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<SpanCategorizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EditTreeLemmatizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<DependencyParser>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EntityRecognizer>() {
        return Some(p.model());
    }
    if let Some(p) = any.downcast_ref::<EntityLinker>() {
        return Some(p.model());
    }
    None
}

/// Mutably borrow both the [`Model`] and cloned [`Arc<dyn Ops>`] of any built-in neural [`Pipe`].
pub(crate) fn pipe_model_and_ops_mut(pipe: &mut dyn Pipe) -> Option<(&mut Model, Arc<dyn Ops>)> {
    let tid = pipe.as_any().type_id();
    let any = pipe.as_any_mut();
    if tid == std::any::TypeId::of::<Tok2Vec>() {
        let p = any.downcast_mut::<Tok2Vec>()?;
        let ops = p.core().ops_arc();
        return Some((p.core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<Tagger>() {
        let p = any.downcast_mut::<Tagger>()?;
        let ops = p.core().ops_arc();
        return Some((p.core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<Morphologizer>() {
        let p = any.downcast_mut::<Morphologizer>()?;
        let ops = p.core().ops_arc();
        return Some((p.core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<Senter>() {
        let p = any.downcast_mut::<Senter>()?;
        let ops = p.core().ops_arc();
        return Some((p.core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<TextCategorizer>() {
        let p = any.downcast_mut::<TextCategorizer>()?;
        let ops = p.core().ops_arc();
        return Some((p.core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<SpanCategorizer>() {
        let p = any.downcast_mut::<SpanCategorizer>()?;
        let ops = p.core().ops_arc();
        return Some((p.core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<EditTreeLemmatizer>() {
        let p = any.downcast_mut::<EditTreeLemmatizer>()?;
        let ops = p.core().ops_arc();
        return Some((p.core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<DependencyParser>() {
        let p = any.downcast_mut::<DependencyParser>()?;
        let ops = p.core().core().ops_arc();
        return Some((p.core_mut().core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<EntityRecognizer>() {
        let p = any.downcast_mut::<EntityRecognizer>()?;
        let ops = p.core().core().ops_arc();
        return Some((p.core_mut().core_mut().model_mut(), ops));
    }
    if tid == std::any::TypeId::of::<EntityLinker>() {
        let p = any.downcast_mut::<EntityLinker>()?;
        let ops = p.core().ops_arc();
        return Some((p.core_mut().model_mut(), ops));
    }
    None
}

/// Borrow the underlying [`Model`] of any built-in or dispatched neural [`Pipe`].
pub(crate) fn pipe_model_ref_with<'p>(
    pipe: &'p dyn Pipe,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Option<&'p Model> {
    pipe_model_ref(pipe).or_else(|| dispatch.and_then(|reg| reg.model_ref(pipe)))
}

/// Mutably borrow both the [`Model`] and cloned [`Arc<dyn Ops>`] of any built-in or dispatched neural [`Pipe`].
pub(crate) fn pipe_model_and_ops_mut_with<'p>(
    pipe: &'p mut dyn Pipe,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Option<(&'p mut Model, Arc<dyn Ops>)> {
    if let Some(reg) = dispatch
        && reg.has_pipe_hooks(pipe)
    {
        return reg.model_and_ops_mut(pipe);
    }
    pipe_model_and_ops_mut(pipe)
}

/// Add a string label to any built-in or dispatched resizable neural [`Pipe`] via [`TrainablePipe::add_label`].
fn add_label_to_pipe(
    pipe: &mut dyn Pipe,
    label: &str,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<usize> {
    if let Some(reg) = dispatch
        && let Some(added) = reg.add_label_pipe(pipe, label)?
    {
        return Ok(added);
    }
    add_label_to_builtin_pipe(pipe, label)
}

/// Add a string label to any built-in resizable neural [`Pipe`] via [`TrainablePipe::add_label`].
fn add_label_to_builtin_pipe(pipe: &mut dyn Pipe, label: &str) -> Result<usize> {
    let any = pipe.as_any_mut();
    if let Some(p) = any.downcast_mut::<Tok2Vec>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<Tagger>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<Morphologizer>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<Senter>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<TextCategorizer>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<SpanCategorizer>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<EditTreeLemmatizer>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<DependencyParser>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<EntityRecognizer>() {
        return p.add_label(label);
    }
    if let Some(p) = any.downcast_mut::<EntityLinker>() {
        return p.add_label(label);
    }
    Err(SpacyError::domain(
        "E922",
        format!(
            "Component '{}' does not support adding labels.",
            pipe.name()
        ),
    ))
}

/// Resolve the concrete `(component_name, layer_ref)` target for `pretrain` / `init_tok2vec`,
/// automatically redirecting `Tok2VecListener` nodes to their upstream `Tok2Vec` component
/// matching `spacy/training/pretrain.py::create_pretraining_model`.
pub(crate) fn resolve_tok2vec_target_location(
    nlp: &Language,
    component: &str,
    layer: &str,
) -> Result<(String, String)> {
    resolve_tok2vec_target_location_with(nlp, component, layer, None)
}

pub(crate) fn resolve_tok2vec_target_location_with(
    nlp: &Language,
    component: &str,
    layer: &str,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<(String, String)> {
    let pipe = nlp.get_pipe(component)?;
    let model = pipe_model_ref_with(pipe, dispatch).ok_or_else(|| {
        SpacyError::Config(format!(
            "component '{component}' does not own a neural model for tok2vec target resolution"
        ))
    })?;
    let node = if layer.is_empty() {
        model
    } else {
        model.get_ref(layer).map_err(|err| {
            SpacyError::Config(format!(
                "component '{component}' has no model layer reference '{layer}': {err}"
            ))
        })?
    };

    if extract_listener_channel(node).is_some() {
        let upstream = match node.get_attr_str("upstream_name") {
            Some("*") | None => "tok2vec",
            Some(explicit) => explicit,
        };
        if !nlp.has_component(upstream) {
            return Err(SpacyError::domain(
                "E954",
                format!(
                    "Component '{component}' layer '{layer}' is a Tok2VecListener referencing missing upstream '{upstream}'."
                ),
            ));
        }
        return Ok((upstream.to_string(), String::new()));
    }

    Ok((component.to_string(), layer.to_string()))
}

/// Resolve a dot-separated section path (e.g. `"corpora.train"`) from `config` into a
/// [`CorpusReaderFactory`] using `hub`.
pub(crate) fn resolve_corpus_dot_name(
    config: &Config,
    dot_name: &str,
    hub: &RegistryHub,
) -> Result<CorpusReaderFactory> {
    let section = config.get_section(dot_name).map_err(|_| {
        SpacyError::Config(format!(
            "corpus dot-name '{dot_name}' does not refer to a valid config section"
        ))
    })?;
    let mut single = Config::new();
    single
        .root_mut()
        .insert("corpus", ConfigValue::Section(section.clone()));
    let resolved = single.resolve(hub)?;
    let reader = resolved.get_object_as::<CorpusReaderFactory>("corpus")?;
    Ok(reader.clone())
}

/// Extract deterministic seed from `[training] seed` (falling back to `[system] seed`, then `0`).
pub(crate) fn parse_config_seed(config: &Config) -> Result<u64> {
    let raw = config
        .get_section("training")
        .ok()
        .and_then(|s| s.get("seed"))
        .or_else(|| {
            config
                .get_section("system")
                .ok()
                .and_then(|s| s.get("seed"))
        });
    match raw {
        None | Some(ConfigValue::Null) => Ok(0),
        Some(ConfigValue::Int(i)) if *i >= 0 => Ok(*i as u64),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer or null for seed, got {other:?}"
        ))),
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum JsonAttrVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Other(serde::de::IgnoredAny),
}

/// Load `[initialize]` lookups, `vocab_data` JSONL, and local `vectors` into `nlp.vocab()`.
pub(crate) fn init_vocab_from_section(
    nlp: &mut Language,
    init_sec: &ConfigSection,
    hub: &RegistryHub,
    lang_registry: Option<&LanguageRegistry>,
    factory_registry: Option<&FactoryRegistry>,
    search_paths: &[PathBuf],
) -> Result<()> {
    // 1. Optional [initialize] lookups.
    if let Some(lookups_val) = init_sec.get("lookups") {
        match lookups_val {
            ConfigValue::Null => {}
            ConfigValue::String(dir_str) => {
                if dir_str.is_empty() {
                    return Err(SpacyError::Config(String::from(
                        "[initialize] lookups path must not be empty",
                    )));
                }
                let loaded = load_lookups_from_dir(Path::new(dir_str), Some(nlp.lang()))?;
                nlp.vocab().with_lookups_mut(|l| *l = loaded)?;
            }
            ConfigValue::Section(sec) => {
                let loaded = resolve_lookups_from_section(sec, Some(nlp.lang()), hub)?;
                nlp.vocab().with_lookups_mut(|l| *l = loaded)?;
            }
            other => {
                return Err(SpacyError::Config(format!(
                    "expected path string, lookups section, or null for [initialize] lookups, got {other:?}"
                )));
            }
        }
    }

    // 2. Optional [initialize] vocab_data JSONL / .jsonl.gz.
    if let Some(vocab_val) = init_sec.get("vocab_data") {
        match vocab_val {
            ConfigValue::Null => {}
            ConfigValue::String(path_str) => {
                if path_str.is_empty() {
                    return Err(SpacyError::Config(String::from(
                        "[initialize] vocab_data path must not be empty",
                    )));
                }
                load_vocab_data_jsonl(nlp, Path::new(path_str))?;
            }
            other => {
                return Err(SpacyError::Config(format!(
                    "expected file path string or null for [initialize] vocab_data, got {other:?}"
                )));
            }
        }
    }

    // 3. Optional [initialize] vectors (local model directory or direct vectors directory).
    if let Some(vectors_val) = init_sec.get("vectors") {
        match vectors_val {
            ConfigValue::Null => {}
            ConfigValue::String(vec_str) => {
                if vec_str.is_empty() {
                    return Err(SpacyError::Config(String::from(
                        "[initialize] vectors path must not be empty",
                    )));
                }
                load_vectors_into_nlp(
                    nlp,
                    Path::new(vec_str),
                    hub,
                    lang_registry,
                    factory_registry,
                    search_paths,
                )?;
            }
            other => {
                return Err(SpacyError::Config(format!(
                    "expected path string or null for [initialize] vectors, got {other:?}"
                )));
            }
        }
    }

    Ok(())
}

fn resolve_lookups_from_section(
    sec: &ConfigSection,
    lang: Option<&str>,
    hub: &RegistryHub,
) -> Result<Lookups> {
    if let Some(ConfigValue::String(misc_name)) = sec.get("@misc") {
        if misc_name == "spacy.LookupsDataLoader.v1" {
            return match sec.get("path") {
                Some(ConfigValue::String(p)) if !p.is_empty() => {
                    load_lookups_from_dir(Path::new(p), lang)
                }
                _ => Err(SpacyError::Config(String::from(
                    "spacy.LookupsDataLoader.v1 requires an explicit local 'path' because external spacy-lookups-data packages are not bundled",
                ))),
            };
        }
        let mut cfg = Config::new();
        cfg.root_mut()
            .insert("lookups", ConfigValue::Section(sec.clone()));
        let resolved = cfg.resolve(hub)?;
        let loaded = resolved.get_object_as::<Lookups>("lookups")?;
        return Ok(loaded.clone());
    }
    if let Some(ConfigValue::String(p)) = sec.get("path") {
        return load_lookups_from_dir(Path::new(p), lang);
    }
    Err(SpacyError::Config(String::from(
        "lookups section must specify '@misc' or a local directory 'path'",
    )))
}

fn load_vocab_data_jsonl(nlp: &Language, path: &Path) -> Result<()> {
    if !path.is_file() {
        return Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("vocab_data file '{}' does not exist", path.display()),
        )));
    }

    // Reset existing lexeme ranks to OOV_RANK matching spacy/training/initialize.py::init_vocab.
    let existing = nlp.vocab().lexemes()?;
    for lex in existing {
        nlp.vocab().update_lexeme(lex.orth(), |data| {
            data.id = OOV_RANK;
            Ok(())
        })?;
    }

    let reader = read_jsonl::<BTreeMap<String, JsonAttrVal>>(path)?;
    let mut loaded_count = 0usize;
    for row_res in reader {
        let row = row_res?;
        if row.contains_key("settings") {
            continue;
        }
        let orth = match row.get("orth") {
            Some(JsonAttrVal::String(s)) if !s.is_empty() => s.clone(),
            _ => {
                return Err(SpacyError::Serialization {
                    format: "jsonl",
                    message: format!(
                        "vocab_data record in '{}' is missing non-empty string field 'orth'",
                        path.display()
                    ),
                });
            }
        };

        // Ensure lexeme is cached before applying attribute overrides.
        let lex = nlp.vocab().get_str(&orth)?;
        let orth_id = lex.orth();
        let strings = Arc::clone(nlp.vocab().strings());

        // Pre-intern string fields outside lexemes write lock to preserve DQ-39 lock ordering.
        let mut norm_id: Option<u64> = None;
        let mut lower_id: Option<u64> = None;
        let mut shape_id: Option<u64> = None;
        let mut prefix_id: Option<u64> = None;
        let mut suffix_id: Option<u64> = None;
        let mut lang_id: Option<u64> = None;
        if let Some(JsonAttrVal::String(s)) = row.get("norm") {
            norm_id = Some(strings.add(s)?);
        }
        if let Some(JsonAttrVal::String(s)) = row.get("lower") {
            lower_id = Some(strings.add(s)?);
        }
        if let Some(JsonAttrVal::String(s)) = row.get("shape") {
            shape_id = Some(strings.add(s)?);
        }
        if let Some(JsonAttrVal::String(s)) = row.get("prefix") {
            prefix_id = Some(strings.add(s)?);
        }
        if let Some(JsonAttrVal::String(s)) = row.get("suffix") {
            suffix_id = Some(strings.add(s)?);
        }
        if let Some(JsonAttrVal::String(s)) = row.get("lang") {
            lang_id = Some(strings.add(s)?);
        }

        nlp.vocab().update_lexeme(orth_id, |data| {
            if let Some(v) = norm_id {
                data.norm = v;
            }
            if let Some(v) = lower_id {
                data.lower = v;
            }
            if let Some(v) = shape_id {
                data.shape = v;
            }
            if let Some(v) = prefix_id {
                data.prefix = v;
            }
            if let Some(v) = suffix_id {
                data.suffix = v;
            }
            if let Some(v) = lang_id {
                data.lang = v;
            }
            for (k, val) in &row {
                match (k.as_str(), val) {
                    ("orth" | "norm" | "lower" | "shape" | "prefix" | "suffix" | "lang", _) => {}
                    ("rank" | "id", JsonAttrVal::Int(i)) if *i >= 0 => {
                        data.id = *i as u64;
                    }
                    ("prob", JsonAttrVal::Float(f)) if f.is_finite() => {
                        data.prob = *f as f32;
                    }
                    ("prob", JsonAttrVal::Int(i)) => {
                        data.prob = *i as f32;
                    }
                    ("sentiment", JsonAttrVal::Float(f)) if f.is_finite() => {
                        data.sentiment = *f as f32;
                    }
                    ("sentiment", JsonAttrVal::Int(i)) => {
                        data.sentiment = *i as f32;
                    }
                    ("is_alpha", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsAlpha, *b)?,
                    ("is_ascii", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsAscii, *b)?,
                    ("is_digit", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsDigit, *b)?,
                    ("is_lower", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsLower, *b)?,
                    ("is_upper", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsUpper, *b)?,
                    ("is_title", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsTitle, *b)?,
                    ("is_punct", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsPunct, *b)?,
                    ("is_space", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsSpace, *b)?,
                    ("is_bracket", JsonAttrVal::Bool(b)) => {
                        data.set_flag(AttrId::IsBracket, *b)?;
                    }
                    ("is_quote", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsQuote, *b)?,
                    ("is_left_punct", JsonAttrVal::Bool(b)) => {
                        data.set_flag(AttrId::IsLeftPunct, *b)?;
                    }
                    ("is_right_punct", JsonAttrVal::Bool(b)) => {
                        data.set_flag(AttrId::IsRightPunct, *b)?;
                    }
                    ("is_currency", JsonAttrVal::Bool(b)) => {
                        data.set_flag(AttrId::IsCurrency, *b)?;
                    }
                    ("is_stop", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::IsStop, *b)?,
                    ("like_num", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::LikeNum, *b)?,
                    ("like_url", JsonAttrVal::Bool(b)) => data.set_flag(AttrId::LikeUrl, *b)?,
                    ("like_email", JsonAttrVal::Bool(b)) => {
                        data.set_flag(AttrId::LikeEmail, *b)?;
                    }
                    (_, JsonAttrVal::Null | JsonAttrVal::Other(_)) => {}
                    _ => {}
                }
            }
            Ok(())
        })?;
        loaded_count += 1;
    }

    diag::emit_debug(
        "initialize.vocab_data",
        &format!(
            "Loaded {loaded_count} lexeme entries from '{}'",
            path.display()
        ),
    );
    Ok(())
}

fn load_vectors_into_nlp(
    nlp: &mut Language,
    vec_path: &Path,
    hub: &RegistryHub,
    lang_registry: Option<&LanguageRegistry>,
    factory_registry: Option<&FactoryRegistry>,
    search_paths: &[PathBuf],
) -> Result<()> {
    let direct_vectors_dir = vec_path.is_dir()
        && !vec_path.join("config.cfg").is_file()
        && (vec_path.join("vectors").is_file()
            || vec_path.join("key2row").is_file()
            || vec_path.join("cfg").is_file());

    if direct_vectors_dir {
        nlp.vocab()
            .with_vectors_mut(|vecs| vecs.from_disk(vec_path))??;
    } else {
        let load_res = load_with_options(
            vec_path,
            LoadOptions {
                vocab: None,
                exclude: vec![String::from("lookups")],
                language_registry: lang_registry,
                factory_registry,
                registry_hub: Some(hub),
                search_paths: search_paths.to_vec(),
                ..LoadOptions::default()
            },
        );
        match load_res {
            Ok(vectors_nlp) => {
                // Merge loaded strings and copy vectors without clearing cached lexemes
                // populated by [initialize] vocab_data.
                let strings_bytes = vectors_nlp.vocab().strings().to_bytes()?;
                nlp.vocab().strings().from_bytes(&strings_bytes)?;
                let vec_bytes = vectors_nlp.vocab().with_vectors(|v| v.to_bytes())??;
                nlp.vocab()
                    .with_vectors_mut(|v| v.from_bytes(&vec_bytes))??;
            }
            Err(err) => {
                return Err(SpacyError::domain(
                    "E884",
                    format!(
                        "The pipeline could not be initialized because the vectors could not be found or loaded at '{}': {err}",
                        vec_path.display()
                    ),
                ));
            }
        }
    }

    let (is_empty_vecs, mode) = nlp.vocab().with_vectors(|vecs| {
        let empty = match vecs.mode() {
            VectorsMode::Default => vecs.n_keys() == 0,
            VectorsMode::Floret => vecs.shape().0 == 0,
        };
        (empty, vecs.mode())
    })?;
    if is_empty_vecs {
        diag::emit_warning(
            "W112",
            &format!(
                "The model specified to use for initial vectors ('{}') has no vectors. This is almost certainly a mistake.",
                vec_path.display()
            ),
        );
    }

    // Sync cached lexeme ranks to loaded vectors table.
    if mode == VectorsMode::Default {
        let lexemes = nlp.vocab().lexemes()?;
        for lex in lexemes {
            let found = nlp
                .vocab()
                .with_vectors(|vecs| vecs.find(Some(lex.orth()), None, None, None))??;
            let new_rank = match found {
                VectorsFindResult::Row(r) if r >= 0 => r as u64,
                _ => OOV_RANK,
            };
            nlp.vocab().update_lexeme(lex.orth(), |data| {
                data.id = new_rank;
                Ok(())
            })?;
        }
    }

    nlp.meta_mut().vectors = VectorsMetaInfo::from_vocab(nlp.vocab())?;
    Ok(())
}

fn resolve_component_labels(
    comp_name: &str,
    val: &ConfigValue,
    hub: &RegistryHub,
) -> Result<Vec<String>> {
    match val {
        ConfigValue::Null => Ok(Vec::new()),
        ConfigValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::String(s) => out.push(s.clone()),
                    other => {
                        return Err(SpacyError::Config(format!(
                            "[initialize.components.{comp_name}] labels expected string element, got {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        ConfigValue::String(path_str) => {
            let loaded = read_labels(path_str, true)?;
            let Some(map) = loaded else {
                return Ok(Vec::new());
            };
            match map.get(comp_name) {
                Some(labels) => Ok(labels.clone()),
                None => Ok(Vec::new()),
            }
        }
        ConfigValue::Section(sec) => {
            if sec.contains_key("@readers") {
                let mut cfg = Config::new();
                cfg.root_mut()
                    .insert("labels", ConfigValue::Section(sec.clone()));
                let resolved = cfg.resolve(hub)?;
                let res = resolved.get_object_as::<ReadLabelsResult>("labels")?;
                return match res.0.as_ref().and_then(|m| m.get(comp_name)) {
                    Some(labels) => Ok(labels.clone()),
                    None => Ok(Vec::new()),
                };
            }
            if let Some(comp_val) = sec.get(comp_name) {
                return resolve_component_labels(comp_name, comp_val, hub);
            }
            Err(SpacyError::Config(format!(
                "[initialize.components.{comp_name}] labels section must specify '@readers' or map component names to label arrays"
            )))
        }
        other => Err(SpacyError::Config(format!(
            "[initialize.components.{comp_name}] labels expected array, path, or reader section, got {other:?}"
        ))),
    }
}

fn parse_string_list(val: Option<&ConfigValue>, field_name: &str) -> Result<Vec<String>> {
    match val {
        None | Some(ConfigValue::Null) => Ok(Vec::new()),
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::String(s) => out.push(s.clone()),
                    other => {
                        return Err(SpacyError::Config(format!(
                            "expected string element in '{field_name}', got {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(SpacyError::Config(format!(
            "expected string array for '{field_name}', got {other:?}"
        ))),
    }
}

fn restore_disabled_state(nlp: &mut Language, target_disabled: &BTreeSet<String>) -> Result<()> {
    let all_names: Vec<String> = nlp
        .component_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    for name in &all_names {
        if target_disabled.contains(name) {
            nlp.disable_pipe(name)?;
        } else {
            nlp.enable_pipe(name)?;
        }
    }
    Ok(())
}

fn load_init_tok2vec_bytes(path: &Path) -> Result<Vec<u8>> {
    if !path.is_file() {
        return Err(SpacyError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!(
                "can't find pretrained tok2vec weights at '{}'",
                path.display()
            ),
        )));
    }
    Ok(fs::read(path)?)
}

fn apply_top_level_init_tok2vec(
    nlp: &mut Language,
    interpolated: &Config,
    weights_path: &Path,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    let bytes = load_init_tok2vec_bytes(weights_path)?;

    let (target_comp, target_layer) = if let Ok(pretrain_sec) =
        interpolated.get_section("pretraining")
        && let Some(ConfigValue::String(comp)) = pretrain_sec.get("component")
        && !comp.is_empty()
    {
        let layer = match pretrain_sec.get("layer") {
            None | Some(ConfigValue::Null) => String::new(),
            Some(ConfigValue::String(s)) => s.clone(),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string for [pretraining] layer, got {other:?}"
                )));
            }
        };
        resolve_tok2vec_target_location_with(nlp, comp, &layer, dispatch)?
    } else if nlp.has_component("tok2vec") {
        (String::from("tok2vec"), String::new())
    } else {
        let mut found: Option<(String, String)> = None;
        for name in nlp.component_names() {
            let pipe = nlp.get_pipe(name)?;
            if let Some(model) = pipe_model_ref_with(pipe, dispatch)
                && model.has_ref("tok2vec")
            {
                found = Some(resolve_tok2vec_target_location_with(
                    nlp, name, "tok2vec", dispatch,
                )?);
                break;
            }
        }
        found.ok_or_else(|| {
            SpacyError::Config(String::from(
                "[initialize] init_tok2vec was specified, but no 'tok2vec' component or component with a 'tok2vec' layer reference exists in the pipeline",
            ))
        })?
    };

    let pipe = nlp.get_pipe_mut(&target_comp)?;
    let (model, _) = pipe_model_and_ops_mut_with(pipe, dispatch).ok_or_else(|| {
        SpacyError::Config(format!(
            "init_tok2vec target component '{target_comp}' does not own a neural model"
        ))
    })?;
    if target_layer.is_empty() {
        model.from_bytes(&bytes)?;
    } else {
        model.get_ref_mut(&target_layer)?.from_bytes(&bytes)?;
    }
    Ok(())
}

fn apply_component_init_tok2vec(
    nlp: &mut Language,
    comp_name: &str,
    weights_path: &Path,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    let bytes = load_init_tok2vec_bytes(weights_path)?;
    let is_tok2vec = nlp
        .get_pipe(comp_name)?
        .as_any()
        .downcast_ref::<Tok2Vec>()
        .is_some();
    if is_tok2vec {
        let pipe = nlp.get_pipe_mut(comp_name)?;
        let (model, _) = pipe_model_and_ops_mut_with(pipe, dispatch).ok_or_else(|| {
            SpacyError::Config(format!(
                "component '{comp_name}' does not own a neural model for init_tok2vec"
            ))
        })?;
        model.from_bytes(&bytes)?;
        return Ok(());
    }

    let (target_comp, target_layer) =
        resolve_tok2vec_target_location_with(nlp, comp_name, "tok2vec", dispatch)?;
    let pipe = nlp.get_pipe_mut(&target_comp)?;
    let (model, _) = pipe_model_and_ops_mut_with(pipe, dispatch).ok_or_else(|| {
        SpacyError::Config(format!(
            "component '{target_comp}' does not own a neural model for init_tok2vec"
        ))
    })?;
    if target_layer.is_empty() {
        model.from_bytes(&bytes)?;
    } else {
        model.get_ref_mut(&target_layer)?.from_bytes(&bytes)?;
    }
    Ok(())
}

fn warn_frozen_listener_mismatches(
    nlp: &Language,
    frozen_set: &BTreeSet<String>,
    annotating_set: &BTreeSet<String>,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<()> {
    let active: Vec<String> = nlp.pipe_names().into_iter().map(str::to_string).collect();
    let mut tok2vec_positions: Vec<(usize, String)> = Vec::new();
    for (idx, name) in active.iter().enumerate() {
        if nlp
            .get_pipe(name)?
            .as_any()
            .downcast_ref::<Tok2Vec>()
            .is_some()
        {
            tok2vec_positions.push((idx, name.clone()));
        }
    }

    for (idx, listener_name) in active.iter().enumerate() {
        let pipe = nlp.get_pipe(listener_name)?;
        let Some(model) = pipe_model_ref_with(pipe, dispatch) else {
            continue;
        };
        for (upstream, _) in find_listeners(model) {
            let upstream_comp = if upstream == "*" {
                tok2vec_positions
                    .iter()
                    .rev()
                    .find(|(t_idx, _)| *t_idx < idx)
                    .map(|(_, n)| n.clone())
            } else {
                Some(upstream)
            };
            let Some(t2v_name) = upstream_comp else {
                continue;
            };
            if frozen_set.contains(listener_name) && !frozen_set.contains(&t2v_name) {
                diag::emit_warning(
                    "W087",
                    &format!(
                        "Component '{t2v_name}' will be (re)trained, but the component '{listener_name}' depends on it via a listener and is frozen."
                    ),
                );
            }
            if !frozen_set.contains(listener_name)
                && frozen_set.contains(&t2v_name)
                && !annotating_set.contains(&t2v_name)
            {
                diag::emit_warning(
                    "W086",
                    &format!(
                        "Component '{listener_name}' will be (re)trained, but it needs the component '{t2v_name}' which is frozen and not in annotating_components."
                    ),
                );
            }
        }
    }
    Ok(())
}

/// Assembles and deterministically initializes a [`Language`] pipeline from `config`
/// using default [`InitNlpOptions`].
///
/// Corresponds to Python `spacy.training.initialize.init_nlp(config)`.
///
/// # Errors
///
/// Returns configuration, registry, corpus-loading, or component-initialization errors.
///
/// # Differences from Upstream
///
/// Uses explicit [`InitNlpOptions`] (via [`init_nlp_with_options`]) for custom
/// factories, registries, and dispatch hooks without global mutable singletons.
///
/// # Examples
///
/// ```rust
/// use spacy_infra::config::Config;
/// use spacy_training::init_nlp;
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
/// let nlp = init_nlp(&cfg)?;
/// assert_eq!(nlp.pipe_names(), vec!["sentencizer"]);
/// # Ok(())
/// # }
/// ```
pub fn init_nlp(config: &Config) -> Result<Language> {
    init_nlp_with_options(config, InitNlpOptions::default())
}

/// Assemble and deterministically initialize a [`Language`] pipeline from `config` and explicit
/// [`InitNlpOptions`], executing the full 6-stage `[initialize]` workflow.
#[allow(clippy::too_many_lines)]
pub fn init_nlp_with_options(config: &Config, options: InitNlpOptions<'_>) -> Result<Language> {
    // 0. Apply overrides, interpolate, identify sourced components, and resolve RegistryHub.
    let mut working_cfg = config.clone();
    if !options.config_overrides.is_empty() {
        working_cfg.apply_overrides(&options.config_overrides)?;
    }
    let interpolated = working_cfg.interpolate()?;
    let sourced_components = get_sourced_components(&interpolated);
    let seed = parse_config_seed(&interpolated)?;

    let empty_init = ConfigSection::new();
    let init_sec = match interpolated.get_section("initialize") {
        Ok(sec) => {
            for key in sec.keys() {
                if !ALLOWED_INIT_KEYS.contains(&key) {
                    return Err(SpacyError::Config(format!(
                        "unknown key '{key}' in [initialize] section"
                    )));
                }
            }
            sec
        }
        Err(_) => &empty_init,
    };

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(builtin_training_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(h), _) => *h,
        (None, Some(h)) => h,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_training::initialize::init_nlp_with_options",
            )));
        }
    };

    // Assemble pipeline via Layer 6 spacy_ml::from_config_with_options.
    let mut nlp = from_config_with_options(
        &interpolated,
        FromConfigOptions {
            lang_registry: options.language_registry,
            factory_registry: options.factory_registry,
            registry_hub: Some(effective_hub),
            ..FromConfigOptions::default()
        },
    )?;
    if let Some(ref custom_ops) = options.ops {
        set_pipeline_ops_with(&mut nlp, Arc::clone(custom_ops), |pipe, ops| {
            options
                .dispatch_registry
                .is_some_and(|reg| reg.set_pipe_ops(pipe, ops))
        });
    }

    // Record pre-init vectors fingerprint for sourced components to check W113 after init_vocab.
    let pre_init_vec_hash: Option<u64> = if !sourced_components.is_empty() {
        let bytes = nlp.vocab().with_vectors(|v| v.to_bytes())??;
        Some(hash64(&bytes, 0))
    } else {
        None
    };

    // Extract [training] hints (frozen_components, annotating_components, train_corpus, max_epochs, optimizer).
    let training_sec = interpolated.get_section("training").ok();
    let frozen_components = match training_sec {
        Some(t_sec) => {
            parse_string_list(t_sec.get("frozen_components"), "training.frozen_components")?
        }
        None => Vec::new(),
    };
    for name in &frozen_components {
        if !nlp.has_component(name) {
            return Err(SpacyError::domain(
                "E001",
                format!(
                    "No component '{name}' found in pipeline for [training] frozen_components."
                ),
            ));
        }
    }
    let annotating_components = match training_sec {
        Some(t_sec) => parse_string_list(
            t_sec.get("annotating_components"),
            "training.annotating_components",
        )?,
        None => Vec::new(),
    };
    let max_epochs: i64 = match training_sec.and_then(|s| s.get("max_epochs")) {
        None | Some(ConfigValue::Null) => 0,
        Some(ConfigValue::Int(i)) => *i,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "expected integer for [training] max_epochs, got {other:?}"
            )));
        }
    };

    let train_corpus_dot: Option<String> = match training_sec.and_then(|s| s.get("train_corpus")) {
        None | Some(ConfigValue::Null) => None,
        Some(ConfigValue::String(s)) if !s.is_empty() => Some(s.clone()),
        Some(ConfigValue::String(_)) => None,
        Some(other) => {
            return Err(SpacyError::domain(
                "E897",
                format!(
                    "Field 'training.train_corpus' should be a dot-notation string referring to the relevant section in the config, but found {other:?}."
                ),
            ));
        }
    };

    let configured_optimizer = match training_sec.and_then(|s| s.get("optimizer")) {
        Some(ConfigValue::Section(opt_sec)) if opt_sec.contains_key("@optimizers") => {
            let mut single = Config::new();
            single
                .root_mut()
                .insert("optimizer", ConfigValue::Section(opt_sec.clone()));
            let resolved = single.resolve(effective_hub)?;
            let factory = resolved.get_object_as::<OptimizerFactory>("optimizer")?;
            Some(factory.build()?)
        }
        _ => None,
    };

    // -------------------------------------------------------------------------
    // Stage 1: before_init callback
    // -------------------------------------------------------------------------
    if let Some(before_cb) = resolve_optional_callback(init_sec, "before_init", effective_hub)? {
        nlp = before_cb.call(nlp)?;
    }

    // -------------------------------------------------------------------------
    // Stage 2: init_vocab (lookups, vocab_data JSONL, vectors)
    // -------------------------------------------------------------------------
    init_vocab_from_section(
        &mut nlp,
        init_sec,
        effective_hub,
        options.language_registry,
        options.factory_registry,
        &options.search_paths,
    )?;

    if let Some(before_hash) = pre_init_vec_hash {
        let after_bytes = nlp.vocab().with_vectors(|v| v.to_bytes())??;
        let after_hash = hash64(&after_bytes, 0);
        if after_hash != before_hash {
            for comp in &sourced_components {
                diag::emit_warning(
                    "W113",
                    &format!(
                        "Sourced component '{comp}' may not work as expected: source vectors are not identical to current pipeline vectors."
                    ),
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 3: tokenizer initialization check (reject unsupported non-empty Python keys)
    // -------------------------------------------------------------------------
    if let Some(tok_init_val) = init_sec.get("tokenizer") {
        match tok_init_val {
            ConfigValue::Null => {}
            ConfigValue::Section(tok_sec) => {
                for (k, v) in tok_sec.entries() {
                    if !matches!(v, ConfigValue::Null) {
                        return Err(SpacyError::Config(format!(
                            "unsupported non-empty [initialize.tokenizer] setting '{k}' for built-in Tokenizer"
                        )));
                    }
                }
            }
            other => {
                return Err(SpacyError::Config(format!(
                    "expected section or null for [initialize] tokenizer, got {other:?}"
                )));
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 4: [initialize.components.<name>] pre-init settings
    // -------------------------------------------------------------------------
    let mut component_init_tok2vecs: Vec<(String, PathBuf)> = Vec::new();
    if let Some(comps_init_val) = init_sec.get("components") {
        let ConfigValue::Section(comps_init_sec) = comps_init_val else {
            return Err(SpacyError::Config(format!(
                "expected section for [initialize] components, got {comps_init_val:?}"
            )));
        };
        for (comp_name, comp_val) in comps_init_sec.entries() {
            if !nlp.has_component(comp_name) {
                return Err(SpacyError::domain(
                    "E001",
                    format!(
                        "No component '{comp_name}' found in pipeline for [initialize.components.{comp_name}]."
                    ),
                ));
            }
            let ConfigValue::Section(comp_sec) = comp_val else {
                return Err(SpacyError::Config(format!(
                    "expected section for [initialize.components.{comp_name}], got {comp_val:?}"
                )));
            };

            let has_custom_init = options.dispatch_registry.is_some_and(|reg| {
                nlp.get_pipe(comp_name)
                    .is_ok_and(|pipe| reg.has_component_init_section(pipe))
            });
            let mut custom_init_sec = ConfigSection::new();

            for (key, val) in comp_sec.entries() {
                match key.as_str() {
                    "labels" | "init_labels" => {
                        let labels = resolve_component_labels(comp_name, val, effective_hub)?;
                        let pipe = nlp.get_pipe_mut(comp_name)?;
                        for label in &labels {
                            add_label_to_pipe(pipe, label, options.dispatch_registry)?;
                        }
                    }
                    "lookups" => {
                        if matches!(val, ConfigValue::Null) {
                            continue;
                        }
                        let lang_code = nlp.lang().to_string();
                        let loaded = match val {
                            ConfigValue::String(dir_str) => {
                                load_lookups_from_dir(Path::new(dir_str), Some(&lang_code))?
                            }
                            ConfigValue::Section(lkp_sec) => resolve_lookups_from_section(
                                lkp_sec,
                                Some(&lang_code),
                                effective_hub,
                            )?,
                            other => {
                                return Err(SpacyError::Config(format!(
                                    "[initialize.components.{comp_name}] lookups expected path or section, got {other:?}"
                                )));
                            }
                        };
                        let pipe = nlp.get_pipe_mut(comp_name)?;
                        let Some(lemmatizer) = pipe.as_any_mut().downcast_mut::<Lemmatizer>()
                        else {
                            return Err(SpacyError::Config(format!(
                                "[initialize.components.{comp_name}] lookups is only supported for rule-based Lemmatizer"
                            )));
                        };
                        spacy_rules::lookups::validate_lemmatizer_lookups(
                            &loaded,
                            lemmatizer.mode(),
                        )?;
                        lemmatizer.set_lookups(loaded);
                    }
                    "kb" | "kb_loader" => {
                        if matches!(val, ConfigValue::Null) {
                            continue;
                        }
                        let vocab_arc = Arc::clone(nlp.vocab());
                        let kb_factory = match val {
                            ConfigValue::String(kb_dir) => KbFactory::FromFile {
                                kb_path: PathBuf::from(kb_dir),
                            },
                            ConfigValue::Section(kb_sec) => {
                                resolve_kb_factory_from_section(kb_sec, effective_hub)?
                            }
                            other => {
                                return Err(SpacyError::Config(format!(
                                    "[initialize.components.{comp_name}] {key} expected path or @misc section, got {other:?}"
                                )));
                            }
                        };
                        let pipe = nlp.get_pipe_mut(comp_name)?;
                        let Some(linker) = pipe.as_any_mut().downcast_mut::<EntityLinker>() else {
                            return Err(SpacyError::Config(format!(
                                "[initialize.components.{comp_name}] {key} is only supported for EntityLinker"
                            )));
                        };
                        let kb = kb_factory.build(vocab_arc, linker.entity_vector_length())?;
                        linker.set_kb(kb)?;
                    }
                    "init_tok2vec" => {
                        if matches!(val, ConfigValue::Null) {
                            continue;
                        }
                        let ConfigValue::String(p) = val else {
                            return Err(SpacyError::Config(format!(
                                "[initialize.components.{comp_name}] init_tok2vec expected path string, got {val:?}"
                            )));
                        };
                        component_init_tok2vecs.push((comp_name.clone(), PathBuf::from(p)));
                    }
                    unknown => {
                        if has_custom_init {
                            custom_init_sec.insert(unknown, val.clone());
                        } else {
                            return Err(SpacyError::Config(format!(
                                "unsupported setting '{unknown}' in [initialize.components.{comp_name}]"
                            )));
                        }
                    }
                }
            }

            if !custom_init_sec.is_empty()
                && let Some(reg) = options.dispatch_registry
            {
                let pipe = nlp.get_pipe_mut(comp_name)?;
                // DD:DQ-347 — Bind component init handler outcome explicitly instead of `let _ =`.
                let _applied =
                    reg.apply_component_init_section(pipe, &custom_init_sec, effective_hub)?;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 5: Corpus resolution, resume_training for sourced pipes, initialize active pipes
    // -------------------------------------------------------------------------
    let mut examples: Vec<Example> = if let Some(ref dot_name) = train_corpus_dot {
        // Resolve the training corpus if its path is configured (non-null).
        let path_is_null = interpolated
            .get_section(dot_name)
            .ok()
            .and_then(|s| s.get("path"))
            .is_some_and(|v| matches!(v, ConfigValue::Null));
        if path_is_null {
            let dummy = nlp.make_doc("x y z")?;
            vec![Example::new(dummy.clone(), dummy)?]
        } else {
            let reader = resolve_corpus_dot_name(&interpolated, dot_name, effective_hub)?;
            let mut read_exs = reader.read(&nlp)?;
            if max_epochs == -1 && read_exs.len() > STREAMED_INIT_SAMPLE_LIMIT {
                read_exs.truncate(STREAMED_INIT_SAMPLE_LIMIT);
            }
            read_exs
        }
    } else {
        let dummy = nlp.make_doc("x y z")?;
        vec![Example::new(dummy.clone(), dummy)?]
    };

    let frozen_set: BTreeSet<String> = frozen_components.iter().cloned().collect();
    let annotating_set: BTreeSet<String> = annotating_components.iter().cloned().collect();
    let resume_components: Vec<String> = sourced_components
        .iter()
        .filter(|name| !frozen_set.contains(*name))
        .cloned()
        .collect();

    for name in &resume_components {
        let pipe = nlp.get_pipe_mut(name)?;
        resume_training_pipe_dispatched(pipe, seed, options.dispatch_registry)?;
    }

    // If a frozen Tok2Vec or registered upstream publisher is already initialized, pre-populate
    // sample docs before initializing non-frozen downstream listeners so they don't hit E203 (DQ-203, DQ-304).
    if !examples.is_empty() {
        let sample_n = examples.len().min(10);
        for name in &frozen_components {
            if let Ok(pipe) = nlp.get_pipe(name) {
                let ready_tok2vec = pipe
                    .as_any()
                    .downcast_ref::<Tok2Vec>()
                    .is_some_and(|t2v| t2v.model().is_initialized());
                let ready_upstream = options
                    .dispatch_registry
                    .is_some_and(|reg| reg.is_upstream_initialized(pipe));
                if ready_tok2vec || ready_upstream {
                    let mut docs: Vec<Doc> = examples[..sample_n]
                        .iter()
                        .map(|eg| eg.predicted.clone())
                        .collect();
                    pipe.pipe_batch(&mut docs)?;
                    for (eg, d) in examples[..sample_n].iter_mut().zip(docs) {
                        eg.predicted = d;
                    }
                }
            }
        }
    }

    // Temporarily disable frozen + resumed components during active initialization, always restoring.
    let saved_disabled: BTreeSet<String> = nlp.disabled().into_iter().map(str::to_string).collect();
    let mut init_disabled = saved_disabled.clone();
    for name in &frozen_components {
        init_disabled.insert(name.clone());
    }
    for name in &resume_components {
        init_disabled.insert(name.clone());
    }

    restore_disabled_state(&mut nlp, &init_disabled)?;
    let init_res = nlp.initialize_with_options(
        &examples,
        InitializeOptions {
            sgd: configured_optimizer,
            seed,
            dispatch: options.dispatch_registry,
            lookups: None,
        },
    );
    let restore_res = restore_disabled_state(&mut nlp, &saved_disabled);
    let _optimizer = init_res?;
    restore_res?;

    // Stage 5b: Post-init init_tok2vec loading (strict E149 validation against initialized shapes).
    if let Some(top_t2v_val) = init_sec.get("init_tok2vec") {
        match top_t2v_val {
            ConfigValue::Null => {}
            ConfigValue::String(p) if !p.is_empty() => {
                apply_top_level_init_tok2vec(
                    &mut nlp,
                    &interpolated,
                    Path::new(p),
                    options.dispatch_registry,
                )?;
            }
            ConfigValue::String(_) => {
                return Err(SpacyError::Config(String::from(
                    "[initialize] init_tok2vec path must not be empty",
                )));
            }
            other => {
                return Err(SpacyError::Config(format!(
                    "expected path string or null for [initialize] init_tok2vec, got {other:?}"
                )));
            }
        }
    }
    for (comp_name, weights_path) in &component_init_tok2vecs {
        apply_component_init_tok2vec(&mut nlp, comp_name, weights_path, options.dispatch_registry)?;
    }

    connect_tok2vec_listeners_with(&mut nlp, |pipe| {
        options
            .dispatch_registry
            .and_then(|reg| reg.model_ref(pipe))
    })?;
    if let Some(reg) = options.dispatch_registry {
        reg.connect_listeners(&mut nlp)?;
    }
    warn_frozen_listener_mismatches(
        &nlp,
        &frozen_set,
        &annotating_set,
        options.dispatch_registry,
    )?;

    // Keep meta synchronized with newly initialized labels and vectors.
    nlp.meta_mut().labels = nlp.pipe_labels();
    nlp.meta_mut().vectors = VectorsMetaInfo::from_vocab(nlp.vocab())?;

    // -------------------------------------------------------------------------
    // Stage 6: after_init callback
    // -------------------------------------------------------------------------
    if let Some(after_cb) = resolve_optional_callback(init_sec, "after_init", effective_hub)? {
        nlp = after_cb.call(nlp)?;
    }

    Ok(nlp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_sourced_components_distinguishes_source_from_factory() {
        let cfg = Config::from_str(
            r#"
[nlp]
lang = "en"
pipeline = ["tok2vec", "ner"]

[components]

[components.tok2vec]
source = "/tmp/base_model"

[components.ner]
factory = "ner"
"#,
        )
        .unwrap();
        assert_eq!(get_sourced_components(&cfg), vec![String::from("tok2vec")]);
    }
}
