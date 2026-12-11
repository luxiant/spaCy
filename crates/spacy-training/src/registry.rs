//! Explicit Layer 7 [`RegistryHub`] integration across 8 training namespaces
//! (`"readers"`, `"batchers"`, `"augmenters"`, `"scorers"`, `"schedules"`, `"optimizers"`,
//! `"callbacks"`, `"loggers"`) plus `"architectures"` pretraining objectives
//! with strongly typed `Send + Sync` downcast wrappers (`DQ-180`, `DQ-183`~`DQ-185`, `DQ-204`, `DQ-210`, `DQ-211`).

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_infra::config::{ConfigValue, ResolvedSection};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::{FactoryOutput, RegistryHub};
use spacy_language::language::Language;
use spacy_ml::models::builtin_registry_hub;

use crate::augment::{
    Augmenter, CombinedAugmenterConfig, OrthVariants, PairedOrthVariant, SingleOrthVariant,
    combined_augmenters, lower_casing_augmenter, orth_variants_augmenter,
};
use crate::batchers::{minibatch_by_padded, minibatch_by_sequence, minibatch_by_words};
use crate::callbacks::create_copy_from_base_model;
use crate::corpus::{Corpus, CorpusConfig, JsonlCorpus, PlainTextCorpus, read_labels};
use crate::example::Example;
use crate::loggers::{ConsoleLogger, ConsoleLoggerOptions, LoggerFactory, validate_progress_bar};
use crate::optimizer::{
    AdamConfig, DEFAULT_BETA1, DEFAULT_BETA2, DEFAULT_EPS, DEFAULT_GRAD_CLIP, DEFAULT_L2,
    DEFAULT_LEARN_RATE, Optimizer, SgdConfig,
};
use crate::pretrain_objectives::{
    PretrainCharacters, PretrainObjectiveFactory, PretrainVectorLoss, PretrainVectors,
};
use crate::schedule::{
    CompoundingSchedule, ConstantSchedule, ConstantThenSchedule, CyclicTriangularSchedule,
    DecayingSchedule, FloatSchedule, PlateauSchedule, SlantedTriangularSchedule,
    WarmupLinearSchedule,
};
use crate::scorer::{
    ScoreMap, get_ner_prf, score_cats, score_deps, score_links, score_sents, score_spans,
    score_token_attr, score_token_attr_per_feat,
};

// DD:DQ-180 — Register built-in readers, batchers, and augmenters explicitly into RegistryHub with Send+Sync downcast wrappers.
// DD:DQ-183 — Register all 16 upstream @scorers factories into RegistryHub with public ScorerFn newtype wrapper.
// DD:DQ-184 — Register all 8 built-in @schedules factories into RegistryHub with public ScheduleFactory newtype wrapper.
// DD:DQ-185 — Register Adam.v1, SGD.v1, and RAdam.v1 into @optimizers and expose builtin_training_registry_hub().
// DD:DQ-204 — Register spacy.copy_from_base_model.v1 into @callbacks reusing LanguageCallback.
// DD:DQ-210 — Register spacy.ConsoleLogger.v1/.v2/.v3 into @loggers using LoggerFactory with strict validation.
// DD:DQ-211 — Register spacy.PretrainCharacters.v1 and spacy.PretrainVectors.v1 into @architectures via PretrainObjectiveFactory.

const DEFAULT_SPANS_KEY: &str = "sc";

type ReaderClosure = dyn Fn(&Language) -> Result<Vec<Example>> + Send + Sync;
type BatcherClosure = dyn Fn(Vec<Example>) -> Result<Vec<Vec<Example>>> + Send + Sync;
type ScorerClosure = dyn Fn(&[Example]) -> Result<ScoreMap> + Send + Sync;

/// Downcast wrapper for resolved `@readers` corpus factories (`DQ-180`).
#[derive(Clone)]
pub struct CorpusReaderFactory(Arc<ReaderClosure>);

impl fmt::Debug for CorpusReaderFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CorpusReaderFactory(<fn>)")
    }
}

impl CorpusReaderFactory {
    /// Wrap a corpus reader closure.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&Language) -> Result<Vec<Example>> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Read all [`Example`] items from this corpus using `nlp`.
    pub fn read(&self, nlp: &Language) -> Result<Vec<Example>> {
        (self.0)(nlp)
    }
}

/// Downcast wrapper for `spacy.read_labels.v1` resolved label tables (`DQ-180`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadLabelsResult(pub Option<BTreeMap<String, Vec<String>>>);

/// Downcast wrapper for resolved `@batchers` factories (`DQ-180`).
#[derive(Clone)]
pub struct BatcherFactory(Arc<BatcherClosure>);

impl fmt::Debug for BatcherFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("BatcherFactory(<fn>)")
    }
}

impl BatcherFactory {
    /// Wrap a minibatch partitioning function.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(Vec<Example>) -> Result<Vec<Vec<Example>>> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Partition `examples` into minibatches.
    pub fn batch(&self, examples: Vec<Example>) -> Result<Vec<Vec<Example>>> {
        (self.0)(examples)
    }
}

/// Downcast wrapper for resolved `@augmenters` factories (`DQ-180`).
#[derive(Debug, Clone)]
pub struct AugmenterFactory(pub Augmenter);

impl AugmenterFactory {
    /// Wrap an [`Augmenter`].
    #[must_use]
    pub const fn new(augmenter: Augmenter) -> Self {
        Self(augmenter)
    }

    /// Borrow the underlying [`Augmenter`].
    #[must_use]
    pub const fn as_augmenter(&self) -> &Augmenter {
        &self.0
    }
}

/// Downcast wrapper for resolved `@scorers` functions (`DQ-183`).
#[derive(Clone)]
pub struct ScorerFn(Arc<ScorerClosure>);

impl fmt::Debug for ScorerFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ScorerFn(<fn>)")
    }
}

impl ScorerFn {
    /// Wrap a scoring closure.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn(&[Example]) -> Result<ScoreMap> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Evaluate `examples` using this scorer.
    pub fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        (self.0)(examples)
    }
}

/// Downcast wrapper for resolved `@schedules` factories (`DQ-184`).
#[derive(Debug, Clone)]
pub struct ScheduleFactory(pub FloatSchedule);

impl ScheduleFactory {
    /// Wrap a prototype [`FloatSchedule`].
    #[must_use]
    pub const fn new(schedule: FloatSchedule) -> Self {
        Self(schedule)
    }

    /// Instantiate a fresh clone of the schedule starting at step `0`.
    #[must_use]
    pub fn build(&self) -> FloatSchedule {
        let mut cloned = self.0.clone();
        cloned.reset();
        cloned
    }
}

/// Downcast wrapper for resolved `@optimizers` factories (`DQ-185`).
#[derive(Clone)]
pub struct OptimizerFactory(Arc<dyn Fn() -> Result<Optimizer> + Send + Sync>);

impl fmt::Debug for OptimizerFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OptimizerFactory(<fn>)")
    }
}

impl OptimizerFactory {
    /// Wrap an optimizer constructor closure.
    #[must_use]
    pub fn new<F>(func: F) -> Self
    where
        F: Fn() -> Result<Optimizer> + Send + Sync + 'static,
    {
        Self(Arc::new(func))
    }

    /// Build a fresh [`Optimizer`] instance.
    pub fn build(&self) -> Result<Optimizer> {
        (self.0)()
    }
}

// -----------------------------------------------------------------------------
// ResolvedSection extraction helpers
// -----------------------------------------------------------------------------

fn register_if_absent<F>(hub: &mut RegistryHub, ns: &str, name: &str, factory: F) -> Result<()>
where
    F: Fn(ResolvedSection) -> Result<FactoryOutput> + Send + Sync + 'static,
{
    if !hub.contains(ns, name) {
        hub.register(ns, name, factory)?;
    }
    Ok(())
}

fn req_path(sec: &ResolvedSection, key: &str) -> Result<PathBuf> {
    match sec.get_value(key) {
        Some(ConfigValue::String(s)) if !s.is_empty() => Ok(PathBuf::from(s)),
        None | Some(ConfigValue::Null) => Err(SpacyError::domain(
            "E913",
            format!("Corpus parameter '{key}' can't be None or omitted."),
        )),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string path for '{key}', got {other:?}"
        ))),
    }
}

fn req_f64(sec: &ResolvedSection, key: &str) -> Result<f64> {
    match sec.get_value(key) {
        Some(ConfigValue::Float(f)) => Ok(*f),
        Some(ConfigValue::Int(i)) => Ok(*i as f64),
        Some(other) => Err(SpacyError::Config(format!(
            "expected numeric value for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required numeric parameter '{key}'"
        ))),
    }
}

fn opt_f64(sec: &ResolvedSection, key: &str, default: f64) -> Result<f64> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Float(f)) => Ok(*f),
        Some(ConfigValue::Int(i)) => Ok(*i as f64),
        Some(other) => Err(SpacyError::Config(format!(
            "expected numeric value for '{key}', got {other:?}"
        ))),
    }
}

fn req_usize(sec: &ResolvedSection, key: &str) -> Result<usize> {
    match sec.get_value(key) {
        Some(ConfigValue::Int(i)) if *i >= 0 => Ok(*i as usize),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
        None => Err(SpacyError::Config(format!(
            "missing required integer parameter '{key}'"
        ))),
    }
}

fn opt_usize(sec: &ResolvedSection, key: &str, default: usize) -> Result<usize> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(i)) if *i >= 0 => Ok(*i as usize),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
    }
}

fn opt_u64(sec: &ResolvedSection, key: &str, default: u64) -> Result<u64> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Int(i)) if *i >= 0 => Ok(*i as u64),
        Some(other) => Err(SpacyError::Config(format!(
            "expected non-negative integer for '{key}', got {other:?}"
        ))),
    }
}

fn opt_bool(sec: &ResolvedSection, key: &str, default: bool) -> Result<bool> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default),
        Some(ConfigValue::Bool(b)) => Ok(*b),
        Some(other) => Err(SpacyError::Config(format!(
            "expected boolean for '{key}', got {other:?}"
        ))),
    }
}

fn opt_string(sec: &ResolvedSection, key: &str, default: &str) -> Result<String> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(default.to_string()),
        Some(ConfigValue::String(s)) => Ok(s.clone()),
        Some(other) => Err(SpacyError::Config(format!(
            "expected string for '{key}', got {other:?}"
        ))),
    }
}

fn opt_optional_path(sec: &ResolvedSection, key: &str) -> Result<Option<PathBuf>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::String(s)) => Ok(Some(PathBuf::from(s))),
        Some(other) => Err(SpacyError::Config(format!(
            "expected optional string path for '{key}', got {other:?}"
        ))),
    }
}

fn opt_optional_string(sec: &ResolvedSection, key: &str) -> Result<Option<String>> {
    match sec.get_value(key) {
        None | Some(ConfigValue::Null) => Ok(None),
        Some(ConfigValue::String(s)) => Ok(Some(s.clone())),
        Some(other) => Err(SpacyError::Config(format!(
            "expected optional string for '{key}', got {other:?}"
        ))),
    }
}

fn req_schedule_or_f64(sec: &ResolvedSection, key: &str) -> Result<FloatSchedule> {
    if let Ok(sf) = sec.get_object_as::<ScheduleFactory>(key) {
        return Ok(sf.build());
    }
    let val = req_f64(sec, key)?;
    FloatSchedule::constant(val)
}

fn opt_schedule_or_f64(sec: &ResolvedSection, key: &str, default: f64) -> Result<FloatSchedule> {
    if let Ok(sf) = sec.get_object_as::<ScheduleFactory>(key) {
        return Ok(sf.build());
    }
    let val = opt_f64(sec, key, default)?;
    FloatSchedule::constant(val)
}

fn parse_orth_variants_value(val: &ConfigValue) -> Result<OrthVariants> {
    let ConfigValue::Section(sec) = val else {
        return Err(SpacyError::Config(format!(
            "expected section/map for 'orth_variants', got {val:?}"
        )));
    };
    let mut out = OrthVariants::default();
    if let Some(ConfigValue::Array(singles)) = sec.get("single") {
        for item in singles {
            let ConfigValue::Section(entry) = item else {
                return Err(SpacyError::Config(String::from(
                    "expected object in orth_variants.single",
                )));
            };
            let tags = config_str_vec(entry.get("tags"))?;
            let variants = config_str_vec(entry.get("variants"))?;
            out.single.push(SingleOrthVariant { tags, variants });
        }
    }
    if let Some(ConfigValue::Array(paired)) = sec.get("paired") {
        for item in paired {
            let ConfigValue::Section(entry) = item else {
                return Err(SpacyError::Config(String::from(
                    "expected object in orth_variants.paired",
                )));
            };
            let tags = config_str_vec(entry.get("tags"))?;
            let mut pairs = Vec::new();
            if let Some(ConfigValue::Array(raw_pairs)) = entry.get("variants") {
                for p in raw_pairs {
                    let ConfigValue::Array(arr) = p else {
                        return Err(SpacyError::Config(String::from(
                            "expected 2-element pair array in orth_variants.paired.variants",
                        )));
                    };
                    if arr.len() != 2 {
                        return Err(SpacyError::Config(String::from(
                            "orth_variants.paired pair must have length 2",
                        )));
                    }
                    let (ConfigValue::String(a), ConfigValue::String(b)) = (&arr[0], &arr[1])
                    else {
                        return Err(SpacyError::Config(String::from(
                            "orth_variants.paired elements must be strings",
                        )));
                    };
                    pairs.push([a.clone(), b.clone()]);
                }
            }
            out.paired.push(PairedOrthVariant {
                tags,
                variants: pairs,
            });
        }
    }
    Ok(out)
}

fn config_str_vec(val: Option<&ConfigValue>) -> Result<Vec<String>> {
    match val {
        None | Some(ConfigValue::Null) => Ok(Vec::new()),
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::String(s) => out.push(s.clone()),
                    other => {
                        return Err(SpacyError::Config(format!(
                            "expected string element, got {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(SpacyError::Config(format!(
            "expected string array, got {other:?}"
        ))),
    }
}

/// Register all built-in Layer 7 training factories into `hub` across 8 namespaces
/// (`"readers"`, `"batchers"`, `"augmenters"`, `"scorers"`, `"schedules"`, `"optimizers"`,
/// `"callbacks"`, `"loggers"`) plus `"architectures"` pretraining objectives without touching
/// any global state (`DQ-180`, `DQ-183`~`DQ-185`, `DQ-204`, `DQ-210`, `DQ-211`).
#[allow(clippy::too_many_lines)]
pub fn register_builtin_training_registries(hub: &mut RegistryHub) -> Result<()> {
    // -------------------------------------------------------------------------
    // @readers (4 entries)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "readers", "spacy.Corpus.v1", |sec| {
        let path = req_path(&sec, "path")?;
        let gold_preproc = opt_bool(&sec, "gold_preproc", false)?;
        let max_length = opt_usize(&sec, "max_length", 0)?;
        let limit = opt_usize(&sec, "limit", 0)?;
        let shuffle = opt_bool(&sec, "shuffle", false)?;
        let seed = match sec.get_value("seed") {
            None | Some(ConfigValue::Null) => None,
            Some(ConfigValue::Int(i)) if *i >= 0 => Some(*i as u64),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected optional non-negative integer for 'seed', got {other:?}"
                )));
            }
        };
        let augmenter = match sec.get_object_as::<AugmenterFactory>("augmenter") {
            Ok(af) => af.as_augmenter().clone(),
            Err(_) => Augmenter::identity(),
        };
        let corpus = Corpus::new(CorpusConfig {
            path,
            limit,
            gold_preproc,
            max_length,
            shuffle,
            seed,
        })
        .with_augmenter(augmenter);
        Ok(Box::new(CorpusReaderFactory::new(move |nlp| {
            corpus.read(nlp)
        })))
    })?;

    register_if_absent(hub, "readers", "spacy.JsonlCorpus.v1", |sec| {
        let path = req_path(&sec, "path")?;
        let min_length = opt_usize(&sec, "min_length", 0)?;
        let max_length = opt_usize(&sec, "max_length", 0)?;
        let limit = opt_usize(&sec, "limit", 0)?;
        let corpus = JsonlCorpus::new(path, min_length, max_length, limit);
        Ok(Box::new(CorpusReaderFactory::new(move |nlp| {
            corpus.read(nlp)
        })))
    })?;

    register_if_absent(hub, "readers", "spacy.PlainTextCorpus.v1", |sec| {
        let path = req_path(&sec, "path")?;
        let min_length = opt_usize(&sec, "min_length", 0)?;
        let max_length = opt_usize(&sec, "max_length", 0)?;
        let corpus = PlainTextCorpus::new(path, min_length, max_length);
        Ok(Box::new(CorpusReaderFactory::new(move |nlp| {
            corpus.read(nlp)
        })))
    })?;

    register_if_absent(hub, "readers", "spacy.read_labels.v1", |sec| {
        let path = req_path(&sec, "path")?;
        let require = opt_bool(&sec, "require", false)?;
        let labels = read_labels(&path, require)?;
        Ok(Box::new(ReadLabelsResult(labels)))
    })?;

    // -------------------------------------------------------------------------
    // @batchers (3 entries)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "batchers", "spacy.batch_by_words.v1", |sec| {
        let size = req_schedule_or_f64(&sec, "size")?;
        let tolerance = opt_f64(&sec, "tolerance", 0.2)?;
        let discard_oversize = opt_bool(&sec, "discard_oversize", false)?;
        Ok(Box::new(BatcherFactory::new(move |examples| {
            minibatch_by_words(
                examples,
                size.clone(),
                tolerance,
                discard_oversize,
                Example::len,
            )
        })))
    })?;

    register_if_absent(hub, "batchers", "spacy.batch_by_padded.v1", |sec| {
        let size = req_schedule_or_f64(&sec, "size")?;
        let buffer = opt_usize(&sec, "buffer", 256)?;
        let discard_oversize = opt_bool(&sec, "discard_oversize", false)?;
        Ok(Box::new(BatcherFactory::new(move |examples| {
            minibatch_by_padded(
                examples,
                size.clone(),
                buffer,
                discard_oversize,
                Example::len,
            )
        })))
    })?;

    register_if_absent(hub, "batchers", "spacy.batch_by_sequence.v1", |sec| {
        let size = req_schedule_or_f64(&sec, "size")?;
        Ok(Box::new(BatcherFactory::new(move |examples| {
            minibatch_by_sequence(examples, size.clone())
        })))
    })?;

    // -------------------------------------------------------------------------
    // @augmenters (3 entries)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "augmenters", "spacy.lower_case.v1", |sec| {
        let level = req_f64(&sec, "level")?;
        let seed = opt_u64(&sec, "seed", 0)?;
        let aug = lower_casing_augmenter(level, seed)?;
        Ok(Box::new(AugmenterFactory::new(aug)))
    })?;

    register_if_absent(hub, "augmenters", "spacy.orth_variants.v1", |sec| {
        let level = req_f64(&sec, "level")?;
        let lower = opt_f64(&sec, "lower", 0.0)?;
        let seed = opt_u64(&sec, "seed", 0)?;
        let orth_variants = match sec.get_value("orth_variants") {
            None | Some(ConfigValue::Null) => OrthVariants::default(),
            Some(v) => parse_orth_variants_value(v)?,
        };
        let aug = orth_variants_augmenter(level, lower, orth_variants, seed)?;
        Ok(Box::new(AugmenterFactory::new(aug)))
    })?;

    register_if_absent(hub, "augmenters", "spacy.combined_augmenter.v1", |sec| {
        let lower_level = opt_f64(&sec, "lower_level", 0.0)?;
        let orth_level = opt_f64(&sec, "orth_level", 0.0)?;
        let orth_variants = match sec.get_value("orth_variants") {
            None | Some(ConfigValue::Null) => None,
            Some(v) => Some(parse_orth_variants_value(v)?),
        };
        let whitespace_level = opt_f64(&sec, "whitespace_level", 0.0)?;
        let whitespace_per_token = opt_f64(&sec, "whitespace_per_token", 0.0)?;
        let whitespace_variants = match sec.get_value("whitespace_variants") {
            None | Some(ConfigValue::Null) => None,
            Some(v) => Some(config_str_vec(Some(v))?),
        };
        let seed = opt_u64(&sec, "seed", 0)?;
        let aug = combined_augmenters(CombinedAugmenterConfig {
            lower_level,
            orth_level,
            orth_variants,
            whitespace_level,
            whitespace_per_token,
            whitespace_variants,
            seed,
        })?;
        Ok(Box::new(AugmenterFactory::new(aug)))
    })?;

    // -------------------------------------------------------------------------
    // @scorers (16 entries matching spacy/registrations.py)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "scorers", "spacy.tagger_scorer.v1", |_sec| {
        Ok(Box::new(ScorerFn::new(|examples| {
            score_token_attr(examples, AttrId::Tag, "tag")
        })))
    })?;

    for name in ["spacy.ner_scorer.v1", "spacy.entity_ruler_scorer.v1"] {
        register_if_absent(hub, "scorers", name, |_sec| {
            Ok(Box::new(ScorerFn::new(get_ner_prf)))
        })?;
    }

    register_if_absent(hub, "scorers", "spacy.senter_scorer.v1", |_sec| {
        Ok(Box::new(ScorerFn::new(score_sents)))
    })?;

    for name in ["spacy.textcat_scorer.v1", "spacy.textcat_scorer.v2"] {
        register_if_absent(hub, "scorers", name, |_sec| {
            Ok(Box::new(ScorerFn::new(|examples| {
                score_cats(examples, "cats", &[], false, None, None)
            })))
        })?;
    }

    for name in [
        "spacy.textcat_multilabel_scorer.v1",
        "spacy.textcat_multilabel_scorer.v2",
    ] {
        register_if_absent(hub, "scorers", name, |_sec| {
            Ok(Box::new(ScorerFn::new(|examples| {
                score_cats(examples, "cats", &[], true, None, None)
            })))
        })?;
    }

    register_if_absent(hub, "scorers", "spacy.lemmatizer_scorer.v1", |_sec| {
        Ok(Box::new(ScorerFn::new(|examples| {
            score_token_attr(examples, AttrId::Lemma, "lemma")
        })))
    })?;

    register_if_absent(hub, "scorers", "spacy.span_finder_scorer.v1", |sec| {
        let spans_key = opt_string(&sec, "spans_key", DEFAULT_SPANS_KEY)?;
        Ok(Box::new(ScorerFn::new(move |examples| {
            let attr = format!("spans_{spans_key}");
            score_spans(examples, &attr, Some(&spans_key), false, true)
        })))
    })?;

    for name in [
        "spacy.spancat_scorer.v1",
        "spacy.overlapping_labeled_spans_scorer.v1",
    ] {
        register_if_absent(hub, "scorers", name, |sec| {
            let spans_key = opt_string(&sec, "spans_key", DEFAULT_SPANS_KEY)?;
            Ok(Box::new(ScorerFn::new(move |examples| {
                let attr = format!("spans_{spans_key}");
                score_spans(examples, &attr, Some(&spans_key), true, true)
            })))
        })?;
    }

    register_if_absent(hub, "scorers", "spacy.entity_linker_scorer.v1", |_sec| {
        Ok(Box::new(ScorerFn::new(|examples| {
            score_links(examples, &["NIL"])
        })))
    })?;

    register_if_absent(hub, "scorers", "spacy.attribute_ruler_scorer.v1", |_sec| {
        Ok(Box::new(ScorerFn::new(|examples| {
            let mut results = ScoreMap::new();
            results.extend(score_token_attr(examples, AttrId::Tag, "tag")?);
            results.extend(score_token_attr(examples, AttrId::Pos, "pos")?);
            results.extend(score_token_attr(examples, AttrId::Morph, "morph")?);
            results.extend(score_token_attr_per_feat(examples, AttrId::Morph, "morph")?);
            results.extend(score_token_attr(examples, AttrId::Lemma, "lemma")?);
            Ok(results)
        })))
    })?;

    register_if_absent(hub, "scorers", "spacy.parser_scorer.v1", |_sec| {
        Ok(Box::new(ScorerFn::new(|examples| {
            let mut results = score_sents(examples)?;
            results.extend(score_deps(examples, "dep", &["p", "punct"])?);
            Ok(results)
        })))
    })?;

    register_if_absent(hub, "scorers", "spacy.morphologizer_scorer.v1", |_sec| {
        Ok(Box::new(ScorerFn::new(|examples| {
            let mut results = ScoreMap::new();
            results.extend(score_token_attr(examples, AttrId::Pos, "pos")?);
            results.extend(score_token_attr(examples, AttrId::Morph, "morph")?);
            results.extend(score_token_attr_per_feat(examples, AttrId::Morph, "morph")?);
            Ok(results)
        })))
    })?;

    // -------------------------------------------------------------------------
    // @schedules (8 entries)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "schedules", "constant.v1", |sec| {
        let rate = req_f64(&sec, "rate")?;
        let sched = FloatSchedule::from_boxed(Box::new(ConstantSchedule::new(rate)?));
        Ok(Box::new(ScheduleFactory::new(sched)))
    })?;

    register_if_absent(hub, "schedules", "constant_then.v1", |sec| {
        let rate = req_f64(&sec, "rate")?;
        let steps = req_usize(&sec, "steps")?;
        let inner = req_schedule_or_f64(&sec, "schedule")?;
        let sched =
            FloatSchedule::from_boxed(Box::new(ConstantThenSchedule::new(rate, steps, inner)?));
        Ok(Box::new(ScheduleFactory::new(sched)))
    })?;

    register_if_absent(hub, "schedules", "decaying.v1", |sec| {
        let base_rate = req_f64(&sec, "base_rate")?;
        let decay = req_f64(&sec, "decay")?;
        let t = opt_usize(&sec, "t", 0)?;
        let sched =
            FloatSchedule::from_boxed(Box::new(DecayingSchedule::new(base_rate, decay, t)?));
        Ok(Box::new(ScheduleFactory::new(sched)))
    })?;

    register_if_absent(hub, "schedules", "compounding.v1", |sec| {
        let start = req_f64(&sec, "start")?;
        let stop = req_f64(&sec, "stop")?;
        let compound = req_f64(&sec, "compound")?;
        let sched =
            FloatSchedule::from_boxed(Box::new(CompoundingSchedule::new(start, stop, compound)?));
        Ok(Box::new(ScheduleFactory::new(sched)))
    })?;

    register_if_absent(hub, "schedules", "slanted_triangular.v1", |sec| {
        let max_rate = req_f64(&sec, "max_rate")?;
        let num_steps = req_usize(&sec, "num_steps")?;
        let cut_frac = opt_f64(&sec, "cut_frac", 0.1)?;
        let ratio = opt_f64(&sec, "ratio", 32.0)?;
        let decay = opt_f64(&sec, "decay", 1.0)?;
        let t = opt_f64(&sec, "t", 0.0)?;
        let sched = FloatSchedule::from_boxed(Box::new(SlantedTriangularSchedule::new(
            max_rate, num_steps, cut_frac, ratio, decay, t,
        )?));
        Ok(Box::new(ScheduleFactory::new(sched)))
    })?;

    register_if_absent(hub, "schedules", "warmup_linear.v1", |sec| {
        let initial_rate = req_f64(&sec, "initial_rate")?;
        let warmup_steps = req_usize(&sec, "warmup_steps")?;
        let total_steps = req_usize(&sec, "total_steps")?;
        let sched = FloatSchedule::from_boxed(Box::new(WarmupLinearSchedule::new(
            initial_rate,
            warmup_steps,
            total_steps,
        )?));
        Ok(Box::new(ScheduleFactory::new(sched)))
    })?;

    register_if_absent(hub, "schedules", "cyclic_triangular.v1", |sec| {
        let min_lr = req_f64(&sec, "min_lr")?;
        let max_lr = req_f64(&sec, "max_lr")?;
        let period = req_usize(&sec, "period")?;
        let sched = FloatSchedule::from_boxed(Box::new(CyclicTriangularSchedule::new(
            min_lr, max_lr, period,
        )?));
        Ok(Box::new(ScheduleFactory::new(sched)))
    })?;

    register_if_absent(hub, "schedules", "plateau.v1", |sec| {
        let initial_rate = req_f64(&sec, "initial_rate")?;
        let factor = opt_f64(&sec, "factor", 0.5)?;
        let patience = opt_usize(&sec, "patience", 1)?;
        let min_rate = opt_f64(&sec, "min_rate", 0.0)?;
        let sched = FloatSchedule::from_boxed(Box::new(PlateauSchedule::new(
            initial_rate,
            factor,
            patience,
            min_rate,
        )?));
        Ok(Box::new(ScheduleFactory::new(sched)))
    })?;

    // -------------------------------------------------------------------------
    // @optimizers (3 entries: Adam.v1, SGD.v1, RAdam.v1)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "optimizers", "Adam.v1", |sec| {
        let cfg = parse_adam_config(&sec)?;
        // Validate immediately during config resolution.
        let _validated = Optimizer::adam(cfg.clone())?;
        Ok(Box::new(OptimizerFactory::new(move || {
            Optimizer::adam(cfg.clone())
        })))
    })?;

    register_if_absent(hub, "optimizers", "RAdam.v1", |sec| {
        let cfg = parse_adam_config(&sec)?;
        let _validated = Optimizer::radam(cfg.clone())?;
        Ok(Box::new(OptimizerFactory::new(move || {
            Optimizer::radam(cfg.clone())
        })))
    })?;

    register_if_absent(hub, "optimizers", "SGD.v1", |sec| {
        let learn_rate = req_schedule_or_f64(&sec, "learn_rate")?;
        let l2 = opt_schedule_or_f64(&sec, "L2", DEFAULT_L2)?;
        let grad_clip = opt_schedule_or_f64(&sec, "grad_clip", DEFAULT_GRAD_CLIP)?;
        let l2_is_weight_decay = opt_bool(&sec, "L2_is_weight_decay", true)?;
        let use_averages = opt_bool(&sec, "use_averages", true)?;
        let cfg = SgdConfig {
            learn_rate,
            l2,
            l2_is_weight_decay,
            grad_clip,
            use_averages,
        };
        let _validated = Optimizer::sgd(cfg.clone())?;
        Ok(Box::new(OptimizerFactory::new(move || {
            Optimizer::sgd(cfg.clone())
        })))
    })?;

    // -------------------------------------------------------------------------
    // @callbacks (1 built-in pure Rust entry: spacy.copy_from_base_model.v1)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "callbacks", "spacy.copy_from_base_model.v1", |sec| {
        let tokenizer = opt_optional_path(&sec, "tokenizer")?;
        let vocab = opt_optional_path(&sec, "vocab")?;
        let cb = create_copy_from_base_model(tokenizer, vocab)?;
        Ok(Box::new(cb))
    })?;

    // -------------------------------------------------------------------------
    // @loggers (3 built-in entries: ConsoleLogger.v1, .v2, .v3)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "loggers", "spacy.ConsoleLogger.v1", |sec| {
        let progress_bar = opt_bool(&sec, "progress_bar", false)?;
        let opts = ConsoleLoggerOptions {
            progress_bar: if progress_bar {
                Some(String::from("eval"))
            } else {
                None
            },
            console_output: true,
            output_file: None,
        };
        Ok(Box::new(LoggerFactory::new(move || {
            Ok(Box::new(ConsoleLogger::with_options(opts.clone())?))
        })))
    })?;

    register_if_absent(hub, "loggers", "spacy.ConsoleLogger.v2", |sec| {
        let progress_bar = opt_bool(&sec, "progress_bar", false)?;
        let console_output = opt_bool(&sec, "console_output", true)?;
        let output_file = opt_optional_path(&sec, "output_file")?;
        let opts = ConsoleLoggerOptions {
            progress_bar: if progress_bar {
                Some(String::from("eval"))
            } else {
                None
            },
            console_output,
            output_file,
        };
        Ok(Box::new(LoggerFactory::new(move || {
            Ok(Box::new(ConsoleLogger::with_options(opts.clone())?))
        })))
    })?;

    register_if_absent(hub, "loggers", "spacy.ConsoleLogger.v3", |sec| {
        let progress_bar = opt_optional_string(&sec, "progress_bar")?;
        validate_progress_bar(progress_bar.as_deref())?;
        let console_output = opt_bool(&sec, "console_output", true)?;
        let output_file = opt_optional_path(&sec, "output_file")?;
        let opts = ConsoleLoggerOptions {
            progress_bar,
            console_output,
            output_file,
        };
        Ok(Box::new(LoggerFactory::new(move || {
            Ok(Box::new(ConsoleLogger::with_options(opts.clone())?))
        })))
    })?;

    // -------------------------------------------------------------------------
    // @architectures (2 built-in pretraining objectives)
    // -------------------------------------------------------------------------
    register_if_absent(hub, "architectures", "spacy.PretrainCharacters.v1", |sec| {
        let maxout_pieces = opt_usize(&sec, "maxout_pieces", 3)?;
        let hidden_size = opt_usize(&sec, "hidden_size", 300)?;
        let n_characters = opt_usize(&sec, "n_characters", 4)?;
        let validated = PretrainCharacters::new(maxout_pieces, hidden_size, n_characters)?;
        Ok(Box::new(PretrainObjectiveFactory::new(move || {
            Ok(Box::new(validated.clone()))
        })))
    })?;

    register_if_absent(hub, "architectures", "spacy.PretrainVectors.v1", |sec| {
        let maxout_pieces = opt_usize(&sec, "maxout_pieces", 3)?;
        let hidden_size = opt_usize(&sec, "hidden_size", 300)?;
        let loss_str = opt_string(&sec, "loss", "cosine")?;
        let loss = PretrainVectorLoss::parse(&loss_str)?;
        let validated = PretrainVectors::new(maxout_pieces, hidden_size, loss)?;
        Ok(Box::new(PretrainObjectiveFactory::new(move || {
            Ok(Box::new(validated.clone()))
        })))
    })?;

    Ok(())
}

fn parse_adam_config(sec: &ResolvedSection) -> Result<AdamConfig> {
    let learn_rate = opt_schedule_or_f64(sec, "learn_rate", DEFAULT_LEARN_RATE)?;
    let beta1 = opt_schedule_or_f64(sec, "beta1", DEFAULT_BETA1)?;
    let beta2 = opt_schedule_or_f64(sec, "beta2", DEFAULT_BETA2)?;
    let eps = opt_schedule_or_f64(sec, "eps", DEFAULT_EPS)?;
    let l2 = opt_schedule_or_f64(sec, "L2", DEFAULT_L2)?;
    let grad_clip = opt_schedule_or_f64(sec, "grad_clip", DEFAULT_GRAD_CLIP)?;
    let l2_is_weight_decay = opt_bool(sec, "L2_is_weight_decay", true)?;
    let use_averages = opt_bool(sec, "use_averages", true)?;
    Ok(AdamConfig {
        learn_rate,
        beta1,
        beta2,
        eps,
        l2,
        l2_is_weight_decay,
        grad_clip,
        use_averages,
    })
}

/// Construct a unified [`RegistryHub`] pre-populated with all `spacy-ml` namespaces
/// (`architectures`, `layers`, `misc`) plus all 8 Layer 7 training namespaces
/// (`readers`, `batchers`, `augmenters`, `scorers`, `schedules`, `optimizers`,
/// `callbacks`, `loggers`) and pretraining objectives (`DQ-185`, `DQ-204`, `DQ-210`, `DQ-211`).
pub fn builtin_training_registry_hub() -> Result<RegistryHub> {
    let mut hub = builtin_registry_hub()?;
    register_builtin_training_registries(&mut hub)?;
    Ok(hub)
}

#[cfg(test)]
mod tests {
    use spacy_infra::config::Config;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn registry_wrappers_are_send_and_sync() {
        assert_send_sync::<CorpusReaderFactory>();
        assert_send_sync::<ReadLabelsResult>();
        assert_send_sync::<BatcherFactory>();
        assert_send_sync::<AugmenterFactory>();
        assert_send_sync::<ScorerFn>();
        assert_send_sync::<ScheduleFactory>();
        assert_send_sync::<OptimizerFactory>();
    }

    #[test]
    fn builtin_training_registry_hub_registers_all_6_namespaces_and_resolves_v3_cfg() {
        let hub = builtin_training_registry_hub().unwrap();

        // Verify all expected registrations across all 6 namespaces.
        for name in [
            "spacy.Corpus.v1",
            "spacy.JsonlCorpus.v1",
            "spacy.PlainTextCorpus.v1",
            "spacy.read_labels.v1",
        ] {
            assert!(hub.contains("readers", name), "missing reader {name}");
        }
        for name in [
            "spacy.batch_by_words.v1",
            "spacy.batch_by_padded.v1",
            "spacy.batch_by_sequence.v1",
        ] {
            assert!(hub.contains("batchers", name), "missing batcher {name}");
        }
        for name in [
            "spacy.orth_variants.v1",
            "spacy.lower_case.v1",
            "spacy.combined_augmenter.v1",
        ] {
            assert!(hub.contains("augmenters", name), "missing augmenter {name}");
        }
        for name in [
            "spacy.tagger_scorer.v1",
            "spacy.ner_scorer.v1",
            "spacy.entity_ruler_scorer.v1",
            "spacy.senter_scorer.v1",
            "spacy.textcat_scorer.v1",
            "spacy.textcat_scorer.v2",
            "spacy.textcat_multilabel_scorer.v1",
            "spacy.textcat_multilabel_scorer.v2",
            "spacy.lemmatizer_scorer.v1",
            "spacy.span_finder_scorer.v1",
            "spacy.spancat_scorer.v1",
            "spacy.entity_linker_scorer.v1",
            "spacy.overlapping_labeled_spans_scorer.v1",
            "spacy.attribute_ruler_scorer.v1",
            "spacy.parser_scorer.v1",
            "spacy.morphologizer_scorer.v1",
        ] {
            assert!(hub.contains("scorers", name), "missing scorer {name}");
        }
        for name in [
            "constant.v1",
            "constant_then.v1",
            "decaying.v1",
            "compounding.v1",
            "slanted_triangular.v1",
            "warmup_linear.v1",
            "cyclic_triangular.v1",
            "plateau.v1",
        ] {
            assert!(hub.contains("schedules", name), "missing schedule {name}");
        }
        for name in ["Adam.v1", "SGD.v1", "RAdam.v1"] {
            assert!(hub.contains("optimizers", name), "missing optimizer {name}");
        }
        assert!(
            hub.contains("callbacks", "spacy.copy_from_base_model.v1"),
            "missing callback spacy.copy_from_base_model.v1"
        );
        for name in [
            "spacy.ConsoleLogger.v1",
            "spacy.ConsoleLogger.v2",
            "spacy.ConsoleLogger.v3",
        ] {
            assert!(hub.contains("loggers", name), "missing logger {name}");
        }
        for name in ["spacy.PretrainCharacters.v1", "spacy.PretrainVectors.v1"] {
            assert!(
                hub.contains("architectures", name),
                "missing pretrain objective {name}"
            );
        }

        // Resolve a realistic spaCy v3 config snippet bottom-up.
        let cfg = Config::from_str(
            r#"
[corpora]

[corpora.train]
@readers = "spacy.Corpus.v1"
path = "train.spacy"
gold_preproc = false
max_length = 500
limit = 0

[corpora.train.augmenter]
@augmenters = "spacy.lower_case.v1"
level = 0.1

[training]

[training.batcher]
@batchers = "spacy.batch_by_words.v1"
discard_oversize = false
tolerance = 0.2

[training.batcher.size]
@schedules = "compounding.v1"
start = 100
stop = 1000
compound = 1.001

[training.optimizer]
@optimizers = "Adam.v1"
beta1 = 0.9
beta2 = 0.999
L2_is_weight_decay = true
L2 = 0.01
grad_clip = 1.0
use_averages = true
eps = 0.00000001

[training.optimizer.learn_rate]
@schedules = "warmup_linear.v1"
warmup_steps = 250
total_steps = 20000
initial_rate = 0.001

[components]

[components.ner]

[components.ner.scorer]
@scorers = "spacy.ner_scorer.v1"
"#,
        )
        .unwrap();

        let resolved = cfg.resolve(&hub).unwrap();
        let _reader = resolved
            .get_object_as::<CorpusReaderFactory>("corpora.train")
            .unwrap();
        let _batcher = resolved
            .get_object_as::<BatcherFactory>("training.batcher")
            .unwrap();
        let opt_factory = resolved
            .get_object_as::<OptimizerFactory>("training.optimizer")
            .unwrap();
        let opt = opt_factory.build().unwrap();
        assert_eq!(opt.kind(), crate::optimizer::OptimizerKind::Adam);
        assert_eq!(opt.learn_rate(), 0.0); // warmup_linear starts at step=0 => factor=0.0
        let _scorer = resolved
            .get_object_as::<ScorerFn>("components.ner.scorer")
            .unwrap();
    }
}
