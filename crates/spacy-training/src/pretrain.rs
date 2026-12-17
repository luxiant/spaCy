//! Unsupervised `Tok2Vec` pretraining loop (`pretrain`, `pretrain_with_options`,
//! [`PretrainOptions`], [`PretrainSummary`]) with separated two-stage forward/backward execution,
//! deterministic BERT-style MLM masking, checkpointing (`model{epoch}.bin`, `model-last.bin`,
//! `log.jsonl`), and `resume_path` recovery.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;
use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{Config, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash64;
use spacy_infra::registry::RegistryHub;
use spacy_infra::serde::json_dumps;
use spacy_language::lang::LanguageRegistry;
use spacy_language::language::FromConfigOptions;
use spacy_language::pipeline::FactoryRegistry;
use spacy_ml::from_config_with_options;
use spacy_ml::pipeline::set_pipeline_ops;
use spacy_ml::thinc::model::{Model, ModelContext, ThincValue};
use spacy_ml::thinc::random::Rng;
use spacy_tensor::Ops;

use crate::components::{validate_dropout, validate_finite_loss};
use crate::diag;
use crate::initialize::{
    init_vocab_from_section, parse_config_seed, pipe_model_and_ops_mut, resolve_corpus_dot_name,
    resolve_tok2vec_target_location,
};
use crate::optimizer::Optimizer;
use crate::pretrain_objectives::{PretrainObjective, resolve_objective_from_section};
use crate::registry::{
    BatcherFactory, CorpusReaderFactory, OptimizerFactory, builtin_training_registry_hub,
};

// DD:DQ-212 — Implement pretrain / pretrain_with_options with strict [pretraining] validation, separated Tok2Vec + head two-stage loop, and PretrainSummary.
// DD:DQ-213 — Persist Model::to_bytes checkpoints (model{epoch}.bin, model{epoch}.temp.bin, model-last.bin, log.jsonl) with EMA averages and resume_path epoch parsing (E1020).

/// Default BERT-style token masking probability matching `spacy/ml/models/multi_task.py`.
pub const DEFAULT_MLM_MASK_PROB: f64 = 0.15;
const MASK_TOKEN: &str = "[MASK]";
const MAX_RANDOM_WORDS: usize = 10_000;

/// Options configuring [`pretrain_with_options`].
pub struct PretrainOptions<'a> {
    /// Optional path to a previously saved `model{epoch}.bin` checkpoint to resume from.
    pub resume_path: Option<PathBuf>,
    /// Optional explicit starting epoch override when `resume_path` is set.
    pub epoch_resume: Option<usize>,
    /// When `true`, skip writing the final `model-last.bin` checkpoint at the end of pretraining.
    pub skip_last: bool,
    /// BERT-style MLM token masking probability in `[0.0, 1.0]` (default `0.15`).
    pub mask_prob: f64,
    /// Optional [`Ops`] backend injected into every built-in neural component.
    pub ops: Option<Arc<dyn Ops>>,
    /// Dot-path config overrides applied before interpolation and assembly.
    pub config_overrides: BTreeMap<String, ConfigValue>,
    /// Optional custom [`LanguageRegistry`].
    pub language_registry: Option<&'a LanguageRegistry>,
    /// Optional custom [`FactoryRegistry`].
    pub factory_registry: Option<&'a FactoryRegistry>,
    /// Optional custom [`RegistryHub`] (defaults to [`builtin_training_registry_hub`]).
    pub registry_hub: Option<&'a RegistryHub>,
    /// Explicit local model search directories consulted when loading `[initialize] vectors`.
    pub search_paths: Vec<PathBuf>,
}

impl Default for PretrainOptions<'_> {
    fn default() -> Self {
        Self {
            resume_path: None,
            epoch_resume: None,
            skip_last: false,
            mask_prob: DEFAULT_MLM_MASK_PROB,
            ops: None,
            config_overrides: BTreeMap::new(),
            language_registry: None,
            factory_registry: None,
            registry_hub: None,
            search_paths: Vec::new(),
        }
    }
}

impl std::fmt::Debug for PretrainOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PretrainOptions")
            .field("resume_path", &self.resume_path)
            .field("epoch_resume", &self.epoch_resume)
            .field("skip_last", &self.skip_last)
            .field("mask_prob", &self.mask_prob)
            .field("has_ops", &self.ops.is_some())
            .field("config_overrides", &self.config_overrides)
            .field("has_registry_hub", &self.registry_hub.is_some())
            .field("search_paths", &self.search_paths)
            .finish()
    }
}

impl<'a> PretrainOptions<'a> {
    /// Construct default [`PretrainOptions`] (`mask_prob = 0.15`).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Structured summary returned by [`pretrain`] and [`pretrain_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct PretrainSummary {
    /// First epoch index executed (`0` on fresh run, or resumed epoch index).
    pub start_epoch: usize,
    /// Number of epochs executed during this invocation.
    pub epochs_completed: usize,
    /// Total minibatches processed during this invocation.
    pub total_batches: usize,
    /// Total tokens/words processed during this invocation.
    pub total_words: usize,
    /// Per-epoch summed loss values for each completed epoch.
    pub epoch_losses: Vec<f64>,
    /// Final epoch loss (`0.0` if no epochs ran).
    pub final_loss: f64,
    /// All checkpoint paths written during this run (`model{epoch}.bin` / `.temp.bin` / `model-last.bin`).
    pub saved_checkpoints: Vec<PathBuf>,
    /// Path to `model-last.bin` if saved (`None` when `skip_last == true`).
    pub last_checkpoint_path: Option<PathBuf>,
}

/// Parse the resume epoch (`epoch + 1`) from a checkpoint path matching `model<N>.bin`,
/// returning `E1020` if no epoch can be inferred (`spacy/training/pretrain.py::_resume_model`).
pub fn parse_resume_epoch(path: &Path) -> Result<usize> {
    let text = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_else(|| path.to_str().unwrap_or(""));

    let bytes = text.as_bytes();
    let prefix = b"model";
    let suffix = b".bin";
    if bytes.len() > prefix.len() + suffix.len() {
        for start in 0..=(bytes.len() - prefix.len() - suffix.len()) {
            if &bytes[start..start + prefix.len()] == prefix {
                let digits_start = start + prefix.len();
                let mut pos = digits_start;
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                if pos > digits_start
                    && pos + suffix.len() <= bytes.len()
                    && &bytes[pos..pos + suffix.len()] == suffix
                    && let Ok(digit_str) = std::str::from_utf8(&bytes[digits_start..pos])
                    && let Ok(epoch_num) = digit_str.parse::<usize>()
                {
                    return Ok(epoch_num + 1);
                }
            }
        }
    }

    Err(SpacyError::domain(
        "E1020",
        "No `epoch_resume` value specified and could not infer one from filename. Specify an epoch to resume from.",
    ))
}

struct RandomVocabSampler {
    words: Vec<String>,
    cdf: Vec<f64>,
}

fn next_unit_f64(rng: &mut Rng) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

impl RandomVocabSampler {
    fn from_vocab(vocab: &Vocab) -> Result<Self> {
        let lexemes = vocab.lexemes()?;
        let mut words = Vec::new();
        let mut weights = Vec::new();
        for lex in lexemes {
            let p = lex.prob();
            if p != 0.0 && p.is_finite() {
                let text = lex.orth_()?.to_string();
                if !text.is_empty() {
                    words.push(text);
                    weights.push(f64::from(p).exp());
                    if words.len() >= MAX_RANDOM_WORDS {
                        break;
                    }
                }
            }
        }
        let sum: f64 = weights.iter().sum();
        let mut cdf = Vec::with_capacity(weights.len());
        if sum > 0.0 && sum.is_finite() {
            let mut acc = 0.0_f64;
            for w in weights {
                acc += w / sum;
                cdf.push(acc);
            }
        }
        Ok(Self { words, cdf })
    }

    fn sample(&self, rng: &mut Rng) -> &str {
        if self.words.is_empty() || self.cdf.is_empty() {
            return MASK_TOKEN;
        }
        let u = next_unit_f64(rng);
        let idx = self
            .cdf
            .partition_point(|&c| c < u)
            .min(self.words.len() - 1);
        &self.words[idx]
    }
}

/// Apply deterministic BERT-style MLM masking to `docs`, returning `(masked_docs, is_masked_per_token)`.
fn apply_mlm_mask(
    vocab: &Arc<Vocab>,
    docs: &[Doc],
    sampler: &RandomVocabSampler,
    mask_prob: f64,
    rng: &mut Rng,
) -> Result<(Vec<Doc>, Vec<bool>)> {
    let total_tokens: usize = docs.iter().map(Doc::len).sum();
    if mask_prob <= 0.0 {
        return Ok((docs.to_vec(), vec![true; total_tokens]));
    }

    let mut is_masked = Vec::with_capacity(total_tokens);
    let mut masked_docs = Vec::with_capacity(docs.len());
    for doc in docs {
        let mut words = Vec::with_capacity(doc.len());
        let mut spaces = Vec::with_capacity(doc.len());
        for tok in doc.iter() {
            let masked = next_unit_f64(rng) < mask_prob;
            is_masked.push(masked);
            if masked {
                let roll = next_unit_f64(rng);
                let replacement = if roll < 0.8 {
                    MASK_TOKEN.to_string()
                } else if roll < 0.9 {
                    sampler.sample(rng).to_string()
                } else {
                    tok.text().to_string()
                };
                words.push(replacement);
            } else {
                words.push(tok.text().to_string());
            }
            spaces.push(!tok.whitespace_().is_empty());
        }
        masked_docs.push(Doc::from_words(Arc::clone(vocab), &words, Some(&spaces))?);
    }
    Ok((masked_docs, is_masked))
}

#[derive(Serialize)]
struct PretrainLogRecord {
    nr_word: usize,
    loss: f64,
    epoch_loss: f64,
    epoch: usize,
}

#[derive(Debug, Clone, Copy)]
enum CheckpointKind {
    Epoch,
    Temp,
    Last,
}

#[derive(Debug, Clone, Copy)]
struct CheckpointMeta {
    epoch: usize,
    kind: CheckpointKind,
    nr_word: usize,
    total_loss: f64,
    epoch_loss: f64,
}

fn save_pretrain_checkpoint(
    output_dir: &Path,
    meta: CheckpointMeta,
    tok2vec: &mut Model,
    optimizer: &Optimizer,
    ops: &dyn Ops,
) -> Result<PathBuf> {
    fs::create_dir_all(output_dir)?;
    let save_path = match meta.kind {
        CheckpointKind::Last => output_dir.join("model-last.bin"),
        CheckpointKind::Temp => output_dir.join(format!("model{}.temp.bin", meta.epoch)),
        CheckpointKind::Epoch => output_dir.join(format!("model{}.bin", meta.epoch)),
    };

    let bytes = optimizer.with_averages_named("tok2vec", tok2vec, ops, |m| m.to_bytes())?;
    fs::write(&save_path, bytes)?;

    let log_record = PretrainLogRecord {
        nr_word: meta.nr_word,
        loss: meta.total_loss,
        epoch_loss: meta.epoch_loss,
        epoch: meta.epoch,
    };
    let line = json_dumps(&log_record)?;
    let mut log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(output_dir.join("log.jsonl"))?;
    writeln!(log_file, "{line}")?;
    log_file.flush()?;
    Ok(save_path)
}

struct ParsedPretrainConfig {
    seed: u64,
    component: String,
    layer: String,
    max_epochs: usize,
    dropout: f32,
    n_save_every: Option<usize>,
    n_save_epoch: Option<usize>,
    corpus: CorpusReaderFactory,
    batcher: BatcherFactory,
    optimizer: Optimizer,
    objective: Box<dyn PretrainObjective>,
}

fn parse_pretrain_config(interpolated: &Config, hub: &RegistryHub) -> Result<ParsedPretrainConfig> {
    let p_sec = interpolated.get_section("pretraining").map_err(|_| {
        SpacyError::Config(String::from(
            "cannot run pretrain: missing [pretraining] section in config",
        ))
    })?;

    let seed = parse_config_seed(interpolated)?;

    let component = match p_sec.get("component") {
        Some(ConfigValue::String(s)) if !s.is_empty() => s.clone(),
        other => {
            return Err(SpacyError::Config(format!(
                "[pretraining] component must be a non-empty string, got {other:?}"
            )));
        }
    };

    let layer = match p_sec.get("layer") {
        None | Some(ConfigValue::Null) => String::new(),
        Some(ConfigValue::String(s)) => s.clone(),
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[pretraining] layer must be a string, got {other:?}"
            )));
        }
    };

    let max_epochs = match p_sec.get("max_epochs") {
        Some(ConfigValue::Int(i)) if *i >= 1 => *i as usize,
        other => {
            return Err(SpacyError::Config(format!(
                "[pretraining] max_epochs must be an integer >= 1, got {other:?}"
            )));
        }
    };

    let dropout = match p_sec.get("dropout") {
        None | Some(ConfigValue::Null) => 0.2_f32,
        Some(ConfigValue::Float(f)) => *f as f32,
        Some(ConfigValue::Int(i)) => *i as f32,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[pretraining] dropout must be a float, got {other:?}"
            )));
        }
    };
    validate_dropout(dropout)?;

    let n_save_every = match p_sec.get("n_save_every") {
        None | Some(ConfigValue::Null) => None,
        Some(ConfigValue::Int(i)) if *i >= 1 => Some(*i as usize),
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[pretraining] n_save_every must be null or integer >= 1, got {other:?}"
            )));
        }
    };

    let n_save_epoch = match p_sec.get("n_save_epoch") {
        None | Some(ConfigValue::Null) => None,
        Some(ConfigValue::Int(i)) if *i >= 1 => Some(*i as usize),
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[pretraining] n_save_epoch must be null or integer >= 1, got {other:?}"
            )));
        }
    };

    let corpus_dot = match p_sec.get("corpus") {
        Some(ConfigValue::String(s)) if !s.is_empty() => s.as_str(),
        other => {
            return Err(SpacyError::domain(
                "E897",
                format!(
                    "Field 'pretraining.corpus' should be a dot-notation string referring to the relevant section in the config, but found {other:?}."
                ),
            ));
        }
    };
    let corpus = resolve_corpus_dot_name(interpolated, corpus_dot, hub)?;

    let batcher = match p_sec.get("batcher") {
        Some(ConfigValue::Section(b_sec)) if b_sec.contains_key("@batchers") => {
            let mut single = Config::new();
            single
                .root_mut()
                .insert("batcher", ConfigValue::Section(b_sec.clone()));
            let resolved = single.resolve(hub)?;
            resolved.get_object_as::<BatcherFactory>("batcher")?.clone()
        }
        other => {
            return Err(SpacyError::Config(format!(
                "expected [pretraining.batcher] section with '@batchers', got {other:?}"
            )));
        }
    };

    let optimizer = match p_sec.get("optimizer") {
        Some(ConfigValue::Section(opt_sec)) if opt_sec.contains_key("@optimizers") => {
            let mut single = Config::new();
            single
                .root_mut()
                .insert("optimizer", ConfigValue::Section(opt_sec.clone()));
            let resolved = single.resolve(hub)?;
            let factory = resolved.get_object_as::<OptimizerFactory>("optimizer")?;
            factory.build()?
        }
        other => {
            return Err(SpacyError::Config(format!(
                "expected [pretraining.optimizer] section with '@optimizers', got {other:?}"
            )));
        }
    };

    let objective = match p_sec.get("objective") {
        Some(ConfigValue::Section(obj_sec)) => resolve_objective_from_section(obj_sec, hub)?,
        other => {
            return Err(SpacyError::Config(format!(
                "expected [pretraining.objective] section with '@architectures', got {other:?}"
            )));
        }
    };

    Ok(ParsedPretrainConfig {
        seed,
        component,
        layer,
        max_epochs,
        dropout,
        n_save_every,
        n_save_epoch,
        corpus,
        batcher,
        optimizer,
        objective,
    })
}

fn derive_pretrain_batch_seed(base_seed: u64, epoch: usize, batch_idx: usize) -> u64 {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(&base_seed.to_le_bytes());
    buf[8..16].copy_from_slice(&(epoch as u64).to_le_bytes());
    buf[16..24].copy_from_slice(&(batch_idx as u64).to_le_bytes());
    hash64(&buf, 0x9e37_79b9_7f4a_7c15)
}

/// Pretrains a `Tok2Vec` encoder from `config`, writing intermediate and final
/// weights into `output_dir` using default [`PretrainOptions`].
///
/// Corresponds to Python `spacy.training.pretrain.pretrain(config, output_dir)`.
///
/// # Errors
///
/// Returns configuration, corpus-reading, objective, or filesystem errors.
///
/// # Examples
///
/// ```rust,no_run
/// use std::path::Path;
/// use spacy_infra::config::Config;
/// use spacy_training::pretrain;
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let cfg = Config::from_file("config.cfg")?;
/// let summary = pretrain(&cfg, Path::new("pretrain_out"))?;
/// assert!(summary.epochs_completed > 0);
/// # Ok(())
/// # }
/// ```
pub fn pretrain(config: &Config, output_dir: &Path) -> Result<PretrainSummary> {
    pretrain_with_options(config, output_dir, PretrainOptions::default())
}

/// Pretrain a `Tok2Vec` encoder from `config` with explicit [`PretrainOptions`].
#[allow(clippy::too_many_lines)]
pub fn pretrain_with_options(
    config: &Config,
    output_dir: &Path,
    options: PretrainOptions<'_>,
) -> Result<PretrainSummary> {
    if !options.mask_prob.is_finite() || !(0.0..=1.0).contains(&options.mask_prob) {
        return Err(SpacyError::InvalidInput(format!(
            "pretrain mask_prob must be finite and in [0.0, 1.0], got {}",
            options.mask_prob
        )));
    }

    let mut working_cfg = config.clone();
    if !options.config_overrides.is_empty() {
        working_cfg.apply_overrides(&options.config_overrides)?;
    }
    // Ignore [initialize] init_tok2vec during pretraining because we are producing it now.
    if let Some(ConfigValue::Section(init_sec)) = working_cfg.root_mut().get_mut("initialize") {
        init_sec.insert("init_tok2vec", ConfigValue::Null);
    }
    let interpolated = working_cfg.interpolate()?;

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(builtin_training_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(h), _) => *h,
        (None, Some(h)) => h,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_training::pretrain::pretrain_with_options",
            )));
        }
    };

    let mut cfg = parse_pretrain_config(&interpolated, effective_hub)?;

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
        set_pipeline_ops(&mut nlp, Arc::clone(custom_ops));
    }

    // Initialize vocab (vectors / vocab_data / lookups) if [initialize] is present so
    // PretrainVectors can load static vectors matching upstream pretrain.py.
    if let Ok(init_sec) = interpolated.get_section("initialize") {
        init_vocab_from_section(
            &mut nlp,
            init_sec,
            effective_hub,
            options.language_registry,
            options.factory_registry,
            &options.search_paths,
        )?;
    }

    let (target_comp, target_layer) =
        resolve_tok2vec_target_location(&nlp, &cfg.component, &cfg.layer)?;

    // Extract owned copy of the target Tok2Vec model and its Ops backend for the separated 2-stage loop.
    let (mut tok2vec, ops): (Model, Arc<dyn Ops>) = {
        let pipe = nlp.get_pipe_mut(&target_comp)?;
        let (pipe_model, pipe_ops) = pipe_model_and_ops_mut(pipe).ok_or_else(|| {
            SpacyError::Config(format!(
                "pretraining target component '{target_comp}' does not own a neural model"
            ))
        })?;
        let target_model = if target_layer.is_empty() {
            pipe_model.clone()
        } else {
            pipe_model.get_ref(&target_layer)?.clone()
        };
        (target_model, pipe_ops)
    };

    // Initialize Tok2Vec with a sample doc to infer dimensions (E874 on failure).
    let sample_doc = nlp.make_doc("Give it a doc to infer shapes")?;
    let init_ctx = ModelContext::new(ops.as_ref(), std::slice::from_ref(&sample_doc), false)
        .with_seed(cfg.seed);
    let mut init_rng = Rng::seed_from_u64(cfg.seed);
    if let Err(err) =
        tok2vec.initialize(Some(&ThincValue::DocsInput), None, &init_ctx, &mut init_rng)
    {
        return Err(SpacyError::domain(
            "E874",
            format!(
                "Could not initialize the tok2vec model from component '{}' and layer '{}': {err}",
                cfg.component, cfg.layer
            ),
        ));
    }

    let tok2vec_width = tok2vec.maybe_get_dim("nO").ok_or_else(|| {
        SpacyError::domain(
            "E874",
            format!(
                "Could not initialize the tok2vec model from component '{}' and layer '{}': missing output dimension 'nO'.",
                cfg.component, cfg.layer
            ),
        )
    })?;

    // Build and initialize standalone pretraining prediction head (never merged into tok2vec tree).
    let mut head = cfg.objective.build_head(nlp.vocab(), tok2vec_width)?;
    let sample_vecs = tok2vec.predict(ThincValue::DocsInput, &init_ctx)?;
    let mut head_rng = Rng::seed_from_u64(cfg.seed ^ 0x517c_c1b7_2722_0a95);
    head.initialize(Some(&sample_vecs), None, &init_ctx, &mut head_rng)?;

    tok2vec.set_dropout_rate(f64::from(cfg.dropout));
    head.set_dropout_rate(f64::from(cfg.dropout));

    // Resume from checkpoint if resume_path is provided.
    let start_epoch = if let Some(ref resume_path) = options.resume_path {
        if !resume_path.is_file() {
            return Err(SpacyError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("resume_path '{}' does not exist", resume_path.display()),
            )));
        }
        let bytes = fs::read(resume_path)?;
        tok2vec.from_bytes(&bytes)?;
        match options.epoch_resume {
            Some(e) => e,
            None => parse_resume_epoch(resume_path)?,
        }
    } else {
        0
    };

    let sampler = RandomVocabSampler::from_vocab(nlp.vocab())?;
    let mut total_loss = 0.0_f64;
    let mut total_batches = 0usize;
    let mut total_words = 0usize;
    let mut epoch_losses: Vec<f64> = Vec::new();
    let mut saved_checkpoints: Vec<PathBuf> = Vec::new();

    for epoch in start_epoch..cfg.max_epochs {
        let examples = cfg.corpus.read(&nlp)?;
        let batches = cfg.batcher.batch(examples)?;
        if batches.is_empty() && total_batches == 0 {
            return Err(SpacyError::domain(
                "E986",
                "Could not create any pretraining batches: corpus yielded 0 batches.",
            ));
        }

        let mut epoch_loss = 0.0_f64;
        for (batch_id, batch) in batches.into_iter().enumerate() {
            let docs: Vec<Doc> = batch.into_iter().map(|eg| eg.reference).collect();
            let batch_words: usize = docs.iter().map(Doc::len).sum();
            if batch_words == 0 {
                continue;
            }

            let batch_seed = derive_pretrain_batch_seed(cfg.seed, epoch, batch_id);
            let mut mask_rng = Rng::seed_from_u64(batch_seed ^ 0xa076_1d64_78bd_642f);
            let (masked_docs, is_masked) = apply_mlm_mask(
                nlp.vocab(),
                &docs,
                &sampler,
                options.mask_prob,
                &mut mask_rng,
            )?;

            // Stage 1: Tok2Vec forward over masked docs.
            let t2v_ctx = ModelContext::new(ops.as_ref(), &masked_docs, true).with_seed(batch_seed);
            let (tokvecs, bp_tok2vec) = tok2vec.begin_update(ThincValue::DocsInput, &t2v_ctx)?;

            // Stage 2: Standalone head forward over Tok2Vec outputs.
            let head_ctx = ModelContext::new(ops.as_ref(), &masked_docs, true)
                .with_seed(batch_seed.wrapping_add(1));
            let (pred_val, bp_head) = head.begin_update(tokvecs, &head_ctx)?;
            let pred = pred_val.into_floats2d()?;

            // Stage 3: Objective loss against original unmasked docs.
            let (loss, mut d_pred) = cfg.objective.get_loss(nlp.vocab(), &docs, &pred)?;
            let loss = validate_finite_loss(loss, cfg.objective.name())?;

            // Zero gradients for unmasked tokens when MLM masking is active (multi_task.py:184).
            if options.mask_prob > 0.0 {
                let ncols = d_pred.ncols();
                let d_slice = d_pred.as_mut_slice()?;
                for (r, &masked) in is_masked.iter().enumerate() {
                    if !masked {
                        let start = r * ncols;
                        d_slice[start..start + ncols].fill(0.0_f32);
                    }
                }
            }

            // Stage 4: Separated backprop through head -> Tok2Vec -> Optimizer.
            let d_tokvecs = bp_head.apply(ThincValue::Floats2d(d_pred), &mut head, ops.as_ref())?;
            let _d_input = bp_tok2vec.apply(d_tokvecs, &mut tok2vec, ops.as_ref())?;

            cfg.optimizer
                .update_model_named("tok2vec", &mut tok2vec, ops.as_ref())?;
            cfg.optimizer
                .update_model_named("pretrain_head", &mut head, ops.as_ref())?;
            cfg.optimizer.step_schedules();

            total_loss += loss;
            epoch_loss += loss;
            total_batches += 1;
            total_words += batch_words;

            if let Some(save_every) = cfg.n_save_every
                && batch_id.is_multiple_of(save_every)
            {
                let saved = save_pretrain_checkpoint(
                    output_dir,
                    CheckpointMeta {
                        epoch,
                        kind: CheckpointKind::Temp,
                        nr_word: total_words,
                        total_loss,
                        epoch_loss,
                    },
                    &mut tok2vec,
                    &cfg.optimizer,
                    ops.as_ref(),
                )?;
                saved_checkpoints.push(saved);
            }
        }

        epoch_losses.push(epoch_loss);
        diag::emit_debug(
            "pretrain.epoch",
            &format!(
                "epoch={epoch} words={total_words} epoch_loss={epoch_loss:.4} total_loss={total_loss:.4}"
            ),
        );

        let should_save = match cfg.n_save_epoch {
            Some(every) => epoch.is_multiple_of(every) || epoch + 1 == cfg.max_epochs,
            None => true,
        };
        if should_save {
            let saved = save_pretrain_checkpoint(
                output_dir,
                CheckpointMeta {
                    epoch,
                    kind: CheckpointKind::Epoch,
                    nr_word: total_words,
                    total_loss,
                    epoch_loss,
                },
                &mut tok2vec,
                &cfg.optimizer,
                ops.as_ref(),
            )?;
            saved_checkpoints.push(saved);
        }
    }

    let last_checkpoint_path = if !options.skip_last {
        let last_epoch_loss = epoch_losses.last().copied().unwrap_or(0.0);
        let saved = save_pretrain_checkpoint(
            output_dir,
            CheckpointMeta {
                epoch: cfg.max_epochs,
                kind: CheckpointKind::Last,
                nr_word: total_words,
                total_loss,
                epoch_loss: last_epoch_loss,
            },
            &mut tok2vec,
            &cfg.optimizer,
            ops.as_ref(),
        )?;
        saved_checkpoints.push(saved.clone());
        Some(saved)
    } else {
        None
    };

    let final_loss = epoch_losses.last().copied().unwrap_or(0.0);
    Ok(PretrainSummary {
        start_epoch,
        epochs_completed: epoch_losses.len(),
        total_batches,
        total_words,
        epoch_losses,
        final_loss,
        saved_checkpoints,
        last_checkpoint_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn pretrain_summary_is_send_sync_and_parse_resume_epoch_works() {
        assert_send_sync::<PretrainSummary>();

        assert_eq!(parse_resume_epoch(Path::new("/tmp/model0.bin")).unwrap(), 1);
        assert_eq!(parse_resume_epoch(Path::new("model42.bin")).unwrap(), 43);
        assert_eq!(
            parse_resume_epoch(Path::new("model-last.bin"))
                .unwrap_err()
                .code(),
            Some("E1020")
        );
        assert_eq!(
            parse_resume_epoch(Path::new("weights.bin"))
                .unwrap_err()
                .code(),
            Some("E1020")
        );
    }
}
