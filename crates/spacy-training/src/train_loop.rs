//! End-to-end supervised training loop (`train`, `train_with_options`, `train_from_config`),
//! [`TrainOptions`], [`TrainSummary`], and error-safe multi-component EMA scope
//! [`with_pipeline_averages`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use spacy_core::tokens::underscore::ExtValue;
use spacy_infra::config::{Config, ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash64;
use spacy_infra::registry::RegistryHub;
use spacy_language::language::{Language, LanguageCallback};
use spacy_ml::pipeline::set_pipeline_ops_with;
use spacy_ml::thinc::random::Rng;
use spacy_tensor::{Floats1d, Floats2d, NdArray, Ops};

use crate::callbacks::{
    BeforeUpdateCallback, resolve_optional_before_update_callback, resolve_optional_callback,
};
use crate::components::validate_dropout;
use crate::diag;
use crate::dispatch::finish_update_pipe_dispatched;
use crate::example::Example;
use crate::initialize::{
    InitNlpOptions, init_nlp_with_options, parse_config_seed, pipe_model_and_ops_mut_with,
    resolve_corpus_dot_name,
};
use crate::loggers::{TrainingLogger, TrainingStepInfo, resolve_logger_from_section};
use crate::optimizer::{Optimizer, compute_node_key};
use crate::registry::{
    BatcherFactory, CorpusReaderFactory, OptimizerFactory, ScheduleFactory,
    builtin_training_registry_hub,
};
use crate::schedule::FloatSchedule;
use crate::scorer::{ScoreMap, ScoreValue, weighted_score_total};
use crate::traits::{
    EvaluateOptions, LanguageTrainingExt, TrainingDispatchRegistry, UpdateOptions,
};

// DD:DQ-205 — Implement train, train_with_options, train_from_config, TrainSummary, and strict [training] config validation.
// DD:DQ-206 — Implement deterministic epoch shuffling, subdivide_batch gradient accumulation, frozen/annotating protection, and error-safe disabled-pipes restoration.
// DD:DQ-207 — Implement multi-component with_pipeline_averages EMA scope, patience/max_steps/max_epochs termination, and model-best/model-last checkpointing.

/// Output subdirectory name for the best-scoring checkpoint (`spacy/training/loop.py`).
pub const DIR_MODEL_BEST: &str = "model-best";
/// Output subdirectory name for the most recent checkpoint (`spacy/training/loop.py`).
pub const DIR_MODEL_LAST: &str = "model-last";

/// Explicit dependency injection options for [`train_with_options`].
#[derive(Default)]
pub struct TrainOptions<'a> {
    /// Optional [`Ops`] backend injected into every built-in neural component before training.
    pub ops: Option<Arc<dyn Ops>>,
    /// Optional custom [`RegistryHub`] (defaults to [`builtin_training_registry_hub`]).
    pub registry_hub: Option<&'a RegistryHub>,
    /// Optional explicit [`TrainingDispatchRegistry`] for custom trainable components.
    pub dispatch_registry: Option<&'a TrainingDispatchRegistry>,
    /// Optional caller-supplied [`TrainingLogger`] overriding `[training.logger]`.
    pub logger: Option<Box<dyn TrainingLogger>>,
    /// Optional caller-supplied [`BeforeUpdateCallback`] overriding `[training] before_update`.
    pub before_update: Option<BeforeUpdateCallback>,
    /// Optional caller-supplied [`LanguageCallback`] overriding `[training] before_to_disk`.
    pub before_to_disk: Option<LanguageCallback>,
}

impl std::fmt::Debug for TrainOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrainOptions")
            .field("has_ops", &self.ops.is_some())
            .field("has_registry_hub", &self.registry_hub.is_some())
            .field("has_dispatch_registry", &self.dispatch_registry.is_some())
            .field("has_logger", &self.logger.is_some())
            .field("has_before_update", &self.before_update.is_some())
            .field("has_before_to_disk", &self.before_to_disk.is_some())
            .finish()
    }
}

impl<'a> TrainOptions<'a> {
    /// Construct empty default [`TrainOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Structured summary returned by [`train`], [`train_with_options`], and [`train_from_config`].
#[derive(Debug, Clone, PartialEq)]
pub struct TrainSummary {
    /// Number of full or partial epochs iterated before termination.
    pub epochs_completed: usize,
    /// Total optimization steps executed (`step = 0..steps_completed`).
    pub steps_completed: usize,
    /// Best weighted evaluation score observed across checkpoints, if any.
    pub best_score: Option<f64>,
    /// Earliest step index achieving `best_score`, if any.
    pub best_step: Option<usize>,
    /// Weighted score from the most recent evaluation step, if any.
    pub final_score: Option<f64>,
    /// `true` if training stopped early due to `patience` exhaustion.
    pub stopped_early: bool,
    /// Path to `model-best` when `output_path` was `Some` and a checkpoint was saved.
    pub best_model_path: Option<PathBuf>,
    /// Path to `model-last` when `output_path` was `Some` and a checkpoint was saved.
    pub last_model_path: Option<PathBuf>,
    /// Per-evaluation structured [`TrainingStepInfo`] history in chronological order.
    pub history: Vec<TrainingStepInfo>,
}

/// Temporarily swap recorded EMA averages from `optimizer` into all built-in neural components
/// listed in `component_names`, execute `f(nlp)`, and unconditionally restore every original
/// training weight even if `f` or an intermediate conversion returns `Err`.
pub fn with_pipeline_averages<R>(
    nlp: &mut Language,
    optimizer: &Optimizer,
    component_names: &[String],
    f: impl FnOnce(&mut Language) -> Result<R>,
) -> Result<R> {
    with_pipeline_averages_with_dispatch(nlp, optimizer, component_names, None, f)
}

/// Temporarily swap recorded EMA averages from `optimizer` into all built-in and
/// `dispatch`-registered neural components listed in `component_names`, execute `f(nlp)`, and
/// unconditionally restore every original training weight.
pub fn with_pipeline_averages_with_dispatch<R>(
    nlp: &mut Language,
    optimizer: &Optimizer,
    component_names: &[String],
    dispatch: Option<&TrainingDispatchRegistry>,
    f: impl FnOnce(&mut Language) -> Result<R>,
) -> Result<R> {
    // DD:DQ-263 — Support external dispatched TrainablePipe components in EMA with_pipeline_averages_with_dispatch.
    if !optimizer.use_averages() || !optimizer.has_averages() {
        return f(nlp);
    }

    let mut backups: Vec<(String, Vec<usize>, String, NdArray)> = Vec::new();

    for comp_name in component_names {
        let pipe = match nlp.get_pipe_mut(comp_name) {
            Ok(p) => p,
            Err(err) => {
                restore_pipeline_backups(nlp, backups, dispatch);
                return Err(err);
            }
        };
        let Some((model, ops)) = pipe_model_and_ops_mut_with(pipe, dispatch) else {
            continue;
        };
        let paths = model.bfs_paths();
        for path in paths {
            let node_hash = compute_node_key(comp_name, &path);
            let Some(node) = model.node_at_path_mut(&path) else {
                continue;
            };
            let param_names: Vec<String> = node.params.keys().cloned().collect();
            for param_name in param_names {
                let key = (node_hash, param_name.clone());
                let Some(avg_slice) = optimizer.average_for(&key) else {
                    continue;
                };
                let Some(Some(cur_arr)) = node.params.get_mut(&param_name) else {
                    continue;
                };
                let was_device = !cur_arr.is_host();
                let shape = cur_arr.shape().to_vec();
                let swapped =
                    match host_vec_to_ndarray(avg_slice.to_vec(), &shape, was_device, ops.as_ref())
                    {
                        Ok(arr) => arr,
                        Err(err) => {
                            restore_pipeline_backups(nlp, backups, dispatch);
                            return Err(err);
                        }
                    };
                let original = std::mem::replace(cur_arr, swapped);
                backups.push((comp_name.clone(), path.clone(), param_name, original));
            }
        }
    }

    let result = f(nlp);
    restore_pipeline_backups(nlp, backups, dispatch);
    result
}

fn restore_pipeline_backups(
    nlp: &mut Language,
    backups: Vec<(String, Vec<usize>, String, NdArray)>,
    dispatch: Option<&TrainingDispatchRegistry>,
) {
    for (comp_name, path, param_name, original) in backups {
        if let Ok(pipe) = nlp.get_pipe_mut(&comp_name)
            && let Some((model, _)) = pipe_model_and_ops_mut_with(pipe, dispatch)
            && let Some(node) = model.node_at_path_mut(&path)
        {
            node.params.insert(param_name, Some(original));
        }
    }
}

fn host_vec_to_ndarray(
    data: Vec<f32>,
    shape: &[usize],
    to_device: bool,
    ops: &dyn Ops,
) -> Result<NdArray> {
    if !to_device {
        return NdArray::from_f32(shape.to_vec(), data);
    }
    match shape.len() {
        1 => {
            let h = Floats1d::from_vec(data);
            let dev = ops.to_device_f32_1d(&h)?;
            Ok(dev.into())
        }
        2 => {
            let h = Floats2d::from_vec(shape[0], shape[1], data)?;
            let dev = ops.to_device_f32(&h)?;
            Ok(dev.into())
        }
        rank => Err(SpacyError::Tensor(format!(
            "cannot transfer rank-{rank} parameter back to device with current Ops"
        ))),
    }
}

/// Sort `batch` by ascending predicted doc length and partition into `accumulate_gradient`
/// subbatches (plus any remainder chunk) matching `spacy/training/loop.py::subdivide_batch`.
pub(crate) fn subdivide_batch(
    mut batch: Vec<Example>,
    accumulate_gradient: usize,
) -> Vec<Vec<Example>> {
    if batch.is_empty() {
        return Vec::new();
    }
    if accumulate_gradient <= 1 {
        return vec![batch];
    }
    batch.sort_by_key(|eg| eg.predicted.len());
    let sub_len = batch.len() / accumulate_gradient;
    let mut iter = batch.into_iter();
    let mut subbatches = Vec::with_capacity(accumulate_gradient + 1);
    for _ in 0..accumulate_gradient {
        if sub_len > 0 {
            let chunk: Vec<Example> = iter.by_ref().take(sub_len).collect();
            if !chunk.is_empty() {
                subbatches.push(chunk);
            }
        }
    }
    let remainder: Vec<Example> = iter.collect();
    if !remainder.is_empty() {
        subbatches.push(remainder);
    }
    subbatches
}

fn fisher_yates_shuffle<T>(items: &mut [T], rng: &mut Rng) {
    if items.len() <= 1 {
        return;
    }
    for i in (1..items.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        items.swap(i, j);
    }
}

fn clean_output_dir(output_path: Option<&Path>) -> Result<()> {
    let Some(dir) = output_path else {
        return Ok(());
    };
    if !dir.exists() {
        return Ok(());
    }
    for sub in [dir.join(DIR_MODEL_BEST), dir.join(DIR_MODEL_LAST)] {
        if sub.exists() {
            fs::remove_dir_all(&sub).map_err(|err| {
                SpacyError::domain(
                    "E901",
                    format!(
                        "Failed to remove existing output directory '{}': {err}",
                        dir.display()
                    ),
                )
            })?;
        }
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

fn restore_disabled_pipes(nlp: &mut Language, target_disabled: &BTreeSet<String>) -> Result<()> {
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

fn update_meta_performance(
    nlp: &mut Language,
    score_weights: &BTreeMap<String, Option<f64>>,
    other_scores: &ScoreMap,
    losses: &BTreeMap<String, f64>,
) {
    let mut perf: BTreeMap<String, ExtValue> = BTreeMap::new();
    for (metric, weight_opt) in score_weights {
        if weight_opt.is_some() {
            let val = other_scores
                .get(metric)
                .and_then(ScoreValue::as_f64)
                .unwrap_or(0.0);
            perf.insert(metric.clone(), ExtValue::Float(val));
        }
    }
    let active: Vec<String> = nlp.pipe_names().into_iter().map(str::to_string).collect();
    for pipe_name in active {
        if let Some(&loss) = losses.get(&pipe_name) {
            perf.insert(format!("{pipe_name}_loss"), ExtValue::Float(loss));
        }
    }
    nlp.meta_mut()
        .extra
        .insert(String::from("performance"), ExtValue::Map(perf));
}

struct ParsedTrainingConfig {
    seed: u64,
    dropout: FloatSchedule,
    accumulate_gradient: usize,
    patience: usize,
    max_epochs: i64,
    max_steps: usize,
    eval_frequency: usize,
    frozen_components: Vec<String>,
    annotating_components: Vec<String>,
    score_weights: BTreeMap<String, Option<f64>>,
    train_corpus: CorpusReaderFactory,
    dev_corpus: CorpusReaderFactory,
    optimizer: Optimizer,
    batcher: BatcherFactory,
    logger: Box<dyn TrainingLogger>,
    before_to_disk: Option<LanguageCallback>,
    before_update: Option<BeforeUpdateCallback>,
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

fn parse_dropout_schedule(val: Option<&ConfigValue>, hub: &RegistryHub) -> Result<FloatSchedule> {
    match val {
        None | Some(ConfigValue::Null) => FloatSchedule::constant(0.1),
        Some(ConfigValue::Float(f)) => {
            validate_dropout(*f as f32)?;
            FloatSchedule::constant(*f)
        }
        Some(ConfigValue::Int(i)) => {
            validate_dropout(*i as f32)?;
            FloatSchedule::constant(*i as f64)
        }
        Some(ConfigValue::Section(sec)) if sec.contains_key("@schedules") => {
            let mut single = Config::new();
            single
                .root_mut()
                .insert("dropout", ConfigValue::Section(sec.clone()));
            let resolved = single.resolve(hub)?;
            let sf = resolved.get_object_as::<ScheduleFactory>("dropout")?;
            let sched = sf.build();
            validate_dropout(sched.peek() as f32)?;
            Ok(sched)
        }
        Some(other) => Err(SpacyError::Config(format!(
            "expected float or @schedules section for [training] dropout, got {other:?}"
        ))),
    }
}

fn parse_score_weights(sec: &ConfigSection) -> Result<BTreeMap<String, Option<f64>>> {
    let mut out = BTreeMap::new();
    match sec.get("score_weights") {
        None | Some(ConfigValue::Null) => Ok(out),
        Some(ConfigValue::Section(w_sec)) => {
            for (k, v) in w_sec.entries() {
                match v {
                    ConfigValue::Null => {
                        out.insert(k.clone(), None);
                    }
                    ConfigValue::Float(f) if f.is_finite() => {
                        out.insert(k.clone(), Some(*f));
                    }
                    ConfigValue::Int(i) => {
                        out.insert(k.clone(), Some(*i as f64));
                    }
                    other => {
                        return Err(SpacyError::Config(format!(
                            "expected finite number or null for [training.score_weights] '{k}', got {other:?}"
                        )));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(SpacyError::Config(format!(
            "expected section for [training] score_weights, got {other:?}"
        ))),
    }
}

#[allow(clippy::too_many_lines)]
fn parse_training_config(
    nlp: &Language,
    hub: &RegistryHub,
    logger_override: Option<Box<dyn TrainingLogger>>,
    before_update_override: Option<BeforeUpdateCallback>,
    before_to_disk_override: Option<LanguageCallback>,
) -> Result<ParsedTrainingConfig> {
    let interpolated = nlp.config().interpolate()?;
    let t_sec = interpolated.get_section("training").map_err(|_| {
        SpacyError::Config(String::from(
            "cannot run train: missing [training] section in nlp.config()",
        ))
    })?;

    let seed = parse_config_seed(&interpolated)?;

    // [training] gpu_allocator: warn and ignore non-empty string values; reject wrong types.
    match t_sec.get("gpu_allocator") {
        None | Some(ConfigValue::Null) => {}
        Some(ConfigValue::String(s)) if s.is_empty() => {}
        Some(ConfigValue::String(allocator)) => {
            diag::emit_warning(
                "W125",
                &format!(
                    "[training] gpu_allocator = '{allocator}' is ignored in pure Rust training; configure Ops via TrainOptions::ops instead."
                ),
            );
        }
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "expected string or null for [training] gpu_allocator, got {other:?}"
            )));
        }
    }

    let dropout = parse_dropout_schedule(t_sec.get("dropout"), hub)?;

    let accumulate_gradient = match t_sec.get("accumulate_gradient") {
        None | Some(ConfigValue::Null) => 1usize,
        Some(ConfigValue::Int(i)) if *i >= 1 => *i as usize,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[training] accumulate_gradient must be an integer >= 1, got {other:?}"
            )));
        }
    };

    let eval_frequency = match t_sec.get("eval_frequency") {
        None | Some(ConfigValue::Null) => 200usize,
        Some(ConfigValue::Int(i)) if *i >= 1 => *i as usize,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[training] eval_frequency must be an integer >= 1, got {other:?}"
            )));
        }
    };

    let patience = match t_sec.get("patience") {
        None | Some(ConfigValue::Null) => 1600usize,
        Some(ConfigValue::Int(i)) if *i >= 0 => *i as usize,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[training] patience must be a non-negative integer, got {other:?}"
            )));
        }
    };

    let max_epochs = match t_sec.get("max_epochs") {
        None | Some(ConfigValue::Null) => 0_i64,
        Some(ConfigValue::Int(i)) if *i >= -1 => *i,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[training] max_epochs must be an integer >= -1, got {other:?}"
            )));
        }
    };

    let max_steps = match t_sec.get("max_steps") {
        None | Some(ConfigValue::Null) => 20_000usize,
        Some(ConfigValue::Int(i)) if *i >= 0 => *i as usize,
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "[training] max_steps must be a non-negative integer, got {other:?}"
            )));
        }
    };

    if max_epochs == 0 && max_steps == 0 && patience == 0 {
        return Err(SpacyError::Config(String::from(
            "invalid [training] stopping condition: max_epochs, max_steps, and patience cannot all be 0",
        )));
    }

    let frozen_components =
        parse_string_list(t_sec.get("frozen_components"), "training.frozen_components")?;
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

    let annotating_components = parse_string_list(
        t_sec.get("annotating_components"),
        "training.annotating_components",
    )?;
    for name in &annotating_components {
        if !nlp.has_component(name) {
            return Err(SpacyError::domain(
                "E001",
                format!(
                    "No component '{name}' found in pipeline for [training] annotating_components."
                ),
            ));
        }
    }

    let score_weights = parse_score_weights(t_sec)?;

    let train_dot = match t_sec.get("train_corpus") {
        Some(ConfigValue::String(s)) if !s.is_empty() => s.as_str(),
        other => {
            return Err(SpacyError::domain(
                "E897",
                format!(
                    "Field 'training.train_corpus' should be a dot-notation string referring to the relevant section in the config, but found {other:?}."
                ),
            ));
        }
    };
    let dev_dot = match t_sec.get("dev_corpus") {
        Some(ConfigValue::String(s)) if !s.is_empty() => s.as_str(),
        other => {
            return Err(SpacyError::domain(
                "E897",
                format!(
                    "Field 'training.dev_corpus' should be a dot-notation string referring to the relevant section in the config, but found {other:?}."
                ),
            ));
        }
    };
    let train_corpus = resolve_corpus_dot_name(&interpolated, train_dot, hub)?;
    let dev_corpus = resolve_corpus_dot_name(&interpolated, dev_dot, hub)?;

    let optimizer = match t_sec.get("optimizer") {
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
                "expected [training.optimizer] section with '@optimizers', got {other:?}"
            )));
        }
    };

    let batcher = match t_sec.get("batcher") {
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
                "expected [training.batcher] section with '@batchers', got {other:?}"
            )));
        }
    };

    let logger: Box<dyn TrainingLogger> = match logger_override {
        Some(custom) => custom,
        None => match t_sec.get("logger") {
            Some(ConfigValue::Section(l_sec)) => resolve_logger_from_section(l_sec, hub)?,
            other => {
                return Err(SpacyError::Config(format!(
                    "expected [training.logger] section with '@loggers', got {other:?}"
                )));
            }
        },
    };

    let before_to_disk = match before_to_disk_override {
        Some(cb) => Some(cb),
        None => resolve_optional_callback(t_sec, "before_to_disk", hub)?,
    };

    let before_update = match before_update_override {
        Some(cb) => Some(cb),
        None => resolve_optional_before_update_callback(t_sec, "before_update", hub)?,
    };

    Ok(ParsedTrainingConfig {
        seed,
        dropout,
        accumulate_gradient,
        patience,
        max_epochs,
        max_steps,
        eval_frequency,
        frozen_components,
        annotating_components,
        score_weights,
        train_corpus,
        dev_corpus,
        optimizer,
        batcher,
        logger,
        before_to_disk,
        before_update,
    })
}

fn save_checkpoint_with_ema(
    nlp: &mut Language,
    output_dir: &Path,
    is_best: bool,
    optimizer: &Optimizer,
    trainable_active_names: &[String],
    before_to_disk: Option<&LanguageCallback>,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<(PathBuf, Option<PathBuf>)> {
    fs::create_dir_all(output_dir)?;
    let last_dir = output_dir.join(DIR_MODEL_LAST);

    with_pipeline_averages_with_dispatch(
        nlp,
        optimizer,
        trainable_active_names,
        dispatch,
        |eval_nlp| {
            if let Some(cb) = before_to_disk {
                let lang_code = eval_nlp.lang().to_string();
                let placeholder = spacy_ml::blank(&lang_code)?;
                let taken = std::mem::replace(eval_nlp, placeholder);
                let modified = cb.call(taken)?;
                *eval_nlp = modified;
            }
            eval_nlp.to_disk(&last_dir, &[])
        },
    )?;

    let best_path = if is_best {
        let best_dir = output_dir.join(DIR_MODEL_BEST);
        if best_dir.exists() {
            fs::remove_dir_all(&best_dir)?;
        }
        copy_dir_recursive(&last_dir, &best_dir)?;
        Some(best_dir)
    } else {
        None
    };

    Ok((last_dir, best_path))
}

fn derive_train_step_seed(base_seed: u64, epoch: usize, step: usize, sub_idx: usize) -> u64 {
    let mut buf = [0u8; 32];
    buf[0..8].copy_from_slice(&base_seed.to_le_bytes());
    buf[8..16].copy_from_slice(&(epoch as u64).to_le_bytes());
    buf[16..24].copy_from_slice(&(step as u64).to_le_bytes());
    buf[24..32].copy_from_slice(&(sub_idx as u64).to_le_bytes());
    hash64(&buf, 0x9e37_79b9_7f4a_7c15)
}

/// Runs the end-to-end supervised training loop over an initialized [`Language`] pipeline.
///
/// Corresponds to Python `spacy.training.loop.train(nlp, output_path=...)`.
///
/// # Arguments
///
/// - `nlp`: Mutable initialized [`Language`] pipeline carrying a `[training]` config.
/// - `output_path`: Optional directory where `model-best` and `model-last` are saved.
///
/// # Errors
///
/// Returns configuration, corpus, optimizer, component update, or I/O errors.
///
/// # Determinism
///
/// Seeds shuffling and dropout from `[system] seed` so repeated runs produce
/// identical checkpoints and score histories on CPU.
///
/// # Examples
///
/// ```rust,no_run
/// use std::path::Path;
/// use spacy_infra::config::Config;
/// use spacy_training::{init_nlp, train};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let cfg = Config::from_file("config.cfg")?;
/// let mut nlp = init_nlp(&cfg)?;
/// let summary = train(&mut nlp, Some(Path::new("output")))?;
/// assert!(summary.steps_completed > 0);
/// # Ok(())
/// # }
/// ```
pub fn train(nlp: &mut Language, output_path: Option<&Path>) -> Result<TrainSummary> {
    train_with_options(nlp, output_path, TrainOptions::default())
}

/// Run the end-to-end supervised training loop with explicit [`TrainOptions`].
pub fn train_with_options(
    nlp: &mut Language,
    output_path: Option<&Path>,
    options: TrainOptions<'_>,
) -> Result<TrainSummary> {
    if let Some(ref custom_ops) = options.ops {
        set_pipeline_ops_with(nlp, Arc::clone(custom_ops), |pipe, ops| {
            options
                .dispatch_registry
                .is_some_and(|reg| reg.set_pipe_ops(pipe, ops))
        });
    }

    let owned_hub = match options.registry_hub {
        Some(_) => None,
        None => Some(builtin_training_registry_hub()?),
    };
    let effective_hub = match (&options.registry_hub, &owned_hub) {
        (Some(h), _) => *h,
        (None, Some(h)) => h,
        (None, None) => {
            return Err(SpacyError::Internal(String::from(
                "missing registry hub in spacy_training::train_loop::train_with_options",
            )));
        }
    };

    let mut cfg = parse_training_config(
        nlp,
        effective_hub,
        options.logger,
        options.before_update,
        options.before_to_disk,
    )?;

    let initial_disabled: BTreeSet<String> =
        nlp.disabled().into_iter().map(str::to_string).collect();

    let loop_result = train_inner(
        nlp,
        output_path,
        &mut cfg,
        &initial_disabled,
        options.dispatch_registry,
    );

    // Always restore initial disabled state and finalize logger regardless of Ok/Err (DQ-206).
    let restore_res = restore_disabled_pipes(nlp, &initial_disabled);
    let finalize_res = cfg.logger.finalize();

    let summary = loop_result?;
    restore_res?;
    finalize_res?;
    Ok(summary)
}

#[allow(clippy::too_many_lines)]
fn train_inner(
    nlp: &mut Language,
    output_path: Option<&Path>,
    cfg: &mut ParsedTrainingConfig,
    initial_disabled: &BTreeSet<String>,
    dispatch: Option<&TrainingDispatchRegistry>,
) -> Result<TrainSummary> {
    clean_output_dir(output_path)?;

    // Build exclude = frozen_components U initial_disabled.
    let mut exclude_set: BTreeSet<String> = initial_disabled.clone();
    for name in &cfg.frozen_components {
        exclude_set.insert(name.clone());
    }
    let exclude_owned: Vec<String> = exclude_set.iter().cloned().collect();
    let exclude_refs: Vec<&str> = exclude_owned.iter().map(String::as_str).collect();
    let annot_refs: Vec<&str> = cfg
        .annotating_components
        .iter()
        .map(String::as_str)
        .collect();

    // Active non-excluded trainable component names in pipeline order.
    let mut trainable_active_names: Vec<String> = Vec::new();
    for name in nlp.pipe_names() {
        if !exclude_set.contains(name) {
            let pipe = nlp.get_pipe(name)?;
            if pipe.is_trainable() {
                trainable_active_names.push(name.to_string());
            }
        }
    }

    // Logger setup runs with frozen_components disabled (matching spacy/training/loop.py:115-116).
    let mut setup_disabled = initial_disabled.clone();
    for name in &cfg.frozen_components {
        setup_disabled.insert(name.clone());
    }
    restore_disabled_pipes(nlp, &setup_disabled)?;
    let setup_res = cfg.logger.setup(nlp);
    restore_disabled_pipes(nlp, initial_disabled)?;
    setup_res?;

    // Load training corpus up front when max_epochs >= 0 (matching create_train_batches).
    let mut cached_train_examples: Option<Vec<Example>> = if cfg.max_epochs >= 0 {
        let exs = cfg.train_corpus.read(nlp)?;
        if exs.is_empty() {
            return Err(SpacyError::domain(
                "E986",
                "Could not create any training batches: training corpus yielded 0 examples.",
            ));
        }
        Some(exs)
    } else {
        None
    };

    let start_time = Instant::now();
    let mut losses: BTreeMap<String, f64> = BTreeMap::new();
    let mut history: Vec<TrainingStepInfo> = Vec::new();
    let mut best_score_checkpoint: Option<f64> = None;
    let mut best_score_patience: Option<f64> = None;
    let mut earliest_best_step: usize = 0;
    let mut final_score: Option<f64> = None;
    let mut best_model_path: Option<PathBuf> = None;
    let mut last_model_path: Option<PathBuf> = None;
    let mut stopped_early = false;

    let mut epoch: usize = 0;
    let mut step: usize = 0;
    let mut steps_completed: usize = 0;
    let mut stop_loop = false;

    while !stop_loop && (cfg.max_epochs < 1 || epoch < (cfg.max_epochs as usize)) {
        let epoch_examples: Vec<Example> = if let Some(ref mut cached) = cached_train_examples {
            let mut rng =
                Rng::seed_from_u64(cfg.seed ^ (epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            fisher_yates_shuffle(cached, &mut rng);
            cached.clone()
        } else {
            let streamed = cfg.train_corpus.read(nlp)?;
            if streamed.is_empty() {
                if steps_completed == 0 {
                    return Err(SpacyError::domain(
                        "E986",
                        "Could not create any training batches: streamed training corpus yielded 0 examples.",
                    ));
                }
                break;
            }
            streamed
        };

        let batches = cfg.batcher.batch(epoch_examples)?;
        if batches.is_empty() {
            if steps_completed == 0 {
                return Err(SpacyError::domain(
                    "E986",
                    "Could not create any training batches: batcher yielded 0 batches.",
                ));
            }
            break;
        }

        for batch in batches {
            if let Some(ref before_cb) = cfg.before_update {
                before_cb.call(nlp, epoch, step)?;
            }

            let drop = cfg.dropout.step() as f32;
            validate_dropout(drop)?;

            let subbatches = subdivide_batch(batch, cfg.accumulate_gradient);
            for (sub_idx, subbatch) in subbatches.into_iter().enumerate() {
                let sub_seed = derive_train_step_seed(cfg.seed, epoch, step, sub_idx);
                let update_opts = UpdateOptions {
                    drop,
                    seed: Some(sub_seed),
                    exclude: &exclude_refs,
                    annotates: &annot_refs,
                    component_cfg: BTreeMap::new(),
                    dispatch,
                };
                // Accumulate gradients across subbatches without stepping optimizer or schedules yet (DQ-206).
                nlp.update_with_options(&subbatch, None, Some(&mut losses), &update_opts)?;
            }

            // Apply accumulated gradients across all active non-excluded trainable components.
            for comp_name in &trainable_active_names {
                let pipe = nlp.get_pipe_mut(comp_name)?;
                finish_update_pipe_dispatched(pipe, &mut cfg.optimizer, dispatch)?;
            }
            // Advance optimizer hyperparameter schedules exactly once per optimization step.
            cfg.optimizer.step_schedules();
            steps_completed += 1;

            // Evaluate at step == 0 and every eval_frequency steps (matching loop.py:238).
            if step.is_multiple_of(cfg.eval_frequency) {
                let (score, other_scores) = with_pipeline_averages_with_dispatch(
                    nlp,
                    &cfg.optimizer,
                    &trainable_active_names,
                    dispatch,
                    |eval_nlp| {
                        let dev_examples = cfg.dev_corpus.read(eval_nlp)?;
                        let eval_opts = EvaluateOptions {
                            scorers: BTreeMap::new(),
                            dispatch,
                        };
                        let scores = eval_nlp.evaluate_with_options(&dev_examples, &eval_opts)?;
                        let total = weighted_score_total(&scores, &cfg.score_weights)?;
                        if !total.is_finite() {
                            return Err(SpacyError::Tensor(format!(
                                "evaluation produced non-finite weighted score {total}"
                            )));
                        }
                        Ok((total, scores))
                    },
                )?;

                let is_best = match best_score_checkpoint {
                    None => true,
                    Some(prev) => score >= prev,
                };
                if is_best {
                    best_score_checkpoint = Some(score);
                }

                // Tie-breaking for patience keeps the earliest best step (loop.py:266-267).
                let strictly_better = match best_score_patience {
                    None => true,
                    Some(prev) => score > prev,
                };
                if strictly_better {
                    best_score_patience = Some(score);
                    earliest_best_step = step;
                }
                final_score = Some(score);

                // Update nlp.meta.extra["performance"] with frozen components disabled.
                restore_disabled_pipes(nlp, &setup_disabled)?;
                update_meta_performance(nlp, &cfg.score_weights, &other_scores, &losses);
                restore_disabled_pipes(nlp, initial_disabled)?;

                let mut scaled_scores = BTreeMap::new();
                for (metric, w_opt) in &cfg.score_weights {
                    if w_opt.is_some() {
                        scaled_scores.insert(
                            metric.clone(),
                            other_scores.get(metric).and_then(ScoreValue::as_f64),
                        );
                    }
                }

                let step_info = TrainingStepInfo {
                    epoch,
                    step,
                    losses: losses.clone(),
                    scores: scaled_scores,
                    other_scores,
                    score: Some(score),
                    elapsed_secs: start_time.elapsed().as_secs_f64(),
                };

                if let Some(out_dir) = output_path {
                    let (last_p, best_p) = save_checkpoint_with_ema(
                        nlp,
                        out_dir,
                        is_best,
                        &cfg.optimizer,
                        &trainable_active_names,
                        cfg.before_to_disk.as_ref(),
                        dispatch,
                    )?;
                    last_model_path = Some(last_p);
                    if let Some(bp) = best_p {
                        best_model_path = Some(bp);
                    }
                }

                cfg.logger.log_step(Some(&step_info))?;
                history.push(step_info);
                losses.clear();
            } else {
                cfg.logger.log_step(None)?;
            }

            if cfg.patience > 0 && step.saturating_sub(earliest_best_step) >= cfg.patience {
                stopped_early = true;
                stop_loop = true;
                break;
            }
            if cfg.max_steps > 0 && step >= cfg.max_steps {
                stop_loop = true;
                break;
            }
            step += 1;
        }

        epoch += 1;
    }

    // Save final model-last checkpoint on completion (matching loop.py:138-139).
    if let Some(out_dir) = output_path {
        let (last_p, _) = save_checkpoint_with_ema(
            nlp,
            out_dir,
            false,
            &cfg.optimizer,
            &trainable_active_names,
            cfg.before_to_disk.as_ref(),
            dispatch,
        )?;
        last_model_path = Some(last_p);
    }

    Ok(TrainSummary {
        epochs_completed: epoch,
        steps_completed,
        best_score: best_score_patience,
        best_step: best_score_patience.map(|_| earliest_best_step),
        final_score,
        stopped_early,
        best_model_path,
        last_model_path,
        history,
    })
}

/// Convenience entry point combining [`init_nlp_with_options`] and [`train_with_options`] from a
/// single [`Config`].
pub fn train_from_config(
    config: &Config,
    output_path: Option<&Path>,
    init_options: InitNlpOptions<'_>,
    train_options: TrainOptions<'_>,
) -> Result<(Language, TrainSummary)> {
    let mut nlp = init_nlp_with_options(config, init_options)?;
    let summary = train_with_options(&mut nlp, output_path, train_options)?;
    Ok((nlp, summary))
}

#[cfg(test)]
mod tests {
    use spacy_ml::blank;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn train_summary_is_send_sync_and_subdivide_batch_sorts_by_length() {
        assert_send_sync::<TrainSummary>();
        let nlp = blank("xx").unwrap();
        let make_ex = |text: &str| {
            let d = nlp.make_doc(text).unwrap();
            Example::new(d.clone(), d).unwrap()
        };
        let batch = vec![
            make_ex("one two three four"),
            make_ex("a"),
            make_ex("one two three"),
            make_ex("one two"),
            make_ex("one two three four five"),
        ];
        let subs = subdivide_batch(batch, 2);
        assert_eq!(subs.len(), 3); // 2, 2, 1 remainder
        let lens: Vec<usize> = subs
            .iter()
            .flat_map(|s| s.iter().map(|e| e.predicted.len()))
            .collect();
        assert_eq!(lens, vec![1, 2, 3, 4, 5]);
    }
}
