//! Generic transition-based parser core ([`TransitionParserCore<T>`]) shared by
//! [`crate::pipeline::DependencyParser`] and [`crate::pipeline::EntityRecognizer`] (`DQ-150`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::util::{
    BytesGetter, BytesSetter, DiskReader, DiskWriter, ensure_path, from_bytes_map, from_disk_dir,
    to_bytes_map, to_disk_dir,
};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_tensor::Ops;

use crate::models::{ParserStepModel, parser_output_dim, resize_parser_output};
use crate::parser_internals::{
    BeamConfig, BeamState, StateClass, TransitionSystem, beam_decode_batch, greedy_decode_batch,
};
use crate::pipeline::trainable::{
    TrainablePipeCore, cfg_opt_bool, cfg_opt_f32, cfg_opt_usize, cfg_section_from_json_bytes,
    cfg_section_to_json_bytes, validate_non_empty_label,
};
use crate::thinc::model::Model;

// DD:DQ-150 — Provide generic TransitionParserCore<T: TransitionSystem> with lock-free &self inference, &mut self mutation, and 4-entry (cfg/vocab/model/moves) exclude serialization.

/// Configuration options for constructing a [`TransitionParserCore<T>`] (`DQ-150`).
#[derive(Debug, Clone, PartialEq)]
pub struct TransitionParserOptions {
    /// Maximum segment length for oracle cutting during training (default `100`).
    pub update_with_oracle_cut_size: usize,
    /// Minimum frequency of labeled actions to retain (default `30` for parser, `1` for NER).
    pub min_action_freq: usize,
    /// Whether to merge subtokens predicted with `"subtok"` (default `false`).
    pub learn_tokens: bool,
    /// Beam search width (`1` = in-place greedy decoding, `> 1` = deterministic beam search).
    pub beam_width: usize,
    /// Beam search softmax density pruning threshold (`0.0` = disabled).
    pub beam_density: f32,
    /// Probability of performing a beam update during training (default `0.0`).
    pub beam_update_prob: f32,
    /// Optional `Doc` span group key storing known-incorrect entity spans (`incorrect_spans_key`).
    pub incorrect_spans_key: Option<String>,
}

impl Default for TransitionParserOptions {
    fn default() -> Self {
        Self {
            update_with_oracle_cut_size: 100,
            min_action_freq: 30,
            learn_tokens: false,
            beam_width: 1,
            beam_density: 0.0,
            beam_update_prob: 0.0,
            incorrect_spans_key: None,
        }
    }
}

/// Generic composition base shared by [`crate::pipeline::DependencyParser`] (`ArcEager`)
/// and [`crate::pipeline::EntityRecognizer`] (`BiluoPushDown`) (`DQ-150`).
#[derive(Debug, Clone)]
pub struct TransitionParserCore<T: TransitionSystem> {
    core: TrainablePipeCore,
    moves: T,
    beam_width: usize,
    beam_density: f32,
    beam_update_prob: f32,
    min_action_freq: usize,
    learn_tokens: bool,
    update_with_oracle_cut_size: usize,
    incorrect_spans_key: Option<String>,
}

impl<T: TransitionSystem> TransitionParserCore<T> {
    /// Construct a new [`TransitionParserCore<T>`] after validating beam configuration parameters.
    pub fn new(
        vocab: Arc<Vocab>,
        mut model: Model,
        name: impl Into<String>,
        moves: T,
        options: TransitionParserOptions,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        BeamConfig::new(options.beam_width, options.beam_density)?;
        if !options.beam_update_prob.is_finite() || options.beam_update_prob < 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "beam_update_prob must be finite and >= 0.0, got {}",
                options.beam_update_prob
            )));
        }
        if moves.n_moves() > 0 {
            resize_parser_output(&mut model, moves.n_moves())?;
        }
        sync_options_to_cfg(&mut cfg, &options);
        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            moves,
            beam_width: options.beam_width,
            beam_density: options.beam_density,
            beam_update_prob: options.beam_update_prob,
            min_action_freq: options.min_action_freq,
            learn_tokens: options.learn_tokens,
            update_with_oracle_cut_size: options.update_with_oracle_cut_size,
            incorrect_spans_key: options.incorrect_spans_key,
        })
    }

    /// Replace the [`Ops`] backend using builder style.
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.core = self.core.with_ops(ops);
        self
    }

    /// Replace the [`Ops`] backend in place.
    pub fn set_ops(&mut self, ops: Arc<dyn Ops>) {
        self.core.set_ops(ops);
    }

    /// Borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core(&self) -> &TrainablePipeCore {
        // DD:DQ-190 — Expose TransitionParserCore::core/core_mut and validate_ready_for_inference for Layer 7 training.
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Borrow the component's backing [`Vocab`].
    #[must_use]
    pub fn vocab(&self) -> &Arc<Vocab> {
        self.core.vocab()
    }

    /// Return the component instance name.
    #[must_use]
    pub fn name(&self) -> &str {
        self.core.name()
    }

    /// Borrow the underlying [`Model`].
    #[must_use]
    pub fn model(&self) -> &Model {
        self.core.model()
    }

    /// Mutably borrow the underlying [`Model`].
    #[must_use]
    pub fn model_mut(&mut self) -> &mut Model {
        self.core.model_mut()
    }

    /// Borrow the [`Ops`] backend.
    #[must_use]
    pub fn ops(&self) -> &dyn Ops {
        self.core.ops()
    }

    /// Borrow the synchronized configuration section.
    #[must_use]
    pub fn cfg(&self) -> &ConfigSection {
        self.core.cfg()
    }

    /// Borrow the transition system (`moves`).
    #[must_use]
    pub fn moves(&self) -> &T {
        &self.moves
    }

    /// Mutably borrow the transition system (`moves`).
    #[must_use]
    pub fn moves_mut(&mut self) -> &mut T {
        &mut self.moves
    }

    /// Return the configured beam width (`1` = greedy).
    #[must_use]
    pub const fn beam_width(&self) -> usize {
        self.beam_width
    }

    /// Update beam width (`>= 1`) and synchronize `cfg`.
    pub fn set_beam_width(&mut self, width: usize) -> Result<()> {
        BeamConfig::new(width, self.beam_density)?;
        self.beam_width = width;
        self.core
            .cfg_mut()
            .insert("beam_width", ConfigValue::Int(width as i64));
        Ok(())
    }

    /// Return the configured beam density threshold (`0.0` = disabled).
    #[must_use]
    pub const fn beam_density(&self) -> f32 {
        self.beam_density
    }

    /// Update beam density (`>= 0.0`, finite) and synchronize `cfg`.
    pub fn set_beam_density(&mut self, density: f32) -> Result<()> {
        BeamConfig::new(self.beam_width, density)?;
        self.beam_density = density;
        self.core
            .cfg_mut()
            .insert("beam_density", ConfigValue::Float(f64::from(density)));
        Ok(())
    }

    /// Return the configured `beam_update_prob`.
    #[must_use]
    pub const fn beam_update_prob(&self) -> f32 {
        self.beam_update_prob
    }

    /// Return the configured `min_action_freq`.
    #[must_use]
    pub const fn min_action_freq(&self) -> usize {
        self.min_action_freq
    }

    /// Return whether `learn_tokens` subtoken merging is enabled.
    #[must_use]
    pub const fn learn_tokens(&self) -> bool {
        self.learn_tokens
    }

    /// Return `update_with_oracle_cut_size`.
    #[must_use]
    pub const fn update_with_oracle_cut_size(&self) -> usize {
        self.update_with_oracle_cut_size
    }

    /// Return the configured `incorrect_spans_key`, if any.
    #[must_use]
    pub fn incorrect_spans_key(&self) -> Option<&str> {
        self.incorrect_spans_key.as_deref()
    }

    /// Update `incorrect_spans_key` and synchronize `cfg`.
    pub fn set_incorrect_spans_key(&mut self, key: Option<String>) {
        self.incorrect_spans_key = key.clone();
        let val = match key {
            Some(s) => ConfigValue::String(s),
            None => ConfigValue::Null,
        };
        self.core.cfg_mut().insert("incorrect_spans_key", val);
    }

    /// Ordered transition move names exposed by the underlying [`TransitionSystem`].
    #[must_use]
    pub fn move_names(&self) -> Vec<String> {
        self.moves.move_names()
    }

    /// Sorted unique semantic labels exposed by the underlying [`TransitionSystem`].
    #[must_use]
    pub fn labels(&self) -> Vec<String> {
        self.moves.labels()
    }

    /// Synchronize the model output dimension (`nO`) to `self.moves.n_moves()`.
    pub fn resize_output(&mut self) -> Result<()> {
        let n_moves = self.moves.n_moves();
        if n_moves > 0 {
            resize_parser_output(self.core.model_mut(), n_moves)?;
        }
        Ok(())
    }

    /// Add `label` across `self.moves.action_types()`, resizing the output layer if new moves were added.
    pub fn add_label(&mut self, label: &str) -> Result<usize> {
        validate_non_empty_label(label)?;
        let mut resized = false;
        let action_types = self.moves.action_types();
        for &action in action_types {
            if self.moves.add_action(action, label)? {
                resized = true;
            }
        }
        if resized {
            self.resize_output()?;
            self.core.vocab().strings().add(label)?;
            Ok(1)
        } else {
            Ok(0)
        }
    }

    /// Deterministically initialize model parameters using `seed` after syncing `nO` to `n_moves`.
    pub fn initialize_model(&mut self, seed: u64) -> Result<()> {
        self.resize_output()?;
        self.core.initialize_model(seed)
    }

    /// Validate that the component has registered moves, initialized weights, and matching `nO` (`DQ-190`).
    pub fn validate_ready_for_inference(&self) -> Result<usize> {
        let n_moves = self.moves.n_moves();
        if n_moves == 0 {
            return Err(SpacyError::domain(
                "E924",
                format!(
                    "Component '{}' has no transition moves registered (n_moves == 0).",
                    self.core.name()
                ),
            ));
        }
        self.core.require_initialized()?;
        let model_no = parser_output_dim(self.core.model());
        if model_no != Some(n_moves) {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Component '{}' model output dimension {:?} does not match n_moves={n_moves}.",
                    self.core.name(),
                    model_no
                ),
            ));
        }
        Ok(n_moves)
    }

    /// Run lock-free `&self` transition decoding over `docs`, returning one terminal [`StateClass`] per doc.
    ///
    /// Empty documents pass through safely without invoking neural scoring; uninitialized models,
    /// `n_moves == 0`, and output dimension mismatches fail explicitly.
    pub fn predict_states(&self, docs: &[Doc]) -> Result<Vec<StateClass>> {
        let n_moves = self.validate_ready_for_inference()?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let mut states = Vec::with_capacity(docs.len());
        let mut offset = 0usize;
        for doc in docs {
            states.push(self.moves.init_state(doc, offset));
            offset += doc.len();
        }
        if states.iter().all(StateClass::is_final) {
            for st in &mut states {
                self.moves.finalize_state(st);
            }
            return Ok(states);
        }

        let step_model = ParserStepModel::precompute(self.core.model(), docs, self.core.ops())?;
        if step_model.n_o() != n_moves {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Component '{}' step model nO={} does not match n_moves={n_moves}.",
                    self.core.name(),
                    step_model.n_o()
                ),
            ));
        }
        if step_model.n_f() != self.moves.n_features() {
            return Err(SpacyError::Tensor(format!(
                "Component '{}' step model nF={} does not match transition system n_features={}",
                self.core.name(),
                step_model.n_f(),
                self.moves.n_features()
            )));
        }

        let ops = self.core.ops();
        if self.beam_width == 1 {
            greedy_decode_batch(&self.moves, &mut states, ops, |active| {
                step_model.predict_states(active, ops)
            })?;
            Ok(states)
        } else {
            let cfg = BeamConfig::new(self.beam_width, self.beam_density)?;
            let beams = beam_decode_batch(&self.moves, states, cfg, |active| {
                step_model.predict_states(active, ops)
            })?;
            let mut best = Vec::with_capacity(beams.len());
            for beam in beams {
                let winner = beam.candidates.into_iter().next().ok_or_else(|| {
                    SpacyError::Internal(format!(
                        "Component '{}' beam search produced an empty candidate list",
                        self.core.name()
                    ))
                })?;
                best.push(winner.state);
            }
            Ok(best)
        }
    }

    /// Run lock-free `&self` beam-search decoding over `docs`, returning full [`BeamState`]s.
    pub fn predict_beams(&self, docs: &[Doc]) -> Result<Vec<BeamState>> {
        let n_moves = self.validate_ready_for_inference()?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }

        let mut states = Vec::with_capacity(docs.len());
        let mut offset = 0usize;
        for doc in docs {
            states.push(self.moves.init_state(doc, offset));
            offset += doc.len();
        }
        if states.iter().all(StateClass::is_final) {
            let mut beams = Vec::with_capacity(states.len());
            for mut st in states {
                self.moves.finalize_state(&mut st);
                beams.push(BeamState::new(st));
            }
            return Ok(beams);
        }

        let step_model = ParserStepModel::precompute(self.core.model(), docs, self.core.ops())?;
        if step_model.n_o() != n_moves {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Component '{}' step model nO={} does not match n_moves={n_moves}.",
                    self.core.name(),
                    step_model.n_o()
                ),
            ));
        }
        let cfg = BeamConfig::new(self.beam_width, self.beam_density)?;
        let ops = self.core.ops();
        beam_decode_batch(&self.moves, states, cfg, |active| {
            step_model.predict_states(active, ops)
        })
    }

    /// Serialize `"cfg"`, `"vocab"`, `"model"`, and `"moves"` (excluding `"strings"` inside `moves`)
    /// into deterministic MessagePack bytes (`DQ-150`).
    pub fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let mut getters: BTreeMap<&str, BytesGetter<'_>> = BTreeMap::new();
        getters.insert(
            "cfg",
            Box::new(|| cfg_section_to_json_bytes(self.core.cfg())),
        );
        getters.insert("vocab", Box::new(|| self.core.vocab().to_bytes(exclude)));
        getters.insert("model", Box::new(|| self.core.model().to_bytes()));
        getters.insert("moves", Box::new(|| self.moves.to_bytes(&["strings"])));
        to_bytes_map(&getters, exclude)
    }

    /// Restore `"vocab"`, `"moves"`, `"cfg"`, and `"model"` from MessagePack bytes (`DQ-150`).
    ///
    /// Restores `vocab`, `moves`, and `cfg` before resizing and loading `model` so fresh
    /// components constructed from `config.cfg` match the saved output dimension (`nO`).
    // Preserves spaCy's in-place deserialization convention (`F-1`, `DQ-150`).
    #[allow(clippy::wrong_self_convention)]
    pub fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let vocab = Arc::clone(self.core.vocab());
        let mut loaded_cfg: Option<ConfigSection> = None;
        let mut loaded_model_bytes: Option<Vec<u8>> = None;
        let moves_ref = &mut self.moves;
        let exclude_owned: Vec<String> = exclude.iter().map(|s| (*s).to_string()).collect();

        {
            let mut setters: BTreeMap<&str, BytesSetter<'_>> = BTreeMap::new();
            let vocab_excludes = exclude_owned.clone();
            setters.insert(
                "vocab",
                Box::new(move |b: &[u8]| {
                    let refs: Vec<&str> = vocab_excludes.iter().map(String::as_str).collect();
                    vocab.from_bytes(b, &refs)
                }),
            );
            setters.insert(
                "moves",
                Box::new(move |b: &[u8]| moves_ref.from_bytes(b, &["strings"])),
            );
            setters.insert(
                "cfg",
                Box::new(|b: &[u8]| {
                    loaded_cfg = Some(cfg_section_from_json_bytes(b)?);
                    Ok(())
                }),
            );
            setters.insert(
                "model",
                Box::new(|b: &[u8]| {
                    loaded_model_bytes = Some(b.to_vec());
                    Ok(())
                }),
            );
            from_bytes_map(bytes, &mut setters, exclude)?;
        }

        if let Some(cfg) = loaded_cfg {
            self.apply_restored_cfg(cfg)?;
        }

        if let Some(model_bytes) = loaded_model_bytes {
            if !exclude.contains(&"moves") && self.moves.n_moves() > 0 {
                self.resize_output()?;
            }
            self.core.model_mut().from_bytes(&model_bytes)?;
        }

        Ok(())
    }

    /// Persist `"cfg"`, `"vocab"`, `"model"`, and `"moves"` to directory `path` (`DQ-150`).
    pub fn to_disk(&self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        let dir = ensure_path(path);
        let mut writers: BTreeMap<&str, DiskWriter<'_>> = BTreeMap::new();
        writers.insert(
            "cfg",
            Box::new(|p: &Path| {
                let bytes = cfg_section_to_json_bytes(self.core.cfg())?;
                fs::write(p, bytes)?;
                Ok(())
            }),
        );
        writers.insert(
            "vocab",
            Box::new(|p: &Path| self.core.vocab().to_disk(p, exclude)),
        );
        writers.insert("model", Box::new(|p: &Path| self.core.model().to_disk(p)));
        writers.insert(
            "moves",
            Box::new(|p: &Path| {
                let bytes = self.moves.to_bytes(&["strings"])?;
                fs::write(p, bytes)?;
                Ok(())
            }),
        );
        to_disk_dir(&dir, &writers, exclude)
    }

    /// Restore `"vocab"`, `"moves"`, `"cfg"`, and `"model"` from directory `path` (`DQ-150`).
    // Preserves spaCy's in-place deserialization convention (`F-1`, `DQ-150`).
    #[allow(clippy::wrong_self_convention)]
    pub fn from_disk(&mut self, path: impl AsRef<Path>, exclude: &[&str]) -> Result<()> {
        let dir = ensure_path(path);
        let vocab = Arc::clone(self.core.vocab());
        let mut loaded_cfg: Option<ConfigSection> = None;
        let mut loaded_model_bytes: Option<Vec<u8>> = None;
        let moves_ref = &mut self.moves;
        let exclude_owned: Vec<String> = exclude.iter().map(|s| (*s).to_string()).collect();

        {
            let mut readers: BTreeMap<&str, DiskReader<'_>> = BTreeMap::new();
            let vocab_excludes = exclude_owned.clone();
            readers.insert(
                "vocab",
                Box::new(move |p: &Path| {
                    let refs: Vec<&str> = vocab_excludes.iter().map(String::as_str).collect();
                    vocab.from_disk(p, &refs)
                }),
            );
            readers.insert(
                "moves",
                Box::new(move |p: &Path| {
                    let bytes = fs::read(p)?;
                    moves_ref.from_bytes(&bytes, &["strings"])
                }),
            );
            readers.insert(
                "cfg",
                Box::new(|p: &Path| {
                    let bytes = fs::read(p)?;
                    loaded_cfg = Some(cfg_section_from_json_bytes(&bytes)?);
                    Ok(())
                }),
            );
            readers.insert(
                "model",
                Box::new(|p: &Path| {
                    loaded_model_bytes = Some(fs::read(p)?);
                    Ok(())
                }),
            );
            from_disk_dir(&dir, &mut readers, exclude)?;
        }

        if let Some(cfg) = loaded_cfg {
            self.apply_restored_cfg(cfg)?;
        }

        if let Some(model_bytes) = loaded_model_bytes {
            if !exclude.contains(&"moves") && self.moves.n_moves() > 0 {
                self.resize_output()?;
            }
            self.core.model_mut().from_bytes(&model_bytes)?;
        }

        Ok(())
    }

    fn apply_restored_cfg(&mut self, restored: ConfigSection) -> Result<()> {
        let beam_width = cfg_opt_usize(&restored, "beam_width", Some(self.beam_width))?
            .unwrap_or(self.beam_width);
        let beam_density = cfg_opt_f32(&restored, "beam_density", self.beam_density)?;
        BeamConfig::new(beam_width, beam_density)?;

        let beam_update_prob = cfg_opt_f32(&restored, "beam_update_prob", self.beam_update_prob)?;
        if !beam_update_prob.is_finite() || beam_update_prob < 0.0 {
            return Err(SpacyError::InvalidInput(format!(
                "restored beam_update_prob must be finite and >= 0.0, got {beam_update_prob}"
            )));
        }

        let min_action_freq =
            cfg_opt_usize(&restored, "min_action_freq", Some(self.min_action_freq))?
                .unwrap_or(self.min_action_freq);
        let learn_tokens = cfg_opt_bool(&restored, "learn_tokens", self.learn_tokens)?;
        let cut_size = cfg_opt_usize(
            &restored,
            "update_with_oracle_cut_size",
            Some(self.update_with_oracle_cut_size),
        )?
        .unwrap_or(self.update_with_oracle_cut_size);

        let incorrect_spans_key = match restored.get("incorrect_spans_key") {
            None | Some(ConfigValue::Null) => None,
            Some(ConfigValue::String(s)) => Some(s.clone()),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string or null for 'incorrect_spans_key', got {other:?}"
                )));
            }
        };

        self.beam_width = beam_width;
        self.beam_density = beam_density;
        self.beam_update_prob = beam_update_prob;
        self.min_action_freq = min_action_freq;
        self.learn_tokens = learn_tokens;
        self.update_with_oracle_cut_size = cut_size;
        self.incorrect_spans_key = incorrect_spans_key;

        let mut merged = restored;
        let opts = TransitionParserOptions {
            update_with_oracle_cut_size: self.update_with_oracle_cut_size,
            min_action_freq: self.min_action_freq,
            learn_tokens: self.learn_tokens,
            beam_width: self.beam_width,
            beam_density: self.beam_density,
            beam_update_prob: self.beam_update_prob,
            incorrect_spans_key: self.incorrect_spans_key.clone(),
        };
        sync_options_to_cfg(&mut merged, &opts);
        self.core.set_cfg(merged);
        Ok(())
    }
}

fn sync_options_to_cfg(cfg: &mut ConfigSection, opts: &TransitionParserOptions) {
    if cfg.get("moves").is_none() {
        cfg.insert("moves", ConfigValue::Null);
    }
    cfg.insert(
        "update_with_oracle_cut_size",
        ConfigValue::Int(opts.update_with_oracle_cut_size as i64),
    );
    if cfg.get("multitasks").is_none() {
        cfg.insert("multitasks", ConfigValue::Array(Vec::new()));
    }
    cfg.insert(
        "min_action_freq",
        ConfigValue::Int(opts.min_action_freq as i64),
    );
    cfg.insert("learn_tokens", ConfigValue::Bool(opts.learn_tokens));
    cfg.insert("beam_width", ConfigValue::Int(opts.beam_width as i64));
    cfg.insert(
        "beam_density",
        ConfigValue::Float(f64::from(opts.beam_density)),
    );
    cfg.insert(
        "beam_update_prob",
        ConfigValue::Float(f64::from(opts.beam_update_prob)),
    );
    match &opts.incorrect_spans_key {
        Some(k) => cfg.insert("incorrect_spans_key", ConfigValue::String(k.clone())),
        None => cfg.insert("incorrect_spans_key", ConfigValue::Null),
    };
}
