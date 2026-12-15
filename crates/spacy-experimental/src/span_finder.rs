//! `SpanFinder` neural span boundary predictor (`"experimental_span_finder"`) (`DQ-266`).
//!
//! Predicts independent start/end boundary probabilities for every token and emits all candidate
//! spans satisfying `[min_length, max_length]` into `doc.spans[predicted_key]`.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_ml::models::{
    build_linear_logistic, build_tok2vec_model, maxout_window_encoder, multi_hash_embed,
};
use spacy_ml::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_f32, cfg_opt_string, cfg_opt_usize,
    resolve_component_model,
};
use spacy_ml::thinc::model::{Model, ModelContext, ThincValue};
use spacy_tensor::{Floats2d, Ops};
use spacy_training::components::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core, validate_dropout,
    validate_finite_loss,
};
use spacy_training::example::Example;
use spacy_training::optimizer::Optimizer;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::{ScorablePipe, TrainableComponent};

use crate::error::{invalid_param, validate_unit_threshold};
use crate::layers::build_span_finder_model;
use crate::scorers::span_finder_score;

// DD:DQ-266 — Implement SpanFinder (experimental_span_finder) with threshold/min/max validation, aligned boundary loss, SpanGroup output, and 3-entry exclude serialization.

/// Default `doc.spans` key written by [`SpanFinder`].
pub const DEFAULT_PREDICTED_KEY: &str = "span_candidates";
/// Default `doc.spans` key read during [`SpanFinder`] training and evaluation.
pub const DEFAULT_TRAINING_KEY: &str = "sc";
/// Default factory probability threshold matching upstream `span_finder_component.py`.
pub const DEFAULT_SPAN_FINDER_THRESHOLD: f32 = 0.3;

/// Neural span boundary detector (`"experimental_span_finder"`) (`DQ-266`).
#[derive(Debug, Clone)]
pub struct SpanFinder {
    core: TrainablePipeCore,
    threshold: f32,
    predicted_key: String,
    training_key: String,
    min_length: usize,
    max_length: usize,
}

impl SpanFinder {
    /// Construct a new [`SpanFinder`] component with validated configuration bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        threshold: f32,
        predicted_key: impl Into<String>,
        training_key: impl Into<String>,
        min_length: usize,
        max_length: usize,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        let threshold = validate_unit_threshold("SpanFinder", threshold)?;
        let predicted_key = predicted_key.into();
        let training_key = training_key.into();
        if predicted_key.trim().is_empty() {
            return Err(invalid_param(
                "SpanFinder",
                "predicted_key must not be empty",
            ));
        }
        if training_key.trim().is_empty() {
            return Err(invalid_param(
                "SpanFinder",
                "training_key must not be empty",
            ));
        }
        if max_length > 0 && min_length > max_length {
            return Err(invalid_param(
                "SpanFinder",
                format!("min_length ({min_length}) cannot exceed max_length ({max_length})"),
            ));
        }

        cfg.insert("threshold", ConfigValue::Float(f64::from(threshold)));
        cfg.insert("predicted_key", ConfigValue::String(predicted_key.clone()));
        cfg.insert("training_key", ConfigValue::String(training_key.clone()));
        cfg.insert("min_length", ConfigValue::Int(min_length as i64));
        cfg.insert("max_length", ConfigValue::Int(max_length as i64));

        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            threshold,
            predicted_key,
            training_key,
            min_length,
            max_length,
        })
    }

    /// Replace the [`Ops`] backend used by this component.
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.core = self.core.with_ops(ops);
        self
    }

    /// Borrow the underlying [`TrainablePipeCore`].
    #[must_use]
    pub fn core(&self) -> &TrainablePipeCore {
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`].
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Return the configured boundary probability threshold.
    #[must_use]
    pub const fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Update the boundary probability threshold in both the cached field and component `cfg`.
    pub fn set_threshold(&mut self, threshold: f32) -> Result<()> {
        let validated = validate_unit_threshold("SpanFinder", threshold)?;
        self.threshold = validated;
        self.core
            .cfg_mut()
            .insert("threshold", ConfigValue::Float(f64::from(validated)));
        Ok(())
    }

    /// Return the `doc.spans` key written during prediction.
    #[must_use]
    pub fn predicted_key(&self) -> &str {
        &self.predicted_key
    }

    /// Return the `doc.spans` key read during training and evaluation.
    #[must_use]
    pub fn training_key(&self) -> &str {
        &self.training_key
    }

    /// Return the configured minimum candidate span length (`0` means unlimited).
    #[must_use]
    pub const fn min_length(&self) -> usize {
        self.min_length
    }

    /// Return the configured maximum candidate span length (`0` means unlimited).
    #[must_use]
    pub const fn max_length(&self) -> usize {
        self.max_length
    }

    /// Run lock-free forward inference returning a `(sum_doc_lens, 2)` matrix of start/end
    /// boundary probabilities.
    pub fn predict(&self, docs: &[Doc]) -> Result<Floats2d> {
        self.core.require_initialized()?;
        let total_tokens: usize = docs.iter().map(Doc::len).sum();
        if docs.is_empty() || total_tokens == 0 {
            return Floats2d::zeros(0, 2);
        }
        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let scores = self
            .core
            .model()
            .predict(ThincValue::DocsInput, &ctx)?
            .into_floats2d()?;
        if scores.nrows() != total_tokens || scores.ncols() != 2 {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "SpanFinder '{}' output shape {:?} does not match expected ({total_tokens}, 2).",
                    self.core.name(),
                    scores.shape()
                ),
            ));
        }
        Ok(scores)
    }

    /// Materialize predicted candidate spans into `doc.spans[self.predicted_key]`.
    pub fn set_annotations(&self, docs: &mut [Doc], scores: &Floats2d) -> Result<()> {
        let total_tokens: usize = docs.iter().map(Doc::len).sum();
        if scores.nrows() != total_tokens || (total_tokens > 0 && scores.ncols() != 2) {
            return Err(SpacyError::Tensor(format!(
                "SpanFinder.set_annotations shape mismatch: expected ({total_tokens}, 2), got {:?}",
                scores.shape()
            )));
        }
        let slice = scores.as_slice()?;
        let mut offset = 0usize;
        for doc in docs {
            let mut group = SpanGroup::new(&self.predicted_key);
            let mut starts: Vec<usize> = Vec::new();
            let mut ends: Vec<usize> = Vec::new();

            for i in 0..doc.len() {
                let row_off = (offset + i) * 2;
                let s_prob = slice[row_off];
                let e_prob = slice[row_off + 1];
                if !s_prob.is_finite() || !e_prob.is_finite() {
                    return Err(SpacyError::Tensor(format!(
                        "SpanFinder produced non-finite boundary score ({s_prob}, {e_prob})"
                    )));
                }
                if s_prob >= self.threshold {
                    starts.push(i);
                }
                if e_prob >= self.threshold {
                    ends.push(i);
                }
            }
            offset += doc.len();

            for &start in &starts {
                for &end in &ends {
                    if end < start {
                        continue;
                    }
                    let span_len = end + 1 - start;
                    if self.max_length > 0 && span_len > self.max_length {
                        break;
                    }
                    if self.min_length == 0 || span_len >= self.min_length {
                        group.push(SpanRecord::new(start, end + 1));
                    }
                }
            }
            doc.set_span_group(&self.predicted_key, group)?;
        }
        Ok(())
    }

    /// Compute `(start_truth, end_truth)` boundary targets for every predicted token in `examples`
    /// using direct character-offset boundary alignment matching upstream `_get_aligned_truth_scores`.
    #[must_use]
    pub fn aligned_truth_scores(&self, examples: &[Example]) -> Vec<(u8, u8)> {
        let mut reference_truths = Vec::new();
        for eg in examples {
            let mut start_indices: BTreeSet<usize> = BTreeSet::new();
            let mut end_indices: BTreeSet<usize> = BTreeSet::new();

            if let Some(group) = eg.reference.span_group(&self.training_key) {
                for rec in group.records() {
                    if rec.start < rec.end
                        && rec.end <= eg.reference.len()
                        && let (Some(first_tok), Some(last_tok)) =
                            (eg.reference.get(rec.start), eg.reference.get(rec.end - 1))
                    {
                        start_indices.insert(first_tok.idx());
                        end_indices.insert(last_tok.idx() + last_tok.len());
                    }
                }
            }

            for token in eg.predicted.iter() {
                let s = u8::from(start_indices.contains(&token.idx()));
                let e = u8::from(end_indices.contains(&(token.idx() + token.len())));
                reference_truths.push((s, e));
            }
        }
        reference_truths
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg = self.core.cfg().clone();
        let threshold = cfg_opt_f32(&cfg, "threshold", self.threshold)?;
        self.threshold = validate_unit_threshold("SpanFinder", threshold)?;
        self.predicted_key = cfg_opt_string(&cfg, "predicted_key", &self.predicted_key)?;
        self.training_key = cfg_opt_string(&cfg, "training_key", &self.training_key)?;
        self.min_length = cfg_opt_usize(&cfg, "min_length", Some(self.min_length))?.unwrap_or(0);
        self.max_length = cfg_opt_usize(&cfg, "max_length", Some(self.max_length))?.unwrap_or(0);
        if self.max_length > 0 && self.min_length > self.max_length {
            return Err(invalid_param(
                "SpanFinder",
                format!(
                    "min_length ({}) cannot exceed max_length ({})",
                    self.min_length, self.max_length
                ),
            ));
        }
        Ok(())
    }
}

impl Pipe for SpanFinder {
    fn name(&self) -> &str {
        self.core.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let scores = self.predict(docs)?;
        self.set_annotations(docs, &scores)
    }

    fn is_trainable(&self) -> bool {
        true
    }

    fn cfg(&self) -> Option<ConfigSection> {
        Some(self.core.cfg().clone())
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.core.to_bytes_with_extras(exclude, Vec::new())
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.core
            .from_bytes_with_extras(bytes, exclude, Vec::new())?;
        self.sync_from_cfg()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.to_disk_with_extras(path, exclude, Vec::new())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.from_disk_with_extras(path, exclude, Vec::new())?;
        self.sync_from_cfg()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl TrainablePipe for SpanFinder {
    fn model(&self) -> &Model {
        self.core.model()
    }

    fn model_mut(&mut self) -> &mut Model {
        self.core.model_mut()
    }

    fn ops(&self) -> &dyn Ops {
        self.core.ops()
    }

    fn set_ops(&mut self, ops: Arc<dyn Ops>) {
        self.core.set_ops(ops);
    }

    fn ops_arc(&self) -> Option<Arc<dyn Ops>> {
        Some(self.core.ops_arc())
    }

    fn add_label(&mut self, _label: &str) -> Result<usize> {
        Err(SpacyError::domain(
            "E922",
            format!(
                "Component '{}' does not support adding labels.",
                self.name()
            ),
        ))
    }

    fn is_resizable(&self) -> bool {
        false
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        self.core.model_mut().set_dim("nO", 2, true)?;
        if let Ok(scorer) = self.core.model_mut().get_ref_mut("scorer") {
            scorer.set_dim("nO", 2, true)?;
            if let Some(first) = scorer.layers.first_mut() {
                first.set_dim("nO", 2, true)?;
            }
        }
        self.core.initialize_model(seed)
    }
}

impl ScorablePipe for SpanFinder {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        span_finder_score(examples, &self.predicted_key, &self.training_key)
    }
}

impl TrainableComponent for SpanFinder {
    fn initialize(
        &mut self,
        examples: &[Example],
        _nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        let sample_docs: Vec<Doc> = examples
            .iter()
            .take(10)
            .map(|eg| eg.predicted.clone())
            .collect();
        self.core.model_mut().set_dim("nO", 2, true)?;
        if let Ok(scorer) = self.core.model_mut().get_ref_mut("scorer") {
            scorer.set_dim("nO", 2, true)?;
            if let Some(first) = scorer.layers.first_mut() {
                first.set_dim("nO", 2, true)?;
            }
        }
        if sample_docs.is_empty() {
            self.core.initialize_model(seed)
        } else {
            let total_tokens: usize = sample_docs.iter().map(Doc::len).sum();
            let y = ThincValue::Floats2d(Floats2d::zeros(total_tokens, 2)?);
            self.core.initialize_model_with_samples(
                &sample_docs,
                Some(&ThincValue::DocsInput),
                Some(&y),
                seed,
            )
        }
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        self.core.require_initialized()?;
        self.core.snapshot_rehearsal_model();
        Ok(())
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        mut losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        validate_dropout(drop)?;
        ensure_loss_key(losses.as_deref_mut(), self.core.name());
        if examples.is_empty() {
            return Ok(());
        }
        self.core.require_initialized()?;

        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let total_tokens: usize = docs.iter().map(Doc::len).sum();
        if total_tokens == 0 {
            return Ok(());
        }

        let seed = derive_step_seed(None, self.core.name(), &docs, sgd.as_deref());
        let ops_arc = self.core.ops_arc();
        let (scores, bp) = {
            let ctx = ModelContext::new(ops_arc.as_ref(), &docs, true).with_seed(seed);
            self.core
                .model()
                .begin_update(ThincValue::DocsInput, &ctx)?
        };
        let (loss, d_scores) = self.get_loss(examples, &scores)?;
        let _d_x = bp.apply(d_scores, self.core.model_mut(), ops_arc.as_ref())?;

        if let Some(opt) = sgd {
            self.finish_update(opt)?;
        }
        accumulate_loss(losses, self.core.name(), loss)?;
        Ok(())
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let scores_mat = scores.as_floats2d()?;
        let truths = self.aligned_truth_scores(examples);
        if scores_mat.nrows() != truths.len() || (scores_mat.nrows() > 0 && scores_mat.ncols() != 2)
        {
            return Err(SpacyError::Tensor(format!(
                "SpanFinder::get_loss shape mismatch: scores {:?} vs {} tokens",
                scores_mat.shape(),
                truths.len()
            )));
        }
        let s_slice = scores_mat.as_slice()?;
        let mut d_data = Vec::with_capacity(s_slice.len());
        let mut loss = 0.0_f64;
        for (i, &(ts, te)) in truths.iter().enumerate() {
            let ds = s_slice[i * 2] - f32::from(ts);
            let de = s_slice[i * 2 + 1] - f32::from(te);
            d_data.push(ds);
            d_data.push(de);
            loss += f64::from(ds) * f64::from(ds) + f64::from(de) * f64::from(de);
        }
        let loss = validate_finite_loss(loss, self.core.name())?;
        let d_mat = Floats2d::from_vec(scores_mat.nrows(), 2, d_data)?;
        Ok((loss, ThincValue::Floats2d(d_mat)))
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(&mut self.core, sgd)
    }
}

/// Build the default `SpanFinder` neural model matching upstream `span_finder_default_config`.
pub fn build_default_span_finder_model() -> Result<Model> {
    let embed = multi_hash_embed(
        96,
        vec![AttrId::Orth, AttrId::Prefix, AttrId::Suffix, AttrId::Shape],
        vec![5000, 2000, 1000, 1000],
        false,
    )?;
    let encode = maxout_window_encoder(96, 1, 3, 4)?;
    let t2v = build_tok2vec_model(embed, encode)?;
    let scorer = build_linear_logistic(Some(2), Some(96))?;
    build_span_finder_model(t2v, scorer)
}

fn span_finder_default_config() -> ConfigSection {
    let mut cfg = ConfigSection::new();
    cfg.insert(
        "threshold",
        ConfigValue::Float(f64::from(DEFAULT_SPAN_FINDER_THRESHOLD)),
    );
    cfg.insert(
        "predicted_key",
        ConfigValue::String(String::from(DEFAULT_PREDICTED_KEY)),
    );
    cfg.insert(
        "training_key",
        ConfigValue::String(String::from(DEFAULT_TRAINING_KEY)),
    );
    cfg.insert("min_length", ConfigValue::Int(0));
    cfg.insert("max_length", ConfigValue::Int(0));

    let mut scorer_sec = ConfigSection::new();
    scorer_sec.insert(
        "@scorers",
        ConfigValue::String(String::from("spacy-experimental.span_finder_scorer.v1")),
    );
    scorer_sec.insert(
        "predicted_key",
        ConfigValue::String(String::from(DEFAULT_PREDICTED_KEY)),
    );
    scorer_sec.insert(
        "training_key",
        ConfigValue::String(String::from(DEFAULT_TRAINING_KEY)),
    );
    cfg.insert("scorer", ConfigValue::Section(scorer_sec));

    let mut embed = ConfigSection::new();
    embed.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.MultiHashEmbed.v2")),
    );
    embed.insert("width", ConfigValue::Int(96));
    embed.insert(
        "rows",
        ConfigValue::Array(vec![
            ConfigValue::Int(5000),
            ConfigValue::Int(2000),
            ConfigValue::Int(1000),
            ConfigValue::Int(1000),
        ]),
    );
    embed.insert(
        "attrs",
        ConfigValue::Array(vec![
            ConfigValue::String(String::from("ORTH")),
            ConfigValue::String(String::from("PREFIX")),
            ConfigValue::String(String::from("SUFFIX")),
            ConfigValue::String(String::from("SHAPE")),
        ]),
    );
    embed.insert("include_static_vectors", ConfigValue::Bool(false));

    let mut encode = ConfigSection::new();
    encode.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.MaxoutWindowEncoder.v2")),
    );
    encode.insert("width", ConfigValue::Int(96));
    encode.insert("window_size", ConfigValue::Int(1));
    encode.insert("maxout_pieces", ConfigValue::Int(3));
    encode.insert("depth", ConfigValue::Int(4));

    let mut tok2vec = ConfigSection::new();
    tok2vec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.Tok2Vec.v2")),
    );
    tok2vec.insert("embed", ConfigValue::Section(embed));
    tok2vec.insert("encode", ConfigValue::Section(encode));

    let mut model_scorer = ConfigSection::new();
    model_scorer.insert(
        "@layers",
        ConfigValue::String(String::from("spacy.LinearLogistic.v1")),
    );
    model_scorer.insert("nO", ConfigValue::Int(2));
    model_scorer.insert("nI", ConfigValue::Null);

    let mut model = ConfigSection::new();
    model.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy-experimental.SpanFinder.v1")),
    );
    model.insert("tok2vec", ConfigValue::Section(tok2vec));
    model.insert("scorer", ConfigValue::Section(model_scorer));
    cfg.insert("model", ConfigValue::Section(model));
    cfg
}

/// Default [`FactoryMeta`] for `"experimental_span_finder"`.
#[must_use]
pub fn span_finder_factory_meta() -> FactoryMeta {
    let mut weights = BTreeMap::new();
    weights.insert(format!("span_finder_{DEFAULT_PREDICTED_KEY}_f"), Some(1.0));
    weights.insert(format!("span_finder_{DEFAULT_PREDICTED_KEY}_p"), Some(0.0));
    weights.insert(format!("span_finder_{DEFAULT_PREDICTED_KEY}_r"), Some(0.0));
    FactoryMeta::new("experimental_span_finder")
        .with_assigns(["doc.spans"])
        .with_default_config(span_finder_default_config())
        .with_default_score_weights(weights)
}

/// Register `"experimental_span_finder"` into `registry`.
pub fn register_span_finder_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = span_finder_factory_meta();
    registry.register_factory(
        "experimental_span_finder",
        meta,
        |ctx: &FactoryContext<'_>| {
            let threshold =
                cfg_opt_f32(ctx.pipe_cfg(), "threshold", DEFAULT_SPAN_FINDER_THRESHOLD)?;
            let predicted_key =
                cfg_opt_string(ctx.pipe_cfg(), "predicted_key", DEFAULT_PREDICTED_KEY)?;
            let training_key =
                cfg_opt_string(ctx.pipe_cfg(), "training_key", DEFAULT_TRAINING_KEY)?;
            let min_length = cfg_opt_usize(ctx.pipe_cfg(), "min_length", Some(0))?.unwrap_or(0);
            let max_length = cfg_opt_usize(ctx.pipe_cfg(), "max_length", Some(0))?.unwrap_or(0);
            let model = resolve_component_model(ctx, build_default_span_finder_model)?;
            Ok(Box::new(SpanFinder::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                threshold,
                predicted_key,
                training_key,
                min_length,
                max_length,
                ConfigSection::new(),
            )?))
        },
    )
}

#[cfg(test)]
mod tests {
    use spacy_ml::blank;
    use spacy_ml::models::build_hash_embed_cnn_tok2vec;
    use spacy_ml::thinc::gradcheck::{
        DEFAULT_GRADCHECK_EPS, DEFAULT_GRADCHECK_TOL, check_model_grads,
    };
    use spacy_tensor::CpuOps;
    use spacy_training::optimizer::{AdamConfig, Optimizer};
    use spacy_training::schedule::FloatSchedule;
    use spacy_training::scorer::ScoreValue;

    use super::*;

    #[test]
    fn span_finder_matches_all_7_upstream_alignment_cases() {
        let nlp = blank("en").unwrap();
        type AlignmentCase<'a> = (Vec<&'a str>, Vec<&'a str>, Vec<(u8, u8)>);
        let cases: Vec<AlignmentCase<'_>> = vec![
            (
                vec!["Mon", ".", "-", "June", "16"],
                vec!["Mon.", "-", "June", "16"],
                vec![(0, 0), (0, 0), (0, 0), (1, 1), (0, 0)],
            ),
            (
                vec!["Mon.", "-", "J", "une", "16"],
                vec!["Mon.", "-", "June", "16"],
                vec![(0, 0), (0, 0), (1, 0), (0, 1), (0, 0)],
            ),
            (
                vec!["Mon", ".", "-", "June", "16"],
                vec!["Mon.", "-", "June", "1", "6"],
                vec![(0, 0), (0, 0), (0, 0), (1, 1), (0, 0)],
            ),
            (
                vec!["Mon.", "-J", "un", "e 16"],
                vec!["Mon.", "-", "June", "16"],
                vec![(0, 0), (0, 0), (0, 0), (0, 0)],
            ),
            (
                vec!["Mon.-June", "16"],
                vec!["Mon.", "-", "June", "16"],
                vec![(0, 1), (0, 0)],
            ),
            (
                vec!["Mon.-", "June", "16"],
                vec!["Mon.", "-", "J", "une", "16"],
                vec![(0, 0), (1, 1), (0, 0)],
            ),
            (
                vec!["Mon.-", "June 16"],
                vec!["Mon.", "-", "June", "16"],
                vec![(0, 0), (1, 0)],
            ),
        ];

        let t2v = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
        let scorer = build_linear_logistic(Some(2), Some(8)).unwrap();
        let model = build_span_finder_model(t2v, scorer).unwrap();
        let sf = SpanFinder::new(
            Arc::clone(nlp.vocab()),
            model,
            "span_finder",
            DEFAULT_SPAN_FINDER_THRESHOLD,
            DEFAULT_PREDICTED_KEY,
            "pytest",
            0,
            0,
            ConfigSection::new(),
        )
        .unwrap();

        for (pred_words, ref_words, expected) in cases {
            let pred_spaces = vec![false; pred_words.len()];
            let ref_spaces = vec![false; ref_words.len()];
            let pred =
                Doc::from_words(Arc::clone(nlp.vocab()), &pred_words, Some(&pred_spaces)).unwrap();
            let mut reference =
                Doc::from_words(Arc::clone(nlp.vocab()), &ref_words, Some(&ref_spaces)).unwrap();
            let char_span = reference
                .char_span(5, 9, spacy_core::tokens::doc::AlignmentMode::Strict)
                .unwrap()
                .unwrap();
            let mut g = SpanGroup::new("pytest");
            g.push(SpanRecord::new(char_span.start(), char_span.end()));
            reference.set_span_group("pytest", g).unwrap();

            let ex = Example::new(pred, reference).unwrap();
            let truths = sf.aligned_truth_scores(&[ex]);
            assert_eq!(truths, expected);
        }
    }

    #[test]
    fn span_finder_validates_bounds_converges_and_roundtrips() {
        let nlp = blank("en").unwrap();
        let t2v = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
        let scorer = build_linear_logistic(Some(2), Some(16)).unwrap();
        let model = build_span_finder_model(t2v, scorer).unwrap();

        // Invalid bounds rejected.
        assert!(
            SpanFinder::new(
                Arc::clone(nlp.vocab()),
                model.clone(),
                "sf",
                1.5,
                DEFAULT_PREDICTED_KEY,
                DEFAULT_TRAINING_KEY,
                0,
                0,
                ConfigSection::new()
            )
            .is_err()
        );
        assert!(
            SpanFinder::new(
                Arc::clone(nlp.vocab()),
                model.clone(),
                "sf",
                0.3,
                DEFAULT_PREDICTED_KEY,
                DEFAULT_TRAINING_KEY,
                4,
                2,
                ConfigSection::new()
            )
            .is_err()
        );

        let mut sf = SpanFinder::new(
            Arc::clone(nlp.vocab()),
            model,
            "span_finder",
            0.5,
            DEFAULT_PREDICTED_KEY,
            DEFAULT_TRAINING_KEY,
            1,
            3,
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));

        // Prepare two training examples.
        let mut ref1 = nlp.make_doc("This is an example.").unwrap();
        let mut g1 = SpanGroup::new("sc");
        g1.push(SpanRecord::new(3, 4));
        ref1.set_span_group("sc", g1).unwrap();

        let mut ref2 = nlp.make_doc("This is the second example.").unwrap();
        let mut g2 = SpanGroup::new("sc");
        g2.push(SpanRecord::new(3, 5));
        ref2.set_span_group("sc", g2).unwrap();

        let examples = vec![
            Example::new(nlp.make_doc("This is an example.").unwrap(), ref1).unwrap(),
            Example::new(nlp.make_doc("This is the second example.").unwrap(), ref2).unwrap(),
        ];

        <SpanFinder as TrainableComponent>::initialize(&mut sf, &examples, None, 13).unwrap();

        // Gradcheck on the scorer / flattener architecture.
        let sample_docs = vec![nlp.make_doc("This is an example.").unwrap()];
        let ops = CpuOps::deterministic();
        let ctx = ModelContext::new(&ops, &sample_docs, true);
        let rep = check_model_grads(
            sf.model(),
            &ThincValue::DocsInput,
            &ctx,
            false,
            DEFAULT_GRADCHECK_EPS,
            DEFAULT_GRADCHECK_TOL,
        )
        .unwrap();
        assert!(!rep.param_max_abs_diffs.is_empty());

        let mut opt = Optimizer::adam(AdamConfig {
            learn_rate: FloatSchedule::constant(0.02).unwrap(),
            ..AdamConfig::default()
        })
        .unwrap();
        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for step in 0..80 {
            let mut losses = BTreeMap::new();
            sf.update(&examples, 0.0, Some(&mut opt), Some(&mut losses))
                .unwrap();
            let l = losses["span_finder"];
            if step == 0 {
                first_loss = l;
            }
            last_loss = l;
        }
        assert!(
            last_loss < first_loss * 0.25,
            "loss did not converge: {first_loss} -> {last_loss}"
        );

        // Evaluate after inference.
        let mut eval_exs = Vec::new();
        for eg in &examples {
            let mut pred = nlp.make_doc(eg.reference.text()).unwrap();
            sf.call(&mut pred).unwrap();
            eval_exs.push(Example::new(pred, eg.reference.clone()).unwrap());
        }
        let scores = sf.score(&eval_exs).unwrap();
        assert_eq!(
            scores
                .get("span_finder_span_candidates_f")
                .and_then(ScoreValue::as_f64),
            Some(1.0)
        );

        // Serialization roundtrip + set_threshold.
        sf.set_threshold(0.4).unwrap();
        let bytes = sf.to_bytes(&[]).unwrap();
        let t2v2 = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
        let scorer2 = build_linear_logistic(Some(2), Some(16)).unwrap();
        let model2 = build_span_finder_model(t2v2, scorer2).unwrap();
        let mut loaded = SpanFinder::new(
            Arc::clone(nlp.vocab()),
            model2,
            "span_finder",
            0.3,
            DEFAULT_PREDICTED_KEY,
            DEFAULT_TRAINING_KEY,
            0,
            0,
            ConfigSection::new(),
        )
        .unwrap();
        loaded.from_bytes(&bytes, &[]).unwrap();
        assert!((loaded.threshold() - 0.4).abs() < 1e-6);
        assert_eq!(loaded.min_length(), 1);
        assert_eq!(loaded.max_length(), 3);

        let mut d1 = nlp.make_doc("This is the second example.").unwrap();
        let mut d2 = nlp.make_doc("This is the second example.").unwrap();
        sf.call(&mut d1).unwrap();
        loaded.call(&mut d2).unwrap();
        assert_eq!(
            d1.span_group(DEFAULT_PREDICTED_KEY).unwrap().records(),
            d2.span_group(DEFAULT_PREDICTED_KEY).unwrap().records()
        );
    }
}
