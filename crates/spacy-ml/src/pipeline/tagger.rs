//! `Tagger` neural POS-tagging pipeline component (`"tagger"`) (`DQ-135`).

use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_tensor::{Floats2d, Ops};

use crate::models::{build_hash_embed_cnn_tok2vec, build_tagger_model};
use crate::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, cfg_opt_f32, cfg_opt_string,
    extract_string_labels_from_cfg, resolve_component_model, sync_string_labels_to_cfg,
    validate_non_empty_label,
};
use crate::thinc::model::{Model, ModelContext, ThincValue};

// DD:DQ-135 — Implement Tagger neural pipe with strict label/dim validation, overwrite policy, and exclude serialization.

/// Compute argmax column index of a non-empty `f32` row (lowest index wins ties, rejecting NaN).
pub(crate) fn argmax_f32_row(row: &[f32]) -> Result<usize> {
    if row.is_empty() {
        return Err(SpacyError::Tensor(String::from(
            "cannot compute argmax on empty score row",
        )));
    }
    let mut best_idx = 0usize;
    let mut best_val = row[0];
    if best_val.is_nan() {
        return Err(SpacyError::Tensor(String::from(
            "non-finite NaN score encountered during argmax",
        )));
    }
    for (idx, &v) in row.iter().enumerate().skip(1) {
        if v.is_nan() {
            return Err(SpacyError::Tensor(String::from(
                "non-finite NaN score encountered during argmax",
            )));
        }
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    Ok(best_idx)
}

/// Fine-grained neural part-of-speech tagger (`"tagger"`) (`DQ-135`).
#[derive(Debug, Clone)]
pub struct Tagger {
    core: TrainablePipeCore,
    labels: Vec<String>,
    overwrite: bool,
    neg_prefix: String,
    label_smoothing: f32,
}

impl Tagger {
    /// Construct a new [`Tagger`] component.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        overwrite: bool,
        neg_prefix: impl Into<String>,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        let labels = extract_string_labels_from_cfg(&cfg)?;
        let label_smoothing = cfg_opt_f32(&cfg, "label_smoothing", 0.0)?;
        let neg_prefix = neg_prefix.into();
        cfg.insert("overwrite", ConfigValue::Bool(overwrite));
        cfg.insert("neg_prefix", ConfigValue::String(neg_prefix.clone()));
        cfg.insert(
            "label_smoothing",
            ConfigValue::Float(f64::from(label_smoothing)),
        );
        sync_string_labels_to_cfg(&mut cfg, &labels);
        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            labels,
            overwrite,
            neg_prefix,
            label_smoothing,
        })
    }

    /// Replace the [`Ops`] backend used by this component.
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.core = self.core.with_ops(ops);
        self
    }

    /// Borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core(&self) -> &TrainablePipeCore {
        // DD:DQ-190 — Expose Tagger core and label_smoothing accessors for Layer 7 training.
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Return the configured label smoothing factor (default `0.0`) (`DQ-190`).
    #[must_use]
    pub const fn label_smoothing(&self) -> f32 {
        self.label_smoothing
    }

    /// Update the label smoothing factor and synchronize `cfg` (`DQ-190`).
    pub fn set_label_smoothing(&mut self, label_smoothing: f32) {
        self.label_smoothing = label_smoothing;
        self.core.cfg_mut().insert(
            "label_smoothing",
            ConfigValue::Float(f64::from(label_smoothing)),
        );
    }

    /// Return whether existing `token.tag` values are overwritten during annotation.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Return the configured negative-label prefix (default `"!"`).
    #[must_use]
    pub fn neg_prefix(&self) -> &str {
        &self.neg_prefix
    }

    /// Run lock-free neural prediction returning per-doc argmax label indices.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<Vec<usize>>> {
        let scores = self.predict_scores(docs)?;
        let mut out = Vec::with_capacity(scores.len());
        for mat in &scores {
            let mut doc_preds = Vec::with_capacity(mat.nrows());
            for r in 0..mat.nrows() {
                let row = mat.row(r).ok_or_else(|| {
                    SpacyError::Internal(String::from("tagger score row out of bounds"))
                })?;
                doc_preds.push(argmax_f32_row(row)?);
            }
            out.push(doc_preds);
        }
        Ok(out)
    }

    /// Run lock-free neural prediction returning raw `(doc.len(), n_labels)` score matrices.
    pub fn predict_scores(&self, docs: &[Doc]) -> Result<Vec<Floats2d>> {
        self.core
            .require_labels_and_dim(self.labels.len(), self.labels.len())?;
        self.core.require_initialized()?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let out = self.core.model().predict(ThincValue::DocsInput, &ctx)?;
        let mats = out.into_floats2d_list()?;
        if mats.len() != docs.len() {
            return Err(SpacyError::Tensor(format!(
                "Tagger model returned {} score matrices for {} docs",
                mats.len(),
                docs.len()
            )));
        }
        for (doc, mat) in docs.iter().zip(mats.iter()) {
            if mat.nrows() != doc.len() {
                return Err(SpacyError::Tensor(format!(
                    "Tagger score rows {} do not match doc length {}",
                    mat.nrows(),
                    doc.len()
                )));
            }
            if !doc.is_empty() && mat.ncols() != self.labels.len() {
                return Err(SpacyError::domain(
                    "E143",
                    format!(
                        "Tagger score columns {} do not match label count {}.",
                        mat.ncols(),
                        self.labels.len()
                    ),
                ));
            }
        }
        Ok(mats)
    }

    /// Apply predicted label indices onto `docs` respecting `self.overwrite`.
    pub fn set_annotations(&self, docs: &mut [Doc], guesses: &[Vec<usize>]) -> Result<()> {
        if docs.len() != guesses.len() {
            return Err(SpacyError::Tensor(format!(
                "Tagger.set_annotations batch length mismatch: {} docs vs {} predictions",
                docs.len(),
                guesses.len()
            )));
        }
        for (doc, doc_guesses) in docs.iter_mut().zip(guesses.iter()) {
            if doc.len() != doc_guesses.len() {
                return Err(SpacyError::Tensor(format!(
                    "Tagger.set_annotations doc length {} does not match {} predictions",
                    doc.len(),
                    doc_guesses.len()
                )));
            }
            for (i, &label_idx) in doc_guesses.iter().enumerate() {
                let label = self.labels.get(label_idx).ok_or_else(|| {
                    SpacyError::Tensor(format!(
                        "Tagger predicted label index {label_idx} out of bounds for {} labels",
                        self.labels.len()
                    ))
                })?;
                if let Some(mut tok) = doc.token_mut(i)
                    && (self.overwrite || tok.as_token().tag() == 0)
                {
                    tok.set_tag_str(label)?;
                }
            }
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg = self.core.cfg().clone();
        self.labels = extract_string_labels_from_cfg(&cfg)?;
        self.overwrite = cfg_opt_bool(&cfg, "overwrite", self.overwrite)?;
        self.neg_prefix = cfg_opt_string(&cfg, "neg_prefix", &self.neg_prefix)?;
        self.label_smoothing = cfg_opt_f32(&cfg, "label_smoothing", self.label_smoothing)?;
        for label in &self.labels {
            self.core.vocab().strings().add(label)?;
        }
        Ok(())
    }
}

impl Pipe for Tagger {
    fn name(&self) -> &str {
        self.core.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let guesses = self.predict(docs)?;
        self.set_annotations(docs, &guesses)
    }

    fn is_trainable(&self) -> bool {
        true
    }

    fn labels(&self) -> Vec<String> {
        self.labels.clone()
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

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl TrainablePipe for Tagger {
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

    fn add_label(&mut self, label: &str) -> Result<usize> {
        validate_non_empty_label(label)?;
        if self.labels.iter().any(|existing| existing == label) {
            return Ok(0);
        }
        self.core.vocab().strings().add(label)?;
        self.labels.push(label.to_string());
        sync_string_labels_to_cfg(self.core.cfg_mut(), &self.labels);
        Ok(1)
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        if self.labels.is_empty() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize Tagger '{}' without at least one registered label.",
                    self.core.name()
                ),
            ));
        }
        let n_labels = self.labels.len();
        self.core.model_mut().set_dim("nO", n_labels, true)?;
        if let Ok(sm) = self.core.model_mut().get_ref_mut("softmax") {
            sm.set_dim("nO", n_labels, true)?;
        }
        self.core.initialize_model(seed)
    }
}

/// Default [`FactoryMeta`] for `"tagger"` (`assigns = ["token.tag"]`).
#[must_use]
pub fn tagger_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("overwrite", ConfigValue::Bool(false));
    default_cfg.insert("neg_prefix", ConfigValue::String(String::from("!")));
    default_cfg.insert("label_smoothing", ConfigValue::Float(0.0));

    let mut t2v = ConfigSection::new();
    t2v.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.HashEmbedCNN.v2")),
    );
    t2v.insert("width", ConfigValue::Int(96));
    t2v.insert("depth", ConfigValue::Int(4));
    t2v.insert("embed_size", ConfigValue::Int(2000));
    t2v.insert("window_size", ConfigValue::Int(1));
    t2v.insert("maxout_pieces", ConfigValue::Int(3));
    t2v.insert("subword_features", ConfigValue::Bool(true));
    t2v.insert("pretrained_vectors", ConfigValue::Bool(false));

    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.Tagger.v2")),
    );
    model_sec.insert("nO", ConfigValue::Null);
    model_sec.insert("normalize", ConfigValue::Bool(false));
    model_sec.insert("tok2vec", ConfigValue::Section(t2v));
    default_cfg.insert("model", ConfigValue::Section(model_sec));

    FactoryMeta::new("tagger")
        .with_assigns(["token.tag"])
        .with_default_config(default_cfg)
}

/// Register the `"tagger"` neural factory into `registry`.
pub fn register_tagger_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = tagger_factory_meta();
    registry.register_factory("tagger", meta, |ctx: &FactoryContext<'_>| {
        let overwrite = cfg_opt_bool(ctx.pipe_cfg(), "overwrite", false)?;
        let neg_prefix = cfg_opt_string(ctx.pipe_cfg(), "neg_prefix", "!")?;
        let model = resolve_component_model(ctx, || {
            let t2v = build_hash_embed_cnn_tok2vec(96, 4, 2000, 1, 3, true, false)?;
            build_tagger_model(t2v, None, false)
        })?;
        let mut cfg = ConfigSection::new();
        if let Some(labels_val) = ctx.pipe_cfg().get("labels") {
            cfg.insert("labels", labels_val.clone());
        }
        let label_smoothing = cfg_opt_f32(ctx.pipe_cfg(), "label_smoothing", 0.0)?;
        cfg.insert(
            "label_smoothing",
            ConfigValue::Float(f64::from(label_smoothing)),
        );
        Ok(Box::new(Tagger::new(
            Arc::clone(ctx.vocab()),
            model,
            ctx.name(),
            overwrite,
            neg_prefix,
            cfg,
        )?))
    })
}
