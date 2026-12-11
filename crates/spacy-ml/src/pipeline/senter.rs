//! `Senter` neural sentence boundary detector (`"senter"`) (`DQ-135`).

use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_tensor::{Floats2d, Ops};

use crate::models::{build_hash_embed_cnn_tok2vec, build_tagger_model};
use crate::pipeline::tagger::argmax_f32_row;
use crate::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, resolve_component_model,
    sync_string_labels_to_cfg,
};
use crate::thinc::model::{Model, ModelContext, ThincValue};

// DD:DQ-135 — Implement Senter neural pipe with fixed ["I", "S"] labels and E043 dependency-parse mutation guard.

/// Fixed binary label set for `Senter`: index `0` = inside sentence (`"I"`), index `1` = sentence start (`"S"`).
pub const SENTER_LABELS: [&str; 2] = ["I", "S"];

/// Neural sentence boundary recognizer (`"senter"`) (`DQ-135`).
#[derive(Debug, Clone)]
pub struct Senter {
    core: TrainablePipeCore,
    overwrite: bool,
}

impl Senter {
    /// Construct a new [`Senter`] component with fixed `["I", "S"]` labels.
    pub fn new(
        vocab: Arc<Vocab>,
        mut model: Model,
        name: impl Into<String>,
        overwrite: bool,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        model.set_dim("nO", 2, true)?;
        if let Ok(sm) = model.get_ref_mut("softmax") {
            sm.set_dim("nO", 2, true)?;
        }
        cfg.insert("overwrite", ConfigValue::Bool(overwrite));
        let fixed: Vec<String> = SENTER_LABELS.iter().map(|s| (*s).to_string()).collect();
        sync_string_labels_to_cfg(&mut cfg, &fixed);
        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            overwrite,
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
        // DD:DQ-190 — Expose Senter core accessors for Layer 7 training.
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Return whether existing `token.sent_start` annotations are overwritten.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Run lock-free neural prediction returning per-doc argmax indices (`0 = "I"`, `1 = "S"`).
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<Vec<usize>>> {
        let scores = self.predict_scores(docs)?;
        let mut out = Vec::with_capacity(scores.len());
        for mat in &scores {
            let mut doc_preds = Vec::with_capacity(mat.nrows());
            for r in 0..mat.nrows() {
                let row = mat.row(r).ok_or_else(|| {
                    SpacyError::Internal(String::from("senter score row out of bounds"))
                })?;
                doc_preds.push(argmax_f32_row(row)?);
            }
            out.push(doc_preds);
        }
        Ok(out)
    }

    /// Run lock-free neural prediction returning raw `(doc.len(), 2)` score matrices.
    pub fn predict_scores(&self, docs: &[Doc]) -> Result<Vec<Floats2d>> {
        self.core.require_labels_and_dim(2, 2)?;
        self.core.require_initialized()?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let out = self.core.model().predict(ThincValue::DocsInput, &ctx)?;
        let mats = out.into_floats2d_list()?;
        if mats.len() != docs.len() {
            return Err(SpacyError::Tensor(format!(
                "Senter model returned {} score matrices for {} docs",
                mats.len(),
                docs.len()
            )));
        }
        for (doc, mat) in docs.iter().zip(mats.iter()) {
            if mat.nrows() != doc.len() {
                return Err(SpacyError::Tensor(format!(
                    "Senter score rows {} do not match doc length {}",
                    mat.nrows(),
                    doc.len()
                )));
            }
            if !doc.is_empty() && mat.ncols() != 2 {
                return Err(SpacyError::domain(
                    "E143",
                    format!(
                        "Senter score columns {} do not match fixed nO=2.",
                        mat.ncols()
                    ),
                ));
            }
        }
        Ok(mats)
    }

    /// Write predicted sentence start markers onto `docs`, enforcing `E043` if `DEP` is set (`DQ-135`).
    pub fn set_annotations(&self, docs: &mut [Doc], guesses: &[Vec<usize>]) -> Result<()> {
        if docs.len() != guesses.len() {
            return Err(SpacyError::Tensor(format!(
                "Senter.set_annotations batch length mismatch: {} docs vs {} predictions",
                docs.len(),
                guesses.len()
            )));
        }
        for (doc, doc_guesses) in docs.iter_mut().zip(guesses.iter()) {
            if doc.len() != doc_guesses.len() {
                return Err(SpacyError::Tensor(format!(
                    "Senter.set_annotations doc length {} does not match {} predictions",
                    doc.len(),
                    doc_guesses.len()
                )));
            }
            if doc.is_empty() {
                continue;
            }
            if doc.has_annotation(AttrId::Dep) {
                if self.overwrite {
                    return Err(SpacyError::domain(
                        "E043",
                        "Refusing to write to token.sent_start if its document is parsed, because this may cause inconsistent state.",
                    ));
                }
                // Even when overwrite == false, writing to an unset sent_start on a parsed doc triggers E043.
                return Err(SpacyError::domain(
                    "E043",
                    "Refusing to write to token.sent_start if its document is parsed, because this may cause inconsistent state.",
                ));
            }
            for (i, &label_idx) in doc_guesses.iter().enumerate() {
                let is_start = match label_idx {
                    0 => false,
                    1 => true,
                    other => {
                        return Err(SpacyError::Tensor(format!(
                            "Senter predicted out-of-range label index {other} (expected 0 or 1)"
                        )));
                    }
                };
                if let Some(mut tok) = doc.token_mut(i)
                    && (self.overwrite || tok.as_token().is_sent_start().is_none())
                {
                    // Upstream spaCy: token 0 always starts a sentence; subsequent tokens follow prediction.
                    let value = if i == 0 { true } else { is_start };
                    tok.set_sent_start(Some(value))?;
                }
            }
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        self.overwrite = cfg_opt_bool(self.core.cfg(), "overwrite", self.overwrite)?;
        Ok(())
    }
}

impl Pipe for Senter {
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
        SENTER_LABELS.iter().map(|s| (*s).to_string()).collect()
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

impl TrainablePipe for Senter {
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

    fn add_label(&mut self, _label: &str) -> Result<usize> {
        Err(SpacyError::domain(
            "E922",
            "Senter uses fixed binary labels [\"I\", \"S\"] and does not accept new labels.",
        ))
    }

    fn is_resizable(&self) -> bool {
        false
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        self.core.model_mut().set_dim("nO", 2, true)?;
        if let Ok(sm) = self.core.model_mut().get_ref_mut("softmax") {
            sm.set_dim("nO", 2, true)?;
        }
        self.core.initialize_model(seed)
    }
}

/// Default [`FactoryMeta`] for `"senter"` (`assigns = ["token.is_sent_start"]`).
#[must_use]
pub fn senter_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("overwrite", ConfigValue::Bool(false));

    let mut t2v = ConfigSection::new();
    t2v.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.HashEmbedCNN.v2")),
    );
    t2v.insert("width", ConfigValue::Int(12));
    t2v.insert("depth", ConfigValue::Int(1));
    t2v.insert("embed_size", ConfigValue::Int(2000));
    t2v.insert("window_size", ConfigValue::Int(1));
    t2v.insert("maxout_pieces", ConfigValue::Int(2));
    t2v.insert("subword_features", ConfigValue::Bool(true));
    t2v.insert("pretrained_vectors", ConfigValue::Bool(false));

    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.Tagger.v2")),
    );
    model_sec.insert("nO", ConfigValue::Int(2));
    model_sec.insert("normalize", ConfigValue::Bool(false));
    model_sec.insert("tok2vec", ConfigValue::Section(t2v));
    default_cfg.insert("model", ConfigValue::Section(model_sec));

    FactoryMeta::new("senter")
        .with_assigns(["token.is_sent_start"])
        .with_default_config(default_cfg)
}

/// Register the `"senter"` neural factory into `registry`.
pub fn register_senter_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = senter_factory_meta();
    registry.register_factory("senter", meta, |ctx: &FactoryContext<'_>| {
        let overwrite = cfg_opt_bool(ctx.pipe_cfg(), "overwrite", false)?;
        let model = resolve_component_model(ctx, || {
            let t2v = build_hash_embed_cnn_tok2vec(12, 1, 2000, 1, 2, true, false)?;
            build_tagger_model(t2v, Some(2), false)
        })?;
        Ok(Box::new(Senter::new(
            Arc::clone(ctx.vocab()),
            model,
            ctx.name(),
            overwrite,
            ConfigSection::new(),
        )?))
    })
}
