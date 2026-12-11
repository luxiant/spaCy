//! `TextCategorizer` neural document classification component (`"textcat"`, `"textcat_multilabel"`) (`DQ-136`).

use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_tensor::{Floats2d, Ops};

use crate::models::{
    build_bow_text_classifier, build_hash_embed_cnn_tok2vec, build_text_classifier_v2,
};
use crate::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, cfg_opt_f32, extract_string_labels_from_cfg,
    resolve_component_model, sync_string_labels_to_cfg, validate_non_empty_label,
};
use crate::thinc::layers::resize_layer_output;
use crate::thinc::model::{Model, ModelContext, ThincValue};

// DD:DQ-136 — Implement TextCategorizer supporting exclusive (textcat) and multi-label (textcat_multilabel) classification with E867 validation.

/// Neural document-level text classifier (`"textcat"` and `"textcat_multilabel"`) (`DQ-136`).
#[derive(Debug, Clone)]
pub struct TextCategorizer {
    core: TrainablePipeCore,
    labels: Vec<String>,
    exclusive_classes: bool,
    threshold: f32,
    positive_label: Option<String>,
}

impl TextCategorizer {
    /// Construct a new [`TextCategorizer`] component.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        exclusive_classes: bool,
        threshold: f32,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        let labels = extract_string_labels_from_cfg(&cfg)?;
        let positive_label = match cfg.get("positive_label") {
            None | Some(ConfigValue::Null) => None,
            Some(ConfigValue::String(s)) => Some(s.clone()),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string or null for 'positive_label', got {other:?}"
                )));
            }
        };
        cfg.insert("exclusive_classes", ConfigValue::Bool(exclusive_classes));
        cfg.insert("threshold", ConfigValue::Float(f64::from(threshold)));
        cfg.insert(
            "positive_label",
            match &positive_label {
                Some(s) => ConfigValue::String(s.clone()),
                None => ConfigValue::Null,
            },
        );
        sync_string_labels_to_cfg(&mut cfg, &labels);
        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            labels,
            exclusive_classes,
            threshold,
            positive_label,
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
        // DD:DQ-190 — Expose TextCategorizer core and positive_label accessors for Layer 7 training and scoring.
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Return the optional positive label used for binary exclusive textcat scoring (`DQ-190`).
    #[must_use]
    pub fn positive_label(&self) -> Option<&str> {
        self.positive_label.as_deref()
    }

    /// Update `positive_label` and synchronize `cfg` (`DQ-190`).
    pub fn set_positive_label(&mut self, positive_label: Option<String>) -> Result<()> {
        if let Some(ref lbl) = positive_label {
            validate_non_empty_label(lbl)?;
        }
        self.positive_label = positive_label.clone();
        self.core.cfg_mut().insert(
            "positive_label",
            match positive_label {
                Some(s) => ConfigValue::String(s),
                None => ConfigValue::Null,
            },
        );
        Ok(())
    }

    /// Return whether classes are mutually exclusive (`true` for `"textcat"`, `false` for `"textcat_multilabel"`).
    #[must_use]
    pub const fn exclusive_classes(&self) -> bool {
        self.exclusive_classes
    }

    /// Return the configured classification score threshold (default `0.5`).
    #[must_use]
    pub const fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Update the classification score threshold in both the cached field and component `cfg`.
    pub fn set_threshold(&mut self, threshold: f32) -> Result<()> {
        if !threshold.is_finite() {
            return Err(SpacyError::InvalidInput(format!(
                "TextCategorizer threshold must be finite, got {threshold}."
            )));
        }
        self.threshold = threshold;
        self.core
            .cfg_mut()
            .insert("threshold", ConfigValue::Float(f64::from(threshold)));
        Ok(())
    }

    fn validate_exclusive_label_count(&self) -> Result<()> {
        if self.exclusive_classes && self.labels.len() < 2 {
            return Err(SpacyError::domain(
                "E867",
                format!(
                    "Exclusive textcat component '{}' requires at least 2 labels, got {}.",
                    self.core.name(),
                    self.labels.len()
                ),
            ));
        }
        Ok(())
    }

    /// Run lock-free neural prediction returning a `(docs.len(), n_labels)` score matrix.
    pub fn predict(&self, docs: &[Doc]) -> Result<Floats2d> {
        self.validate_exclusive_label_count()?;
        self.core
            .require_labels_and_dim(self.labels.len(), self.labels.len())?;
        self.core.require_initialized()?;
        if docs.is_empty() {
            return Floats2d::zeros(0, self.labels.len());
        }
        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let out = self.core.model().predict(ThincValue::DocsInput, &ctx)?;
        let mat = out.into_floats2d()?;
        if mat.nrows() != docs.len() {
            return Err(SpacyError::Tensor(format!(
                "TextCategorizer output rows {} do not match batch size {}",
                mat.nrows(),
                docs.len()
            )));
        }
        if mat.ncols() != self.labels.len() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "TextCategorizer output columns {} do not match label count {}.",
                    mat.ncols(),
                    self.labels.len()
                ),
            ));
        }
        Ok(mat)
    }

    /// Write predicted category probabilities into each `doc.cats_mut()`.
    pub fn set_annotations(&self, docs: &mut [Doc], scores: &Floats2d) -> Result<()> {
        if scores.nrows() != docs.len() {
            return Err(SpacyError::Tensor(format!(
                "TextCategorizer.set_annotations row count {} does not match {} docs",
                scores.nrows(),
                docs.len()
            )));
        }
        if !docs.is_empty() && scores.ncols() != self.labels.len() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "TextCategorizer.set_annotations column count {} does not match {} labels.",
                    scores.ncols(),
                    self.labels.len()
                ),
            ));
        }
        for (i, doc) in docs.iter_mut().enumerate() {
            let row = scores.row(i).ok_or_else(|| {
                SpacyError::Internal(String::from("textcat score row out of bounds"))
            })?;
            let cats = doc.cats_mut();
            for (j, label) in self.labels.iter().enumerate() {
                let v = row[j];
                if !v.is_finite() {
                    return Err(SpacyError::Tensor(format!(
                        "TextCategorizer produced non-finite score {v} for label '{label}'"
                    )));
                }
                cats.insert(label.clone(), f64::from(v));
            }
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg = self.core.cfg().clone();
        self.labels = extract_string_labels_from_cfg(&cfg)?;
        self.exclusive_classes = cfg_opt_bool(&cfg, "exclusive_classes", self.exclusive_classes)?;
        self.threshold = cfg_opt_f32(&cfg, "threshold", self.threshold)?;
        self.positive_label = match cfg.get("positive_label") {
            None | Some(ConfigValue::Null) => None,
            Some(ConfigValue::String(s)) => Some(s.clone()),
            Some(other) => {
                return Err(SpacyError::Config(format!(
                    "expected string or null for 'positive_label', got {other:?}"
                )));
            }
        };
        Ok(())
    }
}

impl Pipe for TextCategorizer {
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

impl TrainablePipe for TextCategorizer {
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
        self.labels.push(label.to_string());
        let new_n_o = self.labels.len();
        sync_string_labels_to_cfg(self.core.cfg_mut(), &self.labels);
        // Resize linear_model sub-branch if present (e.g. TextCatEnsemble.v2).
        if let Ok(lin_model) = self.core.model_mut().get_ref_mut("linear_model") {
            if let Ok(lin_out) = lin_model.get_ref_mut("output_layer") {
                let has_params = lin_out.params.values().any(Option::is_some);
                if has_params {
                    resize_layer_output(lin_out, new_n_o, 0.0)?;
                } else {
                    lin_out.set_dim("nO", new_n_o, true)?;
                }
            }
            lin_model.set_dim("nO", new_n_o, true)?;
        }
        // Resize output layer if parameters were already allocated.
        if let Ok(out_layer) = self.core.model_mut().get_ref_mut("output_layer") {
            let has_params = out_layer.params.values().any(Option::is_some);
            if has_params {
                resize_layer_output(out_layer, new_n_o, 0.0)?;
            } else {
                out_layer.set_dim("nO", new_n_o, true)?;
            }
        }
        self.core.model_mut().set_dim("nO", new_n_o, true)?;
        Ok(1)
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        self.validate_exclusive_label_count()?;
        if self.labels.is_empty() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize TextCategorizer '{}' without at least one registered label.",
                    self.core.name()
                ),
            ));
        }
        let n_labels = self.labels.len();
        self.core.model_mut().set_dim("nO", n_labels, true)?;
        if let Ok(lin_model) = self.core.model_mut().get_ref_mut("linear_model") {
            lin_model.set_dim("nO", n_labels, true)?;
            if let Ok(lin_out) = lin_model.get_ref_mut("output_layer") {
                lin_out.set_dim("nO", n_labels, true)?;
            }
        }
        if let Ok(out_layer) = self.core.model_mut().get_ref_mut("output_layer") {
            out_layer.set_dim("nO", n_labels, true)?;
        }
        self.core.initialize_model(seed)
    }
}

/// Default [`FactoryMeta`] for `"textcat"` (`exclusive_classes = true`, `TextCatEnsemble.v2`).
#[must_use]
pub fn textcat_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("threshold", ConfigValue::Float(0.5));

    let mut t2v = ConfigSection::new();
    t2v.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.HashEmbedCNN.v2")),
    );
    t2v.insert("width", ConfigValue::Int(64));
    t2v.insert("depth", ConfigValue::Int(2));
    t2v.insert("embed_size", ConfigValue::Int(2000));
    t2v.insert("window_size", ConfigValue::Int(1));
    t2v.insert("maxout_pieces", ConfigValue::Int(3));
    t2v.insert("subword_features", ConfigValue::Bool(true));
    t2v.insert("pretrained_vectors", ConfigValue::Bool(false));

    let mut linear_sec = ConfigSection::new();
    linear_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.TextCatBOW.v3")),
    );
    linear_sec.insert("exclusive_classes", ConfigValue::Bool(true));
    linear_sec.insert("ngram_size", ConfigValue::Int(1));
    linear_sec.insert("no_output_layer", ConfigValue::Bool(false));
    linear_sec.insert("length", ConfigValue::Int(262_144));

    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.TextCatEnsemble.v2")),
    );
    model_sec.insert("nO", ConfigValue::Null);
    model_sec.insert("exclusive_classes", ConfigValue::Bool(true));
    model_sec.insert("tok2vec", ConfigValue::Section(t2v));
    model_sec.insert("linear_model", ConfigValue::Section(linear_sec));
    default_cfg.insert("model", ConfigValue::Section(model_sec));

    FactoryMeta::new("textcat")
        .with_assigns(["doc.cats"])
        .with_default_config(default_cfg)
}

/// Default [`FactoryMeta`] for `"textcat_multilabel"` (`exclusive_classes = false`, `TextCatBOW.v3`).
#[must_use]
pub fn textcat_multilabel_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("threshold", ConfigValue::Float(0.5));

    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.TextCatBOW.v3")),
    );
    model_sec.insert("exclusive_classes", ConfigValue::Bool(false));
    model_sec.insert("ngram_size", ConfigValue::Int(1));
    model_sec.insert("no_output_layer", ConfigValue::Bool(false));
    model_sec.insert("length", ConfigValue::Int(262_144));
    default_cfg.insert("model", ConfigValue::Section(model_sec));

    FactoryMeta::new("textcat_multilabel")
        .with_assigns(["doc.cats"])
        .with_default_config(default_cfg)
}

/// Register both `"textcat"` and `"textcat_multilabel"` neural factories into `registry`.
pub fn register_textcat_factories(registry: &mut FactoryRegistry) -> Result<()> {
    if !registry.has_factory("textcat") {
        let meta = textcat_factory_meta();
        registry.register_factory("textcat", meta, |ctx: &FactoryContext<'_>| {
            let threshold = cfg_opt_f32(ctx.pipe_cfg(), "threshold", 0.5)?;
            let model = resolve_component_model(ctx, || {
                let t2v = build_hash_embed_cnn_tok2vec(64, 2, 2000, 1, 3, true, false)?;
                let lin = build_bow_text_classifier(true, 1, false, None, 262_144)?;
                build_text_classifier_v2(t2v, lin, None, true)
            })?;
            let mut cfg = ConfigSection::new();
            if let Some(labels_val) = ctx.pipe_cfg().get("labels") {
                cfg.insert("labels", labels_val.clone());
            }
            Ok(Box::new(TextCategorizer::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                true,
                threshold,
                cfg,
            )?))
        })?;
    }

    if !registry.has_factory("textcat_multilabel") {
        let meta = textcat_multilabel_factory_meta();
        registry.register_factory("textcat_multilabel", meta, |ctx: &FactoryContext<'_>| {
            let threshold = cfg_opt_f32(ctx.pipe_cfg(), "threshold", 0.5)?;
            let model = resolve_component_model(ctx, || {
                build_bow_text_classifier(false, 1, false, None, 262_144)
            })?;
            let mut cfg = ConfigSection::new();
            if let Some(labels_val) = ctx.pipe_cfg().get("labels") {
                cfg.insert("labels", labels_val.clone());
            }
            Ok(Box::new(TextCategorizer::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                false,
                threshold,
                cfg,
            )?))
        })?;
    }

    Ok(())
}
