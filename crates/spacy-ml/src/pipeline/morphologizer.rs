//! `Morphologizer` neural morphological analyzer and coarse POS tagger (`"morphologizer"`) (`DQ-135`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::morphology::{dict_to_feats, feats_to_dict};
use spacy_core::parts_of_speech::Pos;
use spacy_core::symbols;
use spacy_core::tokens::doc::Doc;
use spacy_core::typedefs::HashId;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_tensor::{Floats2d, Ops};

use crate::models::{
    build_tagger_model, build_tok2vec_model, character_embed, maxout_window_encoder,
};
use crate::pipeline::tagger::argmax_f32_row;
use crate::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, cfg_opt_f32, extract_string_labels_from_cfg,
    resolve_component_model, sync_string_labels_to_cfg, validate_non_empty_label,
};
use crate::thinc::model::{Model, ModelContext, ThincValue};

// DD:DQ-135 — Implement Morphologizer integrating Vocab::morphology, POS extraction, and overwrite/extend policies.

const POS_FIELD: &str = "POS";

/// Split a morphologizer label string (e.g. `"Number=Sing|POS=NOUN"`, `"_"`, or `"Case=Nom"`)
/// into `(optional_pos, normalized_morph_feats_string)`.
fn parse_morphologizer_label(label: &str) -> Result<(Pos, String)> {
    let mut map = feats_to_dict(label)?;
    let pos = if let Some(pos_str) = map.remove(POS_FIELD) {
        Pos::from_name(&pos_str).ok_or_else(|| {
            SpacyError::InvalidInput(format!(
                "Morphologizer label '{label}' contains unknown POS tag '{pos_str}'"
            ))
        })?
    } else {
        Pos::NoTag
    };
    let morph_str = dict_to_feats(&map)?;
    Ok((pos, morph_str))
}

/// Neural morphological feature and coarse universal POS tagger (`"morphologizer"`) (`DQ-135`).
#[derive(Debug, Clone)]
pub struct Morphologizer {
    core: TrainablePipeCore,
    labels: Vec<String>,
    labels_morph: BTreeMap<String, HashId>,
    labels_pos: BTreeMap<String, Pos>,
    overwrite: bool,
    extend: bool,
    label_smoothing: f32,
}

impl Morphologizer {
    /// Construct a new [`Morphologizer`] component.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        overwrite: bool,
        extend: bool,
        label_smoothing: f32,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        let initial_labels = extract_string_labels_from_cfg(&cfg)?;
        cfg.insert("overwrite", ConfigValue::Bool(overwrite));
        cfg.insert("extend", ConfigValue::Bool(extend));
        cfg.insert(
            "label_smoothing",
            ConfigValue::Float(f64::from(label_smoothing)),
        );
        sync_string_labels_to_cfg(&mut cfg, &initial_labels);

        let mut comp = Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            labels: Vec::new(),
            labels_morph: BTreeMap::new(),
            labels_pos: BTreeMap::new(),
            overwrite,
            extend,
            label_smoothing,
        };
        for label in initial_labels {
            comp.register_label_internal(&label)?;
        }
        Ok(comp)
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
        // DD:DQ-190 — Expose Morphologizer core accessors for Layer 7 training.
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Return whether existing `token.morph` and `token.pos` are overwritten.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Return whether predicted features extend existing `token.morph` when `overwrite == false`.
    #[must_use]
    pub const fn extend(&self) -> bool {
        self.extend
    }

    /// Return the configured label smoothing factor.
    #[must_use]
    pub const fn label_smoothing(&self) -> f32 {
        self.label_smoothing
    }

    /// Return the map from full label string to interned `Vocab::morphology` [`HashId`].
    #[must_use]
    pub fn labels_morph(&self) -> &BTreeMap<String, HashId> {
        &self.labels_morph
    }

    /// Return the map from full label string to parsed universal [`Pos`].
    #[must_use]
    pub fn labels_pos(&self) -> &BTreeMap<String, Pos> {
        &self.labels_pos
    }

    fn register_label_internal(&mut self, label: &str) -> Result<usize> {
        validate_non_empty_label(label)?;
        let (pos, morph_feats) = parse_morphologizer_label(label)?;
        // Normalize canonical label string (sorted FEATS + optional POS).
        let mut full_map = feats_to_dict(&morph_feats)?;
        if pos != Pos::NoTag {
            full_map.insert(String::from(POS_FIELD), pos.as_str().to_string());
        }
        let canonical = if full_map.is_empty() {
            String::from("_")
        } else {
            dict_to_feats(&full_map)?
        };
        if self.labels.iter().any(|existing| existing == &canonical) {
            return Ok(0);
        }
        let morph_id = self.core.vocab().morphology().add(&morph_feats)?;
        self.core.vocab().strings().add(&canonical)?;
        self.labels_morph.insert(canonical.clone(), morph_id);
        self.labels_pos.insert(canonical.clone(), pos);
        self.labels.push(canonical);
        sync_string_labels_to_cfg(self.core.cfg_mut(), &self.labels);
        Ok(1)
    }

    /// Run lock-free neural prediction returning per-doc argmax label indices.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<Vec<usize>>> {
        let scores = self.predict_scores(docs)?;
        let mut out = Vec::with_capacity(scores.len());
        for mat in &scores {
            let mut doc_preds = Vec::with_capacity(mat.nrows());
            for r in 0..mat.nrows() {
                let row = mat.row(r).ok_or_else(|| {
                    SpacyError::Internal(String::from("morphologizer score row out of bounds"))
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
                "Morphologizer model returned {} score matrices for {} docs",
                mats.len(),
                docs.len()
            )));
        }
        for (doc, mat) in docs.iter().zip(mats.iter()) {
            if mat.nrows() != doc.len() {
                return Err(SpacyError::Tensor(format!(
                    "Morphologizer score rows {} do not match doc length {}",
                    mat.nrows(),
                    doc.len()
                )));
            }
            if !doc.is_empty() && mat.ncols() != self.labels.len() {
                return Err(SpacyError::domain(
                    "E143",
                    format!(
                        "Morphologizer score columns {} do not match label count {}.",
                        mat.ncols(),
                        self.labels.len()
                    ),
                ));
            }
        }
        Ok(mats)
    }

    /// Apply predicted morphological features and POS tags onto `docs` respecting `overwrite`/`extend`.
    pub fn set_annotations(&self, docs: &mut [Doc], guesses: &[Vec<usize>]) -> Result<()> {
        if docs.len() != guesses.len() {
            return Err(SpacyError::Tensor(format!(
                "Morphologizer.set_annotations batch length mismatch: {} docs vs {} predictions",
                docs.len(),
                guesses.len()
            )));
        }
        for (doc, doc_guesses) in docs.iter_mut().zip(guesses.iter()) {
            if doc.len() != doc_guesses.len() {
                return Err(SpacyError::Tensor(format!(
                    "Morphologizer.set_annotations doc length {} does not match {} predictions",
                    doc.len(),
                    doc_guesses.len()
                )));
            }
            for (i, &label_idx) in doc_guesses.iter().enumerate() {
                let label = self.labels.get(label_idx).ok_or_else(|| {
                    SpacyError::Tensor(format!(
                        "Morphologizer predicted label index {label_idx} out of bounds for {} labels",
                        self.labels.len()
                    ))
                })?;
                let pred_morph_id = self
                    .labels_morph
                    .get(label)
                    .copied()
                    .unwrap_or(symbols::UNDERSCORE);
                let pred_pos = self.labels_pos.get(label).copied().unwrap_or(Pos::NoTag);

                let existing_morph_id = doc.get(i).map(|t| t.morph_id()).unwrap_or(0);
                let existing_pos = doc.get(i).map(|t| t.pos()).unwrap_or(Pos::NoTag);

                // Compute merged morph ID if needed (before borrowing token_mut).
                let target_morph_id = if self.overwrite || existing_morph_id == 0 {
                    Some(pred_morph_id)
                } else if self.extend {
                    let existing_pairs = doc.vocab().morphology().get(existing_morph_id)?;
                    let pred_pairs = doc.vocab().morphology().get(pred_morph_id)?;
                    let mut merged = BTreeMap::new();
                    for (k, v) in pred_pairs {
                        merged.insert(k, v);
                    }
                    // Existing annotations take precedence over predicted ones on extend without overwrite.
                    for (k, v) in existing_pairs {
                        merged.insert(k, v);
                    }
                    let merged_id = doc.vocab().morphology().add_map(&merged)?;
                    Some(merged_id)
                } else {
                    None
                };

                if let Some(mut tok) = doc.token_mut(i) {
                    if let Some(mid) = target_morph_id {
                        tok.set_morph(mid)?;
                    }
                    if pred_pos != Pos::NoTag && (self.overwrite || existing_pos == Pos::NoTag) {
                        tok.set_pos(pred_pos);
                    }
                }
            }
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg = self.core.cfg().clone();
        self.overwrite = cfg_opt_bool(&cfg, "overwrite", self.overwrite)?;
        self.extend = cfg_opt_bool(&cfg, "extend", self.extend)?;
        self.label_smoothing = cfg_opt_f32(&cfg, "label_smoothing", self.label_smoothing)?;
        let raw_labels = extract_string_labels_from_cfg(&cfg)?;
        self.labels.clear();
        self.labels_morph.clear();
        self.labels_pos.clear();
        for label in raw_labels {
            self.register_label_internal(&label)?;
        }
        Ok(())
    }
}

impl Pipe for Morphologizer {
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

impl TrainablePipe for Morphologizer {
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
        self.register_label_internal(label)
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        if self.labels.is_empty() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize Morphologizer '{}' without at least one registered label.",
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

/// Default [`FactoryMeta`] for `"morphologizer"` (`assigns = ["token.morph", "token.pos"]`,
/// default model using `spacy.CharacterEmbed.v2` + `spacy.MaxoutWindowEncoder.v2`).
#[must_use]
pub fn morphologizer_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("overwrite", ConfigValue::Bool(true));
    default_cfg.insert("extend", ConfigValue::Bool(false));
    default_cfg.insert("label_smoothing", ConfigValue::Float(0.05));

    let mut embed_sec = ConfigSection::new();
    embed_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.CharacterEmbed.v2")),
    );
    embed_sec.insert("width", ConfigValue::Int(128));
    embed_sec.insert("rows", ConfigValue::Int(7000));
    embed_sec.insert("nM", ConfigValue::Int(64));
    embed_sec.insert("nC", ConfigValue::Int(8));
    embed_sec.insert("include_static_vectors", ConfigValue::Bool(false));

    let mut encode_sec = ConfigSection::new();
    encode_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.MaxoutWindowEncoder.v2")),
    );
    encode_sec.insert("width", ConfigValue::Int(128));
    encode_sec.insert("depth", ConfigValue::Int(4));
    encode_sec.insert("window_size", ConfigValue::Int(1));
    encode_sec.insert("maxout_pieces", ConfigValue::Int(3));

    let mut t2v_sec = ConfigSection::new();
    t2v_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.Tok2Vec.v2")),
    );
    t2v_sec.insert("embed", ConfigValue::Section(embed_sec));
    t2v_sec.insert("encode", ConfigValue::Section(encode_sec));

    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.Tagger.v2")),
    );
    model_sec.insert("nO", ConfigValue::Null);
    model_sec.insert("normalize", ConfigValue::Bool(false));
    model_sec.insert("tok2vec", ConfigValue::Section(t2v_sec));
    default_cfg.insert("model", ConfigValue::Section(model_sec));

    FactoryMeta::new("morphologizer")
        .with_assigns(["token.morph", "token.pos"])
        .with_default_config(default_cfg)
}

/// Register the `"morphologizer"` neural factory into `registry`.
pub fn register_morphologizer_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = morphologizer_factory_meta();
    registry.register_factory("morphologizer", meta, |ctx: &FactoryContext<'_>| {
        let overwrite = cfg_opt_bool(ctx.pipe_cfg(), "overwrite", true)?;
        let extend = cfg_opt_bool(ctx.pipe_cfg(), "extend", false)?;
        let label_smoothing = cfg_opt_f32(ctx.pipe_cfg(), "label_smoothing", 0.05)?;
        let model = resolve_component_model(ctx, || {
            let embed = character_embed(128, 7000, 64, 8, false, AttrId::Lower)?;
            let encode = maxout_window_encoder(128, 1, 3, 4)?;
            let t2v = build_tok2vec_model(embed, encode)?;
            build_tagger_model(t2v, None, false)
        })?;
        let mut cfg = ConfigSection::new();
        if let Some(labels_val) = ctx.pipe_cfg().get("labels") {
            cfg.insert("labels", labels_val.clone());
        }
        Ok(Box::new(Morphologizer::new(
            Arc::clone(ctx.vocab()),
            model,
            ctx.name(),
            overwrite,
            extend,
            label_smoothing,
            cfg,
        )?))
    })
}
