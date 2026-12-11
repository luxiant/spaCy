//! `EditTreeLemmatizer` neural lemmatization component (`"trainable_lemmatizer"`) (`DQ-138`).

use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_tensor::{Floats2d, Ops};

use crate::models::{EditTrees, build_edit_tree_lemmatizer_model, build_hash_embed_cnn_tok2vec};
use crate::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, cfg_opt_string, cfg_opt_usize,
    resolve_component_model,
};
use crate::thinc::model::{Model, ModelContext, ThincValue};

// DD:DQ-138 — Implement EditTreeLemmatizer ("trainable_lemmatizer") with EditTrees table, integer cfg["labels"], top_k candidate fallback, and "trees" serialization.

fn extract_u32_labels_from_cfg(cfg: &ConfigSection) -> Result<Vec<u32>> {
    match cfg.get("labels") {
        None | Some(ConfigValue::Null) => Ok(Vec::new()),
        Some(ConfigValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ConfigValue::Int(v) if *v >= 0 && *v <= i64::from(u32::MAX) => {
                        out.push(*v as u32);
                    }
                    other => {
                        return Err(SpacyError::domain(
                            "E187",
                            format!(
                                "EditTreeLemmatizer cfg['labels'] expects non-negative u32 integers, got {other:?}."
                            ),
                        ));
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(SpacyError::domain(
            "E187",
            format!("EditTreeLemmatizer cfg['labels'] expects an array, got {other:?}."),
        )),
    }
}

fn sync_u32_labels_to_cfg(cfg: &mut ConfigSection, tree_labels: &[u32]) {
    let arr = tree_labels
        .iter()
        .map(|&id| ConfigValue::Int(i64::from(id)))
        .collect();
    cfg.insert("labels", ConfigValue::Array(arr));
}

/// Neural edit-tree lemmatizer (`"trainable_lemmatizer"`) (`DQ-138`).
#[derive(Debug, Clone)]
pub struct EditTreeLemmatizer {
    core: TrainablePipeCore,
    trees: EditTrees,
    tree_labels: Vec<u32>,
    overwrite: bool,
    top_k: usize,
    backoff: String,
    min_tree_freq: usize,
}

impl EditTreeLemmatizer {
    /// Construct a new [`EditTreeLemmatizer`] component.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        overwrite: bool,
        top_k: usize,
        backoff: impl Into<String>,
        min_tree_freq: usize,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        if top_k == 0 {
            return Err(SpacyError::InvalidInput(String::from(
                "EditTreeLemmatizer top_k must be at least 1",
            )));
        }
        let tree_labels = extract_u32_labels_from_cfg(&cfg)?;
        let backoff = backoff.into();
        cfg.insert("overwrite", ConfigValue::Bool(overwrite));
        cfg.insert("top_k", ConfigValue::Int(top_k as i64));
        cfg.insert("backoff", ConfigValue::String(backoff.clone()));
        cfg.insert("min_tree_freq", ConfigValue::Int(min_tree_freq as i64));
        sync_u32_labels_to_cfg(&mut cfg, &tree_labels);

        let trees = EditTrees::new(Arc::clone(vocab.strings()));
        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            trees,
            tree_labels,
            overwrite,
            top_k,
            backoff,
            min_tree_freq,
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
        // DD:DQ-190 — Expose EditTreeLemmatizer core and reset_trees_and_labels helpers for Layer 7 training.
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Clear `trees` and `tree_labels` and synchronize `cfg["labels"]` before sample initialization (`DQ-190`).
    pub fn reset_trees_and_labels(&mut self) {
        self.trees = EditTrees::new(Arc::clone(self.core.vocab().strings()));
        self.tree_labels.clear();
        sync_u32_labels_to_cfg(self.core.cfg_mut(), &self.tree_labels);
    }

    /// Borrow the underlying [`EditTrees`] container.
    #[must_use]
    pub fn trees(&self) -> &EditTrees {
        &self.trees
    }

    /// Mutably borrow the underlying [`EditTrees`] container.
    #[must_use]
    pub fn trees_mut(&mut self) -> &mut EditTrees {
        &mut self.trees
    }

    /// Return the registered integer edit tree IDs (`cfg["labels"]`).
    #[must_use]
    pub fn tree_labels(&self) -> &[u32] {
        &self.tree_labels
    }

    /// Return whether existing `token.lemma` values are overwritten.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Return the `top_k` candidate limit tried in descending score order.
    #[must_use]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    /// Return the configured fallback attribute name (`"orth"`, `"lower"`, `"norm"`, or `""`).
    #[must_use]
    pub fn backoff(&self) -> &str {
        &self.backoff
    }

    /// Return the configured minimum tree frequency threshold.
    #[must_use]
    pub const fn min_tree_freq(&self) -> usize {
        self.min_tree_freq
    }

    /// Build and register an edit tree rewriting `form` -> `lemma`, returning its `tree_id`
    /// and ensuring `tree_id` is added to `tree_labels` / `cfg["labels"]`.
    pub fn add_edit_tree(&mut self, form: &str, lemma: &str) -> Result<u32> {
        let tree_id = self.trees.add(form, lemma)?;
        self.add_label_tree_id(tree_id)?;
        Ok(tree_id)
    }

    /// Register an integer `tree_id` label (`1` if newly added, `0` if already registered).
    pub fn add_label_tree_id(&mut self, tree_id: u32) -> Result<usize> {
        if self.tree_labels.contains(&tree_id) {
            return Ok(0);
        }
        self.tree_labels.push(tree_id);
        sync_u32_labels_to_cfg(self.core.cfg_mut(), &self.tree_labels);
        Ok(1)
    }

    /// Run lock-free neural prediction returning per-doc top-`k` ranked tree IDs for each token.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<Vec<Vec<u32>>>> {
        let scores = self.predict_scores(docs)?;
        let k = self.top_k.min(self.tree_labels.len());
        let mut out = Vec::with_capacity(scores.len());

        for mat in &scores {
            let mut doc_ranked = Vec::with_capacity(mat.nrows());
            for r in 0..mat.nrows() {
                let row = mat.row(r).ok_or_else(|| {
                    SpacyError::Internal(String::from("edit_tree_lemmatizer row out of bounds"))
                })?;
                let mut pairs: Vec<(usize, f32)> = Vec::with_capacity(row.len());
                for (idx, &v) in row.iter().enumerate() {
                    if v.is_nan() {
                        return Err(SpacyError::Tensor(String::from(
                            "non-finite NaN score in EditTreeLemmatizer",
                        )));
                    }
                    pairs.push((idx, v));
                }
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let top_ids: Vec<u32> = pairs
                    .into_iter()
                    .take(k)
                    .map(|(idx, _)| self.tree_labels[idx])
                    .collect();
                doc_ranked.push(top_ids);
            }
            out.push(doc_ranked);
        }
        Ok(out)
    }

    /// Run lock-free neural prediction returning raw `(doc.len(), n_tree_labels)` score matrices.
    pub fn predict_scores(&self, docs: &[Doc]) -> Result<Vec<Floats2d>> {
        self.core
            .require_labels_and_dim(self.tree_labels.len(), self.tree_labels.len())?;
        self.core.require_initialized()?;
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let out = self.core.model().predict(ThincValue::DocsInput, &ctx)?;
        let mats = out.into_floats2d_list()?;
        if mats.len() != docs.len() {
            return Err(SpacyError::Tensor(format!(
                "EditTreeLemmatizer model returned {} score matrices for {} docs",
                mats.len(),
                docs.len()
            )));
        }
        for (doc, mat) in docs.iter().zip(mats.iter()) {
            if mat.nrows() != doc.len() {
                return Err(SpacyError::Tensor(format!(
                    "EditTreeLemmatizer score rows {} do not match doc length {}",
                    mat.nrows(),
                    doc.len()
                )));
            }
            if !doc.is_empty() && mat.ncols() != self.tree_labels.len() {
                return Err(SpacyError::domain(
                    "E143",
                    format!(
                        "EditTreeLemmatizer score columns {} do not match tree label count {}.",
                        mat.ncols(),
                        self.tree_labels.len()
                    ),
                ));
            }
        }
        Ok(mats)
    }

    /// Apply top-`k` candidate edit trees onto `docs`, falling back to `self.backoff` if none apply.
    pub fn set_annotations(&self, docs: &mut [Doc], guesses: &[Vec<Vec<u32>>]) -> Result<()> {
        if docs.len() != guesses.len() {
            return Err(SpacyError::Tensor(format!(
                "EditTreeLemmatizer.set_annotations batch length mismatch: {} docs vs {} predictions",
                docs.len(),
                guesses.len()
            )));
        }
        for (doc, doc_guesses) in docs.iter_mut().zip(guesses.iter()) {
            if doc.len() != doc_guesses.len() {
                return Err(SpacyError::Tensor(format!(
                    "EditTreeLemmatizer.set_annotations doc length {} does not match {} predictions",
                    doc.len(),
                    doc_guesses.len()
                )));
            }
            for (i, candidates) in doc_guesses.iter().enumerate() {
                let (should_write, form, lower_str, norm_str) = {
                    let Some(tok) = doc.get(i) else {
                        continue;
                    };
                    let write = self.overwrite || tok.lemma() == 0;
                    let text = tok.text().to_string();
                    let lower = tok.lower_()?.to_string();
                    let norm = tok.norm_()?.to_string();
                    (write, text, lower, norm)
                };
                if !should_write {
                    continue;
                }

                let mut chosen: Option<String> = None;
                for &tree_id in candidates {
                    if let Some(lemma) = self.trees.apply(tree_id, &form)? {
                        chosen = Some(lemma);
                        break;
                    }
                }

                let final_lemma = match chosen {
                    Some(l) => Some(l),
                    None => match self.backoff.as_str() {
                        "orth" => Some(form),
                        "lower" => Some(lower_str),
                        "norm" => Some(norm_str),
                        "" | "none" => None,
                        other => {
                            return Err(SpacyError::InvalidInput(format!(
                                "unknown EditTreeLemmatizer backoff attribute '{other}'"
                            )));
                        }
                    },
                };

                if let Some(lemma_str) = final_lemma
                    && let Some(mut tok) = doc.token_mut(i)
                {
                    tok.set_lemma_str(&lemma_str)?;
                }
            }
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg = self.core.cfg().clone();
        self.tree_labels = extract_u32_labels_from_cfg(&cfg)?;
        self.overwrite = cfg_opt_bool(&cfg, "overwrite", self.overwrite)?;
        self.top_k = cfg_opt_usize(&cfg, "top_k", Some(self.top_k))?.unwrap_or(self.top_k);
        self.backoff = cfg_opt_string(&cfg, "backoff", &self.backoff)?;
        self.min_tree_freq = cfg_opt_usize(&cfg, "min_tree_freq", Some(self.min_tree_freq))?
            .unwrap_or(self.min_tree_freq);
        Ok(())
    }
}

impl Pipe for EditTreeLemmatizer {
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
        self.tree_labels.iter().map(u32::to_string).collect()
    }

    fn cfg(&self) -> Option<ConfigSection> {
        Some(self.core.cfg().clone())
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        let trees_ref = &self.trees;
        self.core.to_bytes_with_extras(
            exclude,
            vec![("trees", Box::new(move || trees_ref.to_bytes()))],
        )
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        let trees_ref = &mut self.trees;
        self.core.from_bytes_with_extras(
            bytes,
            exclude,
            vec![("trees", Box::new(move |b: &[u8]| trees_ref.from_bytes(b)))],
        )?;
        self.sync_from_cfg()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let trees_ref = &self.trees;
        self.core.to_disk_with_extras(
            path,
            exclude,
            vec![("trees", Box::new(move |p: &Path| trees_ref.to_disk(p)))],
        )
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let trees_ref = &mut self.trees;
        self.core.from_disk_with_extras(
            path,
            exclude,
            vec![("trees", Box::new(move |p: &Path| trees_ref.from_disk(p)))],
        )?;
        self.sync_from_cfg()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl TrainablePipe for EditTreeLemmatizer {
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
        let tree_id: u32 = label.parse::<u32>().map_err(|_| {
            SpacyError::domain(
                "E187",
                format!(
                    "EditTreeLemmatizer label '{label}' must be a valid non-negative integer edit tree ID."
                ),
            )
        })?;
        self.add_label_tree_id(tree_id)
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        if self.tree_labels.is_empty() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize EditTreeLemmatizer '{}' without at least one registered edit tree label.",
                    self.core.name()
                ),
            ));
        }
        let n_labels = self.tree_labels.len();
        self.core.model_mut().set_dim("nO", n_labels, true)?;
        if let Ok(sm) = self.core.model_mut().get_ref_mut("softmax") {
            sm.set_dim("nO", n_labels, true)?;
        }
        self.core.initialize_model(seed)
    }
}

/// Default [`FactoryMeta`] for `"trainable_lemmatizer"` (`assigns = ["token.lemma"]`).
#[must_use]
pub fn edit_tree_lemmatizer_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("overwrite", ConfigValue::Bool(false));
    default_cfg.insert("top_k", ConfigValue::Int(1));
    default_cfg.insert("backoff", ConfigValue::String(String::from("orth")));
    default_cfg.insert("min_tree_freq", ConfigValue::Int(3));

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

    FactoryMeta::new("trainable_lemmatizer")
        .with_assigns(["token.lemma"])
        .with_default_config(default_cfg)
}

/// Register the `"trainable_lemmatizer"` neural factory into `registry`.
pub fn register_edit_tree_lemmatizer_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = edit_tree_lemmatizer_factory_meta();
    registry.register_factory("trainable_lemmatizer", meta, |ctx: &FactoryContext<'_>| {
        let overwrite = cfg_opt_bool(ctx.pipe_cfg(), "overwrite", false)?;
        let top_k = cfg_opt_usize(ctx.pipe_cfg(), "top_k", Some(1))?.unwrap_or(1);
        let backoff = cfg_opt_string(ctx.pipe_cfg(), "backoff", "orth")?;
        let min_tree_freq = cfg_opt_usize(ctx.pipe_cfg(), "min_tree_freq", Some(3))?.unwrap_or(3);
        let model = resolve_component_model(ctx, || {
            let t2v = build_hash_embed_cnn_tok2vec(96, 4, 2000, 1, 3, true, false)?;
            build_edit_tree_lemmatizer_model(t2v, None, false)
        })?;
        let mut cfg = ConfigSection::new();
        if let Some(labels_val) = ctx.pipe_cfg().get("labels") {
            cfg.insert("labels", labels_val.clone());
        }
        Ok(Box::new(EditTreeLemmatizer::new(
            Arc::clone(ctx.vocab()),
            model,
            ctx.name(),
            overwrite,
            top_k,
            backoff,
            min_tree_freq,
            cfg,
        )?))
    })
}
