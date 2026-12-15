//! Neural coreference resolution pipeline component (`"experimental_coref"`) (`DQ-275`).
//!
//! Composes [`TrainablePipeCore`] over `@architectures = "spacy-experimental.Coref.v1"`,
//! writing connected-component head clusters to `doc.spans` under `{span_cluster_prefix}_{id}`
//! (`1`-based) and evaluating via `@scorers = "spacy-experimental.coref_scorer.v1"`.

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::{AlignmentMode, Doc};
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_ml::models::{build_tok2vec_model, maxout_window_encoder, multi_hash_embed};
use spacy_ml::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, all_params_allocated, cfg_opt_string, resolve_component_model,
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

use crate::coref::model::build_coref_model;
use crate::coref::scorer::score_coref_clusters;
use crate::coref::util::{
    DEFAULT_CLUSTER_PREFIX, MentionClusters, create_gold_scores, create_head_span_idxs,
    get_clusters_from_doc, get_predicted_clusters,
};
use crate::error::invalid_param;

// DD:DQ-275 — Implement CoreferenceResolver (experimental_coref) with connected-component clustering, strict key collision and alignment checks, marginal log-likelihood backprop, and 3-entry exclude serialization.

/// Neural document-level coreference resolver (`"experimental_coref"`) (`DQ-275`).
#[derive(Debug, Clone)]
pub struct CoreferenceResolver {
    core: TrainablePipeCore,
    span_cluster_prefix: String,
}

impl CoreferenceResolver {
    /// Construct a new [`CoreferenceResolver`] with validated non-empty `span_cluster_prefix`.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        span_cluster_prefix: impl Into<String>,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        let prefix = span_cluster_prefix.into();
        if prefix.trim().is_empty() {
            return Err(invalid_param(
                "CoreferenceResolver",
                "span_cluster_prefix must not be empty or whitespace-only",
            ));
        }
        cfg.insert("span_cluster_prefix", ConfigValue::String(prefix.clone()));
        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            span_cluster_prefix: prefix,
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

    /// Return the configured `doc.spans` cluster key prefix.
    #[must_use]
    pub fn span_cluster_prefix(&self) -> &str {
        &self.span_cluster_prefix
    }

    fn require_initialized_e109(&self) -> Result<()> {
        if !all_params_allocated(self.core.model()) {
            return Err(SpacyError::domain(
                "E109",
                format!(
                    "Model for component '{}' has not been initialized. Call initialize() or load weights before inference.",
                    self.core.name()
                ),
            ));
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        if let Some(ConfigValue::String(p)) = self.core.cfg().get("span_cluster_prefix") {
            if p.trim().is_empty() {
                return Err(invalid_param(
                    "CoreferenceResolver",
                    "span_cluster_prefix in cfg must not be empty or whitespace-only",
                ));
            }
            self.span_cluster_prefix = p.clone();
        }
        Ok(())
    }

    fn initialize_from_cfg_dims(&mut self) -> Result<()> {
        let cfg_ni = match self.core.cfg().get("nI") {
            Some(ConfigValue::Int(v)) if *v > 0 => Some(*v as usize),
            _ => None,
        };
        if let Some(n_i) = cfg_ni
            && let Ok(clusterer) = self.core.model_mut().get_ref_mut("coref_clusterer")
            && clusterer.maybe_get_dim("nI").is_none()
        {
            clusterer.set_dim("nI", n_i, true)?;
        }
        if !all_params_allocated(self.core.model()) {
            self.core.initialize_model(0)?;
        }
        Ok(())
    }

    /// Predict mention head clusters for a batch of documents without mutating them.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<MentionClusters>> {
        self.require_initialized_e109()?;
        let mut out = Vec::with_capacity(docs.len());
        for doc in docs {
            if doc.len() < 2 {
                out.push(Vec::new());
                continue;
            }
            let ctx = ModelContext::new(self.core.ops(), std::slice::from_ref(doc), false);
            let pred = self.core.model().predict(ThincValue::DocsInput, &ctx)?;
            let ThincValue::Pair(scores_box, idxs_box) = pred else {
                return Err(SpacyError::Tensor(format!(
                    "CoreferenceResolver model expected Pair(Floats2d, Ints2d), got {}",
                    pred.kind_name()
                )));
            };
            let scores = scores_box.into_floats2d()?;
            let ThincValue::Ints2d(ant_idxs) = *idxs_box else {
                return Err(SpacyError::Tensor(format!(
                    "CoreferenceResolver model expected Ints2d antecedent indices, got {}",
                    idxs_box.kind_name()
                )));
            };
            if scores.nrows() != doc.len() || ant_idxs.nrows() != doc.len() {
                return Err(SpacyError::Tensor(format!(
                    "CoreferenceResolver output row mismatch: doc len {} vs scores ({}, {}) / idx ({}, {})",
                    doc.len(),
                    scores.nrows(),
                    scores.ncols(),
                    ant_idxs.nrows(),
                    ant_idxs.ncols()
                )));
            }
            let starts: Vec<usize> = (0..doc.len()).collect();
            let ends: Vec<usize> = (1..=doc.len()).collect();
            let clusters = get_predicted_clusters(&starts, &ends, &ant_idxs, &scores)?;
            out.push(clusters);
        }
        Ok(out)
    }

    /// Write predicted clusters onto `docs` as 1-based `{span_cluster_prefix}_{ii}` [`SpanGroup`]s.
    ///
    /// Rejects existing colliding keys without overwriting them.
    pub fn set_annotations(
        &self,
        docs: &mut [Doc],
        clusters_by_doc: &[MentionClusters],
    ) -> Result<()> {
        if docs.len() != clusters_by_doc.len() {
            return Err(SpacyError::Tensor(format!(
                "CoreferenceResolver.set_annotations batch mismatch: {} docs vs {} cluster sets",
                docs.len(),
                clusters_by_doc.len()
            )));
        }
        for (doc, clusters) in docs.iter_mut().zip(clusters_by_doc.iter()) {
            for (idx, cluster) in clusters.iter().enumerate() {
                let key = format!("{}_{}", self.span_cluster_prefix, idx + 1);
                if doc.span_group(&key).is_some() {
                    return Err(SpacyError::InvalidInput(format!(
                        "Existing spans with key '{key}' found; refusing to overwrite."
                    )));
                }
                let mut group = SpanGroup::new(&key);
                for &(start, end) in cluster {
                    group.push(SpanRecord::new(start, end));
                }
                doc.set_span_group(key, group)?;
            }
        }
        Ok(())
    }
}

impl Pipe for CoreferenceResolver {
    fn name(&self) -> &str {
        self.core.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        let preds = self.predict(std::slice::from_ref(doc))?;
        self.set_annotations(std::slice::from_mut(doc), &preds)
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let preds = self.predict(docs)?;
        self.set_annotations(docs, &preds)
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
        let mut pre_exclude: Vec<&str> = exclude.to_vec();
        if !pre_exclude.contains(&"model") {
            pre_exclude.push("model");
        }
        self.core
            .from_bytes_with_extras(bytes, &pre_exclude, Vec::new())?;
        self.sync_from_cfg()?;
        if !exclude.contains(&"model") {
            self.initialize_from_cfg_dims()?;
            self.core
                .from_bytes_with_extras(bytes, &["cfg", "vocab"], Vec::new())?;
        }
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.core.to_disk_with_extras(path, exclude, Vec::new())
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        let mut pre_exclude: Vec<&str> = exclude.to_vec();
        if !pre_exclude.contains(&"model") {
            pre_exclude.push("model");
        }
        self.core
            .from_disk_with_extras(path, &pre_exclude, Vec::new())?;
        self.sync_from_cfg()?;
        if !exclude.contains(&"model") {
            self.initialize_from_cfg_dims()?;
            self.core
                .from_disk_with_extras(path, &["cfg", "vocab"], Vec::new())?;
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl TrainablePipe for CoreferenceResolver {
    fn model(&self) -> &Model {
        self.core.model()
    }

    fn model_mut(&mut self) -> &mut Model {
        self.core.model_mut()
    }

    fn ops(&self) -> &dyn Ops {
        self.core.ops()
    }

    fn ops_arc(&self) -> Option<Arc<dyn Ops>> {
        Some(self.core.ops_arc())
    }

    fn set_ops(&mut self, ops: Arc<dyn Ops>) {
        self.core.set_ops(ops);
    }

    fn add_label(&mut self, _label: &str) -> Result<usize> {
        Err(SpacyError::domain(
            "E931",
            format!(
                "Method 'add_label' is not implemented for CoreferenceResolver component '{}'.",
                self.core.name()
            ),
        ))
    }

    fn is_resizable(&self) -> bool {
        false
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        self.core.initialize_model(seed)?;
        if let Ok(clusterer) = self.core.model().get_ref("coref_clusterer")
            && let Some(n_i) = clusterer.maybe_get_dim("nI")
        {
            self.core
                .cfg_mut()
                .insert("nI", ConfigValue::Int(n_i as i64));
        }
        Ok(())
    }
}

impl ScorablePipe for CoreferenceResolver {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_coref_clusters(examples, &self.span_cluster_prefix)
    }
}

/// Compute row-wise softmax on `scores` (`-inf` maps smoothly to `0.0`).
fn row_softmax_f64(scores: &[f32], rows: usize, cols: usize) -> Vec<f64> {
    let mut probs = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let row = &scores[r * cols..(r + 1) * cols];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max_v.is_finite() {
            continue;
        }
        let mut sum = 0.0_f64;
        for c in 0..cols {
            if row[c].is_finite() {
                let e = (f64::from(row[c]) - f64::from(max_v)).exp();
                probs[r * cols + c] = e;
                sum += e;
            }
        }
        if sum > 0.0 {
            for c in 0..cols {
                probs[r * cols + c] /= sum;
            }
        }
    }
    probs
}

impl TrainableComponent for CoreferenceResolver {
    fn initialize(
        &mut self,
        examples: &[Example],
        _nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        if examples.is_empty() {
            return Err(SpacyError::domain(
                "E923",
                format!(
                    "Cannot initialize CoreferenceResolver '{}' with empty examples.",
                    self.core.name()
                ),
            ));
        }
        let sample_doc = examples
            .iter()
            .find(|eg| !eg.predicted.is_empty())
            .map_or(&examples[0].predicted, |eg| &eg.predicted);

        self.core.initialize_model_with_samples(
            std::slice::from_ref(sample_doc),
            Some(&ThincValue::DocsInput),
            None,
            seed,
        )?;
        if let Ok(clusterer) = self.core.model().get_ref("coref_clusterer")
            && let Some(n_i) = clusterer.maybe_get_dim("nI")
        {
            self.core
                .cfg_mut()
                .insert("nI", ConfigValue::Int(n_i as i64));
        }
        Ok(())
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        self.require_initialized_e109()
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
        self.require_initialized_e109()?;

        if examples.iter().all(|eg| eg.predicted.is_empty()) {
            return Ok(());
        }
        for eg in examples {
            if eg.predicted.text() != eg.reference.text() {
                return Err(SpacyError::InvalidInput(String::from(
                    "Text, including whitespace, must match between reference and predicted docs in coref training.",
                )));
            }
        }

        self.core.model_mut().set_dropout_rate(f64::from(drop));
        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        let base_seed = derive_step_seed(None, self.core.name(), &docs, sgd.as_deref());
        let ops = self.core.ops_arc();
        let mut total_loss = 0.0_f64;

        let ctx = ModelContext::new(ops.as_ref(), &docs, true).with_seed(base_seed);
        let (preds, bp) = self
            .core
            .model()
            .begin_update(ThincValue::DocsInput, &ctx)?;

        if examples.len() == 1 {
            let eg = &examples[0];
            let d_scores = if eg.predicted.len() < 2 {
                let ThincValue::Pair(s_box, _) = preds else {
                    return Err(SpacyError::Tensor(String::from(
                        "CoreferenceResolver expected Pair output during update",
                    )));
                };
                let s_mat = s_box.into_floats2d()?;
                ThincValue::Floats2d(Floats2d::zeros(s_mat.nrows(), s_mat.ncols())?)
            } else {
                let (loss, d_s) = self.get_loss(std::slice::from_ref(eg), &preds)?;
                total_loss += validate_finite_loss(loss, self.core.name())?;
                d_s
            };
            let _d_x = bp.apply(d_scores, self.core.model_mut(), ops.as_ref())?;
        } else {
            let ThincValue::Pair(scores_box, idxs_box) = preds else {
                return Err(SpacyError::Tensor(format!(
                    "CoreferenceResolver batch update expected Pair, got {}",
                    preds.kind_name()
                )));
            };
            let scores_list = scores_box.into_floats2d_list()?;
            let ThincValue::Ints2dList(idxs_list) = *idxs_box else {
                return Err(SpacyError::Tensor(format!(
                    "CoreferenceResolver batch update expected Ints2dList, got {}",
                    idxs_box.kind_name()
                )));
            };
            if scores_list.len() != examples.len() || idxs_list.len() != examples.len() {
                return Err(SpacyError::Tensor(format!(
                    "CoreferenceResolver batch output mismatch: {} examples vs {} scores / {} idxs",
                    examples.len(),
                    scores_list.len(),
                    idxs_list.len()
                )));
            }
            let mut d_list = Vec::with_capacity(examples.len());
            for ((eg, s_mat), i_mat) in examples.iter().zip(scores_list).zip(idxs_list) {
                if eg.predicted.len() < 2 {
                    d_list.push(Floats2d::zeros(s_mat.nrows(), s_mat.ncols())?);
                } else {
                    let pair = ThincValue::Pair(
                        Box::new(ThincValue::Floats2d(s_mat)),
                        Box::new(ThincValue::Ints2d(i_mat)),
                    );
                    let (loss, d_s) = self.get_loss(std::slice::from_ref(eg), &pair)?;
                    total_loss += validate_finite_loss(loss, self.core.name())?;
                    d_list.push(d_s.into_floats2d()?);
                }
            }
            let _d_x = bp.apply(
                ThincValue::Floats2dList(d_list),
                self.core.model_mut(),
                ops.as_ref(),
            )?;
        }

        if let Some(opt) = sgd {
            finish_update_core(&mut self.core, opt)?;
        }
        accumulate_loss(losses, self.core.name(), total_loss)?;
        Ok(())
    }

    fn rehearse(
        &mut self,
        _examples: &[Example],
        _sgd: Option<&mut Optimizer>,
        _losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        Err(SpacyError::domain(
            "E931",
            format!(
                "Method 'rehearse' is not implemented for CoreferenceResolver component '{}'.",
                self.core.name()
            ),
        ))
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        if examples.len() != 1 {
            return Err(SpacyError::InvalidInput(format!(
                "CoreferenceResolver::get_loss expects exactly 1 example per call, got {}",
                examples.len()
            )));
        }
        let example = &examples[0];
        if example.predicted.text() != example.reference.text() {
            return Err(SpacyError::InvalidInput(String::from(
                "Text, including whitespace, must match between reference and predicted docs in coref training.",
            )));
        }

        let ThincValue::Pair(scores_box, idxs_box) = scores else {
            return Err(SpacyError::Tensor(format!(
                "CoreferenceResolver::get_loss expected Pair(Floats2d, Ints2d), got {}",
                scores.kind_name()
            )));
        };
        let score_matrix = scores_box.as_floats2d()?;
        let ThincValue::Ints2d(mention_idx) = idxs_box.as_ref() else {
            return Err(SpacyError::Tensor(format!(
                "CoreferenceResolver::get_loss expected Ints2d mention_idx, got {}",
                idxs_box.kind_name()
            )));
        };

        let n = example.predicted.len();
        let k = mention_idx.ncols();
        if score_matrix.nrows() != n || mention_idx.nrows() != n || score_matrix.ncols() != k + 1 {
            return Err(SpacyError::Tensor(format!(
                "CoreferenceResolver::get_loss shape mismatch: doc len {n}, scores {:?}, mention_idx {:?}",
                score_matrix.shape(),
                mention_idx.shape()
            )));
        }

        let clusters_by_char =
            get_clusters_from_doc(&example.reference, true, Some(&self.span_cluster_prefix))?;
        let mut clusters: MentionClusters = Vec::with_capacity(clusters_by_char.len());
        for cluster in clusters_by_char {
            let mut cc = Vec::with_capacity(cluster.len());
            for (start_char, end_char) in cluster {
                let span =
                    example
                        .predicted
                        .char_span(start_char, end_char, AlignmentMode::Strict)?;
                let Some(sp) = span else {
                    return Err(SpacyError::InvalidInput(format!(
                        "Misalignment in Coref: head span ({start_char}, {end_char}) has no match in predicted doc."
                    )));
                };
                cc.push((sp.start(), sp.end()));
            }
            clusters.push(cc);
        }

        let span_idxs = create_head_span_idxs(n);
        let gscores = create_gold_scores(&span_idxs, &clusters)?;
        let g_slice = gscores.as_slice()?;
        let idx_slice = mention_idx.as_slice()?;
        let score_slice = score_matrix.as_slice()?;
        for &v in score_slice {
            if v.is_nan() || v == f32::INFINITY {
                return Err(SpacyError::Tensor(format!(
                    "CoreferenceResolver::get_loss encountered invalid non-finite score ({v})"
                )));
            }
        }
        let cols = k + 1;

        // Build masked score matrix for marginalized gold softmax: score + log(gold_mask).
        let mut masked_scores = vec![f32::NEG_INFINITY; n * cols];
        for i in 0..n {
            let mut any_gold = false;
            for c in 0..k {
                let j = idx_slice[i * k + c] as usize;
                if j >= n {
                    return Err(SpacyError::Tensor(format!(
                        "CoreferenceResolver::get_loss antecedent index {j} out of bounds for doc len {n}"
                    )));
                }
                let is_gold = g_slice[i * n + j] > 0.0;
                if is_gold && score_slice[i * cols + 1 + c].is_finite() {
                    any_gold = true;
                    masked_scores[i * cols + 1 + c] = score_slice[i * cols + 1 + c];
                }
            }
            if !any_gold {
                masked_scores[i * cols] = score_slice[i * cols];
            }
        }

        let log_norm = row_softmax_f64(score_slice, n, cols);
        let log_marg = row_softmax_f64(&masked_scores, n, cols);

        let mut grad = vec![0.0_f32; n * cols];
        let mut loss = 0.0_f64;
        for idx in 0..(n * cols) {
            let g = log_norm[idx] - log_marg[idx];
            grad[idx] = g as f32;
            loss += g * g;
        }
        let loss = validate_finite_loss(loss, self.core.name())?;
        Ok((
            loss,
            ThincValue::Floats2d(Floats2d::from_vec(n, cols, grad)?),
        ))
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(&mut self.core, sgd)
    }
}

/// Build the default `Coref.v1` model matching upstream `DEFAULT_COREF_MODEL`.
pub fn build_default_coref_model() -> Result<Model> {
    let embed = multi_hash_embed(
        64,
        vec![
            AttrId::Norm,
            AttrId::Lower,
            AttrId::Prefix,
            AttrId::Suffix,
            AttrId::Shape,
        ],
        vec![5000, 2500, 1000, 2500, 2500],
        false,
    )?;
    let encode = maxout_window_encoder(64, 1, 3, 2)?;
    let t2v = build_tok2vec_model(embed, encode)?;
    build_coref_model(t2v, 20, 1024, 1, 0.3, 50, 512)
}

fn coref_default_config() -> ConfigSection {
    let mut cfg = ConfigSection::new();
    cfg.insert(
        "span_cluster_prefix",
        ConfigValue::String(String::from(DEFAULT_CLUSTER_PREFIX)),
    );

    let mut scorer = ConfigSection::new();
    scorer.insert(
        "@scorers",
        ConfigValue::String(String::from("spacy-experimental.coref_scorer.v1")),
    );
    scorer.insert(
        "span_cluster_prefix",
        ConfigValue::String(String::from(DEFAULT_CLUSTER_PREFIX)),
    );
    cfg.insert("scorer", ConfigValue::Section(scorer));

    let mut embed = ConfigSection::new();
    embed.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.MultiHashEmbed.v1")),
    );
    embed.insert("width", ConfigValue::Int(64));
    embed.insert(
        "attrs",
        ConfigValue::Array(vec![
            ConfigValue::String(String::from("NORM")),
            ConfigValue::String(String::from("LOWER")),
            ConfigValue::String(String::from("PREFIX")),
            ConfigValue::String(String::from("SUFFIX")),
            ConfigValue::String(String::from("SHAPE")),
        ]),
    );
    embed.insert(
        "rows",
        ConfigValue::Array(vec![
            ConfigValue::Int(5000),
            ConfigValue::Int(2500),
            ConfigValue::Int(1000),
            ConfigValue::Int(2500),
            ConfigValue::Int(2500),
        ]),
    );
    embed.insert("include_static_vectors", ConfigValue::Bool(false));

    let mut encode = ConfigSection::new();
    encode.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.MaxoutWindowEncoder.v2")),
    );
    encode.insert("width", ConfigValue::Int(64));
    encode.insert("window_size", ConfigValue::Int(1));
    encode.insert("maxout_pieces", ConfigValue::Int(3));
    encode.insert("depth", ConfigValue::Int(2));

    let mut t2v = ConfigSection::new();
    t2v.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.Tok2Vec.v2")),
    );
    t2v.insert("embed", ConfigValue::Section(embed));
    t2v.insert("encode", ConfigValue::Section(encode));

    let mut model = ConfigSection::new();
    model.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy-experimental.Coref.v1")),
    );
    model.insert("distance_embedding_size", ConfigValue::Int(20));
    model.insert("hidden_size", ConfigValue::Int(1024));
    model.insert("depth", ConfigValue::Int(1));
    model.insert("dropout", ConfigValue::Float(0.3));
    model.insert("antecedent_limit", ConfigValue::Int(50));
    model.insert("antecedent_batch_size", ConfigValue::Int(512));
    model.insert("tok2vec", ConfigValue::Section(t2v));
    cfg.insert("model", ConfigValue::Section(model));
    cfg
}

/// Default [`FactoryMeta`] for `"experimental_coref"` (`DQ-275`).
#[must_use]
pub fn coref_factory_meta() -> FactoryMeta {
    let mut weights = BTreeMap::new();
    weights.insert(String::from("coref_f"), Some(1.0));
    weights.insert(String::from("coref_p"), None);
    weights.insert(String::from("coref_r"), None);
    FactoryMeta::new("experimental_coref")
        .with_assigns(["doc.spans"])
        .with_default_config(coref_default_config())
        .with_default_score_weights(weights)
}

/// Register `"experimental_coref"` into `registry`.
pub fn register_coref_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = coref_factory_meta();
    registry.register_factory("experimental_coref", meta, |ctx: &FactoryContext<'_>| {
        let prefix = cfg_opt_string(
            ctx.pipe_cfg(),
            "span_cluster_prefix",
            DEFAULT_CLUSTER_PREFIX,
        )?;
        let model = resolve_component_model(ctx, build_default_coref_model)?;
        Ok(Box::new(CoreferenceResolver::new(
            Arc::clone(ctx.vocab()),
            model,
            ctx.name(),
            prefix,
            ConfigSection::new(),
        )?))
    })
}

#[cfg(test)]
mod tests {
    use spacy_ml::blank;
    use spacy_ml::models::build_hash_embed_cnn_tok2vec;
    use spacy_training::optimizer::{AdamConfig, Optimizer};
    use spacy_training::schedule::FloatSchedule;
    use spacy_training::scorer::ScoreValue;

    use super::*;

    fn compact_coref_model() -> Model {
        let t2v = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
        build_coref_model(t2v, 8, 24, 1, 0.0, 20, 16).unwrap()
    }

    fn make_coref_example(
        nlp: &Language,
        text: &str,
        prefix: &str,
        groups: &[&[(usize, usize)]],
    ) -> Example {
        let pred = nlp.make_doc(text).unwrap();
        let mut ref_doc = nlp.make_doc(text).unwrap();
        for (idx, spans) in groups.iter().enumerate() {
            let key = format!("{prefix}_{}", idx + 1);
            let mut sg = SpanGroup::new(&key);
            for &(s, e) in *spans {
                sg.push(SpanRecord::new(s, e));
            }
            ref_doc.set_span_group(key, sg).unwrap();
        }
        Example::new(pred, ref_doc).unwrap()
    }

    #[test]
    fn coref_rejects_uninitialized_handles_short_docs_converges_and_roundtrips() {
        let nlp = blank("en").unwrap();
        let text = "I noticed friends around me saw it and everyone received this SMS";
        // Tokens: 0:I, 1:noticed, 2:friends, 3:around, 4:me, 5:saw, 6:it, 7:and, 8:everyone, 9:received, 10:this, 11:SMS
        let eg = make_coref_example(
            &nlp,
            text,
            DEFAULT_CLUSTER_PREFIX,
            &[&[(0, 1), (4, 5)], &[(6, 7), (11, 12)]],
        );
        let short_eg = make_coref_example(&nlp, "ok", DEFAULT_CLUSTER_PREFIX, &[]);

        let mut pipe = CoreferenceResolver::new(
            Arc::clone(nlp.vocab()),
            compact_coref_model(),
            "coref",
            DEFAULT_CLUSTER_PREFIX,
            ConfigSection::new(),
        )
        .unwrap();

        // Uninitialized -> E109
        let uninit_err = pipe.predict(&[nlp.make_doc(text).unwrap()]).unwrap_err();
        assert_eq!(uninit_err.code(), Some("E109"));

        // Empty initialize -> E923
        let empty_init = TrainableComponent::initialize(&mut pipe, &[], None, 1).unwrap_err();
        assert_eq!(empty_init.code(), Some("E923"));

        TrainableComponent::initialize(&mut pipe, &[eg.clone(), short_eg.clone()], None, 7)
            .unwrap();

        // Short and empty docs pass safely
        let mut empty_doc = nlp.make_doc("").unwrap();
        let mut one_tok = nlp.make_doc("Hi").unwrap();
        pipe.call(&mut empty_doc).unwrap();
        pipe.call(&mut one_tok).unwrap();
        assert!(empty_doc.spans().is_empty());
        assert!(one_tok.spans().is_empty());

        // Overfit training convergence
        let mut opt = Optimizer::adam(AdamConfig {
            learn_rate: FloatSchedule::constant(0.01).unwrap(),
            ..AdamConfig::default()
        })
        .unwrap();
        let mut first_loss = None;
        let mut last_loss = 0.0;
        for _ in 0..30 {
            let mut losses = BTreeMap::new();
            pipe.update(
                &[eg.clone(), short_eg.clone()],
                0.0,
                Some(&mut opt),
                Some(&mut losses),
            )
            .unwrap();
            let l = losses["coref"];
            if first_loss.is_none() {
                first_loss = Some(l);
            }
            last_loss = l;
        }
        assert!(
            last_loss < first_loss.unwrap(),
            "loss did not decrease: {} -> {}",
            first_loss.unwrap(),
            last_loss
        );

        let mut pred_doc = nlp.make_doc(text).unwrap();
        pipe.call(&mut pred_doc).unwrap();
        let eval_eg = Example::new(pred_doc.clone(), eg.reference.clone()).unwrap();
        let scores = pipe.score(&[eval_eg]).unwrap();
        let ScoreValue::Scalar(f1) = scores["coref_f"] else {
            panic!("expected scalar coref_f");
        };
        assert!(f1 > 0.5, "expected converged coref_f > 0.5, got {f1}");

        // Existing span key collision -> InvalidInput (no overwrite)
        let mut collide_doc = pred_doc.clone();
        assert!(matches!(
            pipe.call(&mut collide_doc),
            Err(SpacyError::InvalidInput(_))
        ));

        // Bytes roundtrip with identical predictions
        let bytes = pipe.to_bytes(&[]).unwrap();
        let mut restored = CoreferenceResolver::new(
            Arc::clone(nlp.vocab()),
            compact_coref_model(),
            "coref",
            DEFAULT_CLUSTER_PREFIX,
            ConfigSection::new(),
        )
        .unwrap();
        restored.from_bytes(&bytes, &[]).unwrap();
        let mut pred_doc2 = nlp.make_doc(text).unwrap();
        restored.call(&mut pred_doc2).unwrap();
        assert_eq!(
            get_clusters_from_doc(&pred_doc, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap(),
            get_clusters_from_doc(&pred_doc2, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap()
        );

        // Whitespace mismatch -> InvalidInput
        let bad_eg = Example::new(
            nlp.make_doc(&format!("  {text}")).unwrap(),
            eg.reference.clone(),
        )
        .unwrap();
        let mut losses = BTreeMap::new();
        assert!(matches!(
            pipe.update(&[bad_eg], 0.0, None, Some(&mut losses)),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
