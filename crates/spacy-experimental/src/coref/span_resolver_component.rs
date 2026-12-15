//! Neural span reconstruction component (`"experimental_span_resolver"`) (`DQ-277`).
//!
//! Composes [`TrainablePipeCore`] over `@architectures = "spacy-experimental.SpanResolver.v1"`,
//! expanding single-token head clusters from `doc.spans[{input_prefix}_{id}]` into full mention
//! spans under `doc.spans[{output_prefix}_{id}]` (`1`-based) and evaluating via
//! `@scorers = "spacy-experimental.span_resolver_scorer.v1"`.

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::{AlignmentMode, Doc};
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::tokens::underscore::ExtValue;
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
use spacy_tensor::{Floats2d, Floats3d, Ops};
use spacy_training::components::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core, validate_dropout,
    validate_finite_loss,
};
use spacy_training::example::Example;
use spacy_training::optimizer::Optimizer;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::{ScorablePipe, TrainableComponent};

use crate::coref::scorer::score_span_predictions;
use crate::coref::span_resolver_model::build_span_resolver_model;
use crate::coref::util::{
    DEFAULT_CLUSTER_HEAD_PREFIX, DEFAULT_CLUSTER_PREFIX, MentionClusters, doc2clusters,
    matches_coref_prefix,
};
use crate::diag::emit_warning;
use crate::error::invalid_param;

// DD:DQ-277 — Implement SpanResolver (experimental_span_resolver) expanding head clusters into valid [start, end) mention spans with aligned cross-entropy training, span_resolver_scorer.v1, and 3-entry exclude serialization.

/// Neural mention span resolver (`"experimental_span_resolver"`) (`DQ-277`).
#[derive(Debug, Clone)]
pub struct SpanResolver {
    core: TrainablePipeCore,
    input_prefix: String,
    output_prefix: String,
}

impl SpanResolver {
    /// Construct a new [`SpanResolver`] with validated non-empty `input_prefix` and `output_prefix`.
    pub fn new(
        vocab: Arc<Vocab>,
        mut model: Model,
        name: impl Into<String>,
        input_prefix: impl Into<String>,
        output_prefix: impl Into<String>,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        let input_prefix = input_prefix.into();
        let output_prefix = output_prefix.into();
        if input_prefix.trim().is_empty() {
            return Err(invalid_param(
                "SpanResolver",
                "input_prefix must not be empty or whitespace-only",
            ));
        }
        if output_prefix.trim().is_empty() {
            return Err(invalid_param(
                "SpanResolver",
                "output_prefix must not be empty or whitespace-only",
            ));
        }
        // Keep HeadDataProvider prefix synchronized with component input_prefix.
        if let Ok(head_node) = model.get_ref_mut("head_data") {
            head_node.attrs.insert(
                String::from("prefix"),
                ExtValue::String(input_prefix.clone()),
            );
        }
        cfg.insert("input_prefix", ConfigValue::String(input_prefix.clone()));
        cfg.insert("output_prefix", ConfigValue::String(output_prefix.clone()));
        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            input_prefix,
            output_prefix,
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

    /// Return the input head cluster prefix read from `doc.spans`.
    #[must_use]
    pub fn input_prefix(&self) -> &str {
        &self.input_prefix
    }

    /// Return the output resolved span cluster prefix written to `doc.spans`.
    #[must_use]
    pub fn output_prefix(&self) -> &str {
        &self.output_prefix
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
        if let Some(ConfigValue::String(p)) = self.core.cfg().get("input_prefix") {
            if p.trim().is_empty() {
                return Err(invalid_param(
                    "SpanResolver",
                    "input_prefix in cfg must not be empty or whitespace-only",
                ));
            }
            self.input_prefix = p.clone();
            if let Ok(head_node) = self.core.model_mut().get_ref_mut("head_data") {
                head_node.attrs.insert(
                    String::from("prefix"),
                    ExtValue::String(self.input_prefix.clone()),
                );
            }
        }
        if let Some(ConfigValue::String(p)) = self.core.cfg().get("output_prefix") {
            if p.trim().is_empty() {
                return Err(invalid_param(
                    "SpanResolver",
                    "output_prefix in cfg must not be empty or whitespace-only",
                ));
            }
            self.output_prefix = p.clone();
        }
        Ok(())
    }

    fn initialize_from_cfg_dims(&mut self) -> Result<()> {
        let cfg_ni = match self.core.cfg().get("nI") {
            Some(ConfigValue::Int(v)) if *v > 0 => Some(*v as usize),
            _ => None,
        };
        if let Some(n_i) = cfg_ni
            && let Ok(resolver) = self.core.model_mut().get_ref_mut("span_resolver")
            && resolver.maybe_get_dim("nI").is_none()
        {
            resolver.set_dim("nI", n_i, true)?;
        }
        if !all_params_allocated(self.core.model()) {
            self.core.initialize_model(0)?;
        }
        Ok(())
    }

    /// Predict resolved inclusive `(start, end_inclusive)` mention clusters for each document.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<MentionClusters>> {
        self.require_initialized_e109()?;
        let mut out = Vec::with_capacity(docs.len());
        for doc in docs {
            if doc.is_empty() {
                out.push(Vec::new());
                continue;
            }
            let input_clusters = doc2clusters(doc, &self.input_prefix)?;
            let expected_heads: usize = input_clusters.iter().map(Vec::len).sum();
            if expected_heads == 0 {
                out.push(Vec::new());
                continue;
            }
            let ctx = ModelContext::new(self.core.ops(), std::slice::from_ref(doc), false);
            let pred = self.core.model().predict(ThincValue::DocsInput, &ctx)?;
            let ThincValue::Floats3d(span_scores) = pred else {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver model expected Floats3d, got {}",
                    pred.kind_name()
                )));
            };
            let [n_heads, n_words, channels] = span_scores.shape();
            if n_heads != expected_heads || n_words != doc.len() || channels != 2 {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver output shape mismatch: expected [{expected_heads}, {}, 2], got {:?}",
                    doc.len(),
                    span_scores.shape()
                )));
            }
            let s = span_scores.as_slice()?;
            let mut starts = Vec::with_capacity(n_heads);
            let mut ends = Vec::with_capacity(n_heads);
            for h in 0..n_heads {
                let mut best_start = 0usize;
                let mut best_start_v = f32::NEG_INFINITY;
                let mut best_end = 0usize;
                let mut best_end_v = f32::NEG_INFINITY;
                for w in 0..n_words {
                    let base = (h * n_words + w) * 2;
                    let sv = s[base];
                    let ev = s[base + 1];
                    if sv > best_start_v {
                        best_start_v = sv;
                        best_start = w;
                    }
                    if ev > best_end_v {
                        best_end_v = ev;
                        best_end = w;
                    }
                }
                if best_start > best_end {
                    return Err(SpacyError::Tensor(format!(
                        "SpanResolver predicted invalid boundary range ({best_start}, {best_end})"
                    )));
                }
                starts.push(best_start);
                ends.push(best_end);
            }

            let mut cidx = 0usize;
            let mut out_clusters = Vec::with_capacity(input_clusters.len());
            for cluster in &input_clusters {
                let mut ncluster = Vec::with_capacity(cluster.len());
                for _ in cluster {
                    ncluster.push((starts[cidx], ends[cidx]));
                    cidx += 1;
                }
                out_clusters.push(ncluster);
            }
            out.push(out_clusters);
        }
        Ok(out)
    }

    /// Write resolved mention spans (`[start, end_inclusive + 1)`) into `doc.spans` under
    /// 1-based `{output_prefix}_{ii}`.
    pub fn set_annotations(
        &self,
        docs: &mut [Doc],
        clusters_by_doc: &[MentionClusters],
    ) -> Result<()> {
        if docs.len() != clusters_by_doc.len() {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver.set_annotations batch mismatch: {} docs vs {} cluster sets",
                docs.len(),
                clusters_by_doc.len()
            )));
        }
        for (doc, clusters) in docs.iter_mut().zip(clusters_by_doc.iter()) {
            let doc_len = doc.len();
            for (idx, cluster) in clusters.iter().enumerate() {
                let key = format!("{}_{}", self.output_prefix, idx + 1);
                let mut group = SpanGroup::new(&key);
                for &(start, end_inc) in cluster {
                    let end_exc = end_inc + 1;
                    if start >= end_exc || end_exc > doc_len {
                        return Err(SpacyError::Tensor(format!(
                            "SpanResolver span [{start}, {end_exc}) out of bounds for doc length {doc_len}"
                        )));
                    }
                    group.push(SpanRecord::new(start, end_exc));
                }
                doc.set_span_group(key, group)?;
            }
        }
        Ok(())
    }
}

impl Pipe for SpanResolver {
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

impl TrainablePipe for SpanResolver {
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
                "Method 'add_label' is not implemented for SpanResolver component '{}'.",
                self.core.name()
            ),
        ))
    }

    fn is_resizable(&self) -> bool {
        false
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        self.core.initialize_model(seed)?;
        if let Ok(resolver) = self.core.model().get_ref("span_resolver")
            && let Some(n_i) = resolver.maybe_get_dim("nI")
        {
            self.core
                .cfg_mut()
                .insert("nI", ConfigValue::Int(n_i as i64));
        }
        Ok(())
    }
}

impl ScorablePipe for SpanResolver {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_span_predictions(examples, &self.output_prefix)
    }
}

fn row_softmax_f64(row: &[f32]) -> Vec<f64> {
    let cols = row.len();
    let mut probs = vec![0.0_f64; cols];
    let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_v.is_finite() {
        return probs;
    }
    let mut sum = 0.0_f64;
    for (c, &v) in row.iter().enumerate() {
        if v.is_finite() {
            let e = (f64::from(v) - f64::from(max_v)).exp();
            probs[c] = e;
            sum += e;
        }
    }
    if sum > 0.0 {
        for p in &mut probs {
            *p /= sum;
        }
    }
    probs
}

impl TrainableComponent for SpanResolver {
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
                    "Cannot initialize SpanResolver '{}' with empty examples.",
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
        if let Ok(resolver) = self.core.model().get_ref("span_resolver")
            && let Some(n_i) = resolver.maybe_get_dim("nI")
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

        if examples.iter().all(|eg| eg.reference.is_empty()) {
            return Ok(());
        }
        for eg in examples {
            if eg.predicted.text() != eg.reference.text() {
                return Err(SpacyError::InvalidInput(String::from(
                    "Text, including whitespace, must match between reference and predicted docs in span resolver training.",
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
            let ThincValue::Floats3d(ref span_scores) = preds else {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver::update expected Floats3d, got {}",
                    preds.kind_name()
                )));
            };
            let d_scores = if span_scores.shape()[0] == 0 {
                let [n_h, n_w, ch] = span_scores.shape();
                ThincValue::Floats3d(Floats3d::zeros(n_h, n_w, ch)?)
            } else {
                let (loss, d_s) = self.get_loss(std::slice::from_ref(eg), &preds)?;
                total_loss += validate_finite_loss(loss, self.core.name())?;
                d_s
            };
            let _d_x = bp.apply(d_scores, self.core.model_mut(), ops.as_ref())?;
        } else {
            let flat_list = preds.into_floats2d_list()?;
            if flat_list.len() != examples.len() {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver batch output mismatch: {} examples vs {} score tensors",
                    examples.len(),
                    flat_list.len()
                )));
            }
            let mut d_list = Vec::with_capacity(examples.len());
            for (eg, flat_mat) in examples.iter().zip(flat_list) {
                let n_words = eg.predicted.len();
                let n_heads = flat_mat.nrows().checked_div(n_words).unwrap_or(0);
                if n_heads == 0 || n_words == 0 {
                    d_list.push(Floats2d::zeros(flat_mat.nrows(), flat_mat.ncols())?);
                } else {
                    let sc3 =
                        Floats3d::from_vec(n_heads, n_words, 2, flat_mat.as_slice()?.to_vec())?;
                    let (loss, d_s) =
                        self.get_loss(std::slice::from_ref(eg), &ThincValue::Floats3d(sc3))?;
                    total_loss += validate_finite_loss(loss, self.core.name())?;
                    let ThincValue::Floats3d(d3) = d_s else {
                        return Err(SpacyError::Internal(String::from(
                            "SpanResolver::get_loss did not return Floats3d",
                        )));
                    };
                    d_list.push(Floats2d::from_vec(
                        n_heads * n_words,
                        2,
                        d3.as_slice()?.to_vec(),
                    )?);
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
                "Method 'rehearse' is not implemented for SpanResolver component '{}'.",
                self.core.name()
            ),
        ))
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        if examples.len() != 1 {
            return Err(SpacyError::InvalidInput(format!(
                "SpanResolver::get_loss expects exactly 1 example per call, got {}",
                examples.len()
            )));
        }
        let eg = &examples[0];
        let ThincValue::Floats3d(span_scores) = scores else {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver::get_loss expected Floats3d, got {}",
                scores.kind_name()
            )));
        };
        let [n_heads, n_words, channels] = span_scores.shape();
        if n_words != eg.predicted.len() || channels != 2 {
            return Err(SpacyError::Tensor(format!(
                "SpanResolver::get_loss shape mismatch: scores {:?} vs doc len {}",
                span_scores.shape(),
                eg.predicted.len()
            )));
        }

        let mut keeps: Vec<(usize, usize, usize)> = Vec::new();
        let mut sidx = 0usize;
        for (key, sg) in eg.reference.spans() {
            if !matches_coref_prefix(&self.output_prefix, key) {
                continue;
            }
            for span in sg.iter_on(&eg.reference)? {
                let cur_idx = sidx;
                sidx += 1;
                if cur_idx >= n_heads {
                    return Err(SpacyError::Tensor(format!(
                        "SpanResolver::get_loss head count mismatch: reference has more than {n_heads} mentions"
                    )));
                }
                let aligned = eg.predicted.char_span(
                    span.start_char(),
                    span.end_char(),
                    AlignmentMode::Strict,
                )?;
                let Some(pred_span) = aligned else {
                    emit_warning(
                        "W127",
                        "Could not align gold span in span resolver, skipping.",
                    );
                    continue;
                };
                if pred_span.is_empty() {
                    emit_warning(
                        "W127",
                        "Aligned gold span in span resolver is empty, skipping.",
                    );
                    continue;
                }
                keeps.push((cur_idx, pred_span.start(), pred_span.end() - 1));
            }
        }

        let s = span_scores.as_slice()?;
        for &v in s {
            if v.is_nan() || v == f32::INFINITY {
                return Err(SpacyError::Tensor(format!(
                    "SpanResolver::get_loss encountered invalid non-finite score ({v})"
                )));
            }
        }
        let mut d_vec = vec![0.0_f32; n_heads * n_words * 2];
        let mut loss = 0.0_f64;

        let mut start_row = vec![0.0_f32; n_words];
        let mut end_row = vec![0.0_f32; n_words];
        for (h, gold_start, gold_end) in keeps {
            for w in 0..n_words {
                let base = (h * n_words + w) * 2;
                start_row[w] = s[base];
                end_row[w] = s[base + 1];
            }
            let start_probs = row_softmax_f64(&start_row);
            let end_probs = row_softmax_f64(&end_row);
            for w in 0..n_words {
                let base = (h * n_words + w) * 2;
                let gs = start_probs[w] - if w == gold_start { 1.0 } else { 0.0 };
                let ge = end_probs[w] - if w == gold_end { 1.0 } else { 0.0 };
                d_vec[base] = gs as f32;
                d_vec[base + 1] = ge as f32;
                loss += gs * gs + ge * ge;
            }
        }

        let loss = validate_finite_loss(loss, self.core.name())?;
        Ok((
            loss,
            ThincValue::Floats3d(Floats3d::from_vec(n_heads, n_words, 2, d_vec)?),
        ))
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(&mut self.core, sgd)
    }
}

/// Build the default `SpanResolver.v1` model matching upstream `DEFAULT_SPAN_RESOLVER_MODEL`.
pub fn build_default_span_resolver_model() -> Result<Model> {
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
    build_span_resolver_model(t2v, 1024, 64, 4, 1, 128, DEFAULT_CLUSTER_HEAD_PREFIX)
}

fn span_resolver_default_config() -> ConfigSection {
    let mut cfg = ConfigSection::new();
    cfg.insert(
        "input_prefix",
        ConfigValue::String(String::from(DEFAULT_CLUSTER_HEAD_PREFIX)),
    );
    cfg.insert(
        "output_prefix",
        ConfigValue::String(String::from(DEFAULT_CLUSTER_PREFIX)),
    );

    let mut scorer = ConfigSection::new();
    scorer.insert(
        "@scorers",
        ConfigValue::String(String::from("spacy-experimental.span_resolver_scorer.v1")),
    );
    scorer.insert(
        "input_prefix",
        ConfigValue::String(String::from(DEFAULT_CLUSTER_HEAD_PREFIX)),
    );
    scorer.insert(
        "output_prefix",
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
        ConfigValue::String(String::from("spacy-experimental.SpanResolver.v1")),
    );
    model.insert("hidden_size", ConfigValue::Int(1024));
    model.insert("distance_embedding_size", ConfigValue::Int(64));
    model.insert("conv_channels", ConfigValue::Int(4));
    model.insert("window_size", ConfigValue::Int(1));
    model.insert("max_distance", ConfigValue::Int(128));
    model.insert(
        "prefix",
        ConfigValue::String(String::from(DEFAULT_CLUSTER_HEAD_PREFIX)),
    );
    model.insert("tok2vec", ConfigValue::Section(t2v));
    cfg.insert("model", ConfigValue::Section(model));
    cfg
}

/// Default [`FactoryMeta`] for `"experimental_span_resolver"` (`DQ-277`).
#[must_use]
pub fn span_resolver_factory_meta() -> FactoryMeta {
    let mut weights = BTreeMap::new();
    weights.insert(format!("span_{DEFAULT_CLUSTER_PREFIX}_accuracy"), Some(1.0));
    FactoryMeta::new("experimental_span_resolver")
        .with_assigns(["doc.spans"])
        .with_requires(["doc.spans"])
        .with_default_config(span_resolver_default_config())
        .with_default_score_weights(weights)
}

/// Register `"experimental_span_resolver"` into `registry`.
pub fn register_span_resolver_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = span_resolver_factory_meta();
    registry.register_factory(
        "experimental_span_resolver",
        meta,
        |ctx: &FactoryContext<'_>| {
            let input_prefix =
                cfg_opt_string(ctx.pipe_cfg(), "input_prefix", DEFAULT_CLUSTER_HEAD_PREFIX)?;
            let output_prefix =
                cfg_opt_string(ctx.pipe_cfg(), "output_prefix", DEFAULT_CLUSTER_PREFIX)?;
            let model = resolve_component_model(ctx, build_default_span_resolver_model)?;
            Ok(Box::new(SpanResolver::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                input_prefix,
                output_prefix,
                ConfigSection::new(),
            )?))
        },
    )
}

#[cfg(test)]
mod tests {
    use spacy_ml::blank;
    use spacy_ml::models::build_hash_embed_cnn_tok2vec;
    use spacy_training::optimizer::{AdamConfig, Optimizer};
    use spacy_training::schedule::FloatSchedule;
    use spacy_training::scorer::ScoreValue;

    use super::*;
    use crate::coref::util::get_clusters_from_doc;

    fn compact_resolver_model(prefix: &str) -> Model {
        let t2v = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
        build_span_resolver_model(t2v, 24, 12, 4, 1, 32, prefix).unwrap()
    }

    #[test]
    fn span_resolver_rejects_uninitialized_handles_empty_converges_and_roundtrips() {
        let nlp = blank("en").unwrap();
        let text = "John Smith picked up the red ball and he threw it";
        // Tokens: 0:John, 1:Smith, 2:picked, 3:up, 4:the, 5:red, 6:ball, 7:and, 8:he, 9:threw, 10:it
        let mut pred = nlp.make_doc(text).unwrap();
        let mut ref_doc = nlp.make_doc(text).unwrap();

        let mut h1 = SpanGroup::new("coref_head_clusters_1");
        h1.push(SpanRecord::new(1, 2)); // Smith
        h1.push(SpanRecord::new(8, 9)); // he
        let mut h2 = SpanGroup::new("coref_head_clusters_2");
        h2.push(SpanRecord::new(6, 7)); // ball
        h2.push(SpanRecord::new(10, 11)); // it
        pred.set_span_group("coref_head_clusters_1", h1.clone())
            .unwrap();
        pred.set_span_group("coref_head_clusters_2", h2.clone())
            .unwrap();
        ref_doc.set_span_group("coref_head_clusters_1", h1).unwrap();
        ref_doc.set_span_group("coref_head_clusters_2", h2).unwrap();

        let mut c1 = SpanGroup::new("coref_clusters_1");
        c1.push(SpanRecord::new(0, 2)); // John Smith
        c1.push(SpanRecord::new(8, 9)); // he
        let mut c2 = SpanGroup::new("coref_clusters_2");
        c2.push(SpanRecord::new(5, 7)); // red ball
        c2.push(SpanRecord::new(10, 11)); // it
        ref_doc.set_span_group("coref_clusters_1", c1).unwrap();
        ref_doc.set_span_group("coref_clusters_2", c2).unwrap();

        let eg = Example::new(pred.clone(), ref_doc.clone()).unwrap();

        let mut pipe = SpanResolver::new(
            Arc::clone(nlp.vocab()),
            compact_resolver_model(DEFAULT_CLUSTER_HEAD_PREFIX),
            "span_resolver",
            DEFAULT_CLUSTER_HEAD_PREFIX,
            DEFAULT_CLUSTER_PREFIX,
            ConfigSection::new(),
        )
        .unwrap();

        // Uninitialized -> E109
        let uninit_err = pipe.predict(&[pred.clone()]).unwrap_err();
        assert_eq!(uninit_err.code(), Some("E109"));

        TrainableComponent::initialize(&mut pipe, std::slice::from_ref(&eg), None, 5).unwrap();

        // Empty doc and doc with zero input clusters pass safely
        let mut empty_doc = nlp.make_doc("").unwrap();
        let mut no_clusters_doc = nlp.make_doc("She gave me her pen.").unwrap();
        pipe.call(&mut empty_doc).unwrap();
        pipe.call(&mut no_clusters_doc).unwrap();
        assert!(no_clusters_doc.spans().is_empty());

        // Overfit convergence
        let mut opt = Optimizer::adam(AdamConfig {
            learn_rate: FloatSchedule::constant(0.01).unwrap(),
            ..AdamConfig::default()
        })
        .unwrap();
        let mut first_loss = None;
        let mut last_loss = 0.0;
        for _ in 0..35 {
            let mut losses = BTreeMap::new();
            pipe.update(
                std::slice::from_ref(&eg),
                0.0,
                Some(&mut opt),
                Some(&mut losses),
            )
            .unwrap();
            let l = losses["span_resolver"];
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

        let mut out_doc = pred.clone();
        pipe.call(&mut out_doc).unwrap();
        let eval_eg = Example::new(out_doc.clone(), ref_doc.clone()).unwrap();
        let scores = pipe.score(&[eval_eg]).unwrap();
        let ScoreValue::Scalar(acc) = scores["span_coref_clusters_accuracy"] else {
            panic!("expected scalar accuracy");
        };
        assert!(
            acc >= 0.75,
            "expected converged accuracy >= 0.75, got {acc}"
        );

        // Bytes roundtrip produces identical output
        let bytes = pipe.to_bytes(&[]).unwrap();
        let mut restored = SpanResolver::new(
            Arc::clone(nlp.vocab()),
            compact_resolver_model(DEFAULT_CLUSTER_HEAD_PREFIX),
            "span_resolver",
            DEFAULT_CLUSTER_HEAD_PREFIX,
            DEFAULT_CLUSTER_PREFIX,
            ConfigSection::new(),
        )
        .unwrap();
        restored.from_bytes(&bytes, &[]).unwrap();
        let mut out_doc2 = pred.clone();
        restored.call(&mut out_doc2).unwrap();
        assert_eq!(
            get_clusters_from_doc(&out_doc, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap(),
            get_clusters_from_doc(&out_doc2, false, Some(DEFAULT_CLUSTER_PREFIX)).unwrap()
        );
    }
}
