//! `SpanCategorizer` neural span classification component (`"spancat"`, `"spancat_singlelabel"`) (`DQ-137`).

use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::registry::RegistryHub;
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_tensor::{Floats2d, Ops, Ragged};

use crate::models::{
    SpanSuggester, build_hash_embed_cnn_tok2vec, build_linear_logistic, build_mean_max_reducer,
    build_spancat_model, builtin_registry_hub, resolve_suggester_from_section,
};
use crate::pipeline::tagger::argmax_f32_row;
use crate::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, cfg_opt_f32, cfg_opt_string, cfg_opt_usize,
    extract_string_labels_from_cfg, resolve_component_model, sync_string_labels_to_cfg,
    validate_non_empty_label,
};
use crate::thinc::layers::softmax;
use crate::thinc::model::{Model, ModelContext, ThincValue};

// DD:DQ-137 — Implement SpanCategorizer (spancat, spancat_singlelabel) with SpanSuggester, SpanGroup scores, negative class, greedy overlap filter, and E1051 validation.

/// Default key under `doc.spans()` written by [`SpanCategorizer`].
pub const DEFAULT_SPANCAT_KEY: &str = "sc";

/// Neural candidate-span categorizer (`"spancat"` and `"spancat_singlelabel"`) (`DQ-137`).
#[derive(Debug, Clone)]
pub struct SpanCategorizer {
    core: TrainablePipeCore,
    suggester: SpanSuggester,
    labels: Vec<String>,
    spans_key: String,
    threshold: f32,
    max_positive: Option<usize>,
    allow_overlap: bool,
    singlelabel: bool,
    negative_weight: f32,
}

impl SpanCategorizer {
    /// Construct a new [`SpanCategorizer`] component.
    ///
    /// Returns [`SpacyError::Domain`] (`E1051`) if `!allow_overlap` while `!singlelabel` and
    /// `max_positive` is `None` or `> 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        suggester: SpanSuggester,
        name: impl Into<String>,
        spans_key: impl Into<String>,
        threshold: f32,
        max_positive: Option<usize>,
        allow_overlap: bool,
        singlelabel: bool,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        if !allow_overlap && !singlelabel && max_positive.is_none_or(|m| m > 1) {
            return Err(SpacyError::domain(
                "E1051",
                "SpanCategorizer cannot set allow_overlap=false when max_positive is None or greater than 1.",
            ));
        }
        let labels = extract_string_labels_from_cfg(&cfg)?;
        let negative_weight = cfg_opt_f32(&cfg, "negative_weight", 1.0)?;
        let spans_key = spans_key.into();
        cfg.insert("spans_key", ConfigValue::String(spans_key.clone()));
        cfg.insert("threshold", ConfigValue::Float(f64::from(threshold)));
        cfg.insert(
            "max_positive",
            match max_positive {
                Some(m) => ConfigValue::Int(m as i64),
                None => ConfigValue::Null,
            },
        );
        cfg.insert("allow_overlap", ConfigValue::Bool(allow_overlap));
        cfg.insert("singlelabel", ConfigValue::Bool(singlelabel));
        cfg.insert(
            "negative_weight",
            ConfigValue::Float(f64::from(negative_weight)),
        );
        sync_string_labels_to_cfg(&mut cfg, &labels);

        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            suggester,
            labels,
            spans_key,
            threshold,
            max_positive,
            allow_overlap,
            singlelabel,
            negative_weight,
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
        // DD:DQ-190 — Expose SpanCategorizer core, expected_n_o, and negative_weight accessors for Layer 7 training.
        &self.core
    }

    /// Mutably borrow the underlying [`TrainablePipeCore`] (`DQ-190`).
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TrainablePipeCore {
        &mut self.core
    }

    /// Return the configured negative-class weight for single-label loss (default `1.0`) (`DQ-190`).
    #[must_use]
    pub const fn negative_weight(&self) -> f32 {
        self.negative_weight
    }

    /// Return the `doc.spans()` key populated by this component (default `"sc"`).
    #[must_use]
    pub fn spans_key(&self) -> &str {
        &self.spans_key
    }

    /// Return the configured score threshold.
    #[must_use]
    pub const fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Update the span score threshold in both the cached field and component `cfg`.
    pub fn set_threshold(&mut self, threshold: f32) -> Result<()> {
        if !threshold.is_finite() {
            return Err(SpacyError::InvalidInput(format!(
                "SpanCategorizer threshold must be finite, got {threshold}."
            )));
        }
        self.threshold = threshold;
        self.core
            .cfg_mut()
            .insert("threshold", ConfigValue::Float(f64::from(threshold)));
        Ok(())
    }

    /// Return the maximum number of positive labels assigned per candidate span (`None` = unlimited).
    #[must_use]
    pub const fn max_positive(&self) -> Option<usize> {
        self.max_positive
    }

    /// Return whether overlapping spans are permitted in the output `SpanGroup`.
    #[must_use]
    pub const fn allow_overlap(&self) -> bool {
        self.allow_overlap
    }

    /// Return `true` if this component runs in single-label exclusive mode (`nO = len(labels) + 1`).
    #[must_use]
    pub const fn is_singlelabel(&self) -> bool {
        self.singlelabel
    }

    /// Borrow the configured [`SpanSuggester`].
    #[must_use]
    pub fn suggester(&self) -> &SpanSuggester {
        &self.suggester
    }

    /// Re-resolve `cfg["suggester"]` using an explicit [`RegistryHub`] (`DQ-263`, `DQ-267`).
    pub fn sync_suggester_with_hub(&mut self, hub: &RegistryHub) -> Result<()> {
        // DD:DQ-263 — Allow SpanCategorizer to resolve external @misc suggesters using a caller-supplied RegistryHub.
        if let Some(ConfigValue::Section(sug_sec)) = self.core.cfg().get("suggester") {
            self.suggester = resolve_suggester_from_section(sug_sec, hub)?;
        }
        Ok(())
    }

    /// Return the expected output class count (`labels.len() + 1` in single-label mode, else `labels.len()`) (`DQ-190`).
    #[must_use]
    pub fn expected_n_o(&self) -> usize {
        if self.singlelabel {
            self.labels.len() + 1
        } else {
            self.labels.len()
        }
    }

    /// Suggest candidate spans and compute their neural scores `(candidates, scores)`.
    pub fn predict(&self, docs: &[Doc]) -> Result<(Ragged<i32>, Floats2d)> {
        let expected_n_o = self.expected_n_o();
        self.core
            .require_labels_and_dim(self.labels.len(), expected_n_o)?;
        self.core.require_initialized()?;
        let indices = self.suggester.suggest(docs, &self.spans_key)?;
        if docs.is_empty() || indices.data.nrows() == 0 {
            return Ok((indices, Floats2d::zeros(0, expected_n_o)?));
        }

        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let input = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::RaggedI32(indices.clone())),
        );
        let out = self.core.model().predict(input, &ctx)?;
        let scores = out.into_floats2d()?;
        if scores.nrows() != indices.data.nrows() {
            return Err(SpacyError::Tensor(format!(
                "SpanCategorizer score rows {} do not match candidate count {}",
                scores.nrows(),
                indices.data.nrows()
            )));
        }
        if scores.ncols() != expected_n_o {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "SpanCategorizer score columns {} do not match expected output width {expected_n_o}.",
                    scores.ncols()
                ),
            ));
        }
        Ok((indices, scores))
    }

    /// Materialize predicted spans and `SpanGroup.attrs["scores"]` (`ExtValue::Array(Vec<ExtValue::Float>)`) onto `docs`.
    pub fn set_annotations(&self, docs: &mut [Doc], preds: &(Ragged<i32>, Floats2d)) -> Result<()> {
        let (indices, scores) = preds;
        if indices.lengths.len() != docs.len() {
            return Err(SpacyError::Tensor(format!(
                "SpanCategorizer.set_annotations length mismatch: {} docs vs {} candidate groups",
                docs.len(),
                indices.lengths.len()
            )));
        }
        let idx_slice = indices.data.as_slice()?;
        let neg_class_idx = self.labels.len();
        let mut offset = 0usize;

        for (d, doc) in docs.iter_mut().enumerate() {
            let n_spans = indices.lengths.as_slice()?[d] as usize;
            if n_spans == 0 {
                let mut empty_group = SpanGroup::new(&self.spans_key);
                empty_group
                    .attrs_mut()
                    .insert(String::from("scores"), ExtValue::Array(Vec::new()));
                doc.set_span_group(&self.spans_key, empty_group)?;
                continue;
            }

            // (start, end, label_idx, score)
            let mut proposals: Vec<(usize, usize, usize, f32)> = Vec::new();
            for s in 0..n_spans {
                let row_idx = offset + s;
                let start = idx_slice[row_idx * 2] as usize;
                let end = idx_slice[row_idx * 2 + 1] as usize;
                let row = scores.row(row_idx).ok_or_else(|| {
                    SpacyError::Internal(String::from("spancat score row out of bounds"))
                })?;

                if self.singlelabel {
                    let best = argmax_f32_row(row)?;
                    if best != neg_class_idx && row[best] >= self.threshold {
                        proposals.push((start, end, best, row[best]));
                    }
                } else {
                    let mut positives: Vec<(usize, f32)> = Vec::new();
                    for (label_idx, &sc) in row.iter().enumerate() {
                        if !sc.is_finite() {
                            return Err(SpacyError::Tensor(format!(
                                "SpanCategorizer produced non-finite score {sc}"
                            )));
                        }
                        if sc >= self.threshold {
                            positives.push((label_idx, sc));
                        }
                    }
                    positives.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    if let Some(limit) = self.max_positive {
                        positives.truncate(limit);
                    }
                    for (label_idx, sc) in positives {
                        proposals.push((start, end, label_idx, sc));
                    }
                }
            }
            offset += n_spans;

            if !self.allow_overlap {
                // Greedy highest-score non-overlapping selection (deterministic tie-break).
                proposals.sort_by(|a, b| {
                    b.3.total_cmp(&a.3)
                        .then_with(|| a.0.cmp(&b.0))
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                let mut seen = vec![false; doc.len()];
                let mut filtered = Vec::with_capacity(proposals.len());
                for item in proposals {
                    let (start, end, _, _) = item;
                    if end <= doc.len() && !seen[start..end].iter().any(|&used| used) {
                        for flag in &mut seen[start..end] {
                            *flag = true;
                        }
                        filtered.push(item);
                    }
                }
                proposals = filtered;
            }

            let mut group = SpanGroup::new(&self.spans_key);
            let mut score_vals = Vec::with_capacity(proposals.len());
            for (start, end, label_idx, sc) in proposals {
                let label_name = self.labels.get(label_idx).ok_or_else(|| {
                    SpacyError::Internal(String::from("spancat label index out of bounds"))
                })?;
                let label_hash = doc.vocab().strings().add(label_name)?;
                group.push(SpanRecord::with_label(start, end, label_hash));
                score_vals.push(ExtValue::Float(f64::from(sc)));
            }
            group
                .attrs_mut()
                .insert(String::from("scores"), ExtValue::Array(score_vals));
            doc.set_span_group(&self.spans_key, group)?;
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg = self.core.cfg().clone();
        self.labels = extract_string_labels_from_cfg(&cfg)?;
        self.spans_key = cfg_opt_string(&cfg, "spans_key", &self.spans_key)?;
        self.threshold = cfg_opt_f32(&cfg, "threshold", self.threshold)?;
        self.max_positive = cfg_opt_usize(&cfg, "max_positive", self.max_positive)?;
        self.allow_overlap = cfg_opt_bool(&cfg, "allow_overlap", self.allow_overlap)?;
        self.singlelabel = cfg_opt_bool(&cfg, "singlelabel", self.singlelabel)?;
        self.negative_weight = cfg_opt_f32(&cfg, "negative_weight", self.negative_weight)?;
        if let Some(ConfigValue::Section(sug_sec)) = cfg.get("suggester") {
            let matches_registered = matches!(
                &self.suggester,
                SpanSuggester::Registered { config, .. } if config == sug_sec
            );
            if !matches_registered {
                let hub = builtin_registry_hub()?;
                self.suggester = resolve_suggester_from_section(sug_sec, &hub)?;
            }
        }
        Ok(())
    }

    fn ensure_serializable_suggester(&self, exclude: &[&str]) -> Result<ConfigSection> {
        let mut cfg = self.core.cfg().clone();
        if !exclude.contains(&"cfg") {
            let sug_sec = self.suggester.to_config_section()?;
            cfg.insert("suggester", ConfigValue::Section(sug_sec));
        }
        Ok(cfg)
    }
}

impl Pipe for SpanCategorizer {
    fn name(&self) -> &str {
        self.core.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let preds = self.predict(docs)?;
        self.set_annotations(docs, &preds)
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
        let cfg_with_sug = self.ensure_serializable_suggester(exclude)?;
        let mut temp = self.core.clone();
        temp.set_cfg(cfg_with_sug);
        temp.to_bytes_with_extras(exclude, Vec::new())
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.core
            .from_bytes_with_extras(bytes, exclude, Vec::new())?;
        self.sync_from_cfg()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        let cfg_with_sug = self.ensure_serializable_suggester(exclude)?;
        let mut temp = self.core.clone();
        temp.set_cfg(cfg_with_sug);
        temp.to_disk_with_extras(path, exclude, Vec::new())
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

impl TrainablePipe for SpanCategorizer {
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
                    "Cannot initialize SpanCategorizer '{}' without at least one registered label.",
                    self.core.name()
                ),
            ));
        }
        let n_o = self.expected_n_o();
        let hidden = self
            .core
            .model()
            .get_ref("reducer")
            .ok()
            .and_then(|r| r.maybe_get_dim("nO"));
        self.core.model_mut().set_dim("nO", n_o, true)?;
        if let Ok(scorer) = self.core.model_mut().get_ref_mut("scorer") {
            scorer.set_dim("nO", n_o, true)?;
            if let Some(h) = hidden {
                if scorer.maybe_get_dim("nI").is_none() {
                    scorer.set_dim("nI", h, true)?;
                }
                if let Some(first) = scorer.layers.first_mut() {
                    first.set_dim("nO", n_o, true)?;
                    if first.maybe_get_dim("nI").is_none() {
                        first.set_dim("nI", h, true)?;
                    }
                }
            } else if let Some(first) = scorer.layers.first_mut() {
                first.set_dim("nO", n_o, true)?;
            }
        }
        // Also ensure reducer Maxout nI is inferred from 4 * tok2vec.nO when available.
        let t2v_width = self
            .core
            .model()
            .get_ref("tok2vec")
            .ok()
            .and_then(|t| t.maybe_get_dim("nO"));
        if let Some(w) = t2v_width
            && let Ok(reducer) = self.core.model_mut().get_ref_mut("reducer")
            && let Some(maxout_layer) = reducer.layers.get_mut(1)
            && maxout_layer.maybe_get_dim("nI").is_none()
        {
            maxout_layer.set_dim("nI", w * 4, true)?;
        }
        self.core.initialize_model(seed)
    }
}

fn resolve_component_suggester(ctx: &FactoryContext<'_>) -> Result<SpanSuggester> {
    match ctx.pipe_cfg().get("suggester") {
        None | Some(ConfigValue::Null) => Ok(SpanSuggester::Ngram {
            sizes: vec![1, 2, 3],
        }),
        Some(ConfigValue::Section(sec)) => {
            if let Some(hub) = ctx.registry_hub() {
                resolve_suggester_from_section(sec, hub)
            } else {
                let fallback = builtin_registry_hub()?;
                resolve_suggester_from_section(sec, &fallback)
            }
        }
        Some(other) => Err(SpacyError::Config(format!(
            "component '{}' expected a [suggester] section, got {other:?}",
            ctx.name()
        ))),
    }
}

fn spancat_default_config(singlelabel: bool) -> ConfigSection {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert(
        "spans_key",
        ConfigValue::String(String::from(DEFAULT_SPANCAT_KEY)),
    );
    default_cfg.insert(
        "threshold",
        ConfigValue::Float(if singlelabel { 0.0 } else { 0.5 }),
    );
    default_cfg.insert(
        "max_positive",
        if singlelabel {
            ConfigValue::Int(1)
        } else {
            ConfigValue::Null
        },
    );
    default_cfg.insert("allow_overlap", ConfigValue::Bool(true));

    let mut sug = ConfigSection::new();
    sug.insert(
        "@misc",
        ConfigValue::String(String::from("spacy.ngram_suggester.v1")),
    );
    sug.insert(
        "sizes",
        ConfigValue::Array(vec![
            ConfigValue::Int(1),
            ConfigValue::Int(2),
            ConfigValue::Int(3),
        ]),
    );
    default_cfg.insert("suggester", ConfigValue::Section(sug));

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

    let mut reducer = ConfigSection::new();
    reducer.insert(
        "@layers",
        ConfigValue::String(String::from("spacy.mean_max_reducer.v1")),
    );
    reducer.insert("hidden_size", ConfigValue::Int(128));

    let mut scorer = ConfigSection::new();
    if singlelabel {
        scorer.insert("@layers", ConfigValue::String(String::from("Softmax.v1")));
    } else {
        scorer.insert(
            "@layers",
            ConfigValue::String(String::from("spacy.LinearLogistic.v1")),
        );
    }
    scorer.insert("nO", ConfigValue::Null);
    scorer.insert("nI", ConfigValue::Null);

    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.SpanCategorizer.v1")),
    );
    model_sec.insert("tok2vec", ConfigValue::Section(t2v));
    model_sec.insert("reducer", ConfigValue::Section(reducer));
    model_sec.insert("scorer", ConfigValue::Section(scorer));
    default_cfg.insert("model", ConfigValue::Section(model_sec));

    default_cfg
}

/// Default [`FactoryMeta`] for `"spancat"`.
#[must_use]
pub fn spancat_factory_meta() -> FactoryMeta {
    FactoryMeta::new("spancat")
        .with_assigns(["doc.spans"])
        .with_default_config(spancat_default_config(false))
}

/// Default [`FactoryMeta`] for `"spancat_singlelabel"`.
#[must_use]
pub fn spancat_singlelabel_factory_meta() -> FactoryMeta {
    FactoryMeta::new("spancat_singlelabel")
        .with_assigns(["doc.spans"])
        .with_default_config(spancat_default_config(true))
}

/// Register both `"spancat"` and `"spancat_singlelabel"` neural factories into `registry`.
pub fn register_spancat_factories(registry: &mut FactoryRegistry) -> Result<()> {
    if !registry.has_factory("spancat") {
        let meta = spancat_factory_meta();
        registry.register_factory("spancat", meta, |ctx: &FactoryContext<'_>| {
            let spans_key = cfg_opt_string(ctx.pipe_cfg(), "spans_key", DEFAULT_SPANCAT_KEY)?;
            let threshold = cfg_opt_f32(ctx.pipe_cfg(), "threshold", 0.5)?;
            let max_positive = cfg_opt_usize(ctx.pipe_cfg(), "max_positive", None)?;
            let allow_overlap = cfg_opt_bool(ctx.pipe_cfg(), "allow_overlap", true)?;
            let suggester = resolve_component_suggester(ctx)?;
            let model = resolve_component_model(ctx, || {
                let t2v = build_hash_embed_cnn_tok2vec(96, 4, 2000, 1, 3, true, false)?;
                let reducer = build_mean_max_reducer(128)?;
                let scorer = build_linear_logistic(None, Some(128))?;
                build_spancat_model(t2v, reducer, scorer)
            })?;
            let mut cfg = ConfigSection::new();
            if let Some(labels_val) = ctx.pipe_cfg().get("labels") {
                cfg.insert("labels", labels_val.clone());
            }
            Ok(Box::new(SpanCategorizer::new(
                Arc::clone(ctx.vocab()),
                model,
                suggester,
                ctx.name(),
                spans_key,
                threshold,
                max_positive,
                allow_overlap,
                false,
                cfg,
            )?))
        })?;
    }

    if !registry.has_factory("spancat_singlelabel") {
        let meta = spancat_singlelabel_factory_meta();
        registry.register_factory("spancat_singlelabel", meta, |ctx: &FactoryContext<'_>| {
            let spans_key = cfg_opt_string(ctx.pipe_cfg(), "spans_key", DEFAULT_SPANCAT_KEY)?;
            let threshold = cfg_opt_f32(ctx.pipe_cfg(), "threshold", 0.0)?;
            let allow_overlap = cfg_opt_bool(ctx.pipe_cfg(), "allow_overlap", true)?;
            let suggester = resolve_component_suggester(ctx)?;
            let model = resolve_component_model(ctx, || {
                let t2v = build_hash_embed_cnn_tok2vec(96, 4, 2000, 1, 3, true, false)?;
                let reducer = build_mean_max_reducer(128)?;
                let scorer = softmax(None, Some(128));
                build_spancat_model(t2v, reducer, scorer)
            })?;
            let mut cfg = ConfigSection::new();
            if let Some(labels_val) = ctx.pipe_cfg().get("labels") {
                cfg.insert("labels", labels_val.clone());
            }
            Ok(Box::new(SpanCategorizer::new(
                Arc::clone(ctx.vocab()),
                model,
                suggester,
                ctx.name(),
                spans_key,
                threshold,
                Some(1),
                allow_overlap,
                true,
                cfg,
            )?))
        })?;
    }

    Ok(())
}
