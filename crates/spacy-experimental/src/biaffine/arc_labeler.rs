//! Biaffine dependency arc relation labeler (`"experimental_arc_labeler"`) (`DQ-271`).

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_ml::models::build_hash_embed_cnn_tok2vec;
use spacy_ml::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, extract_string_labels_from_cfg,
    resolve_component_model, sync_string_labels_to_cfg, validate_non_empty_label,
};
use spacy_ml::thinc::model::{Model, ModelContext, ThincValue};
use spacy_tensor::{Floats2d, Ints1d, Ops};
use spacy_training::components::{
    accumulate_loss, derive_step_seed, ensure_loss_key, finish_update_core, validate_dropout,
    validate_finite_loss,
};
use spacy_training::example::Example;
use spacy_training::optimizer::Optimizer;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::{ScorablePipe, TrainableComponent};

use crate::layers::build_bilinear;
use crate::scorers::biaffine_parser_score;

// DD:DQ-271 — Implement ArcLabeler (experimental_arc_labeler) using Bilinear classifier, label sync, teacher-forced gold heads, and masked multi-class loss.

fn argmax_f32_row(row: &[f32]) -> Result<usize> {
    if row.is_empty() {
        return Err(SpacyError::Tensor(String::from(
            "ArcLabeler cannot take argmax over empty score row",
        )));
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in row.iter().enumerate() {
        if !val.is_finite() {
            return Err(SpacyError::Tensor(format!(
                "ArcLabeler produced non-finite class score {val}"
            )));
        }
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    Ok(best_idx)
}

/// Biaffine dependency relation labeler (`"experimental_arc_labeler"`) (`DQ-271`).
#[derive(Debug, Clone)]
pub struct ArcLabeler {
    core: TrainablePipeCore,
    labels: Vec<String>,
    overwrite: bool,
}

impl ArcLabeler {
    /// Construct a new [`ArcLabeler`] wrapping `model`.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        overwrite: bool,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        let labels = extract_string_labels_from_cfg(&cfg)?;
        cfg.insert("overwrite", ConfigValue::Bool(overwrite));
        sync_string_labels_to_cfg(&mut cfg, &labels);
        Ok(Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            labels,
            overwrite,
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

    /// Return whether existing dependency labels may be overwritten.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    fn heads_predicted(docs: &[Doc]) -> Ints1d {
        let mut heads = Vec::new();
        for doc in docs {
            let offset = heads.len();
            for token in doc.iter() {
                heads.push((offset + token.head().i()) as i32);
            }
        }
        Ints1d::from_vec(heads)
    }

    fn heads_gold(examples: &[Example]) -> Result<Ints1d> {
        let mut heads = Vec::new();
        for eg in examples {
            let (aligned_heads, _) = eg.get_aligned_parse(false)?;
            let offset = heads.len();
            for (idx, head_opt) in aligned_heads.iter().enumerate() {
                let target = match head_opt {
                    Some(h) if *h < eg.predicted.len() => offset + *h,
                    _ => offset + idx,
                };
                heads.push(target as i32);
            }
        }
        Ok(Ints1d::from_vec(heads))
    }

    /// Predict class label indices for every token across `docs` using existing `token.head`.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<usize>> {
        self.core
            .require_labels_and_dim(self.labels.len(), self.labels.len())?;
        self.core.require_initialized()?;
        let total_tokens: usize = docs.iter().map(Doc::len).sum();
        if docs.is_empty() || total_tokens == 0 {
            return Ok(Vec::new());
        }

        let heads = Self::heads_predicted(docs);
        let input = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::Ints1d(heads)),
        );
        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let scores = self.core.model().predict(input, &ctx)?.into_floats2d()?;
        if scores.nrows() != total_tokens || scores.ncols() != self.labels.len() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "ArcLabeler '{}' output shape {:?} does not match expected ({total_tokens}, {}).",
                    self.core.name(),
                    scores.shape(),
                    self.labels.len()
                ),
            ));
        }

        let mut preds = Vec::with_capacity(total_tokens);
        for r in 0..total_tokens {
            let row = scores.row(r).ok_or_else(|| {
                SpacyError::Internal(String::from("ArcLabeler score row out of bounds"))
            })?;
            preds.push(argmax_f32_row(row)?);
        }
        Ok(preds)
    }

    /// Write predicted dependency labels onto `docs`, enforcing `E030` if sentence boundaries are
    /// unset and setting `"ROOT"` for self-headed root tokens.
    pub fn set_annotations(&self, docs: &mut [Doc], predictions: &[usize]) -> Result<()> {
        let mut offset = 0usize;
        for doc in docs {
            let sent_ranges: Vec<(usize, usize)> = doc
                .sents()?
                .into_iter()
                .map(|s| (s.start(), s.end()))
                .collect();
            for (sent_start, sent_end) in sent_ranges {
                for tok_i in sent_start..sent_end {
                    let pred_idx = *predictions.get(offset).ok_or_else(|| {
                        SpacyError::Tensor(format!(
                            "ArcLabeler prediction index {offset} out of range (len={})",
                            predictions.len()
                        ))
                    })?;
                    let label = self.labels.get(pred_idx).ok_or_else(|| {
                        SpacyError::Internal(format!(
                            "ArcLabeler predicted label index {pred_idx} out of range"
                        ))
                    })?;
                    let is_root = doc.get(tok_i).is_some_and(|t| t.head().i() == tok_i);
                    let final_label = if is_root { "ROOT" } else { label.as_str() };
                    if let Some(mut tok) = doc.token_mut(tok_i) {
                        tok.set_dep_str(final_label)?;
                    }
                    offset += 1;
                }
            }
        }
        if offset != predictions.len() {
            return Err(SpacyError::Tensor(format!(
                "ArcLabeler.set_annotations offset mismatch: consumed {offset} tokens vs {} predictions",
                predictions.len()
            )));
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg = self.core.cfg().clone();
        self.labels = extract_string_labels_from_cfg(&cfg)?;
        self.overwrite = cfg_opt_bool(&cfg, "overwrite", self.overwrite)?;
        Ok(())
    }

    fn initialize_from_cfg_dims(&mut self) -> Result<()> {
        let n_o = self.labels.len();
        let cfg_ni = match self.core.cfg().get("nI") {
            Some(ConfigValue::Int(ni)) if *ni > 0 => Some(*ni as usize),
            _ => None,
        };
        if let Ok(bi) = self.core.model_mut().get_ref_mut("bilinear") {
            if let Some(ni) = cfg_ni
                && bi.has_dim("nI").is_none()
            {
                bi.set_dim("nI", ni, true)?;
            }
            if n_o > 0 && bi.has_dim("nO").is_none() {
                bi.set_dim("nO", n_o, true)?;
            }
        }
        if !self.core.model().is_initialized() {
            self.core.initialize_model(0)?;
        }
        Ok(())
    }
}

impl Pipe for ArcLabeler {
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

impl TrainablePipe for ArcLabeler {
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
                    "Cannot initialize ArcLabeler '{}' without at least one registered label.",
                    self.core.name()
                ),
            ));
        }
        let n_o = self.labels.len();
        if let Ok(bi) = self.core.model_mut().get_ref_mut("bilinear") {
            bi.set_dim("nO", n_o, true)?;
        }
        self.core.initialize_model(seed)?;
        if let Ok(bi) = self.core.model().get_ref("bilinear")
            && let Ok(ni) = bi.get_dim("nI")
        {
            self.core
                .cfg_mut()
                .insert("nI", ConfigValue::Int(ni as i64));
        }
        Ok(())
    }
}

impl ScorablePipe for ArcLabeler {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        biaffine_parser_score(examples)
    }
}

impl TrainableComponent for ArcLabeler {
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
                    "Component '{}' requires at least one sample Example for initialize.",
                    self.core.name()
                ),
            ));
        }
        let mut discovered: BTreeSet<String> = BTreeSet::new();
        for eg in examples {
            for tok in eg.reference.iter() {
                if tok.dep() != 0 {
                    let dep_str = tok.dep_()?;
                    if !dep_str.is_empty() {
                        discovered.insert(dep_str.to_string());
                    }
                }
            }
        }
        for label in discovered {
            self.add_label(&label)?;
        }
        if self.labels.is_empty() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "Cannot initialize ArcLabeler '{}' without at least one registered label.",
                    self.core.name()
                ),
            ));
        }

        let n_o = self.labels.len();
        if let Ok(bi) = self.core.model_mut().get_ref_mut("bilinear") {
            bi.set_dim("nO", n_o, true)?;
        }

        let sample_exs: Vec<Example> = examples.iter().take(10).cloned().collect();
        let doc_sample: Vec<Doc> = sample_exs.iter().map(|eg| eg.predicted.clone()).collect();
        let heads_sample = Self::heads_gold(&sample_exs)?;
        let total_tokens: usize = doc_sample.iter().map(Doc::len).sum();
        let x_val = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::Ints1d(heads_sample)),
        );
        let y_val = ThincValue::Floats2d(Floats2d::zeros(total_tokens, n_o)?);

        self.core
            .initialize_model_with_samples(&doc_sample, Some(&x_val), Some(&y_val), seed)?;
        if let Ok(bi) = self.core.model().get_ref("bilinear")
            && let Ok(ni) = bi.get_dim("nI")
        {
            self.core
                .cfg_mut()
                .insert("nI", ConfigValue::Int(ni as i64));
        }
        Ok(())
    }

    fn resume_training(&mut self, _seed: u64) -> Result<()> {
        self.core
            .require_labels_and_dim(self.labels.len(), self.labels.len())?;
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
        self.core
            .require_labels_and_dim(self.labels.len(), self.labels.len())?;
        self.core.require_initialized()?;

        let docs: Vec<Doc> = examples.iter().map(|eg| eg.predicted.clone()).collect();
        if !docs.iter().any(|d| !d.is_empty()) {
            return Ok(());
        }

        let gold_heads = Self::heads_gold(examples)?;
        let seed = derive_step_seed(None, self.core.name(), &docs, sgd.as_deref());
        let ops_arc = self.core.ops_arc();
        let input = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::Ints1d(gold_heads)),
        );
        let (scores, bp) = {
            let ctx = ModelContext::new(ops_arc.as_ref(), &docs, true).with_seed(seed);
            self.core.model().begin_update(input, &ctx)?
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
        let rows = scores_mat.nrows();
        let cols = scores_mat.ncols();
        let label_to_i: BTreeMap<&str, usize> = self
            .labels
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();

        let mut target = vec![0.0_f32; rows * cols];
        let mut mask = vec![0.0_f32; rows];
        let mut offset = 0usize;

        for eg in examples {
            let (aligned_heads, aligned_labels) = eg.get_aligned_parse(false)?;
            for tok in eg.predicted.iter() {
                if let (Some(_gold_head), Some(gold_label)) =
                    (aligned_heads[tok.i()], aligned_labels[tok.i()].as_deref())
                    && let Some(&cls_idx) = label_to_i.get(gold_label)
                    && offset < rows
                    && cls_idx < cols
                {
                    target[offset * cols + cls_idx] = 1.0;
                    mask[offset] = 1.0;
                }
                offset += 1;
            }
        }
        if offset != rows {
            return Err(SpacyError::Tensor(format!(
                "ArcLabeler::get_loss row mismatch: expected {offset} tokens, got {rows}"
            )));
        }

        let s_slice = scores_mat.as_slice()?;
        let mut d_data = vec![0.0_f32; rows * cols];
        let mut loss = 0.0_f64;
        for (r, &m) in mask.iter().enumerate().take(rows) {
            if m == 0.0 {
                continue;
            }
            let base = r * cols;
            for c in 0..cols {
                if target[base + c] > 0.0 {
                    let p = s_slice[base + c].max(1e-12_f32);
                    loss -= f64::from(p).ln();
                    d_data[base + c] = -1.0_f32 / p;
                }
            }
        }
        let loss = validate_finite_loss(loss, self.core.name())?;
        Ok((
            loss,
            ThincValue::Floats2d(Floats2d::from_vec(rows, cols, d_data)?),
        ))
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        finish_update_core(&mut self.core, sgd)
    }
}

/// Build the default `ArcLabeler` model matching upstream `default_model_config`.
pub fn build_default_arc_labeler_model() -> Result<Model> {
    let t2v = build_hash_embed_cnn_tok2vec(96, 4, 300, 1, 3, true, false)?;
    build_bilinear(t2v, None, 64, 0.1)
}

fn arc_labeler_default_config() -> ConfigSection {
    let mut cfg = ConfigSection::new();
    cfg.insert("overwrite", ConfigValue::Bool(false));

    let mut scorer = ConfigSection::new();
    scorer.insert(
        "@scorers",
        ConfigValue::String(String::from("spacy-experimental.biaffine_parser_scorer.v1")),
    );
    cfg.insert("scorer", ConfigValue::Section(scorer));

    let mut t2v = ConfigSection::new();
    t2v.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.HashEmbedCNN.v2")),
    );
    t2v.insert("pretrained_vectors", ConfigValue::Bool(false));
    t2v.insert("width", ConfigValue::Int(96));
    t2v.insert("depth", ConfigValue::Int(4));
    t2v.insert("embed_size", ConfigValue::Int(300));
    t2v.insert("window_size", ConfigValue::Int(1));
    t2v.insert("maxout_pieces", ConfigValue::Int(3));
    t2v.insert("subword_features", ConfigValue::Bool(true));

    let mut model = ConfigSection::new();
    model.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy-experimental.Bilinear.v1")),
    );
    model.insert("hidden_width", ConfigValue::Int(64));
    model.insert("nO", ConfigValue::Null);
    model.insert("dropout", ConfigValue::Float(0.1));
    model.insert("tok2vec", ConfigValue::Section(t2v));
    cfg.insert("model", ConfigValue::Section(model));
    cfg
}

/// Default [`FactoryMeta`] for `"experimental_arc_labeler"`.
#[must_use]
pub fn arc_labeler_factory_meta() -> FactoryMeta {
    let mut weights = BTreeMap::new();
    weights.insert(String::from("dep_las"), Some(1.0));
    weights.insert(String::from("bound_dep_las"), Some(0.0));
    FactoryMeta::new("experimental_arc_labeler")
        .with_assigns(["token.dep"])
        .with_default_config(arc_labeler_default_config())
        .with_default_score_weights(weights)
}

/// Register `"experimental_arc_labeler"` into `registry`.
pub fn register_arc_labeler_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = arc_labeler_factory_meta();
    registry.register_factory(
        "experimental_arc_labeler",
        meta,
        |ctx: &FactoryContext<'_>| {
            let overwrite = cfg_opt_bool(ctx.pipe_cfg(), "overwrite", false)?;
            let model = resolve_component_model(ctx, build_default_arc_labeler_model)?;
            let mut cfg = ConfigSection::new();
            if let Some(labels) = ctx.pipe_cfg().get("labels") {
                cfg.insert("labels", labels.clone());
            }
            Ok(Box::new(ArcLabeler::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                overwrite,
                cfg,
            )?))
        },
    )
}

#[cfg(test)]
mod tests {
    use spacy_ml::blank;
    use spacy_tensor::CpuOps;
    use spacy_training::example::ExampleDict;
    use spacy_training::optimizer::{AdamConfig, Optimizer};
    use spacy_training::schedule::FloatSchedule;

    use super::*;

    fn make_parse_example(
        nlp: &Language,
        text: &str,
        heads: Vec<usize>,
        deps: Vec<&str>,
    ) -> Example {
        let mut pred = nlp.make_doc(text).unwrap();
        pred.token_mut(0)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        for i in 1..pred.len() {
            pred.token_mut(i)
                .unwrap()
                .set_sent_start(Some(false))
                .unwrap();
        }
        let sent_starts: Vec<Option<bool>> = (0..pred.len()).map(|i| Some(i == 0)).collect();
        let dict = ExampleDict {
            heads: Some(heads.into_iter().map(Some).collect()),
            deps: Some(deps.into_iter().map(|s| Some(s.to_string())).collect()),
            sent_starts: Some(sent_starts),
            ..ExampleDict::default()
        };
        Example::from_dict(pred, &dict).unwrap()
    }

    #[test]
    fn arc_labeler_validates_empty_label_converges_and_roundtrips() {
        let nlp = blank("en").unwrap();
        let t2v = build_hash_embed_cnn_tok2vec(24, 2, 64, 1, 2, false, false).unwrap();
        let model = build_bilinear(t2v, None, 24, 0.0).unwrap();
        let mut labeler = ArcLabeler::new(
            Arc::clone(nlp.vocab()),
            model,
            "arc_labeler",
            false,
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));

        assert_eq!(labeler.add_label("").unwrap_err().code(), Some("E187"));

        let examples = vec![
            make_parse_example(
                &nlp,
                "She likes green eggs",
                vec![1, 1, 3, 1],
                vec!["nsubj", "ROOT", "amod", "dobj"],
            ),
            make_parse_example(
                &nlp,
                "Eat blue ham",
                vec![0, 2, 0],
                vec!["ROOT", "amod", "dobj"],
            ),
        ];

        <ArcLabeler as TrainableComponent>::initialize(&mut labeler, &examples, None, 31).unwrap();
        assert_eq!(labeler.labels(), vec!["ROOT", "amod", "dobj", "nsubj"]);

        let mut opt = Optimizer::adam(AdamConfig {
            learn_rate: FloatSchedule::constant(0.01).unwrap(),
            ..AdamConfig::default()
        })
        .unwrap();
        let mut final_loss = f64::INFINITY;
        for _ in 0..100 {
            let mut losses = BTreeMap::new();
            labeler
                .update(&examples, 0.0, Some(&mut opt), Some(&mut losses))
                .unwrap();
            final_loss = losses["arc_labeler"];
        }
        assert!(
            final_loss < 0.05,
            "arc_labeler did not converge: {final_loss}"
        );

        let mut doc = nlp.make_doc("She likes green eggs").unwrap();
        doc.token_mut(0)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        for i in 1..doc.len() {
            doc.token_mut(i)
                .unwrap()
                .set_sent_start(Some(false))
                .unwrap();
        }
        for (i, h) in [(0, 1), (1, 1), (2, 3), (3, 1)] {
            doc.set_head(i, h).unwrap();
        }
        labeler.call(&mut doc).unwrap();
        let deps: Vec<String> = doc.iter().map(|t| t.dep_().unwrap().to_string()).collect();
        assert_eq!(deps, vec!["nsubj", "ROOT", "amod", "dobj"]);

        let bytes = labeler.to_bytes(&[]).unwrap();
        let t2v2 = build_hash_embed_cnn_tok2vec(24, 2, 64, 1, 2, false, false).unwrap();
        let model2 = build_bilinear(t2v2, None, 24, 0.0).unwrap();
        let mut loaded = ArcLabeler::new(
            Arc::clone(nlp.vocab()),
            model2,
            "arc_labeler",
            false,
            ConfigSection::new(),
        )
        .unwrap();
        loaded.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(loaded.labels(), labeler.labels());

        let mut doc2 = nlp.make_doc("She likes green eggs").unwrap();
        doc2.token_mut(0)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        for i in 1..doc2.len() {
            doc2.token_mut(i)
                .unwrap()
                .set_sent_start(Some(false))
                .unwrap();
        }
        for (i, h) in [(0, 1), (1, 1), (2, 3), (3, 1)] {
            doc2.set_head(i, h).unwrap();
        }
        loaded.call(&mut doc2).unwrap();
        let deps2: Vec<String> = doc2.iter().map(|t| t.dep_().unwrap().to_string()).collect();
        assert_eq!(deps2, deps);
    }
}
