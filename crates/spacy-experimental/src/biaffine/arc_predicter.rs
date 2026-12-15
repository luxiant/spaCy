//! Biaffine dependency arc head predictor (`"experimental_arc_predicter"`) (`DQ-270`).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_ml::models::build_hash_embed_cnn_tok2vec;
use spacy_ml::pipeline::trainable::{
    TrainablePipe, TrainablePipeCore, cfg_opt_bool, resolve_component_model,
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

use crate::biaffine::mst::mst_decode;
use crate::layers::build_pairwise_bilinear;
use crate::scorers::biaffine_parser_score;

// DD:DQ-270 — Implement ArcPredicter (experimental_arc_predicter) using PairwiseBilinear + MST decoding, Doc::set_head, and masked loss backprop.

/// Biaffine arc head predictor (`"experimental_arc_predicter"`) (`DQ-270`).
#[derive(Debug, Clone)]
pub struct ArcPredicter {
    core: TrainablePipeCore,
    overwrite: bool,
}

impl ArcPredicter {
    /// Construct a new [`ArcPredicter`] wrapping `model`.
    #[must_use]
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        overwrite: bool,
        mut cfg: ConfigSection,
    ) -> Self {
        cfg.insert("overwrite", ConfigValue::Bool(overwrite));
        if !cfg.contains_key("labels") {
            cfg.insert("labels", ConfigValue::Array(Vec::new()));
        }
        Self {
            core: TrainablePipeCore::new(vocab, model, name, cfg),
            overwrite,
        }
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

    /// Return whether existing dependency annotations may be overwritten.
    #[must_use]
    pub const fn overwrite(&self) -> bool {
        self.overwrite
    }

    /// Collect per-sentence lengths across `docs`, returning `E030` if sentence boundaries are unset.
    fn sents_to_lens(docs: &[Doc]) -> Result<Vec<i32>> {
        let mut lens = Vec::new();
        for doc in docs {
            for sent in doc.sents()? {
                lens.push((sent.end() - sent.start()) as i32);
            }
        }
        Ok(lens)
    }

    /// Predict per-document, per-sentence local head indices using `PairwiseBilinear` + MST decoding.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<Vec<Vec<usize>>>> {
        self.core.require_initialized()?;
        let lens = Self::sents_to_lens(docs)?;
        let total_tokens: usize = lens.iter().map(|&l| l as usize).sum();
        if docs.is_empty() || total_tokens == 0 {
            let mut empty = Vec::with_capacity(docs.len());
            for doc in docs {
                let n_sents = doc.sents()?.len();
                empty.push(vec![Vec::new(); n_sents]);
            }
            return Ok(empty);
        }

        let input = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::Ints1d(Ints1d::from_vec(lens.clone()))),
        );
        let ctx = ModelContext::new(self.core.ops(), docs, false);
        let scores = self.core.model().predict(input, &ctx)?.into_floats2d()?;

        let max_len = scores.ncols();
        let score_slice = scores.as_slice()?;
        let mut heads = Vec::with_capacity(docs.len());
        let mut sent_offset = 0usize;
        let mut lens_idx = 0usize;

        for doc in docs {
            let sents = doc.sents()?;
            let mut doc_heads = Vec::with_capacity(sents.len());
            for _sent in sents {
                let len = lens[lens_idx] as usize;
                lens_idx += 1;
                if len == 0 {
                    doc_heads.push(Vec::new());
                    continue;
                }
                let mut sub = Vec::with_capacity(len * len);
                for dep_i in 0..len {
                    let row_start = (sent_offset + dep_i) * max_len;
                    sub.extend_from_slice(&score_slice[row_start..row_start + len]);
                }
                let sub_mat = Floats2d::from_vec(len, len, sub)?;
                let sent_heads = mst_decode(&sub_mat)?;
                doc_heads.push(sent_heads);
                sent_offset += len;
            }
            heads.push(doc_heads);
        }

        if sent_offset != scores.nrows() || lens_idx != lens.len() {
            return Err(SpacyError::Internal(String::from(
                "ArcPredicter sentence offset mismatch after MST decoding",
            )));
        }
        Ok(heads)
    }

    /// Write predicted heads onto `docs` via [`Doc::set_head`], setting stub `"dep"` / `"ROOT"`
    /// labels so UAS can be evaluated before `ArcLabeler` runs.
    pub fn set_annotations(&self, docs: &mut [Doc], heads: &[Vec<Vec<usize>>]) -> Result<()> {
        if docs.len() != heads.len() {
            return Err(SpacyError::Tensor(format!(
                "ArcPredicter.set_annotations batch mismatch: {} docs vs {} head lists",
                docs.len(),
                heads.len()
            )));
        }
        for (doc, doc_heads) in docs.iter_mut().zip(heads.iter()) {
            if !self.overwrite && doc.has_annotation(AttrId::Dep) {
                continue;
            }
            let sent_ranges: Vec<(usize, usize)> = doc
                .sents()?
                .into_iter()
                .map(|s| (s.start(), s.end()))
                .collect();
            if sent_ranges.len() != doc_heads.len() {
                return Err(SpacyError::Tensor(format!(
                    "ArcPredicter sentence count mismatch: doc has {} sents, predictions have {}",
                    sent_ranges.len(),
                    doc_heads.len()
                )));
            }
            for ((sent_start, sent_end), sent_heads) in sent_ranges.into_iter().zip(doc_heads) {
                if sent_heads.len() != sent_end - sent_start {
                    return Err(SpacyError::Tensor(format!(
                        "ArcPredicter token count mismatch in sentence [{sent_start}, {sent_end})"
                    )));
                }
                for (local_i, &local_head) in sent_heads.iter().enumerate() {
                    let dep_i = sent_start + local_i;
                    let head_i = sent_start + local_head;
                    doc.set_head(dep_i, head_i)?;
                    let stub_dep = if dep_i == head_i { "ROOT" } else { "dep" };
                    if let Some(mut tok) = doc.token_mut(dep_i) {
                        tok.set_dep_str(stub_dep)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn initialize_from_cfg_dims(&mut self) -> Result<()> {
        let cfg_ni = match self.core.cfg().get("nI") {
            Some(ConfigValue::Int(ni)) if *ni > 0 => Some(*ni as usize),
            _ => None,
        };
        if let Some(ni) = cfg_ni
            && let Ok(pb) = self.core.model_mut().get_ref_mut("pairwise_bilinear")
            && pb.has_dim("nI").is_none()
        {
            pb.set_dim("nI", ni, true)?;
        }
        if !self.core.model().is_initialized() {
            self.core.initialize_model(0)?;
        }
        Ok(())
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        let cfg = self.core.cfg().clone();
        self.overwrite = cfg_opt_bool(&cfg, "overwrite", self.overwrite)?;
        Ok(())
    }
}

impl Pipe for ArcPredicter {
    fn name(&self) -> &str {
        self.core.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let heads = self.predict(docs)?;
        self.set_annotations(docs, &heads)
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
        // Restore cfg + vocab first so lazy dims (nI) can allocate model parameters before loading weights.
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

impl TrainablePipe for ArcPredicter {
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
        self.core.initialize_model(seed)?;
        if let Ok(pb) = self.core.model().get_ref("pairwise_bilinear")
            && let Ok(ni) = pb.get_dim("nI")
        {
            self.core
                .cfg_mut()
                .insert("nI", ConfigValue::Int(ni as i64));
        }
        Ok(())
    }
}

impl ScorablePipe for ArcPredicter {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        biaffine_parser_score(examples)
    }
}

impl TrainableComponent for ArcPredicter {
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
        let doc_sample: Vec<Doc> = examples
            .iter()
            .take(10)
            .map(|eg| eg.predicted.clone())
            .collect();
        let lengths: Vec<i32> = doc_sample.iter().map(|d| d.len() as i32).collect();
        let x_val = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::Ints1d(Ints1d::from_vec(lengths))),
        );
        self.core
            .initialize_model_with_samples(&doc_sample, Some(&x_val), None, seed)?;
        if let Ok(pb) = self.core.model().get_ref("pairwise_bilinear")
            && let Ok(ni) = pb.get_dim("nI")
        {
            self.core
                .cfg_mut()
                .insert("nI", ConfigValue::Int(ni as i64));
        }
        Ok(())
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
        if !docs.iter().any(|d| !d.is_empty()) {
            return Ok(());
        }
        let lens = Self::sents_to_lens(&docs)?;
        let total_tokens: usize = lens.iter().map(|&l| l as usize).sum();
        if total_tokens == 0 {
            return Ok(());
        }

        let seed = derive_step_seed(None, self.core.name(), &docs, sgd.as_deref());
        let ops_arc = self.core.ops_arc();
        let input = ThincValue::Pair(
            Box::new(ThincValue::DocsInput),
            Box::new(ThincValue::Ints1d(Ints1d::from_vec(lens))),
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
        let mut target = vec![0.0_f32; rows * cols];
        let mut mask = vec![0.0_f32; rows];

        let mut offset = 0usize;
        for eg in examples {
            let (aligned_heads, _) = eg.get_aligned_parse(false)?;
            for sent in eg.predicted.sents()? {
                for token in sent.iter() {
                    if let Some(gold_head) = aligned_heads[token.i()]
                        && gold_head >= sent.start()
                        && gold_head < sent.end()
                    {
                        let gold_head_idx = gold_head - sent.start();
                        if offset < rows && gold_head_idx < cols {
                            target[offset * cols + gold_head_idx] = 1.0;
                            mask[offset] = 1.0;
                        }
                    }
                    offset += 1;
                }
            }
        }
        if offset != rows {
            return Err(SpacyError::Tensor(format!(
                "ArcPredicter::get_loss row mismatch: expected {offset} sentence tokens, got {rows}"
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

/// Build the default `ArcPredicter` model matching upstream `default_model_config`.
pub fn build_default_arc_predicter_model() -> Result<Model> {
    let t2v = build_hash_embed_cnn_tok2vec(96, 4, 300, 1, 3, true, false)?;
    build_pairwise_bilinear(t2v, Some(1), 64, 0.1)
}

fn arc_predicter_default_config() -> ConfigSection {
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
        ConfigValue::String(String::from("spacy-experimental.PairwiseBilinear.v1")),
    );
    model.insert("hidden_width", ConfigValue::Int(64));
    model.insert("nO", ConfigValue::Int(1));
    model.insert("dropout", ConfigValue::Float(0.1));
    model.insert("tok2vec", ConfigValue::Section(t2v));
    cfg.insert("model", ConfigValue::Section(model));
    cfg
}

/// Default [`FactoryMeta`] for `"experimental_arc_predicter"`.
#[must_use]
pub fn arc_predicter_factory_meta() -> FactoryMeta {
    let mut weights = BTreeMap::new();
    weights.insert(String::from("dep_uas"), Some(1.0));
    weights.insert(String::from("bound_dep_uas"), Some(0.0));
    FactoryMeta::new("experimental_arc_predicter")
        .with_assigns(["token.head"])
        .with_default_config(arc_predicter_default_config())
        .with_default_score_weights(weights)
}

/// Register `"experimental_arc_predicter"` into `registry`.
pub fn register_arc_predicter_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = arc_predicter_factory_meta();
    registry.register_factory(
        "experimental_arc_predicter",
        meta,
        |ctx: &FactoryContext<'_>| {
            let overwrite = cfg_opt_bool(ctx.pipe_cfg(), "overwrite", false)?;
            let model = resolve_component_model(ctx, build_default_arc_predicter_model)?;
            Ok(Box::new(ArcPredicter::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                overwrite,
                ConfigSection::new(),
            )))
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
    fn arc_predicter_rejects_unset_sents_converges_and_roundtrips() {
        let nlp = blank("en").unwrap();
        let t2v = build_hash_embed_cnn_tok2vec(24, 2, 64, 1, 2, false, false).unwrap();
        let model = build_pairwise_bilinear(t2v, Some(1), 24, 0.0).unwrap();
        let mut pred = ArcPredicter::new(
            Arc::clone(nlp.vocab()),
            model,
            "arc_predicter",
            false,
            ConfigSection::new(),
        )
        .with_ops(Arc::new(CpuOps::deterministic()));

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

        <ArcPredicter as TrainableComponent>::initialize(&mut pred, &examples, None, 29).unwrap();

        // Missing sentence boundaries -> E030.
        let mut no_sents = nlp.make_doc("She likes green eggs").unwrap();
        let err = pred.call(&mut no_sents).unwrap_err();
        assert_eq!(err.code(), Some("E030"));

        let mut opt = Optimizer::adam(AdamConfig {
            learn_rate: FloatSchedule::constant(0.01).unwrap(),
            ..AdamConfig::default()
        })
        .unwrap();
        let mut final_loss = f64::INFINITY;
        for _ in 0..100 {
            let mut losses = BTreeMap::new();
            pred.update(&examples, 0.0, Some(&mut opt), Some(&mut losses))
                .unwrap();
            final_loss = losses["arc_predicter"];
        }
        assert!(
            final_loss < 0.05,
            "arc_predicter did not converge: {final_loss}"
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
        pred.call(&mut doc).unwrap();
        let predicted_heads: Vec<usize> = doc.iter().map(|t| t.head().i()).collect();
        assert_eq!(predicted_heads, vec![1, 1, 3, 1]);

        // Bytes serialization roundtrip.
        let bytes = pred.to_bytes(&[]).unwrap();
        let t2v2 = build_hash_embed_cnn_tok2vec(24, 2, 64, 1, 2, false, false).unwrap();
        let model2 = build_pairwise_bilinear(t2v2, Some(1), 24, 0.0).unwrap();
        let mut loaded = ArcPredicter::new(
            Arc::clone(nlp.vocab()),
            model2,
            "arc_predicter",
            false,
            ConfigSection::new(),
        );
        loaded.from_bytes(&bytes, &[]).unwrap();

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
        loaded.call(&mut doc2).unwrap();
        let reloaded_heads: Vec<usize> = doc2.iter().map(|t| t.head().i()).collect();
        assert_eq!(reloaded_heads, predicted_heads);
    }
}
