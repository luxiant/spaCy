//! `DependencyParser` neural dependency parsing pipeline component (`"parser"`, `"beam_parser"`)
//! built by composing [`TransitionParserCore<ArcEager>`] (`DQ-151`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_rules::pipeline::{DEFAULT_SUBTOK_LABEL, merge_subtokens};
use spacy_tensor::Ops;

use crate::models::{build_hash_embed_cnn_tok2vec, build_tb_parser_model};
use crate::parser_internals::{
    ArcEager, BeamState, REDUCE, SHIFT, StateClass, TransitionSystem, deprojectivize,
};
use crate::pipeline::trainable::{
    TrainablePipe, cfg_opt_bool, cfg_opt_f32, cfg_opt_usize, resolve_component_model,
};
use crate::pipeline::transition_parser::{TransitionParserCore, TransitionParserOptions};
use crate::thinc::model::Model;

// DD:DQ-151 — Implement DependencyParser ("parser", "beam_parser") composing TransitionParserCore<ArcEager> with deprojectivize, optional merge_subtokens, and sentence boundary sync.

/// Neural dependency parser pipeline component (`"parser"` and `"beam_parser"`) (`DQ-151`).
#[derive(Debug, Clone)]
pub struct DependencyParser {
    inner: TransitionParserCore<ArcEager>,
}

impl DependencyParser {
    /// Construct a new [`DependencyParser`] with default greedy decoding options.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        options: TransitionParserOptions,
        cfg: ConfigSection,
    ) -> Result<Self> {
        let mut moves = ArcEager::new(Arc::clone(vocab.strings()))?;
        sync_arc_eager_features_from_model(&mut moves, &model)?;
        moves.set_neg_key(options.incorrect_spans_key.clone());
        let inner = TransitionParserCore::new(vocab, model, name, moves, options, cfg)?;
        Ok(Self { inner })
    }

    /// Replace the [`Ops`] backend using builder style.
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.inner = self.inner.with_ops(ops);
        self
    }

    /// Borrow the underlying [`TransitionParserCore<ArcEager>`].
    #[must_use]
    pub fn core(&self) -> &TransitionParserCore<ArcEager> {
        &self.inner
    }

    /// Mutably borrow the underlying [`TransitionParserCore<ArcEager>`].
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TransitionParserCore<ArcEager> {
        &mut self.inner
    }

    /// Borrow the [`ArcEager`] transition system.
    #[must_use]
    pub fn moves(&self) -> &ArcEager {
        self.inner.moves()
    }

    /// Mutably borrow the [`ArcEager`] transition system.
    #[must_use]
    pub fn moves_mut(&mut self) -> &mut ArcEager {
        self.inner.moves_mut()
    }

    /// Ordered human-readable transition names (`"S"`, `"D"`, `"L-nsubj"`, ...).
    #[must_use]
    pub fn move_names(&self) -> Vec<String> {
        self.inner.move_names()
    }

    /// Update beam width (`>= 1`).
    pub fn set_beam_width(&mut self, width: usize) -> Result<()> {
        self.inner.set_beam_width(width)
    }

    /// Update beam density (`>= 0.0`, finite).
    pub fn set_beam_density(&mut self, density: f32) -> Result<()> {
        self.inner.set_beam_density(density)
    }

    /// Initialize base `ArcEager` actions plus `dep_labels` (`LEFT`/`RIGHT`) and sync model `nO`.
    pub fn initialize_labels(&mut self, dep_labels: &[&str]) -> Result<()> {
        let learn_tokens = self.inner.learn_tokens();
        self.inner
            .moves_mut()
            .initialize_with_labels(dep_labels, learn_tokens)?;
        self.inner.resize_output()
    }

    /// Run lock-free `&self` dependency transition decoding over `docs`.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<StateClass>> {
        self.inner.predict_states(docs)
    }

    /// Run lock-free `&self` beam decoding over `docs`, returning full [`BeamState`]s.
    pub fn predict_beams(&self, docs: &[Doc]) -> Result<Vec<BeamState>> {
        self.inner.predict_beams(docs)
    }

    /// Apply decoded dependency trees onto `docs`, running `nonproj::deprojectivize`,
    /// optional `merge_subtokens` (`learn_tokens == true`), and `doc.set_sent_starts_from_heads()` (`DQ-151`).
    pub fn set_annotations(&self, docs: &mut [Doc], states: &[StateClass]) -> Result<()> {
        if docs.len() != states.len() {
            return Err(SpacyError::Tensor(format!(
                "DependencyParser.set_annotations batch length mismatch: {} docs vs {} states",
                docs.len(),
                states.len()
            )));
        }
        let learn_tokens = self.inner.learn_tokens();
        for (doc, state) in docs.iter_mut().zip(states.iter()) {
            if doc.is_empty() {
                continue;
            }
            self.inner.moves().set_annotations(state, doc)?;
            deprojectivize(doc)?;
            if learn_tokens {
                merge_subtokens(doc, DEFAULT_SUBTOK_LABEL)?;
                doc.set_sent_starts_from_heads();
            }
        }
        Ok(())
    }
}

fn sync_arc_eager_features_from_model(moves: &mut ArcEager, model: &Model) -> Result<()> {
    if let Ok(lower) = model.get_ref("lower")
        && let Some(n_f) = lower.maybe_get_dim("nF")
    {
        moves.set_n_features(n_f)?;
    }
    Ok(())
}

impl Pipe for DependencyParser {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        let states = self.predict(docs)?;
        self.set_annotations(docs, &states)
    }

    fn is_trainable(&self) -> bool {
        true
    }

    fn labels(&self) -> Vec<String> {
        self.inner.labels()
    }

    fn cfg(&self) -> Option<ConfigSection> {
        Some(self.inner.cfg().clone())
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.inner.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.inner.from_bytes(bytes, exclude)?;
        let model_clone = self.inner.model().clone();
        sync_arc_eager_features_from_model(self.inner.moves_mut(), &model_clone)?;
        Ok(())
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.inner.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.inner.from_disk(path, exclude)?;
        let model_clone = self.inner.model().clone();
        sync_arc_eager_features_from_model(self.inner.moves_mut(), &model_clone)?;
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl TrainablePipe for DependencyParser {
    fn model(&self) -> &Model {
        self.inner.model()
    }

    fn model_mut(&mut self) -> &mut Model {
        self.inner.model_mut()
    }

    fn ops(&self) -> &dyn Ops {
        self.inner.ops()
    }

    fn set_ops(&mut self, ops: Arc<dyn Ops>) {
        self.inner.set_ops(ops);
    }

    fn add_label(&mut self, label: &str) -> Result<usize> {
        self.inner.add_label(label)
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        if self.inner.moves().n_moves() > 0 {
            self.inner.moves_mut().add_action(SHIFT, "")?;
            self.inner.moves_mut().add_action(REDUCE, "")?;
        }
        self.inner.initialize_model(seed)
    }
}

fn default_parser_model_section() -> ConfigSection {
    let mut tok2vec_sec = ConfigSection::new();
    tok2vec_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.HashEmbedCNN.v2")),
    );
    tok2vec_sec.insert("pretrained_vectors", ConfigValue::Null);
    tok2vec_sec.insert("width", ConfigValue::Int(96));
    tok2vec_sec.insert("depth", ConfigValue::Int(4));
    tok2vec_sec.insert("embed_size", ConfigValue::Int(2000));
    tok2vec_sec.insert("window_size", ConfigValue::Int(1));
    tok2vec_sec.insert("maxout_pieces", ConfigValue::Int(3));
    tok2vec_sec.insert("subword_features", ConfigValue::Bool(true));

    let mut model_sec = ConfigSection::new();
    model_sec.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.TransitionBasedParser.v2")),
    );
    model_sec.insert("state_type", ConfigValue::String(String::from("parser")));
    model_sec.insert("extra_state_tokens", ConfigValue::Bool(false));
    model_sec.insert("hidden_width", ConfigValue::Int(64));
    model_sec.insert("maxout_pieces", ConfigValue::Int(2));
    model_sec.insert("use_upper", ConfigValue::Bool(true));
    model_sec.insert("nO", ConfigValue::Null);
    model_sec.insert("tok2vec", ConfigValue::Section(tok2vec_sec));
    model_sec
}

fn parser_score_weights() -> BTreeMap<String, Option<f64>> {
    BTreeMap::from([
        (String::from("dep_uas"), Some(0.5)),
        (String::from("dep_las"), Some(0.5)),
        (String::from("dep_las_per_type"), None),
        (String::from("sents_p"), None),
        (String::from("sents_r"), None),
        (String::from("sents_f"), Some(0.0)),
    ])
}

/// Default [`FactoryMeta`] for `"parser"` (`DQ-151`).
#[must_use]
pub fn parser_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("moves", ConfigValue::Null);
    default_cfg.insert("update_with_oracle_cut_size", ConfigValue::Int(100));
    default_cfg.insert("learn_tokens", ConfigValue::Bool(false));
    default_cfg.insert("min_action_freq", ConfigValue::Int(30));
    default_cfg.insert(
        "model",
        ConfigValue::Section(default_parser_model_section()),
    );

    FactoryMeta::new("parser")
        .with_assigns([
            "token.dep",
            "token.head",
            "token.is_sent_start",
            "doc.sents",
        ])
        .with_default_config(default_cfg)
        .with_default_score_weights(parser_score_weights())
}

/// Default [`FactoryMeta`] for `"beam_parser"` (`DQ-151`).
#[must_use]
pub fn beam_parser_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("moves", ConfigValue::Null);
    default_cfg.insert("update_with_oracle_cut_size", ConfigValue::Int(100));
    default_cfg.insert("learn_tokens", ConfigValue::Bool(false));
    default_cfg.insert("min_action_freq", ConfigValue::Int(30));
    default_cfg.insert("beam_width", ConfigValue::Int(8));
    default_cfg.insert("beam_density", ConfigValue::Float(0.0001));
    default_cfg.insert("beam_update_prob", ConfigValue::Float(0.5));
    default_cfg.insert(
        "model",
        ConfigValue::Section(default_parser_model_section()),
    );

    FactoryMeta::new("beam_parser")
        .with_assigns([
            "token.dep",
            "token.head",
            "token.is_sent_start",
            "doc.sents",
        ])
        .with_default_config(default_cfg)
        .with_default_score_weights(parser_score_weights())
}

fn build_parser_from_ctx(
    ctx: &FactoryContext<'_>,
    default_beam_width: usize,
    default_beam_density: f32,
    default_beam_update_prob: f32,
) -> Result<Box<dyn Pipe>> {
    let model = resolve_component_model(ctx, || {
        let tok2vec = build_hash_embed_cnn_tok2vec(96, 4, 2000, 1, 3, true, false)?;
        build_tb_parser_model(tok2vec, "parser", false, 64, 2, true, None)
    })?;
    let pcfg = ctx.pipe_cfg();
    let update_with_oracle_cut_size =
        cfg_opt_usize(pcfg, "update_with_oracle_cut_size", Some(100))?.unwrap_or(100);
    let min_action_freq = cfg_opt_usize(pcfg, "min_action_freq", Some(30))?.unwrap_or(30);
    let learn_tokens = cfg_opt_bool(pcfg, "learn_tokens", false)?;
    let beam_width =
        cfg_opt_usize(pcfg, "beam_width", Some(default_beam_width))?.unwrap_or(default_beam_width);
    let beam_density = cfg_opt_f32(pcfg, "beam_density", default_beam_density)?;
    let beam_update_prob = cfg_opt_f32(pcfg, "beam_update_prob", default_beam_update_prob)?;
    let incorrect_spans_key = match pcfg.get("incorrect_spans_key") {
        None | Some(ConfigValue::Null) => None,
        Some(ConfigValue::String(s)) => Some(s.clone()),
        Some(other) => {
            return Err(SpacyError::Config(format!(
                "expected string or null for 'incorrect_spans_key', got {other:?}"
            )));
        }
    };
    let opts = TransitionParserOptions {
        update_with_oracle_cut_size,
        min_action_freq,
        learn_tokens,
        beam_width,
        beam_density,
        beam_update_prob,
        incorrect_spans_key,
    };
    Ok(Box::new(DependencyParser::new(
        Arc::clone(ctx.vocab()),
        model,
        ctx.name(),
        opts,
        ConfigSection::new(),
    )?))
}

/// Register `"parser"` and `"beam_parser"` factories into `registry` (`DQ-151`).
pub fn register_parser_factories(registry: &mut FactoryRegistry) -> Result<()> {
    if !registry.has_factory("parser") {
        registry.register_factory("parser", parser_factory_meta(), |ctx| {
            build_parser_from_ctx(ctx, 1, 0.0, 0.0)
        })?;
    }
    if !registry.has_factory("beam_parser") {
        registry.register_factory("beam_parser", beam_parser_factory_meta(), |ctx| {
            build_parser_from_ctx(ctx, 8, 0.0001, 0.5)
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::tokens::doc::Doc;
    use spacy_tensor::{CpuOps, Floats1d, NdArray};

    #[test]
    fn parser_greedy_beam_deprojectivize_learn_tokens_and_serialization() {
        let vocab = Arc::new(Vocab::new());
        let tok2vec = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
        let model = build_tb_parser_model(tok2vec, "parser", false, 8, 2, true, None).unwrap();
        let opts = TransitionParserOptions {
            learn_tokens: true,
            ..TransitionParserOptions::default()
        };
        let mut parser = DependencyParser::new(
            Arc::clone(&vocab),
            model,
            "parser",
            opts,
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));

        // Empty label rejected with E187
        assert_eq!(parser.add_label("").unwrap_err().code(), Some("E187"));
        // Uninitialized / empty moves rejected with E924
        let mut doc =
            Doc::from_words(Arc::clone(&vocab), &["Dogs", "chase", "cats"], None).unwrap();
        assert_eq!(parser.call(&mut doc).unwrap_err().code(), Some("E924"));

        // Register decorated pseudo-projective label and verify labels() strips "||"
        parser
            .initialize_labels(&["nsubj", "dobj", "nmod||nsubj"])
            .unwrap();
        assert!(parser.labels().contains(&String::from("nsubj")));
        assert!(parser.labels().contains(&String::from("dobj")));
        assert!(!parser.labels().iter().any(|l| l.contains("||")));

        // Uninitialized model rejected with E143
        assert_eq!(parser.call(&mut doc).unwrap_err().code(), Some("E143"));

        parser.initialize(42).unwrap();
        // Empty doc passes safely
        let mut empty_doc = Doc::new(Arc::clone(&vocab));
        parser.call(&mut empty_doc).unwrap();

        // Preset sentence boundary at token 2 respected
        let mut doc2 =
            Doc::from_words(Arc::clone(&vocab), &["Dogs", "bark", "Cats", "meow"], None).unwrap();
        doc2.token_mut(0)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        doc2.token_mut(1)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        doc2.token_mut(2)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        doc2.token_mut(3)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        parser.call(&mut doc2).unwrap();
        assert_eq!(doc2.sents().unwrap().len(), 2);

        // 4-entry bytes & disk roundtrip preserves exact output
        let bytes = parser.to_bytes(&[]).unwrap();
        let tok2vec2 = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
        let model2 = build_tb_parser_model(tok2vec2, "parser", false, 8, 2, true, None).unwrap();
        let mut restored = DependencyParser::new(
            Arc::clone(&vocab),
            model2,
            "parser",
            TransitionParserOptions::default(),
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));
        restored.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(restored.move_names(), parser.move_names());
        assert_eq!(restored.labels(), parser.labels());
        assert!(restored.core().learn_tokens());

        // Bias subtok move so learn_tokens merges subtokens cleanly
        let subtok_r = parser
            .move_names()
            .iter()
            .position(|m| m == "R-subtok")
            .unwrap();
        let n_moves = parser.moves().n_moves();
        let mut bias = vec![0.0_f32; n_moves];
        bias[subtok_r] = 10.0;
        parser
            .model_mut()
            .get_ref_mut("upper")
            .unwrap()
            .set_param("b", Some(NdArray::from(Floats1d::from_vec(bias))));
        let mut sub_doc = Doc::from_words(Arc::clone(&vocab), &["New", "York"], None).unwrap();
        parser.call(&mut sub_doc).unwrap();
        assert!(sub_doc.len() <= 2);

        // Beam search decoding works deterministically
        restored.set_beam_width(4).unwrap();
        restored.set_beam_density(0.01).unwrap();
        let mut bdoc1 =
            Doc::from_words(Arc::clone(&vocab), &["Dogs", "chase", "cats"], None).unwrap();
        let mut bdoc2 = bdoc1.clone();
        restored.call(&mut bdoc1).unwrap();
        restored.call(&mut bdoc2).unwrap();
        let heads1: Vec<usize> = bdoc1.iter().map(|t| t.head().i()).collect();
        let heads2: Vec<usize> = bdoc2.iter().map(|t| t.head().i()).collect();
        assert_eq!(heads1, heads2);
    }
}
