//! `EntityRecognizer` neural named-entity recognition pipeline component (`"ner"`, `"beam_ner"`)
//! built by composing [`TransitionParserCore<BiluoPushDown>`] (`DQ-152`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_tensor::Ops;

use crate::models::{build_hash_embed_cnn_tok2vec, build_tb_parser_model};
use crate::parser_internals::{BeamState, BiluoPushDown, OUT, StateClass, TransitionSystem, UNIT};
use crate::pipeline::trainable::{
    TrainablePipe, cfg_opt_f32, cfg_opt_usize, resolve_component_model,
};
use crate::pipeline::transition_parser::{TransitionParserCore, TransitionParserOptions};
use crate::thinc::model::Model;

// DD:DQ-152 — Implement EntityRecognizer ("ner", "beam_ner") composing TransitionParserCore<BiluoPushDown> with preset ents preservation and incorrect_spans_key blocking.

/// Neural named-entity recognizer pipeline component (`"ner"` and `"beam_ner"`) (`DQ-152`).
#[derive(Debug, Clone)]
pub struct EntityRecognizer {
    inner: TransitionParserCore<BiluoPushDown>,
}

impl EntityRecognizer {
    /// Construct a new [`EntityRecognizer`], synchronizing `incorrect_spans_key` into both
    /// `cfg["incorrect_spans_key"]` and `moves.cfg["neg_key"]`.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        options: TransitionParserOptions,
        cfg: ConfigSection,
    ) -> Result<Self> {
        let mut moves = BiluoPushDown::new(Arc::clone(vocab.strings()));
        sync_biluo_features_from_model(&mut moves, &model)?;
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

    /// Borrow the underlying [`TransitionParserCore<BiluoPushDown>`].
    #[must_use]
    pub fn core(&self) -> &TransitionParserCore<BiluoPushDown> {
        &self.inner
    }

    /// Mutably borrow the underlying [`TransitionParserCore<BiluoPushDown>`].
    #[must_use]
    pub fn core_mut(&mut self) -> &mut TransitionParserCore<BiluoPushDown> {
        &mut self.inner
    }

    /// Borrow the [`BiluoPushDown`] transition system.
    #[must_use]
    pub fn moves(&self) -> &BiluoPushDown {
        self.inner.moves()
    }

    /// Mutably borrow the [`BiluoPushDown`] transition system.
    #[must_use]
    pub fn moves_mut(&mut self) -> &mut BiluoPushDown {
        self.inner.moves_mut()
    }

    /// Ordered human-readable transition names (hiding internal `"U-"`).
    #[must_use]
    pub fn move_names(&self) -> Vec<String> {
        self.inner.move_names()
    }

    /// Return the configured `incorrect_spans_key`, if any.
    #[must_use]
    pub fn incorrect_spans_key(&self) -> Option<&str> {
        self.inner.incorrect_spans_key()
    }

    /// Update `incorrect_spans_key` in both `cfg` and `moves.cfg["neg_key"]`.
    pub fn set_incorrect_spans_key(&mut self, key: Option<String>) {
        self.inner.set_incorrect_spans_key(key.clone());
        self.inner.moves_mut().set_neg_key(key);
    }

    /// Update beam width (`>= 1`).
    pub fn set_beam_width(&mut self, width: usize) -> Result<()> {
        self.inner.set_beam_width(width)
    }

    /// Update beam density (`>= 0.0`, finite).
    pub fn set_beam_density(&mut self, density: f32) -> Result<()> {
        self.inner.set_beam_density(density)
    }

    /// Initialize base `BiluoPushDown` actions (`O`, internal `U-`) plus `entity_types` and sync model `nO`.
    pub fn initialize_labels(&mut self, entity_types: &[&str]) -> Result<()> {
        self.inner
            .moves_mut()
            .initialize_with_labels(entity_types)?;
        self.inner.resize_output()
    }

    /// Run lock-free `&self` NER transition decoding over `docs`.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<StateClass>> {
        self.inner.predict_states(docs)
    }

    /// Run lock-free `&self` beam decoding over `docs`, returning full [`BeamState`]s.
    pub fn predict_beams(&self, docs: &[Doc]) -> Result<Vec<BeamState>> {
        self.inner.predict_beams(docs)
    }

    /// Apply decoded entity spans onto `docs` while respecting preset entities and `Doc::set_ents` validation.
    pub fn set_annotations(&self, docs: &mut [Doc], states: &[StateClass]) -> Result<()> {
        if docs.len() != states.len() {
            return Err(SpacyError::Tensor(format!(
                "EntityRecognizer.set_annotations batch length mismatch: {} docs vs {} states",
                docs.len(),
                states.len()
            )));
        }
        for (doc, state) in docs.iter_mut().zip(states.iter()) {
            if doc.is_empty() {
                continue;
            }
            self.inner.moves().set_annotations(state, doc)?;
        }
        Ok(())
    }

    fn sync_after_restore(&mut self) -> Result<()> {
        let model_clone = self.inner.model().clone();
        sync_biluo_features_from_model(self.inner.moves_mut(), &model_clone)?;
        let cfg_key = self.inner.incorrect_spans_key().map(str::to_string);
        let moves_key = self.inner.moves().neg_key().map(str::to_string);
        match (cfg_key, moves_key) {
            (Some(k), _) => {
                self.inner.moves_mut().set_neg_key(Some(k));
            }
            (None, Some(k)) => {
                self.inner.set_incorrect_spans_key(Some(k));
            }
            (None, None) => {}
        }
        Ok(())
    }
}

fn sync_biluo_features_from_model(moves: &mut BiluoPushDown, model: &Model) -> Result<()> {
    if let Ok(lower) = model.get_ref("lower")
        && let Some(n_f) = lower.maybe_get_dim("nF")
    {
        moves.set_n_features(n_f)?;
    }
    Ok(())
}

impl Pipe for EntityRecognizer {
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
        self.sync_after_restore()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.inner.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.inner.from_disk(path, exclude)?;
        self.sync_after_restore()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl TrainablePipe for EntityRecognizer {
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
            self.inner.moves_mut().add_action(OUT, "")?;
            self.inner.moves_mut().add_action(UNIT, "")?;
        }
        self.inner.initialize_model(seed)
    }
}

fn default_ner_model_section() -> ConfigSection {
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
    model_sec.insert("state_type", ConfigValue::String(String::from("ner")));
    model_sec.insert("extra_state_tokens", ConfigValue::Bool(false));
    model_sec.insert("hidden_width", ConfigValue::Int(64));
    model_sec.insert("maxout_pieces", ConfigValue::Int(2));
    model_sec.insert("use_upper", ConfigValue::Bool(true));
    model_sec.insert("nO", ConfigValue::Null);
    model_sec.insert("tok2vec", ConfigValue::Section(tok2vec_sec));
    model_sec
}

fn ner_score_weights() -> BTreeMap<String, Option<f64>> {
    BTreeMap::from([
        (String::from("ents_f"), Some(1.0)),
        (String::from("ents_p"), Some(0.0)),
        (String::from("ents_r"), Some(0.0)),
        (String::from("ents_per_type"), None),
    ])
}

/// Default [`FactoryMeta`] for `"ner"` (`DQ-152`).
#[must_use]
pub fn ner_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("moves", ConfigValue::Null);
    default_cfg.insert("update_with_oracle_cut_size", ConfigValue::Int(100));
    default_cfg.insert("model", ConfigValue::Section(default_ner_model_section()));
    default_cfg.insert("incorrect_spans_key", ConfigValue::Null);

    FactoryMeta::new("ner")
        .with_assigns(["doc.ents", "token.ent_iob", "token.ent_type"])
        .with_default_config(default_cfg)
        .with_default_score_weights(ner_score_weights())
}

/// Default [`FactoryMeta`] for `"beam_ner"` (`DQ-152`).
#[must_use]
pub fn beam_ner_factory_meta() -> FactoryMeta {
    let mut default_cfg = ConfigSection::new();
    default_cfg.insert("moves", ConfigValue::Null);
    default_cfg.insert("update_with_oracle_cut_size", ConfigValue::Int(100));
    default_cfg.insert("model", ConfigValue::Section(default_ner_model_section()));
    default_cfg.insert("beam_density", ConfigValue::Float(0.01));
    default_cfg.insert("beam_update_prob", ConfigValue::Float(0.5));
    default_cfg.insert("beam_width", ConfigValue::Int(32));
    default_cfg.insert("incorrect_spans_key", ConfigValue::Null);

    FactoryMeta::new("beam_ner")
        .with_assigns(["doc.ents", "token.ent_iob", "token.ent_type"])
        .with_default_config(default_cfg)
        .with_default_score_weights(ner_score_weights())
}

fn build_ner_from_ctx(
    ctx: &FactoryContext<'_>,
    default_beam_width: usize,
    default_beam_density: f32,
    default_beam_update_prob: f32,
) -> Result<Box<dyn Pipe>> {
    let model = resolve_component_model(ctx, || {
        let tok2vec = build_hash_embed_cnn_tok2vec(96, 4, 2000, 1, 3, true, false)?;
        build_tb_parser_model(tok2vec, "ner", false, 64, 2, true, None)
    })?;
    let pcfg = ctx.pipe_cfg();
    let update_with_oracle_cut_size =
        cfg_opt_usize(pcfg, "update_with_oracle_cut_size", Some(100))?.unwrap_or(100);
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
        min_action_freq: 1,
        learn_tokens: false,
        beam_width,
        beam_density,
        beam_update_prob,
        incorrect_spans_key,
    };
    Ok(Box::new(EntityRecognizer::new(
        Arc::clone(ctx.vocab()),
        model,
        ctx.name(),
        opts,
        ConfigSection::new(),
    )?))
}

/// Register `"ner"` and `"beam_ner"` factories into `registry` (`DQ-152`).
pub fn register_ner_factories(registry: &mut FactoryRegistry) -> Result<()> {
    if !registry.has_factory("ner") {
        registry.register_factory("ner", ner_factory_meta(), |ctx| {
            build_ner_from_ctx(ctx, 1, 0.0, 0.0)
        })?;
    }
    if !registry.has_factory("beam_ner") {
        registry.register_factory("beam_ner", beam_ner_factory_meta(), |ctx| {
            build_ner_from_ctx(ctx, 32, 0.01, 0.5)
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::tokens::doc::{Doc, SetEntsDefault};
    use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
    use spacy_tensor::{CpuOps, Floats1d, NdArray};

    #[test]
    fn ner_preset_ents_incorrect_spans_key_and_serialization() {
        let vocab = Arc::new(Vocab::new());
        let tok2vec = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
        let model = build_tb_parser_model(tok2vec, "ner", false, 8, 2, true, None).unwrap();
        let opts = TransitionParserOptions {
            min_action_freq: 1,
            incorrect_spans_key: Some(String::from("incorrect_spans")),
            ..TransitionParserOptions::default()
        };
        let mut ner =
            EntityRecognizer::new(Arc::clone(&vocab), model, "ner", opts, ConfigSection::new())
                .unwrap()
                .with_ops(Arc::new(CpuOps::deterministic()));

        ner.initialize_labels(&["ORG", "GPE"]).unwrap();
        ner.initialize(77).unwrap();

        // Force U-ORG to have the highest bias so it would normally be selected on every token.
        let org = vocab.strings().add("ORG").unwrap();
        let gpe = vocab.strings().add("GPE").unwrap();
        let u_org = ner
            .moves()
            .transitions()
            .iter()
            .position(|t| t.move_id == UNIT && t.label == org)
            .unwrap();
        let n_moves = ner.moves().n_moves();
        let mut bias = vec![0.0_f32; n_moves];
        bias[u_org] = 20.0;
        ner.model_mut()
            .get_ref_mut("upper")
            .unwrap()
            .set_param("b", Some(NdArray::from(Floats1d::from_vec(bias))));

        let mut doc =
            Doc::from_words(Arc::clone(&vocab), &["Apple", "in", "New", "York"], None).unwrap();
        // Preset GPE on "New York" (2..4) and forbid ORG on "Apple" (0..1)
        doc.set_ents(
            &[SpanRecord::with_label(2, 4, gpe)],
            SetEntsDefault::Missing,
        )
        .unwrap();
        doc.set_span_group(
            "incorrect_spans",
            SpanGroup::with_spans("incorrect_spans", vec![SpanRecord::with_label(0, 1, org)]),
        )
        .unwrap();

        ner.call(&mut doc).unwrap();
        let ents = doc.ents();
        assert!(
            ents.iter()
                .any(|e| e.text() == "New York" && e.label() == gpe)
        );
        assert!(!ents.iter().any(|e| e.text() == "Apple" && e.label() == org));

        // Roundtrip serialization preserves incorrect_spans_key in both cfg and moves.cfg
        let bytes = ner.to_bytes(&[]).unwrap();
        let tok2vec2 = build_hash_embed_cnn_tok2vec(8, 1, 32, 1, 2, false, false).unwrap();
        let model2 = build_tb_parser_model(tok2vec2, "ner", false, 8, 2, true, None).unwrap();
        let mut restored = EntityRecognizer::new(
            Arc::clone(&vocab),
            model2,
            "ner",
            TransitionParserOptions::default(),
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));
        restored.from_bytes(&bytes, &[]).unwrap();
        assert_eq!(restored.incorrect_spans_key(), Some("incorrect_spans"));
        assert_eq!(restored.moves().neg_key(), Some("incorrect_spans"));
        assert_eq!(restored.labels(), vec!["GPE", "ORG"]);
    }
}
