//! Tagger-based trainable character retokenizer (`"experimental_char_tagger_tokenizer"`) (`DQ-265`).

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_language::language::Language;
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_ml::models::{
    build_tagger_model, build_tok2vec_model, maxout_window_encoder, multi_hash_embed,
};
use spacy_ml::pipeline::Tagger;
use spacy_ml::pipeline::trainable::{TrainablePipe, cfg_opt_bool, resolve_component_model};
use spacy_ml::thinc::model::{Model, ThincValue};
use spacy_tensor::Ops;
use spacy_training::example::Example;
use spacy_training::optimizer::Optimizer;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::{ScorablePipe, TrainableComponent};

use crate::char_tokenizer::finalize_merged_doc;
use crate::scorers::{tokenizer_score, tokenizer_senter_score};

// DD:DQ-265 — Implement CharTaggerTokenizer (experimental_char_tagger_tokenizer) with atomic Doc::retokenize merge, trailing-space normalization, and S/T/I/O tag learning.

/// Trainable character-level tagger retokenizer (`"experimental_char_tagger_tokenizer"`) (`DQ-265`).
#[derive(Debug, Clone)]
pub struct CharTaggerTokenizer {
    inner: Tagger,
    annotate_sents: bool,
}

impl CharTaggerTokenizer {
    /// Construct a new [`CharTaggerTokenizer`] wrapping `model`.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        annotate_sents: bool,
        mut cfg: ConfigSection,
    ) -> Result<Self> {
        cfg.insert("annotate_sents", ConfigValue::Bool(annotate_sents));
        let inner = Tagger::new(vocab, model, name, true, "!", cfg)?;
        Ok(Self {
            inner,
            annotate_sents,
        })
    }

    /// Replace the [`Ops`] backend used by this component.
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.inner = self.inner.with_ops(ops);
        self
    }

    /// Return whether sentence boundaries (`S` tag) are annotated during retokenization.
    #[must_use]
    pub const fn annotate_sents(&self) -> bool {
        self.annotate_sents
    }

    /// Convert a word-tokenized gold `doc` into a character-level reference `Doc` tagged with
    /// `S`, `T`, `I`, `O` (omitting tags when `doc.has_unknown_spaces()` is true).
    pub fn convert_to_char_doc(&self, doc: &Doc) -> Result<Doc> {
        let text = doc.text();
        if text.is_empty() {
            return Ok(Doc::new(Arc::clone(doc.vocab())));
        }
        let words: Vec<String> = text.chars().map(|ch| ch.to_string()).collect();
        let spaces = vec![false; words.len()];
        let mut char_doc = Doc::from_words(Arc::clone(doc.vocab()), &words, Some(&spaces))?;
        if !doc.has_unknown_spaces() {
            for i in 0..char_doc.len() {
                if let Some(mut tok) = char_doc.token_mut(i) {
                    tok.set_tag_str("O")?;
                }
            }
            for token in doc.iter() {
                let start_idx = token.idx();
                let tok_len = token.len();
                if start_idx >= char_doc.len() {
                    continue;
                }
                let start_tag = if self.annotate_sents && token.is_sent_start() == Some(true) {
                    "S"
                } else {
                    "T"
                };
                if let Some(mut tok) = char_doc.token_mut(start_idx) {
                    tok.set_tag_str(start_tag)?;
                }
                for offset in 1..tok_len {
                    if let Some(mut tok) = char_doc.token_mut(start_idx + offset) {
                        tok.set_tag_str("I")?;
                    }
                }
            }
        }
        Ok(char_doc)
    }

    /// Run lock-free forward prediction returning per-character tag index vectors.
    pub fn predict(&self, docs: &[Doc]) -> Result<Vec<Vec<usize>>> {
        self.inner.predict(docs)
    }

    /// Merge predicted character runs atomically via [`Doc::retokenize`] and finalize trailing
    /// spaces and optional sentence boundaries while preserving `doc.text() == orig_text`.
    pub fn set_annotations(&self, docs: &mut [Doc], batch_tag_ids: &[Vec<usize>]) -> Result<()> {
        if docs.len() != batch_tag_ids.len() {
            return Err(SpacyError::Tensor(format!(
                "CharTaggerTokenizer.set_annotations batch mismatch: {} docs vs {} tag sequences",
                docs.len(),
                batch_tag_ids.len()
            )));
        }
        let labels = self.inner.labels();
        let sent_label_id = labels.iter().position(|l| l == "S");
        let token_label_id = labels.iter().position(|l| l == "T");
        if sent_label_id.is_none() && token_label_id.is_none() {
            return Err(SpacyError::domain(
                "E143",
                format!(
                    "CharTaggerTokenizer '{}' labels must include 'T' or 'S' before inference.",
                    self.inner.name()
                ),
            ));
        }

        for (doc, tag_ids) in docs.iter_mut().zip(batch_tag_ids.iter()) {
            if doc.is_empty() {
                continue;
            }
            if tag_ids.len() != doc.len() {
                return Err(SpacyError::Tensor(format!(
                    "CharTaggerTokenizer tag count {} != doc length {}",
                    tag_ids.len(),
                    doc.len()
                )));
            }
            let orig_text = doc.text().to_string();

            let mut sent_starts: BTreeSet<usize> = BTreeSet::new();
            if self.annotate_sents {
                sent_starts.insert(0);
                if let Some(s_id) = sent_label_id {
                    for (j, &tid) in tag_ids.iter().enumerate() {
                        if tid == s_id
                            && let Some(tok) = doc.get(j)
                        {
                            sent_starts.insert(tok.idx());
                        }
                    }
                }
            }

            let mut merges: Vec<(usize, usize)> = Vec::new();
            let mut token_start = 0usize;
            for (j, &tid) in tag_ids.iter().enumerate().skip(1) {
                let is_boundary = Some(tid) == token_label_id || Some(tid) == sent_label_id;
                if is_boundary {
                    if j - token_start > 1 {
                        merges.push((token_start, j));
                    }
                    token_start = j;
                }
            }
            // Merge trailing multi-character word run (fixes upstream trailing-word omission).
            if doc.len() - token_start > 1 {
                merges.push((token_start, doc.len()));
            }

            if !merges.is_empty() {
                doc.retokenize(|rt| {
                    for &(start, end) in &merges {
                        rt.merge(start..end, BTreeMap::new());
                    }
                    Ok(())
                })?;
            }

            let sent_opt = if self.annotate_sents {
                Some(&sent_starts)
            } else {
                None
            };
            finalize_merged_doc(doc, &orig_text, sent_opt)?;
        }
        Ok(())
    }

    fn convert_examples(&self, examples: &[Example]) -> Result<Vec<Example>> {
        let mut out = Vec::with_capacity(examples.len());
        for eg in examples {
            let char_ref = self.convert_to_char_doc(&eg.reference)?;
            out.push(Example::new(eg.predicted.clone(), char_ref)?);
        }
        Ok(out)
    }

    fn sync_from_cfg(&mut self) -> Result<()> {
        if let Some(cfg) = self.inner.cfg() {
            self.annotate_sents = cfg_opt_bool(&cfg, "annotate_sents", self.annotate_sents)?;
        }
        Ok(())
    }
}

impl Pipe for CharTaggerTokenizer {
    fn name(&self) -> &str {
        self.inner.name()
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
        self.inner.labels()
    }

    fn cfg(&self) -> Option<ConfigSection> {
        self.inner.cfg()
    }

    fn is_serializable(&self) -> bool {
        true
    }

    fn to_bytes(&self, exclude: &[&str]) -> Result<Vec<u8>> {
        self.inner.to_bytes(exclude)
    }

    fn from_bytes(&mut self, bytes: &[u8], exclude: &[&str]) -> Result<()> {
        self.inner.from_bytes(bytes, exclude)?;
        self.sync_from_cfg()
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.inner.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.inner.from_disk(path, exclude)?;
        self.sync_from_cfg()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl TrainablePipe for CharTaggerTokenizer {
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

    fn ops_arc(&self) -> Option<Arc<dyn Ops>> {
        Some(self.inner.core().ops_arc())
    }

    fn add_label(&mut self, label: &str) -> Result<usize> {
        self.inner.add_label(label)
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        TrainablePipe::initialize(&mut self.inner, seed)
    }
}

impl ScorablePipe for CharTaggerTokenizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        if self.annotate_sents {
            tokenizer_senter_score(examples)
        } else {
            tokenizer_score(examples)
        }
    }
}

impl TrainableComponent for CharTaggerTokenizer {
    fn initialize(
        &mut self,
        examples: &[Example],
        nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        let converted = self.convert_examples(examples)?;
        <Tagger as TrainableComponent>::initialize(&mut self.inner, &converted, nlp, seed)
    }

    fn resume_training(&mut self, seed: u64) -> Result<()> {
        <Tagger as TrainableComponent>::resume_training(&mut self.inner, seed)
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        let converted = self.convert_examples(examples)?;
        <Tagger as TrainableComponent>::update(&mut self.inner, &converted, drop, sgd, losses)
    }

    fn rehearse(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        let converted = self.convert_examples(examples)?;
        <Tagger as TrainableComponent>::rehearse(&mut self.inner, &converted, sgd, losses)
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let converted = self.convert_examples(examples)?;
        <Tagger as TrainableComponent>::get_loss(&self.inner, &converted, scores)
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        <Tagger as TrainableComponent>::finish_update(&mut self.inner, sgd)
    }
}

/// Build the default `CharTaggerTokenizer` model using `spacy.Tagger.v2` + `spacy.Tok2Vec.v2`.
pub fn build_default_char_tagger_model() -> Result<Model> {
    let embed = multi_hash_embed(
        128,
        vec![
            AttrId::Orth,
            AttrId::Lower,
            AttrId::IsDigit,
            AttrId::IsAlpha,
            AttrId::IsSpace,
            AttrId::IsPunct,
        ],
        vec![1000, 500, 50, 50, 50, 50],
        false,
    )?;
    let encode = maxout_window_encoder(128, 4, 2, 4)?;
    let t2v = build_tok2vec_model(embed, encode)?;
    build_tagger_model(t2v, None, false)
}

fn char_tagger_default_config() -> ConfigSection {
    let mut cfg = ConfigSection::new();
    cfg.insert("annotate_sents", ConfigValue::Bool(true));

    let mut scorer = ConfigSection::new();
    scorer.insert(
        "@scorers",
        ConfigValue::String(String::from(
            "spacy-experimental.tokenizer_senter_scorer.v1",
        )),
    );
    cfg.insert("scorer", ConfigValue::Section(scorer));

    let mut embed = ConfigSection::new();
    embed.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.MultiHashEmbed.v2")),
    );
    embed.insert("width", ConfigValue::Int(128));
    embed.insert(
        "attrs",
        ConfigValue::Array(vec![
            ConfigValue::String(String::from("ORTH")),
            ConfigValue::String(String::from("LOWER")),
            ConfigValue::String(String::from("NORM")),
            ConfigValue::String(String::from("SHAPE")),
        ]),
    );
    embed.insert(
        "rows",
        ConfigValue::Array(vec![
            ConfigValue::Int(1000),
            ConfigValue::Int(500),
            ConfigValue::Int(500),
            ConfigValue::Int(100),
        ]),
    );
    embed.insert("include_static_vectors", ConfigValue::Bool(false));

    let mut encode = ConfigSection::new();
    encode.insert(
        "@architectures",
        ConfigValue::String(String::from("spacy.MaxoutWindowEncoder.v2")),
    );
    encode.insert("width", ConfigValue::Int(128));
    encode.insert("depth", ConfigValue::Int(4));
    encode.insert("window_size", ConfigValue::Int(4));
    encode.insert("maxout_pieces", ConfigValue::Int(2));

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
        ConfigValue::String(String::from("spacy.Tagger.v2")),
    );
    model.insert("tok2vec", ConfigValue::Section(t2v));
    model.insert("nO", ConfigValue::Null);
    model.insert("normalize", ConfigValue::Bool(false));
    cfg.insert("model", ConfigValue::Section(model));

    cfg
}

/// Default [`FactoryMeta`] for `"experimental_char_tagger_tokenizer"`.
#[must_use]
pub fn char_tagger_tokenizer_factory_meta() -> FactoryMeta {
    let mut weights = BTreeMap::new();
    weights.insert(String::from("token_f"), Some(0.5));
    weights.insert(String::from("token_p"), Some(0.0));
    weights.insert(String::from("token_r"), Some(0.0));
    weights.insert(String::from("token_acc"), None);
    weights.insert(String::from("sents_f"), Some(1.0));
    weights.insert(String::from("sents_p"), Some(0.0));
    weights.insert(String::from("sents_r"), Some(0.0));

    FactoryMeta::new("experimental_char_tagger_tokenizer")
        .with_retokenizes(true)
        .with_default_config(char_tagger_default_config())
        .with_default_score_weights(weights)
}

/// Register `"experimental_char_tagger_tokenizer"` into `registry`.
pub fn register_char_tagger_tokenizer_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = char_tagger_tokenizer_factory_meta();
    registry.register_factory(
        "experimental_char_tagger_tokenizer",
        meta,
        |ctx: &FactoryContext<'_>| {
            let annotate_sents = cfg_opt_bool(ctx.pipe_cfg(), "annotate_sents", true)?;
            let model = resolve_component_model(ctx, build_default_char_tagger_model)?;
            let mut cfg = ConfigSection::new();
            if let Some(labels) = ctx.pipe_cfg().get("labels") {
                cfg.insert("labels", labels.clone());
            }
            Ok(Box::new(CharTaggerTokenizer::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                annotate_sents,
                cfg,
            )?))
        },
    )
}

#[cfg(test)]
mod tests {
    use spacy_language::tokenizer::DocTokenizer;
    use spacy_ml::blank;
    use spacy_ml::models::build_hash_embed_cnn_tok2vec;
    use spacy_tensor::CpuOps;
    use spacy_training::optimizer::{AdamConfig, Optimizer};
    use spacy_training::schedule::FloatSchedule;

    use crate::char_tokenizer::CharPretokenizer;

    use super::*;

    #[test]
    fn char_tagger_tokenizer_converges_and_roundtrips() {
        let nlp = blank("en").unwrap();
        let texts = ["This is a sentence.", "Here is another!", "Cats sleep"];
        let train_docs: Vec<Doc> = texts
            .iter()
            .map(|t| {
                let mut d = nlp.make_doc(t).unwrap();
                if !d.is_empty() {
                    d.token_mut(0).unwrap().set_sent_start(Some(true)).unwrap();
                    for i in 1..d.len() {
                        d.token_mut(i).unwrap().set_sent_start(Some(false)).unwrap();
                    }
                }
                d
            })
            .collect();

        let pretok = CharPretokenizer::new(Arc::clone(nlp.vocab()));
        let examples: Vec<Example> = train_docs
            .iter()
            .map(|gold| Example::new(pretok.tokenize(gold.text()).unwrap(), gold.clone()).unwrap())
            .collect();

        let t2v = build_hash_embed_cnn_tok2vec(24, 2, 128, 2, 2, false, false).unwrap();
        let model = build_tagger_model(t2v, None, false).unwrap();
        let mut comp = CharTaggerTokenizer::new(
            Arc::clone(nlp.vocab()),
            model,
            "char_tagger",
            true,
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));

        <CharTaggerTokenizer as TrainableComponent>::initialize(&mut comp, &examples, None, 11)
            .unwrap();
        assert!(comp.labels().contains(&String::from("T")));
        assert!(comp.labels().contains(&String::from("S")));

        let mut opt = Optimizer::adam(AdamConfig {
            learn_rate: FloatSchedule::constant(0.02).unwrap(),
            ..AdamConfig::default()
        })
        .unwrap();
        for _ in 0..80 {
            comp.update(&examples, 0.0, Some(&mut opt), None).unwrap();
        }

        for gold in &train_docs {
            let mut pred = pretok.tokenize(gold.text()).unwrap();
            comp.call(&mut pred).unwrap();
            assert_eq!(pred.text(), gold.text());
            let pred_words: Vec<&str> = pred.iter().map(|t| t.text()).collect();
            let gold_words: Vec<&str> = gold.iter().map(|t| t.text()).collect();
            assert_eq!(pred_words, gold_words);
        }

        // Bytes roundtrip preserves predictions exactly.
        let bytes = comp.to_bytes(&[]).unwrap();
        let t2v2 = build_hash_embed_cnn_tok2vec(24, 2, 128, 2, 2, false, false).unwrap();
        let model2 = build_tagger_model(t2v2, None, false).unwrap();
        let mut loaded = CharTaggerTokenizer::new(
            Arc::clone(nlp.vocab()),
            model2,
            "char_tagger",
            false,
            ConfigSection::new(),
        )
        .unwrap();
        loaded.from_bytes(&bytes, &[]).unwrap();
        assert!(loaded.annotate_sents());

        let mut d1 = pretok.tokenize("Cats sleep").unwrap();
        let mut d2 = pretok.tokenize("Cats sleep").unwrap();
        comp.call(&mut d1).unwrap();
        loaded.call(&mut d2).unwrap();
        assert_eq!(
            d1.iter().map(|t| t.text()).collect::<Vec<_>>(),
            d2.iter().map(|t| t.text()).collect::<Vec<_>>()
        );
    }
}
