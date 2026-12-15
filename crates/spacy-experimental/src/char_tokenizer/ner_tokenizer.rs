//! NER-based trainable character retokenizer (`"experimental_char_ner_tokenizer"`) (`DQ-265`).

use std::any::Any;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::doc::{Doc, SetEntsDefault};
use spacy_core::tokens::span_group::SpanRecord;
use spacy_core::vocab::Vocab;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::Result;
use spacy_language::language::Language;
use spacy_language::pipeline::{FactoryContext, FactoryMeta, FactoryRegistry, Pipe};
use spacy_ml::models::{
    build_tb_parser_model, build_tok2vec_model, maxout_window_encoder, multi_hash_embed,
};
use spacy_ml::pipeline::trainable::{TrainablePipe, resolve_component_model};
use spacy_ml::pipeline::{EntityRecognizer, TransitionParserOptions};
use spacy_ml::thinc::model::{Model, ThincValue};
use spacy_tensor::Ops;
use spacy_training::example::Example;
use spacy_training::optimizer::Optimizer;
use spacy_training::scorer::ScoreMap;
use spacy_training::traits::{ScorablePipe, TrainableComponent};

use crate::char_tokenizer::finalize_merged_doc;
use crate::scorers::tokenizer_score;

// DD:DQ-265 — Implement CharNerTokenizer (experimental_char_ner_tokenizer) backed by EntityRecognizer with TOKEN entity spans and atomic Doc::retokenize merge.

/// Single entity label assigned to every gold token span during `CharNerTokenizer` training.
pub const CHAR_NER_TOKEN_LABEL: &str = "TOKEN";

/// Trainable character-level NER retokenizer (`"experimental_char_ner_tokenizer"`) (`DQ-265`).
#[derive(Debug, Clone)]
pub struct CharNerTokenizer {
    inner: EntityRecognizer,
}

impl CharNerTokenizer {
    /// Construct a new [`CharNerTokenizer`] wrapping `model`.
    pub fn new(
        vocab: Arc<Vocab>,
        model: Model,
        name: impl Into<String>,
        cfg: ConfigSection,
    ) -> Result<Self> {
        let inner =
            EntityRecognizer::new(vocab, model, name, TransitionParserOptions::default(), cfg)?;
        Ok(Self { inner })
    }

    /// Replace the [`Ops`] backend used by this component.
    #[must_use]
    pub fn with_ops(mut self, ops: Arc<dyn Ops>) -> Self {
        self.inner = self.inner.with_ops(ops);
        self
    }

    /// Convert a word-tokenized gold `doc` into a character-level reference `Doc` with `"TOKEN"`
    /// entity spans (omitted when `doc.has_unknown_spaces()` is true).
    pub fn convert_to_char_doc(&self, doc: &Doc) -> Result<Doc> {
        let text = doc.text();
        if text.is_empty() {
            return Ok(Doc::new(Arc::clone(doc.vocab())));
        }
        let words: Vec<String> = text.chars().map(|ch| ch.to_string()).collect();
        let spaces = vec![false; words.len()];
        let mut char_doc = Doc::from_words(Arc::clone(doc.vocab()), &words, Some(&spaces))?;
        if !doc.has_unknown_spaces() {
            let label_id = char_doc.vocab().strings().add(CHAR_NER_TOKEN_LABEL)?;
            let mut specs = Vec::with_capacity(doc.len());
            for token in doc.iter() {
                let start = token.idx();
                let end = start + token.len();
                if start < end && end <= char_doc.len() {
                    specs.push(SpanRecord::with_label(start, end, label_id));
                }
            }
            char_doc.set_ents(&specs, SetEntsDefault::Outside)?;
        }
        Ok(char_doc)
    }

    fn apply_ner_retokenize(&self, docs: &mut [Doc]) -> Result<()> {
        self.inner.pipe_batch(docs)?;
        for doc in docs {
            if doc.is_empty() {
                continue;
            }
            let orig_text = doc.text().to_string();
            let ent_ranges: Vec<(usize, usize)> =
                doc.ents().iter().map(|s| (s.start(), s.end())).collect();
            let mut merges: Vec<(usize, usize)> = Vec::new();
            let mut cursor = 0usize;
            for (idx, &(start, mut end)) in ent_ranges.iter().enumerate() {
                if start < cursor || end <= start || end > doc.len() {
                    continue;
                }
                let next_start = ent_ranges.get(idx + 1).map_or(doc.len(), |&(ns, _)| ns);
                if end < next_start
                    && let Some(next_tok) = doc.get(end)
                    && next_tok.text() == " "
                {
                    end += 1;
                }
                if end - start > 1 {
                    merges.push((start, end));
                }
                cursor = end;
            }

            if !merges.is_empty() {
                doc.retokenize(|rt| {
                    for &(start, end) in &merges {
                        rt.merge(start..end, BTreeMap::new());
                    }
                    Ok(())
                })?;
            }

            // Rebuilding via finalize_merged_doc clears temporary TOKEN ents and sets spacy=true.
            finalize_merged_doc(doc, &orig_text, None)?;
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
}

impl Pipe for CharNerTokenizer {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn call(&self, doc: &mut Doc) -> Result<()> {
        self.pipe_batch(std::slice::from_mut(doc))
    }

    fn pipe_batch(&self, docs: &mut [Doc]) -> Result<()> {
        self.apply_ner_retokenize(docs)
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
        self.inner.from_bytes(bytes, exclude)
    }

    fn to_disk(&self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.inner.to_disk(path, exclude)
    }

    fn from_disk(&mut self, path: &Path, exclude: &[&str]) -> Result<()> {
        self.inner.from_disk(path, exclude)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl TrainablePipe for CharNerTokenizer {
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
        Some(self.inner.core().core().ops_arc())
    }

    fn add_label(&mut self, label: &str) -> Result<usize> {
        self.inner.add_label(label)
    }

    fn initialize(&mut self, seed: u64) -> Result<()> {
        TrainablePipe::initialize(&mut self.inner, seed)
    }
}

impl ScorablePipe for CharNerTokenizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        tokenizer_score(examples)
    }
}

impl TrainableComponent for CharNerTokenizer {
    fn initialize(
        &mut self,
        examples: &[Example],
        nlp: Option<&Language>,
        seed: u64,
    ) -> Result<()> {
        self.inner.add_label(CHAR_NER_TOKEN_LABEL)?;
        let converted = self.convert_examples(examples)?;
        <EntityRecognizer as TrainableComponent>::initialize(&mut self.inner, &converted, nlp, seed)
    }

    fn resume_training(&mut self, seed: u64) -> Result<()> {
        <EntityRecognizer as TrainableComponent>::resume_training(&mut self.inner, seed)
    }

    fn update(
        &mut self,
        examples: &[Example],
        drop: f32,
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        let converted = self.convert_examples(examples)?;
        <EntityRecognizer as TrainableComponent>::update(
            &mut self.inner,
            &converted,
            drop,
            sgd,
            losses,
        )
    }

    fn rehearse(
        &mut self,
        examples: &[Example],
        sgd: Option<&mut Optimizer>,
        losses: Option<&mut BTreeMap<String, f64>>,
    ) -> Result<()> {
        let converted = self.convert_examples(examples)?;
        <EntityRecognizer as TrainableComponent>::rehearse(&mut self.inner, &converted, sgd, losses)
    }

    fn get_loss(&self, examples: &[Example], scores: &ThincValue) -> Result<(f64, ThincValue)> {
        let converted = self.convert_examples(examples)?;
        <EntityRecognizer as TrainableComponent>::get_loss(&self.inner, &converted, scores)
    }

    fn finish_update(&mut self, sgd: &mut Optimizer) -> Result<()> {
        <EntityRecognizer as TrainableComponent>::finish_update(&mut self.inner, sgd)
    }
}

/// Build the default `CharNerTokenizer` model using `spacy.TransitionBasedParser.v2` (`state_type = "ner"`).
pub fn build_default_char_ner_model() -> Result<Model> {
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
    build_tb_parser_model(t2v, "ner", false, 64, 2, true, None)
}

fn char_ner_default_config() -> ConfigSection {
    let mut cfg = ConfigSection::new();

    let mut scorer = ConfigSection::new();
    scorer.insert(
        "@scorers",
        ConfigValue::String(String::from("spacy-experimental.tokenizer_scorer.v1")),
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
        ConfigValue::String(String::from("spacy.TransitionBasedParser.v2")),
    );
    model.insert("state_type", ConfigValue::String(String::from("ner")));
    model.insert("extra_state_tokens", ConfigValue::Bool(false));
    model.insert("hidden_width", ConfigValue::Int(64));
    model.insert("maxout_pieces", ConfigValue::Int(2));
    model.insert("use_upper", ConfigValue::Bool(true));
    model.insert("nO", ConfigValue::Null);
    model.insert("tok2vec", ConfigValue::Section(t2v));
    cfg.insert("model", ConfigValue::Section(model));

    cfg
}

/// Default [`FactoryMeta`] for `"experimental_char_ner_tokenizer"`.
#[must_use]
pub fn char_ner_tokenizer_factory_meta() -> FactoryMeta {
    let mut weights = BTreeMap::new();
    weights.insert(String::from("token_f"), Some(0.5));
    weights.insert(String::from("token_p"), Some(0.0));
    weights.insert(String::from("token_r"), Some(0.0));
    weights.insert(String::from("token_acc"), None);

    FactoryMeta::new("experimental_char_ner_tokenizer")
        .with_assigns(["token.is_sent_start"])
        .with_retokenizes(true)
        .with_default_config(char_ner_default_config())
        .with_default_score_weights(weights)
}

/// Register `"experimental_char_ner_tokenizer"` into `registry`.
pub fn register_char_ner_tokenizer_factory(registry: &mut FactoryRegistry) -> Result<()> {
    let meta = char_ner_tokenizer_factory_meta();
    registry.register_factory(
        "experimental_char_ner_tokenizer",
        meta,
        |ctx: &FactoryContext<'_>| {
            let model = resolve_component_model(ctx, build_default_char_ner_model)?;
            Ok(Box::new(CharNerTokenizer::new(
                Arc::clone(ctx.vocab()),
                model,
                ctx.name(),
                ConfigSection::new(),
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
    fn char_ner_tokenizer_converges_clears_ents_and_roundtrips() {
        let nlp = blank("en").unwrap();
        let texts = ["Hello world!", "Good morning!"];
        let train_docs: Vec<Doc> = texts.iter().map(|t| nlp.make_doc(t).unwrap()).collect();

        let pretok = CharPretokenizer::new(Arc::clone(nlp.vocab()));
        let examples: Vec<Example> = train_docs
            .iter()
            .map(|gold| Example::new(pretok.tokenize(gold.text()).unwrap(), gold.clone()).unwrap())
            .collect();

        let t2v = build_hash_embed_cnn_tok2vec(24, 1, 128, 2, 2, false, false).unwrap();
        let model = build_tb_parser_model(t2v, "ner", false, 32, 2, true, None).unwrap();
        let mut comp = CharNerTokenizer::new(
            Arc::clone(nlp.vocab()),
            model,
            "char_ner",
            ConfigSection::new(),
        )
        .unwrap()
        .with_ops(Arc::new(CpuOps::deterministic()));

        <CharNerTokenizer as TrainableComponent>::initialize(&mut comp, &examples, None, 19)
            .unwrap();
        assert_eq!(comp.labels(), vec![String::from(CHAR_NER_TOKEN_LABEL)]);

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
            assert!(pred.ents().is_empty());
            let pred_words: Vec<&str> = pred.iter().map(|t| t.text()).collect();
            let gold_words: Vec<&str> = gold.iter().map(|t| t.text()).collect();
            assert_eq!(pred_words, gold_words);
        }

        let bytes = comp.to_bytes(&[]).unwrap();
        let t2v2 = build_hash_embed_cnn_tok2vec(24, 1, 128, 2, 2, false, false).unwrap();
        let model2 = build_tb_parser_model(t2v2, "ner", false, 32, 2, true, None).unwrap();
        let mut loaded = CharNerTokenizer::new(
            Arc::clone(nlp.vocab()),
            model2,
            "char_ner",
            ConfigSection::new(),
        )
        .unwrap();
        loaded.from_bytes(&bytes, &[]).unwrap();

        let mut d1 = pretok.tokenize("Hello world!").unwrap();
        let mut d2 = pretok.tokenize("Hello world!").unwrap();
        comp.call(&mut d1).unwrap();
        loaded.call(&mut d2).unwrap();
        assert_eq!(
            d1.iter().map(|t| t.text()).collect::<Vec<_>>(),
            d2.iter().map(|t| t.text()).collect::<Vec<_>>()
        );
    }
}
