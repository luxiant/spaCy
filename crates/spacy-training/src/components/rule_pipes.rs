//! Layer 7 [`ScorablePipe`] implementations for all 7 built-in non-neural rule pipeline
//! components and lightweight non-neural initialization helpers (`DQ-188`).

use std::path::Path;

use spacy_core::attrs::AttrId;
use spacy_infra::error::Result;
use spacy_language::pipeline::Pipe;
use spacy_rules::lookups::Lookups;
use spacy_rules::pipeline::{
    AttributeRuler, EntityRuler, Lemmatizer, MergeEntities, MergeSubtokens, Sentencizer, SpanRuler,
};

use crate::example::Example;
use crate::scorer::{
    ScoreMap, get_ner_prf, score_sents, score_spans, score_token_attr, score_token_attr_per_feat,
};
use crate::traits::ScorablePipe;

// DD:DQ-188 — Implement ScorablePipe (without no-op TrainableComponent stubs) for all 7 built-in rule pipes and separate lightweight non-neural initialization.

impl ScorablePipe for Sentencizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_sents(examples)
    }
}

impl ScorablePipe for EntityRuler {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        get_ner_prf(examples)
    }
}

impl ScorablePipe for AttributeRuler {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let mut out = ScoreMap::new();
        out.extend(score_token_attr(examples, AttrId::Tag, "tag")?);
        out.extend(score_token_attr(examples, AttrId::Pos, "pos")?);
        out.extend(score_token_attr(examples, AttrId::Morph, "morph")?);
        out.extend(score_token_attr_per_feat(examples, AttrId::Morph, "morph")?);
        out.extend(score_token_attr(examples, AttrId::Lemma, "lemma")?);
        Ok(out)
    }
}

impl ScorablePipe for SpanRuler {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        let mut out = ScoreMap::new();
        if let Some(key) = self.spans_key() {
            let attr_name = format!("spans_{key}");
            out.extend(score_spans(examples, &attr_name, Some(key), true, true)?);
        }
        if self.annotate_ents() {
            out.extend(get_ner_prf(examples)?);
        }
        Ok(out)
    }
}

impl ScorablePipe for Lemmatizer {
    fn score(&self, examples: &[Example]) -> Result<ScoreMap> {
        score_token_attr(examples, AttrId::Lemma, "lemma")
    }
}

impl ScorablePipe for MergeEntities {
    fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
        Ok(ScoreMap::new())
    }
}

impl ScorablePipe for MergeSubtokens {
    fn score(&self, _examples: &[Example]) -> Result<ScoreMap> {
        Ok(ScoreMap::new())
    }
}

/// Inject external [`Lookups`] tables into a rule-based [`Lemmatizer`] (`DQ-188`).
pub fn initialize_lemmatizer_with_lookups(
    lemmatizer: &mut Lemmatizer,
    lookups: Lookups,
) -> Result<()> {
    lemmatizer.set_lookups(lookups);
    Ok(())
}

/// Load external lookup tables from `dir` into a rule-based [`Lemmatizer`] (`DQ-188`).
pub fn initialize_lemmatizer_from_dir(
    lemmatizer: &mut Lemmatizer,
    dir: impl AsRef<Path>,
    lang: Option<&str>,
) -> Result<()> {
    lemmatizer.load_lookups_from_dir(dir, lang)
}

/// Perform lightweight non-neural initialization for a built-in rule [`Pipe`] when applicable.
///
/// Returns `Ok(true)` if the rule pipe consumed initialization data (currently [`Lemmatizer`]
/// when `lookups` is provided), or `Ok(false)` when no non-neural initialization was needed.
pub fn initialize_rule_pipe(pipe: &mut dyn Pipe, lookups: Option<Lookups>) -> Result<bool> {
    if let Some(lemmatizer) = pipe.as_any_mut().downcast_mut::<Lemmatizer>()
        && let Some(tables) = lookups
    {
        initialize_lemmatizer_with_lookups(lemmatizer, tables)?;
        return Ok(true);
    }
    Ok(false)
}
