//! Dedicated `@scorers` factories for `spacy-experimental` components (`DQ-268`).
//!
//! Registers all four upstream scorers (`tokenizer_scorer.v1`, `tokenizer_senter_scorer.v1`,
//! `span_finder_scorer.v1`, `biaffine_parser_scorer.v1`) alongside compatible aliases
//! (`arc_predicter_scorer.v1`, `arc_labeler_scorer.v1`) returning neutral [`ScoreMap`] values.

use std::collections::BTreeSet;

use spacy_core::attrs::AttrId;
use spacy_core::tokens::span_group::SpanGroup;
use spacy_infra::error::Result;
use spacy_training::example::Example;
use spacy_training::registry::ScorerFn;
use spacy_training::scorer::{
    PRFScore, ScoreMap, ScoreValue, score_deps, score_spans, score_tokenization,
};

use crate::span_finder::{DEFAULT_PREDICTED_KEY, DEFAULT_TRAINING_KEY};

// DD:DQ-268 — Provide dedicated @scorers factories reusing ScorerFn and neutral ScoreMap.

/// Score tokenization accuracy and character-span PRF (`spacy-experimental.tokenizer_scorer.v1`).
pub fn tokenizer_score(examples: &[Example]) -> Result<ScoreMap> {
    Ok(score_tokenization(examples))
}

/// Build a [`ScorerFn`] for `spacy-experimental.tokenizer_scorer.v1`.
#[must_use]
pub fn make_tokenizer_scorer() -> ScorerFn {
    ScorerFn::new(tokenizer_score)
}

/// Score tokenization together with unlabeled sentence boundary PRF (`spacy-experimental.tokenizer_senter_scorer.v1`).
pub fn tokenizer_senter_score(examples: &[Example]) -> Result<ScoreMap> {
    let mut results = score_tokenization(examples);
    let mut sent_scores = score_spans(examples, "sents", None, false, false)?;
    sent_scores.remove("sents_per_type");
    results.extend(sent_scores);
    Ok(results)
}

/// Build a [`ScorerFn`] for `spacy-experimental.tokenizer_senter_scorer.v1`.
#[must_use]
pub fn make_tokenizer_senter_scorer() -> ScorerFn {
    ScorerFn::new(tokenizer_senter_score)
}

/// Score unlabeled candidate span boundaries produced by `SpanFinder` (`spacy-experimental.span_finder_scorer.v1`).
///
/// Evaluates `example.predicted.span_group(predicted_key)` against
/// `example.reference.span_group(training_key)` with `allow_overlap = true` and `labeled = false`,
/// returning `span_finder_{predicted_key}_{p,r,f}`.
pub fn span_finder_score(
    examples: &[Example],
    predicted_key: &str,
    training_key: &str,
) -> Result<ScoreMap> {
    let mut mapped_examples = Vec::with_capacity(examples.len());
    for eg in examples {
        let mut ref_doc = eg.reference.clone();
        if let Some(train_group) = eg.reference.span_group(training_key) {
            let mut copied = SpanGroup::new(predicted_key);
            for rec in train_group.records() {
                copied.push(*rec);
            }
            ref_doc.set_span_group(predicted_key, copied)?;
        }
        mapped_examples.push(Example::new(eg.predicted.clone(), ref_doc)?);
    }
    let attr = format!("span_finder_{predicted_key}");
    let mut scores = score_spans(&mapped_examples, &attr, Some(predicted_key), false, true)?;
    scores.remove(&format!("{attr}_per_type"));
    Ok(scores)
}

/// Build a [`ScorerFn`] for `spacy-experimental.span_finder_scorer.v1`.
#[must_use]
pub fn make_span_finder_scorer(
    predicted_key: impl Into<String>,
    training_key: impl Into<String>,
) -> ScorerFn {
    let pred = predicted_key.into();
    let train = training_key.into();
    ScorerFn::new(move |examples| span_finder_score(examples, &pred, &train))
}

/// Build a [`ScorerFn`] for `spacy-experimental.span_finder_scorer.v1` using default span keys.
#[must_use]
pub fn make_default_span_finder_scorer() -> ScorerFn {
    make_span_finder_scorer(DEFAULT_PREDICTED_KEY, DEFAULT_TRAINING_KEY)
}

/// Score Biaffine dependency parsing (`spacy-experimental.biaffine_parser_scorer.v1`), returning
/// sentence-bounded `bound_dep_las` / `bound_dep_uas` merged with `Scorer::score_deps`.
pub fn biaffine_parser_score(examples: &[Example]) -> Result<ScoreMap> {
    let mut labelled = PRFScore::new();
    let mut unlabelled = PRFScore::new();

    for example in examples {
        if !example.predicted.has_annotation(AttrId::SentStart) {
            continue;
        }
        let (aligned_heads, aligned_labels) = example.get_aligned_parse(false)?;
        let mut gold_deps: BTreeSet<(usize, usize, String)> = BTreeSet::new();
        let mut pred_deps: BTreeSet<(usize, usize, String)> = BTreeSet::new();

        for sent in example.predicted.sents()? {
            for tok in sent.iter() {
                let Some(gold_head) = aligned_heads[tok.i()] else {
                    continue;
                };
                if gold_head < sent.start() || gold_head >= sent.end() {
                    continue;
                }
                let gold_label = match aligned_labels[tok.i()].as_deref() {
                    Some(label) => label.to_string(),
                    None => String::new(),
                };
                let pred_dep = if tok.dep() == 0 {
                    String::new()
                } else {
                    tok.dep_()?.to_string()
                };
                gold_deps.insert((tok.i(), gold_head, gold_label));
                pred_deps.insert((tok.i(), tok.head().i(), pred_dep));
            }
        }

        labelled.score_set(&pred_deps, &gold_deps);
        let pred_unlab: BTreeSet<(usize, usize)> =
            pred_deps.iter().map(|&(i, h, _)| (i, h)).collect();
        let gold_unlab: BTreeSet<(usize, usize)> =
            gold_deps.iter().map(|&(i, h, _)| (i, h)).collect();
        unlabelled.score_set(&pred_unlab, &gold_unlab);
    }

    let mut scores = score_deps(examples, "dep", &[])?;
    scores.insert(
        String::from("bound_dep_las"),
        ScoreValue::Scalar(labelled.fscore()),
    );
    scores.insert(
        String::from("bound_dep_uas"),
        ScoreValue::Scalar(unlabelled.fscore()),
    );
    Ok(scores)
}

/// Build a [`ScorerFn`] for `spacy-experimental.biaffine_parser_scorer.v1`.
#[must_use]
pub fn make_biaffine_parser_scorer() -> ScorerFn {
    ScorerFn::new(biaffine_parser_score)
}

/// Score `ArcPredicter` unlabeled arc attachments (`spacy-experimental.arc_predicter_scorer.v1`).
pub fn arc_predicter_score(examples: &[Example]) -> Result<ScoreMap> {
    biaffine_parser_score(examples)
}

/// Build a [`ScorerFn`] for `spacy-experimental.arc_predicter_scorer.v1`.
#[must_use]
pub fn make_arc_predicter_scorer() -> ScorerFn {
    ScorerFn::new(arc_predicter_score)
}

/// Score `ArcLabeler` labeled dependency relations (`spacy-experimental.arc_labeler_scorer.v1`).
pub fn arc_labeler_score(examples: &[Example]) -> Result<ScoreMap> {
    biaffine_parser_score(examples)
}

/// Build a [`ScorerFn`] for `spacy-experimental.arc_labeler_scorer.v1`.
#[must_use]
pub fn make_arc_labeler_scorer() -> ScorerFn {
    ScorerFn::new(arc_labeler_score)
}

#[cfg(test)]
mod tests {
    use spacy_core::tokens::span_group::SpanRecord;
    use spacy_ml::blank;

    use super::*;

    #[test]
    fn tokenizer_and_senter_scorers_report_perfect_scores() {
        let nlp = blank("en").unwrap();
        let mut pred = nlp.make_doc("Hello world. Goodbye.").unwrap();
        pred.token_mut(0)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        pred.token_mut(1)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        pred.token_mut(2)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        pred.token_mut(3)
            .unwrap()
            .set_sent_start(Some(true))
            .unwrap();
        pred.token_mut(4)
            .unwrap()
            .set_sent_start(Some(false))
            .unwrap();
        let ex = Example::new(pred.clone(), pred).unwrap();

        let tok = make_tokenizer_scorer()
            .score(std::slice::from_ref(&ex))
            .unwrap();
        assert_eq!(tok.get("token_acc").and_then(ScoreValue::as_f64), Some(1.0));

        let ts = make_tokenizer_senter_scorer().score(&[ex]).unwrap();
        assert_eq!(ts.get("token_f").and_then(ScoreValue::as_f64), Some(1.0));
        assert_eq!(ts.get("sents_f").and_then(ScoreValue::as_f64), Some(1.0));
        assert!(!ts.contains_key("sents_per_type"));
    }

    #[test]
    fn span_finder_and_biaffine_scorers_compute_expected_metrics() {
        let nlp = blank("en").unwrap();
        let mut pred = nlp.make_doc("She likes green eggs").unwrap();
        let mut ref_doc = nlp.make_doc("She likes green eggs").unwrap();

        let mut pg = SpanGroup::new("span_candidates");
        pg.push(SpanRecord::new(2, 4));
        pred.set_span_group("span_candidates", pg).unwrap();

        let mut tg = SpanGroup::new("sc");
        tg.push(SpanRecord::new(2, 4));
        ref_doc.set_span_group("sc", tg).unwrap();

        // Set gold & predicted heads/deps + sent_start.
        for doc in [&mut pred, &mut ref_doc] {
            doc.token_mut(0)
                .unwrap()
                .set_sent_start(Some(true))
                .unwrap();
            for i in 1..4 {
                doc.token_mut(i)
                    .unwrap()
                    .set_sent_start(Some(false))
                    .unwrap();
            }
            for (i, h) in [(0, 1), (1, 1), (2, 3), (3, 1)] {
                doc.set_head(i, h).unwrap();
            }
            for (i, dep) in [(0, "nsubj"), (1, "ROOT"), (2, "amod"), (3, "dobj")] {
                doc.token_mut(i).unwrap().set_dep_str(dep).unwrap();
            }
        }

        let ex = Example::new(pred, ref_doc).unwrap();
        let sf = make_default_span_finder_scorer()
            .score(std::slice::from_ref(&ex))
            .unwrap();
        assert_eq!(
            sf.get("span_finder_span_candidates_f")
                .and_then(ScoreValue::as_f64),
            Some(1.0)
        );

        let bp = make_biaffine_parser_scorer()
            .score(std::slice::from_ref(&ex))
            .unwrap();
        assert_eq!(
            bp.get("bound_dep_uas").and_then(ScoreValue::as_f64),
            Some(1.0)
        );
        assert_eq!(
            bp.get("bound_dep_las").and_then(ScoreValue::as_f64),
            Some(1.0)
        );
        assert_eq!(bp.get("dep_uas").and_then(ScoreValue::as_f64), Some(1.0));
        assert_eq!(bp.get("dep_las").and_then(ScoreValue::as_f64), Some(1.0));

        let ap = make_arc_predicter_scorer()
            .score(std::slice::from_ref(&ex))
            .unwrap();
        assert_eq!(ap.get("dep_uas").and_then(ScoreValue::as_f64), Some(1.0));

        let al = make_arc_labeler_scorer()
            .score(std::slice::from_ref(&ex))
            .unwrap();
        assert_eq!(al.get("dep_las").and_then(ScoreValue::as_f64), Some(1.0));
    }
}
