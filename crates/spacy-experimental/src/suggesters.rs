//! Additional `@misc` candidate span suggesters for [`spacy_ml::pipeline::SpanCategorizer`]
//! (`DQ-267`, `DQ-263`).
//!
//! Implements all seven upstream suggesters:
//! - `spacy-experimental.span_finder_suggester.v1`
//! - `spacy-experimental.subtree_suggester.v1`
//! - `spacy-experimental.ngram_subtree_suggester.v1`
//! - `spacy-experimental.chunk_suggester.v1`
//! - `spacy-experimental.ngram_chunk_suggester.v1`
//! - `spacy-experimental.sentence_suggester.v1`
//! - `spacy-experimental.ngram_sentence_suggester.v1`

use std::collections::BTreeSet;
use std::sync::Arc;

use spacy_core::tokens::doc::Doc;
use spacy_infra::config::{ConfigSection, ConfigValue};
use spacy_infra::error::{Result, SpacyError};
use spacy_ml::models::SpanSuggester;
use spacy_rules::lang::en::syntax_iterators::noun_chunks;
use spacy_tensor::{Ints1d, Ints2d, Ragged};

use crate::error::invalid_param;

// DD:DQ-267 — Implement all seven @misc structural and SpanFinder candidate span suggesters with serializable SpanSuggester::Registered.

fn misc_config(name: &str) -> ConfigSection {
    let mut sec = ConfigSection::new();
    sec.insert("@misc", ConfigValue::String(name.to_string()));
    sec
}

fn validate_ngram_sizes(name: &str, sizes: &[usize]) -> Result<()> {
    if sizes.is_empty() {
        return Err(invalid_param(name, "sizes must not be empty"));
    }
    if sizes.contains(&0) {
        return Err(invalid_param(name, "ngram sizes must all be >= 1"));
    }
    Ok(())
}

/// Merge multiple per-document [`Ragged<i32>`] candidate arrays into deduplicated, sorted
/// `(start, end)` span ranges per document, matching `merge_suggesters.py`.
pub fn merge_suggestions(suggestions: &[Ragged<i32>]) -> Result<Ragged<i32>> {
    if suggestions.is_empty() {
        return Ragged::new(Ints2d::zeros(0, 2)?, Ints1d::zeros(0));
    }
    let n_docs = suggestions[0].lengths.len();
    for sug in suggestions {
        if sug.lengths.len() != n_docs {
            return Err(SpacyError::Tensor(format!(
                "merge_suggestions doc count mismatch: expected {n_docs}, got {}",
                sug.lengths.len()
            )));
        }
    }

    let mut offsets = vec![0usize; suggestions.len()];
    let mut pairs: Vec<i32> = Vec::new();
    let mut lengths: Vec<i32> = Vec::with_capacity(n_docs);

    for d in 0..n_docs {
        let mut unique_spans: BTreeSet<(i32, i32)> = BTreeSet::new();
        for (s_idx, sug) in suggestions.iter().enumerate() {
            let count = sug.lengths.as_slice()?[d] as usize;
            let data = sug.data.as_slice()?;
            let off = offsets[s_idx];
            for k in 0..count {
                let base = (off + k) * 2;
                unique_spans.insert((data[base], data[base + 1]));
            }
            offsets[s_idx] = off + count;
        }
        lengths.push(unique_spans.len() as i32);
        for (start, end) in unique_spans {
            pairs.push(start);
            pairs.push(end);
        }
    }

    let nrows = pairs.len() / 2;
    let data = Ints2d::from_vec(nrows, 2, pairs)?;
    Ragged::new(data, Ints1d::from_vec(lengths))
}

fn suggest_spans_from_key(docs: &[Doc], candidates_key: &str) -> Result<Ragged<i32>> {
    let mut pairs: Vec<i32> = Vec::new();
    let mut lengths: Vec<i32> = Vec::with_capacity(docs.len());
    for doc in docs {
        let mut count = 0_i32;
        if let Some(group) = doc.span_group(candidates_key) {
            for rec in group.records() {
                pairs.push(rec.start as i32);
                pairs.push(rec.end as i32);
                count += 1;
            }
        }
        lengths.push(count);
    }
    let data = Ints2d::from_vec(pairs.len() / 2, 2, pairs)?;
    Ragged::new(data, Ints1d::from_vec(lengths))
}

/// Suggest candidate spans from `doc.spans[candidates_key]` (`spacy-experimental.span_finder_suggester.v1`).
pub fn span_finder_suggester(candidates_key: impl Into<String>) -> Result<SpanSuggester> {
    let key = candidates_key.into();
    if key.trim().is_empty() {
        return Err(invalid_param(
            "span_finder_suggester",
            "candidates_key must not be empty",
        ));
    }
    let mut cfg = misc_config("spacy-experimental.span_finder_suggester.v1");
    cfg.insert("candidates_key", ConfigValue::String(key.clone()));
    Ok(SpanSuggester::registered(
        cfg,
        Arc::new(move |docs| suggest_spans_from_key(docs, &key)),
    ))
}

/// Suggest deduplicated syntactic subtrees per token (`spacy-experimental.subtree_suggester.v1`).
///
/// On unparsed documents, each token's `left_edge` and `right_edge` equal the token itself,
/// yielding single-token unigrams without error (matching upstream `subtree_suggester.py`).
pub fn suggest_subtrees(docs: &[Doc]) -> Result<Ragged<i32>> {
    let mut pairs: Vec<i32> = Vec::new();
    let mut lengths: Vec<i32> = Vec::with_capacity(docs.len());
    for doc in docs {
        let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut count = 0_i32;
        for token in doc.iter() {
            let left = token.left_edge().i();
            let right = token.right_edge().i();
            let idx = token.i();
            for candidate in [(left, idx + 1), (idx, right + 1), (left, right + 1)] {
                if seen.insert(candidate) {
                    pairs.push(candidate.0 as i32);
                    pairs.push(candidate.1 as i32);
                    count += 1;
                }
            }
        }
        lengths.push(count);
    }
    let data = Ints2d::from_vec(pairs.len() / 2, 2, pairs)?;
    Ragged::new(data, Ints1d::from_vec(lengths))
}

/// Construct `spacy-experimental.subtree_suggester.v1`.
#[must_use]
pub fn subtree_suggester() -> SpanSuggester {
    SpanSuggester::registered(
        misc_config("spacy-experimental.subtree_suggester.v1"),
        Arc::new(suggest_subtrees),
    )
}

/// Construct `spacy-experimental.ngram_subtree_suggester.v1`.
pub fn ngram_subtree_suggester(sizes: Vec<usize>) -> Result<SpanSuggester> {
    validate_ngram_sizes("ngram_subtree_suggester", &sizes)?;
    let mut cfg = misc_config("spacy-experimental.ngram_subtree_suggester.v1");
    cfg.insert(
        "sizes",
        ConfigValue::Array(sizes.iter().map(|&s| ConfigValue::Int(s as i64)).collect()),
    );
    let ngram = SpanSuggester::Ngram { sizes };
    Ok(SpanSuggester::registered(
        cfg,
        Arc::new(move |docs| {
            let a = ngram.suggest(docs, "")?;
            let b = suggest_subtrees(docs)?;
            merge_suggestions(&[a, b])
        }),
    ))
}

/// Suggest noun chunks via `spacy_rules::lang::en::syntax_iterators::noun_chunks`
/// (`spacy-experimental.chunk_suggester.v1`), returning `E029` when `DEP` annotations are absent.
pub fn suggest_chunks(docs: &[Doc]) -> Result<Ragged<i32>> {
    let mut pairs: Vec<i32> = Vec::new();
    let mut lengths: Vec<i32> = Vec::with_capacity(docs.len());
    for doc in docs {
        let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut count = 0_i32;
        for chunk in noun_chunks(doc)? {
            let range = (chunk.start, chunk.end);
            if seen.insert(range) {
                pairs.push(range.0 as i32);
                pairs.push(range.1 as i32);
                count += 1;
            }
        }
        lengths.push(count);
    }
    let data = Ints2d::from_vec(pairs.len() / 2, 2, pairs)?;
    Ragged::new(data, Ints1d::from_vec(lengths))
}

/// Construct `spacy-experimental.chunk_suggester.v1`.
#[must_use]
pub fn chunk_suggester() -> SpanSuggester {
    SpanSuggester::registered(
        misc_config("spacy-experimental.chunk_suggester.v1"),
        Arc::new(suggest_chunks),
    )
}

/// Construct `spacy-experimental.ngram_chunk_suggester.v1`.
pub fn ngram_chunk_suggester(sizes: Vec<usize>) -> Result<SpanSuggester> {
    validate_ngram_sizes("ngram_chunk_suggester", &sizes)?;
    let mut cfg = misc_config("spacy-experimental.ngram_chunk_suggester.v1");
    cfg.insert(
        "sizes",
        ConfigValue::Array(sizes.iter().map(|&s| ConfigValue::Int(s as i64)).collect()),
    );
    let ngram = SpanSuggester::Ngram { sizes };
    Ok(SpanSuggester::registered(
        cfg,
        Arc::new(move |docs| {
            let a = ngram.suggest(docs, "")?;
            let b = suggest_chunks(docs)?;
            merge_suggestions(&[a, b])
        }),
    ))
}

/// Suggest sentence spans via `Doc::sents` (`spacy-experimental.sentence_suggester.v1`),
/// returning `E030` when sentence boundaries are unset.
pub fn suggest_sentences(docs: &[Doc]) -> Result<Ragged<i32>> {
    let mut pairs: Vec<i32> = Vec::new();
    let mut lengths: Vec<i32> = Vec::with_capacity(docs.len());
    for doc in docs {
        let mut seen: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut count = 0_i32;
        for sent in doc.sents()? {
            let range = (sent.start(), sent.end());
            if seen.insert(range) {
                pairs.push(range.0 as i32);
                pairs.push(range.1 as i32);
                count += 1;
            }
        }
        lengths.push(count);
    }
    let data = Ints2d::from_vec(pairs.len() / 2, 2, pairs)?;
    Ragged::new(data, Ints1d::from_vec(lengths))
}

/// Construct `spacy-experimental.sentence_suggester.v1`.
#[must_use]
pub fn sentence_suggester() -> SpanSuggester {
    SpanSuggester::registered(
        misc_config("spacy-experimental.sentence_suggester.v1"),
        Arc::new(suggest_sentences),
    )
}

/// Construct `spacy-experimental.ngram_sentence_suggester.v1`.
pub fn ngram_sentence_suggester(sizes: Vec<usize>) -> Result<SpanSuggester> {
    validate_ngram_sizes("ngram_sentence_suggester", &sizes)?;
    let mut cfg = misc_config("spacy-experimental.ngram_sentence_suggester.v1");
    cfg.insert(
        "sizes",
        ConfigValue::Array(sizes.iter().map(|&s| ConfigValue::Int(s as i64)).collect()),
    );
    let ngram = SpanSuggester::Ngram { sizes };
    Ok(SpanSuggester::registered(
        cfg,
        Arc::new(move |docs| {
            let a = ngram.suggest(docs, "")?;
            let b = suggest_sentences(docs)?;
            merge_suggestions(&[a, b])
        }),
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use spacy_core::parts_of_speech::Pos;
    use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
    use spacy_infra::config::ConfigSection;
    use spacy_language::pipeline::Pipe;
    use spacy_ml::blank;
    use spacy_ml::models::{
        build_hash_embed_cnn_tok2vec, build_linear_logistic, build_mean_max_reducer,
        build_spancat_model,
    };
    use spacy_ml::pipeline::{SpanCategorizer, TrainablePipe};

    use super::*;

    #[test]
    fn subtree_and_ngram_subtree_match_upstream_counts() {
        let nlp = blank("en").unwrap();
        let mut doc = nlp.make_doc("I decided to go for a little run.").unwrap();
        assert_eq!(doc.len(), 9);

        // Unparsed doc yields 9 unigram spans without error.
        let unparsed = subtree_suggester().suggest(&[doc.clone()], "sc").unwrap();
        assert_eq!(unparsed.data.nrows(), 9);

        let heads = [1, 1, 3, 1, 3, 7, 7, 4, 1];
        let deps = [
            "nsubj", "ROOT", "aux", "xcomp", "prep", "det", "amod", "pobj", "punct",
        ];
        for (i, (&h, &d)) in heads.iter().zip(deps.iter()).enumerate() {
            doc.set_head(i, h).unwrap();
            doc.token_mut(i).unwrap().set_dep_str(d).unwrap();
        }

        let sub = subtree_suggester().suggest(&[doc.clone()], "sc").unwrap();
        assert_eq!(sub.data.nrows(), 15);

        let ngram_sub = ngram_subtree_suggester(vec![1])
            .unwrap()
            .suggest(&[doc], "sc")
            .unwrap();
        assert_eq!(ngram_sub.data.nrows(), 17);
    }

    #[test]
    fn chunk_and_sentence_suggesters_enforce_e029_and_e030() {
        let nlp = blank("en").unwrap();
        let unannotated = nlp.make_doc("The big dog ran.").unwrap();

        let chunk_err = chunk_suggester()
            .suggest(std::slice::from_ref(&unannotated), "sc")
            .unwrap_err();
        assert_eq!(chunk_err.code(), Some("E029"));

        let sent_err = sentence_suggester()
            .suggest(&[unannotated], "sc")
            .unwrap_err();
        assert_eq!(sent_err.code(), Some("E030"));

        // Annotated doc succeeds for both chunk and sentence suggesters.
        let mut doc = nlp.make_doc("The dog ran. The cat slept.").unwrap();
        for (i, &is_start) in [true, false, false, false, true, false, false, false]
            .iter()
            .enumerate()
        {
            doc.token_mut(i)
                .unwrap()
                .set_sent_start(Some(is_start))
                .unwrap();
        }
        let heads = [1, 2, 2, 2, 5, 6, 6, 6];
        let deps = [
            "det", "nsubj", "ROOT", "punct", "det", "nsubj", "ROOT", "punct",
        ];
        let pos = [
            Pos::Det,
            Pos::Noun,
            Pos::Verb,
            Pos::Punct,
            Pos::Det,
            Pos::Noun,
            Pos::Verb,
            Pos::Punct,
        ];
        for i in 0..doc.len() {
            doc.set_head(i, heads[i]).unwrap();
            doc.token_mut(i).unwrap().set_dep_str(deps[i]).unwrap();
            doc.token_mut(i).unwrap().set_pos(pos[i]);
        }

        let chunks = chunk_suggester().suggest(&[doc.clone()], "sc").unwrap();
        assert_eq!(chunks.data.nrows(), 2);

        let sents = sentence_suggester().suggest(&[doc.clone()], "sc").unwrap();
        assert_eq!(sents.data.nrows(), 2);

        let ngram_sents = ngram_sentence_suggester(vec![1])
            .unwrap()
            .suggest(&[doc], "sc")
            .unwrap();
        assert_eq!(ngram_sents.data.nrows(), 10);
    }

    #[test]
    fn spancat_roundtrips_with_registered_experimental_suggester() {
        let nlp = blank("en").unwrap();
        let t2v = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
        let reducer = build_mean_max_reducer(16).unwrap();
        let scorer = build_linear_logistic(None, Some(16)).unwrap();
        let model = build_spancat_model(t2v, reducer, scorer).unwrap();

        let sug = span_finder_suggester("span_candidates").unwrap();
        let mut spancat = SpanCategorizer::new(
            Arc::clone(nlp.vocab()),
            model,
            sug.clone(),
            "spancat",
            "sc",
            0.0,
            None,
            true,
            false,
            ConfigSection::new(),
        )
        .unwrap();
        spancat.add_label("ENT").unwrap();
        spancat.initialize(7).unwrap();

        let bytes = spancat.to_bytes(&[]).unwrap();

        // Reload into a fresh SpanCategorizer with matching registered suggester (no builtin_registry_hub failure!).
        let t2v2 = build_hash_embed_cnn_tok2vec(16, 1, 64, 1, 2, false, false).unwrap();
        let reducer2 = build_mean_max_reducer(16).unwrap();
        let scorer2 = build_linear_logistic(None, Some(16)).unwrap();
        let model2 = build_spancat_model(t2v2, reducer2, scorer2).unwrap();
        let mut restored = SpanCategorizer::new(
            Arc::clone(nlp.vocab()),
            model2,
            sug,
            "spancat",
            "sc",
            0.0,
            None,
            true,
            false,
            ConfigSection::new(),
        )
        .unwrap();
        restored.from_bytes(&bytes, &[]).unwrap();

        let mut doc = nlp.make_doc("alpha beta gamma").unwrap();
        let mut g = SpanGroup::new("span_candidates");
        g.push(SpanRecord::new(0, 2));
        doc.set_span_group("span_candidates", g).unwrap();

        restored.call(&mut doc).unwrap();
        assert_eq!(doc.span_group("sc").unwrap().len(), 1);
    }
}
