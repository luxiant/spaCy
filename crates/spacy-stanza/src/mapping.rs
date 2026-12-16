//! Stanza [`Document`]-to-spaCy [`Doc`] mapping and offline CoNLL-U conversion.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::doc::{Doc, SetEntsDefault};
use spacy_core::tokens::span_group::SpanRecord;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use stanza_resf::{CoNLL, ConllReadOptions, Document, Token};

use crate::error::map_stanza_error;

// DD:DQ-246 — Enforce sent_start -> UPOS/XPOS/UFeats/LEMMA -> HEAD/DEPREL -> doc.ents order with MWT span mapping.
// DD:DQ-350 — Enforce 256 MiB CoNLL-U input cap and explicit InvalidInput rejection on reversed/overlapping MWTs and bad HEADs.

/// Maximum CoNLL-U input byte size accepted by [`conllu_to_doc`] (256 MiB, `DQ-350`).
pub const MAX_CONLLU_INPUT_BYTES: usize = 256 * 1024 * 1024;

/// Map an optional Universal Dependencies `UPOS` tag into a spaCy [`Pos`] variant.
///
/// `None`, `""`, and `"_"` map to [`Pos::NoTag`]. Standard spaCy tags resolve through
/// [`Pos::from_name`], and any other non-empty custom tag safely normalizes to [`Pos::X`].
pub(crate) fn map_upos(raw: Option<&str>) -> Pos {
    let Some(value) = raw else {
        return Pos::NoTag;
    };
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed == "_" {
        return Pos::NoTag;
    }
    Pos::from_name(trimmed).unwrap_or(Pos::X)
}

/// Parse a CoNLL-U document string offline using `stanza-resf` (`reconstruct_text = true`)
/// and map UD annotations plus NER spans (`doc.ents`) into a spaCy [`Doc`].
///
/// Empty or whitespace-only inputs produce a zero-token [`Doc`]. Inputs exceeding
/// [`MAX_CONLLU_INPUT_BYTES`], reversed/overlapping MWT ranges, or out-of-bounds dependency
/// heads return [`SpacyError::InvalidInput`].
pub fn conllu_to_doc(vocab: Arc<Vocab>, conllu: &str) -> Result<Doc> {
    conllu_to_doc_with_limit(vocab, conllu, MAX_CONLLU_INPUT_BYTES)
}

fn conllu_to_doc_with_limit(
    vocab: Arc<Vocab>,
    conllu: &str,
    max_input_bytes: usize,
) -> Result<Doc> {
    if conllu.len() > max_input_bytes {
        return Err(SpacyError::InvalidInput(format!(
            "CoNLL-U input length {} exceeds maximum limit of {max_input_bytes} bytes",
            conllu.len()
        )));
    }
    if conllu.trim().is_empty() {
        return Doc::from_words(vocab, &[] as &[&str], Some(&[]));
    }
    validate_conllu_structure(conllu)?;
    let read_opts = ConllReadOptions::new().with_reconstruct_text(true);
    let mut stanza_doc =
        CoNLL::conll2doc_with_options(conllu, &read_opts).map_err(map_stanza_error)?;

    // Support both Stanza's lowercase `ner=` MISC key (parsed natively) and uppercase `NER=`.
    let mut backfilled_ner = false;
    for sentence in stanza_doc.sentences_mut() {
        for token in sentence.tokens_mut() {
            if token.ner().is_none()
                && let Some(ner_val) = token.misc_get("NER").map(ToOwned::to_owned)
            {
                token.set_ner(Some(ner_val));
                backfilled_ner = true;
            }
        }
    }
    if backfilled_ner {
        stanza_doc.build_ents().map_err(map_stanza_error)?;
    }

    stanza_doc_to_spacy_doc(vocab, &stanza_doc)
}

fn validate_conllu_structure(conllu: &str) -> Result<()> {
    let mut mwt_covered: BTreeSet<usize> = BTreeSet::new();
    let mut mwt_ranges: Vec<(usize, usize)> = Vec::new();
    let mut heads: Vec<usize> = Vec::new();

    let flush_sentence = |mwt_covered: &mut BTreeSet<usize>,
                          mwt_ranges: &mut Vec<(usize, usize)>,
                          heads: &mut Vec<usize>|
     -> Result<()> {
        let sent_len = heads.len();
        for &(start, end) in mwt_ranges.iter() {
            if end > sent_len {
                return Err(SpacyError::InvalidInput(format!(
                    "CoNLL-U multiword token range {start}-{end} is out of bounds for sentence of length {sent_len}"
                )));
            }
        }
        for (idx, &h) in heads.iter().enumerate() {
            if h > sent_len {
                return Err(SpacyError::InvalidInput(format!(
                    "CoNLL-U head index {h} for word {} is out of bounds for sentence of length {sent_len}",
                    idx + 1
                )));
            }
        }
        mwt_covered.clear();
        mwt_ranges.clear();
        heads.clear();
        Ok(())
    };

    for raw_line in conllu.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            flush_sentence(&mut mwt_covered, &mut mwt_ranges, &mut heads)?;
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 10 {
            continue;
        }
        let id = cols[0];
        if id.contains('.') {
            continue;
        }
        if let Some((s, e)) = id.split_once('-') {
            let start: usize = s.parse().map_err(|_| {
                SpacyError::InvalidInput(format!("invalid CoNLL-U multiword token ID '{id}'"))
            })?;
            let end: usize = e.parse().map_err(|_| {
                SpacyError::InvalidInput(format!("invalid CoNLL-U multiword token ID '{id}'"))
            })?;
            if start == 0 || end < start {
                return Err(SpacyError::InvalidInput(format!(
                    "invalid reversed or zero-based CoNLL-U multiword token range '{id}'"
                )));
            }
            for wid in start..=end {
                if !mwt_covered.insert(wid) {
                    return Err(SpacyError::InvalidInput(format!(
                        "overlapping CoNLL-U multiword token range '{id}' at word ID {wid}"
                    )));
                }
            }
            mwt_ranges.push((start, end));
        } else {
            let head_str = cols[6].trim();
            let head_val = if head_str == "_" || head_str.is_empty() {
                0usize
            } else {
                head_str.parse::<usize>().map_err(|_| {
                    SpacyError::InvalidInput(format!("invalid CoNLL-U head index '{head_str}'"))
                })?
            };
            heads.push(head_val);
        }
    }
    flush_sentence(&mut mwt_covered, &mut mwt_ranges, &mut heads)
}

/// Convert a `stanza_resf::Document` into a spaCy [`Doc`] following the strict 4-stage
/// annotation order (`sent_start` -> lexical UD -> dependency parse -> `doc.ents`).
pub(crate) fn stanza_doc_to_spacy_doc(vocab: Arc<Vocab>, stanza_doc: &Document) -> Result<Doc> {
    let flat_tokens: Vec<&Token> = stanza_doc
        .sentences()
        .iter()
        .flat_map(|s| s.tokens().iter())
        .collect();

    let mut words: Vec<&str> = Vec::new();
    let mut spaces: Vec<bool> = Vec::new();
    let mut sent_word_ranges: Vec<(usize, usize)> = Vec::new();
    let mut sent_token_word_ranges: Vec<Vec<Range<usize>>> = Vec::new();
    let mut global_tok_idx = 0usize;
    let mut last_token_explicit_spaces_after = false;

    for sentence in stanza_doc.sentences() {
        if sentence.tokens().is_empty() {
            continue;
        }
        let sent_start = words.len();
        let mut tok_ranges = Vec::with_capacity(sentence.tokens().len());

        for token in sentence.tokens() {
            let tok_words = token.words();
            let tok_word_start = words.len();
            let next_token = flat_tokens.get(global_tok_idx + 1).copied();
            global_tok_idx += 1;

            for (w_idx, word) in tok_words.iter().enumerate() {
                if word.text().is_empty() {
                    return Err(SpacyError::InvalidInput(format!(
                        "Stanza word '{}' has an empty surface form",
                        word.id()
                    )));
                }
                let is_last_subword = w_idx + 1 == tok_words.len();
                let space = if !is_last_subword {
                    false
                } else {
                    resolve_token_trailing_space(token, word.misc_get("SpaceAfter"), next_token)
                };
                words.push(word.text());
                spaces.push(space);
            }

            let tok_word_end = words.len();
            tok_ranges.push(tok_word_start..tok_word_end);
            last_token_explicit_spaces_after = token.misc_get("SpacesAfter").is_some();
        }

        let sent_end = words.len();
        if sent_end > sent_start {
            sent_word_ranges.push((sent_start, sent_end));
            sent_token_word_ranges.push(tok_ranges);
        }
    }

    if words.is_empty() {
        return Doc::from_words(vocab, &[] as &[&str], Some(&[]));
    }

    let doc_text_ends_with_ws = stanza_doc
        .text()
        .is_some_and(|raw| raw.chars().last().is_some_and(char::is_whitespace));
    if !last_token_explicit_spaces_after
        && !doc_text_ends_with_ws
        && let Some(last_space) = spaces.last_mut()
    {
        *last_space = false;
    }

    let mut doc = Doc::from_words(vocab, &words, Some(&spaces))?;

    // Stage (1): Record sentence starts before any DEP assignment to avoid E043 conflicts.
    for &(start, end) in &sent_word_ranges {
        for idx in start..end {
            // INVARIANT: `start..end` lies strictly within `0..doc.len()`.
            let mut tok = doc
                .token_mut(idx)
                .expect("token index within sentence range must exist");
            tok.set_sent_start(Some(idx == start))?;
        }
    }

    // Stage (2): Record UPOS, XPOS, UFeats (Vocab::morphology), and LEMMA.
    let mut non_empty_sents = stanza_doc.sentences().iter().filter(|s| s.word_count() > 0);
    for &(start, _end) in &sent_word_ranges {
        // INVARIANT: `sent_word_ranges` holds one entry per non-empty sentence.
        let sentence = non_empty_sents
            .next()
            .expect("non-empty sentence count matches sent_word_ranges");
        for (local_idx, word) in sentence.words().enumerate() {
            let global_idx = start + local_idx;
            // INVARIANT: `global_idx` lies within `start..end` inside `0..doc.len()`.
            let mut tok = doc
                .token_mut(global_idx)
                .expect("token index must exist during lexical annotation");

            let pos = map_upos(word.upos());
            if pos != Pos::NoTag {
                tok.set_pos(pos);
            }

            if let Some(xpos) = word.xpos() {
                let trimmed = xpos.trim();
                if !trimmed.is_empty() && trimmed != "_" {
                    tok.set_tag_str(trimmed)?;
                }
            }

            if let Some(feats) = word.feats() {
                let trimmed = feats.trim();
                if !trimmed.is_empty() && trimmed != "_" {
                    tok.set_morph_str(trimmed)?;
                }
            }

            if let Some(lemma) = word.lemma()
                && !lemma.is_empty()
                && (lemma != "_" || word.text() == "_")
            {
                tok.set_lemma_str(lemma)?;
            }
        }
    }

    // Stage (3): Record syntactic HEAD and DEPREL after sent_start is finalized.
    let mut non_empty_sents = stanza_doc.sentences().iter().filter(|s| s.word_count() > 0);
    for &(start, end) in &sent_word_ranges {
        // INVARIANT: `sent_word_ranges` holds one entry per non-empty sentence.
        let sentence = non_empty_sents
            .next()
            .expect("non-empty sentence count matches sent_word_ranges");
        let sent_len = end - start;
        let mut pending_arcs: Vec<(usize, usize, Option<&str>)> = Vec::new();

        for (local_idx, word) in sentence.words().enumerate() {
            let global_idx = start + local_idx;
            let deprel = word.deprel().and_then(|rel| {
                let trimmed = rel.trim();
                if trimmed.is_empty() || trimmed == "_" {
                    None
                } else {
                    Some(trimmed)
                }
            });

            if let Some(head_u32) = word.head() {
                let head_1based = usize::try_from(head_u32).map_err(|_| {
                    SpacyError::InvalidInput(format!(
                        "Stanza head index {head_u32} exceeds platform usize"
                    ))
                })?;
                let head_global = if head_1based == 0 {
                    global_idx
                } else if head_1based <= sent_len {
                    start + (head_1based - 1)
                } else {
                    return Err(SpacyError::InvalidInput(format!(
                        "Stanza head index {head_1based} for word {} is out of bounds for sentence of length {sent_len}",
                        local_idx + 1
                    )));
                };
                pending_arcs.push((global_idx, head_global, deprel));
            } else if let Some(rel) = deprel {
                // INVARIANT: `global_idx` lies within `start..end` inside `0..doc.len()`.
                let mut tok = doc
                    .token_mut(global_idx)
                    .expect("token index must exist during dep annotation");
                tok.set_dep_str(rel)?;
            }
        }

        for (token_i, head_i, deprel) in pending_arcs {
            doc.set_head(token_i, head_i)?;
            if let Some(rel) = deprel {
                // INVARIANT: `token_i` was validated by `doc.set_head` immediately above.
                let mut tok = doc
                    .token_mut(token_i)
                    .expect("token index validated by set_head must exist");
                tok.set_dep_str(rel)?;
            }
        }
    }

    // Stage (4): Map per-sentence NER spans (`sentence.ents()`) via MWT-aware token-to-word ranges.
    let mut has_ner_annotations = false;
    let mut ent_records: Vec<SpanRecord> = Vec::new();
    let mut non_empty_sents = stanza_doc.sentences().iter().filter(|s| s.word_count() > 0);
    for tok_ranges in &sent_token_word_ranges {
        // INVARIANT: `sent_token_word_ranges` holds one entry per non-empty sentence.
        let sentence = non_empty_sents
            .next()
            .expect("non-empty sentence count matches sent_token_word_ranges");
        if sentence.tokens().iter().any(|t| t.ner().is_some()) || !sentence.ents().is_empty() {
            has_ner_annotations = true;
        }
        for span in sentence.ents() {
            let tok_range = span.token_range();
            if tok_range.is_empty() || tok_range.end > tok_ranges.len() {
                return Err(SpacyError::InvalidInput(format!(
                    "Stanza entity span token range {}..{} is invalid for sentence with {} tokens",
                    tok_range.start,
                    tok_range.end,
                    tok_ranges.len()
                )));
            }
            let word_start = tok_ranges[tok_range.start].start;
            let word_end = tok_ranges[tok_range.end - 1].end;
            if word_start >= word_end {
                return Err(SpacyError::InvalidInput(format!(
                    "Stanza entity span '{}' maps to an empty word range {word_start}..{word_end}",
                    span.text()
                )));
            }
            let label = span.span_type().trim();
            if label.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "Stanza entity span '{}' has an empty entity type label",
                    span.text()
                )));
            }
            let label_id = doc.vocab().strings().add(label)?;
            ent_records.push(SpanRecord::with_label(word_start, word_end, label_id));
        }
    }

    if has_ner_annotations {
        doc.set_ents(&ent_records, SetEntsDefault::Outside)?;
    }

    Ok(doc)
}

fn resolve_token_trailing_space(
    token: &Token,
    word_space_after: Option<&str>,
    next_token: Option<&Token>,
) -> bool {
    if token.misc_get("SpaceAfter") == Some("No") || word_space_after == Some("No") {
        return false;
    }
    if let (Some(tok_end), Some(next_start)) =
        (token.end_char(), next_token.and_then(Token::start_char))
    {
        return next_start > tok_end;
    }
    !token.spaces_after().is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stanza_conllu_rejects_oversized_bad_head_and_reversed_or_overlapping_mwt() {
        assert_eq!(MAX_CONLLU_INPUT_BYTES, 256 * 1024 * 1024);
        let vocab = Arc::new(Vocab::new());

        let valid = "1\tHello\thello\tINTJ\tUH\t_\t0\troot\t_\t_\n";
        assert!(matches!(
            conllu_to_doc_with_limit(Arc::clone(&vocab), valid, valid.len() - 1),
            Err(SpacyError::InvalidInput(_))
        ));

        let bad_head = "1\tHello\thello\tINTJ\tUH\t_\t5\troot\t_\t_\n";
        assert!(matches!(
            conllu_to_doc(Arc::clone(&vocab), bad_head),
            Err(SpacyError::InvalidInput(_))
        ));

        let reversed_mwt = "2-1\tdel\t_\t_\t_\t_\t_\t_\t_\t_\n1\tde\tde\tADP\t_\t_\t2\tcase\t_\t_\n2\tel\tel\tDET\t_\t_\t0\troot\t_\t_\n";
        assert!(matches!(
            conllu_to_doc(Arc::clone(&vocab), reversed_mwt),
            Err(SpacyError::InvalidInput(_))
        ));

        let overlapping_mwt = "1-2\tab\t_\t_\t_\t_\t_\t_\t_\t_\n2-3\tbc\t_\t_\t_\t_\t_\t_\t_\t_\n1\ta\ta\tNOUN\t_\t_\t0\troot\t_\t_\n2\tb\tb\tNOUN\t_\t_\t1\tdep\t_\t_\n3\tc\tc\tNOUN\t_\t_\t1\tdep\t_\t_\n";
        assert!(matches!(
            conllu_to_doc(Arc::clone(&vocab), overlapping_mwt),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
