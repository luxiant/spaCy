//! Universal Dependencies sentence-to-[`Doc`] mapping and offline CoNLL-U conversion.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::doc::Doc;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use udpipe_resf::{Sentence, TokenMisc};

use crate::error::map_udpipe_error;

// DD:DQ-242 — Enforce sent_start -> UPOS/XPOS/UFeats/LEMMA -> HEAD/DEPREL ordering and MWT/SpaceAfter rules.
// DD:DQ-350 — Enforce 256 MiB CoNLL-U input cap and explicit InvalidInput rejection on reversed/overlapping MWTs and bad HEADs.

/// Maximum CoNLL-U input byte size accepted by [`conllu_to_doc`] (256 MiB, `DQ-350`).
pub const MAX_CONLLU_INPUT_BYTES: usize = 256 * 1024 * 1024;

/// Map a Universal Dependencies `UPOS` tag string into a spaCy [`Pos`] variant.
///
/// Empty strings and `"_"` map to [`Pos::NoTag`]. Standard spaCy tags resolve through
/// [`Pos::from_name`], and any other non-empty custom tag safely normalizes to [`Pos::X`].
pub(crate) fn map_upos(raw: &str) -> Pos {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "_" {
        return Pos::NoTag;
    }
    Pos::from_name(trimmed).unwrap_or(Pos::X)
}

/// Parse a CoNLL-U document string offline and map it into a spaCy [`Doc`].
///
/// Empty or whitespace-only inputs produce a zero-token [`Doc`]. Inputs exceeding
/// [`MAX_CONLLU_INPUT_BYTES`], malformed CoNLL-U rows, reversed/overlapping MWT ranges,
/// or out-of-range dependency heads return [`SpacyError::InvalidInput`].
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
    validate_conllu_ranges(conllu)?;
    let mut reader = udpipe_resf::new_input_format("conllu").map_err(map_udpipe_error)?;
    let sentences = reader.read_sentences(conllu).map_err(map_udpipe_error)?;
    sentences_to_doc(vocab, &sentences, true)
}

fn validate_conllu_ranges(conllu: &str) -> Result<()> {
    let mut mwt_covered: BTreeSet<usize> = BTreeSet::new();
    let mut mwt_ranges: Vec<(usize, usize)> = Vec::new();
    let mut word_count: usize = 0;

    let flush_sentence = |mwt_covered: &mut BTreeSet<usize>,
                          mwt_ranges: &mut Vec<(usize, usize)>,
                          word_count: &mut usize|
     -> Result<()> {
        for &(start, end) in mwt_ranges.iter() {
            if end > *word_count {
                return Err(SpacyError::InvalidInput(format!(
                    "CoNLL-U multiword token range {start}-{end} is out of bounds for sentence of length {}",
                    *word_count
                )));
            }
        }
        mwt_covered.clear();
        mwt_ranges.clear();
        *word_count = 0;
        Ok(())
    };

    for raw_line in conllu.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            flush_sentence(&mut mwt_covered, &mut mwt_ranges, &mut word_count)?;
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
            word_count += 1;
        }
    }
    flush_sentence(&mut mwt_covered, &mut mwt_ranges, &mut word_count)
}

/// Convert a slice of `udpipe-resf` [`Sentence`] structs directly into a spaCy [`Doc`]
/// without CoNLL-U string round-trips.
pub(crate) fn sentences_to_doc(
    vocab: Arc<Vocab>,
    sentences: &[Sentence],
    apply_parse: bool,
) -> Result<Doc> {
    let mut words: Vec<&str> = Vec::new();
    let mut spaces: Vec<bool> = Vec::new();
    let mut sent_ranges: Vec<(usize, usize)> = Vec::new();
    let mut last_has_explicit_spaces_after = false;

    for sentence in sentences {
        let real_words = sentence.real_words();
        if real_words.is_empty() {
            continue;
        }

        // Index multiword token ranges (1-based inclusive) -> (id_last, mwt_space_after, has_explicit_spaces_after).
        let mut mwt_by_word_id: BTreeMap<usize, (usize, bool, bool)> = BTreeMap::new();
        for mwt in &sentence.multiword_tokens {
            if mwt.id_first == 0 || mwt.id_first > mwt.id_last || mwt.id_last > real_words.len() {
                return Err(SpacyError::InvalidInput(format!(
                    "UD multiword token range {}-{} is out of bounds for sentence of length {}",
                    mwt.id_first,
                    mwt.id_last,
                    real_words.len()
                )));
            }
            let mwt_space = mwt.space_after();
            let explicit_after = has_explicit_spaces_after(mwt.misc());
            for wid in mwt.id_first..=mwt.id_last {
                if mwt_by_word_id
                    .insert(wid, (mwt.id_last, mwt_space, explicit_after))
                    .is_some()
                {
                    return Err(SpacyError::InvalidInput(format!(
                        "UD multiword token range {}-{} overlaps an earlier multiword token at word {wid}",
                        mwt.id_first, mwt.id_last
                    )));
                }
            }
        }

        let start = words.len();
        for (local_idx, word) in real_words.iter().enumerate() {
            let word_id = local_idx + 1;
            if word.form.is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "UD word at sentence position {word_id} has an empty surface form"
                )));
            }
            let (space, explicit_after) =
                if let Some(&(id_last, mwt_space, mwt_explicit)) = mwt_by_word_id.get(&word_id) {
                    if word_id < id_last {
                        (false, false)
                    } else {
                        (mwt_space, mwt_explicit)
                    }
                } else {
                    (word.space_after(), has_explicit_spaces_after(word.misc()))
                };

            words.push(word.form.as_str());
            spaces.push(space);
            last_has_explicit_spaces_after = explicit_after;
        }
        let end = words.len();
        sent_ranges.push((start, end));
    }

    if words.is_empty() {
        return Doc::from_words(vocab, &[] as &[&str], Some(&[]));
    }

    // Avoid synthetic trailing whitespace on the document's final token unless MISC explicitly requests it.
    if !last_has_explicit_spaces_after && let Some(last_space) = spaces.last_mut() {
        *last_space = false;
    }

    let mut doc = Doc::from_words(vocab, &words, Some(&spaces))?;

    // Stage (1): Record sentence starts before any DEP assignment to avoid E043 conflicts.
    for &(start, end) in &sent_ranges {
        for idx in start..end {
            // INVARIANT: `start..end` is strictly within `0..doc.len()` built from the same sentences.
            let mut tok = doc
                .token_mut(idx)
                .expect("token index within sentence range must exist");
            tok.set_sent_start(Some(idx == start))?;
        }
    }

    // Stage (2): Record UPOS, XPOS, UFeats (Vocab::morphology), and LEMMA.
    let mut non_empty_sentences = sentences.iter().filter(|s| !s.real_words().is_empty());
    for &(start, _end) in &sent_ranges {
        // INVARIANT: `sent_ranges` contains one entry per non-empty sentence in `sentences`.
        let sentence = non_empty_sentences
            .next()
            .expect("non-empty sentence count matches sent_ranges");
        for (local_idx, word) in sentence.real_words().iter().enumerate() {
            let global_idx = start + local_idx;
            // INVARIANT: `global_idx` is bounded by `start..end` inside `0..doc.len()`.
            let mut tok = doc
                .token_mut(global_idx)
                .expect("token index must exist during lexical annotation");

            let pos = map_upos(&word.upostag);
            if pos != Pos::NoTag {
                tok.set_pos(pos);
            }

            let xpos = word.xpostag.trim();
            if !xpos.is_empty() && xpos != "_" {
                tok.set_tag_str(xpos)?;
            }

            let feats = word.feats.trim();
            if !feats.is_empty() && feats != "_" {
                tok.set_morph_str(feats)?;
            }

            let lemma = word.lemma.as_str();
            if !lemma.is_empty() && (lemma != "_" || word.form == "_") {
                tok.set_lemma_str(lemma)?;
            }
        }
    }

    // Stage (3): Record syntactic HEAD and DEPREL after sent_start is finalized.
    if apply_parse {
        let mut non_empty_sentences = sentences.iter().filter(|s| !s.real_words().is_empty());
        for &(start, end) in &sent_ranges {
            // INVARIANT: `sent_ranges` contains one entry per non-empty sentence in `sentences`.
            let sentence = non_empty_sentences
                .next()
                .expect("non-empty sentence count matches sent_ranges");
            let sent_len = end - start;
            let mut pending_arcs: Vec<(usize, usize, Option<&str>)> = Vec::new();

            for (local_idx, word) in sentence.real_words().iter().enumerate() {
                let global_idx = start + local_idx;
                let deprel = {
                    let trimmed = word.deprel.trim();
                    if trimmed.is_empty() || trimmed == "_" {
                        None
                    } else {
                        Some(trimmed)
                    }
                };
                if let Some(head_1based) = word.head {
                    let head_global = if head_1based == 0 {
                        global_idx
                    } else if head_1based <= sent_len {
                        start + (head_1based - 1)
                    } else {
                        return Err(SpacyError::InvalidInput(format!(
                            "UD head index {head_1based} for word {} is out of bounds for sentence of length {sent_len}",
                            local_idx + 1
                        )));
                    };
                    pending_arcs.push((global_idx, head_global, deprel));
                } else if let Some(rel) = deprel {
                    // INVARIANT: `global_idx` is bounded by `start..end` inside `0..doc.len()`.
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
    }

    Ok(doc)
}

fn has_explicit_spaces_after(misc: &str) -> bool {
    if misc.is_empty() {
        return false;
    }
    misc.split('|').any(|item| item.starts_with("SpacesAfter="))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn udpipe_conllu_rejects_oversized_bad_head_and_reversed_or_overlapping_mwt() {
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
