//! Pure safe Rust BILUO, IOB, and character-offset conversion utilities (`DQ-179`).
//!
//! Mirrors `spacy/training/iob_utils.py`, emitting `[W030]` via [`crate::diag`] on token-boundary
//! misalignment and returning [`SpacyError::Domain`] (`E067`, `E068`, `E103`, `E177`) on invalid
//! offsets or malformed tag sequences.

use std::collections::{BTreeMap, BTreeSet};

use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::span_group::SpanRecord;
use spacy_infra::error::{Result, SpacyError};

use crate::diag;

// DD:DQ-179 — Implement pure safe Rust BILUO/IOB/offset conversions with W030 misalignment warnings and strict domain errors.

/// Convert IOB tags (`O`, `B-X`, `I-X`, or already-BILUO `L-X`/`U-X`) into BILUO tags (`DQ-179`).
///
/// Returns [`SpacyError::Domain`] (`E177`) on ill-formed tags lacking an entity label.
pub fn iob_to_biluo(tags: &[&str]) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(tags.len());
    let mut idx = 0usize;
    while idx < tags.len() {
        while idx < tags.len() && tags[idx] == "O" {
            out.push(String::from("O"));
            idx += 1;
        }
        if idx >= tags.len() {
            break;
        }

        let tag = tags[idx];
        idx += 1;
        let suffix = tag.get(1..).unwrap_or("");
        let target_in = format!("I{suffix}");
        let target_last = format!("L{suffix}");

        let mut length = 1usize;
        while idx < tags.len() && (tags[idx] == target_in || tags[idx] == target_last) {
            length += 1;
            idx += 1;
        }

        let label = tag.get(2..).unwrap_or("");
        if length == 1 {
            if label.is_empty() {
                return Err(SpacyError::domain(
                    "E177",
                    format!("Ill-formed IOB input detected: {tag}"),
                ));
            }
            out.push(format!("U-{label}"));
        } else {
            out.push(format!("B-{label}"));
            for _ in 1..(length - 1) {
                out.push(format!("I-{label}"));
            }
            out.push(format!("L-{label}"));
        }
    }
    Ok(out)
}

/// Convert BILUO tags into IOB tags by mapping `U-` to `B-` and `L-` to `I-` (`DQ-179`).
pub fn biluo_to_iob(tags: &[&str]) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(tags.len());
    for &tag in tags {
        if let Some(rest) = tag.strip_prefix("U-") {
            out.push(format!("B-{rest}"));
        } else if let Some(rest) = tag.strip_prefix("L-") {
            out.push(format!("I-{rest}"));
        } else {
            out.push(tag.to_string());
        }
    }
    Ok(out)
}

/// Encode character-offset entity triples `(start_char, end_char, label)` into per-token BILUO tags
/// using `"O"` as the default non-entity tag (`DQ-179`).
///
/// Emits a `[W030]` warning when any entity offset fails to align with token boundaries (leaving `"-"`),
/// and returns [`SpacyError::Domain`] (`E103`) on overlapping, reversed, or out-of-bounds offsets.
pub fn offsets_to_biluo_tags(doc: &Doc, entities: &[(usize, usize, &str)]) -> Result<Vec<String>> {
    offsets_to_biluo_tags_with_missing(doc, entities, "O")
}

/// Encode character-offset entity triples into per-token BILUO tags with a custom `missing` filler.
pub fn offsets_to_biluo_tags_with_missing(
    doc: &Doc,
    entities: &[(usize, usize, &str)],
    missing: &str,
) -> Result<Vec<String>> {
    let doc_char_len = doc.text().chars().count();
    let mut tokens_in_ents: BTreeMap<usize, (usize, usize, &str)> = BTreeMap::new();
    let mut starts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut ends: BTreeMap<usize, usize> = BTreeMap::new();
    for token in doc.iter() {
        starts.insert(token.idx(), token.i());
        ends.insert(token.idx() + token.len(), token.i());
    }

    let mut biluo: Vec<String> = vec![String::from("-"); doc.len()];

    for &(start_char, end_char, label) in entities {
        if start_char > end_char || end_char > doc_char_len {
            return Err(SpacyError::domain(
                "E103",
                format!(
                    "Invalid entity character offsets ({start_char}, {end_char}, '{label}') for document of char length {doc_char_len}."
                ),
            ));
        }

        if label.is_empty() {
            for (&s, &tok_i) in &starts {
                if s >= start_char && s < end_char {
                    biluo[tok_i] = String::from("O");
                }
            }
        } else {
            for char_index in start_char..end_char {
                if let Some(&prev) = tokens_in_ents.get(&char_index) {
                    return Err(SpacyError::domain(
                        "E103",
                        format!(
                            "Trying to set conflicting doc.ents: '{prev:?}' and '({start_char}, {end_char}, {label:?})'. A token can only be part of one entity."
                        ),
                    ));
                }
                tokens_in_ents.insert(char_index, (start_char, end_char, label));
            }

            if let (Some(&start_token), Some(&end_token)) =
                (starts.get(&start_char), ends.get(&end_char))
            {
                if start_token == end_token {
                    biluo[start_token] = format!("U-{label}");
                } else if start_token < end_token {
                    biluo[start_token] = format!("B-{label}");
                    for slot in biluo.iter_mut().take(end_token).skip(start_token + 1) {
                        *slot = format!("I-{label}");
                    }
                    biluo[end_token] = format!("L-{label}");
                }
            }
        }
    }

    let mut entity_chars: BTreeSet<usize> = BTreeSet::new();
    for &(start_char, end_char, _) in entities {
        for c in start_char..end_char {
            entity_chars.insert(c);
        }
    }

    for token in doc.iter() {
        let overlaps =
            (token.idx()..(token.idx() + token.len())).any(|c| entity_chars.contains(&c));
        if !overlaps {
            biluo[token.i()] = missing.to_string();
        }
    }

    if missing != "-" && biluo.iter().any(|tag| tag == "-") {
        let preview_text: String = if doc_char_len > 50 {
            let prefix: String = doc.text().chars().take(50).collect();
            format!("{prefix}...")
        } else {
            doc.text().to_string()
        };
        let ent_str = format!("{entities:?}");
        let preview_ents = if ent_str.chars().count() > 50 {
            let prefix: String = ent_str.chars().take(50).collect();
            format!("{prefix}...")
        } else {
            ent_str
        };
        diag::emit_warning(
            "W030",
            &format!(
                "Some entities could not be aligned in the text \"{preview_text}\" with entities \"{preview_ents}\"."
            ),
        );
    }

    Ok(biluo)
}

/// Convert `doc.ents` into per-token BILUO tags with the specified `missing` filler.
pub fn doc_to_biluo_tags(doc: &Doc, missing: &str) -> Result<Vec<String>> {
    let mut owned: Vec<(usize, usize, String)> = Vec::new();
    for ent in doc.ents() {
        let label = ent.label_()?.to_string();
        owned.push((ent.start_char(), ent.end_char(), label));
    }
    let refs: Vec<(usize, usize, &str)> =
        owned.iter().map(|(s, e, l)| (*s, *e, l.as_str())).collect();
    offsets_to_biluo_tags_with_missing(doc, &refs, missing)
}

/// Convert `doc.ents` into per-token BILUO tags preserving unset (`"-"`) vs explicit outside (`"O"`).
pub fn doc_to_biluo_tags_with_partial(doc: &Doc) -> Result<Vec<String>> {
    let mut ents = doc_to_biluo_tags(doc, "-")?;
    for token in doc.iter() {
        if token.ent_iob() == 2 {
            ents[token.i()] = String::from("O");
        }
    }
    Ok(ents)
}

/// Parse BILUO tags into `(label, start_token, end_token_inclusive)` tuples (`DQ-179`).
///
/// Mirrors `spacy/training/iob_utils.py::tags_to_entities`: `end_token_inclusive` is inclusive
/// (increment by `1` for half-open spans). Unset/`"-"` tokens outside an open span yield
/// `("", i, i)`. Returns `E067` on stray `I`/`L` tags and `E068` on unknown tag prefixes.
pub fn tags_to_entities(tags: &[&str]) -> Result<Vec<(String, usize, usize)>> {
    let mut entities: Vec<(String, usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;

    for (i, &tag) in tags.iter().enumerate() {
        if tag.is_empty() || tag.starts_with('-') {
            if start.is_some() {
                start = None;
            } else {
                entities.push((String::new(), i, i));
            }
        } else if tag.starts_with('O') {
            // Outside entity.
        } else if tag.starts_with('I') {
            if start.is_none() {
                let prefix = &tags[..=i];
                return Err(SpacyError::domain(
                    "E067",
                    format!(
                        "Invalid BILUO tag sequence: Got a tag starting with 'I' without preceding 'B': {prefix:?}"
                    ),
                ));
            }
        } else if tag.starts_with('U') {
            let label = tag.get(2..).unwrap_or("");
            entities.push((label.to_string(), i, i));
        } else if tag.starts_with('B') {
            start = Some(i);
        } else if tag.starts_with('L') {
            let Some(s) = start else {
                let prefix = &tags[..=i];
                return Err(SpacyError::domain(
                    "E067",
                    format!(
                        "Invalid BILUO tag sequence: Got a tag starting with 'L' without preceding 'B': {prefix:?}"
                    ),
                ));
            };
            let label = tag.get(2..).unwrap_or("");
            entities.push((label.to_string(), s, i));
            start = None;
        } else {
            return Err(SpacyError::domain(
                "E068",
                format!("Invalid BILUO tag: '{tag}'."),
            ));
        }
    }

    Ok(entities)
}

/// Convert per-token BILUO tags into [`SpanRecord`] entries on `doc` (`DQ-179`).
///
/// Missing-IOB tokens (`"-"`) are returned as [`SpanRecord`] with `label == 0`.
pub fn biluo_tags_to_spans(doc: &Doc, tags: &[&str]) -> Result<Vec<SpanRecord>> {
    if tags.len() != doc.len() {
        return Err(SpacyError::domain(
            "E035",
            format!(
                "BILUO tags length {} does not match Doc length {}.",
                tags.len(),
                doc.len()
            ),
        ));
    }
    let token_offsets = tags_to_entities(tags)?;
    let mut spans = Vec::with_capacity(token_offsets.len());
    for (label, start_idx, end_idx) in token_offsets {
        let end_exclusive = end_idx + 1;
        if end_exclusive > doc.len() {
            return Err(SpacyError::domain(
                "E035",
                format!(
                    "Entity span [{start_idx}, {end_exclusive}) exceeds Doc length {}.",
                    doc.len()
                ),
            ));
        }
        if label.is_empty() {
            spans.push(SpanRecord::new(start_idx, end_exclusive));
        } else {
            let label_id = doc.vocab().strings().add(&label)?;
            spans.push(SpanRecord::with_label(start_idx, end_exclusive, label_id));
        }
    }
    Ok(spans)
}

/// Convert per-token BILUO tags into character-offset `(start_char, end_char, label)` triples (`DQ-179`).
pub fn biluo_tags_to_offsets(doc: &Doc, tags: &[&str]) -> Result<Vec<(usize, usize, String)>> {
    let spans = biluo_tags_to_spans(doc, tags)?;
    let mut out = Vec::with_capacity(spans.len());
    for rec in spans {
        let span = doc.slice(rec.start, rec.end)?;
        let label = if rec.label == 0 {
            String::new()
        } else {
            doc.vocab().strings().get(rec.label)?.to_string()
        };
        out.push((span.start_char(), span.end_char(), label));
    }
    Ok(out)
}

/// Remove the leading BILUO prefix (up to and including the first `'-'`) from `tag` (`DQ-179`).
#[must_use]
pub fn remove_biluo_prefix(tag: &str) -> &str {
    match tag.split_once('-') {
        Some((_, label)) => label,
        None => tag,
    }
}

/// Upstream spaCy compatibility alias for [`remove_biluo_prefix`].
#[must_use]
pub fn remove_bilu_prefix(tag: &str) -> &str {
    remove_biluo_prefix(tag)
}

/// Split a BILUO tag such as `"B-ORG"` into `("B", "ORG")` (`DQ-179`).
///
/// If `tag` contains no `'-'`, returns `(tag, "")`.
#[must_use]
pub fn split_biluo_label(tag: &str) -> (&str, &str) {
    match tag.split_once('-') {
        Some((prefix, label)) => (prefix, label),
        None => (tag, ""),
    }
}

/// Upstream spaCy compatibility alias for [`split_biluo_label`].
#[must_use]
pub fn split_bilu_label(tag: &str) -> (&str, &str) {
    split_biluo_label(tag)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use spacy_core::vocab::Vocab;

    use super::*;

    #[test]
    fn biluo_and_iob_roundtrip_and_errors() {
        let iob = ["B-PER", "I-PER", "O", "B-ORG", "B-MULTI-LOC", "I-MULTI-LOC"];
        let biluo = iob_to_biluo(&iob).unwrap();
        assert_eq!(
            biluo,
            vec!["B-PER", "L-PER", "O", "U-ORG", "B-MULTI-LOC", "L-MULTI-LOC"]
        );
        let biluo_refs: Vec<&str> = biluo.iter().map(String::as_str).collect();
        assert_eq!(
            biluo_to_iob(&biluo_refs).unwrap(),
            vec!["B-PER", "I-PER", "O", "B-ORG", "B-MULTI-LOC", "I-MULTI-LOC"]
        );

        assert_eq!(iob_to_biluo(&["B-"]).unwrap_err().code(), Some("E177"));
        assert_eq!(
            tags_to_entities(&["I-PER"]).unwrap_err().code(),
            Some("E067")
        );
        assert_eq!(
            tags_to_entities(&["L-PER"]).unwrap_err().code(),
            Some("E067")
        );
        assert_eq!(
            tags_to_entities(&["X-PER"]).unwrap_err().code(),
            Some("E068")
        );

        assert_eq!(remove_biluo_prefix("B-MULTI-PER"), "MULTI-PER");
        assert_eq!(remove_bilu_prefix("U-ORG"), "ORG");
        assert_eq!(split_biluo_label("L-GPE"), ("L", "GPE"));
        assert_eq!(split_bilu_label("B-MULTI-PER"), ("B", "MULTI-PER"));
    }

    #[test]
    fn offsets_to_biluo_and_back_with_misalignment_and_overlap() {
        let vocab = Arc::new(Vocab::new());
        let doc = Doc::from_words(
            vocab,
            &["I", "like", "New", "York", "."],
            Some(&[true, true, true, false, false]),
        )
        .unwrap();
        assert_eq!(doc.text(), "I like New York.");

        let tags = offsets_to_biluo_tags(&doc, &[(7, 15, "GPE")]).unwrap();
        assert_eq!(tags, vec!["O", "O", "B-GPE", "L-GPE", "O"]);

        let tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
        let offsets = biluo_tags_to_offsets(&doc, &tag_refs).unwrap();
        assert_eq!(offsets, vec![(7, 15, String::from("GPE"))]);

        // Misaligned entity produces "-" and emits W030 without erroring.
        let mis = offsets_to_biluo_tags(&doc, &[(8, 15, "GPE")]).unwrap();
        assert_eq!(mis, vec!["O", "O", "-", "-", "O"]);

        // Overlapping entities produce E103.
        let err = offsets_to_biluo_tags(&doc, &[(7, 15, "GPE"), (11, 15, "LOC")]).unwrap_err();
        assert_eq!(err.code(), Some("E103"));
    }
}
