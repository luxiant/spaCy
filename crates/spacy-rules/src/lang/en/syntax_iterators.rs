//! Pure English syntax iterators (`noun_chunks`) matching `spacy/lang/en/syntax_iterators.py`.

use spacy_core::attrs::AttrId;
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::{Doc, SpanRecord};
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};

// DD:DQ-108 — Provide pure English noun_chunks iterator returning E029 when DEP annotations are absent.

const NP_DEP_LABELS: &[&str] = &[
    "oprd",
    "nsubj",
    "dobj",
    "nsubjpass",
    "pcomp",
    "pobj",
    "dative",
    "appos",
    "attr",
    "ROOT",
];

/// Detect English base noun phrases from a dependency-parsed [`Doc`].
///
/// Mirrors `spacy.lang.en.syntax_iterators.noun_chunks` and returns
/// [`SpacyError::Domain`] (`E029`) when the document lacks `DEP` annotations.
pub fn noun_chunks(doc: &Doc) -> Result<Vec<SpanRecord>> {
    if !doc.has_annotation(AttrId::Dep) {
        return Err(SpacyError::domain(
            "E029",
            "`noun_chunks` requires the dependency parse, which requires dependency annotations on the Doc.",
        ));
    }

    let strings = doc.vocab().strings();
    let mut np_deps: Vec<HashId> = Vec::with_capacity(NP_DEP_LABELS.len());
    for label in NP_DEP_LABELS {
        np_deps.push(strings.add(label)?);
    }
    let conj = strings.add("conj")?;
    let np_label = strings.add("NP")?;

    let mut chunks = Vec::new();
    let mut prev_end: Option<usize> = None;

    for word in doc.iter() {
        if !matches!(word.pos(), Pos::Noun | Pos::Propn | Pos::Pron) {
            continue;
        }
        let left_idx = word.left_edge().i();
        if let Some(prev) = prev_end
            && left_idx <= prev
        {
            continue;
        }
        if np_deps.contains(&word.dep()) {
            prev_end = Some(word.i());
            chunks.push(SpanRecord::with_label(left_idx, word.i() + 1, np_label));
        } else if word.dep() == conj {
            let mut head = word.head();
            while head.dep() == conj && head.head().i() < head.i() {
                head = head.head();
            }
            if np_deps.contains(&head.dep()) {
                prev_end = Some(word.i());
                chunks.push(SpanRecord::with_label(left_idx, word.i() + 1, np_label));
            }
        }
    }

    Ok(chunks)
}
