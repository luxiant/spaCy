//! Offline rule pipeline, pattern matching, custom extensions, and `DocBin` round-trip example.
//!
//! Run with: `cargo run --example basic_pipeline`

#![deny(unsafe_code)]

// DD:DQ-367 — Provide standalone offline basic_pipeline example using only the root spacy facade.

use std::collections::BTreeMap;
use std::sync::Arc;

use spacy::{
    AddPipeOptions, AttrId, AttributeRuler, Doc, DocBin, EntityRuler, EntityRulerPattern, ExtValue,
    ExtensionSpec, Matcher, PhraseMatcher, Pos, Result, SpacyError, SpanGroup, SpanRecord,
    TokenAttrValue, TokenPattern, blank, tokens::DEFAULT_DOCBIN_ATTRS,
};

fn main() -> Result<()> {
    let mut nlp = blank("en")?;
    nlp.add_pipe("sentencizer", AddPipeOptions::default())?;
    nlp.add_pipe("entity_ruler", AddPipeOptions::default())?;
    nlp.add_pipe("attribute_ruler", AddPipeOptions::default())?;

    let ent_ruler = nlp
        .get_pipe_mut("entity_ruler")?
        .as_any_mut()
        .downcast_mut::<EntityRuler>()
        .ok_or_else(|| SpacyError::Internal(String::from("expected EntityRuler component")))?;
    ent_ruler.add_patterns(vec![
        EntityRulerPattern::phrase("ORG", "Apple Inc.").with_id("Q312"),
        EntityRulerPattern::phrase("GPE", "New York").with_id("Q60"),
    ])?;

    let mut verb_attrs = BTreeMap::new();
    verb_attrs.insert(AttrId::Pos, TokenAttrValue::Pos(Pos::Verb));
    let attr_ruler = nlp
        .get_pipe_mut("attribute_ruler")?
        .as_any_mut()
        .downcast_mut::<AttributeRuler>()
        .ok_or_else(|| SpacyError::Internal(String::from("expected AttributeRuler component")))?;
    attr_ruler.add(
        vec![vec![TokenPattern::new().with_lower("opened")]],
        verb_attrs,
        0,
    )?;

    Doc::set_extension(
        nlp.vocab(),
        "source",
        ExtensionSpec::default_value(ExtValue::String(String::from("unknown"))),
        false,
    )?;

    let mut doc = nlp.call("Apple Inc. opened an office in New York. Rust runs safely.")?;
    doc.ext_mut()
        .set("source", ExtValue::String(String::from("offline-example")))?;

    let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
    matcher.add("LANG", vec![vec![TokenPattern::new().with_orth("Rust")]])?;
    let token_hits = matcher.call(&doc)?;
    assert_eq!(token_hits.len(), 1);

    let phrase = nlp.make_doc("New York")?;
    let mut phrase_matcher = PhraseMatcher::new(Arc::clone(nlp.vocab()));
    phrase_matcher.add("CITY", &[&phrase])?;
    let phrase_hits = phrase_matcher.call(&doc)?;
    assert_eq!(phrase_hits.len(), 1);

    let loc_id = nlp.vocab().strings().add("LOC")?;
    let span_group = SpanGroup::with_spans(
        "cities",
        vec![SpanRecord::with_label(
            phrase_hits[0].start,
            phrase_hits[0].end,
            loc_id,
        )],
    );
    doc.set_span_group("cities", span_group)?;

    assert_eq!(doc.sents()?.len(), 2);
    assert_eq!(doc.ents().len(), 2);
    assert_eq!(doc.get(2).map(|t| t.pos()), Some(Pos::Verb));

    let mut bin = DocBin::with_options(&DEFAULT_DOCBIN_ATTRS, true)?;
    bin.add(&doc)?;
    let bytes = bin.to_bytes()?;

    let restored = DocBin::from_bytes(&bytes)?.get_docs(Arc::clone(nlp.vocab()))?;
    assert_eq!(restored.len(), 1);
    assert_eq!(restored[0].text(), doc.text());
    assert_eq!(restored[0].ents().len(), 2);
    assert_eq!(
        restored[0].ext().get("source")?,
        ExtValue::String(String::from("offline-example"))
    );

    println!(
        "basic_pipeline ok: {} tokens, {} sents, {} ents, {} DocBin bytes",
        restored[0].len(),
        restored[0].sents()?.len(),
        restored[0].ents().len(),
        bytes.len()
    );
    Ok(())
}
