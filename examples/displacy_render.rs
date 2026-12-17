//! Offline displaCy SVG and HTML rendering example for dependencies, entities, and spans.
//!
//! Run with: `cargo run --example displacy_render`

#![deny(unsafe_code)]

// DD:DQ-367 — Provide standalone offline displacy_render example using only the root spacy facade.

use spacy::displacy::{DisplacyStyle, RenderOptions, render_doc};
use spacy::{Pos, Result, SetEntsDefault, SpacyError, SpanGroup, SpanRecord, blank};

fn main() -> Result<()> {
    let nlp = blank("en")?;
    let mut doc = nlp.call("Apple acquired a startup in Paris.")?;

    // Annotate POS tags and dependency arcs.
    let tags_and_deps = [
        (Pos::Propn, "nsubj", 1_usize),
        (Pos::Verb, "ROOT", 1),
        (Pos::Det, "det", 3),
        (Pos::Noun, "dobj", 1),
        (Pos::Adp, "prep", 1),
        (Pos::Propn, "pobj", 4),
        (Pos::Punct, "punct", 1),
    ];
    for (idx, &(pos, dep, head)) in tags_and_deps.iter().enumerate() {
        let mut tok = doc
            .token_mut(idx)
            .ok_or_else(|| SpacyError::InvalidInput(format!("missing token {idx}")))?;
        tok.set_pos(pos);
        tok.set_dep_str(dep)?;
        doc.set_head(idx, head)?;
    }

    // Annotate named entities and overlapping span groups.
    let org = nlp.vocab().strings().add("ORG")?;
    let gpe = nlp.vocab().strings().add("GPE")?;
    let deal = nlp.vocab().strings().add("DEAL")?;
    doc.set_ents(
        &[
            SpanRecord::with_label(0, 1, org),
            SpanRecord::with_label(5, 6, gpe),
        ],
        SetEntsDefault::Outside,
    )?;
    doc.set_span_group(
        "sc",
        SpanGroup::with_spans(
            "sc",
            vec![
                SpanRecord::with_label(0, 4, deal),
                SpanRecord::with_label(4, 6, gpe),
            ],
        ),
    )?;

    let dep_svg = render_doc(&doc, DisplacyStyle::Dep, &RenderOptions::default())?;
    let ent_html = render_doc(&doc, DisplacyStyle::Ent, &RenderOptions::default())?;
    let span_html = render_doc(&doc, DisplacyStyle::Span, &RenderOptions::default())?;

    assert!(dep_svg.contains("<svg") && dep_svg.contains("nsubj"));
    assert!(ent_html.contains("ORG") && ent_html.contains("GPE"));
    assert!(span_html.contains("DEAL"));

    println!(
        "displacy_render ok: dep={} bytes, ent={} bytes, span={} bytes",
        dep_svg.len(),
        ent_html.len(),
        span_html.len()
    );
    Ok(())
}
