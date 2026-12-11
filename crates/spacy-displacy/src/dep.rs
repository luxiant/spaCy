//! Dependency parse SVG renderer (`DepRenderer`, `parse_deps`) (`DQ-217`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::parts_of_speech::Pos;
use spacy_core::tokens::{Doc, SpanRecord, TokenAttrValue};
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::hash::hash64;

use crate::diag::emit_warning;
use crate::escape::minify_html;
use crate::render::{
    DEFAULT_DIR, DEFAULT_LANG, ManualDepArc, ManualDepData, ManualDepWord, RenderOptions,
    extract_doc_title, get_doc_settings,
};
use crate::templates::{
    render_dep_arc, render_dep_svg, render_dep_word, render_dep_word_lemma, render_figure,
    render_page, render_title,
};

// DD:DQ-217 — Implement &self Send + Sync DepRenderer with upstream SVG geometry, compact polyline, collapse_punct, and self-contained collapse_phrases.

/// Default vertical word spacing in pixels (`DepRenderer`).
pub const DEFAULT_WORD_SPACING: f64 = 45.0;
/// Default arc stroke width in pixels (`DepRenderer`).
pub const DEFAULT_ARROW_STROKE: f64 = 2.0;
/// Default horizontal arrow spacing in standard mode (`DepRenderer`).
pub const DEFAULT_ARROW_SPACING: f64 = 20.0;
/// Default horizontal arrow spacing in compact mode (`DepRenderer`).
pub const DEFAULT_ARROW_SPACING_COMPACT: f64 = 12.0;
/// Default arrowhead width in standard mode (`DepRenderer`).
pub const DEFAULT_ARROW_WIDTH: f64 = 10.0;
/// Default arrowhead width in compact mode (`DepRenderer`).
pub const DEFAULT_ARROW_WIDTH_COMPACT: f64 = 6.0;
/// Default inter-word distance in standard mode (`DepRenderer`).
pub const DEFAULT_DISTANCE: f64 = 175.0;
/// Default inter-word distance in compact mode (`DepRenderer`).
pub const DEFAULT_DISTANCE_COMPACT: f64 = 150.0;
/// Default left X offset in pixels (`DepRenderer`).
pub const DEFAULT_OFFSET_X: f64 = 50.0;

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

/// Pure `spacy_core`-only noun chunk extractor matching `spacy/lang/en/syntax_iterators.py`,
/// allowing `collapse_phrases: true` without introducing a `spacy-rules` dependency (`DQ-216`).
fn extract_noun_chunks(doc: &Doc) -> Result<Vec<SpanRecord>> {
    if !doc.has_annotation(AttrId::Dep) {
        return Ok(Vec::new());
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

/// Clone a [`Doc`] (excluding `user_data` and `user_hooks`) so retokenization never mutates caller input.
fn clone_doc_for_dep(orig_doc: &Doc) -> Result<Doc> {
    let bytes = orig_doc.to_bytes(&["user_data", "user_hooks"])?;
    let mut doc = Doc::new(Arc::clone(orig_doc.vocab()));
    doc.from_bytes(&bytes, &["user_data", "user_hooks"])?;
    Ok(doc)
}

/// Parse a [`Doc`] into [`ManualDepData`] (`words`, `arcs`, `title`, `settings`).
///
/// Emits `[W005]` when `doc` lacks `DEP` annotations.
pub fn parse_deps(orig_doc: &Doc, options: &RenderOptions) -> Result<ManualDepData> {
    let mut working = clone_doc_for_dep(orig_doc)?;
    if !working.has_annotation(AttrId::Dep) {
        emit_warning(
            "W005",
            "Doc object not parsed. Make sure the Doc was processed with a model that supports dependency parsing.",
        );
    }

    if options.collapse_phrases && working.has_annotation(AttrId::Dep) {
        let chunks = extract_noun_chunks(&working)?;
        let mut merges: Vec<(usize, usize, BTreeMap<AttrId, TokenAttrValue>)> = Vec::new();
        for chunk in chunks {
            if chunk.end <= chunk.start + 1 {
                continue;
            }
            let span = working.slice(chunk.start, chunk.end)?;
            let root = span.root()?;
            let mut attrs = BTreeMap::new();
            attrs.insert(AttrId::Tag, TokenAttrValue::Text(root.tag_()?.to_string()));
            attrs.insert(
                AttrId::Lemma,
                TokenAttrValue::Text(root.lemma_()?.to_string()),
            );
            let ent_type = root.ent_type_()?.to_string();
            if !ent_type.is_empty() {
                attrs.insert(AttrId::EntType, TokenAttrValue::Text(ent_type));
            }
            merges.push((chunk.start, chunk.end, attrs));
        }
        if !merges.is_empty() {
            working.retokenize(|rt| {
                for (start, end, attrs) in merges {
                    rt.merge(start..end, attrs);
                }
                Ok(())
            })?;
        }
    }

    if options.collapse_punct && working.len() > 1 {
        let mut merges: Vec<(usize, usize, BTreeMap<AttrId, TokenAttrValue>)> = Vec::new();
        let len = working.len();
        for idx in 0..(len - 1) {
            let Some(word) = working.get(idx) else {
                continue;
            };
            let Some(next) = working.get(idx + 1) else {
                continue;
            };
            if word.is_punct() || !next.is_punct() {
                continue;
            }
            let mut end = idx + 1;
            while end < len {
                match working.get(end) {
                    Some(tok) if tok.is_punct() => end += 1,
                    _ => break,
                }
            }
            let mut attrs = BTreeMap::new();
            attrs.insert(AttrId::Tag, TokenAttrValue::Text(word.tag_()?.to_string()));
            attrs.insert(
                AttrId::Lemma,
                TokenAttrValue::Text(word.lemma_()?.to_string()),
            );
            let ent_type = word.ent_type_()?.to_string();
            if !ent_type.is_empty() {
                attrs.insert(AttrId::EntType, TokenAttrValue::Text(ent_type));
            }
            merges.push((idx, end, attrs));
        }
        if !merges.is_empty() {
            working.retokenize(|rt| {
                for (start, end, attrs) in merges {
                    rt.merge(start..end, attrs);
                }
                Ok(())
            })?;
        }
    }

    let mut words = Vec::with_capacity(working.len());
    for tok in working.iter() {
        let tag = if options.fine_grained {
            tok.tag_()?.to_string()
        } else {
            tok.pos_().to_string()
        };
        let lemma = if options.add_lemma {
            Some(tok.lemma_()?.to_string())
        } else {
            None
        };
        words.push(ManualDepWord {
            text: tok.text().to_string(),
            tag,
            lemma,
        });
    }

    let mut arcs = Vec::new();
    for tok in working.iter() {
        let idx = tok.i();
        let head_idx = tok.head().i();
        if idx < head_idx {
            arcs.push(ManualDepArc {
                start: idx as isize,
                end: head_idx as isize,
                label: tok.dep_()?.to_string(),
                dir: String::from("left"),
            });
        } else if idx > head_idx {
            arcs.push(ManualDepArc {
                start: head_idx as isize,
                end: idx as isize,
                label: tok.dep_()?.to_string(),
                dir: String::from("right"),
            });
        }
    }

    Ok(ManualDepData {
        words,
        arcs,
        title: extract_doc_title(orig_doc),
        settings: get_doc_settings(orig_doc),
    })
}

/// Pure, thread-safe (`&self`, `Send + Sync`) dependency parse SVG renderer.
#[derive(Debug, Clone)]
pub struct DepRenderer {
    compact: bool,
    word_spacing: f64,
    arrow_spacing: f64,
    arrow_width: f64,
    arrow_stroke: f64,
    distance: f64,
    offset_x: f64,
    color: String,
    bg: String,
    font: String,
}

impl DepRenderer {
    /// Construct a [`DepRenderer`] from [`RenderOptions`].
    #[must_use]
    pub fn new(options: &RenderOptions) -> Self {
        let compact = options.compact;
        Self {
            compact,
            word_spacing: options.word_spacing.unwrap_or(DEFAULT_WORD_SPACING),
            arrow_spacing: options.arrow_spacing.unwrap_or(if compact {
                DEFAULT_ARROW_SPACING_COMPACT
            } else {
                DEFAULT_ARROW_SPACING
            }),
            arrow_width: options.arrow_width.unwrap_or(if compact {
                DEFAULT_ARROW_WIDTH_COMPACT
            } else {
                DEFAULT_ARROW_WIDTH
            }),
            arrow_stroke: options.arrow_stroke.unwrap_or(DEFAULT_ARROW_STROKE),
            distance: options.distance.unwrap_or(if compact {
                DEFAULT_DISTANCE_COMPACT
            } else {
                DEFAULT_DISTANCE
            }),
            offset_x: options.offset_x.unwrap_or(DEFAULT_OFFSET_X),
            color: options.color.clone(),
            bg: options.bg.clone(),
            font: options.font.clone(),
        }
    }

    /// Render one or more parsed dependency trees into SVG/HTML markup.
    pub fn render(&self, parsed: &[ManualDepData], page: bool, minify: bool) -> Result<String> {
        let (lang, direction) = match parsed.first() {
            Some(first) => (
                first.settings.lang.as_str(),
                first.settings.direction.as_str(),
            ),
            None => (DEFAULT_LANG, DEFAULT_DIR),
        };
        let id_prefix = deterministic_id_prefix(parsed);
        let mut rendered = Vec::with_capacity(parsed.len());
        for (i, p) in parsed.iter().enumerate() {
            let render_id = format!("{id_prefix}-{i}");
            let mut svg = self.render_svg(&render_id, &p.words, &p.arcs, lang, direction)?;
            if let Some(title) = &p.title
                && !title.is_empty()
            {
                let mut prefixed = render_title(title);
                prefixed.push_str(&svg);
                svg = prefixed;
            }
            rendered.push(svg);
        }

        let markup = if page {
            let content: String = rendered.iter().map(|s| render_figure(s)).collect();
            render_page(&content, lang, direction)
        } else {
            rendered.concat()
        };
        if minify {
            Ok(minify_html(&markup))
        } else {
            Ok(markup.trim().to_string())
        }
    }

    /// Render a single dependency parse tree as an `<svg>` element.
    ///
    /// Returns `E157` if any arc has a negative `start` or `end` index.
    pub fn render_svg(
        &self,
        render_id: &str,
        words: &[ManualDepWord],
        arcs: &[ManualDepArc],
        lang: &str,
        direction: &str,
    ) -> Result<String> {
        let levels = self.get_levels(arcs)?;
        let highest_level = levels.values().copied().max().unwrap_or(0);
        let offset_y = self.distance / 2.0 * (highest_level as f64) + self.arrow_stroke;
        let width = self.offset_x + (words.len() as f64) * self.distance;
        let height = offset_y + 3.0 * self.word_spacing;
        let rtl = direction.eq_ignore_ascii_case("rtl");

        let mut content = String::new();
        for (i, word) in words.iter().enumerate() {
            let y = offset_y + self.word_spacing;
            let mut x = self.offset_x + (i as f64) * self.distance;
            if rtl {
                x = width - x;
            }
            if let Some(lemma) = &word.lemma {
                content.push_str(&render_dep_word_lemma(&word.text, lemma, &word.tag, x, y));
            } else {
                content.push_str(&render_dep_word(&word.text, &word.tag, x, y));
            }
        }

        for (i, arc) in arcs.iter().enumerate() {
            if arc.start < 0 || arc.end < 0 {
                return Err(SpacyError::domain(
                    "E157",
                    format!(
                        "Can't render negative values for dependency arc start or end. start: {}, end: {}, label: {}, direction: {}",
                        arc.start, arc.end, arc.label, arc.dir
                    ),
                ));
            }
            let start = arc.start as usize;
            let end = arc.end as usize;
            let level = levels
                .get(&(start, end, arc.label.clone()))
                .copied()
                .unwrap_or(1);

            let mut x_start = self.offset_x + (start as f64) * self.distance + self.arrow_spacing;
            if rtl {
                x_start = width - x_start;
            }
            let y = offset_y;
            let mut x_end = self.offset_x
                + ((end as f64) - (start as f64)) * self.distance
                + (start as f64) * self.distance
                - self.arrow_spacing * ((highest_level.saturating_sub(level)) as f64) / 4.0;
            if rtl {
                x_end = width - x_end;
            }
            let mut y_curve = if self.compact {
                offset_y - (level as f64) * self.distance / 6.0
            } else {
                offset_y - (level as f64) * self.distance / 2.0
            };
            if y_curve == 0.0 && highest_level > 5 {
                y_curve = -self.distance;
            }

            let arrowhead = self.get_arrowhead(&arc.dir, x_start, y, x_end);
            let arc_path = self.get_arc(x_start, y, y_curve, x_end);
            let label_side = if rtl { "right" } else { "left" };
            content.push_str(&render_dep_arc(
                render_id,
                i,
                self.arrow_stroke,
                &arc_path,
                label_side,
                &arc.label,
                &arrowhead,
            ));
        }

        Ok(render_dep_svg(
            render_id,
            width,
            height,
            &self.color,
            &self.bg,
            &self.font,
            &content,
            direction,
            lang,
        ))
    }

    /// Compute the SVG `d` path for a single dependency arc (Cubic Bézier or compact polyline).
    #[must_use]
    pub fn get_arc(&self, x_start: f64, y: f64, y_curve: f64, x_end: f64) -> String {
        if self.compact {
            format!("M{x_start},{y} {x_start},{y_curve} {x_end},{y_curve} {x_end},{y}")
        } else {
            format!("M{x_start},{y} C{x_start},{y_curve} {x_end},{y_curve} {x_end},{y}")
        }
    }

    /// Compute the SVG `d` path for a single dependency arrowhead (`"left"` or `"right"`).
    #[must_use]
    pub fn get_arrowhead(&self, direction: &str, x: f64, y: f64, end: f64) -> String {
        let (p1, p2, p3) = if direction == "left" {
            (x, x - self.arrow_width + 2.0, x + self.arrow_width - 2.0)
        } else {
            (
                end,
                end + self.arrow_width - 2.0,
                end - self.arrow_width + 2.0,
            )
        };
        let y_tip = y + 2.0;
        let y_base = y - self.arrow_width;
        format!("M{p1},{y_tip} L{p2},{y_base} {p3},{y_base}")
    }

    /// Compute arc stacking levels keyed by `(start, end, label)` matching upstream `get_levels`.
    pub fn get_levels(
        &self,
        arcs: &[ManualDepArc],
    ) -> Result<BTreeMap<(usize, usize, String), usize>> {
        let mut unique: BTreeSet<(usize, usize, String, String)> = BTreeSet::new();
        let mut max_end: usize = 0;
        for arc in arcs {
            if arc.start < 0 || arc.end < 0 {
                return Err(SpacyError::domain(
                    "E157",
                    format!(
                        "Can't render negative values for dependency arc start or end. start: {}, end: {}, label: {}, direction: {}",
                        arc.start, arc.end, arc.label, arc.dir
                    ),
                ));
            }
            let s = arc.start as usize;
            let e = arc.end as usize;
            if e > max_end {
                max_end = e;
            }
            unique.insert((s, e, arc.label.clone(), arc.dir.clone()));
        }

        let mut sorted: Vec<(usize, usize, String, String)> = unique.into_iter().collect();
        sorted.sort_by(|a, b| {
            let span_a = a.1.saturating_sub(a.0);
            let span_b = b.1.saturating_sub(b.0);
            span_a
                .cmp(&span_b)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        let mut max_level = vec![0usize; max_end];
        let mut levels = BTreeMap::new();
        for (start, end, label, _dir) in sorted {
            let slice_max = if start < end && end <= max_level.len() {
                max_level[start..end].iter().copied().max().unwrap_or(0)
            } else {
                0
            };
            let level = slice_max + 1;
            if start < end && end <= max_level.len() {
                for slot in &mut max_level[start..end] {
                    *slot = level;
                }
            }
            levels.insert((start, end, label), level);
        }
        Ok(levels)
    }
}

/// Produce a deterministic hexadecimal SVG ID prefix from parsed documents (no randomness or OS entropy).
fn deterministic_id_prefix(parsed: &[ManualDepData]) -> String {
    let mut bytes = Vec::new();
    for doc in parsed {
        bytes.extend_from_slice(doc.settings.lang.as_bytes());
        bytes.push(0x1e);
        for w in &doc.words {
            bytes.extend_from_slice(w.text.as_bytes());
            bytes.push(0x1f);
            bytes.extend_from_slice(w.tag.as_bytes());
            bytes.push(0x1f);
        }
        for a in &doc.arcs {
            bytes.extend_from_slice(&a.start.to_le_bytes());
            bytes.extend_from_slice(&a.end.to_le_bytes());
            bytes.extend_from_slice(a.label.as_bytes());
            bytes.push(0x1f);
        }
    }
    let h = hash64(&bytes, 0);
    format!("dep{h:016x}")
}
