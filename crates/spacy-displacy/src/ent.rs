//! Named entity HTML renderer (`EntRenderer`, `parse_ents`) (`DQ-217`).

use std::collections::BTreeMap;

use spacy_core::tokens::Doc;
use spacy_infra::error::Result;

use crate::diag::emit_warning;
use crate::escape::{escape_html, minify_html};
use crate::render::{
    DEFAULT_DIR, DEFAULT_ENTITY_COLOR, DEFAULT_LANG, ManualEntData, ManualEntSpan, RenderOptions,
    build_color_map, extract_doc_title, format_kb_url, get_doc_settings,
};
use crate::templates::{
    render_ent_mark, render_ents_wrapper, render_figure, render_kb_link, render_page, render_title,
};

// DD:DQ-217 — Implement &self Send + Sync EntRenderer with upstream DEFAULT_LABEL_COLORS, KB link sanitization, and full XSS escaping.

/// Parse a [`Doc`] into [`ManualEntData`] for entity visualization.
///
/// Emits `[W006]` when the document contains no named entities.
pub fn parse_ents(doc: &Doc, options: &RenderOptions) -> Result<ManualEntData> {
    let kb_tpl = options.kb_url_template.as_deref();
    let mut ents = Vec::new();
    for ent in doc.ents() {
        let label = ent.label_()?.to_string();
        let kb_id = if ent.kb_id() != 0 {
            ent.kb_id_()?.to_string()
        } else {
            String::new()
        };
        let kb_url = format_kb_url(kb_tpl, &kb_id);
        ents.push(ManualEntSpan {
            start: ent.start_char(),
            end: ent.end_char(),
            label,
            kb_id,
            kb_url,
        });
    }
    if ents.is_empty() {
        emit_warning(
            "W006",
            "No entities to visualize found in Doc object. Make sure the Doc was processed using a model that supports named entity recognition.",
        );
    }
    Ok(ManualEntData {
        text: doc.text().to_string(),
        ents,
        title: extract_doc_title(doc),
        settings: get_doc_settings(doc),
    })
}

/// Pure, thread-safe (`&self`, `Send + Sync`) named entity HTML renderer.
#[derive(Debug, Clone)]
pub struct EntRenderer {
    colors: BTreeMap<String, String>,
    default_color: String,
    ents: Option<Vec<String>>,
}

impl EntRenderer {
    /// Construct an [`EntRenderer`] from [`RenderOptions`].
    #[must_use]
    pub fn new(options: &RenderOptions) -> Self {
        let colors = build_color_map(&options.colors);
        let ents = options
            .ents
            .as_ref()
            .map(|list| list.iter().map(|s| s.to_ascii_uppercase()).collect());
        Self {
            colors,
            default_color: String::from(DEFAULT_ENTITY_COLOR),
            ents,
        }
    }

    /// Render one or more parsed entity documents into HTML markup.
    #[must_use]
    pub fn render(&self, parsed: &[ManualEntData], page: bool, minify: bool) -> String {
        let (lang, direction) = match parsed.first() {
            Some(first) => (
                first.settings.lang.as_str(),
                first.settings.direction.as_str(),
            ),
            None => (DEFAULT_LANG, DEFAULT_DIR),
        };
        let mut rendered = Vec::with_capacity(parsed.len());
        for p in parsed {
            rendered.push(self.render_ents(&p.text, &p.ents, p.title.as_deref(), direction));
        }
        let markup = if page {
            let docs: String = rendered.iter().map(|d| render_figure(d)).collect();
            render_page(&docs, lang, direction)
        } else {
            rendered.concat()
        };
        if minify {
            minify_html(&markup)
        } else {
            markup.trim().to_string()
        }
    }

    /// Render entities within a single document string.
    #[must_use]
    pub fn render_ents(
        &self,
        text: &str,
        spans: &[ManualEntSpan],
        title: Option<&str>,
        direction: &str,
    ) -> String {
        let rtl = direction.eq_ignore_ascii_case("rtl");
        let char_offsets = build_char_byte_offsets(text);
        let total_chars = char_offsets.len().saturating_sub(1);

        let mut markup = String::new();
        let mut offset: usize = 0;

        for span in spans {
            let start = span.start.min(total_chars);
            let end = span.end.min(total_chars);
            if end < start {
                continue;
            }
            if start > offset {
                let prefix = slice_by_chars(text, &char_offsets, offset, start);
                append_escaped_with_breaks(&mut markup, prefix);
            }
            let entity_raw = slice_by_chars(text, &char_offsets, start, end);
            let escaped_entity = escape_html(entity_raw);
            let label_upper = span.label.to_ascii_uppercase();
            let include = match &self.ents {
                None => true,
                Some(filter) => filter.iter().any(|allowed| allowed == &label_upper),
            };
            if include {
                let color = self
                    .colors
                    .get(&label_upper)
                    .map_or(self.default_color.as_str(), String::as_str);
                let kb_link = render_kb_link(&span.kb_id, &span.kb_url);
                markup.push_str(&render_ent_mark(
                    color,
                    &escaped_entity,
                    &span.label,
                    &kb_link,
                    rtl,
                ));
            } else {
                markup.push_str(&escaped_entity);
            }
            offset = end.max(offset);
        }

        if offset < total_chars {
            let tail = slice_by_chars(text, &char_offsets, offset, total_chars);
            append_escaped_with_breaks(&mut markup, tail);
        }

        let mut out = render_ents_wrapper(&markup, direction);
        if let Some(t) = title
            && !t.is_empty()
        {
            let mut prefixed = render_title(t);
            prefixed.push_str(&out);
            out = prefixed;
        }
        out
    }
}

fn build_char_byte_offsets(text: &str) -> Vec<usize> {
    let mut offsets: Vec<usize> = text.char_indices().map(|(byte_idx, _)| byte_idx).collect();
    offsets.push(text.len());
    offsets
}

fn slice_by_chars<'a>(text: &'a str, offsets: &[usize], start: usize, end: usize) -> &'a str {
    let b_start = offsets.get(start).copied().unwrap_or(text.len());
    let b_end = offsets.get(end).copied().unwrap_or(text.len());
    if b_start <= b_end && b_end <= text.len() {
        &text[b_start..b_end]
    } else {
        ""
    }
}

fn append_escaped_with_breaks(out: &mut String, segment: &str) {
    let mut parts = segment.split('\n').peekable();
    while let Some(fragment) = parts.next() {
        out.push_str(&escape_html(fragment));
        if parts.peek().is_some() {
            out.push_str("<br>");
        }
    }
}
