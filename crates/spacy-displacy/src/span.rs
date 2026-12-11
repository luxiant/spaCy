//! Overlapping token-span HTML renderer (`SpanRenderer`, `parse_spans`) (`DQ-217`).

use std::collections::BTreeMap;

use spacy_core::tokens::Doc;
use spacy_infra::error::Result;

use crate::diag::emit_warning;
use crate::escape::{escape_html, minify_html};
use crate::render::{
    DEFAULT_DIR, DEFAULT_ENTITY_COLOR, DEFAULT_LANG, ManualSpanData, ManualSpanItem, RenderOptions,
    build_color_map, extract_doc_title, format_kb_url, get_doc_settings,
};
use crate::templates::{
    render_figure, render_kb_link, render_page, render_span_slice, render_span_start,
    render_span_token, render_spans_wrapper, render_title,
};

// DD:DQ-217 — Implement &self Send + Sync SpanRenderer with deterministic overlapping slot stacking and full XSS escaping.

/// Parse a [`Doc`] into [`ManualSpanData`] using `options.spans_key` (default `"sc"`).
///
/// Emits `[W117]` when no spans are present under `options.spans_key`.
pub fn parse_spans(doc: &Doc, options: &RenderOptions) -> Result<ManualSpanData> {
    let spans_key = options.spans_key.as_str();
    let kb_tpl = options.kb_url_template.as_deref();
    let mut spans = Vec::new();

    if let Some(group_spans) = doc.spans_for(spans_key)? {
        for sp in group_spans {
            let label = sp.label_()?.to_string();
            let kb_id = if sp.kb_id() != 0 {
                sp.kb_id_()?.to_string()
            } else {
                String::new()
            };
            let kb_url = format_kb_url(kb_tpl, &kb_id);
            spans.push(ManualSpanItem {
                start_token: sp.start(),
                end_token: sp.end(),
                label,
                kb_id,
                kb_url,
            });
        }
    }

    let tokens: Vec<String> = doc.iter().map(|t| t.text().to_string()).collect();

    if spans.is_empty() {
        let keys: Vec<String> = doc.spans().keys().cloned().collect();
        emit_warning(
            "W117",
            &format!(
                "No spans to visualize found in Doc object with spans_key: '{spans_key}'. Available keys: {keys:?}"
            ),
        );
    }

    Ok(ManualSpanData {
        text: doc.text().to_string(),
        tokens,
        spans,
        title: extract_doc_title(doc),
        settings: get_doc_settings(doc),
    })
}

/// Pure, thread-safe (`&self`, `Send + Sync`) overlapping token-span HTML renderer.
#[derive(Debug, Clone)]
pub struct SpanRenderer {
    colors: BTreeMap<String, String>,
    default_color: String,
    top_offset: usize,
    span_label_offset: usize,
    offset_step: usize,
}

#[derive(Debug, Clone)]
struct TokenSpanEntry<'a> {
    label: &'a str,
    is_start: bool,
    render_slot: usize,
    kb_link: String,
}

impl SpanRenderer {
    /// Construct a [`SpanRenderer`] from [`RenderOptions`].
    #[must_use]
    pub fn new(options: &RenderOptions) -> Self {
        Self {
            colors: build_color_map(&options.colors),
            default_color: String::from(DEFAULT_ENTITY_COLOR),
            top_offset: options.top_offset,
            span_label_offset: options.span_label_offset,
            offset_step: options.top_offset_step,
        }
    }

    /// Render one or more parsed span documents into HTML markup.
    #[must_use]
    pub fn render(&self, parsed: &[ManualSpanData], page: bool, minify: bool) -> String {
        let (lang, direction) = match parsed.first() {
            Some(first) => (
                first.settings.lang.as_str(),
                first.settings.direction.as_str(),
            ),
            None => (DEFAULT_LANG, DEFAULT_DIR),
        };
        let mut rendered = Vec::with_capacity(parsed.len());
        for p in parsed {
            rendered.push(self.render_spans(&p.tokens, &p.spans, p.title.as_deref(), direction));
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

    /// Render overlapping spans over a single document's token sequence.
    #[must_use]
    pub fn render_spans(
        &self,
        tokens: &[String],
        spans: &[ManualSpanItem],
        title: Option<&str>,
        direction: &str,
    ) -> String {
        let rtl = direction.eq_ignore_ascii_case("rtl");

        // Sort deterministically: start_token asc, length desc (longer spans on top), label asc.
        let mut sorted: Vec<&ManualSpanItem> = spans.iter().collect();
        sorted.sort_by(|a, b| {
            let len_a = a.end_token.saturating_sub(a.start_token);
            let len_b = b.end_token.saturating_sub(b.start_token);
            a.start_token
                .cmp(&b.start_token)
                .then_with(|| len_b.cmp(&len_a))
                .then_with(|| a.label.cmp(&b.label))
        });

        let mut render_slots = vec![0usize; sorted.len()];
        let mut markup = String::new();

        for (idx, token) in tokens.iter().enumerate() {
            let mut last_slot: usize = 0;
            let mut entries: Vec<TokenSpanEntry<'_>> = Vec::new();

            for (s_idx, span) in sorted.iter().enumerate() {
                if span.start_token <= idx && idx < span.end_token {
                    let is_start = idx == span.start_token;
                    if is_start {
                        render_slots[s_idx] = last_slot + 1;
                    }
                    let slot = render_slots[s_idx];
                    last_slot = slot;
                    let kb_link = render_kb_link(&span.kb_id, &span.kb_url);
                    entries.push(TokenSpanEntry {
                        label: &span.label,
                        is_start,
                        render_slot: slot,
                        kb_link,
                    });
                } else {
                    render_slots[s_idx] = 0;
                }
            }

            entries.sort_by_key(|e| e.render_slot);
            let is_whitespace = token.trim().is_empty();
            if !entries.is_empty() && !is_whitespace {
                let mut slices = String::new();
                let mut starts = String::new();
                for entry in &entries {
                    let upper = entry.label.to_ascii_uppercase();
                    let color = self
                        .colors
                        .get(&upper)
                        .map_or(self.default_color.as_str(), String::as_str);
                    let top = self.top_offset.saturating_add(
                        self.offset_step
                            .saturating_mul(entry.render_slot.saturating_sub(1)),
                    );
                    slices.push_str(&render_span_slice(color, top));
                    if entry.is_start {
                        starts.push_str(&render_span_start(
                            color,
                            top,
                            entry.label,
                            &entry.kb_link,
                        ));
                    }
                }
                let total_height = self
                    .top_offset
                    .saturating_add(self.span_label_offset)
                    .saturating_add(
                        self.offset_step
                            .saturating_mul(entries.len().saturating_sub(1)),
                    );
                markup.push_str(&render_span_token(
                    &escape_html(token),
                    &slices,
                    &starts,
                    total_height,
                    rtl,
                ));
            } else {
                let mut with_space = String::with_capacity(token.len() + 1);
                with_space.push_str(token);
                with_space.push(' ');
                markup.push_str(&escape_html(&with_space));
            }
        }

        let mut out = render_spans_wrapper(&markup, direction);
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
