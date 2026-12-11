//! HTML and SVG templates matching upstream `spacy/displacy/templates.py` (`DQ-216`, `DQ-217`).

// DD:DQ-217 — Match upstream displaCy SVG/HTML templates with strict XSS-escaped interpolation.

use crate::escape::{escape_html, sanitize_kb_url};

/// Render the outer `<svg>` wrapper for dependency parse visualizations.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn render_dep_svg(
    id: &str,
    width: f64,
    height: f64,
    color: &str,
    bg: &str,
    font: &str,
    content: &str,
    dir: &str,
    lang: &str,
) -> String {
    let lang = escape_html(lang);
    let id = escape_html(id);
    let color = escape_html(color);
    let bg = escape_html(bg);
    let font = escape_html(font);
    let dir = escape_html(dir);
    format!(
        "\n<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" xml:lang=\"{lang}\" id=\"{id}\" class=\"displacy\" width=\"{width}\" height=\"{height}\" direction=\"{dir}\" style=\"max-width: none; height: {height}px; color: {color}; background: {bg}; font-family: {font}; direction: {dir}\">{content}</svg>\n"
    )
}

/// Render a single token without lemma in dependency SVG.
#[must_use]
pub(crate) fn render_dep_word(text: &str, tag: &str, x: f64, y: f64) -> String {
    let text = escape_html(text);
    let tag = escape_html(tag);
    format!(
        "\n<text class=\"displacy-token\" fill=\"currentColor\" text-anchor=\"middle\" y=\"{y}\">\n    <tspan class=\"displacy-word\" fill=\"currentColor\" x=\"{x}\">{text}</tspan>\n    <tspan class=\"displacy-tag\" dy=\"2em\" fill=\"currentColor\" x=\"{x}\">{tag}</tspan>\n</text>\n"
    )
}

/// Render a single token with lemma in dependency SVG.
#[must_use]
pub(crate) fn render_dep_word_lemma(text: &str, lemma: &str, tag: &str, x: f64, y: f64) -> String {
    let text = escape_html(text);
    let lemma = escape_html(lemma);
    let tag = escape_html(tag);
    format!(
        "\n<text class=\"displacy-token\" fill=\"currentColor\" text-anchor=\"middle\" y=\"{y}\">\n    <tspan class=\"displacy-word\" fill=\"currentColor\" x=\"{x}\">{text}</tspan>\n    <tspan class=\"displacy-lemma\" dy=\"2em\" fill=\"currentColor\" x=\"{x}\">{lemma}</tspan>\n    <tspan class=\"displacy-tag\" dy=\"2em\" fill=\"currentColor\" x=\"{x}\">{tag}</tspan>\n</text>\n"
    )
}

/// Render a single dependency arc + label + arrowhead group.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(crate) fn render_dep_arc(
    id: &str,
    i: usize,
    stroke: f64,
    arc: &str,
    label_side: &str,
    label: &str,
    head: &str,
) -> String {
    let id = escape_html(id);
    let arc = escape_html(arc);
    let label_side = escape_html(label_side);
    let label = escape_html(label);
    let head = escape_html(head);
    format!(
        "\n<g class=\"displacy-arrow\">\n    <path class=\"displacy-arc\" id=\"arrow-{id}-{i}\" stroke-width=\"{stroke}px\" d=\"{arc}\" fill=\"none\" stroke=\"currentColor\"/>\n    <text dy=\"1.25em\" style=\"font-size: 0.8em; letter-spacing: 1px\">\n        <textPath xlink:href=\"#arrow-{id}-{i}\" class=\"displacy-label\" startOffset=\"50%\" side=\"{label_side}\" fill=\"currentColor\" text-anchor=\"middle\">{label}</textPath>\n    </text>\n    <path class=\"displacy-arrowhead\" d=\"{head}\" fill=\"currentColor\"/>\n</g>\n"
    )
}

/// Wrap rendered markup in a `<figure>` tag for multi-doc full-page rendering.
#[must_use]
pub(crate) fn render_figure(content: &str) -> String {
    format!("\n<figure style=\"margin-bottom: 6rem\">{content}</figure>\n")
}

/// Render a document title heading (`<h2>`).
#[must_use]
pub(crate) fn render_title(title: &str) -> String {
    let title = escape_html(title);
    format!("\n<h2 style=\"margin: 0\">{title}</h2>\n")
}

/// Render the outer entities container `<div>`.
#[must_use]
pub(crate) fn render_ents_wrapper(content: &str, dir: &str) -> String {
    let dir = escape_html(dir);
    format!(
        "\n<div class=\"entities\" style=\"line-height: 2.5; direction: {dir}\">{content}</div>\n"
    )
}

/// Render a single `<mark class="entity">` element (LTR or RTL).
#[must_use]
pub(crate) fn render_ent_mark(
    bg: &str,
    escaped_text: &str,
    label: &str,
    kb_link_html: &str,
    rtl: bool,
) -> String {
    let bg = escape_html(bg);
    let label = escape_html(label);
    if rtl {
        format!(
            "\n<mark class=\"entity\" style=\"background: {bg}; padding: 0.45em 0.6em; margin: 0 0.25em; line-height: 1; border-radius: 0.35em\">\n    {escaped_text}\n    <span style=\"font-size: 0.8em; font-weight: bold; line-height: 1; border-radius: 0.35em; vertical-align: middle; margin-right: 0.5rem\">{label}{kb_link_html}</span>\n</mark>\n"
        )
    } else {
        format!(
            "\n<mark class=\"entity\" style=\"background: {bg}; padding: 0.45em 0.6em; margin: 0 0.25em; line-height: 1; border-radius: 0.35em;\">\n    {escaped_text}\n    <span style=\"font-size: 0.8em; font-weight: bold; line-height: 1; border-radius: 0.35em; vertical-align: middle; margin-left: 0.5rem\">{label}{kb_link_html}</span>\n</mark>\n"
        )
    }
}

/// Render the outer spans container `<div>`.
#[must_use]
pub(crate) fn render_spans_wrapper(content: &str, dir: &str) -> String {
    let dir = escape_html(dir);
    format!("\n<div class=\"spans\" style=\"line-height: 2.5; direction: {dir}\">{content}</div>\n")
}

/// Render a token wrapper containing span slices and span start labels.
#[must_use]
pub(crate) fn render_span_token(
    escaped_text: &str,
    span_slices: &str,
    span_starts: &str,
    total_height: usize,
    rtl: bool,
) -> String {
    if rtl {
        format!(
            "\n<span style=\"font-weight: bold; display: inline-block; position: relative;\">\n    {escaped_text}\n    {span_slices}\n    {span_starts}\n</span>\n"
        )
    } else {
        format!(
            "\n<span style=\"font-weight: bold; display: inline-block; position: relative; height: {total_height}px;\">\n    {escaped_text}\n    {span_slices}\n    {span_starts}\n</span>\n"
        )
    }
}

/// Render a horizontal underline bar for a span slice.
#[must_use]
pub(crate) fn render_span_slice(bg: &str, top_offset: usize) -> String {
    let bg = escape_html(bg);
    format!(
        "\n<span style=\"background: {bg}; top: {top_offset}px; height: 4px; left: -1px; width: calc(100% + 2px); position: absolute;\">\n</span>\n"
    )
}

/// Render the starting badge for a span.
#[must_use]
pub(crate) fn render_span_start(
    bg: &str,
    top_offset: usize,
    label: &str,
    kb_link_html: &str,
) -> String {
    let bg = escape_html(bg);
    let label = escape_html(label);
    format!(
        "\n<span style=\"background: {bg}; top: {top_offset}px; height: 4px; border-top-left-radius: 3px; border-bottom-left-radius: 3px; left: -1px; width: calc(100% + 2px); position: absolute;\">\n    <span style=\"background: {bg}; z-index: 10; color: #000; top: -0.5em; padding: 2px 3px; position: absolute; font-size: 0.6em; font-weight: bold; line-height: 1; border-radius: 3px\">\n        {label}{kb_link_html}\n    </span>\n</span>\n"
    )
}

/// Render a sanitized KB link anchor (`TPL_KB_LINK`, preserving the leading space).
#[must_use]
pub(crate) fn render_kb_link(kb_id: &str, kb_url: &str) -> String {
    if kb_id.is_empty() {
        return String::new();
    }
    let safe_url = sanitize_kb_url(kb_url);
    let safe_id = escape_html(kb_id);
    format!(
        "\n <a style=\"text-decoration: none; color: inherit; font-weight: normal\" href=\"{safe_url}\">{safe_id}</a>\n"
    )
}

/// Wrap rendered figure HTML in a complete standalone HTML5 document (`TPL_PAGE`).
#[must_use]
pub(crate) fn render_page(content: &str, lang: &str, dir: &str) -> String {
    let lang = escape_html(lang);
    let dir = escape_html(dir);
    format!(
        "\n<!DOCTYPE html>\n<html lang=\"{lang}\">\n    <head>\n        <title>displaCy</title>\n    </head>\n\n    <body style=\"font-size: 16px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif, 'Apple Color Emoji', 'Segoe UI Emoji', 'Segoe UI Symbol'; padding: 4rem 2rem; direction: {dir}\">{content}</body>\n</html>\n"
    )
}
