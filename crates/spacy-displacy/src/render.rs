//! Public displaCy rendering entry points, styles, options, and strongly typed manual data.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::{Doc, ExtValue, Span, UserDataKey};
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::json_loads;

use crate::dep::{DepRenderer, parse_deps};
use crate::ent::{EntRenderer, parse_ents};
use crate::span::{SpanRenderer, parse_spans};

// DD:DQ-217 — Provide DisplacyStyle, strongly typed RenderOptions/ManualRenderData, and pure render_* entry points.
// DD:DQ-3 — Avoid exposing external serde_json::Value in public rendering APIs.

/// Default language code when a document does not specify one.
pub const DEFAULT_LANG: &str = "en";
/// Default writing direction when a document does not specify one.
pub const DEFAULT_DIR: &str = "ltr";
/// Default fallback entity/span highlight color (`#ddd`).
pub const DEFAULT_ENTITY_COLOR: &str = "#ddd";
/// Upstream spaCy `DEFAULT_LABEL_COLORS` palette (18 built-in entity types).
pub const DEFAULT_LABEL_COLORS: &[(&str, &str)] = &[
    ("ORG", "#7aecec"),
    ("PRODUCT", "#bfeeb7"),
    ("GPE", "#feca74"),
    ("LOC", "#ff9561"),
    ("PERSON", "#aa9cfc"),
    ("NORP", "#c887fb"),
    ("FAC", "#9cc9cc"),
    ("EVENT", "#ffeb80"),
    ("LAW", "#ff8197"),
    ("LANGUAGE", "#ff8197"),
    ("WORK_OF_ART", "#f0d0ff"),
    ("DATE", "#bfe1d9"),
    ("TIME", "#bfe1d9"),
    ("MONEY", "#e4e7d2"),
    ("QUANTITY", "#e4e7d2"),
    ("ORDINAL", "#e4e7d2"),
    ("CARDINAL", "#e4e7d2"),
    ("PERCENT", "#e4e7d2"),
];

/// Supported displaCy visualization styles (`dep`, `ent`, `span`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DisplacyStyle {
    /// Dependency parse tree SVG visualization (`"dep"`).
    Dep,
    /// Named entity inline HTML visualization (`"ent"`).
    Ent,
    /// Overlapping token span HTML visualization (`"span"`).
    Span,
}

impl DisplacyStyle {
    /// Return the canonical spaCy lowercase style string (`"dep"`, `"ent"`, or `"span"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dep => "dep",
            Self::Ent => "ent",
            Self::Span => "span",
        }
    }
}

impl fmt::Display for DisplacyStyle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DisplacyStyle {
    type Err = SpacyError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "dep" => Ok(Self::Dep),
            "ent" => Ok(Self::Ent),
            "span" => Ok(Self::Span),
            other => Err(SpacyError::domain(
                "E087",
                format!("Unknown displaCy style: {other}."),
            )),
        }
    }
}

/// Strongly typed options configuring displaCy rendering (`dep`, `ent`, and `span`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderOptions {
    /// Wrap output in a standalone HTML5 document (`<!DOCTYPE html>...`).
    pub page: bool,
    /// Strip indentation and newlines from rendered markup.
    pub minify: bool,
    /// Use compact right-angle polyline arcs for dependency trees (`dep`).
    pub compact: bool,
    /// Display fine-grained `Token::tag_` instead of coarse `Token::pos_` (`dep`).
    pub fine_grained: bool,
    /// Display token lemmas underneath words (`dep`).
    pub add_lemma: bool,
    /// Merge punctuation tokens into the preceding token (`dep`, default `true`).
    pub collapse_punct: bool,
    /// Merge noun chunks into single tokens (`dep`, default `false`).
    pub collapse_phrases: bool,
    /// Horizontal distance between words in px (`None` uses `150` when compact else `175`).
    pub distance: Option<f64>,
    /// Left X offset in px (`None` uses `50`).
    pub offset_x: Option<f64>,
    /// Arc stroke width in px (`None` uses `2`).
    pub arrow_stroke: Option<f64>,
    /// Arrowhead width in px (`None` uses `6` when compact else `10`).
    pub arrow_width: Option<f64>,
    /// Horizontal arrow spacing in px (`None` uses `12` when compact else `20`).
    pub arrow_spacing: Option<f64>,
    /// Vertical word spacing in px (`None` uses `45`).
    pub word_spacing: Option<f64>,
    /// Foreground text/stroke color (`dep`, default `"#000000"`).
    pub color: String,
    /// SVG background color (`dep`, default `"#ffffff"`).
    pub bg: String,
    /// Font family CSS value (`dep`, default `"Arial"`).
    pub font: String,
    /// Optional whitelist of entity labels to highlight (`ent`; case-insensitive).
    pub ents: Option<Vec<String>>,
    /// Deterministic custom label-to-color overrides (`ent` and `span`).
    pub colors: BTreeMap<String, String>,
    /// Optional KB URL template containing `{}` placeholder for `kb_id` (`ent` and `span`).
    pub kb_url_template: Option<String>,
    /// `Doc::spans` group key to visualize (`span`, default `"sc"`).
    pub spans_key: String,
    /// Vertical top offset for the first span underline in px (`span`, default `40`).
    pub top_offset: usize,
    /// Vertical distance under `top_offset` where span labels sit in px (`span`, default `20`).
    pub span_label_offset: usize,
    /// Vertical increment between stacked overlapping spans in px (`span`, default `17`).
    pub top_offset_step: usize,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            page: false,
            minify: false,
            compact: false,
            fine_grained: false,
            add_lemma: false,
            collapse_punct: true,
            collapse_phrases: false,
            distance: None,
            offset_x: None,
            arrow_stroke: None,
            arrow_width: None,
            arrow_spacing: None,
            word_spacing: None,
            color: String::from("#000000"),
            bg: String::from("#ffffff"),
            font: String::from("Arial"),
            ents: None,
            colors: BTreeMap::new(),
            kb_url_template: None,
            spans_key: String::from("sc"),
            top_offset: 40,
            span_label_offset: 20,
            top_offset_step: 17,
        }
    }
}

/// Language and writing-direction metadata attached to parsed or manual documents.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DocSettings {
    /// BCP-47 / spaCy language code (default `"en"`).
    #[serde(default = "default_lang_string")]
    pub lang: String,
    /// Text direction: `"ltr"` or `"rtl"` (default `"ltr"`).
    #[serde(default = "default_dir_string")]
    pub direction: String,
}

fn default_lang_string() -> String {
    String::from(DEFAULT_LANG)
}

fn default_dir_string() -> String {
    String::from(DEFAULT_DIR)
}

impl Default for DocSettings {
    fn default() -> Self {
        Self {
            lang: default_lang_string(),
            direction: default_dir_string(),
        }
    }
}

/// Word entry for manual dependency rendering (`{"text": ..., "tag": ..., "lemma": ...}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManualDepWord {
    /// Surface token text.
    pub text: String,
    /// POS or fine-grained tag.
    pub tag: String,
    /// Optional token lemma.
    #[serde(default)]
    pub lemma: Option<String>,
}

/// Directed arc entry for manual dependency rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManualDepArc {
    /// Start token index (must be non-negative; negative values fail with `E157`).
    pub start: isize,
    /// End token index (must be non-negative; negative values fail with `E157`).
    pub end: isize,
    /// Dependency relation label.
    pub label: String,
    /// Arrow direction (`"left"` or `"right"`).
    pub dir: String,
}

/// Manual payload for dependency rendering.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ManualDepData {
    /// Ordered words.
    pub words: Vec<ManualDepWord>,
    /// Directed dependency arcs.
    pub arcs: Vec<ManualDepArc>,
    /// Optional document title rendered above the SVG.
    #[serde(default)]
    pub title: Option<String>,
    /// Language and direction metadata.
    #[serde(default)]
    pub settings: DocSettings,
}

/// Entity span entry for manual entity rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManualEntSpan {
    /// Start character offset in `ManualEntData::text`.
    pub start: usize,
    /// End character offset in `ManualEntData::text`.
    pub end: usize,
    /// Entity label.
    pub label: String,
    /// Optional knowledge-base identifier.
    #[serde(default)]
    pub kb_id: String,
    /// Optional knowledge-base URL (defaults to `"#"`).
    #[serde(default = "default_kb_url")]
    pub kb_url: String,
}

fn default_kb_url() -> String {
    String::from("#")
}

/// Manual payload for entity rendering.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ManualEntData {
    /// Raw document text.
    pub text: String,
    /// Entity spans (automatically sorted by `(start, end)` during rendering).
    pub ents: Vec<ManualEntSpan>,
    /// Optional document title.
    #[serde(default)]
    pub title: Option<String>,
    /// Language and direction metadata.
    #[serde(default)]
    pub settings: DocSettings,
}

/// Span entry for manual overlapping-span rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManualSpanItem {
    /// Start token index (inclusive).
    pub start_token: usize,
    /// End token index (exclusive).
    pub end_token: usize,
    /// Span label.
    pub label: String,
    /// Optional knowledge-base identifier.
    #[serde(default)]
    pub kb_id: String,
    /// Optional knowledge-base URL (defaults to `"#"`).
    #[serde(default = "default_kb_url")]
    pub kb_url: String,
}

/// Manual payload for span rendering.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ManualSpanData {
    /// Original document text (informational).
    #[serde(default)]
    pub text: String,
    /// Token texts.
    pub tokens: Vec<String>,
    /// Overlapping token spans.
    pub spans: Vec<ManualSpanItem>,
    /// Optional document title.
    #[serde(default)]
    pub title: Option<String>,
    /// Language and direction metadata.
    #[serde(default)]
    pub settings: DocSettings,
}

/// Strongly typed manual visualization data avoiding external JSON DOM types.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ManualRenderData {
    /// Dependency visualization payload.
    Dep(ManualDepData),
    /// Entity visualization payload.
    Ent(ManualEntData),
    /// Overlapping span visualization payload.
    Span(ManualSpanData),
}

/// Extract language and direction settings from a [`Doc`].
#[must_use]
pub(crate) fn get_doc_settings(doc: &Doc) -> DocSettings {
    let lang = doc.vocab().lang();
    let direction = doc.vocab().writing_system().direction.as_str();
    DocSettings {
        lang: if lang.is_empty() {
            String::from(DEFAULT_LANG)
        } else {
            lang.to_string()
        },
        direction: if direction.is_empty() {
            String::from(DEFAULT_DIR)
        } else {
            direction.to_string()
        },
    }
}

/// Extract `doc.user_data["title"]` if set to a string value.
#[must_use]
pub(crate) fn extract_doc_title(doc: &Doc) -> Option<String> {
    match doc
        .user_data()
        .get(&UserDataKey::Custom(String::from("title")))
    {
        Some(ExtValue::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

/// Expand `kb_url_template` with `kb_id`, matching Python `kb_url_template.format(kb_id)` (`{}` replacement).
#[must_use]
pub(crate) fn format_kb_url(template: Option<&str>, kb_id: &str) -> String {
    match template {
        Some(tpl) => tpl.replace("{}", kb_id),
        None => String::from("#"),
    }
}

/// Build the merged uppercased label-to-color map from `DEFAULT_LABEL_COLORS` and `options.colors`.
#[must_use]
pub(crate) fn build_color_map(custom: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut colors = BTreeMap::new();
    for &(label, color) in DEFAULT_LABEL_COLORS {
        colors.insert(label.to_ascii_uppercase(), color.to_string());
    }
    for (label, color) in custom {
        colors.insert(label.to_ascii_uppercase(), color.clone());
    }
    colors
}

/// Renders a single [`Doc`] into XSS-escaped SVG or HTML markup.
///
/// Corresponds to Python `spacy.displacy.render(doc, style=..., page=..., minify=..., options=...)`.
///
/// # Arguments
///
/// - `doc`: Annotated document to visualize.
/// - `style`: Visualization style ([`DisplacyStyle::Dep`], [`DisplacyStyle::Ent`], or [`DisplacyStyle::Span`]).
/// - `options`: Rendering configuration ([`RenderOptions`]).
///
/// # Errors
///
/// Returns an error if dependency parsing or span extraction fails on malformed annotations.
///
/// # Thread Safety & Determinism
///
/// Stateless and deterministic; identical inputs produce byte-identical HTML/SVG output.
///
/// # Differences from Upstream
///
/// Always escapes HTML/SVG text and sanitizes knowledge-base URL schemes (`http`/`https` only).
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use spacy_core::{Doc, Pos, Vocab};
/// use spacy_displacy::{DisplacyStyle, RenderOptions, render_doc};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let vocab = Arc::new(Vocab::new());
/// let mut doc = Doc::from_words(vocab, &["Cats", "sleep"], None)?;
/// if let Some(mut t) = doc.token_mut(0) {
///     t.set_pos(Pos::Noun);
///     t.set_dep_str("nsubj")?;
/// }
/// if let Some(mut t) = doc.token_mut(1) {
///     t.set_pos(Pos::Verb);
///     t.set_dep_str("ROOT")?;
/// }
/// doc.set_head(0, 1)?;
/// doc.set_head(1, 1)?;
///
/// let svg = render_doc(&doc, DisplacyStyle::Dep, &RenderOptions::default())?;
/// assert!(svg.contains("<svg"));
/// assert!(svg.contains("nsubj"));
/// # Ok(())
/// # }
/// ```
pub fn render_doc(doc: &Doc, style: DisplacyStyle, options: &RenderOptions) -> Result<String> {
    render_docs(&[doc], style, options)
}

/// Render one or more [`Doc`] references in the given [`DisplacyStyle`].
pub fn render_docs(docs: &[&Doc], style: DisplacyStyle, options: &RenderOptions) -> Result<String> {
    match style {
        DisplacyStyle::Dep => {
            let mut parsed = Vec::with_capacity(docs.len());
            for doc in docs {
                parsed.push(parse_deps(doc, options)?);
            }
            let renderer = DepRenderer::new(options);
            renderer.render(&parsed, options.page, options.minify)
        }
        DisplacyStyle::Ent => {
            let mut parsed = Vec::with_capacity(docs.len());
            for doc in docs {
                parsed.push(parse_ents(doc, options)?);
            }
            let renderer = EntRenderer::new(options);
            Ok(renderer.render(&parsed, options.page, options.minify))
        }
        DisplacyStyle::Span => {
            let mut parsed = Vec::with_capacity(docs.len());
            for doc in docs {
                parsed.push(parse_spans(doc, options)?);
            }
            let renderer = SpanRenderer::new(options);
            Ok(renderer.render(&parsed, options.page, options.minify))
        }
    }
}

/// Render a [`Span`] by converting it to an owned [`Doc`] (preserving `user_data`).
pub fn render_span(
    span: &Span<'_>,
    style: DisplacyStyle,
    options: &RenderOptions,
) -> Result<String> {
    let doc = span.as_doc(true)?;
    render_doc(&doc, style, options)
}

/// Render one or more strongly typed [`ManualRenderData`] items.
///
/// Returns `E096` if any item's variant does not match `style`.
pub fn render_manual(
    items: &[ManualRenderData],
    style: DisplacyStyle,
    options: &RenderOptions,
) -> Result<String> {
    match style {
        DisplacyStyle::Dep => {
            let mut parsed = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ManualRenderData::Dep(data) => parsed.push(data.clone()),
                    _ => {
                        return Err(SpacyError::domain(
                            "E096",
                            "Invalid object passed to displaCy: expected dependency manual data for style 'dep'.",
                        ));
                    }
                }
            }
            let renderer = DepRenderer::new(options);
            renderer.render(&parsed, options.page, options.minify)
        }
        DisplacyStyle::Ent => {
            let mut parsed = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ManualRenderData::Ent(data) => {
                        let mut cloned = data.clone();
                        cloned.ents.sort_by_key(|e| (e.start, e.end));
                        parsed.push(cloned);
                    }
                    _ => {
                        return Err(SpacyError::domain(
                            "E096",
                            "Invalid object passed to displaCy: expected entity manual data for style 'ent'.",
                        ));
                    }
                }
            }
            let renderer = EntRenderer::new(options);
            Ok(renderer.render(&parsed, options.page, options.minify))
        }
        DisplacyStyle::Span => {
            let mut parsed = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    ManualRenderData::Span(data) => parsed.push(data.clone()),
                    _ => {
                        return Err(SpacyError::domain(
                            "E096",
                            "Invalid object passed to displaCy: expected span manual data for style 'span'.",
                        ));
                    }
                }
            }
            let renderer = SpanRenderer::new(options);
            Ok(renderer.render(&parsed, options.page, options.minify))
        }
    }
}

/// Render manual JSON payload(s) (either a single JSON object or a JSON array of objects)
/// without exposing external JSON value types in the public API.
pub fn render_manual_json(
    json_str: &str,
    style: DisplacyStyle,
    options: &RenderOptions,
) -> Result<String> {
    let trimmed = json_str.trim();
    if trimmed.is_empty() {
        return Err(SpacyError::domain(
            "E096",
            "Invalid object passed to displaCy: manual JSON payload is empty.",
        ));
    }
    let items: Vec<ManualRenderData> = match style {
        DisplacyStyle::Dep => {
            if trimmed.starts_with('[') {
                let list: Vec<ManualDepData> = json_loads(trimmed)?;
                list.into_iter().map(ManualRenderData::Dep).collect()
            } else {
                let single: ManualDepData = json_loads(trimmed)?;
                vec![ManualRenderData::Dep(single)]
            }
        }
        DisplacyStyle::Ent => {
            if trimmed.starts_with('[') {
                let list: Vec<ManualEntData> = json_loads(trimmed)?;
                list.into_iter().map(ManualRenderData::Ent).collect()
            } else {
                let single: ManualEntData = json_loads(trimmed)?;
                vec![ManualRenderData::Ent(single)]
            }
        }
        DisplacyStyle::Span => {
            if trimmed.starts_with('[') {
                let list: Vec<ManualSpanData> = json_loads(trimmed)?;
                list.into_iter().map(ManualRenderData::Span).collect()
            } else {
                let single: ManualSpanData = json_loads(trimmed)?;
                vec![ManualRenderData::Span(single)]
            }
        }
    };
    render_manual(&items, style, options)
}
