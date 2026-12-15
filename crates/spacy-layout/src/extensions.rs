//! Explicit `Vocab` [`spacy_core::tokens::underscore::ExtensionRegistry`] registration and strongly typed [`LayoutDocExt`] / [`LayoutSpanExt`] traits.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::tokens::doc::Doc;
use spacy_core::tokens::span::Span;
use spacy_core::tokens::underscore::{ExtValue, ExtensionSpec, ExtensionTarget, UserDataKey};
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};

use crate::options::{DEFAULT_HEADINGS, TABLE_LABEL};
use crate::types::{DocLayout, PageLayout, SpanLayout, SpanRef, TableData};

// DD:DQ-253 — Register 4 stored and 3 computed layout attributes explicitly in Vocab ExtensionRegistry without global state.
// DD:DQ-254 — Provide LayoutDocExt and LayoutSpanExt reading directly from the same Underscore and SpanGroup storage.

/// Configurable attribute and span-group names mirroring `explosion/spacy-layout` `attrs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayoutAttrs {
    /// `Doc` stored attribute holding [`DocLayout`] (default `"layout"`).
    pub doc_layout: String,
    /// `Doc` computed read-only property returning `Vec<(PageLayout, Vec<SpanRef>)>` (default `"pages"`).
    pub doc_pages: String,
    /// `Doc` computed read-only property returning `Vec<SpanRef>` for table spans (default `"tables"`).
    pub doc_tables: String,
    /// `Doc` stored attribute holding the exported Markdown string (default `"markdown"`).
    pub doc_markdown: String,
    /// `Span` stored attribute holding [`SpanLayout`] (default `"layout"`).
    pub span_layout: String,
    /// `Span` computed read-only property returning the nearest preceding heading [`SpanRef`] (default `"heading"`).
    pub span_heading: String,
    /// `Doc::spans` group key storing ordered layout blocks (default `"layout"`).
    pub span_group: String,
    /// `Span` stored attribute holding [`TableData`] for table spans (default `"data"`).
    pub span_data: String,
}

impl Default for LayoutAttrs {
    fn default() -> Self {
        Self {
            doc_layout: String::from("layout"),
            doc_pages: String::from("pages"),
            doc_tables: String::from("tables"),
            doc_markdown: String::from("markdown"),
            span_layout: String::from("layout"),
            span_heading: String::from("heading"),
            span_group: String::from("layout"),
            span_data: String::from("data"),
        }
    }
}

impl LayoutAttrs {
    /// Validate that every configured attribute and span-group name is non-empty and
    /// that attribute names within each extension target (`Doc` / `Span`) are distinct.
    pub fn validate(&self) -> Result<()> {
        let fields = [
            ("doc_layout", self.doc_layout.as_str()),
            ("doc_pages", self.doc_pages.as_str()),
            ("doc_tables", self.doc_tables.as_str()),
            ("doc_markdown", self.doc_markdown.as_str()),
            ("span_layout", self.span_layout.as_str()),
            ("span_heading", self.span_heading.as_str()),
            ("span_group", self.span_group.as_str()),
            ("span_data", self.span_data.as_str()),
        ];
        for (label, value) in fields {
            if value.trim().is_empty() {
                return Err(SpacyError::InvalidInput(format!(
                    "LayoutAttrs.{label} must not be empty or whitespace-only"
                )));
            }
        }

        let mut doc_names = BTreeSet::new();
        for name in [
            self.doc_layout.as_str(),
            self.doc_pages.as_str(),
            self.doc_tables.as_str(),
            self.doc_markdown.as_str(),
        ] {
            if !doc_names.insert(name) {
                return Err(SpacyError::InvalidInput(format!(
                    "duplicate Doc extension attribute name '{name}' in LayoutAttrs"
                )));
            }
        }

        let mut span_names = BTreeSet::new();
        for name in [
            self.span_layout.as_str(),
            self.span_heading.as_str(),
            self.span_data.as_str(),
        ] {
            if !span_names.insert(name) {
                return Err(SpacyError::InvalidInput(format!(
                    "duplicate Span extension attribute name '{name}' in LayoutAttrs"
                )));
            }
        }

        Ok(())
    }
}

/// Register the 4 stored and 3 computed layout extension attributes on `vocab`.
///
/// When `force` is `false`, registration fails atomically with `SpacyError::Domain` (`E090`)
/// if any of the 7 target attributes already exists on `vocab`.
pub fn register_layout_extensions(
    vocab: &Vocab,
    attrs: &LayoutAttrs,
    headings: &[String],
    force: bool,
) -> Result<()> {
    attrs.validate()?;

    let targets: [(ExtensionTarget, &str); 7] = [
        (ExtensionTarget::Doc, attrs.doc_layout.as_str()),
        (ExtensionTarget::Doc, attrs.doc_markdown.as_str()),
        (ExtensionTarget::Doc, attrs.doc_pages.as_str()),
        (ExtensionTarget::Doc, attrs.doc_tables.as_str()),
        (ExtensionTarget::Span, attrs.span_layout.as_str()),
        (ExtensionTarget::Span, attrs.span_data.as_str()),
        (ExtensionTarget::Span, attrs.span_heading.as_str()),
    ];

    if !force {
        for (target, name) in targets {
            if vocab.has_extension(target, name)? {
                let target_name = match target {
                    ExtensionTarget::Doc => "Doc",
                    ExtensionTarget::Token => "Token",
                    ExtensionTarget::Span => "Span",
                };
                return Err(SpacyError::domain(
                    "E090",
                    format!(
                        "Extension '{name}' already exists on {target_name}. To overwrite the existing extension, set `force=true`."
                    ),
                ));
            }
        }
    }

    let specs = build_extension_specs(attrs, headings);
    for (target, name, spec) in specs {
        vocab.set_extension(target, name, spec, force)?;
    }
    Ok(())
}

/// Idempotently register any missing layout extension attributes on `vocab`.
///
/// Safe to invoke repeatedly or on a fresh [`Vocab`] after deserializing a [`spacy_core::DocBin`].
pub fn ensure_layout_extensions(
    vocab: &Vocab,
    attrs: &LayoutAttrs,
    headings: &[String],
) -> Result<()> {
    attrs.validate()?;
    let specs = build_extension_specs(attrs, headings);
    for (target, name, spec) in specs {
        if !vocab.has_extension(target, &name)? {
            vocab.set_extension(target, name, spec, false)?;
        }
    }
    Ok(())
}

fn build_extension_specs(
    attrs: &LayoutAttrs,
    headings: &[String],
) -> Vec<(ExtensionTarget, String, ExtensionSpec)> {
    let attrs_pages = Arc::new(attrs.clone());
    let attrs_tables = Arc::new(attrs.clone());
    let attrs_heading = Arc::new(attrs.clone());
    let headings_arc: Arc<[String]> = Arc::from(headings.to_vec().into_boxed_slice());

    let pages_spec = ExtensionSpec::doc_getter(move |doc: &Doc| {
        let pages = compute_doc_pages_refs(doc, &attrs_pages)?;
        ExtValue::from_serializable(&pages)
    });

    let tables_spec = ExtensionSpec::doc_getter(move |doc: &Doc| {
        let tables = compute_doc_table_refs(doc, &attrs_tables)?;
        ExtValue::from_serializable(&tables)
    });

    let heading_spec = ExtensionSpec::span_getter(move |span: Span<'_>| {
        match compute_span_heading_ref(span, &attrs_heading, &headings_arc)? {
            Some(sref) => sref.to_ext_value(),
            None => Ok(ExtValue::Null),
        }
    });

    vec![
        (
            ExtensionTarget::Doc,
            attrs.doc_layout.clone(),
            ExtensionSpec::default_value(ExtValue::Null),
        ),
        (
            ExtensionTarget::Doc,
            attrs.doc_markdown.clone(),
            ExtensionSpec::default_value(ExtValue::Null),
        ),
        (ExtensionTarget::Doc, attrs.doc_pages.clone(), pages_spec),
        (ExtensionTarget::Doc, attrs.doc_tables.clone(), tables_spec),
        (
            ExtensionTarget::Span,
            attrs.span_layout.clone(),
            ExtensionSpec::default_value(ExtValue::Null),
        ),
        (
            ExtensionTarget::Span,
            attrs.span_data.clone(),
            ExtensionSpec::default_value(ExtValue::Null),
        ),
        (
            ExtensionTarget::Span,
            attrs.span_heading.clone(),
            heading_spec,
        ),
    ]
}

fn read_doc_layout_raw(doc: &Doc, attrs: &LayoutAttrs) -> Result<Option<DocLayout>> {
    let key = UserDataKey::doc_ext(attrs.doc_layout.as_str());
    match doc.user_data().get(&key) {
        None | Some(ExtValue::Null) => Ok(None),
        Some(value) => Ok(Some(DocLayout::from_ext_value(value)?)),
    }
}

fn read_doc_markdown_raw(doc: &Doc, attrs: &LayoutAttrs) -> Result<Option<String>> {
    let key = UserDataKey::doc_ext(attrs.doc_markdown.as_str());
    match doc.user_data().get(&key) {
        None | Some(ExtValue::Null) => Ok(None),
        Some(ExtValue::String(text)) => Ok(Some(text.clone())),
        Some(other) => Ok(Some(other.deserialize_as::<String>()?)),
    }
}

fn read_span_layout_raw(span: Span<'_>, attrs: &LayoutAttrs) -> Result<Option<SpanLayout>> {
    let key = UserDataKey::span_ext(
        attrs.span_layout.as_str(),
        span.start_char(),
        span.end_char(),
    );
    match span.doc().user_data().get(&key) {
        None | Some(ExtValue::Null) => Ok(None),
        Some(value) => Ok(Some(SpanLayout::from_ext_value(value)?)),
    }
}

fn read_span_table_raw(span: Span<'_>, attrs: &LayoutAttrs) -> Result<Option<TableData>> {
    let key = UserDataKey::span_ext(attrs.span_data.as_str(), span.start_char(), span.end_char());
    match span.doc().user_data().get(&key) {
        None | Some(ExtValue::Null) => Ok(None),
        Some(value) => Ok(Some(TableData::from_ext_value(value)?)),
    }
}

fn compute_doc_pages_refs(
    doc: &Doc,
    attrs: &LayoutAttrs,
) -> Result<Vec<(PageLayout, Vec<SpanRef>)>> {
    let Some(doc_layout) = read_doc_layout_raw(doc, attrs)? else {
        return Ok(Vec::new());
    };
    if doc_layout.pages.is_empty() {
        return Ok(Vec::new());
    }
    let mut by_page: Vec<(PageLayout, Vec<SpanRef>)> = doc_layout
        .pages
        .into_iter()
        .map(|page| (page, Vec::new()))
        .collect();

    if let Some(spans) = doc.spans_for(&attrs.span_group)? {
        for span in spans {
            if let Some(span_layout) = read_span_layout_raw(span, attrs)?
                && let Some((_, bucket)) = by_page
                    .iter_mut()
                    .find(|(page, _)| page.page_no == span_layout.page_no)
            {
                bucket.push(SpanRef::new(span.start(), span.end()));
            }
        }
    }

    Ok(by_page)
}

fn compute_doc_table_refs(doc: &Doc, attrs: &LayoutAttrs) -> Result<Vec<SpanRef>> {
    let Some(spans) = doc.spans_for(&attrs.span_group)? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    for span in spans {
        if span.label() != 0 && span.label_()?.as_ref() == TABLE_LABEL {
            out.push(SpanRef::new(span.start(), span.end()));
        }
    }
    Ok(out)
}

fn is_heading_label(label: &str, headings: &[String]) -> bool {
    headings.iter().any(|h| h == label)
}

fn compute_span_heading_ref(
    span: Span<'_>,
    attrs: &LayoutAttrs,
    headings: &[String],
) -> Result<Option<SpanRef>> {
    if headings.is_empty() {
        return Ok(None);
    }
    let doc = span.doc();
    let Some(spans) = doc.spans_for(&attrs.span_group)? else {
        return Ok(None);
    };
    if spans.is_empty() {
        return Ok(None);
    }

    if span.label() != 0 && is_heading_label(span.label_()?.as_ref(), headings) {
        return Ok(None);
    }

    let exact_pos = spans.iter().position(|candidate| {
        candidate.start() == span.start()
            && candidate.end() == span.end()
            && (span.label() == 0 || candidate.label() == span.label())
    });

    if let Some(pos) = exact_pos {
        let current = spans[pos];
        if current.label() != 0 && is_heading_label(current.label_()?.as_ref(), headings) {
            return Ok(None);
        }
        for candidate in spans[..pos].iter().rev() {
            if candidate.label() != 0 && is_heading_label(candidate.label_()?.as_ref(), headings) {
                return Ok(Some(SpanRef::new(candidate.start(), candidate.end())));
            }
        }
        return Ok(None);
    }

    for candidate in spans.iter().rev() {
        if candidate.end() <= span.start()
            && candidate.label() != 0
            && is_heading_label(candidate.label_()?.as_ref(), headings)
        {
            return Ok(Some(SpanRef::new(candidate.start(), candidate.end())));
        }
    }

    Ok(None)
}

/// Strongly typed document-level layout query helpers sharing storage with dynamic `doc.ext()` and `doc.spans()`.
pub trait LayoutDocExt {
    /// Return document-level page metadata stored under default [`LayoutAttrs`].
    fn layout_info(&self) -> Result<Option<DocLayout>>;

    /// Return document-level page metadata stored under custom `attrs`.
    fn layout_info_with_attrs(&self, attrs: &LayoutAttrs) -> Result<Option<DocLayout>>;

    /// Return ordered layout [`Span`] views from the default layout span group.
    fn layout_spans(&self) -> Result<Vec<Span<'_>>>;

    /// Return ordered layout [`Span`] views from the custom `attrs.span_group`.
    fn layout_spans_with_attrs(&self, attrs: &LayoutAttrs) -> Result<Vec<Span<'_>>>;

    /// Return pages paired with their matching layout spans under default [`LayoutAttrs`].
    fn layout_pages(&self) -> Result<Vec<(PageLayout, Vec<Span<'_>>)>>;

    /// Return pages paired with their matching layout spans under custom `attrs`.
    fn layout_pages_with_attrs(
        &self,
        attrs: &LayoutAttrs,
    ) -> Result<Vec<(PageLayout, Vec<Span<'_>>)>>;

    /// Return table [`Span`] views from the default layout span group.
    fn layout_tables(&self) -> Result<Vec<Span<'_>>>;

    /// Return table [`Span`] views from the custom `attrs.span_group`.
    fn layout_tables_with_attrs(&self, attrs: &LayoutAttrs) -> Result<Vec<Span<'_>>>;

    /// Return exported Markdown stored under default [`LayoutAttrs`].
    fn layout_markdown(&self) -> Result<Option<String>>;

    /// Return exported Markdown stored under custom `attrs`.
    fn layout_markdown_with_attrs(&self, attrs: &LayoutAttrs) -> Result<Option<String>>;
}

impl LayoutDocExt for Doc {
    fn layout_info(&self) -> Result<Option<DocLayout>> {
        self.layout_info_with_attrs(&LayoutAttrs::default())
    }

    fn layout_info_with_attrs(&self, attrs: &LayoutAttrs) -> Result<Option<DocLayout>> {
        attrs.validate()?;
        read_doc_layout_raw(self, attrs)
    }

    fn layout_spans(&self) -> Result<Vec<Span<'_>>> {
        self.layout_spans_with_attrs(&LayoutAttrs::default())
    }

    fn layout_spans_with_attrs(&self, attrs: &LayoutAttrs) -> Result<Vec<Span<'_>>> {
        attrs.validate()?;
        match self.spans_for(&attrs.span_group)? {
            Some(spans) => Ok(spans),
            None => Ok(Vec::new()),
        }
    }

    fn layout_pages(&self) -> Result<Vec<(PageLayout, Vec<Span<'_>>)>> {
        self.layout_pages_with_attrs(&LayoutAttrs::default())
    }

    fn layout_pages_with_attrs(
        &self,
        attrs: &LayoutAttrs,
    ) -> Result<Vec<(PageLayout, Vec<Span<'_>>)>> {
        attrs.validate()?;
        let Some(doc_layout) = read_doc_layout_raw(self, attrs)? else {
            return Ok(Vec::new());
        };
        if doc_layout.pages.is_empty() {
            return Ok(Vec::new());
        }
        let mut by_page: Vec<(PageLayout, Vec<Span<'_>>)> = doc_layout
            .pages
            .into_iter()
            .map(|page| (page, Vec::new()))
            .collect();

        if let Some(spans) = self.spans_for(&attrs.span_group)? {
            for span in spans {
                if let Some(span_layout) = read_span_layout_raw(span, attrs)?
                    && let Some((_, bucket)) = by_page
                        .iter_mut()
                        .find(|(page, _)| page.page_no == span_layout.page_no)
                {
                    bucket.push(span);
                }
            }
        }
        Ok(by_page)
    }

    fn layout_tables(&self) -> Result<Vec<Span<'_>>> {
        self.layout_tables_with_attrs(&LayoutAttrs::default())
    }

    fn layout_tables_with_attrs(&self, attrs: &LayoutAttrs) -> Result<Vec<Span<'_>>> {
        attrs.validate()?;
        let Some(spans) = self.spans_for(&attrs.span_group)? else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for span in spans {
            if span.label() != 0 && span.label_()?.as_ref() == TABLE_LABEL {
                out.push(span);
            }
        }
        Ok(out)
    }

    fn layout_markdown(&self) -> Result<Option<String>> {
        self.layout_markdown_with_attrs(&LayoutAttrs::default())
    }

    fn layout_markdown_with_attrs(&self, attrs: &LayoutAttrs) -> Result<Option<String>> {
        attrs.validate()?;
        read_doc_markdown_raw(self, attrs)
    }
}

/// Strongly typed span-level layout query helpers sharing storage with dynamic `span.ext()`.
pub trait LayoutSpanExt<'a> {
    /// Return top-left bounding box metadata stored under default [`LayoutAttrs`].
    fn span_layout(&self) -> Result<Option<SpanLayout>>;

    /// Return top-left bounding box metadata stored under custom `attrs`.
    fn span_layout_with(&self, attrs: &LayoutAttrs) -> Result<Option<SpanLayout>>;

    /// Return the nearest preceding heading [`Span`] using default [`LayoutAttrs`] and default headings.
    fn span_heading(&self) -> Result<Option<Span<'a>>>;

    /// Return the nearest preceding heading [`Span`] using custom `attrs` and `headings`.
    fn span_heading_with(
        &self,
        attrs: &LayoutAttrs,
        headings: &[String],
    ) -> Result<Option<Span<'a>>>;

    /// Return structured [`TableData`] stored under default [`LayoutAttrs`].
    fn span_table(&self) -> Result<Option<TableData>>;

    /// Return structured [`TableData`] stored under custom `attrs`.
    fn span_table_with(&self, attrs: &LayoutAttrs) -> Result<Option<TableData>>;
}

impl<'a> LayoutSpanExt<'a> for Span<'a> {
    fn span_layout(&self) -> Result<Option<SpanLayout>> {
        self.span_layout_with(&LayoutAttrs::default())
    }

    fn span_layout_with(&self, attrs: &LayoutAttrs) -> Result<Option<SpanLayout>> {
        attrs.validate()?;
        read_span_layout_raw(*self, attrs)
    }

    fn span_heading(&self) -> Result<Option<Span<'a>>> {
        let headings: Vec<String> = DEFAULT_HEADINGS.iter().map(|s| (*s).to_string()).collect();
        self.span_heading_with(&LayoutAttrs::default(), &headings)
    }

    fn span_heading_with(
        &self,
        attrs: &LayoutAttrs,
        headings: &[String],
    ) -> Result<Option<Span<'a>>> {
        attrs.validate()?;
        let Some(sref) = compute_span_heading_ref(*self, attrs, headings)? else {
            return Ok(None);
        };
        let Some(spans) = self.doc().spans_for(&attrs.span_group)? else {
            return Ok(None);
        };
        for candidate in spans {
            if candidate.start() == sref.start && candidate.end() == sref.end {
                return Ok(Some(candidate));
            }
        }
        Ok(Some(self.doc().slice(sref.start, sref.end)?))
    }

    fn span_table(&self) -> Result<Option<TableData>> {
        self.span_table_with(&LayoutAttrs::default())
    }

    fn span_table_with(&self, attrs: &LayoutAttrs) -> Result<Option<TableData>> {
        attrs.validate()?;
        read_span_table_raw(*self, attrs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_attrs_validate_rejects_empty_and_duplicates() {
        assert!(LayoutAttrs::default().validate().is_ok());

        let empty = LayoutAttrs {
            span_group: String::from("   "),
            ..LayoutAttrs::default()
        };
        assert!(matches!(empty.validate(), Err(SpacyError::InvalidInput(_))));

        let dup = LayoutAttrs {
            doc_pages: LayoutAttrs::default().doc_layout,
            ..LayoutAttrs::default()
        };
        assert!(matches!(dup.validate(), Err(SpacyError::InvalidInput(_))));
    }

    #[test]
    fn register_and_ensure_extensions_handle_conflicts_and_readonly_e119() {
        let vocab = Arc::new(Vocab::new());
        let attrs = LayoutAttrs::default();
        let headings: Vec<String> = DEFAULT_HEADINGS.iter().map(|s| (*s).to_string()).collect();

        register_layout_extensions(&vocab, &attrs, &headings, false).unwrap();
        let conflict = register_layout_extensions(&vocab, &attrs, &headings, false).unwrap_err();
        assert_eq!(conflict.code(), Some("E090"));

        // Idempotent ensure succeeds without overwriting.
        ensure_layout_extensions(&vocab, &attrs, &headings).unwrap();
        // Explicit force=true succeeds.
        register_layout_extensions(&vocab, &attrs, &headings, true).unwrap();

        let mut doc = Doc::from_words(Arc::clone(&vocab), &["Hello"], Some(&[false])).unwrap();
        assert_eq!(
            doc.ext_mut()
                .set("pages", ExtValue::Null)
                .unwrap_err()
                .code(),
            Some("E119")
        );
        assert_eq!(
            doc.ext_mut()
                .set("tables", ExtValue::Null)
                .unwrap_err()
                .code(),
            Some("E119")
        );
        assert_eq!(
            doc.span_ext_mut(0, 1)
                .unwrap()
                .set("heading", ExtValue::Null)
                .unwrap_err()
                .code(),
            Some("E119")
        );
    }
}
