//! Document layout preprocessor (`SpacyLayout`) producing annotated [`Doc`] instances and lazy batch streams.

use std::path::Path;
use std::sync::Arc;

use spacy_core::tokens::doc::{AlignmentMode, Doc};
use spacy_core::tokens::span_group::{SpanGroup, SpanRecord};
use spacy_core::tokens::underscore::ExtValue;
use spacy_core::vocab::Vocab;
use spacy_infra::error::Result;
use spacy_language::Language;

use crate::docling_adapter::{DoclingAdapter, ParsedBlockKind};
use crate::extensions::{ensure_layout_extensions, register_layout_extensions};
use crate::options::{DEFAULT_TABLE_TEXT, LayoutInput, LayoutOptions};
use crate::types::{DocLayout, SpanLayout, TableData};

// DD:DQ-255 — Own opaque docling adapter and LayoutOptions in 'static + Send + Sync SpacyLayout with borrowed &Language per call.
// DD:DQ-256 — Provide canonical call() and convenience call_path/call_bytes/call_docling_json/register_extensions entry points.
// DD:DQ-257 — Assemble reading-order text, enforce nlp.make_doc lossless tokenization and E088, and attach SpanGroup + 4 stored attributes.
// DD:DQ-258 — Provide lazy order-preserving pipe()/pipe_tuples() and keep SpacyLayout outside Pipe/[components.*].

/// Stateless, `'static + Send + Sync` document layout preprocessor backed by `docling`.
///
/// `SpacyLayout` does not borrow a [`Language`] pipeline for its lifetime; instead, callers
/// pass `&Language` at execution time so a single `Arc<SpacyLayout>` can be shared safely
/// across threads alongside `Arc<Language>`.
#[derive(Debug)]
pub struct SpacyLayout {
    adapter: DoclingAdapter,
    options: LayoutOptions,
}

struct AssembledBlock {
    start_char: usize,
    end_char: usize,
    label: String,
    layout: Option<SpanLayout>,
    table: Option<TableData>,
}

impl SpacyLayout {
    /// Create a [`SpacyLayout`] preprocessor using [`LayoutOptions::default`].
    pub fn new() -> Result<Self> {
        Self::with_options(LayoutOptions::default())
    }

    /// Create a [`SpacyLayout`] preprocessor with validated custom [`LayoutOptions`].
    pub fn with_options(options: LayoutOptions) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            adapter: DoclingAdapter::new(),
            options,
        })
    }

    /// Return the configured [`LayoutOptions`].
    #[must_use]
    pub const fn options(&self) -> &LayoutOptions {
        &self.options
    }

    /// Explicitly register layout extension attributes on `vocab`.
    ///
    /// Returns `SpacyError::Domain` (`E090`) if an extension already exists and `force` is `false`.
    pub fn register_extensions(&self, vocab: &Vocab, force: bool) -> Result<()> {
        register_layout_extensions(vocab, &self.options.attrs, &self.options.headings, force)
    }

    /// Converts `input` with `docling` and builds a layout-annotated [`Doc`] via `nlp.make_doc`.
    ///
    /// Corresponds to Python `spaCyLayout.__call__(source)`.
    ///
    /// Non-empty block ranges align via `AlignmentMode::Strict`, falling back to
    /// `AlignmentMode::Expand`. If a custom `display_table` callback returns `""`, an empty
    /// span `(tok, tok)` is registered at the corresponding token boundary so
    /// `doc.text() == full_text` stays lossless; when `separator` is `None`,
    /// consecutive empty-string tables share the same `(start_char, end_char)` extension key
    /// inside `Doc::user_data`.
    ///
    /// # Errors
    ///
    /// Returns document conversion, extension registration, or `E088` length errors.
    ///
    /// # Differences from Upstream
    ///
    /// Accepts `&Language` per call instead of owning a `Language` reference, keeping
    /// `SpacyLayout` `'static + Send + Sync`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use spacy_language::blank;
    /// use spacy_layout::{LayoutDocExt, LayoutInput, SpacyLayout};
    ///
    /// # fn main() -> spacy_infra::error::Result<()> {
    /// let nlp = blank("xx")?;
    /// let layout = SpacyLayout::new()?;
    /// let doc = layout.call(&nlp, LayoutInput::Markdown("# Title\n\nParagraph text.\n"))?;
    /// assert!(doc.text().contains("Paragraph text."));
    /// assert!(!doc.layout_spans()?.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    pub fn call(&self, nlp: &Language, input: LayoutInput<'_>) -> Result<Doc> {
        let parsed = self.adapter.convert(input)?;
        ensure_layout_extensions(nlp.vocab(), &self.options.attrs, &self.options.headings)?;

        let mut full_text = String::new();
        let mut char_cursor = 0usize;
        let mut assembled: Vec<AssembledBlock> = Vec::with_capacity(parsed.blocks.len());

        for block in parsed.blocks {
            let (block_text, table_opt) = match block.kind {
                ParsedBlockKind::Text(text) => {
                    if text.is_empty() {
                        continue;
                    }
                    (text, None)
                }
                ParsedBlockKind::Table(table) => {
                    let display = match &self.options.display_table {
                        Some(formatter) => formatter(&table),
                        None => String::from(DEFAULT_TABLE_TEXT),
                    };
                    (display, Some(table))
                }
            };

            if !assembled.is_empty()
                && let Some(ref sep) = self.options.separator
            {
                full_text.push_str(sep);
                char_cursor += sep.chars().count();
            }

            let start_char = char_cursor;
            full_text.push_str(&block_text);
            char_cursor += block_text.chars().count();
            let end_char = char_cursor;

            assembled.push(AssembledBlock {
                start_char,
                end_char,
                label: block.label,
                layout: block.layout,
                table: table_opt,
            });
        }

        let doc_layout = DocLayout::new(parsed.pages);

        if assembled.is_empty() {
            let mut doc = Doc::new(Arc::clone(nlp.vocab()));
            doc.set_span_group(
                self.options.attrs.span_group.clone(),
                SpanGroup::new(self.options.attrs.span_group.clone()),
            )?;
            doc.ext_mut()
                .set(&self.options.attrs.doc_layout, doc_layout.to_ext_value()?)?;
            doc.ext_mut().set(
                &self.options.attrs.doc_markdown,
                ExtValue::String(parsed.markdown),
            )?;
            return Ok(doc);
        }

        let mut doc = nlp.make_doc(&full_text)?;
        let mut group = SpanGroup::new(self.options.attrs.span_group.clone());

        for block in assembled {
            let (tok_start, tok_end) = resolve_token_range(&doc, block.start_char, block.end_char)?;
            let label_id = doc.vocab().strings().add(&block.label)?;
            group.push(SpanRecord::with_label(tok_start, tok_end, label_id));

            if let Some(span_layout) = block.layout {
                doc.span_ext_mut(tok_start, tok_end)?
                    .set(&self.options.attrs.span_layout, span_layout.to_ext_value()?)?;
            }
            if let Some(table_data) = block.table {
                doc.span_ext_mut(tok_start, tok_end)?
                    .set(&self.options.attrs.span_data, table_data.to_ext_value()?)?;
            }
        }

        doc.set_span_group(self.options.attrs.span_group.clone(), group)?;
        doc.ext_mut()
            .set(&self.options.attrs.doc_layout, doc_layout.to_ext_value()?)?;
        doc.ext_mut().set(
            &self.options.attrs.doc_markdown,
            ExtValue::String(parsed.markdown),
        )?;

        Ok(doc)
    }

    /// Convenience wrapper invoking [`Self::call`] with [`LayoutInput::Path`].
    pub fn call_path(&self, nlp: &Language, path: impl AsRef<Path>) -> Result<Doc> {
        self.call(nlp, LayoutInput::Path(path.as_ref()))
    }

    /// Convenience wrapper invoking [`Self::call`] with [`LayoutInput::Bytes`].
    pub fn call_bytes(&self, nlp: &Language, data: &[u8], filename: &str) -> Result<Doc> {
        self.call(nlp, LayoutInput::Bytes { data, filename })
    }

    /// Convenience wrapper invoking [`Self::call`] with [`LayoutInput::DoclingJson`].
    pub fn call_docling_json(&self, nlp: &Language, json: &str) -> Result<Doc> {
        self.call(nlp, LayoutInput::DoclingJson(json))
    }

    /// Lazily process a sequence of [`LayoutInput`] items in input order, propagating per-item errors.
    pub fn pipe<'a, I>(
        &'a self,
        nlp: &'a Language,
        inputs: I,
    ) -> impl Iterator<Item = Result<Doc>> + 'a
    where
        I: IntoIterator<Item = LayoutInput<'a>> + 'a,
    {
        inputs.into_iter().map(move |input| self.call(nlp, input))
    }

    /// Lazily process `(LayoutInput, context)` pairs in input order, pairing each resulting [`Doc`] with its context.
    pub fn pipe_tuples<'a, C, I>(
        &'a self,
        nlp: &'a Language,
        inputs: I,
    ) -> impl Iterator<Item = Result<(Doc, C)>> + 'a
    where
        I: IntoIterator<Item = (LayoutInput<'a>, C)> + 'a,
        C: 'a,
    {
        inputs
            .into_iter()
            .map(move |(input, ctx)| self.call(nlp, input).map(|doc| (doc, ctx)))
    }
}

fn resolve_token_range(doc: &Doc, start_char: usize, end_char: usize) -> Result<(usize, usize)> {
    if start_char < end_char {
        if let Some(span) = doc.char_span(start_char, end_char, AlignmentMode::Strict)? {
            return Ok((span.start(), span.end()));
        }
        if let Some(span) = doc.char_span(start_char, end_char, AlignmentMode::Expand)? {
            return Ok((span.start(), span.end()));
        }
    }
    let boundary = token_boundary_for_char(doc, start_char);
    Ok((boundary, boundary))
}

fn token_boundary_for_char(doc: &Doc, char_pos: usize) -> usize {
    for tok in doc.iter() {
        if tok.idx() >= char_pos {
            return tok.i();
        }
    }
    doc.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extensions::{LayoutDocExt, LayoutSpanExt};
    use spacy_language::blank;

    fn assert_send_sync_static<T: Send + Sync + 'static>() {}

    #[test]
    fn spacy_layout_is_static_send_sync_and_handles_empty_doc() {
        assert_send_sync_static::<SpacyLayout>();
        let nlp = blank("xx").unwrap();
        let layout = SpacyLayout::new().unwrap();
        let doc = layout.call(&nlp, LayoutInput::Markdown("")).unwrap();
        assert!(doc.is_empty());
        assert_eq!(doc.text(), "");
        assert!(doc.layout_spans().unwrap().is_empty());
        assert!(doc.layout_pages().unwrap().is_empty());
        assert!(doc.layout_tables().unwrap().is_empty());
        assert_eq!(doc.layout_info().unwrap(), Some(DocLayout::default()));
        assert_eq!(doc.layout_markdown().unwrap(), Some(String::new()));
    }

    #[test]
    fn custom_empty_display_table_keeps_lossless_text_and_table_data() {
        let nlp = blank("xx").unwrap();
        let opts = LayoutOptions::default().with_display_table(|_| String::new());
        let layout = SpacyLayout::with_options(opts).unwrap();
        let md = "# Title\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n\nAfter.";
        let doc = layout.call(&nlp, LayoutInput::Markdown(md)).unwrap();
        let tables = doc.layout_tables().unwrap();
        assert_eq!(tables.len(), 1);
        assert_eq!(tables[0].text(), "");
        let data = tables[0].span_table().unwrap().unwrap();
        assert_eq!(data.columns, vec!["A", "B"]);
        assert_eq!(data.rows, vec![vec!["1", "2"]]);
    }
}
