//! Configuration options (`LayoutOptions`, `DisplayTableFn`) and unified document input (`LayoutInput`).

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use spacy_infra::error::Result;

use crate::extensions::LayoutAttrs;
use crate::types::TableData;

// DD:DQ-255 — Provide LayoutOptions and Send + Sync DisplayTableFn with construction-time validation.
// DD:DQ-256 — Define five-variant LayoutInput<'a> covering Path, Bytes, Markdown, Html, and DoclingJson.

/// Default separator inserted between consecutive reading-order layout blocks (`"\n\n"`).
pub const DEFAULT_SEPARATOR: &str = "\n\n";

/// Default placeholder text inserted into `Doc::text()` for table blocks when `display_table` is `None`.
pub const DEFAULT_TABLE_TEXT: &str = "TABLE";

/// Canonical layout span label assigned to table blocks.
pub const TABLE_LABEL: &str = "table";

/// Default heading span labels used by `span._.heading` and `LayoutSpanExt::span_heading`.
pub const DEFAULT_HEADINGS: &[&str] = &["section_header", "page_header", "title"];

/// Callback rendering a [`TableData`] block into the text inserted into `Doc::text()`.
pub type DisplayTableFn = Arc<dyn Fn(&TableData) -> String + Send + Sync>;

/// Configuration options controlling [`crate::SpacyLayout`] block assembly and extension names.
#[derive(Clone)]
pub struct LayoutOptions {
    /// Optional separator inserted between consecutive blocks (default `Some("\n\n")`).
    pub separator: Option<String>,
    /// Extension attribute and span-group name mapping (default [`LayoutAttrs::default`]).
    pub attrs: LayoutAttrs,
    /// Span labels recognized as headings for `span._.heading` lookup.
    pub headings: Vec<String>,
    /// Optional callback formatting each table's text representation in `Doc::text()`.
    ///
    /// When `None`, table blocks use [`DEFAULT_TABLE_TEXT`] (`"TABLE"`). If a custom callback
    /// returns an empty string `""`, an empty span `(tok, tok)` is still registered at the
    /// current token boundary so `doc.text() == full_text` remains lossless; when `separator`
    /// is also `None` and multiple consecutive tables return `""`, those zero-width spans share
    /// the same `(start_char, end_char)` extension key in `Doc::user_data`.
    pub display_table: Option<DisplayTableFn>,
}

impl fmt::Debug for LayoutOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LayoutOptions")
            .field("separator", &self.separator)
            .field("attrs", &self.attrs)
            .field("headings", &self.headings)
            .field(
                "display_table",
                &self.display_table.as_ref().map(|_| "<fn>"),
            )
            .finish()
    }
}

impl Default for LayoutOptions {
    fn default() -> Self {
        Self {
            separator: Some(String::from(DEFAULT_SEPARATOR)),
            attrs: LayoutAttrs::default(),
            headings: DEFAULT_HEADINGS.iter().map(|s| (*s).to_string()).collect(),
            display_table: None,
        }
    }
}

impl LayoutOptions {
    /// Set or clear the separator inserted between consecutive blocks.
    #[must_use]
    pub fn with_separator(mut self, separator: Option<impl Into<String>>) -> Self {
        self.separator = separator.map(Into::into);
        self
    }

    /// Override extension attribute and span-group names.
    #[must_use]
    pub fn with_attrs(mut self, attrs: LayoutAttrs) -> Self {
        self.attrs = attrs;
        self
    }

    /// Override the list of span labels recognized as headings.
    #[must_use]
    pub fn with_headings<I, S>(mut self, headings: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.headings = headings.into_iter().map(Into::into).collect();
        self
    }

    /// Attach a custom table display callback.
    #[must_use]
    pub fn with_display_table<F>(mut self, display_table: F) -> Self
    where
        F: Fn(&TableData) -> String + Send + Sync + 'static,
    {
        self.display_table = Some(Arc::new(display_table));
        self
    }

    /// Validate all configured options.
    pub fn validate(&self) -> Result<()> {
        self.attrs.validate()
    }
}

/// Unified input accepted by [`crate::SpacyLayout::call`] and streaming methods.
#[derive(Debug, Clone, Copy)]
pub enum LayoutInput<'a> {
    /// Path to a document file on disk.
    Path(&'a Path),
    /// In-memory document bytes paired with a filename carrying a supported extension.
    Bytes {
        /// Raw document bytes.
        data: &'a [u8],
        /// Logical filename (used for extension-based format detection).
        filename: &'a str,
    },
    /// Raw Markdown source text.
    Markdown(&'a str),
    /// Raw HTML source text.
    Html(&'a str),
    /// Pre-converted `DoclingDocument` JSON payload.
    DoclingJson(&'a str),
}
