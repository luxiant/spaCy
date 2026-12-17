//! Independent MIT document layout preprocessing satellite crate for `spacy-resf`.
//!
//! Converts structured documents through an isolated internal `docling` adapter
//! and builds lossless [`spacy_core::Doc`] instances annotated with layout span
//! groups, top-left page/bounding-box metadata, heading references, Markdown
//! exports, and pure-Rust [`TableData`] structures.
//!
//! # Feature Flags
//!
//! | Feature | Default | Description |
//! | --- | --- | --- |
//! | `default` | Yes | Declarative formats (Markdown, HTML, JSON, DOCX, PPTX, XLSX, CSV, AsciiDoc, LaTeX, EPUB, RTF) without ONNX Runtime |
//! | `pdf` | No | Enables `docling/pdf` for PDF and raster image conversion via ONNX Runtime (`ort`) |
//!
//! # Quick Start
//!
//! ```rust
//! use spacy_language::blank;
//! use spacy_layout::{LayoutDocExt, LayoutInput, SpacyLayout};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let nlp = blank("xx")?;
//! let layout = SpacyLayout::new()?;
//! let doc = layout.call(&nlp, LayoutInput::Markdown("# Report\n\nRevenue increased.\n"))?;
//! assert!(!doc.layout_spans()?.is_empty());
//! assert!(doc.text().contains("Revenue increased."));
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`layout`] | [`SpacyLayout`] document converter and streaming `pipe` / `pipe_tuples` |
//! | [`options`] | [`LayoutOptions`], [`LayoutInput`], and [`DisplayTableFn`] |
//! | [`extensions`] | [`LayoutAttrs`], [`LayoutDocExt`], [`LayoutSpanExt`], and explicit `Vocab` registration |
//! | [`types`] | Neutral [`DocLayout`], [`PageLayout`], [`SpanLayout`], [`SpanRef`], [`TableData`], and [`TableCell`] |

#![deny(unsafe_code)]

// DD:DQ-370 — Bundle root MIT LICENSE in this independent satellite crate archive via include "/LICENSE".

mod docling_adapter;
mod error;
pub mod extensions;
pub mod layout;
pub mod options;
pub mod types;

// DD:DQ-250 — Enroll spacy-layout as an independent MIT satellite crate depending only on spacy-language, spacy-core, and spacy-infra.
// DD:DQ-251 — Expose only neutral Rust types and SpacyError; keep docling types and errors crate-private.
// DD:DQ-252 — Re-export pure-Rust layout and table data models.
// DD:DQ-253 — Re-export LayoutAttrs and explicit Vocab ExtensionRegistry registration helpers.
// DD:DQ-254 — Re-export strongly typed LayoutDocExt and LayoutSpanExt traits.
// DD:DQ-255 — Re-export SpacyLayout, LayoutOptions, and DisplayTableFn.
// DD:DQ-256 — Re-export five-variant LayoutInput.
// DD:DQ-257 — Assemble reading-order Doc, SpanGroup, and stored extensions through SpacyLayout::call.
// DD:DQ-258 — Provide lazy streaming pipe/pipe_tuples and DocBin round-trip preservation.
// DD:DQ-259 — Maintain two-tier offline/optional-PDF verification and root spacy isolation.

pub use extensions::{
    LayoutAttrs, LayoutDocExt, LayoutSpanExt, ensure_layout_extensions, register_layout_extensions,
};
pub use layout::SpacyLayout;
pub use options::{
    DEFAULT_HEADINGS, DEFAULT_SEPARATOR, DEFAULT_TABLE_TEXT, DisplayTableFn, LayoutInput,
    LayoutOptions, TABLE_LABEL,
};
pub use types::{DocLayout, PageLayout, SpanLayout, SpanRef, TableCell, TableData};
