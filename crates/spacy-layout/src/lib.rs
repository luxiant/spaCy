//! Independent MIT document layout preprocessing satellite crate (`spacy-layout`).
//!
//! Converts structured documents through an isolated internal `docling` adapter and
//! builds lossless [`spacy_core::Doc`] instances annotated with layout span groups,
//! top-left page/bounding-box metadata, heading references, Markdown exports, and
//! pure-Rust [`TableData`] structures.

#![deny(unsafe_code)]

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
