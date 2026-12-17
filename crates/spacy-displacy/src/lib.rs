//! Pure safe Rust displaCy SVG and HTML visualizer with a bounded local
//! HTTP/1.1 preview server for `spacy-resf`.
//!
//! Renders dependency trees ([`DepRenderer`]), named entities ([`EntRenderer`]),
//! and overlapping span groups ([`SpanRenderer`]) with strict XSS escaping and
//! knowledge-base URL scheme sanitization. Core renderers compile cleanly on
//! `wasm32-unknown-unknown`; the local `std::net::TcpListener` preview server
//! (`serve`) is gated behind `#[cfg(not(target_arch = "wasm32"))]`.
//!
//! # Quick Start
//!
//! ```rust
//! use std::sync::Arc;
//! use spacy_core::{Doc, SetEntsDefault, SpanRecord, Vocab};
//! use spacy_displacy::{DisplacyStyle, RenderOptions, render_doc};
//!
//! # fn main() -> spacy_infra::error::Result<()> {
//! let vocab = Arc::new(Vocab::new());
//! let mut doc = Doc::from_words(Arc::clone(&vocab), &["Apple", "grew"], None)?;
//! let org = vocab.strings().add("ORG")?;
//! doc.set_ents(&[SpanRecord::with_label(0, 1, org)], SetEntsDefault::Outside)?;
//!
//! let html = render_doc(&doc, DisplacyStyle::Ent, &RenderOptions::default())?;
//! assert!(html.contains("Apple"));
//! assert!(html.contains("ORG"));
//! # Ok(())
//! # }
//! ```
//!
//! # Module Navigation
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`render`] | Top-level [`render_doc`], [`render_docs`], [`render_span`], [`render_manual`], [`DisplacyStyle`], and [`RenderOptions`] |
//! | [`dep`] | Dependency parse SVG renderer ([`DepRenderer`], [`parse_deps`]) |
//! | [`ent`] | Named entity HTML renderer ([`EntRenderer`], [`parse_ents`]) |
//! | [`span`] | Overlapping token-span HTML renderer ([`SpanRenderer`], [`parse_spans`]) |
//! | [`escape`] | Strict HTML/SVG XSS escaping, URL sanitization, and template minification |
//! | `serve` *(non-`wasm32`)* | Bounded loopback HTTP/1.1 preview server (`serve`, `serve_manual`, `DisplacyServer`) |

#![deny(unsafe_code)]

// DD:DQ-216 — Isolate spacy-displacy as a lightweight crate depending only on spacy-core and spacy-infra, gating serve behind not(wasm32).
// DD:DQ-217 — Export DisplacyStyle, RenderOptions, ManualRenderData, 3 renderers, and render_* entry points with XSS escaping.
// DD:DQ-218 — Export dependency-free TcpListener serve / serve_manual / DisplacyServer under not(wasm32).
// DD:F-2 — Keep public exports free of external crate types.

pub mod dep;
pub(crate) mod diag;
pub mod ent;
pub mod escape;
pub mod render;
#[cfg(not(target_arch = "wasm32"))]
pub mod serve;
pub mod span;
pub(crate) mod templates;

pub use dep::{DepRenderer, parse_deps};
pub use ent::{EntRenderer, parse_ents};
pub use escape::{escape_html, minify_html, sanitize_kb_url};
pub use render::{
    DEFAULT_DIR, DEFAULT_ENTITY_COLOR, DEFAULT_LABEL_COLORS, DEFAULT_LANG, DisplacyStyle,
    DocSettings, ManualDepArc, ManualDepData, ManualDepWord, ManualEntData, ManualEntSpan,
    ManualRenderData, ManualSpanData, ManualSpanItem, RenderOptions, render_doc, render_docs,
    render_manual, render_manual_json, render_span,
};
#[cfg(not(target_arch = "wasm32"))]
pub use serve::{
    DEFAULT_SERVE_HOST, DEFAULT_SERVE_PORT, DisplacyServer, MAX_CONCURRENT_CONNECTIONS,
    MAX_REQUEST_HEADER_BYTES, SOCKET_READ_TIMEOUT, SOCKET_WRITE_TIMEOUT, ServeOptions, serve,
    serve_manual,
};
pub use span::{SpanRenderer, parse_spans};
