//! Pure safe Rust displaCy visualization crate (`DQ-216`, `DQ-217`, `DQ-218`).
//!
//! Provides `wasm32`-friendly SVG/HTML renderers for dependency parses (`DepRenderer`), named
//! entities (`EntRenderer`), and overlapping spans (`SpanRenderer`) with strict XSS escaping and
//! KB URL scheme sanitization, plus an optional `std::net::TcpListener` local preview server
//! gated behind `#[cfg(not(target_arch = "wasm32"))]`.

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
