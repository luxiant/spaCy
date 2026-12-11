//! Internal structured diagnostic helpers (`[W###]` warnings) for `spacy-displacy`.
//!
//! Uses only the `tracing` facade without exposing external types (`DQ-3`, `DQ-59`, `DQ-216`).

// DD:DQ-59 — Emit structured [W###] warnings through the tracing facade without adding subscribers.
// DD:DQ-216 — Keep spacy-displacy diagnostics wasm32-compatible and free of OS/IO dependencies.

/// Emit a formatted `[W###]` warning via `tracing::warn!`.
pub(crate) fn emit_warning(code: &'static str, message: &str) {
    tracing::warn!(target: "spacy_displacy", warning_code = code, "[{code}] {message}");
}
