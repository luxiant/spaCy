//! Internal `tracing` diagnostic helpers keeping `tracing` types out of the public API (`DQ-261`).

// DD:DQ-261 — Isolate tracing macros behind crate-private helpers matching workspace conventions.

/// Emit a structured spaCy warning without panicking when no tracing subscriber is installed.
#[allow(dead_code)]
pub(crate) fn emit_warning(code: &str, message: &str) {
    tracing::warn!(target: "spacy_experimental", code = code, "[{code}] {message}");
}
