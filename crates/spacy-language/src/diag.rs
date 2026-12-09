//! Internal structured diagnostic helpers wrapping the `tracing` facade.
//!
//! No `tracing` types or traits are exposed in the public API surface (`DQ-3`, `DQ-59`).

// DD:DQ-59 — Emit structured [W###] warning and debug/trace events through the tracing facade.
// DD:O-2 — Consume deferred tracing structured logging in Layer 4 without subscriber lock-in.

/// Emit a non-fatal structured warning event aligned with spaCy's `[W###]` warning codes.
#[allow(dead_code)] // Ready for language-2 pipeline warnings (W036, W113, W119, W123, W127).
pub(crate) fn emit_warning(code: &'static str, message: &str) {
    tracing::warn!(target: "spacy_language", warning_code = code, "[{code}] {message}");
}

/// Emit a structured debug diagnostic event inside the language/tokenizer layer.
pub(crate) fn emit_debug(event: &'static str, detail: &str) {
    tracing::debug!(target: "spacy_language", event = event, "{detail}");
}

/// Emit a structured trace diagnostic event for fine-grained execution paths.
pub(crate) fn emit_trace(event: &'static str, detail: &str) {
    tracing::trace!(target: "spacy_language", event = event, "{detail}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_helpers_emit_without_subscriber_and_never_panic() {
        emit_warning(
            "W036",
            "The component 'demo' does not have any patterns defined.",
        );
        emit_debug("tokenizer.cache_clear", "Cleared internal tokenizer cache.");
        emit_trace("tokenizer.segment", "Segmented input chunk.");
    }
}
