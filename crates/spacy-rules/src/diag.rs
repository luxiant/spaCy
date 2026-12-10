//! Internal structured diagnostic helpers wrapping the `tracing` facade.
//!
//! No `tracing` types or traits are exposed in the public API surface (`DQ-3`, `DQ-59`, `DQ-85`).

// DD:DQ-59 — Emit structured [W###] warning and debug/trace events through the tracing facade.
// DD:DQ-85 — Keep tracing isolated inside spacy-rules without exposing external types.

/// Emit a non-fatal structured warning event aligned with spaCy's `[W###]` warning codes.
pub(crate) fn emit_warning(code: &'static str, message: &str) {
    tracing::warn!(target: "spacy_rules", warning_code = code, "[{code}] {message}");
}

/// Emit a structured warning event without an upstream `[W###]` code.
pub(crate) fn emit_warning_event(event: &'static str, message: &str) {
    tracing::warn!(target: "spacy_rules", event = event, "{message}");
}

/// Emit a structured debug diagnostic event inside the rules layer.
#[allow(dead_code)]
pub(crate) fn emit_debug(event: &'static str, detail: &str) {
    tracing::debug!(target: "spacy_rules", event = event, "{detail}");
}

/// Emit a structured trace diagnostic event for fine-grained matching paths.
#[allow(dead_code)]
pub(crate) fn emit_trace(event: &'static str, detail: &str) {
    tracing::trace!(target: "spacy_rules", event = event, "{detail}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_helpers_emit_without_subscriber_and_never_panic() {
        emit_warning(
            "W036",
            "The component 'matcher' does not have any patterns defined.",
        );
        emit_debug("matcher.run", "Evaluated matcher rules.");
        emit_trace("kb.lookup", "Resolved alias candidates.");
    }
}
