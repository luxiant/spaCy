//! Internal diagnostic logging helpers wrapping `tracing` behind crate-private functions (`DQ-59`, `DQ-175`).

// DD:DQ-59 — Isolate tracing facade calls behind internal helper functions.
// DD:DQ-175 — Reuse workspace tracing dependency without exposing tracing types in public signatures.

/// Emit a formatted spaCy `[W###]` diagnostic warning via `tracing::warn!`.
pub(crate) fn emit_warning(code: &str, message: &str) {
    tracing::warn!(target: "spacy_training", code = code, "[{code}] {message}");
}

/// Emit a structured debug trace event for training or evaluation operations.
pub(crate) fn emit_debug(event: &str, detail: &str) {
    tracing::debug!(target: "spacy_training", event = event, "{detail}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_helpers_emit_without_subscriber() {
        emit_warning("W030", "Training diagnostic test warning.");
        emit_debug("training.step", "Evaluated training diagnostic event.");
    }
}
