//! Internal diagnostic logging helpers wrapping `tracing` behind crate-private functions (`DQ-59`, `DQ-125`).

// DD:DQ-59 — Isolate tracing facade calls behind internal helper functions.
// DD:DQ-125 — Reuse workspace tracing dependency without adding subscriber crates.

/// Emit a formatted spaCy `[W###]` diagnostic warning via `tracing::warn!`.
#[allow(dead_code)]
pub(crate) fn emit_warning(code: &str, message: &str) {
    tracing::warn!(target: "spacy_ml", code = code, "[{code}] {message}");
}

/// Emit a structured debug trace event for ML model or pipeline operations.
#[allow(dead_code)]
pub(crate) fn emit_debug(event: &str, detail: &str) {
    tracing::debug!(target: "spacy_ml", event = event, "{detail}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_helpers_emit_without_subscriber() {
        emit_warning("W095", "ML component diagnostic test warning.");
        emit_debug("ml.forward", "Evaluated model forward pass.");
    }
}
