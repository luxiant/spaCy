//! Internal structured diagnostic helpers wrapping the `tracing` facade for `spacy-core`.
//!
//! No `tracing` types or traits are exposed in the public API surface (`DQ-3`, `DQ-59`, `DQ-120`).

// DD:DQ-59 — Reuse approved tracing facade without introducing a subscriber crate.
// DD:DQ-120 — Emit spaCy [W007], [W008], and [W115] warnings behind internal spacy_core::diag.

/// Emit a non-fatal structured warning event aligned with spaCy's `[W###]` warning codes.
pub(crate) fn emit_warning(code: &'static str, message: &str) {
    tracing::warn!(target: "spacy_core", warning_code = code, "[{code}] {message}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_helpers_emit_without_subscriber_and_never_panic() {
        emit_warning("W007", "The model you're using has no word vectors loaded.");
        emit_warning("W008", "Evaluating Doc.similarity based on empty vectors.");
        emit_warning(
            "W115",
            "Skipping Vectors.add: the floret vector table cannot be modified.",
        );
    }
}
