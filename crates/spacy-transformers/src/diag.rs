//! Internal structured diagnostic helpers wrapping `tracing` for `spacy-transformers`.
//!
//! No `tracing` types or traits appear in the public API surface (`DQ-3`, `DQ-288`).

// DD:DQ-3 — Isolate tracing facade behind crate-internal diagnostic helpers.
// DD:DQ-288 — Emit structured truncation warnings via spacy_transformers::diag.

/// Emit a structured warning event when a subword sequence is truncated.
pub(crate) fn warn_truncation(original_len: usize, max_length: usize, sequence_index: usize) {
    tracing::warn!(
        target: "spacy_transformers",
        warning_code = "W_TRF_TRUNCATE",
        sequence_index,
        original_len,
        max_length,
        "Subword sequence {sequence_index} of length {original_len} exceeded max_length {max_length} and was right-truncated."
    );
}

/// Emit a general non-fatal diagnostic warning with a static warning code.
#[allow(dead_code)]
pub(crate) fn emit_warning(code: &'static str, message: &str) {
    tracing::warn!(
        target: "spacy_transformers",
        warning_code = code,
        "[{code}] {message}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_helpers_emit_without_subscriber_and_never_panic() {
        warn_truncation(600, 512, 0);
        emit_warning("W_TRF_TEST", "diagnostic smoke check");
    }
}
