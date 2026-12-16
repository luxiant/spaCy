//! Crate-internal `tracing` diagnostic helpers isolating logging facades from the public API.

// DD:DQ-3 — Keep tracing subscriber details private to the satellite crate.
// DD:DQ-320 — Emit structured diagnostics via tracing without stdout/stderr side effects.

/// Emit a structured warning diagnostic for `spacy-llm`.
pub(crate) fn warn_llm(context: &str, message: &str) {
    tracing::warn!(target: "spacy_llm", context = context, "{message}");
}

/// Emit a structured debug diagnostic for `spacy-llm`.
pub(crate) fn debug_llm(context: &str, message: &str) {
    tracing::debug!(target: "spacy_llm", context = context, "{message}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_helpers_emit_without_subscriber_and_never_panic() {
        warn_llm("test", "warning diagnostic smoke test");
        debug_llm("test", "debug diagnostic smoke test");
    }
}
