//! Crate-internal error construction helpers mapping LLM failures onto existing
//! [`SpacyError`] variants without exposing internal decision markers (`DQ-3`, `DQ-320`).

use spacy_infra::error::SpacyError;

// DD:DQ-3 — Isolate all external crate error types behind unified SpacyError variants.
// DD:DQ-320 — Reuse existing SpacyError variants with clean English messages free of DD markers.

/// Construct a configuration error.
pub(crate) fn config_err(message: impl Into<String>) -> SpacyError {
    SpacyError::Config(message.into())
}

/// Construct an invalid-input error.
pub(crate) fn invalid_input_err(message: impl Into<String>) -> SpacyError {
    SpacyError::InvalidInput(message.into())
}

/// Construct a serialization error tagged with `format`.
pub(crate) fn ser_err(format: &'static str, message: impl Into<String>) -> SpacyError {
    SpacyError::Serialization {
        format,
        message: message.into(),
    }
}

/// Construct an internal invariant or lock-poisoning error.
pub(crate) fn internal_err(message: impl Into<String>) -> SpacyError {
    SpacyError::Internal(message.into())
}

/// Construct an explicit domain error with a spaCy-style code (for example `E187`).
pub(crate) fn domain_err(code: &'static str, message: impl Into<String>) -> SpacyError {
    SpacyError::domain(code, message.into())
}
