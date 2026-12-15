//! Crate-internal error conversion helpers mapping external backend errors into [`SpacyError`].
//!
//! Guarantees that no external crate error types (`candle_core`, `tokenizers`, `safetensors`,
//! `hf_hub`) appear in public API signatures and no `Display` string leaks internal ledger markers.

use spacy_infra::error::SpacyError;

// DD:DQ-3 — Isolate external candle, tokenizers, safetensors, and hf-hub errors behind SpacyError.
// DD:DQ-284 — Convert all external backend failures into SpacyError variants without exposing DD markers.

/// Map a `candle_core::Error` into [`SpacyError::Tensor`].
pub(crate) fn map_candle_err(context: &str, err: candle_core::Error) -> SpacyError {
    SpacyError::Tensor(format!("{context}: {err}"))
}

/// Map a `tokenizers::Error` into [`SpacyError::InvalidInput`] or [`SpacyError::Serialization`].
pub(crate) fn map_tokenizer_err(context: &str, err: tokenizers::Error) -> SpacyError {
    SpacyError::InvalidInput(format!("{context}: {err}"))
}

/// Map a `tokenizers::Error` during serialization/deserialization into [`SpacyError::Serialization`].
pub(crate) fn map_tokenizer_serde_err(context: &str, err: tokenizers::Error) -> SpacyError {
    SpacyError::Serialization {
        format: "tokenizer_json",
        message: format!("{context}: {err}"),
    }
}

/// Map a `safetensors::SafeTensorError` into [`SpacyError::Serialization`].
pub(crate) fn map_safetensors_err(context: &str, err: safetensors::SafeTensorError) -> SpacyError {
    SpacyError::Serialization {
        format: "safetensors",
        message: format!("{context}: {err}"),
    }
}

/// Map an `hf_hub` error into [`SpacyError::Io`] or [`SpacyError::InvalidInput`].
#[cfg(feature = "hub")]
pub(crate) fn map_hub_err(context: &str, err: hf_hub::api::sync::ApiError) -> SpacyError {
    SpacyError::InvalidInput(format!("{context}: {err}"))
}

/// Validate that all `f32` values in `slice` are finite (neither NaN nor infinite).
pub(crate) fn ensure_all_finite_f32(
    context: &str,
    slice: &[f32],
) -> spacy_infra::error::Result<()> {
    for (idx, &val) in slice.iter().enumerate() {
        if !val.is_finite() {
            return Err(SpacyError::Tensor(format!(
                "{context}: non-finite float value {val} at flat index {idx}"
            )));
        }
    }
    Ok(())
}
