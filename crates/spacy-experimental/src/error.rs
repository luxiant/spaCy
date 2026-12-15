//! Neutral error construction helpers backed by [`spacy_infra::error::SpacyError`] (`DQ-261`).

use spacy_infra::error::{Result, SpacyError};

// DD:DQ-261 — Reuse unified SpacyError without exposing external types or DD markers in Display output.

/// Build an [`SpacyError::InvalidInput`] for an invalid experimental component parameter.
#[must_use]
pub fn invalid_param(component: &str, detail: impl std::fmt::Display) -> SpacyError {
    SpacyError::InvalidInput(format!("{component}: {detail}"))
}

/// Validate that a threshold is finite and within `[0.0, 1.0]`.
pub fn validate_unit_threshold(component: &str, threshold: f32) -> Result<f32> {
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(invalid_param(
            component,
            format!("threshold must be finite and in [0.0, 1.0], got {threshold}"),
        ));
    }
    Ok(threshold)
}
