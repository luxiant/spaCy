//! Deterministic tokenizer special-case token model and registration-time validation (`DQ-65`).

use std::collections::BTreeMap;

use spacy_core::attrs::AttrId;
use spacy_infra::error::{Result, SpacyError};

// DD:DQ-65 — Represent tokenizer exceptions deterministically and enforce strict registration-time validation.

/// Single subtoken specification inside a tokenizer special-case rule.
///
/// `orth` stores the exact surface slice of the subtoken, and `attrs` stores optional
/// extra token-level attributes (only [`AttrId::Norm`] is permitted by tokenizer validation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialCaseToken {
    /// Exact surface substring (`ORTH`) of this subtoken.
    pub orth: String,
    /// Additional token attributes (restricted to [`AttrId::Norm`] by `add_special_case`).
    pub attrs: BTreeMap<AttrId, String>,
}

impl SpecialCaseToken {
    /// Construct a [`SpecialCaseToken`] with explicit `orth` and attribute map.
    #[must_use]
    pub fn new(orth: impl Into<String>, attrs: BTreeMap<AttrId, String>) -> Self {
        Self {
            orth: orth.into(),
            attrs,
        }
    }

    /// Construct a [`SpecialCaseToken`] specifying only `ORTH`.
    #[must_use]
    pub fn orth(orth: impl Into<String>) -> Self {
        Self {
            orth: orth.into(),
            attrs: BTreeMap::new(),
        }
    }

    /// Construct a [`SpecialCaseToken`] specifying `ORTH` and a custom `NORM` value.
    #[must_use]
    pub fn with_norm(orth: impl Into<String>, norm: impl Into<String>) -> Self {
        let mut attrs = BTreeMap::new();
        attrs.insert(AttrId::Norm, norm.into());
        Self {
            orth: orth.into(),
            attrs,
        }
    }

    /// Return the subtoken surface text (`ORTH`).
    #[must_use]
    pub fn orth_str(&self) -> &str {
        &self.orth
    }

    /// Return the additional attributes map.
    #[must_use]
    pub const fn attrs(&self) -> &BTreeMap<AttrId, String> {
        &self.attrs
    }

    /// Return the custom `NORM` override if set.
    #[must_use]
    pub fn norm(&self) -> Option<&str> {
        self.attrs.get(&AttrId::Norm).map(String::as_str)
    }
}

/// Validate a tokenizer special-case rule before mutating tokenizer state.
///
/// - Empty key, empty subtoken list, or `ORTH` concatenation mismatch -> `E997`.
/// - Empty individual subtoken `orth` -> `E031`.
/// - Any attribute in `attrs` other than `AttrId::Norm` -> `E1005`.
pub(crate) fn validate_special_case(key: &str, subtokens: &[SpecialCaseToken]) -> Result<()> {
    if key.is_empty() {
        return Err(SpacyError::domain(
            "E997",
            "Tokenizer special cases are not allowed to modify the text. Special case key cannot be empty.",
        ));
    }
    if subtokens.is_empty() {
        return Err(SpacyError::domain(
            "E997",
            format!(
                "Tokenizer special cases are not allowed to modify the text. This would map '{key}' to '' given empty token attributes."
            ),
        ));
    }

    let mut combined = String::with_capacity(key.len());
    for (idx, sub) in subtokens.iter().enumerate() {
        if sub.orth.is_empty() {
            return Err(SpacyError::domain(
                "E031",
                format!(
                    "Invalid token: empty string ('') at position {idx} in tokenizer exception for '{key}'."
                ),
            ));
        }
        combined.push_str(&sub.orth);
    }

    if combined != key {
        return Err(SpacyError::domain(
            "E997",
            format!(
                "Tokenizer special cases are not allowed to modify the text. This would map '{key}' to '{combined}'."
            ),
        ));
    }

    for sub in subtokens {
        for &attr in sub.attrs.keys() {
            if attr != AttrId::Norm {
                return Err(SpacyError::domain(
                    "E1005",
                    format!(
                        "Unable to set attribute '{}' in tokenizer exception for '{key}'. Tokenizer exceptions are only allowed to specify ORTH and NORM.",
                        attr.as_str()
                    ),
                ));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_case_validation_enforces_e997_e031_e1005() {
        assert!(
            validate_special_case(
                "don't",
                &[
                    SpecialCaseToken::orth("do"),
                    SpecialCaseToken::with_norm("n't", "not"),
                ]
            )
            .is_ok()
        );

        let err_empty_key = validate_special_case("", &[SpecialCaseToken::orth("a")]).unwrap_err();
        assert_eq!(err_empty_key.code(), Some("E997"));

        let err_empty_subs = validate_special_case("a", &[]).unwrap_err();
        assert_eq!(err_empty_subs.code(), Some("E997"));

        let err_empty_orth = validate_special_case(
            "a",
            &[SpecialCaseToken::orth(""), SpecialCaseToken::orth("a")],
        )
        .unwrap_err();
        assert_eq!(err_empty_orth.code(), Some("E031"));

        let err_mismatch = validate_special_case(
            "lorem",
            &[SpecialCaseToken::orth("lo"), SpecialCaseToken::orth("re")],
        )
        .unwrap_err();
        assert_eq!(err_mismatch.code(), Some("E997"));

        let mut bad_attrs = BTreeMap::new();
        bad_attrs.insert(AttrId::Tag, String::from("NN"));
        let err_attr =
            validate_special_case("a", &[SpecialCaseToken::new("a", bad_attrs)]).unwrap_err();
        assert_eq!(err_attr.code(), Some("E1005"));
    }
}
