//! Built-in serializable string normalizers and non-serializable custom normalizer wrappers
//! (`DQ-322`).

use std::fmt;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_infra::error::Result;

use crate::error::ser_err;
use crate::ty::Normalizer;

// DD:DQ-322 — Provide serializable BuiltinNormalizer variants plus non-serializable Custom normalizer rejecting serialization explicitly.

/// Serializable built-in text normalizers for task labels and parsed outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BuiltinNormalizer {
    /// Trim leading and trailing whitespace (`spacy.StripNormalizer.v1`).
    Strip,
    /// Convert characters to lowercase without trimming whitespace.
    Lowercase,
    /// Trim whitespace and convert to lowercase (`spacy.LowercaseNormalizer.v1` upstream parity).
    #[default]
    StripAndLowercase,
    /// Return input unchanged.
    Identity,
}

impl BuiltinNormalizer {
    /// Return the stable identifier for this built-in normalizer.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Strip => "spacy.StripNormalizer.v1",
            Self::Lowercase => "spacy.LowercaseOnlyNormalizer.v1",
            Self::StripAndLowercase => "spacy.LowercaseNormalizer.v1",
            Self::Identity => "spacy.IdentityNormalizer.v1",
        }
    }

    /// Normalize `value` according to this built-in strategy.
    #[must_use]
    pub fn normalize(self, value: &str) -> String {
        match self {
            Self::Strip => value.trim().to_string(),
            Self::Lowercase => value.to_lowercase(),
            Self::StripAndLowercase => value.trim().to_lowercase(),
            Self::Identity => value.to_string(),
        }
    }
}

impl Normalizer for BuiltinNormalizer {
    fn name(&self) -> &str {
        BuiltinNormalizer::name(*self)
    }

    fn normalize(&self, value: &str) -> String {
        BuiltinNormalizer::normalize(*self, value)
    }
}

/// Unified normalizer handle supporting serializable built-ins and non-serializable custom hooks.
#[derive(Clone)]
pub enum NormalizerKind {
    /// Serializable built-in normalizer.
    Builtin(BuiltinNormalizer),
    /// Non-serializable custom Rust normalizer; serialization returns [`spacy_infra::error::SpacyError::Serialization`].
    Custom(Arc<dyn Normalizer>),
}

impl Default for NormalizerKind {
    fn default() -> Self {
        Self::Builtin(BuiltinNormalizer::StripAndLowercase)
    }
}

impl fmt::Debug for NormalizerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Builtin(b) => f.debug_tuple("Builtin").field(b).finish(),
            Self::Custom(c) => f.debug_tuple("Custom").field(&c.name()).finish(),
        }
    }
}

impl NormalizerKind {
    /// Construct a custom non-serializable normalizer from any [`Normalizer`] implementation.
    #[must_use]
    pub fn custom<N: Normalizer + 'static>(normalizer: N) -> Self {
        Self::Custom(Arc::new(normalizer))
    }

    /// Return `true` when this normalizer can be serialized.
    #[must_use]
    pub fn is_serializable(&self) -> bool {
        matches!(self, Self::Builtin(_))
    }

    /// Return the built-in variant for serialization, or [`spacy_infra::error::SpacyError::Serialization`]
    /// when `self` is [`NormalizerKind::Custom`].
    pub fn as_serializable_builtin(&self) -> Result<BuiltinNormalizer> {
        match self {
            Self::Builtin(b) => Ok(*b),
            Self::Custom(c) => Err(ser_err(
                "msgpack",
                format!(
                    "cannot serialize custom non-serializable normalizer '{}'",
                    c.name()
                ),
            )),
        }
    }

    /// Return the normalizer name.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Builtin(b) => b.name(),
            Self::Custom(c) => c.name(),
        }
    }

    /// Normalize `value`.
    #[must_use]
    pub fn normalize(&self, value: &str) -> String {
        match self {
            Self::Builtin(b) => b.normalize(value),
            Self::Custom(c) => c.normalize(value),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ReverseNorm;
    impl Normalizer for ReverseNorm {
        fn name(&self) -> &str {
            "reverse"
        }
        fn normalize(&self, value: &str) -> String {
            value.chars().rev().collect()
        }
    }

    #[test]
    fn builtin_and_custom_normalizers_behave_as_specified() {
        assert_eq!(BuiltinNormalizer::Strip.normalize("  Org \n"), "Org");
        assert_eq!(BuiltinNormalizer::Lowercase.normalize("  Org "), "  org ");
        assert_eq!(
            BuiltinNormalizer::StripAndLowercase.normalize("  Org \t"),
            "org"
        );
        assert_eq!(BuiltinNormalizer::Identity.normalize("  Org "), "  Org ");

        let custom = NormalizerKind::custom(ReverseNorm);
        assert_eq!(custom.normalize("abc"), "cba");
        assert!(!custom.is_serializable());
        assert!(custom.as_serializable_builtin().is_err());
    }
}
