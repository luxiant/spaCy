//! Flat lexical record layout (`LexemeData`) for `core-1`.
//!
//! Token records are intentionally deferred to `core-2` so they are co-designed
//! with `Doc` ownership.

use spacy_infra::error::{Result, SpacyError};

use crate::attrs::AttrId;
use crate::typedefs::{FlagsT, HashId};

// DD:DQ-31 — Define core-1 LexemeData flat record and 64-bit flag layout; defer TokenC to core-2.

/// Sentinel rank assigned to out-of-vocabulary lexemes (`OOV_RANK = UINT64_MAX` in spaCy).
pub const OOV_RANK: u64 = u64::MAX;

/// Default smoothed log-probability assigned to newly initialized lexemes (`oov_prob = -20.0`).
pub const DEFAULT_OOV_PROB: f32 = -20.0;

/// Empty lexeme record returned for the empty string `""` or hash `0`.
pub const EMPTY_LEXEME: LexemeData = LexemeData {
    flags: 0,
    id: OOV_RANK,
    length: 0,
    orth: 0,
    lower: 0,
    norm: 0,
    shape: 0,
    prefix: 0,
    suffix: 0,
    lang: 0,
    prob: 0.0,
    sentiment: 0.0,
    l2_norm: 0.0,
};

/// Flat copyable record storing a lexeme's precomputed hashes, flags, and scalar attributes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LexemeData {
    /// 64-bit lexical boolean flag bitfield (`1u64 << attr_id` for `1..=63`).
    pub flags: FlagsT,
    /// Sequential rank or word vector row index (`OOV_RANK` when out of vocabulary).
    pub id: u64,
    /// Number of Unicode scalar values (`char`s) in the verbatim orth text.
    pub length: u64,
    /// Hash ID of the verbatim text (`ORTH`).
    pub orth: HashId,
    /// Hash ID of the lowercase form (`LOWER`).
    pub lower: HashId,
    /// Hash ID of the normalized form (`NORM`).
    pub norm: HashId,
    /// Hash ID of the orthographic word shape (`SHAPE`).
    pub shape: HashId,
    /// Hash ID of the prefix substring (`PREFIX`).
    pub prefix: HashId,
    /// Hash ID of the suffix substring (`SUFFIX`).
    pub suffix: HashId,
    /// Hash ID of the vocabulary language code (`LANG`).
    pub lang: HashId,
    /// Smoothed log-probability estimate (`PROB`).
    pub prob: f32,
    /// Scalar sentiment score.
    pub sentiment: f32,
    /// Cached L2 vector norm (`0.0` when no vectors are loaded).
    pub l2_norm: f32,
}

impl Default for LexemeData {
    fn default() -> Self {
        EMPTY_LEXEME
    }
}

impl LexemeData {
    /// Check whether a boolean lexical flag bit is set.
    ///
    /// Returns `false` if `attr` does not correspond to a flag bit (`1..=63`).
    #[must_use]
    pub const fn check_flag(&self, attr: AttrId) -> bool {
        match attr.flag_bit() {
            Some(bit) => (self.flags & bit) != 0,
            None => false,
        }
    }

    /// Set or clear a boolean lexical flag bit.
    ///
    /// Returns [`SpacyError::InvalidInput`] if `attr` is not a boolean flag (`1..=63`).
    pub fn set_flag(&mut self, attr: AttrId, value: bool) -> Result<()> {
        let Some(bit) = attr.flag_bit() else {
            return Err(SpacyError::InvalidInput(format!(
                "attribute '{}' ({}) is not a 64-bit lexical flag",
                attr.as_str(),
                attr.as_u64()
            )));
        };

        if value {
            self.flags |= bit;
        } else {
            self.flags &= !bit;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexeme_data_flag_bit_operations_and_rejection() {
        let mut data = EMPTY_LEXEME;
        assert_eq!(data.id, OOV_RANK);
        assert_eq!(data.orth, 0);
        assert_eq!(data.flags, 0);
        assert!(!data.check_flag(AttrId::IsAlpha));
        assert!(!data.check_flag(AttrId::Orth));

        data.set_flag(AttrId::IsAlpha, true).unwrap();
        data.set_flag(AttrId::IsStop, true).unwrap();
        data.set_flag(AttrId::Flag63, true).unwrap();

        assert!(data.check_flag(AttrId::IsAlpha));
        assert!(data.check_flag(AttrId::IsStop));
        assert!(data.check_flag(AttrId::Flag63));
        assert_eq!(data.flags, (1u64 << 1) | (1u64 << 12) | (1u64 << 63));

        data.set_flag(AttrId::IsStop, false).unwrap();
        assert!(!data.check_flag(AttrId::IsStop));
        assert!(data.check_flag(AttrId::IsAlpha));

        assert!(matches!(
            data.set_flag(AttrId::NullAttr, true),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            data.set_flag(AttrId::Orth, true),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            data.set_flag(AttrId::Pos, false),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
