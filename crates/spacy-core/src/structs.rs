//! Flat lexical and token record layouts (`LexemeData`, `TokenData`).

use spacy_infra::error::{Result, SpacyError};

use crate::attrs::AttrId;
use crate::parts_of_speech::Pos;
use crate::typedefs::{FlagsT, HashId};

// DD:DQ-31 — Define LexemeData flat record and 64-bit flag layout matching spaCy.
// DD:DQ-43 — Embed a Copy LexemeData snapshot directly inside TokenData for lock-free reads.
// DD:DQ-44 — Store both Unicode char offset (idx) and UTF-8 byte offsets on TokenData.
// DD:DQ-46 — Represent head as relative offset and sent_start as three-state i8 on TokenData.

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

/// Entity IOB code indicating unset / missing entity information (`""`).
pub const ENT_IOB_UNSET: u8 = 0;

/// Entity IOB code indicating a token inside a named entity (`"I"`).
pub const ENT_IOB_INSIDE: u8 = 1;

/// Entity IOB code indicating a token outside any named entity (`"O"`).
pub const ENT_IOB_OUTSIDE: u8 = 2;

/// Entity IOB code indicating the beginning token of a named entity (`"B"`).
pub const ENT_IOB_BEGIN: u8 = 3;

/// Sentence start state indicating unset / unknown sentence boundary (`None`).
pub const SENT_START_UNSET: i8 = 0;

/// Sentence start state indicating the token starts a sentence (`Some(true)`).
pub const SENT_START_TRUE: i8 = 1;

/// Sentence start state indicating the token does not start a sentence (`Some(false)`).
pub const SENT_START_FALSE: i8 = -1;

/// Convert a raw spaCy entity IOB integer (`0..=3`) to its canonical string form.
#[must_use]
pub const fn ent_iob_to_str(iob: u8) -> Option<&'static str> {
    match iob {
        ENT_IOB_UNSET => Some(""),
        ENT_IOB_INSIDE => Some("I"),
        ENT_IOB_OUTSIDE => Some("O"),
        ENT_IOB_BEGIN => Some("B"),
        _ => None,
    }
}

/// Parse a canonical entity IOB string (`""`, `"I"`, `"O"`, `"B"`) into its integer code.
pub fn ent_iob_from_str(s: &str) -> Result<u8> {
    match s {
        "" => Ok(ENT_IOB_UNSET),
        "I" => Ok(ENT_IOB_INSIDE),
        "O" => Ok(ENT_IOB_OUTSIDE),
        "B" => Ok(ENT_IOB_BEGIN),
        _ => Err(SpacyError::domain(
            "E982",
            format!("Invalid entity IOB string '{s}'. Expected one of: '', 'I', 'O', 'B'."),
        )),
    }
}

/// Validate a raw entity IOB integer code (`0..=3`).
pub fn validate_ent_iob(iob: u8) -> Result<u8> {
    if iob <= ENT_IOB_BEGIN {
        Ok(iob)
    } else {
        Err(SpacyError::domain(
            "E982",
            format!("Invalid entity IOB code '{iob}'. Expected integer in 0..=3."),
        ))
    }
}

/// Convert a three-state `sent_start` integer (`0`, `1`, `-1`) into `Option<bool>`.
#[must_use]
pub const fn sent_start_to_option(val: i8) -> Option<bool> {
    if val > 0 {
        Some(true)
    } else if val < 0 {
        Some(false)
    } else {
        None
    }
}

/// Convert `Option<bool>` into the three-state `sent_start` integer (`0`, `1`, `-1`).
#[must_use]
pub const fn sent_start_from_option(val: Option<bool>) -> i8 {
    match val {
        Some(true) => SENT_START_TRUE,
        Some(false) => SENT_START_FALSE,
        None => SENT_START_UNSET,
    }
}

/// Flat copyable per-token record stored contiguously inside [`crate::tokens::Doc`].
///
/// Embeds a snapshot copy of [`LexemeData`] so lexical attributes can be read in O(1)
/// without acquiring `Vocab` locks, alongside dual Unicode char (`idx`) and UTF-8 byte
/// offsets and contextual linguistic annotations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenData {
    /// Embedded snapshot of the token's lexical entry.
    pub lex: LexemeData,
    /// Whether this token is followed by a single ASCII space (`' '`) in `Doc::text`.
    pub spacy: bool,
    /// Unicode scalar (`char`) offset of this token within `Doc::text`.
    pub idx: usize,
    /// UTF-8 byte offset of this token's start within `Doc::text`.
    pub byte_idx: usize,
    /// UTF-8 byte length of this token's verbatim text.
    pub byte_len: usize,
    /// UTF-8 byte length of this token's trailing whitespace (`1` if `spacy`, else `0`).
    pub ws_byte_len: usize,
    /// Number of immediate left dependency children.
    pub l_kids: u32,
    /// Number of immediate right dependency children.
    pub r_kids: u32,
    /// Token index of the leftmost token in this token's dependency subtree.
    pub l_edge: u32,
    /// Token index of the rightmost token in this token's dependency subtree.
    pub r_edge: u32,
    /// Three-state sentence start marker (`0` = unset, `1` = start, `-1` = non-start).
    pub sent_start: i8,
    /// Relative index offset to the token's syntactic head (`0` = self / root).
    pub head: i32,
    /// Interned dependency relation label hash (`0` = unset).
    pub dep: HashId,
    /// Interned fine-grained part-of-speech tag hash (`0` = unset).
    pub tag: HashId,
    /// Closed Universal Dependencies coarse part-of-speech tag.
    pub pos: Pos,
    /// Interned normalized UD morphological analysis hash (`0` = unset).
    pub morph: HashId,
    /// Interned lemmatized base form hash (`0` = unset).
    pub lemma: HashId,
    /// Token-level normalized form hash (`0` = unset, falls back to `lex.norm`).
    pub norm: HashId,
    /// Entity IOB boundary tag (`0` = `""`, `1` = `"I"`, `2` = `"O"`, `3` = `"B"`).
    pub ent_iob: u8,
    /// Interned named entity type label hash (`0` = unset).
    pub ent_type: HashId,
    /// Interned entity identifier hash (`0` = unset).
    pub ent_id: HashId,
    /// Interned knowledge base entity identifier hash (`0` = unset).
    pub ent_kb_id: HashId,
}

impl TokenData {
    /// Construct a new unannotated `TokenData` at position `token_idx` from a [`LexemeData`] snapshot.
    #[must_use]
    pub const fn from_lexeme(
        lex: LexemeData,
        spacy: bool,
        idx: usize,
        byte_idx: usize,
        byte_len: usize,
        ws_byte_len: usize,
        token_idx: usize,
    ) -> Self {
        let edge = token_idx as u32;
        Self {
            lex,
            spacy,
            idx,
            byte_idx,
            byte_len,
            ws_byte_len,
            l_kids: 0,
            r_kids: 0,
            l_edge: edge,
            r_edge: edge,
            sent_start: SENT_START_UNSET,
            head: 0,
            dep: 0,
            tag: 0,
            pos: Pos::NoTag,
            morph: 0,
            lemma: 0,
            norm: 0,
            ent_iob: ENT_IOB_UNSET,
            ent_type: 0,
            ent_id: 0,
            ent_kb_id: 0,
        }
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

    #[test]
    fn token_data_defaults_and_iob_sent_start_helpers() {
        let td = TokenData::from_lexeme(EMPTY_LEXEME, true, 5, 7, 3, 1, 2);
        assert_eq!(td.lex, EMPTY_LEXEME);
        assert!(td.spacy);
        assert_eq!(td.idx, 5);
        assert_eq!(td.byte_idx, 7);
        assert_eq!(td.byte_len, 3);
        assert_eq!(td.ws_byte_len, 1);
        assert_eq!(td.l_edge, 2);
        assert_eq!(td.r_edge, 2);
        assert_eq!(td.head, 0);
        assert_eq!(td.pos, Pos::NoTag);
        assert_eq!(td.sent_start, SENT_START_UNSET);
        assert_eq!(td.ent_iob, ENT_IOB_UNSET);

        assert_eq!(ent_iob_to_str(0), Some(""));
        assert_eq!(ent_iob_to_str(1), Some("I"));
        assert_eq!(ent_iob_to_str(2), Some("O"));
        assert_eq!(ent_iob_to_str(3), Some("B"));
        assert_eq!(ent_iob_to_str(4), None);

        assert_eq!(ent_iob_from_str("").unwrap(), ENT_IOB_UNSET);
        assert_eq!(ent_iob_from_str("I").unwrap(), ENT_IOB_INSIDE);
        assert_eq!(ent_iob_from_str("O").unwrap(), ENT_IOB_OUTSIDE);
        assert_eq!(ent_iob_from_str("B").unwrap(), ENT_IOB_BEGIN);
        assert_eq!(ent_iob_from_str("X").unwrap_err().code(), Some("E982"));
        assert_eq!(validate_ent_iob(4).unwrap_err().code(), Some("E982"));

        assert_eq!(sent_start_to_option(0), None);
        assert_eq!(sent_start_to_option(1), Some(true));
        assert_eq!(sent_start_to_option(-1), Some(false));
        assert_eq!(sent_start_from_option(None), 0);
        assert_eq!(sent_start_from_option(Some(true)), 1);
        assert_eq!(sent_start_from_option(Some(false)), -1);
    }
}
