//! Snapshot vocabulary entry (`Lexeme`) pairing a copied [`LexemeData`] with [`Arc<StringStore>`].

use std::sync::Arc;

use spacy_infra::error::Result;

use crate::attrs::AttrId;
use crate::strings::StringStore;
use crate::structs::{LexemeData, OOV_RANK};
use crate::typedefs::{FlagsT, HashId};

// DD:DQ-35 — Model Lexeme as a lock-free snapshot pairing LexemeData with Arc<StringStore>.

/// A word-type entry in a [`crate::vocab::Vocab`], independent of document context.
///
/// `Lexeme` holds a copy of [`LexemeData`] alongside a shared [`Arc<StringStore>`],
/// allowing lock-free concurrent inspection across threads. Mutations to vocabulary
/// state go through explicit update methods on [`crate::vocab::Vocab`].
#[derive(Debug, Clone)]
pub struct Lexeme {
    data: LexemeData,
    strings: Arc<StringStore>,
}

impl Lexeme {
    /// Construct a `Lexeme` snapshot from raw [`LexemeData`] and a shared [`StringStore`].
    #[must_use]
    pub fn new(data: LexemeData, strings: Arc<StringStore>) -> Self {
        Self { data, strings }
    }

    /// Return a reference to the underlying [`LexemeData`] snapshot.
    #[must_use]
    pub const fn data(&self) -> &LexemeData {
        &self.data
    }

    /// Return the verbatim text hash (`ORTH`).
    #[must_use]
    pub const fn orth(&self) -> HashId {
        self.data.orth
    }

    /// Resolve the verbatim text string (`ORTH_`) from the shared [`StringStore`].
    pub fn orth_(&self) -> Result<Arc<str>> {
        self.strings.get(self.data.orth)
    }

    /// Alias for [`Self::orth_`], matching Python spaCy's `Lexeme.text`.
    pub fn text(&self) -> Result<Arc<str>> {
        self.orth_()
    }

    /// Return the lowercase form hash (`LOWER`).
    #[must_use]
    pub const fn lower(&self) -> HashId {
        self.data.lower
    }

    /// Resolve the lowercase string (`LOWER_`).
    pub fn lower_(&self) -> Result<Arc<str>> {
        self.strings.get(self.data.lower)
    }

    /// Return the normalized form hash (`NORM`).
    #[must_use]
    pub const fn norm(&self) -> HashId {
        self.data.norm
    }

    /// Resolve the normalized string (`NORM_`).
    pub fn norm_(&self) -> Result<Arc<str>> {
        self.strings.get(self.data.norm)
    }

    /// Return the orthographic shape hash (`SHAPE`).
    #[must_use]
    pub const fn shape(&self) -> HashId {
        self.data.shape
    }

    /// Resolve the orthographic shape string (`SHAPE_`).
    pub fn shape_(&self) -> Result<Arc<str>> {
        self.strings.get(self.data.shape)
    }

    /// Return the prefix hash (`PREFIX`).
    #[must_use]
    pub const fn prefix(&self) -> HashId {
        self.data.prefix
    }

    /// Resolve the prefix string (`PREFIX_`).
    pub fn prefix_(&self) -> Result<Arc<str>> {
        self.strings.get(self.data.prefix)
    }

    /// Return the suffix hash (`SUFFIX`).
    #[must_use]
    pub const fn suffix(&self) -> HashId {
        self.data.suffix
    }

    /// Resolve the suffix string (`SUFFIX_`).
    pub fn suffix_(&self) -> Result<Arc<str>> {
        self.strings.get(self.data.suffix)
    }

    /// Return the language code hash (`LANG`).
    #[must_use]
    pub const fn lang(&self) -> HashId {
        self.data.lang
    }

    /// Resolve the language code string (`LANG_`).
    pub fn lang_(&self) -> Result<Arc<str>> {
        self.strings.get(self.data.lang)
    }

    /// Return the lexical rank / vector row index (`OOV_RANK` when out of vocabulary).
    #[must_use]
    pub const fn rank(&self) -> u64 {
        self.data.id
    }

    /// Return the number of Unicode characters in the lexeme's verbatim text.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.length as usize
    }

    /// Return `true` if the lexeme has zero characters.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.length == 0
    }

    /// Return the smoothed log-probability estimate (`PROB`).
    #[must_use]
    pub const fn prob(&self) -> f32 {
        self.data.prob
    }

    /// Return the scalar sentiment score.
    #[must_use]
    pub const fn sentiment(&self) -> f32 {
        self.data.sentiment
    }

    /// Return the cached L2 norm of the word vector.
    #[must_use]
    pub const fn l2_norm(&self) -> f32 {
        self.data.l2_norm
    }

    /// Return the raw 64-bit lexical flags bitfield.
    #[must_use]
    pub const fn flags(&self) -> FlagsT {
        self.data.flags
    }

    /// Check whether the given boolean lexical flag attribute is set.
    #[must_use]
    pub const fn check_flag(&self, attr: AttrId) -> bool {
        self.data.check_flag(attr)
    }

    /// Return `true` if the lexeme consists exclusively of alphabetic characters.
    #[must_use]
    pub const fn is_alpha(&self) -> bool {
        self.check_flag(AttrId::IsAlpha)
    }

    /// Return `true` if the lexeme consists exclusively of ASCII characters.
    #[must_use]
    pub const fn is_ascii(&self) -> bool {
        self.check_flag(AttrId::IsAscii)
    }

    /// Return `true` if the lexeme consists exclusively of digits.
    #[must_use]
    pub const fn is_digit(&self) -> bool {
        self.check_flag(AttrId::IsDigit)
    }

    /// Return `true` if the lexeme is lowercase.
    #[must_use]
    pub const fn is_lower(&self) -> bool {
        self.check_flag(AttrId::IsLower)
    }

    /// Return `true` if the lexeme is uppercase.
    #[must_use]
    pub const fn is_upper(&self) -> bool {
        self.check_flag(AttrId::IsUpper)
    }

    /// Return `true` if the lexeme is titlecase.
    #[must_use]
    pub const fn is_title(&self) -> bool {
        self.check_flag(AttrId::IsTitle)
    }

    /// Return `true` if the lexeme is punctuation.
    #[must_use]
    pub const fn is_punct(&self) -> bool {
        self.check_flag(AttrId::IsPunct)
    }

    /// Return `true` if the lexeme consists of whitespace.
    #[must_use]
    pub const fn is_space(&self) -> bool {
        self.check_flag(AttrId::IsSpace)
    }

    /// Return `true` if the lexeme is a bracket character.
    #[must_use]
    pub const fn is_bracket(&self) -> bool {
        self.check_flag(AttrId::IsBracket)
    }

    /// Return `true` if the lexeme is a quotation mark.
    #[must_use]
    pub const fn is_quote(&self) -> bool {
        self.check_flag(AttrId::IsQuote)
    }

    /// Return `true` if the lexeme is left punctuation.
    #[must_use]
    pub const fn is_left_punct(&self) -> bool {
        self.check_flag(AttrId::IsLeftPunct)
    }

    /// Return `true` if the lexeme is right punctuation.
    #[must_use]
    pub const fn is_right_punct(&self) -> bool {
        self.check_flag(AttrId::IsRightPunct)
    }

    /// Return `true` if the lexeme is a currency symbol.
    #[must_use]
    pub const fn is_currency(&self) -> bool {
        self.check_flag(AttrId::IsCurrency)
    }

    /// Return `true` if the lexeme resembles a URL.
    #[must_use]
    pub const fn like_url(&self) -> bool {
        self.check_flag(AttrId::LikeUrl)
    }

    /// Return `true` if the lexeme resembles a number.
    #[must_use]
    pub const fn like_num(&self) -> bool {
        self.check_flag(AttrId::LikeNum)
    }

    /// Return `true` if the lexeme resembles an email address.
    #[must_use]
    pub const fn like_email(&self) -> bool {
        self.check_flag(AttrId::LikeEmail)
    }

    /// Return `true` if the lexeme has no associated word vector (`data.id == OOV_RANK`).
    #[must_use]
    pub const fn is_oov(&self) -> bool {
        self.data.id == OOV_RANK
    }

    /// Return `true` if the lexeme is marked as a stop word.
    #[must_use]
    pub const fn is_stop(&self) -> bool {
        self.check_flag(AttrId::IsStop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structs::DEFAULT_OOV_PROB;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn lexeme_is_send_and_sync() {
        assert_send_sync::<Lexeme>();
    }

    #[test]
    fn lexeme_snapshot_resolves_strings_and_flags() {
        let strings = Arc::new(StringStore::new());
        let orth = strings.add("Apple").unwrap();
        let lower = strings.add("apple").unwrap();
        let shape = strings.add("Xxxxx").unwrap();
        let prefix = strings.add("A").unwrap();
        let suffix = strings.add("ple").unwrap();
        let lang = strings.add("en").unwrap();

        let mut data = LexemeData {
            flags: 0,
            id: OOV_RANK,
            length: 5,
            orth,
            lower,
            norm: lower,
            shape,
            prefix,
            suffix,
            lang,
            prob: DEFAULT_OOV_PROB,
            sentiment: 0.25,
            l2_norm: 0.0,
        };
        data.set_flag(AttrId::IsAlpha, true).unwrap();
        data.set_flag(AttrId::IsAscii, true).unwrap();
        data.set_flag(AttrId::IsTitle, true).unwrap();

        let lex = Lexeme::new(data, Arc::clone(&strings));
        assert_eq!(lex.orth(), orth);
        assert_eq!(lex.orth_().unwrap().as_ref(), "Apple");
        assert_eq!(lex.text().unwrap().as_ref(), "Apple");
        assert_eq!(lex.lower_().unwrap().as_ref(), "apple");
        assert_eq!(lex.norm_().unwrap().as_ref(), "apple");
        assert_eq!(lex.shape_().unwrap().as_ref(), "Xxxxx");
        assert_eq!(lex.prefix_().unwrap().as_ref(), "A");
        assert_eq!(lex.suffix_().unwrap().as_ref(), "ple");
        assert_eq!(lex.lang_().unwrap().as_ref(), "en");
        assert_eq!(lex.len(), 5);
        assert!(!lex.is_empty());
        assert_eq!(lex.prob(), -20.0);
        assert_eq!(lex.sentiment(), 0.25);
        assert!(lex.is_alpha());
        assert!(lex.is_ascii());
        assert!(lex.is_title());
        assert!(!lex.is_lower());
        assert!(!lex.is_stop());
        assert!(lex.is_oov());
        assert!(!lex.check_flag(AttrId::IsOovDeprecated));
    }
}
