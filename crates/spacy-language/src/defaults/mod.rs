//! Language-neutral defaults (`LanguageDefaults`), extension trait (`LanguageSpec`),
//! pattern compilation helpers, and `Vocab`/`Tokenizer` assembly (`DQ-60`, `DQ-61`).

pub mod char_classes;
pub mod default_config;
pub mod exceptions;
pub mod norm_exceptions;
pub mod punctuation;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use spacy_core::attrs::AttrId;
use spacy_core::lex_attrs::{self, LexAttrGetters};
use spacy_core::vocab::{Vocab, VocabOptions, WritingSystem};
use spacy_infra::config::Config;
use spacy_infra::error::{Result, SpacyError};

use crate::tokenizer::{FindIterMatcher, SearchMatcher, SpecialCaseToken, Tokenizer};

pub use default_config::{DEFAULT_CONFIG_STR, default_config};
pub use exceptions::{base_exceptions, url_pattern};
pub use norm_exceptions::{BASE_NORMS, lookup_base_norm};
pub use punctuation::{
    combining_diacritics_tokenizer_infixes, combining_diacritics_tokenizer_suffixes,
    tokenizer_infixes, tokenizer_prefixes, tokenizer_suffixes,
};

// DD:DQ-60 — Model BaseDefaults as owned LanguageDefaults plus Send + Sync LanguageSpec with unidirectional create_vocab.
// DD:DQ-61 — Host language-neutral punctuation, char_classes, base_exceptions, BASE_NORMS, default_config, and regex compilers.

/// Compile a slice of prefix regex fragments into a single `^`-anchored [`SearchMatcher`].
///
/// Mirrors `spacy.util.compile_prefix_regex`: filters whitespace-only entries, prepends `^`
/// to each fragment, joins with `|`, and compiles via the `fancy-regex` backend.
/// Returns [`SpacyError::InvalidInput`] if no non-empty patterns remain or compilation fails.
pub fn compile_prefix_regex(entries: &[String]) -> Result<SearchMatcher> {
    let parts: Vec<String> = entries
        .iter()
        .filter(|piece| !piece.trim().is_empty())
        .map(|piece| format!("^{piece}"))
        .collect();
    if parts.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "cannot compile prefix regex from an empty pattern list",
        )));
    }
    SearchMatcher::from_pattern(parts.join("|"))
}

/// Compile a slice of suffix regex fragments into a single `$`-anchored [`SearchMatcher`].
///
/// Mirrors `spacy.util.compile_suffix_regex`: filters whitespace-only entries, appends `$`
/// to each fragment, joins with `|`, and compiles via the `fancy-regex` backend.
/// Returns [`SpacyError::InvalidInput`] if no non-empty patterns remain or compilation fails.
pub fn compile_suffix_regex(entries: &[String]) -> Result<SearchMatcher> {
    let parts: Vec<String> = entries
        .iter()
        .filter(|piece| !piece.trim().is_empty())
        .map(|piece| format!("{piece}$"))
        .collect();
    if parts.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "cannot compile suffix regex from an empty pattern list",
        )));
    }
    SearchMatcher::from_pattern(parts.join("|"))
}

/// Compile a slice of infix regex fragments into a [`FindIterMatcher`].
///
/// Mirrors `spacy.util.compile_infix_regex`: filters whitespace-only entries, joins with `|`,
/// and compiles via the `fancy-regex` backend.
/// Returns [`SpacyError::InvalidInput`] if no non-empty patterns remain or compilation fails.
pub fn compile_infix_regex(entries: &[String]) -> Result<FindIterMatcher> {
    let parts: Vec<&str> = entries
        .iter()
        .filter(|piece| !piece.trim().is_empty())
        .map(String::as_str)
        .collect();
    if parts.is_empty() {
        return Err(SpacyError::InvalidInput(String::from(
            "cannot compile infix regex from an empty pattern list",
        )));
    }
    FindIterMatcher::from_pattern(parts.join("|"))
}

/// Default `NORM` lexical attribute getter integrating [`BASE_NORMS`] over `spacy_core::lex_attrs::norm`.
fn base_norm_getter(text: &str) -> String {
    match lookup_base_norm(text) {
        Some(mapped) => String::from(mapped),
        None => lex_attrs::norm(text),
    }
}

/// Owned language defaults container replacing Python spaCy's `BaseDefaults` inheritance hierarchy.
#[derive(Debug, Clone)]
pub struct LanguageDefaults {
    /// ISO language code (empty string for language-neutral base defaults).
    pub lang: String,
    /// Stop words matched case-insensitively on lowercase forms.
    pub stop_words: BTreeSet<String>,
    /// Writing system metadata (`direction`, `has_case`, `has_letters`).
    pub writing_system: WritingSystem,
    /// Lexical attribute getters (`LanguageDefaults::base()` binds [`BASE_NORMS`] to `AttrId::Norm`;
    /// caller overrides via `set_str_getter(AttrId::Norm, ...)` take precedence).
    pub lex_attr_getters: LexAttrGetters,
    /// Prefix regex fragments.
    pub prefixes: Vec<String>,
    /// Suffix regex fragments.
    pub suffixes: Vec<String>,
    /// Infix regex fragments.
    pub infixes: Vec<String>,
    /// Deterministic map of tokenizer special-case exceptions.
    pub tokenizer_exceptions: BTreeMap<String, Vec<SpecialCaseToken>>,
    /// Optional regex pattern for `Tokenizer::token_match`.
    pub token_match: Option<String>,
    /// Optional regex pattern for `Tokenizer::url_match`.
    pub url_match: Option<String>,
    /// Language default spaCy v3 configuration.
    pub config: Config,
}

impl LanguageDefaults {
    /// Construct language-neutral base defaults matching Python spaCy's `BaseDefaults`
    /// combined with `default_config.cfg` and `BASE_NORMS`.
    #[must_use]
    pub fn base() -> Self {
        let mut lex_attr_getters = LexAttrGetters::new();
        // INVARIANT: AttrId::Norm is a fixed valid string lexeme attribute accepted by LexAttrGetters::set_str_getter.
        lex_attr_getters
            .set_str_getter(AttrId::Norm, base_norm_getter)
            .expect("AttrId::Norm must be accepted as a string lexeme attribute");

        // INVARIANT: DEFAULT_CONFIG_STR is a static valid spaCy v3 .cfg verified by unit tests.
        let config = default_config().expect("built-in default_config.cfg must parse cleanly");

        Self {
            lang: String::new(),
            stop_words: BTreeSet::new(),
            writing_system: WritingSystem::default(),
            lex_attr_getters,
            prefixes: tokenizer_prefixes(),
            suffixes: tokenizer_suffixes(),
            infixes: tokenizer_infixes(),
            tokenizer_exceptions: base_exceptions(),
            token_match: None,
            url_match: Some(url_pattern()),
            config,
        }
    }

    /// Construct a shared Layer 2 [`Vocab`] from these defaults in a unidirectional call.
    pub fn create_vocab(&self) -> Result<Arc<Vocab>> {
        let options = VocabOptions {
            lex_attr_getters: Some(self.lex_attr_getters.clone()),
            stop_words: self.stop_words.clone(),
            writing_system: self.writing_system.clone(),
            lang: self.lang.clone(),
            ..VocabOptions::default()
        };
        Ok(Arc::new(Vocab::with_options(options)))
    }

    /// Compile `self.prefixes`, returning `Ok(None)` when no non-whitespace entries are present.
    pub fn compile_prefix_regex(&self) -> Result<Option<SearchMatcher>> {
        if self.prefixes.iter().all(|p| p.trim().is_empty()) {
            return Ok(None);
        }
        compile_prefix_regex(&self.prefixes).map(Some)
    }

    /// Compile `self.suffixes`, returning `Ok(None)` when no non-whitespace entries are present.
    pub fn compile_suffix_regex(&self) -> Result<Option<SearchMatcher>> {
        if self.suffixes.iter().all(|p| p.trim().is_empty()) {
            return Ok(None);
        }
        compile_suffix_regex(&self.suffixes).map(Some)
    }

    /// Compile `self.infixes`, returning `Ok(None)` when no non-whitespace entries are present.
    pub fn compile_infix_regex(&self) -> Result<Option<FindIterMatcher>> {
        if self.infixes.iter().all(|p| p.trim().is_empty()) {
            return Ok(None);
        }
        compile_infix_regex(&self.infixes).map(Some)
    }

    /// Assemble a [`Tokenizer`] from these defaults bound to `vocab`.
    pub fn create_tokenizer(&self, vocab: Arc<Vocab>) -> Result<Tokenizer> {
        let prefix_search = self.compile_prefix_regex()?;
        let suffix_search = self.compile_suffix_regex()?;
        let infix_finditer = self.compile_infix_regex()?;
        let token_match = match &self.token_match {
            Some(pat) => Some(SearchMatcher::from_pattern(pat.clone())?),
            None => None,
        };
        let url_match = match &self.url_match {
            Some(pat) => Some(SearchMatcher::from_pattern(pat.clone())?),
            None => None,
        };

        Tokenizer::new(
            vocab,
            self.tokenizer_exceptions.clone(),
            prefix_search,
            suffix_search,
            infix_finditer,
            token_match,
            url_match,
        )
    }
}

/// Extension trait implemented by concrete language definitions (such as `XxLanguage`).
pub trait LanguageSpec: Send + Sync {
    /// Return the ISO language code (e.g., `"xx"`).
    fn lang_code(&self) -> &str;

    /// Build the [`LanguageDefaults`] for this language.
    fn defaults(&self) -> LanguageDefaults;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn language_defaults_is_send_and_sync() {
        assert_send_sync::<LanguageDefaults>();
    }

    #[test]
    fn base_defaults_compile_all_patterns_and_parse_config() {
        let defaults = LanguageDefaults::base();
        assert_eq!(defaults.tokenizer_exceptions.len(), 176);
        assert_eq!(BASE_NORMS.len(), 45);

        let prefix = defaults.compile_prefix_regex().unwrap().unwrap();
        let suffix = defaults.compile_suffix_regex().unwrap().unwrap();
        let infix = defaults.compile_infix_regex().unwrap().unwrap();
        let url = SearchMatcher::from_pattern(defaults.url_match.as_deref().unwrap()).unwrap();

        assert!(prefix.pattern().unwrap().contains(r"\U0001F300"));
        assert!(suffix.find("hello.").unwrap().is_some());
        assert!(!infix.find_all("well-known").unwrap().is_empty());
        assert!(url.is_match_at_start("https://spacy.io/usage").unwrap());
        assert!(!url.is_match_at_start("NASDAQ:GOOG").unwrap());

        let cfg = default_config().unwrap();
        assert!(cfg.get_section("nlp").is_ok());
        assert!(cfg.get_section("nlp.tokenizer").is_ok());
        assert!(cfg.get_section("training.optimizer").is_ok());
    }

    #[test]
    fn fancy_regex_compiles_verbatim_uppercase_u_escapes_and_preserves_upstream_units() {
        let defaults = LanguageDefaults::base();
        let prefix = defaults.compile_prefix_regex().unwrap().unwrap();
        let suffix = defaults.compile_suffix_regex().unwrap().unwrap();
        let infix = defaults.compile_infix_regex().unwrap().unwrap();
        let url = SearchMatcher::from_pattern(defaults.url_match.as_deref().unwrap()).unwrap();

        // Verbatim \UXXXXXXXX escapes compile and match supplementary Unicode planes.
        assert!(prefix.pattern().unwrap().contains(r"\U0001F300-\U0001F3FA"));
        assert!(suffix.pattern().unwrap().contains(r"\U00020000-\U000215FF"));
        assert!(infix.pattern().unwrap().contains(r"\U00020000-\U000215FF"));
        assert!(url.pattern().unwrap().contains(r"\U00020000-\U000215FF"));
        assert_eq!(prefix.find("🍕hello").unwrap(), Some((0, "🍕".len())));
        assert_eq!(
            suffix.find("\u{20000}.").unwrap(),
            Some(("\u{20000}".len(), "\u{20000}.".len()))
        );

        // Upstream char_classes._units string ("тбكم") is preserved verbatim.
        assert!(char_classes::list_units().iter().any(|u| u == "тбكم"));
        assert_eq!(char_classes::list_units().len(), 103);
    }

    #[test]
    fn create_vocab_applies_base_norms_and_respects_custom_override() {
        let mut defaults = LanguageDefaults::base();
        defaults.lang = String::from("xx");
        defaults.stop_words.insert(String::from("the"));
        defaults.writing_system = WritingSystem {
            direction: String::from("rtl"),
            has_case: false,
            has_letters: true,
        };

        let vocab = defaults.create_vocab().unwrap();
        assert_eq!(vocab.lang(), "xx");
        assert!(vocab.is_stop_word("The").unwrap());
        assert_eq!(vocab.writing_system().direction, "rtl");
        assert!(!vocab.writing_system().has_case);
        assert_eq!(vocab.get_str("€").unwrap().norm_().unwrap().as_ref(), "$");
        assert_eq!(vocab.get_str("—").unwrap().norm_().unwrap().as_ref(), "-");
        assert_eq!(
            vocab.get_str("Hello").unwrap().norm_().unwrap().as_ref(),
            "hello"
        );

        // User-defined Norm getter overrides BASE_NORMS.
        defaults
            .lex_attr_getters
            .set_str_getter(AttrId::Norm, |s| format!("custom:{s}"))
            .unwrap();
        let custom_vocab = defaults.create_vocab().unwrap();
        assert_eq!(
            custom_vocab.get_str("€").unwrap().norm_().unwrap().as_ref(),
            "custom:€"
        );
    }

    #[test]
    fn compile_helpers_reject_empty_and_malformed_patterns() {
        assert!(matches!(
            compile_prefix_regex(&[]),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            compile_suffix_regex(&[String::from("   ")]),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            compile_infix_regex(&[]),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            compile_prefix_regex(&[String::from("[broken")]),
            Err(SpacyError::InvalidInput(_))
        ));

        let mut empty_defaults = LanguageDefaults::base();
        empty_defaults.prefixes.clear();
        empty_defaults.suffixes = vec![String::from("  ")];
        empty_defaults.infixes.clear();
        assert!(empty_defaults.compile_prefix_regex().unwrap().is_none());
        assert!(empty_defaults.compile_suffix_regex().unwrap().is_none());
        assert!(empty_defaults.compile_infix_regex().unwrap().is_none());
    }
}
