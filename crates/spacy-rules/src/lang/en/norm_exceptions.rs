//! English normalization exceptions combined with language-neutral [`spacy_language::defaults::BASE_NORMS`].
//!
//! Upstream spaCy v3 does not ship an inline `spacy/lang/en/norm_exceptions.py` table;
//! large English lexeme normalization tables live in external lookup packs (`DQ-106`, `DQ-108`).

use spacy_core::lex_attrs;
use spacy_language::defaults::lookup_base_norm;

// DD:DQ-108 — Combine English norm exceptions (empty inline per DQ-106) with BASE_NORMS (45 entries).

/// Inline English-specific normalization exceptions (empty; large lexeme norm tables are external).
pub const EN_NORM_EXCEPTIONS: &[(&str, &str)] = &[];

/// Look up `text` in [`EN_NORM_EXCEPTIONS`] first and fall back to [`spacy_language::defaults::BASE_NORMS`].
#[must_use]
pub fn lookup_en_norm(text: &str) -> Option<&'static str> {
    if let Some(mapped) = EN_NORM_EXCEPTIONS
        .iter()
        .find_map(|&(key, val)| if key == text { Some(val) } else { None })
    {
        return Some(mapped);
    }
    lookup_base_norm(text)
}

/// English `NORM` lexical attribute getter combining [`EN_NORM_EXCEPTIONS`], `BASE_NORMS`,
/// and the default lowercase fallback.
#[must_use]
pub fn en_norm_getter(text: &str) -> String {
    match lookup_en_norm(text) {
        Some(mapped) => String::from(mapped),
        None => lex_attrs::norm(text),
    }
}
