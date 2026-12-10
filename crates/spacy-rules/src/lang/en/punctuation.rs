//! English tokenizer punctuation regex rules matching `spacy/lang/en/punctuation.py`.

use spacy_language::defaults::char_classes::{
    alpha, alpha_lower, alpha_upper, concat_quotes, hyphens, list_ellipses, list_icons,
};

// DD:DQ-108 — Port English TOKENIZER_INFIXES verbatim while inheriting base prefixes and suffixes.

/// English prefix regex list (inherits language-neutral `TOKENIZER_PREFIXES`).
#[must_use]
pub fn tokenizer_prefixes() -> Vec<String> {
    spacy_language::defaults::tokenizer_prefixes()
}

/// English suffix regex list (inherits language-neutral `TOKENIZER_SUFFIXES`).
#[must_use]
pub fn tokenizer_suffixes() -> Vec<String> {
    spacy_language::defaults::tokenizer_suffixes()
}

/// English infix regex list (`TOKENIZER_INFIXES`) matching `spacy/lang/en/punctuation.py`.
///
/// Extends the language-neutral hyphen infix lookbehind from `[{a}]` to `[{a}0-9]` so
/// expressions such as `"20-year"` split across the hyphen.
#[must_use]
pub fn tokenizer_infixes() -> Vec<String> {
    let a = alpha();
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let h = hyphens();

    let mut out = Vec::new();
    out.extend(list_ellipses());
    out.extend(list_icons());
    out.push(String::from(r"(?<=[0-9])[+\-\*^](?=[0-9-])"));
    out.push(format!(r"(?<=[{al}{q}])\.(?=[{au}{q}])"));
    out.push(format!(r"(?<=[{a}]),(?=[{a}])"));
    out.push(format!(r"(?<=[{a}0-9])(?:{h})(?=[{a}])"));
    out.push(format!(r"(?<=[{a}0-9])[:<>=/](?=[{a}])"));
    out
}
