//! Language-neutral tokenizer prefix, suffix, and infix rule lists matching `spacy/lang/punctuation.py`.

use super::char_classes::{
    COMBINING_DIACRITICS, alpha, alpha_lower, alpha_upper, concat_quotes, currency, hyphens,
    list_currency, list_ellipses, list_icons, list_punct, list_quotes, punct, units,
};

// DD:DQ-61 — Port language-neutral TOKENIZER_PREFIXES, TOKENIZER_SUFFIXES, and TOKENIZER_INFIXES verbatim.

/// Default language-neutral prefix regex list (`TOKENIZER_PREFIXES`).
#[must_use]
pub fn tokenizer_prefixes() -> Vec<String> {
    let mut out = vec![
        String::from("§"),
        String::from("%"),
        String::from("="),
        String::from("—"),
        String::from("–"),
        String::from(r"\+(?![0-9])"),
    ];
    out.extend(list_punct());
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_currency());
    out.extend(list_icons());
    out
}

/// Default language-neutral suffix regex list (`TOKENIZER_SUFFIXES`).
#[must_use]
pub fn tokenizer_suffixes() -> Vec<String> {
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let p = punct();
    let c = currency();
    let u = units();

    let mut out = Vec::new();
    out.extend(list_punct());
    out.extend(list_ellipses());
    out.extend(list_quotes());
    out.extend(list_icons());
    out.extend(
        ["'s", "'S", "’s", "’S", "—", "–"]
            .into_iter()
            .map(String::from),
    );
    out.push(String::from(r"(?<=[0-9])\+"));
    out.push(String::from(r"(?<=°[FfCcKk])\."));
    out.push(format!(r"(?<=[0-9])(?:{c})"));
    out.push(format!(r"(?<=[0-9])(?:{u})"));
    out.push(format!(r"(?<=[0-9{al}%²\-\+{p}(?:{q})])\."));
    out.push(format!(r"(?<=[{au}][{au}])\."));
    out
}

/// Default language-neutral infix regex list (`TOKENIZER_INFIXES`).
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
    out.push(format!(r"(?<=[{a}])(?:{h})(?=[{a}])"));
    out.push(format!(r"(?<=[{a}0-9])[:<>=/](?=[{a}])"));
    out
}

/// Suffix regex list extended with combining diacritic rules (`COMBINING_DIACRITICS_TOKENIZER_SUFFIXES`).
#[must_use]
pub fn combining_diacritics_tokenizer_suffixes() -> Vec<String> {
    let a = alpha();
    let mut out = tokenizer_suffixes();
    out.push(format!(r"(?<=[{a}][{COMBINING_DIACRITICS}])\."));
    out
}

/// Infix regex list extended with combining diacritic rules (`COMBINING_DIACRITICS_TOKENIZER_INFIXES`).
#[must_use]
pub fn combining_diacritics_tokenizer_infixes() -> Vec<String> {
    let a = alpha();
    let al = alpha_lower();
    let au = alpha_upper();
    let q = concat_quotes();
    let h = hyphens();

    let mut out = tokenizer_infixes();
    out.push(format!(
        r"(?<=[{al}][{COMBINING_DIACRITICS}])\.(?=[{au}{q}])"
    ));
    out.push(format!(r"(?<=[{a}][{COMBINING_DIACRITICS}]),(?=[{a}])"));
    out.push(format!(
        r"(?<=[{a}][{COMBINING_DIACRITICS}])(?:{h})(?=[{a}])"
    ));
    out.push(format!(
        r"(?<=[{a}][{COMBINING_DIACRITICS}])[:<>=/](?=[{a}])"
    ));
    out
}
