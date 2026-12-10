//! English lexical attribute overrides (`like_num`) matching `spacy/lang/en/lex_attrs.py`.

use spacy_core::attrs::AttrId;
use spacy_core::lex_attrs::{self, LexAttrGetters};
use spacy_infra::error::Result;

// DD:DQ-108 — Port English like_num lexical attribute override with cardinal, ordinal, fraction, and suffix rules.

/// English cardinal number words (42 entries) matching `spacy/lang/en/lex_attrs.py`.
pub const NUM_WORDS: &[&str] = &[
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
    "octillion",
    "nonillion",
    "decillion",
    "gajillion",
    "bazillion",
];

/// English ordinal number words (41 entries) matching `spacy/lang/en/lex_attrs.py`.
pub const ORDINAL_WORDS: &[&str] = &[
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
    "thirtieth",
    "fortieth",
    "fiftieth",
    "sixtieth",
    "seventieth",
    "eightieth",
    "ninetieth",
    "hundredth",
    "thousandth",
    "millionth",
    "billionth",
    "trillionth",
    "quadrillionth",
    "quintillionth",
    "sextillionth",
    "septillionth",
    "octillionth",
    "nonillionth",
    "decillionth",
    "gajillionth",
    "bazillionth",
];

/// English `LIKE_NUM` predicate matching `spacy.lang.en.lex_attrs.like_num`.
#[must_use]
pub fn like_num(text: &str) -> bool {
    let trimmed = text
        .strip_prefix('+')
        .or_else(|| text.strip_prefix('-'))
        .or_else(|| text.strip_prefix('±'))
        .or_else(|| text.strip_prefix('~'))
        .unwrap_or(text);
    let cleaned = trimmed.replace([',', '.'], "");
    if lex_attrs::is_digit(&cleaned) {
        return true;
    }
    if cleaned.matches('/').count() == 1
        && let Some((num, denom)) = cleaned.split_once('/')
        && lex_attrs::is_digit(num)
        && lex_attrs::is_digit(denom)
    {
        return true;
    }
    let lower = cleaned.to_lowercase();
    if NUM_WORDS.contains(&lower.as_str()) || ORDINAL_WORDS.contains(&lower.as_str()) {
        return true;
    }
    if let Some(stem) = lower
        .strip_suffix("st")
        .or_else(|| lower.strip_suffix("nd"))
        .or_else(|| lower.strip_suffix("rd"))
        .or_else(|| lower.strip_suffix("th"))
        && lex_attrs::is_digit(stem)
    {
        return true;
    }
    false
}

/// Bind English-specific lexical attribute overrides (`LIKE_NUM`) onto `getters`.
pub fn apply_en_lex_attrs(getters: &mut LexAttrGetters) -> Result<()> {
    getters.set_bool_getter(AttrId::LikeNum, like_num)
}
