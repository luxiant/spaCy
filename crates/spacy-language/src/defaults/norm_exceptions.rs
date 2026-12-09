//! Language-neutral token normalization exceptions (`BASE_NORMS`) matching `spacy/lang/norm_exceptions.py`.

// DD:DQ-61 — Provide language-neutral normalization exceptions for LanguageDefaults::create_vocab.

/// Language-neutral normalization table (45 entries) mapping variant quotes, punctuation,
/// dashes, and currency symbols to canonical ASCII representations.
pub const BASE_NORMS: &[(&str, &str)] = &[
    ("'s", "'s"),
    ("'S", "'s"),
    ("\u{2019}s", "'s"),
    ("\u{2019}S", "'s"),
    ("\u{2019}", "'"),
    ("\u{2018}", "'"),
    ("\u{00B4}", "'"),
    ("`", "'"),
    ("\u{201D}", "\""),
    ("\u{201C}", "\""),
    ("''", "\""),
    ("``", "\""),
    ("\u{00B4}\u{00B4}", "\""),
    ("\u{201E}", "\""),
    ("\u{00BB}", "\""),
    ("\u{00AB}", "\""),
    ("\u{2018}\u{2018}", "\""),
    ("\u{2019}\u{2019}", "\""),
    ("\u{FF1F}", "?"),
    ("\u{FF01}", "!"),
    ("\u{FF0C}", ","),
    ("\u{FF1B}", ";"),
    ("\u{FF1A}", ":"),
    ("\u{3002}", "."),
    ("\u{0964}", "."),
    ("\u{2026}", "..."),
    ("\u{2014}", "-"),
    ("\u{2013}", "-"),
    ("--", "-"),
    ("---", "-"),
    ("\u{2014}\u{2014}", "-"),
    ("\u{20AC}", "$"),
    ("\u{00A3}", "$"),
    ("\u{00A5}", "$"),
    ("\u{0E3F}", "$"),
    ("US$", "$"),
    ("C$", "$"),
    ("A$", "$"),
    ("\u{20BA}", "$"),
    ("\u{20B9}", "$"),
    ("\u{09F3}", "$"),
    ("\u{20A9}", "$"),
    ("Mex$", "$"),
    ("\u{20A3}", "$"),
    ("E\u{00A3}", "$"),
];

/// Look up a token surface string in [`BASE_NORMS`].
#[must_use]
pub fn lookup_base_norm(text: &str) -> Option<&'static str> {
    BASE_NORMS
        .iter()
        .find_map(|&(key, val)| if key == text { Some(val) } else { None })
}
