//! Language-neutral lexical attribute functions and injectable [`LexAttrGetters`].
//!
//! Unicode General Category checks (`P*` punctuation, `Sc` currency, `Lt` titlecase)
//! and Python-compatible digit checks use compact sorted Unicode 15.1.0 code-point
//! range tables with binary search so no extra external dependencies are required.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use spacy_infra::error::{Result, SpacyError};

use crate::attrs::AttrId;

// DD:DQ-36 — Provide 20 language-neutral lexical attribute getters and injectable LexAttrGetters.

/// Maximum character count before [`word_shape`] collapses a token to `"LONG"`.
const WORD_SHAPE_MAX_LEN: usize = 100;

/// Maximum consecutive repeated shape characters kept by [`word_shape`].
const WORD_SHAPE_MAX_REPEAT: usize = 4;

/// Default suffix character length matching Python spaCy (`string[-3:]`).
const DEFAULT_SUFFIX_LEN: usize = 3;

/// Thread-safe boolean lexical attribute getter callback.
pub type BoolAttrGetter = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// Thread-safe string lexical attribute getter callback.
pub type StrAttrGetter = Arc<dyn Fn(&str) -> String + Send + Sync>;

// Unicode 15.1.0 General Category P* (Pc, Pd, Pe, Pf, Pi, Po, Ps): 191 contiguous ranges.
const PUNCT_RANGES: &[(u32, u32)] = &[
    (0x0021, 0x0023),
    (0x0025, 0x002A),
    (0x002C, 0x002F),
    (0x003A, 0x003B),
    (0x003F, 0x0040),
    (0x005B, 0x005D),
    (0x005F, 0x005F),
    (0x007B, 0x007B),
    (0x007D, 0x007D),
    (0x00A1, 0x00A1),
    (0x00A7, 0x00A7),
    (0x00AB, 0x00AB),
    (0x00B6, 0x00B7),
    (0x00BB, 0x00BB),
    (0x00BF, 0x00BF),
    (0x037E, 0x037E),
    (0x0387, 0x0387),
    (0x055A, 0x055F),
    (0x0589, 0x058A),
    (0x05BE, 0x05BE),
    (0x05C0, 0x05C0),
    (0x05C3, 0x05C3),
    (0x05C6, 0x05C6),
    (0x05F3, 0x05F4),
    (0x0609, 0x060A),
    (0x060C, 0x060D),
    (0x061B, 0x061B),
    (0x061D, 0x061F),
    (0x066A, 0x066D),
    (0x06D4, 0x06D4),
    (0x0700, 0x070D),
    (0x07F7, 0x07F9),
    (0x0830, 0x083E),
    (0x085E, 0x085E),
    (0x0964, 0x0965),
    (0x0970, 0x0970),
    (0x09FD, 0x09FD),
    (0x0A76, 0x0A76),
    (0x0AF0, 0x0AF0),
    (0x0C77, 0x0C77),
    (0x0C84, 0x0C84),
    (0x0DF4, 0x0DF4),
    (0x0E4F, 0x0E4F),
    (0x0E5A, 0x0E5B),
    (0x0F04, 0x0F12),
    (0x0F14, 0x0F14),
    (0x0F3A, 0x0F3D),
    (0x0F85, 0x0F85),
    (0x0FD0, 0x0FD4),
    (0x0FD9, 0x0FDA),
    (0x104A, 0x104F),
    (0x10FB, 0x10FB),
    (0x1360, 0x1368),
    (0x1400, 0x1400),
    (0x166E, 0x166E),
    (0x169B, 0x169C),
    (0x16EB, 0x16ED),
    (0x1735, 0x1736),
    (0x17D4, 0x17D6),
    (0x17D8, 0x17DA),
    (0x1800, 0x180A),
    (0x1944, 0x1945),
    (0x1A1E, 0x1A1F),
    (0x1AA0, 0x1AA6),
    (0x1AA8, 0x1AAD),
    (0x1B5A, 0x1B60),
    (0x1B7D, 0x1B7E),
    (0x1BFC, 0x1BFF),
    (0x1C3B, 0x1C3F),
    (0x1C7E, 0x1C7F),
    (0x1CC0, 0x1CC7),
    (0x1CD3, 0x1CD3),
    (0x2010, 0x2027),
    (0x2030, 0x2043),
    (0x2045, 0x2051),
    (0x2053, 0x205E),
    (0x207D, 0x207E),
    (0x208D, 0x208E),
    (0x2308, 0x230B),
    (0x2329, 0x232A),
    (0x2768, 0x2775),
    (0x27C5, 0x27C6),
    (0x27E6, 0x27EF),
    (0x2983, 0x2998),
    (0x29D8, 0x29DB),
    (0x29FC, 0x29FD),
    (0x2CF9, 0x2CFC),
    (0x2CFE, 0x2CFF),
    (0x2D70, 0x2D70),
    (0x2E00, 0x2E2E),
    (0x2E30, 0x2E4F),
    (0x2E52, 0x2E5D),
    (0x3001, 0x3003),
    (0x3008, 0x3011),
    (0x3014, 0x301F),
    (0x3030, 0x3030),
    (0x303D, 0x303D),
    (0x30A0, 0x30A0),
    (0x30FB, 0x30FB),
    (0xA4FE, 0xA4FF),
    (0xA60D, 0xA60F),
    (0xA673, 0xA673),
    (0xA67E, 0xA67E),
    (0xA6F2, 0xA6F7),
    (0xA874, 0xA877),
    (0xA8CE, 0xA8CF),
    (0xA8F8, 0xA8FA),
    (0xA8FC, 0xA8FC),
    (0xA92E, 0xA92F),
    (0xA95F, 0xA95F),
    (0xA9C1, 0xA9CD),
    (0xA9DE, 0xA9DF),
    (0xAA5C, 0xAA5F),
    (0xAADE, 0xAADF),
    (0xAAF0, 0xAAF1),
    (0xABEB, 0xABEB),
    (0xFD3E, 0xFD3F),
    (0xFE10, 0xFE19),
    (0xFE30, 0xFE52),
    (0xFE54, 0xFE61),
    (0xFE63, 0xFE63),
    (0xFE68, 0xFE68),
    (0xFE6A, 0xFE6B),
    (0xFF01, 0xFF03),
    (0xFF05, 0xFF0A),
    (0xFF0C, 0xFF0F),
    (0xFF1A, 0xFF1B),
    (0xFF1F, 0xFF20),
    (0xFF3B, 0xFF3D),
    (0xFF3F, 0xFF3F),
    (0xFF5B, 0xFF5B),
    (0xFF5D, 0xFF5D),
    (0xFF5F, 0xFF65),
    (0x10100, 0x10102),
    (0x1039F, 0x1039F),
    (0x103D0, 0x103D0),
    (0x1056F, 0x1056F),
    (0x10857, 0x10857),
    (0x1091F, 0x1091F),
    (0x1093F, 0x1093F),
    (0x10A50, 0x10A58),
    (0x10A7F, 0x10A7F),
    (0x10AF0, 0x10AF6),
    (0x10B39, 0x10B3F),
    (0x10B99, 0x10B9C),
    (0x10EAD, 0x10EAD),
    (0x10F55, 0x10F59),
    (0x10F86, 0x10F89),
    (0x11047, 0x1104D),
    (0x110BB, 0x110BC),
    (0x110BE, 0x110C1),
    (0x11140, 0x11143),
    (0x11174, 0x11175),
    (0x111C5, 0x111C8),
    (0x111CD, 0x111CD),
    (0x111DB, 0x111DB),
    (0x111DD, 0x111DF),
    (0x11238, 0x1123D),
    (0x112A9, 0x112A9),
    (0x1144B, 0x1144F),
    (0x1145A, 0x1145B),
    (0x1145D, 0x1145D),
    (0x114C6, 0x114C6),
    (0x115C1, 0x115D7),
    (0x11641, 0x11643),
    (0x11660, 0x1166C),
    (0x116B9, 0x116B9),
    (0x1173C, 0x1173E),
    (0x1183B, 0x1183B),
    (0x11944, 0x11946),
    (0x119E2, 0x119E2),
    (0x11A3F, 0x11A46),
    (0x11A9A, 0x11A9C),
    (0x11A9E, 0x11AA2),
    (0x11B00, 0x11B09),
    (0x11C41, 0x11C45),
    (0x11C70, 0x11C71),
    (0x11EF7, 0x11EF8),
    (0x11F43, 0x11F4F),
    (0x11FFF, 0x11FFF),
    (0x12470, 0x12474),
    (0x12FF1, 0x12FF2),
    (0x16A6E, 0x16A6F),
    (0x16AF5, 0x16AF5),
    (0x16B37, 0x16B3B),
    (0x16B44, 0x16B44),
    (0x16E97, 0x16E9A),
    (0x16FE2, 0x16FE2),
    (0x1BC9F, 0x1BC9F),
    (0x1DA87, 0x1DA8B),
    (0x1E95E, 0x1E95F),
];

// Unicode 15.1.0 General Category Sc (Currency_Symbol): 21 contiguous ranges.
const CURRENCY_RANGES: &[(u32, u32)] = &[
    (0x0024, 0x0024),
    (0x00A2, 0x00A5),
    (0x058F, 0x058F),
    (0x060B, 0x060B),
    (0x07FE, 0x07FF),
    (0x09F2, 0x09F3),
    (0x09FB, 0x09FB),
    (0x0AF1, 0x0AF1),
    (0x0BF9, 0x0BF9),
    (0x0E3F, 0x0E3F),
    (0x17DB, 0x17DB),
    (0x20A0, 0x20C0),
    (0xA838, 0xA838),
    (0xFDFC, 0xFDFC),
    (0xFE69, 0xFE69),
    (0xFF04, 0xFF04),
    (0xFFE0, 0xFFE1),
    (0xFFE5, 0xFFE6),
    (0x11FDD, 0x11FE0),
    (0x1E2FF, 0x1E2FF),
    (0x1ECB0, 0x1ECB0),
];

// Unicode 15.1.0 General Category Lt (Titlecase_Letter): 10 contiguous ranges.
const TITLECASE_RANGES: &[(u32, u32)] = &[
    (0x01C5, 0x01C5),
    (0x01C8, 0x01C8),
    (0x01CB, 0x01CB),
    (0x01F2, 0x01F2),
    (0x1F88, 0x1F8F),
    (0x1F98, 0x1F9F),
    (0x1FA8, 0x1FAF),
    (0x1FBC, 0x1FBC),
    (0x1FCC, 0x1FCC),
    (0x1FFC, 0x1FFC),
];

// Unicode 15.1.0 Python str.isdigit() ranges (Numeric_Type=Decimal or Digit): 83 contiguous ranges.
const DIGIT_RANGES: &[(u32, u32)] = &[
    (0x0030, 0x0039),
    (0x00B2, 0x00B3),
    (0x00B9, 0x00B9),
    (0x0660, 0x0669),
    (0x06F0, 0x06F9),
    (0x07C0, 0x07C9),
    (0x0966, 0x096F),
    (0x09E6, 0x09EF),
    (0x0A66, 0x0A6F),
    (0x0AE6, 0x0AEF),
    (0x0B66, 0x0B6F),
    (0x0BE6, 0x0BEF),
    (0x0C66, 0x0C6F),
    (0x0CE6, 0x0CEF),
    (0x0D66, 0x0D6F),
    (0x0DE6, 0x0DEF),
    (0x0E50, 0x0E59),
    (0x0ED0, 0x0ED9),
    (0x0F20, 0x0F29),
    (0x1040, 0x1049),
    (0x1090, 0x1099),
    (0x1369, 0x1371),
    (0x17E0, 0x17E9),
    (0x1810, 0x1819),
    (0x1946, 0x194F),
    (0x19D0, 0x19DA),
    (0x1A80, 0x1A89),
    (0x1A90, 0x1A99),
    (0x1B50, 0x1B59),
    (0x1BB0, 0x1BB9),
    (0x1C40, 0x1C49),
    (0x1C50, 0x1C59),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2460, 0x2468),
    (0x2474, 0x247C),
    (0x2488, 0x2490),
    (0x24EA, 0x24EA),
    (0x24F5, 0x24FD),
    (0x24FF, 0x24FF),
    (0x2776, 0x277E),
    (0x2780, 0x2788),
    (0x278A, 0x2792),
    (0xA620, 0xA629),
    (0xA8D0, 0xA8D9),
    (0xA900, 0xA909),
    (0xA9D0, 0xA9D9),
    (0xA9F0, 0xA9F9),
    (0xAA50, 0xAA59),
    (0xABF0, 0xABF9),
    (0xFF10, 0xFF19),
    (0x104A0, 0x104A9),
    (0x10A40, 0x10A43),
    (0x10D30, 0x10D39),
    (0x10E60, 0x10E68),
    (0x11052, 0x1105A),
    (0x11066, 0x1106F),
    (0x110F0, 0x110F9),
    (0x11136, 0x1113F),
    (0x111D0, 0x111D9),
    (0x112F0, 0x112F9),
    (0x11450, 0x11459),
    (0x114D0, 0x114D9),
    (0x11650, 0x11659),
    (0x116C0, 0x116C9),
    (0x11730, 0x11739),
    (0x118E0, 0x118E9),
    (0x11950, 0x11959),
    (0x11C50, 0x11C59),
    (0x11D50, 0x11D59),
    (0x11DA0, 0x11DA9),
    (0x11F50, 0x11F59),
    (0x16A60, 0x16A69),
    (0x16AC0, 0x16AC9),
    (0x16B50, 0x16B59),
    (0x1D7CE, 0x1D7FF),
    (0x1E140, 0x1E149),
    (0x1E2F0, 0x1E2F9),
    (0x1E4F0, 0x1E4F9),
    (0x1E950, 0x1E959),
    (0x1F100, 0x1F10A),
    (0x1FBF0, 0x1FBF9),
];

// Sorted TLD list matching spacy/lang/lex_attrs.py::_tlds.
const TLDS: &[&str] = &[
    "ac", "ad", "ae", "aero", "af", "ag", "ai", "al", "am", "an", "ao", "aq", "ar", "as", "asia",
    "at", "au", "aw", "ax", "az", "ba", "bb", "bd", "be", "bf", "bg", "bh", "bi", "biz", "bj",
    "bm", "bn", "bo", "br", "bs", "bt", "bv", "bw", "by", "bz", "ca", "cat", "cc", "cd", "cf",
    "cg", "ch", "ci", "ck", "cl", "cm", "cn", "co", "com", "coop", "cr", "cs", "cu", "cv", "cx",
    "cy", "cz", "dd", "de", "dj", "dk", "dm", "do", "dz", "ec", "edu", "ee", "eg", "eh", "er",
    "es", "et", "eu", "fi", "fj", "fk", "fm", "fo", "fr", "ga", "gb", "gd", "ge", "gf", "gg", "gh",
    "gi", "gl", "gm", "gn", "gov", "gp", "gq", "gr", "gs", "gt", "gu", "gw", "gy", "hk", "hm",
    "hn", "hr", "ht", "hu", "icu", "id", "ie", "il", "im", "in", "info", "int", "io", "iq", "ir",
    "is", "it", "je", "jm", "jo", "jobs", "jp", "ke", "kg", "kh", "ki", "km", "kn", "kp", "kr",
    "kw", "ky", "kz", "la", "lb", "lc", "li", "lk", "lr", "ls", "lt", "lu", "lv", "ly", "ma", "mc",
    "md", "me", "mg", "mh", "mil", "mk", "ml", "mm", "mn", "mo", "mobi", "mp", "mq", "mr", "ms",
    "mt", "mu", "museum", "mv", "mw", "mx", "my", "mz", "na", "name", "nc", "ne", "net", "nf",
    "ng", "ni", "nl", "no", "np", "nr", "nu", "nz", "om", "org", "pa", "pe", "pf", "pg", "ph",
    "pk", "pl", "pm", "pn", "pr", "pro", "ps", "pt", "pw", "py", "qa", "re", "ro", "rs", "ru",
    "rw", "sa", "sb", "sc", "sd", "se", "sg", "sh", "si", "sj", "sk", "sl", "sm", "sn", "so", "sr",
    "ss", "st", "su", "sv", "sy", "sz", "tc", "td", "tel", "tf", "tg", "th", "tj", "tk", "tl",
    "tm", "tn", "to", "tp", "tr", "travel", "tt", "tv", "tw", "tz", "ua", "ug", "uk", "us", "uy",
    "uz", "va", "vc", "ve", "vg", "vi", "vn", "vu", "wf", "ws", "xxx", "xyz", "ye", "yt", "za",
    "zm", "zw",
];

#[inline]
fn in_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    ranges
        .binary_search_by(|&(start, end)| {
            if cp < start {
                std::cmp::Ordering::Greater
            } else if cp > end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
fn is_titlecase_char(c: char) -> bool {
    in_ranges(c as u32, TITLECASE_RANGES)
}

#[inline]
fn is_digit_char(c: char) -> bool {
    in_ranges(c as u32, DIGIT_RANGES)
}

#[inline]
fn is_punct_char(c: char) -> bool {
    in_ranges(c as u32, PUNCT_RANGES)
}

#[inline]
fn is_currency_char(c: char) -> bool {
    in_ranges(c as u32, CURRENCY_RANGES)
}

/// Return `true` if `text` is non-empty and all characters are alphabetic.
#[must_use]
pub fn is_alpha(text: &str) -> bool {
    !text.is_empty() && text.chars().all(char::is_alphabetic)
}

/// Return `true` if `text` is non-empty and all characters are ASCII (`< 128`).
#[must_use]
pub fn is_ascii(text: &str) -> bool {
    !text.is_empty() && text.is_ascii()
}

/// Return `true` if `text` is non-empty and all characters are Unicode decimal or digit characters.
#[must_use]
pub fn is_digit(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_digit_char)
}

/// Return `true` if `text` contains at least one cased character and all cased characters are lowercase.
#[must_use]
pub fn is_lower(text: &str) -> bool {
    let mut has_cased = false;
    for c in text.chars() {
        if c.is_lowercase() {
            has_cased = true;
        } else if c.is_uppercase() || is_titlecase_char(c) {
            return false;
        }
    }
    has_cased
}

/// Return `true` if `text` contains at least one cased character and all cased characters are uppercase.
#[must_use]
pub fn is_upper(text: &str) -> bool {
    let mut has_cased = false;
    for c in text.chars() {
        if c.is_uppercase() {
            has_cased = true;
        } else if c.is_lowercase() || is_titlecase_char(c) {
            return false;
        }
    }
    has_cased
}

/// Return `true` if `text` follows Unicode titlecase semantics (`str.istitle()`).
#[must_use]
pub fn is_title(text: &str) -> bool {
    let mut has_cased = false;
    let mut prev_cased = false;
    for c in text.chars() {
        if c.is_uppercase() || is_titlecase_char(c) {
            if prev_cased {
                return false;
            }
            has_cased = true;
            prev_cased = true;
        } else if c.is_lowercase() {
            if !prev_cased {
                return false;
            }
            has_cased = true;
            prev_cased = true;
        } else {
            prev_cased = false;
        }
    }
    has_cased
}

/// Return `true` if `text` is non-empty and every character belongs to Unicode General Category `P*`.
#[must_use]
pub fn is_punct(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_punct_char)
}

/// Return `true` if `text` is non-empty and all characters are whitespace.
#[must_use]
pub fn is_space(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_whitespace() || matches!(c as u32, 0x001C..=0x001F))
}

/// Return `true` if `text` is a single standard ASCII bracket character.
#[must_use]
pub fn is_bracket(text: &str) -> bool {
    matches!(text, "(" | ")" | "[" | "]" | "{" | "}" | "<" | ">")
}

/// Return `true` if `text` matches one of spaCy's canonical quotation mark tokens.
#[must_use]
pub fn is_quote(text: &str) -> bool {
    matches!(
        text,
        "\"" | "'"
            | "`"
            | "«"
            | "»"
            | "‘"
            | "’"
            | "‚"
            | "‛"
            | "“"
            | "”"
            | "„"
            | "‟"
            | "‹"
            | "›"
            | "❮"
            | "❯"
            | "''"
            | "``"
    )
}

/// Return `true` if `text` matches one of spaCy's left punctuation tokens.
#[must_use]
pub fn is_left_punct(text: &str) -> bool {
    matches!(
        text,
        "(" | "["
            | "{"
            | "<"
            | "\""
            | "'"
            | "«"
            | "‘"
            | "‚"
            | "‛"
            | "“"
            | "„"
            | "‟"
            | "‹"
            | "❮"
            | "``"
    )
}

/// Return `true` if `text` matches one of spaCy's right punctuation tokens.
#[must_use]
pub fn is_right_punct(text: &str) -> bool {
    matches!(
        text,
        ")" | "]" | "}" | ">" | "\"" | "'" | "»" | "’" | "”" | "›" | "❯" | "''"
    )
}

/// Return `true` if `text` is non-empty and every character belongs to Unicode General Category `Sc`.
#[must_use]
pub fn is_currency(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_currency_char)
}

/// Return `true` if `text` resembles a numeric value (digits, decimals, signed numbers, or fractions).
#[must_use]
pub fn like_num(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let trimmed = text
        .strip_prefix('+')
        .or_else(|| text.strip_prefix('-'))
        .or_else(|| text.strip_prefix('±'))
        .or_else(|| text.strip_prefix('~'))
        .unwrap_or(text);

    let cleaned: String = trimmed.chars().filter(|&c| c != ',' && c != '.').collect();
    if is_digit(&cleaned) {
        return true;
    }
    if let Some((num, denom)) = cleaned.split_once('/')
        && !denom.contains('/')
        && is_digit(num)
        && is_digit(denom)
    {
        return true;
    }
    false
}

/// Return `true` if `text` starts with a pattern matching spaCy's email heuristic.
#[must_use]
pub fn like_email(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0usize;

    let local_start = i;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'.' | b'+' | b'-'))
    {
        i += 1;
    }
    if i == local_start || i >= bytes.len() || bytes[i] != b'@' {
        return false;
    }
    i += 1;

    let domain_start = i;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-') {
        i += 1;
    }
    if i == domain_start || i >= bytes.len() || bytes[i] != b'.' {
        return false;
    }
    i += 1;

    let tld_start = i;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'-' || bytes[i] == b'.')
    {
        i += 1;
    }
    i > tld_start
}

/// Return `true` if `text` resembles a URL, mirroring `spacy/lang/lex_attrs.py::like_url`.
#[must_use]
pub fn like_url(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    if text.starts_with("http://") || text.starts_with("https://") {
        return true;
    }
    if text.starts_with("www.") && text.len() >= 5 {
        return true;
    }
    if text.starts_with('.') || text.ends_with('.') {
        return false;
    }
    if text.contains('@') {
        return false;
    }
    let Some((_, after_last_dot)) = text.rsplit_once('.') else {
        return false;
    };
    let tld = after_last_dot
        .split_once(':')
        .map_or(after_last_dot, |(head, _)| head);
    if tld.ends_with('/') {
        return true;
    }
    if is_alpha(tld) && TLDS.binary_search(&tld).is_ok() {
        return true;
    }
    matches_url_fallback(text)
}

fn matches_url_fallback(text: &str) -> bool {
    if text.chars().any(char::is_whitespace) {
        return false;
    }
    // Optional scheme: `[\w+\-.]{2,}://`
    let rest = if let Some((scheme, after)) = text.split_once("://") {
        if scheme.chars().count() < 2
            || !scheme
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '+' | '-' | '.'))
        {
            return false;
        }
        after
    } else {
        text
    };

    // Split optional resource path starting with `/`, `?`, or `#`.
    let authority = match rest.find(['/', '?', '#']) {
        Some(idx) => &rest[..idx],
        None => rest,
    };

    // Split optional `:port` (2..=5 ASCII digits).
    let host = if let Some((h, port)) = authority.rsplit_once(':') {
        if !(2..=5).contains(&port.len()) || !port.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        h
    } else {
        authority
    };

    if is_public_ipv4(host) {
        return true;
    }

    is_valid_domain_host(host)
}

fn is_public_ipv4(host: &str) -> bool {
    let mut parts = host.split('.');
    let Some(a_str) = parts.next() else {
        return false;
    };
    let Some(b_str) = parts.next() else {
        return false;
    };
    let Some(c_str) = parts.next() else {
        return false;
    };
    let Some(d_str) = parts.next() else {
        return false;
    };
    if parts.next().is_some() {
        return false;
    }

    let (Ok(a), Ok(b), Ok(_), Ok(d)) = (
        parse_ipv4_octet(a_str),
        parse_ipv4_octet(b_str),
        parse_ipv4_octet(c_str),
        parse_ipv4_octet(d_str),
    ) else {
        return false;
    };

    // Match spaCy URL_PATTERN IP exclusions.
    if a == 0 || a >= 224 || d == 0 || d == 255 {
        return false;
    }
    if a == 10 || a == 127 {
        return false;
    }
    if (a == 169 && b == 254) || (a == 192 && b == 168) {
        return false;
    }
    if a == 172 && (16..=31).contains(&b) {
        return false;
    }
    true
}

fn parse_ipv4_octet(seg: &str) -> std::result::Result<u8, ()> {
    if seg.is_empty() || seg.len() > 3 || !seg.bytes().all(|b| b.is_ascii_digit()) {
        return Err(());
    }
    if seg.len() > 1 && seg.starts_with('0') {
        return Err(());
    }
    seg.parse::<u8>().map_err(|_| ())
}

fn is_valid_domain_host(host: &str) -> bool {
    let labels: Vec<&str> = host.split('.').collect();
    if labels.len() < 2 {
        return false;
    }
    let Some((&tld, domain_labels)) = labels.split_last() else {
        return false;
    };

    let tld_len = tld.chars().count();
    if !(2..=63).contains(&tld_len) || !tld.chars().all(|c| c.is_alphabetic() && c.is_lowercase()) {
        return false;
    }

    for &label in domain_labels {
        let count = label.chars().count();
        if !(1..=63).contains(&count) {
            return false;
        }
        let mut chars = label.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        if !is_domain_edge_char(first) {
            return false;
        }
        let mut last = first;
        for c in chars {
            if !(is_domain_edge_char(c) || c == '_' || c == '-') {
                return false;
            }
            last = c;
        }
        if !is_domain_edge_char(last) {
            return false;
        }
    }
    true
}

#[inline]
fn is_domain_edge_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || ('\u{00A1}'..='\u{FFFF}').contains(&c)
}

/// Compute spaCy's orthographic word shape (`"X"` uppercase, `"x"` lowercase/other alpha,
/// `"d"` digit, other characters preserved, runs capped at 4, `>= 100` chars -> `"LONG"`).
#[must_use]
pub fn word_shape(text: &str) -> String {
    if text.chars().count() >= WORD_SHAPE_MAX_LEN {
        return String::from("LONG");
    }
    let mut shape = String::with_capacity(text.len());
    let mut last: Option<char> = None;
    let mut seq = 0usize;

    for c in text.chars() {
        let shape_char = if c.is_alphabetic() {
            if c.is_uppercase() { 'X' } else { 'x' }
        } else if is_digit_char(c) {
            'd'
        } else {
            c
        };

        if last == Some(shape_char) {
            seq += 1;
        } else {
            seq = 0;
            last = Some(shape_char);
        }

        if seq < WORD_SHAPE_MAX_REPEAT {
            shape.push(shape_char);
        }
    }
    shape
}

/// Compute the default lowercase form of `text`.
#[must_use]
pub fn lower(text: &str) -> String {
    text.to_lowercase()
}

/// Compute the default normalized form of `text` (language-neutral default matches [`lower`]).
#[must_use]
pub fn norm(text: &str) -> String {
    text.to_lowercase()
}

/// Return the first Unicode character of `text`, or `""` when `text` is empty.
#[must_use]
pub fn prefix(text: &str) -> String {
    match text.chars().next() {
        Some(c) => c.to_string(),
        None => String::new(),
    }
}

/// Return the last up to 3 Unicode characters of `text`, or `""` when `text` is empty.
#[must_use]
pub fn suffix(text: &str) -> String {
    let mut tail: Vec<char> = text.chars().rev().take(DEFAULT_SUFFIX_LEN).collect();
    tail.reverse();
    tail.into_iter().collect()
}

/// Injectable collection of lexical attribute computation functions used by [`crate::vocab::Vocab`].
///
/// [`Default`] binds all language-neutral functions defined in this module. Individual
/// boolean flag getters (including custom `Flag19..=Flag63`) and string attribute getters
/// (`Lower`, `Norm`, `Shape`, `Prefix`, `Suffix`) can be overridden per language.
#[derive(Clone)]
pub struct LexAttrGetters {
    bool_getters: BTreeMap<AttrId, BoolAttrGetter>,
    str_getters: BTreeMap<AttrId, StrAttrGetter>,
}

impl fmt::Debug for LexAttrGetters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bool_keys: Vec<&'static str> = self.bool_getters.keys().map(|a| a.as_str()).collect();
        let str_keys: Vec<&'static str> = self.str_getters.keys().map(|a| a.as_str()).collect();
        f.debug_struct("LexAttrGetters")
            .field("bool_getters", &bool_keys)
            .field("str_getters", &str_keys)
            .finish()
    }
}

impl Default for LexAttrGetters {
    fn default() -> Self {
        let mut bool_getters: BTreeMap<AttrId, BoolAttrGetter> = BTreeMap::new();
        bool_getters.insert(AttrId::IsAlpha, Arc::new(is_alpha));
        bool_getters.insert(AttrId::IsAscii, Arc::new(is_ascii));
        bool_getters.insert(AttrId::IsDigit, Arc::new(is_digit));
        bool_getters.insert(AttrId::IsLower, Arc::new(is_lower));
        bool_getters.insert(AttrId::IsPunct, Arc::new(is_punct));
        bool_getters.insert(AttrId::IsSpace, Arc::new(is_space));
        bool_getters.insert(AttrId::IsTitle, Arc::new(is_title));
        bool_getters.insert(AttrId::IsUpper, Arc::new(is_upper));
        bool_getters.insert(AttrId::LikeUrl, Arc::new(like_url));
        bool_getters.insert(AttrId::LikeNum, Arc::new(like_num));
        bool_getters.insert(AttrId::LikeEmail, Arc::new(like_email));
        bool_getters.insert(AttrId::IsBracket, Arc::new(is_bracket));
        bool_getters.insert(AttrId::IsQuote, Arc::new(is_quote));
        bool_getters.insert(AttrId::IsLeftPunct, Arc::new(is_left_punct));
        bool_getters.insert(AttrId::IsRightPunct, Arc::new(is_right_punct));
        bool_getters.insert(AttrId::IsCurrency, Arc::new(is_currency));

        let mut str_getters: BTreeMap<AttrId, StrAttrGetter> = BTreeMap::new();
        str_getters.insert(AttrId::Lower, Arc::new(lower));
        str_getters.insert(AttrId::Norm, Arc::new(norm));
        str_getters.insert(AttrId::Shape, Arc::new(word_shape));
        str_getters.insert(AttrId::Prefix, Arc::new(prefix));
        str_getters.insert(AttrId::Suffix, Arc::new(suffix));

        Self {
            bool_getters,
            str_getters,
        }
    }
}

impl LexAttrGetters {
    /// Create a [`LexAttrGetters`] pre-populated with language-neutral defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Override or register a boolean flag getter (`1..=63`) in place.
    pub fn set_bool_getter<F>(&mut self, attr: AttrId, getter: F) -> Result<()>
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        if attr.flag_bit().is_none() {
            return Err(SpacyError::InvalidInput(format!(
                "attribute '{}' ({}) is not a boolean lexical flag",
                attr.as_str(),
                attr.as_u64()
            )));
        }
        self.bool_getters.insert(attr, Arc::new(getter));
        Ok(())
    }

    /// Builder variant of [`Self::set_bool_getter`].
    pub fn with_bool_getter<F>(mut self, attr: AttrId, getter: F) -> Result<Self>
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        self.set_bool_getter(attr, getter)?;
        Ok(self)
    }

    /// Override a string lexical attribute getter (`Lower`, `Norm`, `Shape`, `Prefix`, `Suffix`).
    pub fn set_str_getter<F>(&mut self, attr: AttrId, getter: F) -> Result<()>
    where
        F: Fn(&str) -> String + Send + Sync + 'static,
    {
        if !matches!(
            attr,
            AttrId::Lower | AttrId::Norm | AttrId::Shape | AttrId::Prefix | AttrId::Suffix
        ) {
            return Err(SpacyError::InvalidInput(format!(
                "attribute '{}' ({}) is not a string lexeme attribute",
                attr.as_str(),
                attr.as_u64()
            )));
        }
        self.str_getters.insert(attr, Arc::new(getter));
        Ok(())
    }

    /// Builder variant of [`Self::set_str_getter`].
    pub fn with_str_getter<F>(mut self, attr: AttrId, getter: F) -> Result<Self>
    where
        F: Fn(&str) -> String + Send + Sync + 'static,
    {
        self.set_str_getter(attr, getter)?;
        Ok(self)
    }

    /// Return the registered boolean flag getters in deterministic [`AttrId`] order.
    pub fn bool_getters(&self) -> impl Iterator<Item = (AttrId, &BoolAttrGetter)> {
        self.bool_getters.iter().map(|(&k, v)| (k, v))
    }

    /// Evaluate a string lexical attribute getter (`Lower`, `Norm`, `Shape`, `Prefix`, `Suffix`).
    #[must_use]
    pub fn compute_str(&self, attr: AttrId, text: &str) -> Option<String> {
        self.str_getters.get(&attr).map(|getter| getter(text))
    }

    /// Evaluate a boolean lexical attribute getter if registered.
    #[must_use]
    pub fn compute_bool(&self, attr: AttrId, text: &str) -> Option<bool> {
        self.bool_getters.get(&attr).map(|getter| getter(text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn lex_attr_getters_is_send_and_sync() {
        assert_send_sync::<LexAttrGetters>();
    }

    #[test]
    fn empty_string_boundary_returns_false_for_all_predicates() {
        assert!(!is_alpha(""));
        assert!(!is_ascii(""));
        assert!(!is_digit(""));
        assert!(!is_lower(""));
        assert!(!is_upper(""));
        assert!(!is_title(""));
        assert!(!is_punct(""));
        assert!(!is_space(""));
        assert!(!is_bracket(""));
        assert!(!is_quote(""));
        assert!(!is_left_punct(""));
        assert!(!is_right_punct(""));
        assert!(!is_currency(""));
        assert!(!like_url(""));
        assert!(!like_num(""));
        assert!(!like_email(""));
        assert_eq!(prefix(""), "");
        assert_eq!(suffix(""), "");
        assert_eq!(word_shape(""), "");
        assert_eq!(norm(""), "");
    }

    #[test]
    fn all_20_lexical_attribute_functions_match_spacy_semantics() {
        assert!(is_alpha("Hello"));
        assert!(is_alpha("안녕하세요"));
        assert!(!is_alpha("abc123"));

        assert!(is_ascii("Hello!123"));
        assert!(!is_ascii("café"));

        assert!(is_digit("12345"));
        assert!(is_digit("²³"));
        assert!(!is_digit("12.3"));
        assert!(!is_digit("½"));

        assert!(is_lower("hello"));
        assert!(is_lower("hello123"));
        assert!(!is_lower("123"));
        assert!(!is_lower("Hello"));

        assert!(is_upper("HELLO"));
        assert!(is_upper("HELLO-1"));
        assert!(!is_upper("123"));
        assert!(!is_upper("Hello"));

        assert!(is_title("Hello"));
        assert!(is_title("Hello-World"));
        assert!(is_title("ǅel"));
        assert!(!is_title("HELLO"));
        assert!(!is_title("hello"));

        assert!(is_punct("..."));
        assert!(is_punct("—「」"));
        assert!(!is_punct("$"));
        assert!(!is_punct("a."));

        assert!(is_space(" \t\n\u{00A0}"));
        assert!(!is_space(" a "));

        assert!(is_bracket("("));
        assert!(is_bracket("]"));
        assert!(!is_bracket("()"));

        assert!(is_quote("\""));
        assert!(is_quote("“"));
        assert!(is_quote("''"));
        assert!(is_quote("``"));
        assert!(!is_quote("a"));

        assert!(is_left_punct("("));
        assert!(is_left_punct("“"));
        assert!(!is_left_punct(")"));

        assert!(is_right_punct(")"));
        assert!(is_right_punct("”"));
        assert!(!is_right_punct("("));

        assert!(is_currency("$"));
        assert!(is_currency("€₩¥"));
        assert!(!is_currency("USD"));

        assert!(like_num("42"));
        assert!(like_num("-1,234.56"));
        assert!(like_num("±3/4"));
        assert!(!like_num("1/2/3"));
        assert!(!like_num("ten"));

        assert!(like_email("alice.smith+tag@example-domain.co.uk"));
        assert!(!like_email("not-an-email"));
        assert!(!like_email("@missing-local.com"));

        assert!(like_url("https://spacy.io/api"));
        assert!(like_url("http://example.com"));
        assert!(like_url("www.example.org"));
        assert!(like_url("example.com"));
        assert!(like_url("example.io:8080/path"));
        assert!(like_url("8.8.8.8/dns"));
        assert!(!like_url("192.168.0.1"));
        assert!(!like_url("user@example.com"));
        assert!(!like_url(".leading.com"));
        assert!(!like_url("word"));

        assert_eq!(word_shape("Apple"), "Xxxxx");
        assert_eq!(word_shape("ApplePie12345"), "XxxxxXxxdddd");
        assert_eq!(word_shape("aaaaaa"), "xxxx");
        assert_eq!(word_shape(&"a".repeat(100)), "LONG");

        assert_eq!(prefix("안녕하세요"), "안");
        assert_eq!(suffix("안녕하세요"), "하세요");
        assert_eq!(suffix("hi"), "hi");
        assert_eq!(norm("SpaCy"), "spacy");
    }

    #[test]
    fn custom_lex_attr_getters_override_and_reject_invalid_attrs() {
        let getters = LexAttrGetters::new()
            .with_str_getter(AttrId::Norm, |s| s.to_uppercase())
            .unwrap()
            .with_bool_getter(AttrId::LikeNum, |s| like_num(s) || s == "ten")
            .unwrap()
            .with_bool_getter(AttrId::Flag19, |s| s.starts_with('#'))
            .unwrap();

        assert_eq!(
            getters.compute_str(AttrId::Norm, "hello").as_deref(),
            Some("HELLO")
        );
        assert_eq!(getters.compute_bool(AttrId::LikeNum, "ten"), Some(true));
        assert_eq!(getters.compute_bool(AttrId::Flag19, "#tag"), Some(true));

        assert!(matches!(
            LexAttrGetters::new().with_bool_getter(AttrId::Orth, |_| true),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            LexAttrGetters::new().with_str_getter(AttrId::IsAlpha, str::to_string),
            Err(SpacyError::InvalidInput(_))
        ));
    }
}
