//! Pure safe Rust Levenshtein edit distance utilities matching Python spaCy's
//! `spacy.matcher.levenshtein` module (`DQ-86`).

// DD:DQ-86 — Provide pure safe Rust Unicode scalar levenshtein and levenshtein_compare without external crates.

const MIN_DEFAULT_FUZZY_EDITS: usize = 2;
const DEFAULT_FUZZY_RATIO: f64 = 0.3;

/// Compute the Unicode scalar (`char`) Levenshtein edit distance between `a` and `b`.
///
/// Comparisons are strictly case-sensitive and operate on Unicode scalar values.
#[must_use]
pub fn levenshtein(a: &str, b: &str) -> usize {
    if a == b {
        return 0;
    }
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    if a_chars.is_empty() {
        return b_chars.len();
    }
    if b_chars.is_empty() {
        return a_chars.len();
    }

    let (long, short) = if a_chars.len() >= b_chars.len() {
        (&a_chars, &b_chars)
    } else {
        (&b_chars, &a_chars)
    };

    let mut prev: Vec<usize> = (0..=short.len()).collect();
    let mut curr: Vec<usize> = vec![0; short.len() + 1];

    for (i, &lc) in long.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &sc) in short.iter().enumerate() {
            let sub_cost = usize::from(lc != sc);
            let del = prev[j + 1] + 1;
            let ins = curr[j] + 1;
            let sub = prev[j] + sub_cost;
            curr[j + 1] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    prev[short.len()]
}

/// Compare `input_text` against `pattern_text` allowing at most `max_dist` character edits.
///
/// When `max_dist < 0`, uses Python spaCy's default threshold computed from `pattern_text`'s
/// Unicode character length `n`: `max(2, round_ties_even(0.3 * n))`.
/// Comparisons are strictly case-sensitive.
#[must_use]
pub fn levenshtein_compare(input_text: &str, pattern_text: &str, max_dist: i32) -> bool {
    let max_edits = if max_dist >= 0 {
        max_dist as usize
    } else {
        let pattern_len = pattern_text.chars().count();
        let scaled = (DEFAULT_FUZZY_RATIO * pattern_len as f64).round_ties_even() as usize;
        scaled.max(MIN_DEFAULT_FUZZY_EDITS)
    };

    if input_text == pattern_text {
        return true;
    }

    let input_len = input_text.chars().count();
    let pattern_len = pattern_text.chars().count();
    if input_len.abs_diff(pattern_len) > max_edits {
        return false;
    }

    levenshtein(input_text, pattern_text) <= max_edits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levenshtein_basic_empty_unicode_and_case_sensitivity() {
        assert_eq!(levenshtein("", ""), 0);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("abc", ""), 3);
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert_eq!(levenshtein("Google", "Goggle"), 1);
        assert_eq!(levenshtein("Java", "java"), 1);
        assert_eq!(levenshtein("가나다", "가라다"), 1);
        assert_eq!(levenshtein("🦀🚀", "🦀✨"), 1);
    }

    #[test]
    fn levenshtein_compare_default_threshold_uses_pattern_len_and_ties_even() {
        // Empty pattern => max(2, 0) = 2
        assert!(levenshtein_compare("", "", -1));
        assert!(levenshtein_compare("ab", "", -1));
        assert!(!levenshtein_compare("abc", "", -1));

        // Explicit zero distance
        assert!(levenshtein_compare("same", "same", 0));
        assert!(!levenshtein_compare("Same", "same", 0));

        // Length 15: 0.3 * 15 = 4.5 -> round_ties_even => 4 (not 5).
        let pat15 = "abcdefghijklmno";
        assert_eq!(pat15.chars().count(), 15);
        assert!(levenshtein_compare("XXXXefghijklmno", pat15, -1)); // dist 4 <= 4
        assert!(!levenshtein_compare("XXXXXfgijklmno!", pat15, -1)); // dist > 4
        assert!(!levenshtein_compare("XXXXXfghijklmno", pat15, -1)); // dist 5 > 4

        // Length 25: 0.3 * 25 = 7.5 -> round_ties_even => 8.
        let pat25 = "abcdefghijklmnopqrstuvwxy";
        assert_eq!(pat25.chars().count(), 25);
        assert!(levenshtein_compare("XXXXXXXXijklmnopqrstuvwxy", pat25, -1)); // dist 8 <= 8
        assert!(!levenshtein_compare("XXXXXXXXXjklmnopqrstuvwxy", pat25, -1)); // dist 9 > 8

        // Threshold depends on second argument (pattern_text), not input_text.
        assert!(!levenshtein_compare("abcdefghijklmno", "abc", -1));
    }
}
