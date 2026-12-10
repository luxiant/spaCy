//! Layer 5 rule-based matching engines (`Matcher`, `PhraseMatcher`, `DependencyMatcher`),
//! common match types, `filter_spans`, and Levenshtein utilities (`DQ-86`~`DQ-91`).

pub mod dependency_matcher;
pub mod levenshtein;
pub mod pattern;
pub mod phrase_matcher;
pub mod token_matcher;

use std::cmp::Reverse;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::tokens::{Doc, Span};
use spacy_core::typedefs::HashId;
use spacy_infra::error::{Result, SpacyError};

pub use dependency_matcher::{
    DepMatch, DepMatchCallback, DepPatternNode, DepRelOp, DependencyMatcher,
    parse_dep_pattern_from_ext_value, parse_dep_pattern_from_json,
};
pub use levenshtein::{levenshtein, levenshtein_compare};
pub use pattern::{
    AttrMatcher, CompareOp, CompiledRegex, ExtMatcher, PatternOp, PatternScalar, TokenPattern,
    parse_token_pattern_from_ext_value, parse_token_pattern_from_json,
    parse_token_patterns_from_ext_value, parse_token_patterns_from_json,
    token_pattern_to_ext_value, token_patterns_to_ext_value, token_patterns_to_json,
};
pub use phrase_matcher::{PhraseMatchCallback, PhraseMatcher};
pub use token_matcher::{MatchCallback, Matcher};

// DD:DQ-88 — Provide Copy Match, GreedyMode, MatchOptions, and deterministic filter_spans/filter_match_spans.

/// Fixed-size `Copy` match span returned by [`Matcher`] and [`PhraseMatcher`].
///
/// Indices `start` and `end` are always document-absolute token offsets `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Match {
    /// Interned match rule identifier (`HashId`).
    pub match_id: HashId,
    /// Inclusive document-absolute start token index.
    pub start: usize,
    /// Exclusive document-absolute end token index.
    pub end: usize,
}

impl Match {
    /// Construct a new [`Match`].
    #[must_use]
    pub const fn new(match_id: HashId, start: usize, end: usize) -> Self {
        Self {
            match_id,
            start,
            end,
        }
    }

    /// Return the number of tokens covered by this match.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Return `true` if this match covers zero tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start >= self.end
    }

    /// Materialize this match as a labeled [`Span`] on `doc`.
    pub fn as_span<'a>(&self, doc: &'a Doc) -> Result<Span<'a>> {
        Ok(doc.slice(self.start, self.end)?.with_label(self.match_id))
    }
}

/// Non-overlapping greedy conflict resolution strategy for match results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GreedyMode {
    /// Prefer earlier start offsets, breaking ties by longer spans: `(start asc, end desc)`.
    First,
    /// Prefer longer spans, breaking ties by earlier start offsets: `(len desc, start asc)`.
    Longest,
}

/// Execution options shared across [`Matcher`], [`PhraseMatcher`], and [`DependencyMatcher`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MatchOptions {
    /// Optional call-wide greedy override (`Some` overrides per-rule settings; `None` defers to per-rule settings).
    pub greedy: Option<GreedyMode>,
    /// When `false` (default), missing required token annotations (`TAG`, `POS`, `MORPH`, `LEMMA`, `DEP`) raise `E155`.
    pub allow_missing: bool,
}

impl MatchOptions {
    /// Create default [`MatchOptions`] (`greedy: None`, `allow_missing: false`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            greedy: None,
            allow_missing: false,
        }
    }

    /// Override greedy filtering across the call.
    #[must_use]
    pub const fn with_greedy(mut self, mode: GreedyMode) -> Self {
        self.greedy = Some(mode);
        self
    }

    /// Configure whether missing required document annotations are tolerated.
    #[must_use]
    pub const fn with_allow_missing(mut self, allow_missing: bool) -> Self {
        self.allow_missing = allow_missing;
        self
    }
}

/// Filter overlapping or duplicate [`Span`]s deterministically, matching `spacy.util.filter_spans`.
///
/// - Empty spans (`start >= end`) are excluded.
/// - Non-empty spans are prioritized by `(length descending, start ascending)` using a stable sort
///   so exact `(start, end)` duplicates preserve the first span in input order.
/// - Overlap checks cover the full token range `start..end`.
/// - Selected non-overlapping spans are returned sorted by `start` ascending.
#[must_use]
pub fn filter_spans<'a>(spans: &[Span<'a>]) -> Vec<Span<'a>> {
    let mut indexed: Vec<(usize, Span<'a>)> = spans
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, s)| s.start() < s.end())
        .collect();

    if indexed.is_empty() {
        return Vec::new();
    }

    indexed.sort_by_key(|(orig_idx, s)| (Reverse(s.end() - s.start()), s.start(), *orig_idx));

    let max_end = indexed.iter().map(|(_, s)| s.end()).max().unwrap_or(0);
    let mut occupied = vec![false; max_end];
    let mut selected: Vec<Span<'a>> = Vec::new();

    for (_, span) in indexed {
        let start = span.start();
        let end = span.end();
        if occupied[start..end].iter().all(|&used| !used) {
            for slot in &mut occupied[start..end] {
                *slot = true;
            }
            selected.push(span);
        }
    }

    selected.sort_by_key(|s| (s.start(), s.end()));
    selected
}

/// Filter overlapping or duplicate [`Match`] records using the same priority rules as [`filter_spans`].
///
/// Empty matches (`start >= end`) are excluded, non-empty matches are selected greedily by
/// `(length descending, start ascending)` preserving the first duplicate in input order, and
/// selected matches are returned sorted by `start` ascending.
#[must_use]
pub fn filter_match_spans(matches: &[Match]) -> Vec<Match> {
    let mut indexed: Vec<(usize, Match)> = matches
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, m)| m.start < m.end)
        .collect();

    if indexed.is_empty() {
        return Vec::new();
    }

    indexed.sort_by_key(|(orig_idx, m)| (Reverse(m.end - m.start), m.start, *orig_idx));

    let max_end = indexed.iter().map(|(_, m)| m.end).max().unwrap_or(0);
    let mut occupied = vec![false; max_end];
    let mut selected: Vec<Match> = Vec::new();

    for (_, m) in indexed {
        if occupied[m.start..m.end].iter().all(|&used| !used) {
            for slot in &mut occupied[m.start..m.end] {
                *slot = true;
            }
            selected.push(m);
        }
    }

    selected.sort_by_key(|m| (m.start, m.end, m.match_id));
    selected
}

/// Apply greedy non-overlapping selection (`FIRST` or `LONGEST`) to `matches`.
pub(crate) fn apply_greedy_filter(matches: &[Match], mode: GreedyMode) -> Vec<Match> {
    let mut indexed: Vec<(usize, Match)> = matches
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, m)| m.start < m.end)
        .collect();

    if indexed.is_empty() {
        return Vec::new();
    }

    match mode {
        GreedyMode::First => {
            indexed.sort_by_key(|(orig_idx, m)| (m.start, Reverse(m.end), *orig_idx));
        }
        GreedyMode::Longest => {
            indexed.sort_by_key(|(orig_idx, m)| (Reverse(m.end - m.start), m.start, *orig_idx));
        }
    }

    let max_end = indexed.iter().map(|(_, m)| m.end).max().unwrap_or(0);
    let mut occupied = vec![false; max_end];
    let mut selected = Vec::new();

    for (_, m) in indexed {
        if occupied[m.start..m.end].iter().all(|&used| !used) {
            for slot in &mut occupied[m.start..m.end] {
                *slot = true;
            }
            selected.push(m);
        }
    }

    selected
}

/// Validate that `doc` has annotations for every required pipeline attribute in `attrs` (`E155`).
pub(crate) fn check_missing_annotations(doc: &Doc, attrs: &BTreeSet<AttrId>) -> Result<()> {
    const CHECKED: [AttrId; 5] = [
        AttrId::Tag,
        AttrId::Pos,
        AttrId::Morph,
        AttrId::Lemma,
        AttrId::Dep,
    ];
    for attr in CHECKED {
        if attrs.contains(&attr) && !doc.has_annotation(attr) {
            let pipe = match attr {
                AttrId::Tag => "tagger",
                AttrId::Pos | AttrId::Morph => "morphologizer or tagger+attribute_ruler",
                AttrId::Lemma => "lemmatizer",
                AttrId::Dep => "parser",
                _ => "pipeline",
            };
            return Err(SpacyError::domain(
                "E155",
                format!(
                    "The pipeline needs to include a {pipe} in order to use Matcher or PhraseMatcher with the attribute '{}'.",
                    attr.as_str()
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::vocab::Vocab;
    use std::sync::Arc;

    #[test]
    fn filter_spans_handles_empty_duplicates_overlaps_and_doc_order() {
        let vocab = Arc::new(Vocab::new());
        let doc = Doc::from_words(
            Arc::clone(&vocab),
            &["New", "York", "City", "Hall", "Park"],
            None,
        )
        .unwrap();

        let org = vocab.strings().add("ORG").unwrap();
        let gpe = vocab.strings().add("GPE").unwrap();
        let loc = vocab.strings().add("LOC").unwrap();

        let spans = vec![
            doc.slice(1, 1).unwrap().with_label(org), // empty -> excluded
            doc.slice(0, 2).unwrap().with_label(gpe), // "New York" (len 2)
            doc.slice(0, 3).unwrap().with_label(loc), // "New York City" (len 3, first duplicate)
            doc.slice(0, 3).unwrap().with_label(org), // "New York City" (len 3, second duplicate -> dropped)
            doc.slice(2, 4).unwrap().with_label(gpe), // "City Hall" overlaps [0, 3) -> dropped
            doc.slice(3, 5).unwrap().with_label(org), // "Hall Park" (len 2, disjoint)
        ];

        let filtered = filter_spans(&spans);
        assert_eq!(filtered.len(), 2);
        assert_eq!(
            (filtered[0].start(), filtered[0].end(), filtered[0].label()),
            (0, 3, loc)
        );
        assert_eq!(
            (filtered[1].start(), filtered[1].end(), filtered[1].label()),
            (3, 5, org)
        );

        let matches = vec![
            Match::new(org, 2, 2),
            Match::new(gpe, 0, 2),
            Match::new(loc, 0, 3),
            Match::new(org, 0, 3),
            Match::new(gpe, 3, 5),
        ];
        let filtered_m = filter_match_spans(&matches);
        assert_eq!(
            filtered_m,
            vec![Match::new(loc, 0, 3), Match::new(gpe, 3, 5)]
        );
    }
}
