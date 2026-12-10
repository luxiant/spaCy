//! Layer 5 rule-based matching engines (`Matcher`, `PhraseMatcher`, `DependencyMatcher`,
//! `levenshtein`, `filter_spans`) and Knowledge Base (`KnowledgeBase`, `Candidate`,
//! `InMemoryLookupKB`) for the Rust port of spaCy (`DQ-85`~`DQ-96`).

#![deny(unsafe_code)]

pub(crate) mod diag;
pub mod kb;
pub mod matcher;
pub mod util;

// DD:DQ-85 — Enforce #![deny(unsafe_code)] and unidirectional dependency spacy-rules -> spacy-language -> spacy-core -> spacy-infra.
// DD:DQ-96 — Re-export Layer 5 matcher, kb, and unified util surfaces from spacy-rules root.

pub use kb::{
    Candidate, InMemoryLookupKB, KnowledgeBase, PRIOR_PROB_SUM_TOLERANCE, get_candidates,
    get_candidates_batch,
};
pub use matcher::{
    AttrMatcher, CompareOp, CompiledRegex, DepMatch, DepMatchCallback, DepPatternNode, DepRelOp,
    DependencyMatcher, ExtMatcher, GreedyMode, Match, MatchCallback, MatchOptions, Matcher,
    PatternOp, PatternScalar, PhraseMatchCallback, PhraseMatcher, TokenPattern, filter_match_spans,
    filter_spans, levenshtein, levenshtein_compare, parse_dep_pattern_from_ext_value,
    parse_dep_pattern_from_json, parse_token_pattern_from_ext_value, parse_token_pattern_from_json,
    parse_token_patterns_from_ext_value, parse_token_patterns_from_json,
    token_pattern_to_ext_value, token_patterns_to_ext_value, token_patterns_to_json,
};
