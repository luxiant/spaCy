//! Pure safe Rust NFA token sequence matcher (`Matcher`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::tokens::{Doc, Span};
use spacy_core::typedefs::HashId;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::diag::emit_warning;
use crate::matcher::pattern::{PatternOp, TokenPattern, parse_token_patterns_from_json};
use crate::matcher::{
    GreedyMode, Match, MatchOptions, apply_greedy_filter, check_missing_annotations,
};

// DD:DQ-69 — Reject serialization with SpacyError::Serialization when custom callbacks are present.
// DD:DQ-88 — Separate &mut self mutation, &self Send+Sync matching, and call/call_mut on_match safety.
// DD:DQ-89 — Implement deterministic safe Rust NFA state transition Matcher with 7 quantifiers.

/// Callback invoked on mutable document matching when a rule triggers (`Matcher::call_mut`).
pub type MatchCallback =
    Arc<dyn Fn(&Matcher, &mut Doc, usize, &[Match]) -> Result<()> + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepQuant {
    One,
    Not,
    ZeroOrOne,
    ZeroOrMore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NfaStep {
    pattern_idx: usize,
    quant: StepQuant,
}

#[derive(Debug, Clone)]
struct CompiledTokenPattern {
    tokens: Vec<TokenPattern>,
    steps: Vec<NfaStep>,
}

impl CompiledTokenPattern {
    fn compile(tokens: Vec<TokenPattern>, validate: bool) -> Result<Self> {
        if tokens.is_empty() {
            return Err(SpacyError::domain(
                "E012",
                "Cannot add pattern for zero tokens to matcher.",
            ));
        }
        let mut steps = Vec::new();
        for (idx, pat) in tokens.iter().enumerate() {
            pat.validate(validate)?;
            match pat.op {
                PatternOp::One => steps.push(NfaStep {
                    pattern_idx: idx,
                    quant: StepQuant::One,
                }),
                PatternOp::Not => steps.push(NfaStep {
                    pattern_idx: idx,
                    quant: StepQuant::Not,
                }),
                PatternOp::ZeroOrOne => steps.push(NfaStep {
                    pattern_idx: idx,
                    quant: StepQuant::ZeroOrOne,
                }),
                PatternOp::ZeroOrMore => steps.push(NfaStep {
                    pattern_idx: idx,
                    quant: StepQuant::ZeroOrMore,
                }),
                PatternOp::OneOrMore => {
                    steps.push(NfaStep {
                        pattern_idx: idx,
                        quant: StepQuant::One,
                    });
                    steps.push(NfaStep {
                        pattern_idx: idx,
                        quant: StepQuant::ZeroOrMore,
                    });
                }
                PatternOp::Exact(count) => {
                    for _ in 0..count {
                        steps.push(NfaStep {
                            pattern_idx: idx,
                            quant: StepQuant::One,
                        });
                    }
                }
                PatternOp::Range { min, max } => {
                    let lo = min.unwrap_or(0);
                    for _ in 0..lo {
                        steps.push(NfaStep {
                            pattern_idx: idx,
                            quant: StepQuant::One,
                        });
                    }
                    match max {
                        Some(hi) => {
                            for _ in lo..hi {
                                steps.push(NfaStep {
                                    pattern_idx: idx,
                                    quant: StepQuant::ZeroOrOne,
                                });
                            }
                        }
                        None => {
                            steps.push(NfaStep {
                                pattern_idx: idx,
                                quant: StepQuant::ZeroOrMore,
                            });
                        }
                    }
                }
            }
        }
        Ok(Self { tokens, steps })
    }

    fn run_on_range(
        &self,
        doc: &Doc,
        range_start: usize,
        range_end: usize,
        match_id: HashId,
        out: &mut Vec<Match>,
        seen: &mut BTreeSet<Match>,
    ) -> Result<()> {
        if self.steps.is_empty() || range_start >= range_end {
            return Ok(());
        }

        let num_steps = self.steps.len();
        let mut active: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut next_active: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut eval_cache = vec![false; self.tokens.len()];

        for tok_idx in range_start..range_end {
            active.insert((0, tok_idx));

            // Epsilon closure across skippable (`?`, `*`) steps prior to consuming `tok_idx`.
            let mut closure_queue: Vec<(usize, usize)> = active.iter().copied().collect();
            while let Some((step_idx, start_idx)) = closure_queue.pop() {
                if step_idx >= num_steps {
                    continue;
                }
                let quant = self.steps[step_idx].quant;
                if matches!(quant, StepQuant::ZeroOrOne | StepQuant::ZeroOrMore) {
                    let advanced = step_idx + 1;
                    if advanced == num_steps {
                        if tok_idx > start_idx {
                            let m = Match::new(match_id, start_idx, tok_idx);
                            if seen.insert(m) {
                                out.push(m);
                            }
                        }
                    } else if active.insert((advanced, start_idx)) {
                        closure_queue.push((advanced, start_idx));
                    }
                }
            }

            let Some(token) = doc.get(tok_idx) else {
                break;
            };
            for (p_idx, token_pat) in self.tokens.iter().enumerate() {
                eval_cache[p_idx] = token_pat.matches_token(token)?;
            }

            next_active.clear();
            for &(step_idx, start_idx) in &active {
                if step_idx >= num_steps {
                    continue;
                }
                let step = self.steps[step_idx];
                let matched = eval_cache[step.pattern_idx];
                match step.quant {
                    StepQuant::One | StepQuant::ZeroOrOne => {
                        if matched {
                            let next_step = step_idx + 1;
                            if next_step == num_steps {
                                let m = Match::new(match_id, start_idx, tok_idx + 1);
                                if seen.insert(m) {
                                    out.push(m);
                                }
                            } else {
                                next_active.insert((next_step, start_idx));
                            }
                        }
                    }
                    StepQuant::Not => {
                        if !matched {
                            let next_step = step_idx + 1;
                            if next_step == num_steps {
                                let m = Match::new(match_id, start_idx, tok_idx + 1);
                                if seen.insert(m) {
                                    out.push(m);
                                }
                            } else {
                                next_active.insert((next_step, start_idx));
                            }
                        }
                    }
                    StepQuant::ZeroOrMore => {
                        if matched {
                            next_active.insert((step_idx, start_idx));
                        }
                    }
                }
            }

            std::mem::swap(&mut active, &mut next_active);
        }

        // Final epsilon closure at `range_end` for trailing optional/star quantifiers.
        let mut final_queue: Vec<(usize, usize)> = active.iter().copied().collect();
        while let Some((step_idx, start_idx)) = final_queue.pop() {
            if step_idx >= num_steps {
                continue;
            }
            let quant = self.steps[step_idx].quant;
            if matches!(quant, StepQuant::ZeroOrOne | StepQuant::ZeroOrMore) {
                let advanced = step_idx + 1;
                if advanced == num_steps {
                    if range_end > start_idx {
                        let m = Match::new(match_id, start_idx, range_end);
                        if seen.insert(m) {
                            out.push(m);
                        }
                    }
                } else if active.insert((advanced, start_idx)) {
                    final_queue.push((advanced, start_idx));
                }
            }
        }

        Ok(())
    }
}

struct RuleEntry {
    raw_patterns: Vec<Vec<TokenPattern>>,
    compiled: Vec<CompiledTokenPattern>,
    greedy: Option<GreedyMode>,
    on_match: Option<MatchCallback>,
}

impl fmt::Debug for RuleEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuleEntry")
            .field("pattern_count", &self.raw_patterns.len())
            .field("greedy", &self.greedy)
            .field("has_on_match", &self.on_match.is_some())
            .finish()
    }
}

/// Token sequence pattern matcher built on a deterministic pure-Rust NFA engine.
///
/// Corresponds to Python `spacy.matcher.Matcher`.
///
/// # Thread Safety & Determinism
///
/// Immutable `&self` matching via [`Matcher::call`] is `Send + Sync` and
/// deterministic across threads. Rules with mutating `on_match` callbacks must
/// run via [`Matcher::call_mut`].
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use spacy_rules::{Matcher, TokenPattern, blank};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("en")?;
/// let doc = nlp.call("Hello Rust world")?;
/// let mut matcher = Matcher::new(Arc::clone(nlp.vocab()));
/// matcher.add("RUST", vec![vec![TokenPattern::new().with_orth("Rust")]])?;
/// let hits = matcher.call(&doc)?;
/// assert_eq!(hits.len(), 1);
/// assert_eq!(hits[0].start, 1);
/// # Ok(())
/// # }
/// ```
pub struct Matcher {
    vocab: Arc<Vocab>,
    rules: BTreeMap<HashId, RuleEntry>,
    seen_attrs: BTreeSet<AttrId>,
    validate: bool,
}

impl fmt::Debug for Matcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Matcher")
            .field("rule_count", &self.rules.len())
            .field("validate", &self.validate)
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
struct MatcherPayload {
    validate: bool,
    rules: BTreeMap<HashId, (Option<GreedyMode>, Vec<Vec<TokenPattern>>)>,
}

impl Matcher {
    /// Create a new [`Matcher`] with strict pattern validation enabled (`validate = true`).
    #[must_use]
    pub fn new(vocab: Arc<Vocab>) -> Self {
        Self::with_validate(vocab, true)
    }

    /// Create a new [`Matcher`] with explicit `validate` mode.
    #[must_use]
    pub fn with_validate(vocab: Arc<Vocab>, validate: bool) -> Self {
        Self {
            vocab,
            rules: BTreeMap::new(),
            seen_attrs: BTreeSet::new(),
            validate,
        }
    }

    /// Return a reference to the backing [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return whether strict `schemas.py` pattern validation is enabled.
    #[must_use]
    pub const fn validate(&self) -> bool {
        self.validate
    }

    /// Return the number of distinct rule IDs registered in this matcher.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Return `true` if no rules are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Return `true` if a rule with string ID `key` is registered.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        let id = self.vocab.strings().as_int(key);
        self.rules.contains_key(&id)
    }

    /// Return `true` if a rule with hash ID `key` is registered.
    #[must_use]
    pub fn contains_id(&self, key: HashId) -> bool {
        self.rules.contains_key(&key)
    }

    /// Retrieve the registered patterns for string ID `key`.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&[Vec<TokenPattern>]> {
        let id = self.vocab.strings().as_int(key);
        self.get_id(id)
    }

    /// Retrieve the registered patterns for hash ID `key`.
    #[must_use]
    pub fn get_id(&self, key: HashId) -> Option<&[Vec<TokenPattern>]> {
        self.rules
            .get(&key)
            .map(|entry| entry.raw_patterns.as_slice())
    }

    /// Add one or more token sequence patterns under `key` with no callback and no greedy filter.
    pub fn add(&mut self, key: &str, patterns: Vec<Vec<TokenPattern>>) -> Result<HashId> {
        self.add_with_options(key, patterns, None, None)
    }

    /// Add one or more token sequence patterns under `key` with optional `on_match` callback and `greedy` mode.
    ///
    /// If `key` already exists, new patterns are appended and `on_match` / `greedy` are updated.
    pub fn add_with_options(
        &mut self,
        key: &str,
        patterns: Vec<Vec<TokenPattern>>,
        on_match: Option<MatchCallback>,
        greedy: Option<GreedyMode>,
    ) -> Result<HashId> {
        if patterns.is_empty() {
            return Err(SpacyError::domain(
                "E012",
                format!("Cannot add empty pattern list to matcher for key '{key}'."),
            ));
        }

        let mut compiled_batch = Vec::with_capacity(patterns.len());
        let mut batch_attrs = BTreeSet::new();
        for pat in &patterns {
            if pat.is_empty() {
                return Err(SpacyError::domain(
                    "E012",
                    format!("Cannot add pattern for zero tokens to matcher. Key: {key}"),
                ));
            }
            let compiled = CompiledTokenPattern::compile(pat.clone(), self.validate)?;
            for tok in pat {
                batch_attrs.extend(tok.referenced_attrs());
            }
            compiled_batch.push(compiled);
        }

        let key_id = self.vocab.strings().add(key)?;
        self.seen_attrs.extend(batch_attrs);

        match self.rules.get_mut(&key_id) {
            Some(entry) => {
                entry.raw_patterns.extend(patterns);
                entry.compiled.extend(compiled_batch);
                entry.on_match = on_match;
                entry.greedy = greedy;
            }
            None => {
                self.rules.insert(
                    key_id,
                    RuleEntry {
                        raw_patterns: patterns,
                        compiled: compiled_batch,
                        greedy,
                        on_match,
                    },
                );
            }
        }

        Ok(key_id)
    }

    /// Convenience helper parsing JSON pattern array strings and adding them under `key`.
    pub fn add_from_json(
        &mut self,
        key: &str,
        patterns_json: &[&str],
        on_match: Option<MatchCallback>,
        greedy: Option<GreedyMode>,
    ) -> Result<HashId> {
        if patterns_json.is_empty() {
            return Err(SpacyError::domain(
                "E012",
                format!("Cannot add empty pattern list to matcher for key '{key}'."),
            ));
        }
        let mut parsed = Vec::with_capacity(patterns_json.len());
        for raw in patterns_json {
            parsed.push(parse_token_patterns_from_json(raw, self.validate)?);
        }
        self.add_with_options(key, parsed, on_match, greedy)
    }

    /// Remove rule `key` from the matcher (`E175` if unregistered).
    pub fn remove(&mut self, key: &str) -> Result<()> {
        let id = self.vocab.strings().as_int(key);
        if self.rules.remove(&id).is_none() {
            return Err(SpacyError::domain(
                "E175",
                format!("Can't remove rule for unknown match pattern ID: {key}"),
            ));
        }
        self.rebuild_seen_attrs();
        Ok(())
    }

    /// Remove rule by hash ID `key` from the matcher (`E175` if unregistered).
    pub fn remove_id(&mut self, key: HashId) -> Result<()> {
        if self.rules.remove(&key).is_none() {
            return Err(SpacyError::domain(
                "E175",
                format!("Can't remove rule for unknown match pattern ID: {key}"),
            ));
        }
        self.rebuild_seen_attrs();
        Ok(())
    }

    fn rebuild_seen_attrs(&mut self) {
        self.seen_attrs.clear();
        for entry in self.rules.values() {
            for pat in &entry.raw_patterns {
                for tok in pat {
                    self.seen_attrs.extend(tok.referenced_attrs());
                }
            }
        }
    }

    /// Find all matches across `doc` with default [`MatchOptions`].
    ///
    /// Returns [`SpacyError::InvalidInput`] if any matched rule has an `on_match` callback registered
    /// ; use [`Self::call_mut`] to execute callbacks.
    pub fn call(&self, doc: &Doc) -> Result<Vec<Match>> {
        self.call_with_options(doc, &MatchOptions::default())
    }

    /// Find all matches across `doc` with explicit [`MatchOptions`].
    pub fn call_with_options(&self, doc: &Doc, options: &MatchOptions) -> Result<Vec<Match>> {
        let matches = self.find_range_matches(doc, 0, doc.len(), options)?;
        self.ensure_no_on_match(&matches)?;
        Ok(matches)
    }

    /// Find all matches within `span`, returning document-absolute [`Match`] indices.
    pub fn call_span(&self, span: Span<'_>) -> Result<Vec<Match>> {
        self.call_span_with_options(span, &MatchOptions::default())
    }

    /// Find all matches within `span` using explicit [`MatchOptions`], returning document-absolute indices.
    pub fn call_span_with_options(
        &self,
        span: Span<'_>,
        options: &MatchOptions,
    ) -> Result<Vec<Match>> {
        let matches = self.find_range_matches(span.doc(), span.start(), span.end(), options)?;
        self.ensure_no_on_match(&matches)?;
        Ok(matches)
    }

    /// Find all matches across `doc` and invoke registered `on_match` callbacks on `doc`.
    pub fn call_mut(&self, doc: &mut Doc) -> Result<Vec<Match>> {
        self.call_mut_with_options(doc, &MatchOptions::default())
    }

    /// Find all matches across `doc` with explicit [`MatchOptions`] and invoke registered `on_match` callbacks.
    pub fn call_mut_with_options(
        &self,
        doc: &mut Doc,
        options: &MatchOptions,
    ) -> Result<Vec<Match>> {
        let matches = self.find_range_matches(doc, 0, doc.len(), options)?;
        for (idx, m) in matches.iter().enumerate() {
            if let Some(cb) = self
                .rules
                .get(&m.match_id)
                .and_then(|rule| rule.on_match.as_ref())
            {
                cb(self, doc, idx, &matches)?;
            }
        }
        Ok(matches)
    }

    fn ensure_no_on_match(&self, matches: &[Match]) -> Result<()> {
        for m in matches {
            if self
                .rules
                .get(&m.match_id)
                .is_some_and(|rule| rule.on_match.is_some())
            {
                return Err(SpacyError::InvalidInput(format!(
                    "matched rule '{}' has an on_match callback registered; call Matcher::call_mut instead of read-only call()",
                    self.vocab
                        .strings()
                        .get(m.match_id)
                        .map(|s| s.to_string())
                        .unwrap_or_else(|_| m.match_id.to_string())
                )));
            }
        }
        Ok(())
    }

    fn find_range_matches(
        &self,
        doc: &Doc,
        range_start: usize,
        range_end: usize,
        options: &MatchOptions,
    ) -> Result<Vec<Match>> {
        if self.rules.is_empty() {
            emit_warning(
                "W036",
                "The component 'matcher' does not have any patterns defined.",
            );
            return Ok(Vec::new());
        }

        if !options.allow_missing {
            check_missing_annotations(doc, &self.seen_attrs)?;
        }

        if range_start >= range_end {
            return Ok(Vec::new());
        }

        let mut all_matches = Vec::new();

        for (&match_id, rule) in &self.rules {
            let mut key_matches = Vec::new();
            let mut seen = BTreeSet::new();
            for compiled in &rule.compiled {
                compiled.run_on_range(
                    doc,
                    range_start,
                    range_end,
                    match_id,
                    &mut key_matches,
                    &mut seen,
                )?;
            }

            if options.greedy.is_none()
                && let Some(mode) = rule.greedy
            {
                key_matches = apply_greedy_filter(&key_matches, mode);
            }
            all_matches.extend(key_matches);
        }

        if let Some(override_mode) = options.greedy {
            all_matches = apply_greedy_filter(&all_matches, override_mode);
        }

        Ok(all_matches)
    }

    /// Deterministically serialize this matcher's rules to MessagePack bytes.
    ///
    /// Returns [`SpacyError::Serialization`] if any registered rule contains an `on_match` callback.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.rules.values().any(|r| r.on_match.is_some()) {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "cannot serialize Matcher containing non-serializable on_match callbacks",
                ),
            });
        }
        let mut rules_map = BTreeMap::new();
        for (&key_id, entry) in &self.rules {
            rules_map.insert(key_id, (entry.greedy, entry.raw_patterns.clone()));
        }
        let payload = MatcherPayload {
            validate: self.validate,
            rules: rules_map,
        };
        msgpack_dumps(&payload)
    }

    /// Restore this matcher's rules from MessagePack bytes, atomically replacing prior rules.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let payload: MatcherPayload = msgpack_loads(bytes)?;
        let mut new_rules = BTreeMap::new();
        let mut new_seen = BTreeSet::new();

        for (key_id, (greedy, raw_patterns)) in payload.rules {
            if raw_patterns.is_empty() {
                return Err(SpacyError::domain(
                    "E012",
                    format!("Serialized Matcher rule {key_id} has zero patterns."),
                ));
            }
            let mut compiled = Vec::with_capacity(raw_patterns.len());
            for pat in &raw_patterns {
                compiled.push(CompiledTokenPattern::compile(
                    pat.clone(),
                    payload.validate,
                )?);
                for tok in pat {
                    new_seen.extend(tok.referenced_attrs());
                }
            }
            new_rules.insert(
                key_id,
                RuleEntry {
                    raw_patterns,
                    compiled,
                    greedy,
                    on_match: None,
                },
            );
        }

        self.validate = payload.validate;
        self.rules = new_rules;
        self.seen_attrs = new_seen;
        Ok(())
    }

    /// Persist this matcher to a single file at `path`.
    pub fn to_disk(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_bytes()?;
        if let Some(parent) = path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, bytes)?;
        Ok(())
    }

    /// Load this matcher from a single file at `path`.
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = fs::read(path)?;
        self.from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spacy_core::parts_of_speech::Pos;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn matcher_is_send_and_sync() {
        assert_send_sync::<Matcher>();
    }

    #[test]
    fn matcher_quantifiers_not_range_and_no_zero_length() {
        let vocab = Arc::new(Vocab::new());
        let doc = Doc::from_words(Arc::clone(&vocab), &["a", "b", "b", "c", "d"], None).unwrap();

        let mut matcher = Matcher::new(Arc::clone(&vocab));
        // Empty matcher returns empty and emits W036 without error
        assert!(matcher.call(&doc).unwrap().is_empty());

        // ? + * ! {n} {n,m}
        let id_opt = matcher
            .add(
                "OPT",
                vec![vec![
                    TokenPattern::new().with_orth("a"),
                    TokenPattern::new()
                        .with_orth("b")
                        .with_op(PatternOp::ZeroOrOne),
                ]],
            )
            .unwrap();
        let id_plus = matcher
            .add(
                "PLUS",
                vec![vec![
                    TokenPattern::new()
                        .with_orth("b")
                        .with_op(PatternOp::OneOrMore),
                ]],
            )
            .unwrap();
        let id_not = matcher
            .add(
                "NOT_B",
                vec![vec![
                    TokenPattern::new().with_orth("a"),
                    TokenPattern::new().with_orth("x").with_op(PatternOp::Not),
                ]],
            )
            .unwrap();
        let id_range = matcher
            .add(
                "RANGE",
                vec![vec![
                    TokenPattern::new()
                        .with_orth("b")
                        .with_op(PatternOp::Range {
                            min: Some(1),
                            max: Some(2),
                        }),
                    TokenPattern::new().with_orth("c"),
                ]],
            )
            .unwrap();
        // Pure optional pattern must not emit 0-length matches.
        let id_zero_only = matcher
            .add(
                "ZERO_ONLY",
                vec![vec![
                    TokenPattern::new()
                        .with_orth("zzz")
                        .with_op(PatternOp::ZeroOrOne),
                ]],
            )
            .unwrap();

        let matches = matcher.call(&doc).unwrap();
        assert!(matches.contains(&Match::new(id_opt, 0, 1)));
        assert!(matches.contains(&Match::new(id_opt, 0, 2)));
        assert!(matches.contains(&Match::new(id_plus, 1, 2)));
        assert!(matches.contains(&Match::new(id_plus, 1, 3)));
        assert!(matches.contains(&Match::new(id_plus, 2, 3)));
        assert!(matches.contains(&Match::new(id_not, 0, 2)));
        assert!(matches.contains(&Match::new(id_range, 1, 4)));
        assert!(matches.contains(&Match::new(id_range, 2, 4)));
        assert!(!matches.iter().any(|m| m.match_id == id_zero_only));
        assert!(matches.iter().all(|m| !m.is_empty()));
    }

    #[test]
    fn matcher_greedy_allow_missing_span_absolute_on_match_and_serialization() {
        let vocab = Arc::new(Vocab::new());
        let mut doc = Doc::from_words(
            Arc::clone(&vocab),
            &["hello", "Google", "Now", "Now", "world"],
            None,
        )
        .unwrap();

        // allow_missing=false triggers E155 when POS is referenced on untagged doc
        let mut pos_matcher = Matcher::new(Arc::clone(&vocab));
        pos_matcher
            .add("NEED_POS", vec![vec![TokenPattern::new().with_pos("NOUN")]])
            .unwrap();
        assert_eq!(pos_matcher.call(&doc).unwrap_err().code(), Some("E155"));
        assert!(
            pos_matcher
                .call_with_options(&doc, &MatchOptions::new().with_allow_missing(true))
                .unwrap()
                .is_empty()
        );
        doc.token_mut(0).unwrap().set_pos(Pos::Intj);
        assert!(pos_matcher.call(&doc).unwrap().is_empty());

        // Per-rule greedy vs MatchOptions override + call_span absolute indices
        let mut matcher = Matcher::new(Arc::clone(&vocab));
        let rule_id = matcher
            .add_with_options(
                "GN",
                vec![vec![
                    TokenPattern::new()
                        .with_orth("Google")
                        .with_op(PatternOp::ZeroOrOne),
                    TokenPattern::new()
                        .with_orth("Now")
                        .with_op(PatternOp::OneOrMore),
                ]],
                None,
                Some(GreedyMode::Longest),
            )
            .unwrap();

        let longest = matcher.call(&doc).unwrap();
        assert_eq!(longest, vec![Match::new(rule_id, 1, 4)]);

        let first = matcher
            .call_with_options(&doc, &MatchOptions::new().with_greedy(GreedyMode::First))
            .unwrap();
        assert_eq!(first, vec![Match::new(rule_id, 1, 4)]);

        // call_span returns document-absolute indices
        let span = doc.slice(1, 5).unwrap();
        let span_matches = matcher.call_span(span).unwrap();
        assert_eq!(span_matches, vec![Match::new(rule_id, 1, 4)]);
        assert_eq!(
            span_matches[0].as_span(&doc).unwrap().text(),
            "Google Now Now"
        );

        // Serialization round-trip
        let bytes = matcher.to_bytes().unwrap();
        let mut restored = Matcher::new(Arc::clone(&vocab));
        restored.from_bytes(&bytes).unwrap();
        assert_eq!(restored.call(&doc).unwrap(), longest);

        // on_match callback: read-only call rejects with InvalidInput; call_mut runs callback; to_bytes rejects
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let cb: MatchCallback = Arc::new(move |_m, d, i, ms| {
            hits_cb.fetch_add(1, Ordering::Relaxed);
            d.cats_mut().insert(format!("hit_{i}"), ms[i].len() as f64);
            Ok(())
        });
        matcher
            .add_with_options(
                "CB",
                vec![vec![TokenPattern::new().with_orth("world")]],
                Some(cb),
                None,
            )
            .unwrap();

        assert!(matches!(
            matcher.call(&doc),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            matcher.to_bytes(),
            Err(SpacyError::Serialization { .. })
        ));

        let mut_matches = matcher.call_mut(&mut doc).unwrap();
        assert_eq!(mut_matches.len(), 2);
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        // Remove rule E175
        assert_eq!(matcher.remove("MISSING").unwrap_err().code(), Some("E175"));
        matcher.remove("CB").unwrap();
        assert!(!matcher.contains("CB"));

        // Multithreaded shared &self execution
        let shared = Arc::new(matcher);
        let shared_doc = Arc::new(doc);
        let mut handles = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&shared);
            let d = Arc::clone(&shared_doc);
            handles.push(thread::spawn(move || m.call(&d).unwrap()));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), longest);
        }
    }
}
