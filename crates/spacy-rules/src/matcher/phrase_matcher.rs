//! Deterministic hash-sequence trie phrase matcher (`PhraseMatcher`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use spacy_core::attrs::AttrId;
use spacy_core::tokens::{Doc, Span, Token};
use spacy_core::typedefs::HashId;
use spacy_core::vocab::Vocab;
use spacy_infra::error::{Result, SpacyError};
use spacy_infra::serde::{msgpack_dumps, msgpack_loads};

use crate::diag::emit_warning;
use crate::matcher::pattern::pattern_attr_kind;
use crate::matcher::{
    GreedyMode, Match, MatchOptions, apply_greedy_filter, check_missing_annotations,
};

// DD:DQ-69 — Reject serialization with SpacyError::Serialization when custom callbacks are present.
// DD:DQ-88 — Separate &mut self mutation, &self Send+Sync matching, and call/call_mut on_match safety.
// DD:DQ-90 — Implement deterministic BTreeMap hash-sequence trie PhraseMatcher with empty-branch pruning on remove.

/// Callback invoked on mutable document matching when a phrase rule triggers (`PhraseMatcher::call_mut`).
pub type PhraseMatchCallback =
    Arc<dyn Fn(&PhraseMatcher, &mut Doc, usize, &[Match]) -> Result<()> + Send + Sync>;

#[derive(Debug, Clone, Default)]
struct PhraseTrieNode {
    children: BTreeMap<HashId, PhraseTrieNode>,
    terminals: BTreeSet<HashId>,
}

impl PhraseTrieNode {
    fn insert(&mut self, seq: &[HashId], key_id: HashId) {
        let mut node = self;
        for &tok_hash in seq {
            node = node.children.entry(tok_hash).or_default();
        }
        node.terminals.insert(key_id);
    }

    /// Remove `key_id` from the terminal set along `seq`, returning `true` if this node is now empty.
    fn remove_and_prune(&mut self, seq: &[HashId], key_id: HashId) -> bool {
        if let Some((&first, rest)) = seq.split_first() {
            if let Some(child) = self.children.get_mut(&first) {
                let child_empty = child.remove_and_prune(rest, key_id);
                if child_empty {
                    self.children.remove(&first);
                }
            }
        } else {
            self.terminals.remove(&key_id);
        }
        self.terminals.is_empty() && self.children.is_empty()
    }

    #[cfg(test)]
    fn node_count(&self) -> usize {
        1 + self.children.values().map(Self::node_count).sum::<usize>()
    }
}

struct PhraseRuleEntry {
    phrases: BTreeSet<Vec<HashId>>,
    greedy: Option<GreedyMode>,
    on_match: Option<PhraseMatchCallback>,
}

impl fmt::Debug for PhraseRuleEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhraseRuleEntry")
            .field("phrase_count", &self.phrases.len())
            .field("greedy", &self.greedy)
            .field("has_on_match", &self.on_match.is_some())
            .finish()
    }
}

/// Terminology matcher backed by a deterministic `BTreeMap` hash-sequence trie.
///
/// Corresponds to Python `spacy.matcher.PhraseMatcher`.
///
/// # Examples
///
/// ```rust
/// use std::sync::Arc;
/// use spacy_rules::{PhraseMatcher, blank};
///
/// # fn main() -> spacy_infra::error::Result<()> {
/// let nlp = blank("en")?;
/// let pattern = nlp.make_doc("New York")?;
/// let mut matcher = PhraseMatcher::new(Arc::clone(nlp.vocab()));
/// matcher.add("CITY", &[&pattern])?;
/// let doc = nlp.call("Flights to New York depart daily.")?;
/// let hits = matcher.call(&doc)?;
/// assert_eq!(hits.len(), 1);
/// # Ok(())
/// # }
/// ```
pub struct PhraseMatcher {
    vocab: Arc<Vocab>,
    attr: AttrId,
    validate: bool,
    root: PhraseTrieNode,
    rules: BTreeMap<HashId, PhraseRuleEntry>,
}

impl fmt::Debug for PhraseMatcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhraseMatcher")
            .field("attr", &self.attr)
            .field("validate", &self.validate)
            .field("rule_count", &self.rules.len())
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
struct PhraseMatcherPayload {
    attr: u64,
    validate: bool,
    rules: BTreeMap<HashId, (Option<GreedyMode>, Vec<Vec<HashId>>)>,
}

impl PhraseMatcher {
    /// Create a new [`PhraseMatcher`] matching on [`AttrId::Orth`] with `validate = false`.
    #[must_use]
    pub fn new(vocab: Arc<Vocab>) -> Self {
        Self {
            vocab,
            attr: AttrId::Orth,
            validate: false,
            root: PhraseTrieNode::default(),
            rules: BTreeMap::new(),
        }
    }

    /// Create a new [`PhraseMatcher`] matching on `attr` (`E152` if unsupported for token patterns).
    pub fn with_attr(vocab: Arc<Vocab>, attr: AttrId) -> Result<Self> {
        Self::with_options(vocab, attr, false)
    }

    /// Create a new [`PhraseMatcher`] with explicit `attr` and `validate` settings (`E152` if `attr` is unsupported).
    pub fn with_options(vocab: Arc<Vocab>, attr: AttrId, validate: bool) -> Result<Self> {
        if pattern_attr_kind(attr, false).is_none() {
            return Err(SpacyError::domain(
                "E152",
                format!(
                    "The attribute '{}' is not supported for PhraseMatcher.",
                    attr.as_str()
                ),
            ));
        }
        Ok(Self {
            vocab,
            attr,
            validate,
            root: PhraseTrieNode::default(),
            rules: BTreeMap::new(),
        })
    }

    /// Return a reference to the backing [`Vocab`].
    #[must_use]
    pub const fn vocab(&self) -> &Arc<Vocab> {
        &self.vocab
    }

    /// Return the token attribute matched by this phrase matcher.
    #[must_use]
    pub const fn attr(&self) -> AttrId {
        self.attr
    }

    /// Return whether pattern annotation validation warnings (`W012`) are enabled.
    #[must_use]
    pub const fn validate(&self) -> bool {
        self.validate
    }

    /// Return the number of registered phrase rule IDs.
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

    /// Add one or more `Doc` phrase patterns under `key`.
    pub fn add(&mut self, key: &str, docs: &[&Doc]) -> Result<HashId> {
        self.add_with_options(key, docs, None, None)
    }

    /// Add one or more `Doc` phrase patterns under `key` with optional `on_match` callback and `greedy` mode.
    ///
    /// Empty `Doc` entries are skipped without error, matching Python spaCy.
    pub fn add_with_options(
        &mut self,
        key: &str,
        docs: &[&Doc],
        on_match: Option<PhraseMatchCallback>,
        greedy: Option<GreedyMode>,
    ) -> Result<HashId> {
        let mut attr_set = BTreeSet::new();
        attr_set.insert(self.attr);
        let is_annotated_attr = matches!(
            self.attr,
            AttrId::Tag | AttrId::Pos | AttrId::Morph | AttrId::Lemma | AttrId::Dep
        );

        let mut extracted = Vec::with_capacity(docs.len());
        for &doc in docs {
            if doc.is_empty() {
                continue;
            }
            if is_annotated_attr {
                check_missing_annotations(doc, &attr_set)?;
            } else if self.validate
                && (doc.has_annotation(AttrId::Tag)
                    || doc.has_annotation(AttrId::Pos)
                    || doc.has_annotation(AttrId::Morph)
                    || doc.has_annotation(AttrId::Lemma)
                    || doc.has_annotation(AttrId::Dep))
            {
                emit_warning(
                    "W012",
                    &format!(
                        "A Doc object added to PhraseMatcher for pattern '{key}' is annotated, which is unnecessary for matching on '{}'.",
                        self.attr.as_str()
                    ),
                );
            }
            let seq: Vec<HashId> = doc
                .iter()
                .map(|tok| token_attr_key(tok, self.attr))
                .collect();
            extracted.push(seq);
        }

        let key_id = self.vocab.strings().add(key)?;
        let entry = self.rules.entry(key_id).or_insert_with(|| PhraseRuleEntry {
            phrases: BTreeSet::new(),
            greedy,
            on_match: None,
        });
        entry.on_match = on_match;
        entry.greedy = greedy;

        for seq in extracted {
            if entry.phrases.insert(seq.clone()) {
                self.root.insert(&seq, key_id);
            }
        }

        Ok(key_id)
    }

    /// Remove rule `key` from the phrase matcher and prune empty trie branches (`E175` if unregistered).
    pub fn remove(&mut self, key: &str) -> Result<()> {
        let id = self.vocab.strings().as_int(key);
        if self.remove_id_inner(id) {
            Ok(())
        } else {
            Err(SpacyError::domain(
                "E175",
                format!("Can't remove rule for unknown match pattern ID: {key}"),
            ))
        }
    }

    /// Remove rule by hash ID `key` and prune empty trie branches (`E175` if unregistered).
    pub fn remove_id(&mut self, key: HashId) -> Result<()> {
        if self.remove_id_inner(key) {
            Ok(())
        } else {
            Err(SpacyError::domain(
                "E175",
                format!("Can't remove rule for unknown match pattern ID: {key}"),
            ))
        }
    }

    fn remove_id_inner(&mut self, key_id: HashId) -> bool {
        let Some(entry) = self.rules.remove(&key_id) else {
            return false;
        };
        for seq in &entry.phrases {
            // DD:DQ-347 — Bind trie prune flag explicitly instead of `let _ =` in production code.
            let _pruned = self.root.remove_and_prune(seq, key_id);
        }
        true
    }

    /// Find all phrase matches across `doc` with default [`MatchOptions`].
    pub fn call(&self, doc: &Doc) -> Result<Vec<Match>> {
        self.call_with_options(doc, &MatchOptions::default())
    }

    /// Find all phrase matches across `doc` with explicit [`MatchOptions`].
    pub fn call_with_options(&self, doc: &Doc, options: &MatchOptions) -> Result<Vec<Match>> {
        let matches = self.find_range_matches(doc, 0, doc.len(), options)?;
        self.ensure_no_on_match(&matches)?;
        Ok(matches)
    }

    /// Find all phrase matches within `span`, returning document-absolute [`Match`] indices.
    pub fn call_span(&self, span: Span<'_>) -> Result<Vec<Match>> {
        self.call_span_with_options(span, &MatchOptions::default())
    }

    /// Find all phrase matches within `span` using explicit [`MatchOptions`], returning document-absolute indices.
    pub fn call_span_with_options(
        &self,
        span: Span<'_>,
        options: &MatchOptions,
    ) -> Result<Vec<Match>> {
        let matches = self.find_range_matches(span.doc(), span.start(), span.end(), options)?;
        self.ensure_no_on_match(&matches)?;
        Ok(matches)
    }

    /// Find all phrase matches across `doc` and invoke registered `on_match` callbacks.
    pub fn call_mut(&self, doc: &mut Doc) -> Result<Vec<Match>> {
        self.call_mut_with_options(doc, &MatchOptions::default())
    }

    /// Find all phrase matches across `doc` with explicit [`MatchOptions`] and invoke `on_match` callbacks.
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
                    "matched phrase rule '{}' has an on_match callback registered; call PhraseMatcher::call_mut instead of read-only call()",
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
        if self.rules.is_empty() || range_start >= range_end {
            return Ok(Vec::new());
        }

        if !options.allow_missing {
            let mut attr_set = BTreeSet::new();
            attr_set.insert(self.attr);
            check_missing_annotations(doc, &attr_set)?;
        }

        let mut raw_matches = Vec::new();
        for start in range_start..range_end {
            let mut node = &self.root;
            for pos in start..range_end {
                let Some(tok) = doc.get(pos) else {
                    break;
                };
                let key = token_attr_key(tok, self.attr);
                let Some(next) = node.children.get(&key) else {
                    break;
                };
                node = next;
                for &match_id in &node.terminals {
                    raw_matches.push(Match::new(match_id, start, pos + 1));
                }
            }
        }

        if let Some(override_mode) = options.greedy {
            return Ok(apply_greedy_filter(&raw_matches, override_mode));
        }

        // Per-rule greedy filtering when call-wide override is None.
        let has_per_rule_greedy = self.rules.values().any(|r| r.greedy.is_some());
        if !has_per_rule_greedy {
            return Ok(raw_matches);
        }

        let mut by_key: BTreeMap<HashId, Vec<Match>> = BTreeMap::new();
        let mut final_matches = Vec::new();
        for m in raw_matches {
            if self.rules.get(&m.match_id).and_then(|r| r.greedy).is_some() {
                by_key.entry(m.match_id).or_default().push(m);
            } else {
                final_matches.push(m);
            }
        }
        for (key_id, group) in by_key {
            if let Some(mode) = self.rules.get(&key_id).and_then(|r| r.greedy) {
                final_matches.extend(apply_greedy_filter(&group, mode));
            }
        }
        Ok(final_matches)
    }

    /// Deterministically serialize this phrase matcher to MessagePack bytes.
    ///
    /// Returns [`SpacyError::Serialization`] if any rule has an `on_match` callback.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if self.rules.values().any(|r| r.on_match.is_some()) {
            return Err(SpacyError::Serialization {
                format: "msgpack",
                message: String::from(
                    "cannot serialize PhraseMatcher containing non-serializable on_match callbacks",
                ),
            });
        }
        let mut rules_map = BTreeMap::new();
        for (&key_id, entry) in &self.rules {
            let phrases: Vec<Vec<HashId>> = entry.phrases.iter().cloned().collect();
            rules_map.insert(key_id, (entry.greedy, phrases));
        }
        let payload = PhraseMatcherPayload {
            attr: self.attr.as_u64(),
            validate: self.validate,
            rules: rules_map,
        };
        msgpack_dumps(&payload)
    }

    /// Restore this phrase matcher from MessagePack bytes, atomically replacing prior state.
    pub fn from_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let payload: PhraseMatcherPayload = msgpack_loads(bytes)?;
        let attr = AttrId::from_u64(payload.attr).ok_or_else(|| {
            SpacyError::domain(
                "E152",
                format!(
                    "Unknown attribute ID {} in serialized PhraseMatcher.",
                    payload.attr
                ),
            )
        })?;
        if pattern_attr_kind(attr, false).is_none() {
            return Err(SpacyError::domain(
                "E152",
                format!(
                    "The attribute '{}' is not supported for PhraseMatcher.",
                    attr.as_str()
                ),
            ));
        }

        let mut new_root = PhraseTrieNode::default();
        let mut new_rules = BTreeMap::new();
        for (key_id, (greedy, phrase_list)) in payload.rules {
            let mut phrases = BTreeSet::new();
            for seq in phrase_list {
                if !seq.is_empty() && phrases.insert(seq.clone()) {
                    new_root.insert(&seq, key_id);
                }
            }
            new_rules.insert(
                key_id,
                PhraseRuleEntry {
                    phrases,
                    greedy,
                    on_match: None,
                },
            );
        }

        self.attr = attr;
        self.validate = payload.validate;
        self.root = new_root;
        self.rules = new_rules;
        Ok(())
    }

    /// Persist this phrase matcher to a single file at `path`.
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

    /// Load this phrase matcher from a single file at `path`.
    pub fn from_disk(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = fs::read(path)?;
        self.from_bytes(&bytes)
    }

    #[cfg(test)]
    fn trie_node_count(&self) -> usize {
        self.root.node_count()
    }
}

/// Extract a deterministic 64-bit trie key for `token` under attribute `attr`.
fn token_attr_key(token: Token<'_>, attr: AttrId) -> HashId {
    match attr {
        AttrId::Orth => token.orth(),
        AttrId::Lower => token.lower(),
        AttrId::Norm => token.norm(),
        AttrId::Shape => token.shape(),
        AttrId::Prefix => token.prefix(),
        AttrId::Suffix => token.suffix(),
        AttrId::Length => token.len() as u64,
        AttrId::Lemma => token.lemma(),
        AttrId::Pos => token.pos().as_u64(),
        AttrId::Tag => token.tag(),
        AttrId::Dep => token.dep(),
        AttrId::Morph => token.morph_id(),
        AttrId::EntIob => u64::from(token.ent_iob()),
        AttrId::EntType => token.ent_type(),
        AttrId::EntId => token.ent_id(),
        AttrId::EntKbId => token.ent_kb_id(),
        AttrId::Spacy => u64::from(!token.whitespace_().is_empty()),
        AttrId::SentStart => u64::from(token.is_sent_start() == Some(true)),
        flag if (1..=63).contains(&flag.as_u64()) => u64::from(token.check_flag(flag)),
        _ => 0,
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
    fn phrase_matcher_is_send_and_sync() {
        assert_send_sync::<PhraseMatcher>();
    }

    #[test]
    fn phrase_matcher_attrs_trie_pruning_greedy_span_and_serialization() {
        let vocab = Arc::new(Vocab::new());

        // Invalid attr rejected with E152
        assert_eq!(
            PhraseMatcher::with_attr(Arc::clone(&vocab), AttrId::Head)
                .unwrap_err()
                .code(),
            Some("E152")
        );

        let mut pm = PhraseMatcher::with_attr(Arc::clone(&vocab), AttrId::Lower).unwrap();
        let p1 = Doc::from_words(Arc::clone(&vocab), &["new", "york"], None).unwrap();
        let p2 = Doc::from_words(Arc::clone(&vocab), &["new", "york", "city"], None).unwrap();
        let empty = Doc::new(Arc::clone(&vocab));

        let id_gpe = pm.add("GPE", &[&p1, &empty]).unwrap();
        let id_loc = pm.add("LOC", &[&p2]).unwrap();
        assert_eq!(pm.len(), 2);
        assert_eq!(pm.trie_node_count(), 4); // root -> new -> york -> city

        let doc = Doc::from_words(
            Arc::clone(&vocab),
            &["Visit", "New", "York", "City", "soon"],
            None,
        )
        .unwrap();
        let all = pm.call(&doc).unwrap();
        assert_eq!(
            all,
            vec![Match::new(id_gpe, 1, 3), Match::new(id_loc, 1, 4)]
        );

        // Call-wide GreedyMode::Longest resolves cross-rule overlap
        let longest = pm
            .call_with_options(&doc, &MatchOptions::new().with_greedy(GreedyMode::Longest))
            .unwrap();
        assert_eq!(longest, vec![Match::new(id_loc, 1, 4)]);

        // call_span returns document-absolute indices
        let span = doc.slice(1, 5).unwrap();
        let span_matches = pm.call_span(span).unwrap();
        assert_eq!(span_matches, all);

        // Serialization round-trip
        let bytes = pm.to_bytes().unwrap();
        let mut restored = PhraseMatcher::new(Arc::clone(&vocab));
        restored.from_bytes(&bytes).unwrap();
        assert_eq!(restored.attr(), AttrId::Lower);
        assert_eq!(restored.call(&doc).unwrap(), all);

        // Removing LOC prunes the "city" node from the trie while keeping "new -> york"
        pm.remove("LOC").unwrap();
        assert_eq!(pm.trie_node_count(), 3);
        assert_eq!(pm.remove("LOC").unwrap_err().code(), Some("E175"));
        pm.remove("GPE").unwrap();
        assert_eq!(pm.trie_node_count(), 1); // only root remains
        assert!(pm.is_empty());

        // POS attribute matcher enforces E155 on untagged pattern/target doc
        let mut pos_pm = PhraseMatcher::with_attr(Arc::clone(&vocab), AttrId::Pos).unwrap();
        let mut pat_pos = Doc::from_words(Arc::clone(&vocab), &["big", "dog"], None).unwrap();
        assert_eq!(
            pos_pm.add("NP", &[&pat_pos]).unwrap_err().code(),
            Some("E155")
        );
        pat_pos.token_mut(0).unwrap().set_pos(Pos::Adj);
        pat_pos.token_mut(1).unwrap().set_pos(Pos::Noun);
        let np_id = pos_pm.add("NP", &[&pat_pos]).unwrap();

        let mut target = Doc::from_words(Arc::clone(&vocab), &["small", "cat"], None).unwrap();
        assert_eq!(pos_pm.call(&target).unwrap_err().code(), Some("E155"));
        target.token_mut(0).unwrap().set_pos(Pos::Adj);
        target.token_mut(1).unwrap().set_pos(Pos::Noun);
        assert_eq!(pos_pm.call(&target).unwrap(), vec![Match::new(np_id, 0, 2)]);

        // on_match callback guard and multithreaded execution
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&hits);
        let cb: PhraseMatchCallback = Arc::new(move |_pm, _d, _i, _ms| {
            hits_cb.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
        pos_pm
            .add_with_options("NP", &[&pat_pos], Some(cb), None)
            .unwrap();
        assert!(matches!(
            pos_pm.call(&target),
            Err(SpacyError::InvalidInput(_))
        ));
        assert!(matches!(
            pos_pm.to_bytes(),
            Err(SpacyError::Serialization { .. })
        ));
        assert_eq!(pos_pm.call_mut(&mut target).unwrap().len(), 1);
        assert_eq!(hits.load(Ordering::Relaxed), 1);

        let shared_pm = Arc::new(restored);
        let shared_doc = Arc::new(doc);
        let mut handles = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&shared_pm);
            let d = Arc::clone(&shared_doc);
            handles.push(thread::spawn(move || m.call(&d).unwrap()));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), all);
        }
    }
}
